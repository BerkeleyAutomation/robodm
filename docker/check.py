"""Checks around the Robo-DM conversion; the converters and loaders are the authors' code.

split    print the tfds split expression of the downloaded shards
convert  RLDS to .vla with process_data of the authors' examples/openx_loader.py
         (mode ffv1rgb: the same, but the FFV1 streams use the RGB pixel format bgr0)
hdf5     export every episode with Trajectory.to_hdf5
evaluate sizes against Table I; frames decoded by the ffmpeg program against RLDS
speed    batches of 8 episodes through the authors' loaders
head     the current robodm package on the first shard: what each video_codec really stores
"""
import gc
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

GIB = 2.0**30
# name: (RLDS GiB of the train split, paper RLDS, AV1, FFV1, HDF5) from Table I
PAPER = {
    "berkeley_cable_routing": (4.216, 4.67, 0.26, 1.67, 7.38),
    "nyu_door_opening_surprising_effectiveness": (6.280, 7.12, 0.10, 2.89, 35.35),
}
MODES = {"vla": "AV1", "ffv1": "FFV1", "hdf5": "HDF5"}


def shards(work, name, mode="ffv1"):
    """Downloaded shards; AV1 encoding is slow, so it may use only every AV1_STEP-th of them."""
    found = sorted(glob.glob(f"{work}/rlds/{name}/0.1.0/*-train.tfrecord-*-of-00064"))
    step = {"vla": int(os.environ.get("AV1_STEP", "1")), "head": len(found) or 1}.get(mode, 1)
    return found[::step]


def split_of(work, name, mode="ffv1"):
    ids = [int(re.search(r"-(\d{5})-of-", f).group(1)) for f in shards(work, name, mode)]
    return "+".join(f"train[{i}shard:{i + 1}shard]" for i in ids)


def rlds_episodes(work, name, mode):
    """Yield {flat key: list of values}, read with tfds only (none of the authors' code)."""
    import tensorflow_datasets as tfds
    data = tfds.builder_from_directory(f"{work}/rlds/{name}/0.1.0").as_dataset(
        split=split_of(work, name, mode))
    for episode in data:
        flat = {}
        for step in tfds.as_numpy(episode["steps"]):
            for key, value in step.items():
                items = value.items() if isinstance(value, dict) else [(None, value)]
                for sub, leaf in items:
                    flat.setdefault(key if sub is None else f"{key}/{sub}", []).append(leaf)
        yield flat


def is_image(value):
    return getattr(value, "ndim", 0) == 3 and value.shape[2] == 3


def ffmpeg_streams(path):
    """Codec, pixel format and RGB frames of every video stream, by the ffmpeg program."""
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
        check=True, capture_output=True).stdout)
    found = {}
    for stream in info["streams"]:
        if stream.get("codec_name") not in ("av1", "ffv1", "h264", "hevc"):
            continue
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{stream['index']}",
             "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            check=True, capture_output=True).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, stream["height"], stream["width"], 3)
        found[stream["tags"]["FEATURE_NAME"]] = (stream["pix_fmt"], frames)
    return found


def same(left, right):
    if isinstance(right, (bytes, str)) or np.asarray(right).dtype.kind in "OS":
        def text(value):
            value = value.item() if isinstance(value, np.ndarray) else value
            return value if isinstance(value, str) else bytes(value).decode()
        return text(left) in (text(right), str(right))
    return np.array_equal(np.asarray(left), np.asarray(right))


def compare(episodes, path_of, load):
    stats = dict(episodes=0, frames=0, exact=0, count_errors=0, field_errors=0, fields=0,
                 psnr=[], maxdiff=0, formats=set(), bad=set())
    for index, episode in enumerate(episodes):
        path = path_of(index)
        stats["episodes"] += 1
        decoded = ffmpeg_streams(path)
        loaded = load(path)
        for key, values in episode.items():
            if is_image(values[0]):
                fmt, frames = decoded[key]
                stats["formats"].add(fmt)
                if len(frames) != len(values):
                    stats["count_errors"] += 1
                for ours, truth in zip(frames, values):
                    diff = ours.astype(np.int16) - truth
                    stats["frames"] += 1
                    stats["exact"] += int(not diff.any())
                    stats["maxdiff"] = max(stats["maxdiff"], int(np.abs(diff).max()))
                    mse = float(np.mean(diff.astype(np.float64)**2))
                    stats["psnr"].append(10 * np.log10(255**2 / mse) if mse else 99.0)
            else:
                stats["fields"] += 1
                got = loaded.get(key)
                if got is None or len(got) != len(values) or not all(
                        same(a, b) for a, b in zip(got, values)):
                    stats["field_errors"] += 1
                    stats["bad"].add(key)
    return stats


def report(label, stats):
    psnr = np.array(stats["psnr"])
    print(f"[{label}] episodes {stats['episodes']}, frames {stats['frames']}, pixel format "
          f"{sorted(stats['formats'])}, bit-exact frames {stats['exact']}, largest difference "
          f"{stats['maxdiff']}, PSNR mean {psnr.mean():.2f} min {psnr.min():.2f} dB, streams with a "
          f"wrong frame count {stats['count_errors']}, non-image fields wrong "
          f"{stats['field_errors']}/{stats['fields']} {sorted(stats['bad'])}", flush=True)
    fields = stats["field_errors"] == 0 and stats["count_errors"] == 0
    return fields and stats["exact"] == stats["frames"], fields and psnr.mean() >= 30


def folder_size(folder):
    return sum(os.path.getsize(f) for f in glob.glob(f"{folder}/*") if os.path.isfile(f))


def convert_one(episode, name, index, folder, mode):
    from openx_loader import process_data
    if mode == "ffv1rgb":
        store_ffv1_as_rgb()
    result = process_data([episode], name, index, folder, mode != "vla")
    # Trajectory.close() leaves the transcoded container open; without this the last file of
    # each worker process stays truncated, because pool workers exit without finalizers.
    gc.collect()
    return result


def store_ffv1_as_rgb():
    """The paper's code sets no pixel format, so PyAV takes yuv420p. Here: FFV1 in 8-bit RGB."""
    import fog_x
    if hasattr(fog_x.Trajectory, "add_stream_yuv"):
        return
    fog_x.Trajectory.add_stream_yuv = fog_x.Trajectory._add_stream_to_container

    def add_stream(self, container, feature_name, encoding, feature_type):
        stream = self.add_stream_yuv(container, feature_name, encoding, feature_type)
        if encoding == "ffv1":
            stream.pix_fmt = "bgr0"
        return stream

    fog_x.Trajectory._add_stream_to_container = add_stream


def cmd_convert(work, name, mode):
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, "/opt/icra/src/examples")
    from fog_x.loader import RLDSLoader
    loader = RLDSLoader(f"{work}/rlds/{name}/0.1.0", split=split_of(work, name, mode),
                        shuffling=False)
    total = len(loader)
    results = []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
        def submit(index, episode):
            results.append(pool.submit(convert_one, episode, name, index, f"{work}/{mode}",
                                       mode))
        for index, data in enumerate(loader):
            submit(index, data[0])
        # Iterating the authors' RLDSLoader never returns the last episode of the split.
        submit(total - 1, loader[total - 1])
        done = [r.result() for r in results]
    print("converted", len(done), "of", total, "failed", [i for i, ok in done if not ok])


def cmd_hdf5(work, name):
    import fog_x
    os.makedirs(f"{work}/hdf5/{name}", exist_ok=True)
    for path in glob.glob(f"{work}/ffv1/{name}/*.vla"):
        target = f"{work}/hdf5/{name}/" + os.path.basename(path)[:-4] + ".h5"
        fog_x.Trajectory(path, cache_dir=f"{work}/cache_h5/{name}/").to_hdf5(target)


def cmd_evaluate(work, name):
    import fog_x
    train, paper_rlds, *paper = PAPER[name]
    checks = {}
    for (mode, label), target in zip(MODES.items(), paper):
        files = shards(work, name, mode)
        rlds = sum(os.path.getsize(f) for f in files)
        size = folder_size(f"{work}/{mode}/{name}")
        full = train * size / rlds
        checks[f"size {label}"] = abs(full / target - 1) <= 0.25
        print(f"[size] {name} {label}: {len(files)}/64 shards, RLDS {rlds / 1e6:.1f} MB, "
              f"{label} {size / 1e6:.2f} MB, RLDS/{label} {rlds / size:.2f}x (paper "
              f"{paper_rlds / target:.2f}x), full train split {full:.3f} GiB (paper {target}), "
              f"{100 * (full / target - 1):+.1f} %")

    def load(path):
        cache = f"{work}/cache_eval/{name}/"
        return fog_x.Trajectory(path, cache_dir=cache).load(save_to_cache=False)

    for mode in ("ffv1", "vla"):
        exact, good = report(f"{name} {MODES[mode]}", compare(
            rlds_episodes(work, name, mode), lambda i, m=mode: f"{work}/{m}/{name}/output_{i}.vla", load))
        checks["lossless is bit-exact" if mode == "ffv1" else "lossy PSNR >= 30 dB"] = (
            exact if mode == "ffv1" else good)
    if os.path.isdir(f"{work}/ffv1rgb/{name}"):
        rlds = sum(map(os.path.getsize, shards(work, name)))
        size = folder_size(f"{work}/ffv1rgb/{name}")
        print(f"[extra, not a criterion] {name} FFV1 in RGB (bgr0): {size / 1e6:.2f} MB, RLDS/size "
              f"{rlds / size:.2f}x, full train split {train * size / rlds:.3f} GiB")
        report(f"{name} FFV1 in RGB", compare(
            rlds_episodes(work, name, "ffv1rgb"), lambda i: f"{work}/ffv1rgb/{name}/output_{i}.vla", load))
    for key, value in checks.items():
        print(f"[check] {key}: {'ok' if value else 'NOT MET'}")
    print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")


def cmd_speed(work, name, batches, buffer_size):
    from fog_x.loader import HDF5Loader, RLDSLoader, VLALoader
    batches, buffer_size, batch = int(batches), int(buffer_size), 8
    print("[speed] load average", os.getloadavg())
    cache = f"{work}/cache_speed/{name}"

    def run(label, loader, singles=False):
        start = time.time()
        done = size = 0
        while done < batches * batch:
            data = next(loader) if singles else loader.get_batch()
            done += len(data)
            if not singles:
                size += sum(v.nbytes for d in data for v in d.values() if hasattr(v, "nbytes"))
        spent = time.time() - start
        print(f"[speed] {name} {label}: {done} episodes in {spent:.1f} s, {done / spent:.2f} episodes/s",
              flush=True)
        for process in getattr(loader, "processes", []):
            process.terminate()

    for label, mode in (("Robo-DM AV1", "vla"), ("Robo-DM FFV1", "ffv1")):
        for state in ("empty cache", "filled cache"):
            run(f"{label}, {state}", VLALoader(f"{work}/{mode}/{name}", batch_size=batch,
                cache_dir=f"{cache}/{mode}/", buffer_size=buffer_size))
    run("HDF5", HDF5Loader(f"{work}/hdf5/{name}/*.h5", batch_size=batch, buffer_size=buffer_size))
    loader = RLDSLoader(f"{work}/rlds/{name}/0.1.0", split=split_of(work, name), shuffling=True)
    loader.length = 10**9
    run("RLDS", loader, singles=True)
    print("[speed] load average", os.getloadavg())


def cmd_head(work, name, *codecs):
    """Current package: write the first shard with from_dict_of_lists, read it with load()."""
    import av
    import robodm
    av.logging.set_level(av.logging.ERROR)
    folder = f"{work}/head/{name}"
    os.makedirs(folder, exist_ok=True)
    rlds = os.path.getsize(shards(work, name)[0])
    for codec in codecs or ("ffv1", "rawvideo", "rawvideo per feature", "libx264", "libaom-av1"):
        size = frames = loaded = exact = 0
        stored, psnr, errors = set(), [], []
        for index, episode in enumerate(rlds_episodes(work, name, "head")):
            path = f"{folder}/{codec.replace(' ', '_')}_{index}.vla"
            images = [key for key, values in episode.items() if is_image(values[0])]
            choice = codec if " per feature" not in codec else dict.fromkeys(images, codec.split()[0])
            frames += sum(len(episode[key]) for key in images)
            try:
                robodm.Trajectory.from_dict_of_lists(data=episode, path=path, video_codec=choice)
                size += os.path.getsize(path)
                with av.open(path) as container:
                    stored |= {f"{s.codec_context.codec.name} {getattr(s.codec_context, 'pix_fmt', None)}"
                               for s in container.streams if s.metadata.get("FEATURE_NAME") in images}
                data = robodm.Trajectory(path=path, mode="r").load()
            except Exception as error:  # reported below
                errors.append(type(error).__name__)
                continue
            for key in images:
                loaded += len(data[key])
                for ours, truth in zip(data[key], episode[key]):
                    diff = ours.astype(np.int16) - truth
                    exact += int(not diff.any())
                    mse = float(np.mean(diff.astype(np.float64)**2))
                    psnr.append(10 * np.log10(255**2 / mse) if mse else 99.0)
        quality = f"PSNR mean {np.mean(psnr):.2f} dB" if psnr else "no frames"
        print(f"[current code] {name} video_codec={codec!r}: stored as {sorted(stored)}, {size / 1e6:.2f} MB, "
              f"RLDS/size {f'{rlds / size:.2f}x' if size else '-'}, frames loaded {loaded} of {frames}, bit-exact {exact}, "
              f"{quality}, episodes with an exception {len(errors)} {sorted(set(errors))}", flush=True)


if __name__ == "__main__":
    command, arguments = sys.argv[1], sys.argv[2:]
    if command == "split":
        print(split_of(*arguments))
    else:
        {"convert": cmd_convert, "hdf5": cmd_hdf5, "evaluate": cmd_evaluate, "speed": cmd_speed,
         "head": cmd_head}[command](*arguments)
