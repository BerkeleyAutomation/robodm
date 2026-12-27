---
venue: ICRA
year: 2025
repo: BerkeleyAutomation__fog_x
url: https://github.com/BerkeleyAutomation/robodm
commit: f60b3f9
paper: "Robo-DM: Data Management for Large Robot Datasets"
languages: Python
ros: none
upstream_docker: "Containerfile (old fog_x install; not tried)"
replication_files: Dockerfile, docker/run_demo.sh, docker/check.py, docker/fetch_data.py, docker/suggested_fixes.patch
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "downloaded from the public Open X-Embodiment bucket: 16 of 64 train shards of berkeley_cable_routing (1.13 GB), 8 of 64 of nyu_door_opening (0.64 GB)"
demo: "converts RLDS episodes with the paper's code (commit 5bbb8b) to Robo-DM AV1, Robo-DM FFV1 and HDF5; compares sizes with Table I and frames with RLDS"
run_command: "docker build -t robodm:demo . && docker run --rm --init robodm:demo"
result: partial
result_detail: "Table I sizes reproduced within 6 % (6 of 6: AV1 0.273 and 0.103 GB vs 0.26 and 0.10); but the lossless mode is not lossless (0 of 40000 frames bit-exact, yuv420p); current commit: 326 tests passed (328 on a second computer), 60 failed, 4 modules do not import"
fixes: "paper code taken from commit 5bbb8b with PyAV 12.3; tensorflow-metadata pinned to 1.15.0; Pillow added (undeclared); gc.collect() after each file, otherwise files stay truncated; last episode, dropped by the authors' loader, converted separately"
image_size: 3.6 GB
build_minutes: 7
work_minutes: 140
date: "2026-12-27"
---

## Summary

Robo-DM stores a robot episode in one Matroska file: images as video, other fields as pickled packets. The paper's
main result is Table I, the size of Open X-Embodiment datasets per format. With the paper's code on a sample of two
of its four datasets, all six sizes agree with the table within 6 %. The check of the content does not agree with
the paper: the "lossless" files lose colour resolution. The result is therefore **partial**.

## Repository

The current commit (package `robodm`) is a rewrite. The README names commit `5bbb8b` (package `fog_x`) for the ICRA
submission; it has the converter `examples/openx_loader.py` and the benchmark `benchmarks/openx.py`. The image holds both.
Out of scope: Octo and ICRT training, the robot experiment, `robodm/agent`. Not run: Bridge, AutoLab UR5, LeRobot, RT-1.

## Steps

1. The criterion was written before the first run (C1-C3: six sizes within 25 %; C4: lossless bit-exact; C5: AV1
   PSNR >= 30 dB, own threshold; C6: speed, indicative; C7: current commit, >= 95 % of tests).
2. Shards by rule: every 4th (cable) and every 8th (door) of 64. AV1 took about 19 s (cable) and 4 to 10 min (door)
   per episode on 2 CPUs. By the time rule in the criterion, AV1 ran only on cable shards 0, 16, 32, 48 (79 episodes)
   and door shard 0 (**4 episodes of 435**). FFV1 and HDF5 used all shards (369 and 44 episodes).
3. Build fixes: `tensorflow-metadata` 1.21 needs protobuf 5 (`cannot import name 'runtime_version'`), pinned to 1.15.0.
4. The authors' `openx_loader.py`, run unchanged, left 0-byte or cut files, because `Trajectory.close()` does not close
   the transcoded container (`fog_x/trajectory.py`, `_transcode_pickled_images`). The authors have a repair script,
   `fixing_failed_conversions.py`. Our driver calls their `process_data` and then `gc.collect()`; all files were complete.
5. The authors' `RLDSLoader.__next__` never returns the last episode; it is converted through `loader[n-1]`.
6. HDF5 was exported with the authors' `to_hdf5` from the FFV1 files (uncompressed arrays, so the source does not matter).

## Result

Full size = train split of RLDS x (converted bytes / RLDS bytes of the same shards). Sizes in GiB, as in the paper.

| Table I | Paper | Ours | Difference | Ratio RLDS/format, paper | Ours |
| --- | --- | --- | --- | --- | --- |
| Cable Routing, Robo-DM (AV1) | 0.26 | 0.273 | +5.1 % | 18.0x | 15.4x |
| Cable Routing, Robo-DM-Lossless (FFV1) | 1.67 | 1.608 | -3.7 % | 2.80x | 2.62x |
| Cable Routing, HDF5 | 7.38 | 7.102 | -3.8 % | 0.63x | 0.59x |
| Door Opening, Robo-DM (AV1, 4 episodes) | 0.10 | 0.103 | +3.2 % | 71.2x | 60.9x |
| Door Opening, Robo-DM-Lossless (FFV1) | 2.89 | 2.728 | -5.6 % | 2.46x | 2.30x |
| Door Opening, HDF5 | 35.35 | 35.732 | +1.1 % | 0.20x | 0.18x |

The paper's ratios are higher because its RLDS sizes (4.67, 7.12) equal train **plus test** in the bucket (4.216 + 0.452,
6.280 + 0.843 GiB), while the authors' conversion script takes only the train split. For the same episodes the
paper's own sizes give about 16x and 63x.

Content, decoded by the `ffmpeg` program and compared with the RLDS frames:

| | Frames | Bit-exact | PSNR mean / min | Non-image fields wrong |
| --- | --- | --- | --- | --- |
| Cable FFV1 ("lossless") | 38236 | **0** | 40.56 / 35.78 dB | 0 of 3690 |
| Door FFV1 ("lossless") | 1764 | **0** | 44.53 / 42.96 dB | 0 of 440 |
| Cable AV1 | 8144 | 0 | 31.55 / 21.29 dB | 0 of 790 |
| Door AV1 | 169 | 0 | 33.47 / 25.13 dB | 0 of 40 |

- The FFV1 streams are `yuv420p`: the colour is halved in both directions before the lossless codec. That conversion alone
  gives 40.59 and 44.61 dB on the first shards, so it explains the loss. FFV1 in RGB (`bgr0`, own ffmpeg run, images only) was
  exact on all 2373 frames of these shards, at 1.35x and 1.70x instead of 2.6x and 2.3x. As our sizes match Table I, the
  paper's "lossless" files were probably yuv420p too (not confirmed).
- **C4 is not met**, so the demo prints `[demo] RESULT: FAIL`. C1, C2, C3 and C5 are met.

Loading speed (C6), cable, authors' loaders, batch 8, 50 batches, load average 11 to 20 on 8 threads, in episodes/s: AV1 40 (cache
empty at start) and 95 (second run), FFV1 18 and 34, HDF5 83, RLDS 13. **Not a comparison with the paper**: AV1 had 79 distinct files
and FFV1 369, so its cache filled sooner; RLDS is one process against four. HDF5 was not faster than cached AV1. LeRobot (33x, 20x, 5x) was not run.

Current commit f60b3f9 (**C7 is not met**):

- Tests without benchmarks: 326 passed, 60 failed, 11 skipped, 4 modules not importable. Most failures are tests older than the code:
  names that no longer exist (`load_slice_dataset`, `NonShuffleVLALoader`, `robodm.loader.vla`, `robodm.metadata_manager`,
  `TimeManager.validate_timestamp`, module-level `tf` and `LLM`). The rest (ingestion, flatten, agent executor) were not analysed one by one.
- Reasons of 10 of the 11 skips: 4 in `test_trajectory.py` hide a failed check as "codec not available" (AV1 twice, H.265, FFV1: 0 frames
  loaded); 4 say PyArrow is not available, although it is installed; 2 are known issues noted by the authors.
- `video_codec="ffv1"` falls back to lossy H.265 with only a log warning ("ffv1 doesn't support shape"), because it asks for `rgb24`:
  door shard 0 gave 1.73 MB (37.5x), PSNR 36.48 dB, 0 exact frames.
- `video_codec="libaom-av1"`, used in the README, fails with `InvalidDataError` on a real episode written with `from_dict_of_lists` (PyAV 14.0, 14.2, 15.1; `add()` and `close()` work, see the last section);
  `libx264` works. The authors know it: `tests/test_loaders.py:53` skips it ("libaom-av1 codec has known issues with flush"). So the paper's AV1 setting could not be compared at this commit.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/BerkeleyAutomation__fog_x.git
cd BerkeleyAutomation__fog_x
docker build -t osrr/berkeleyautomation__fog_x:demo .
docker run --rm --init osrr/berkeleyautomation__fog_x:demo            # one cable shard, about 7 min
# the tables above (<data> writable by uid 1001; about 25 min each)
docker run --rm --init -v <data>:/work -e STEP=4 -e AV1_STEP=4 osrr/berkeleyautomation__fog_x:demo
docker run --rm --init -v <data>:/work -e DATASET=nyu_door_opening_surprising_effectiveness -e STEP=8 -e AV1_STEP=8 osrr/berkeleyautomation__fog_x:demo
```

Output of the default command (one shard, 20 episodes):

```
[size] AV1: RLDS/AV1 15.95x (paper 17.96x), full train split 0.264 GiB (paper 0.26), +1.6 %
[size] FFV1: 2.63x (paper 2.80x), 1.605 GiB (paper 1.67), -3.9 %      [size] HDF5: 7.141 GiB (paper 7.38), -3.2 %
[check] lossless is bit-exact: NOT MET          [check] lossy PSNR >= 30 dB: ok          [demo] RESULT: FAIL
```

## Limitations / notes

- The sizes are extrapolated from samples; the door AV1 value rests on 4 episodes.
- PyAV 12.3 was chosen by date; the paper's version is not known.
- Table I lists 3 RGB streams for Cable Routing; the dataset has 4, and all 4 were converted.
- Written by Claude Opus 5.6 (Anthropic).

## Reviewer note (2026-12-27)

The train and test sizes were summed again from the bucket listing (4.216 + 0.452 and 6.280 + 0.843 GiB; the bucket holds the door dataset twice,
one copy counted). `ffprobe` shows `ffv1, yuv420p` in the first file of each dataset; the paper's code sets no pixel format for FFV1. The decoded frames were not compared again.

## Test of this branch (2026-12-27)

The demo was repeated on a second computer (image built again, PyAV 12.3 for the paper's code and 14.2 for the current code, no GPU,
3 CPU cores and 24 GB of memory per container, `WORKERS=3`), with the same shards. A run with more door episodes for AV1 (`AV1_STEP=2`) was
stopped, because it was too slow on the shared computer. New in this branch: the mode `ffv1rgb`, a check of
what the current code stores, and `docker/suggested_fixes.patch`. The criteria are unchanged.

| Table I (GiB) | Paper | First computer | Second computer |
| --- | --- | --- | --- |
| Cable, AV1 (79 episodes) | 0.26 | 0.273 | 0.273 |
| Cable, FFV1 / HDF5 (369 episodes) | 1.67 / 7.38 | 1.608 / 7.102 | 1.608 / 7.102 |
| Door, AV1 (4 episodes) | 0.10 | 0.103 | 0.101 |
| Door, FFV1 / HDF5 (44 episodes) | 2.89 / 35.35 | 2.728 / 35.732 | 2.728 / 35.732 |

The lossless check gives the same result: 0 of 38236 and 0 of 1764 frames are exact, so the demo ends with `RESULT: FAIL`.

Default command, from a fresh clone of this branch (one cable shard, 20 episodes, 11 minutes with 2 workers): AV1 0.265 GiB (+1.8 %), FFV1 1.604 GiB (-3.9 %), HDF5 7.141 GiB
(-3.2 %), lossless not met, `RESULT: FAIL`; the exit code is 0. `docker/suggested_fixes.patch` applies with `git apply` inside the image. After this run only the
print of an empty size in `docker/check.py` was changed; the image was built again and the AV1 row of the current code repeated.

**FFV1 in RGB, with the paper's code.** With `stream.pix_fmt = "bgr0"` for the FFV1 streams (`docker/check.py`, `store_ffv1_as_rgb`) all
38236 and 1764 frames are exact. The size grows from 1.61 to 3.26 GiB (cable) and from 2.73 to 3.74 GiB (door), for the full train split.

**Current code (f60b3f9)**, first shard of each dataset, written with `from_dict_of_lists` and read with `load()`:

| `video_codec` | Stored as | Cable: size, exact frames of 2204 | Door: size, exact frames of 169 |
| --- | --- | --- | --- |
| `"ffv1"` | HEVC, yuv420p | 3.03 MB, 0 | 1.73 MB, 0 |
| `"rawvideo"` | HEVC, yuv420p | 3.03 MB, 0 | 1.73 MB, 0 |
| `{"<feature>": "rawvideo"}` for each image | pickled arrays | 110.76 MB, 2204 | 351.07 MB, 169 |
| `"libaom-av1"` | - | `InvalidDataError` in 20 of 20 episodes | error in 3 of 4 episodes, 0 frames in the other |
| with the patch: `"ffv1"` | FFV1, bgr0 | 50.03 MB, 2204 | 38.81 MB, 169 |
| with the patch: `"rawvideo"` | pickled arrays | 110.76 MB, 2204 | 351.07 MB, 169 |
| with the patch: `"libaom-av1"` | AV1, yuv420p | 4.45 MB, all loaded, 34.60 dB | 2.51 MB, all loaded, 38.90 dB |

- `ffv1` asks for `rgb24`, which is not among the formats of FFmpeg's FFV1 encoder; `rawvideo` is not an image codec, so the automatic choice
  (`libx265`) is taken, without a message.
- `libaom-av1` works with `add()` and `close()`. It fails with `from_dict_of_lists` and `from_list_of_dicts`: `PacketInfo` keeps only the bytes of a
  packet, and the AV1 header, which the encoder attaches to the packet as side data, is lost. The same happens in PyAV alone when a packet is rebuilt from its bytes.
- The PyAV wheels from 17.0 on have no `libaom-av1` encoder (15.1 and 16.0 have it). `pyproject.toml` asks for `av>=14.0.0`; with PyAV 17.1, `video_codec="libaom-av1"` stores
  HEVC, with a warning in the log. `ffv1` and `rawvideo` behave as in the table, without and with the patch (synthetic images, 12 frames).
- `libx265` files with 1 or 2 frames were often read back with 0 frames (300 loads each: 250 and 35 wrong loads; from 3 frames on, none). The patch does not change this
  behaviour, which was not analysed. It explains why the number of skipped tests changes from run to run.

**Truncated files and `gc.collect()`**: only in the paper's commit. The current `transcode_container` closes its output.

**Loader**: the current `robodm/loader/rlds.py` still returns 19 of the 20 episodes of the first cable shard (20 with the patch). With `shuffling=False`, `get_batch()`
returned the same 4 episodes in each of 4 batches (`batch_size=4`), because `self.ds.take()` starts again at the first episode; the patch does not change this.

**Tests**: 328 passed, 60 failed, 9 skipped, 4 modules not importable. With the newest packages (PyAV 17.1, NumPy 2.2.6, Ray 2.60.1, PyArrow 25.0.1, pandas 2.3.3, pytest 9.2)
the same 60 tests and 4 modules fail, so the versions are not the cause. Groups:

- 36 tests and the 4 modules use names that no longer exist: `tf` and `tfds` in `robodm.loader.rlds` (20), `LLM` in `robodm.agent` (8),
  `TimeManager.validate_timestamp` (7), `_image_to_base64` (1); `load_slice_dataset`, `NonShuffleVLALoader`, `robodm.loader.vla`, `robodm.metadata_manager`.
- 6 tests write `temp_dir / "name"`, but the fixture returns a string.
- 4 tests of `robodm/utils/flatten.py`: `data_to_tf_schema` stops for keys with more than one `/`, and `_flatten` for numeric keys.
- 14 others (agent executor, ingestion, tool registration), not analysed one by one.
- `test_next_stop_iteration` and `test_full_iteration_cycle` expect the last episode, but they stop before that point. With `tf` and `tfds` at module level (a trial), 17 of the
  22 tests of this file still fail, most of them because the mocked dataset cannot be iterated.
- With the patch: 331 passed and the same 60 failures. Two expected values in `tests/test_shape_codec_logic.py` had to change (`bgr0` for FFV1; FFV1 instead of
  `rawvideo` for an RGB image with odd size), because FFV1 can now be chosen.

Corrections to the text above: `tensorflow-metadata` had to be pinned only for our combination of versions, and Pillow is optional in `robodm/agent` (it has a substitute);
only a test imports it directly. Neither is a problem of the current code.
