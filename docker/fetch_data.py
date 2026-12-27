"""Download selected train shards of an Open X-Embodiment dataset (public, no login).

usage: fetch_data.py <data_dir> <dataset> <shard step> [<max shards>]
"""
import os
import sys

import requests

BASE = "https://storage.googleapis.com/gresearch/robotics"


def fetch(url, path):
    if os.path.exists(path):
        return
    with requests.get(url, stream=True, timeout=60) as reply:
        reply.raise_for_status()
        with open(path + ".part", "wb") as out:
            for block in reply.iter_content(1 << 20):
                out.write(block)
    os.rename(path + ".part", path)


def main():
    root, name, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    folder = os.path.join(root, name, "0.1.0")
    os.makedirs(folder, exist_ok=True)
    files = ["dataset_info.json", "features.json"]
    files += [f"{name}-train.tfrecord-{i:05d}-of-00064"
              for i in list(range(0, 64, step))[:limit]]
    for item in files:
        fetch(f"{BASE}/{name}/0.1.0/{item}", os.path.join(folder, item))
    print(f"[data] {name}: {len(files) - 2} shards in {folder}")


if __name__ == "__main__":
    main()
