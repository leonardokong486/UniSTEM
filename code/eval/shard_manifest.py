#!/usr/bin/env python3
"""Split a JSON manifest into N shards (round-robin) for multi-GPU parallel eval."""
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 4:
        print("usage: shard_manifest.py <manifest.json> <num_shards> <out_dir>", file=sys.stderr)
        sys.exit(2)
    manifest_path, num_shards, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    data = json.loads(Path(manifest_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shards = [[] for _ in range(num_shards)]
    for i, item in enumerate(data):
        shards[i % num_shards].append(item)
    for i, shard in enumerate(shards):
        (out / f"shard_{i}.json").write_text(json.dumps(shard))
        print(f"shard_{i}: {len(shard)} samples")
    print(f"total: {len(data)} samples -> {num_shards} shards")


if __name__ == "__main__":
    main()
