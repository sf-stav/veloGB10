#!/usr/bin/env python3
"""Build `vision_tower_bf16.safetensors` for an EXL3 pack of Qwen4-35B-A3B.

The EXL3 conversion keeps `vision_config` in `config.json` but drops the 333 `model.visual.*`
bf16 tensors, so the pack serves text only. `vision_tower.rs` prefers a single file named
`vision_tower_bf16.safetensors` beside the pack, holding those tensors under their original
names — this script builds it from the upstream shards that the safetensors index names.

    python tools/build_vision_tower.py --pack ~/models/Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8

Only the shards that actually carry `model.visual.*` are fetched (4 of 33 for this model). The
tensors are copied verbatim and stay bf16: a bf16 tower alongside EXL3 text is the supported
shape, and there is nothing to quantise.
"""
import argparse
import json
import os
import subprocess
import sys

UPSTREAM = "Qwen/Qwen4-35B-A3B"
HF = "https://huggingface.co"


def shards_with_visual(dl_dir):
    """Shard filenames holding at least one model.visual.* tensor, from the upstream index."""
    idx = os.path.join(dl_dir, "model.safetensors.index.json")
    if not os.path.exists(idx):
        os.makedirs(dl_dir, exist_ok=True)
        print("fetch index", flush=True)
        subprocess.run(["curl", "-sL", "--retry", "3", "-o", idx,
                        f"{HF}/{UPSTREAM}/raw/main/model.safetensors.index.json"], check=True)
    weight_map = json.load(open(idx))["weight_map"]
    vis = {k: v for k, v in weight_map.items() if k.startswith("model.visual.")}
    if not vis:
        sys.exit("the upstream index has no model.visual.* tensors — wrong base model?")
    shards = sorted(set(vis.values()))
    print("visual tensors: %d across %d shard(s): %s" % (len(vis), len(shards), ", ".join(shards)),
          flush=True)
    return shards


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, help="the EXL3 pack directory to write into")
    ap.add_argument("--scratch", default="/tmp/q4vis", help="where the upstream shards are kept")
    ap.add_argument("--out", default="vision_tower_bf16.safetensors",
                    help="output filename inside --pack (the loader's default)")
    ap.add_argument("--keep-shards", action="store_true",
                    help="keep the downloaded shards (~8.5 GB) instead of removing them")
    a = ap.parse_args()

    from safetensors.torch import load_file, save_file

    out_path = os.path.join(a.pack, a.out)
    shards = shards_with_visual(a.scratch)

    for s in shards:
        p = os.path.join(a.scratch, s)
        if os.path.exists(p) and os.path.getsize(p) > 1_000_000_000:
            print("have", s, os.path.getsize(p), flush=True)
            continue
        print("fetch", s, flush=True)
        subprocess.run(["curl", "-sL", "--retry", "3", "-C", "-", "-o", p,
                        f"{HF}/{UPSTREAM}/resolve/main/{s}?download=true"], check=True)
        if os.path.getsize(p) < 1000:
            sys.exit("fetch failed: %s" % s)

    out = {}
    for s in shards:
        t = load_file(os.path.join(a.scratch, s))       # mmap: no full copy in RAM
        out.update({k: v.contiguous() for k, v in t.items() if k.startswith("model.visual.")})
        del t
        print("collected so far:", len(out), flush=True)

    dtypes = {str(v.dtype) for v in out.values()}
    print("tensors: %d, dtypes: %s" % (len(out), dtypes), flush=True)
    if not dtypes <= {"torch.bfloat16"}:
        print("WARNING: expected bf16 only — the loader is written for the bf16 tower", flush=True)

    save_file(out, out_path, metadata={"format": "pt"})
    print("wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6), flush=True)

    if not a.keep_shards:
        for s in shards:
            try:
                os.remove(os.path.join(a.scratch, s))
            except OSError:
                pass
        print("removed the downloaded shards (--keep-shards to keep them)", flush=True)


if __name__ == "__main__":
    main()
