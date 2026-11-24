#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export_slab.py
Writes a few slabs of two window volumes as compact files (float16 .npy), so that the analysis
mask can be redesigned and tested on the real data outside this PC. Read-only for results_v3.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import analyze_windows as aw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"results_v3")
    ap.add_argument("--tags", nargs="+", default=["0006_0_w02_p0490-1046", "0007_0_w02_p0295-0851"])
    ap.add_argument("--slabs", type=int, nargs="+", default=[270, 414, 570], help="first slice of each slab")
    ap.add_argument("--n", type=int, default=64, help="slices per slab")
    ap.add_argument("--out", default=r"results_mask/slabs")
    args = ap.parse_args()
    folder, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    meta = dict(mu_range=mu_range, slabs={})
    for tag in args.tags:
        v, info = aw.load_volume(folder, tag, mu_range)
        z0 = info["slices"][0]
        meta["voxel_mm"] = info["voxel_mm"]
        for s in args.slabs:
            a = s - z0
            np.save(out / f"{tag}_z{s}.npy", v[a:a + args.n].astype(np.float16))
            meta["slabs"][f"{tag}_z{s}"] = dict(first_slice=s, n=args.n)
        # middle slice (the one the mask threshold is taken from) at full precision
        np.save(out / f"{tag}_mid.npy", v[v.shape[0] // 2].astype(np.float32))
        meta["slabs"][f"{tag}_mid"] = dict(first_slice=z0 + v.shape[0] // 2, n=1)
        print(tag, "done", flush=True)
        del v
    (out / "slabs.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
