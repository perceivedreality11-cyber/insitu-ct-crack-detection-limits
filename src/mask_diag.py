#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
mask_diag.py
Diagnosis of the analysis mask used by analyze_windows.py / crack_pod.py.

The difference analysis evaluates only ~15 000 of ~110 000 specimen voxels per slice.
This script finds out which step removes the rest and tests alternative masks:

  current : Otsu body -> erosion (4) -> remove a 6-voxel band around ALL voxels brighter than
            the 95th percentile of the middle slice (sm > p95)
  near    : as current, but the bright band is built only from bright voxels lying within
            --depth voxels of the specimen surface (outer faces and hole wall), i.e. the
            bright near-surface layer; bright voxels deep inside the material are kept
  near3   : as 'near' with a 3-voxel band

For every mask it reports voxels per slice and the noise of the registered difference
(0007_w02 - 0006_w02 by default) inside the mask, so that a larger mask is accepted only
if it does not bring in noisier or artefact-prone material.

Nothing is changed in the existing results. Output: --out (default results_mask).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import analyze_windows as aw


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


def mad_sigma(x):
    if x.size < 50:
        return float("nan")
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def components(ref, erode, band, depth):
    """Body, eroded body, bright voxels, in-plane depth below the surface and the masks."""
    from scipy import ndimage as ndi
    sm = ndi.gaussian_filter(ref, 2.0)
    mid = sm[sm.shape[0] // 2]
    p1, p95 = np.percentile(mid, [1, 95])
    t_otsu = float(aw.otsu(mid[(mid > p1) & (mid < p95)]))
    raw = sm > t_otsu
    lab, n = ndi.label(raw)
    if n > 1:
        sizes = ndi.sum(raw, lab, index=np.arange(1, n + 1))
        raw = np.isin(lab, np.arange(1, n + 1)[sizes >= 0.05 * sizes.max()])
    body = np.stack([ndi.binary_fill_holes(m) for m in raw])
    eroded = ndi.binary_erosion(body, iterations=erode)
    bright = sm > p95
    # in-plane distance (voxels) from the specimen surface; the through-hole is outside the body,
    # so the hole wall counts as a surface
    dist = np.stack([ndi.distance_transform_edt(b).astype(np.float32) for b in body])
    st = np.ones((1, 3, 3))
    band_all = ndi.binary_dilation(bright, structure=st, iterations=band) if band > 0 else bright
    near_bright = bright & (dist <= depth)
    band_near = ndi.binary_dilation(near_bright, structure=st, iterations=band) if band > 0 else near_bright
    band_near3 = ndi.binary_dilation(near_bright, structure=st, iterations=3)
    masks = dict(current=eroded & ~band_all, near=eroded & ~band_near, near3=eroded & ~band_near3)
    levels = dict(p1=float(p1), otsu=float(t_otsu), p95=float(p95),
                  material_median_mid=float(np.median(mid[mid > t_otsu])))
    return sm, body, eroded, bright, dist, masks, levels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=r"results_v3")
    ap.add_argument("--ref", default="0006_0_w02_p0490-1046")
    ap.add_argument("--tgt", default="0007_0_w02_p0295-0851")
    ap.add_argument("--out", default=r"results_mask")
    ap.add_argument("--erode", type=int, default=4)
    ap.add_argument("--coat-band", type=int, default=6)
    ap.add_argument("--depth", type=float, default=25.0, help="max depth (voxels) of the bright near-surface layer")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--core", type=int, nargs=2, default=(200, 700))
    ap.add_argument("--show", type=int, nargs="*", default=[300, 446, 600], help="slices shown in the figure")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    ref, info = aw.load_volume(folder, args.ref, mu_range)
    z_first = info["slices"][0]
    vox = float(info["voxel_mm"])
    log(f"reference {args.ref}: {ref.shape}, slices {info['slices']}")
    sm, body, eroded, bright, dist, masks, levels = components(ref, args.erode, args.coat_band, args.depth)
    log(f"levels: {levels}")

    tgt, _ = aw.load_volume(folder, args.tgt, mu_range)
    log(f"registering {args.tgt} to {args.ref} ...")
    reg, _ = aw.register_blockwise(ref, tgt, args.block)
    D = reg - ref
    del reg, tgt

    z = z_first + np.arange(ref.shape[0])
    core = (z >= args.core[0]) & (z <= args.core[1])
    per = lambda m: m.reshape(m.shape[0], -1).sum(1)
    prof = dict(slice=z.tolist(), body=per(body).tolist(), eroded=per(eroded).tolist(),
                bright_in_body=per(bright & body).tolist(), **{f"mask_{k}": per(m).tolist() for k, m in masks.items()})

    # where are the bright voxels? depth histogram (core slices)
    bc = bright & body & core[:, None, None]
    dd = dist[bc]
    depth_hist = {f"{a}-{b}": int(((dd > a) & (dd <= b)).sum())
                  for a, b in [(0, 5), (5, 10), (10, 15), (15, 25), (25, 40), (40, 80), (80, 1e9)]}

    # noise of the difference inside each mask, in the core; and in what the 'near' mask adds
    res = {}
    for k, m in masks.items():
        mc = m & core[:, None, None]
        res[k] = dict(voxels_core=int(mc.sum()),
                      fraction_of_body_core=float(mc.sum() / max((body & core[:, None, None]).sum(), 1)),
                      sigma_D=mad_sigma(D[mc]), median_D=float(np.median(D[mc])))
    added = masks["near"] & ~masks["current"] & core[:, None, None]
    res["added_by_near"] = dict(voxels_core=int(added.sum()), sigma_D=mad_sigma(D[added]),
                                median_D=float(np.median(D[added])) if added.any() else None)
    # noise versus depth below the surface (eroded body, outside any bright band)
    nd = []
    for a, b in [(4, 8), (8, 12), (12, 20), (20, 30), (30, 50), (50, 80), (80, 1e9)]:
        sel = eroded & core[:, None, None] & (dist > a) & (dist <= b)
        nd.append(dict(depth_vox=f"{a}-{b}", voxels=int(sel.sum()), sigma_D=mad_sigma(D[sel]),
                       bright_fraction=float((bright & sel).sum() / max(sel.sum(), 1))))
    summary = dict(reference=args.ref, target=args.tgt, voxel_mm=vox, levels=levels, erode=args.erode,
                   coat_band=args.coat_band, depth=args.depth,
                   expected_section_voxels=float(4.125 * 3.934 / vox ** 2),
                   body_voxels_per_slice_core_median=float(np.median(np.array(prof["body"])[core])),
                   bright_depth_histogram_core=depth_hist, masks=res, noise_vs_depth=nd)
    (out / "mask_diag.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(prof).to_csv(out / "mask_profile.csv", index=False)
    log(json.dumps(summary, indent=1))

    fig, ax = plt.subplots(figsize=(9, 4))
    for k in ["body", "eroded", "mask_current", "mask_near", "mask_near3"]:
        ax.plot(prof["slice"], prof[k], lw=0.9, label=k)
    ax.set_xlabel("slice"); ax.set_ylabel("voxels per slice"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "mask_profile.png", dpi=130); plt.close(fig)

    mid = sm[sm.shape[0] // 2]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(mid.ravel(), 300, color="0.4")
    for k in ["p1", "otsu", "p95"]:
        ax.axvline(levels[k], color="C3" if k == "p95" else "C0", lw=1); ax.text(levels[k], ax.get_ylim()[1] * 0.9, k, fontsize=8)
    ax.set_xlabel("smoothed attenuation, middle slice (1/mm)"); ax.set_yscale("log")
    fig.tight_layout(); fig.savefig(out / "middle_slice_histogram.png", dpi=130); plt.close(fig)

    shown = [s for s in args.show if z_first <= s < z_first + ref.shape[0]]
    fig, ax = plt.subplots(len(shown), 3, figsize=(13, 4.2 * len(shown)), squeeze=False)
    lo, hi = np.percentile(ref[ref.shape[0] // 2], [1, 99.5])
    for i, s in enumerate(shown):
        k = s - z_first
        g = np.clip((ref[k] - lo) / (hi - lo), 0, 1)
        for j, name in enumerate(["current", "near", "near3"]):
            rgb = np.dstack([g] * 3)
            excl = body[k] & ~masks[name][k]
            rgb[excl] = 0.45 * rgb[excl] + 0.55 * np.array([1.0, 0.15, 0.15])
            ax[i, j].imshow(rgb, interpolation="nearest")
            ax[i, j].set_title(f"slice {s}, mask '{name}': {masks[name][k].sum()} / {body[k].sum()} voxels "
                               f"(red = excluded)", fontsize=8)
            ax[i, j].axis("off")
    fig.tight_layout(); fig.savefig(out / "mask_slices.png", dpi=110); plt.close(fig)
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
