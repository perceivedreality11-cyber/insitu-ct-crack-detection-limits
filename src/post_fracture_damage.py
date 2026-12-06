"""Void and dark-voxel fractions below the fracture surface of each half, per ligament, at full resolution.

The ligaments are labelled as in the in situ volumes ("right" = larger in situ column, i.e. the
right-hand ligament of Fig. 5a). The orientation of each half relative to the in situ volumes is
given by --width-sign (+1 or -1; found by correlating the fracture-surface relief of the half with
the gap between the halves in window w02 of scan 0008, see Supplementary Note S7).

For every half the script uses the outputs of fracture_surface.py (results_fracture_v2): the height
map, the footprint and the reference slice. The full-resolution volume is read in chunks of slices;
for every voxel of the footprint (eroded by --erode-mm) its depth below the local fracture surface
is computed, and the fractions of
  - void voxels (Gaussian-smoothed value below the Otsu threshold of fracture_surface.py), and
  - dark voxels (below --dark-frac times the local material level, a crack-sensitive measure)
are accumulated in depth bands for each ligament (0.35-1.5 mm from the hole axis, both sides).

Usage:
    python post_fracture_damage.py --vol <FdkRecon-ushort-XxYxZ.raw> --label 301-110kV \
        --fracture-dir results_fracture_v2 --width-sign -1 --out results_post_fracture
Output: <label>_depth_profile.csv, <label>_layers.png
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", help="path to FdkRecon-ushort-XxYxZ.raw")
    ap.add_argument("--find-root", help="instead of --vol: folder searched for a sub-folder whose name contains --find-key")
    ap.add_argument("--find-key", help="e.g. 301-110kv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--fracture-dir", required=True)
    ap.add_argument("--width-sign", type=int, choices=(-1, 1), required=True,
                    help="+1: in situ right ligament = height-map rows above the groove line; -1: below")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-depth-mm", type=float, default=3.0)
    ap.add_argument("--band-mm", type=float, default=0.1)
    ap.add_argument("--erode-mm", type=float, default=0.13)
    ap.add_argument("--lig-mm", type=float, nargs=2, default=(0.35, 1.5), help="distance range from the hole axis")
    ap.add_argument("--dark-frac", type=float, default=0.8)
    ap.add_argument("--chunk", type=int, default=48)
    a = ap.parse_args()
    if not a.vol:
        import os
        hits = [str(Path(dp) / f) for dp, _, fn in os.walk(a.find_root) for f in fn
                if a.find_key.lower() in Path(dp).name.lower() and f.startswith("FdkRecon-ushort-") and f.endswith(".raw")]
        if len(hits) != 1:
            raise SystemExit(f"expected one volume for {a.find_key}, found {hits}")
        a.vol = hits[0]
        print("volume:", a.vol, flush=True)

    from scipy import ndimage as ndi
    import fracture_surface as fs
    import fracture_mate as fm
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = Path(a.fracture_dir)
    st = json.loads((d / f"{a.label}_stats.json").read_text(encoding="utf-8"))
    H = np.load(d / f"{a.label}_height_mm.npy")
    F = np.load(d / f"{a.label}_footprint_bin2.npy").astype(bool) & np.isfinite(H)
    vb = float(st["height_map_grid_mm"]); vox = float(st["voxel_mm"])
    za, zb = st["read_region_slices"]; r0, r1 = st["crop_rows"]; c0, c1 = st["crop_cols"]
    z_full = st["reference_slice"]; end = st["fracture_end"]; thr = float(st["binned_threshold"])
    step = 1 if end == "low" else -1
    zref_b = (z_full - za) / 2.0
    # surface slice (full resolution) per binned column
    if end == "low":
        ztop_b = zref_b - H / vb
    else:
        ztop_b = zref_b + H / vb
    ztop = za + 2.0 * ztop_b + 0.5
    # ligaments on the binned grid
    k, b, _ = fm.find_groove(H, ndi.binary_erosion(F, iterations=15), vb)
    gy, gx = np.mgrid[:H.shape[0], :H.shape[1]]
    dist = (gy - (k * gx + b)) / np.sqrt(1 + k * k) * vb
    Fe = ndi.binary_erosion(F, iterations=max(1, int(round(a.erode_mm / vb))))
    lo, hi = a.lig_mm
    lig = {"right": Fe & (a.width_sign * dist > lo) & (a.width_sign * dist < hi),
           "left": Fe & (-a.width_sign * dist > lo) & (-a.width_sign * dist < hi)}
    # upsample to the full-resolution crop
    up = lambda m: np.repeat(np.repeat(m, 2, 0), 2, 1)[: r1 - r0, : c1 - c0]
    ztop_f = up(np.nan_to_num(ztop, nan=-1e9))
    ligf = {n: up(m) for n, m in lig.items()}
    V, _ = fs.open_volume(a.vol)
    nb = int(round(a.max_depth_mm / a.band_mm))
    acc = {n: np.zeros((nb, 3)) for n in ligf}               # voxels, void, dark
    zs_surf = ztop_f[np.isfinite(ztop_f) & (ztop_f > -1e8)]
    z_first = int(np.floor(zs_surf.min())) if end == "low" else int(np.ceil(zs_surf.max()))
    depth_slices = int(np.ceil(a.max_depth_mm / vox)) + int(np.ptp(zs_surf)) + 2
    zlist = list(range(z_first, z_first + step * depth_slices, step))
    zlist = [z for z in zlist if 0 <= z < V.shape[0]]
    pad = 6
    for i0 in range(0, len(zlist), a.chunk):
        zz = zlist[max(0, i0 - pad): i0 + a.chunk + pad]
        blk = np.stack([np.asarray(V[z, r0:r1, c0:c1], np.float32) for z in zz])
        sm = ndi.gaussian_filter(blk, 1.4)                   # comparable to the binned sigma 0.7
        mat = sm > thr
        loc = ndi.gaussian_filter(np.where(mat, sm, 0), (2, 8, 8)) / np.maximum(ndi.gaussian_filter(mat.astype(np.float32), (2, 8, 8)), 1e-3)
        void = ~mat; dark = sm < a.dark_frac * loc
        keep = slice(i0 - max(0, i0 - pad), i0 - max(0, i0 - pad) + min(a.chunk, len(zlist) - i0))
        for j, z in enumerate(zz[keep], start=keep.start):
            dep = (z - ztop_f) * step * vox
            ok = dep >= 0
            band = np.floor(dep / a.band_mm).astype(int)
            for n, m in ligf.items():
                s = m & ok & (band < nb)
                if not s.any():
                    continue
                bs = band[s]
                acc[n][:, 0] += np.bincount(bs, minlength=nb)
                acc[n][:, 1] += np.bincount(bs, weights=void[j][s].astype(float), minlength=nb)
                acc[n][:, 2] += np.bincount(bs, weights=dark[j][s].astype(float), minlength=nb)
        print(f"{a.label}: slices {zz[keep.start]}-{zz[keep.stop - 1]} done", flush=True)
    rows = []
    for n, A in acc.items():
        for i in range(nb):
            if A[i, 0] > 0:
                rows.append(dict(ligament=n, depth_from_mm=round(i * a.band_mm, 3), depth_to_mm=round((i + 1) * a.band_mm, 3),
                                 voxels=int(A[i, 0]), void_pct=100 * A[i, 1] / A[i, 0], dark_pct=100 * A[i, 2] / A[i, 0]))
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(out / f"{a.label}_depth_profile.csv", index=False, encoding="utf-8-sig")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for n, c in (("right", "C3"), ("left", "C0")):
            s = df[df.ligament == n]; x = 0.5 * (s.depth_from_mm + s.depth_to_mm)
            ax[0].plot(x, s.void_pct, "o-", ms=3, color=c, label=n); ax[1].plot(x, s.dark_pct, "o-", ms=3, color=c, label=n)
        ax[0].set_ylabel("void voxels (%)"); ax[1].set_ylabel(f"voxels below {a.dark_frac} x local material (%)")
        for x_ in ax: x_.set_xlabel("depth below fracture surface (mm)"); x_.legend()
        fig.suptitle(a.label); fig.tight_layout(); fig.savefig(out / f"{a.label}_depth_profile.png", dpi=130)
    except Exception as e:
        print("plot skipped:", e)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
