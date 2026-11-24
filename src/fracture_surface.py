#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fracture_surface.py  (version 2)
Fracture-surface height map of one broken half from a room-temperature CT volume
(headerless uint16 raw, file name '...ushort-XxYxZ.raw', voxel size from
Reconstruct.txt 'VoxelDis' in the same folder).

Steps
  1. coarse pass (every 8th slice, 4x subsampled, Gaussian sigma 1): air/material threshold
     by Otsu on values below the 95th percentile (the bright edge/streak tail is excluded);
     specimen area along z; the fracture end is the end where the specimen stops inside
     the field of view. The free end is the outermost slice that still holds more than
     --free-frac of the maximum cross-section, so tall protrusions are kept.
  2. reference slice: walking from the free end into the solid, the first slice where the
     filled cross-section area reaches a local plateau (the neck section); footprint F =
     filled material mask there, eroded by --edge voxels to exclude the side walls.
  3. the fracture region (free end - margin ... reference + margin) is read, 2x2x2 binned
     and kept in memory. Material = Gaussian(sigma 0.7) > Otsu threshold (values below the
     95th percentile). The specimen body is the 3-D connected component (26-connectivity)
     that fills the bulk end of the region; detached debris is excluded, internal pores do
     not interrupt the surface.
  4. height map = outermost body voxel in each column of F (positive toward the free end,
     zero at the reference slice); plane fit; residual roughness Sa, Sq, robust Sz
     (99.5-0.5 percentile), developed-area ratio Sdr; area fractions above / below given
     residual heights; figures and check overlays.
Height maps are on the 2x-binned grid (2 x voxel). Features below ~2 binned voxels are
not resolved.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


def otsu(x):
    h, e = np.histogram(x, 512)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def otsu_no_tail(v):
    v = v[v > 0]
    p95 = np.percentile(v, 95)
    return otsu(v[v < p95])


def open_volume(path):
    m = re.search(r"(\d+)x(\d+)x(\d+)\.raw$", Path(path).name)
    if not m:
        raise SystemExit("file name must end with XxYxZ.raw")
    X, Y, Z = (int(v) for v in m.groups())
    size = Path(path).stat().st_size
    if size != X * Y * Z * 2:
        raise SystemExit(f"file size {size} != {X}*{Y}*{Z}*2 (header present?)")
    vox = None
    rt = Path(path).parent / "Reconstruct.txt"
    if rt.exists():
        t = rt.read_text(encoding="latin-1")
        mm = re.search(r"^VoxelDis=([\d.]+)", t, re.M)
        if mm:
            vox = float(mm.group(1))
    return np.memmap(path, dtype="<u2", mode="r", shape=(Z, Y, X)), vox


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vol", required=True, help="path to FdkRecon-ushort-XxYxZ.raw")
    ap.add_argument("--label", required=True, help="name used for output files, e.g. 301-110kV")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voxel", type=float, help="voxel size in mm (default: VoxelDis from Reconstruct.txt)")
    ap.add_argument("--end", choices=("auto", "low", "high"), default="auto",
                    help="which z end of the volume holds the fracture surface")
    ap.add_argument("--free-frac", type=float, default=0.005,
                    help="free end = outermost slice with more than this fraction of the max area")
    ap.add_argument("--edge", type=int, default=25, help="footprint erosion (full-res voxels) to exclude side walls")
    ap.add_argument("--depth-mm", type=float, default=3.5, help="max distance free end -> reference (mm)")
    ap.add_argument("--plateau-mm", type=float, default=0.3, help="look-ahead distance for the area plateau (mm)")
    ap.add_argument("--plateau-tol", type=float, default=0.02, help="relative area tolerance for the plateau")
    ap.add_argument("--margin", type=int, default=40, help="extra full-res slices read beyond both ends")
    ap.add_argument("--heights-mm", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.5],
                    help="report area fractions with |residual| above these heights")
    args = ap.parse_args()

    from scipy import ndimage as ndi
    import tifffile
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    V, vox = open_volume(args.vol)
    vox = args.voxel or vox
    if not vox:
        raise SystemExit("voxel size unknown: pass --voxel")
    Z, Y, X = V.shape
    log(f"{args.label}: volume Z,Y,X = {Z},{Y},{X}; voxel {vox * 1000:.3f} um")

    # 1. coarse pass -------------------------------------------------------------------
    zs = np.arange(0, Z, 8)
    coarse = np.stack([ndi.gaussian_filter(np.asarray(V[z, ::4, ::4], np.float32), 1.0) for z in zs])
    thr_c = otsu_no_tail(coarse)
    area = (coarse > thr_c).mean(axis=(1, 2))
    big = area > 0.2 * area.max()
    lo, hi = int(zs[np.argmax(big)]), int(zs[len(big) - 1 - np.argmax(big[::-1])])
    log(f"coarse threshold {thr_c:.1f}; main specimen body in slices {lo}-{hi} of 0-{Z - 1}")
    if args.end == "auto":
        free_low, free_high = lo > 16, hi < Z - 17
        if free_low != free_high:
            end = "low" if free_low else "high"
        else:
            i_lo, i_hi = np.argmax(big), len(big) - 1 - np.argmax(big[::-1])
            med = np.median(area[big])
            def ramp(seq):
                k = 0
                while k < len(seq) and seq[k] < 0.9 * med:
                    k += 1
                return k
            end = "low" if ramp(area[i_lo:]) >= ramp(area[:i_hi + 1][::-1]) else "high"
            log("WARNING: fracture end ambiguous; chose by area ramp - check the overlay figures")
    else:
        end = args.end
    step = 1 if end == "low" else -1            # direction from the free end into the solid
    present = np.where(area > args.free_frac * area.max())[0]
    z_free = int(zs[present.min()]) if end == "low" else int(zs[present.max()])
    z_free = int(np.clip(z_free - step * 8, 0, Z - 1))
    log(f"fracture end: {end}; outermost material near slice {z_free}")

    # 2. reference slice (first area plateau from the free end) ---------------------------
    filled = np.array([ndi.binary_fill_holes(c > thr_c).sum() for c in coarse], float)
    order = np.arange(len(zs)) if end == "low" else np.arange(len(zs))[::-1]
    i_free = int(np.argmin(np.abs(zs[order] - z_free)))
    look = max(3, int(round(args.plateau_mm / vox / 8)))
    z_full = None
    for j in range(i_free, len(order) - look):
        a = filled[order[j]]
        if a > 0.2 * filled.max() and a >= (1 - args.plateau_tol) * filled[order[j + 1:j + 1 + look]].max():
            z_full = int(zs[order[j]]); break
    if z_full is None:
        raise SystemExit("could not find a plateau of the cross-section area; use --depth-mm/--end")
    z_full = int(np.clip(z_full + step * 8, 0, Z - 1))
    depth = int(round(args.depth_mm / vox))
    if abs(z_full - z_free) > depth:
        z_full = z_free + step * depth
        log(f"reference depth limited by --depth-mm to slice {z_full}")
    if abs(z_full - z_free) * vox > 2.0:
        log(f"WARNING: reference slice is {abs(z_full - z_free) * vox:.2f} mm from the free end; "
            "check that the footprint is the neck section")
    ref = ndi.gaussian_filter(np.asarray(V[z_full], np.float32), 1.0) > thr_c
    lab, n = ndi.label(ref)
    if n > 1:
        sizes = ndi.sum(ref, lab, np.arange(1, n + 1)); ref = lab == (np.argmax(sizes) + 1)
    ref = ndi.binary_fill_holes(ref)
    Ffull = ndi.binary_erosion(ref, iterations=args.edge)
    log(f"reference slice {z_full}; footprint {Ffull.sum() * vox * vox:.3f} mm2 after {args.edge}-voxel erosion")

    # 3. binned fracture region and 3-D body -------------------------------------------------
    ys, xs = np.nonzero(ref)
    r0, r1 = max(0, ys.min() - 20), min(Y, ys.max() + 21)
    c0, c1 = max(0, xs.min() - 20), min(X, xs.max() + 21)
    r1 -= (r1 - r0) % 2; c1 -= (c1 - c0) % 2
    za, zb = sorted([z_free - step * args.margin, z_full + step * args.margin])
    za, zb = max(0, za), min(Z, zb)
    zb -= (zb - za) % 2
    t0 = time.time()
    crop = np.empty(((zb - za) // 2, (r1 - r0) // 2, (c1 - c0) // 2), np.float32)
    for k, z in enumerate(range(za, zb, 2)):
        a = np.asarray(V[z, r0:r1, c0:c1], np.float32) + np.asarray(V[z + 1, r0:r1, c0:c1], np.float32)
        crop[k] = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).sum(axis=(1, 3)) / 8.0
    log(f"fracture region slices {za}-{zb} read and binned 2x: {crop.shape} ({time.time() - t0:.0f} s)")
    vb = 2 * vox
    sm = ndi.gaussian_filter(crop, 0.7)
    thr = otsu_no_tail(sm)
    M = sm > thr
    L, n = ndi.label(M, structure=np.ones((3, 3, 3)))
    bulk = L[-8:] if end == "low" else L[:8]
    ids, cnt = np.unique(bulk[bulk > 0], return_counts=True)
    body = L == ids[np.argmax(cnt)]
    detached = float(1 - body.sum() / max(M.sum(), 1))
    log(f"binned threshold {thr:.1f}; body = {100 * (1 - detached):.2f} % of material voxels "
        f"({100 * detached:.2f} % detached, ignored)")
    F = Ffull[r0:r1, c0:c1].reshape((r1 - r0) // 2, 2, (c1 - c0) // 2, 2).mean(axis=(1, 3)) > 0.5
    zref_b = (z_full - za) / 2.0
    if end == "low":
        any_b = body.any(axis=0)
        ztop = np.argmax(body, axis=0).astype(float)
        H = (zref_b - ztop) * vb
        touch = (ztop == 0) & any_b & F
    else:
        any_b = body.any(axis=0)
        ztop = (body.shape[0] - 1 - np.argmax(body[::-1], axis=0)).astype(float)
        H = (ztop - zref_b) * vb
        touch = (ztop == body.shape[0] - 1) & any_b & F
    H[~(F & any_b)] = np.nan
    if touch.mean() > 0:
        log(f"WARNING: {100 * touch.sum() / F.sum():.2f} % of columns reach the end of the read region "
            "(heights there are lower bounds); increase --margin or lower --free-frac")

    # 4. statistics ------------------------------------------------------------------------
    yy, xx = np.nonzero(np.isfinite(H))
    hv = H[yy, xx].astype(np.float64)
    A = np.c_[xx * vb, yy * vb, np.ones_like(hv)]
    coef, *_ = np.linalg.lstsq(A, hv, rcond=None)
    res = hv - A @ coef
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    R = np.full(H.shape, np.nan, np.float32); R[yy, xx] = res
    gy, gx = np.gradient(H, vb)
    g = np.sqrt(1 + gx ** 2 + gy ** 2)
    sdr = float(np.nanmean(g[np.isfinite(g)]) - 1)
    stats = dict(version=2, label=args.label, volume=str(args.vol), voxel_mm=vox, height_map_grid_mm=vb,
                 coarse_threshold=thr_c, binned_threshold=thr, detached_material_fraction=detached,
                 fracture_end=end, free_end_slice=int(z_free), reference_slice=int(z_full),
                 read_region_slices=[int(za), int(zb)], crop_rows=[int(r0), int(r1)], crop_cols=[int(c0), int(c1)],
                 footprint_mm2=float(F.sum() * vb * vb), columns_reaching_read_limit=float(touch.sum() / F.sum()),
                 height_range_mm=[float(hv.min()), float(hv.max())], mean_height_mm=float(hv.mean()),
                 plane_tilt_deg=tilt,
                 Sa_mm=float(np.mean(np.abs(res))), Sq_mm=float(np.sqrt(np.mean(res ** 2))),
                 Sz_robust_mm=float(np.percentile(res, 99.5) - np.percentile(res, 0.5)), Sdr=sdr,
                 residual_percentiles_mm={str(p): float(np.percentile(res, p)) for p in (1, 5, 25, 50, 75, 95, 99)},
                 area_fraction_above={str(t): float((res > t).mean()) for t in args.heights_mm},
                 area_fraction_below={str(t): float((res < -t).mean()) for t in args.heights_mm},
                 notes="outermost voxel of the 3-D connected specimen body per column; 2x-binned grid; "
                       "plane-fit residuals; heights positive toward the free end")
    (out / f"{args.label}_stats.json").write_text(json.dumps(stats, indent=2, default=float), encoding="utf-8")
    np.save(out / f"{args.label}_height_mm.npy", H.astype(np.float32))
    np.save(out / f"{args.label}_footprint_bin2.npy", F)
    tifffile.imwrite(out / f"{args.label}_fracture_region_bin2.tif", np.clip(crop, 0, 65535).astype(np.uint16),
                     imagej=True, resolution=(1 / vb, 1 / vb), metadata=dict(spacing=vb, unit="mm"))
    (out / f"{args.label}_fracture_region_bin2.json").write_text(json.dumps(dict(
        source=str(args.vol), z_range=[za, zb], row_range=[r0, r1], col_range=[c0, c1], binning=2,
        voxel_mm=vb, shape_zyx=list(crop.shape), fracture_end=end), indent=2, default=int), encoding="utf-8")
    log(f"Sa {stats['Sa_mm'] * 1000:.1f} um, Sq {stats['Sq_mm'] * 1000:.1f} um, Sz(robust) "
        f"{stats['Sz_robust_mm']:.3f} mm, tilt {tilt:.2f} deg, Sdr {sdr:.3f}")

    # figures -------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    fy, fx = np.nonzero(F)
    a0, a1, b0, b1 = fy.min(), fy.max() + 1, fx.min(), fx.max() + 1
    ext = [0, (b1 - b0) * vb, (a1 - a0) * vb, 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    im = ax[0].imshow(H[a0:a1, b0:b1], cmap="viridis", extent=ext)
    fig.colorbar(im, ax=ax[0], label="height toward free end (mm)")
    if touch.any():
        ax[0].contour(touch[a0:a1, b0:b1], [0.5], colors="r", linewidths=0.6, extent=ext, origin="upper")
    ax[0].set_title(f"{args.label}: height map"); ax[0].set_xlabel("mm"); ax[0].set_ylabel("mm")
    lim = np.nanpercentile(np.abs(R), 99)
    im = ax[1].imshow(R[a0:a1, b0:b1], cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    fig.colorbar(im, ax=ax[1], label="residual to fitted plane (mm)")
    ax[1].set_title(f"Sa {stats['Sa_mm'] * 1000:.0f} um, Sq {stats['Sq_mm'] * 1000:.0f} um, tilt {tilt:.1f} deg")
    ax[1].set_xlabel("mm")
    fig.tight_layout(); fig.savefig(out / f"{args.label}_height_map.png", dpi=200); plt.close(fig)

    ls = LightSource(azdeg=315, altdeg=45)
    Hs = np.where(np.isfinite(H), H, np.nanmin(H))[a0:a1, b0:b1]
    shade = ls.hillshade(Hs, vert_exag=1.0, dx=vb, dy=vb)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.where(np.isfinite(H[a0:a1, b0:b1]), shade, np.nan), cmap="gray", extent=ext)
    ax.set_title(f"{args.label}: shaded relief"); ax.set_xlabel("mm"); ax.set_ylabel("mm")
    fig.tight_layout(); fig.savefig(out / f"{args.label}_relief.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(res * 1000, bins=200, color="0.3"); ax.set_xlabel("residual height (um)"); ax.set_ylabel("columns")
    fig.tight_layout(); fig.savefig(out / f"{args.label}_residual_hist.png", dpi=150); plt.close(fig)

    lo_, hi_ = np.percentile(crop, [1, 99])
    zt_plot = ztop.copy(); zt_plot[~(F & any_b)] = np.nan
    rows = [int(np.percentile(fy, q)) for q in (25, 50, 75)]
    cols = [int(np.percentile(fx, q)) for q in (25, 50, 75)]
    fig, axs = plt.subplots(6, 1, figsize=(9, 12))
    for ax, r in zip(axs[:3], rows):
        ax.imshow(crop[:, r, :], cmap="gray", vmin=lo_, vmax=hi_, aspect="equal")
        ax.plot(zt_plot[r, :], color="r", lw=0.6); ax.axhline(zref_b, color="y", lw=0.5, ls="--")
        ax.set_title(f"XZ section, row {r}", fontsize=8); ax.axis("off")
    for ax, c in zip(axs[3:], cols):
        ax.imshow(crop[:, :, c], cmap="gray", vmin=lo_, vmax=hi_, aspect="equal")
        ax.plot(zt_plot[:, c], color="r", lw=0.6); ax.axhline(zref_b, color="y", lw=0.5, ls="--")
        ax.set_title(f"YZ section, column {c}", fontsize=8); ax.axis("off")
    fig.suptitle(f"{args.label}: red = detected surface, yellow = reference slice", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"{args.label}_check_sections.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    refsl = np.asarray(V[z_full], np.float32)
    ax.imshow(refsl[r0:r1, c0:c1], cmap="gray", vmin=np.percentile(refsl, 1), vmax=np.percentile(refsl, 99.5))
    ax.contour(Ffull[r0:r1, c0:c1], [0.5], colors="r", linewidths=0.7)
    ax.set_title(f"{args.label}: reference slice {z_full} and footprint", fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / f"{args.label}_check_footprint.png", dpi=150); plt.close(fig)
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
