#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_windows.py
Difference analysis between reconstructed windows (output of insitu_recon.py recon).

For each target window:
  1. block-wise 3-D translation registration to the reference window
     (blocks along the loading axis, so uniform axial stretching is absorbed);
  2. difference D = target - reference (linear attenuation, 1/mm) inside the
     analysis mask (specimen_mask.py: specimen faces + hole model, minus the
     near-surface band, the hole wall and bright voxels);
  3. noise level sigma = 1.4826 * MAD(D) inside the mask;
  4. per-slice statistics and connected regions with D < -k*sigma
     (newly darkened = possible crack opening / void growth);
  5. figures: profile along z, axial / XZ / YZ panels (reference | target | D).

Only registration and subtraction are done here; no smoothing or learning.

Typical use:
  python analyze_windows.py --dir results_v3 \
      --ref 0006_0_w02_p0490-1046 --targets 0007_0_w00_p0000-0556 0007_0_w01_p0245-0801 0007_0_w02_p0295-0851
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


def load_volume(folder, tag, mu_range):
    import tifffile
    v = tifffile.imread(str(Path(folder) / f"{tag}.tif")).astype(np.float32)
    lo, hi = mu_range
    info = json.loads((Path(folder) / f"{tag}.json").read_text(encoding="utf-8"))
    return lo + v / 65535.0 * (hi - lo), info


def otsu(x):
    h, e = np.histogram(x, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def phase_shift3(a, b):
    """Shift s (z, y, x) such that scipy.ndimage.shift(b, s) aligns b to a."""
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    w = np.hanning(a.shape[0])[:, None, None] * np.hanning(a.shape[1])[None, :, None] * np.hanning(a.shape[2])[None, None, :]
    Fa, Fb = np.fft.fftn(a * w), np.fft.fftn(b * w)
    R = Fa * np.conj(Fb); R /= np.abs(R) + 1e-9
    r = np.abs(np.fft.ifftn(R))
    i = np.unravel_index(r.argmax(), r.shape)
    out = []
    for ax in range(3):
        im = list(i); ip = list(i)
        im[ax] = (i[ax] - 1) % r.shape[ax]; ip[ax] = (i[ax] + 1) % r.shape[ax]
        c0, cm, cp = r[i], r[tuple(im)], r[tuple(ip)]
        k = i[ax] if i[ax] < r.shape[ax] // 2 else i[ax] - r.shape[ax]
        den = cm - 2 * c0 + cp
        out.append(float(k + (0.5 * (cm - cp) / den if den != 0 else 0.0)))
    return np.array(out), float(r.max())


INTERP_ORDER = 3        # spline order used to resample the target (and the synthetic-crack kernels)


def _bin2(v):
    z, y, x = (n - n % 2 for n in v.shape)
    return v[:z, :y, :x].reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean(axis=(1, 3, 5))


def lk_refine(ref, tgt, s0, weight, sigma=1.0, iters=6, max_change=2.5, min_voxels=5000):
    """Sub-voxel refinement of a shift estimate by least squares on the grey values (Gauss-Newton).

    Phase correlation with a parabolic peak fit is biased towards zero / integer shifts (peak locking;
    measured on these volumes: 0.18 instead of 0.30 voxel for a known shift, and ~0.3 instead of ~1.1 voxel
    between windows of different angular range). Here the residual shift is estimated from
    sum_w [T(x + s) - R(x)]^2 -> min, on 2x2x2-binned, Gaussian-smoothed copies (sigma in binned voxels),
    using only the voxels in `weight`. The weight must contain the specimen faces: the interior texture alone
    does not constrain the in-plane shift (tested on matched windows: up to 0.45 voxel too small in x), see
    specimen_mask.registration_region.
    Returns (shift, ok). If the estimate is not usable the initial shift is returned with ok = False."""
    from scipy import ndimage as ndi
    s0 = np.asarray(s0, float)
    wb = _bin2(weight.astype(np.float32)) > 0.99
    wb[:2] = False
    wb[-2:] = False
    if wb.sum() < min_voxels:
        return s0, False
    R = ndi.gaussian_filter(_bin2(ref), sigma)
    Tb = _bin2(tgt)
    s = s0 / 2.0
    for _ in range(iters):
        T = ndi.gaussian_filter(ndi.shift(Tb, s, order=3, mode="nearest"), sigma)
        gm = 0.5 * (R + T)
        G = [np.gradient(gm, axis=a)[wb] for a in range(3)]
        G = [g - g.mean() for g in G]
        d = (T - R)[wb]
        d = d - d.mean()
        A = np.array([[float(np.dot(G[i], G[j])) for j in range(3)] for i in range(3)])
        b = np.array([float(np.dot(G[i], d)) for i in range(3)])
        try:
            ds = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return s0, False
        if not np.all(np.isfinite(ds)):
            return s0, False
        s = s + ds
        if np.abs(2 * s - s0).max() > max_change:
            return s0, False
        if np.abs(ds).max() < 5e-4:
            break
    return 2.0 * s, True


def register_blockwise(ref, tgt, block, margin=8, weight=None):
    """Rigid translation of the target per block of slices.
    weight = None : phase correlation only (as used up to 2026-11-16; biased, kept for reproduction).
    weight = region : phase correlation as a start, grey-value least-squares refinement (lk_refine) inside the
                    region (specimen_mask.registration_region), median over three neighbouring blocks,
                    cubic-spline resampling."""
    from scipy.ndimage import shift as nd_shift
    Z = ref.shape[0]
    out = np.empty_like(tgt)
    blocks = []
    for z0 in range(0, Z, block):
        z1 = min(Z, z0 + block)
        a0, a1 = max(0, z0 - margin), min(Z, z1 + margin)
        s, peak = phase_shift3(ref[a0:a1], tgt[a0:a1])
        rec = dict(z0=z0, z1=z1, a0=a0, a1=a1, pc=np.array(s, float), peak=peak, s=np.array(s, float), ok=False)
        if weight is not None:
            rec["s"], rec["ok"] = lk_refine(ref[a0:a1], tgt[a0:a1], s, weight[a0:a1])
        blocks.append(rec)
    if weight is not None:
        good = [i for i, b in enumerate(blocks) if b["ok"]]
        if good:
            raw = np.array([blocks[i]["s"] for i in good])
            for n, i in enumerate(good):                       # median of three neighbouring refined blocks
                blocks[i]["final"] = np.median(raw[max(n - 1, 0):n + 2], axis=0) if len(good) >= 3 else raw[n]
            for i, b in enumerate(blocks):                     # blocks without a usable refinement: nearest good one
                if not b["ok"]:
                    b["final"] = blocks[min(good, key=lambda g: abs(g - i))]["final"]
        else:
            for b in blocks:
                b["final"] = b["pc"]
    else:
        for b in blocks:
            b["final"] = b["pc"]
    order = INTERP_ORDER if weight is not None else 1
    shifts = []
    for b in blocks:
        s = np.round(b["final"], 3)                            # the same rounded values are applied to the kernels
        moved = nd_shift(tgt[b["a0"]:b["a1"]], s, order=order, mode="nearest")
        out[b["z0"]:b["z1"]] = moved[b["z0"] - b["a0"]:b["z0"] - b["a0"] + (b["z1"] - b["z0"])]
        shifts.append(dict(z_from=b["z0"], z_to=b["z1"] - 1, dz=float(s[0]), dy=float(s[1]), dx=float(s[2]),
                           peak=round(b["peak"], 4), order=order, refined=bool(b["ok"]),
                           phase_corr=[round(float(x), 3) for x in b["pc"]],
                           refined_raw=[round(float(x), 3) for x in b["s"]]))
    return out, shifts


def legacy_mask(ref, erode=4, coat_band=6):
    """Mask used up to 2026-11-15 (Otsu threshold). It keeps only the brighter near-surface rim of these
    volumes and must not be used for new results."""
    from scipy import ndimage as ndi
    sm = ndi.gaussian_filter(ref, 2.0)
    mid = sm[sm.shape[0] // 2]
    p1, p95 = np.percentile(mid, [1, 95])
    mask = sm > otsu(mid[(mid > p1) & (mid < p95)])
    lab, n = ndi.label(mask)
    if n > 1:
        sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
        mask = np.isin(lab, np.arange(1, n + 1)[sizes >= 0.05 * sizes.max()])
    mask = np.stack([ndi.binary_fill_holes(m) for m in mask])
    mask = ndi.binary_erosion(mask, iterations=erode)
    coat = sm > p95
    if coat_band > 0:
        coat = ndi.binary_dilation(coat, structure=np.ones((1, 3, 3)), iterations=coat_band)
    return mask & ~coat


def save_panel(path, ims, titles, cmaps, lims, suptitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(ims), figsize=(4.2 * len(ims), 4.2 * ims[0].shape[0] / ims[0].shape[1] + 0.6))
    for a, im, t, cm, (lo, hi) in zip(ax, ims, titles, cmaps, lims):
        h = a.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        a.set_title(t, fontsize=9); a.axis("off")
        fig.colorbar(h, ax=a, fraction=0.046, pad=0.02)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def analyse(args, ref_tag, tgt_tag, mu_range, ref, ref_info, mask, out):
    from scipy import ndimage as ndi
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tgt, tgt_info = load_volume(args.dir, tgt_tag, mu_range)
    if tgt.shape != ref.shape or tgt_info["slices"] != ref_info["slices"]:
        raise SystemExit(f"{tgt_tag}: volume size / slice range differs from the reference")
    z_first = ref_info["slices"][0]
    log(f"{tgt_tag}: registering to {ref_tag} in blocks of {args.block} slices ...")
    reg, shifts = register_blockwise(ref, tgt, args.block,
                                     weight=None if args.registration == "phase" else getattr(args, "reg_region", mask))
    D = reg - ref
    d = D[mask]
    med = float(np.median(d))
    sigma = float(1.4826 * np.median(np.abs(d - med)))
    thr = med - args.k * sigma
    log(f"  difference inside mask: median {med:+.4f} 1/mm, sigma {sigma:.4f} 1/mm, threshold {thr:+.4f}")

    # per-slice statistics
    rows = []
    for k in range(D.shape[0]):
        m = mask[k]
        if m.sum() < 100:
            continue
        dk = D[k][m]
        rows.append(dict(slice=z_first + k, n_voxels=int(m.sum()), mean_D=float(dk.mean()),
                         frac_dark=float((dk < thr).mean()), frac_bright=float((dk > med + args.k * sigma).mean())))
    import pandas as pd
    prof = pd.DataFrame(rows)
    pair = f"{tgt_tag}__minus__{ref_tag}"
    prof.to_csv(out / f"{pair}_slices.csv", index=False)

    # connected dark regions, detected on a lightly smoothed difference
    # (single-voxel contrast of an open crack is close to the noise level)
    Ds = ndi.gaussian_filter(D, args.smooth) if args.smooth > 0 else D
    ds = Ds[mask]
    med_s = float(np.median(ds))
    sigma_s = float(1.4826 * np.median(np.abs(ds - med_s)))
    thr_s = med_s - args.k * sigma_s
    log(f"  smoothed difference (sigma {args.smooth} vox): noise {sigma_s:.4f} 1/mm, threshold {thr_s:+.4f}")
    dark = (Ds < thr_s) & mask
    lab, n = ndi.label(dark, structure=np.ones((3, 3, 3)))
    regions = []
    if n:
        sizes = ndi.sum(np.ones_like(D), lab, index=np.arange(1, n + 1))
        keep = np.where(sizes >= args.min_voxels)[0] + 1
        objs = ndi.find_objects(lab)
        for lb in keep:
            sl = objs[lb - 1]
            sub = lab[sl] == lb
            cz, cy, cx = [float(c + s.start) for c, s in zip(ndi.center_of_mass(sub), sl)]
            regions.append(dict(label=int(lb), voxels=int(sizes[lb - 1]),
                                volume_mm3=float(sizes[lb - 1] * ref_info["voxel_mm"] ** 3),
                                centroid_slice=round(z_first + cz, 1), centroid_row=round(cy, 1), centroid_col=round(cx, 1),
                                slices=f"{z_first + sl[0].start}-{z_first + sl[0].stop - 1}",
                                extent_rows=sl[1].stop - sl[1].start, extent_cols=sl[2].stop - sl[2].start,
                                mean_D=float(D[sl][sub].mean()), min_D_smoothed=float(Ds[sl][sub].min())))
    regions.sort(key=lambda r: -r["voxels"])
    pd.DataFrame(regions).to_csv(out / f"{pair}_dark_regions.csv", index=False)
    log(f"  {len(regions)} dark regions >= {args.min_voxels} voxels "
        f"(largest: {regions[0]['voxels'] if regions else 0} voxels)")

    # figures
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(prof["slice"], prof["mean_D"], lw=0.8); ax[0].set_ylabel("mean D (1/mm)")
    ax[1].plot(prof["slice"], 100 * prof["frac_dark"], lw=0.8, color="C3", label=f"D < median - {args.k:g} sigma")
    ax[1].plot(prof["slice"], 100 * prof["frac_bright"], lw=0.8, color="C2", label=f"D > median + {args.k:g} sigma")
    ax[1].set_ylabel("% of specimen voxels"); ax[1].set_xlabel("slice"); ax[1].legend(fontsize=8)
    ax[0].set_title(f"{tgt_tag} minus {ref_tag}", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f"{pair}_profile.png", dpi=130); plt.close(fig)

    lo, hi = np.percentile(ref[mask], [0.5, 99.5])
    lo -= 0.5 * (hi - lo)
    dl = 6 * sigma
    zs = list(args.z or [])
    for r in regions[:args.n_figs]:
        zs.append(int(round(r["centroid_slice"])))
    zs = [z for z in dict.fromkeys(zs) if z_first <= z < z_first + D.shape[0]]
    figdir = out / "figs"; figdir.mkdir(exist_ok=True)
    for z in zs:
        k = z - z_first
        save_panel(figdir / f"{pair}_axial_z{z}.png", [ref[k], reg[k], D[k]],
                   [f"reference {ref_tag}", f"target {tgt_tag} (registered)", "D = target - reference"],
                   ["gray", "gray", "RdBu"], [(lo, hi), (lo, hi), (-dl, dl)], f"axial slice {z}")
    cy = int(round(regions[0]["centroid_row"])) if regions else D.shape[1] // 2
    cx = int(round(regions[0]["centroid_col"])) if regions else D.shape[2] // 2
    save_panel(figdir / f"{pair}_xz_row{cy}.png", [ref[:, cy, :], reg[:, cy, :], D[:, cy, :]],
               ["reference", "target (registered)", "D"], ["gray", "gray", "RdBu"],
               [(lo, hi), (lo, hi), (-dl, dl)], f"XZ section at row {cy}")
    save_panel(figdir / f"{pair}_yz_col{cx}.png", [ref[:, :, cx], reg[:, :, cx], D[:, :, cx]],
               ["reference", "target (registered)", "D"], ["gray", "gray", "RdBu"],
               [(lo, hi), (lo, hi), (-dl, dl)], f"YZ section at column {cx}")

    summary = dict(reference=ref_tag, target=tgt_tag,
                   reference_time=[ref_info.get("time_start"), ref_info.get("time_end")],
                   target_time=[tgt_info.get("time_start"), tgt_info.get("time_end")],
                   reference_load_N=[ref_info.get("load_start_N"), ref_info.get("load_end_N")],
                   target_load_N=[tgt_info.get("load_start_N"), tgt_info.get("load_end_N")],
                   median_D=med, sigma_D=sigma, smoothing_vox=args.smooth, sigma_D_smoothed=sigma_s,
                   threshold_smoothed=thr_s, k=args.k,
                   mask_voxels=int(mask.sum()), dark_voxels=int(dark.sum()),
                   n_regions=len(regions), largest_regions=regions[:10], block_shifts=shifts)
    (out / f"{pair}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=r"results_v3", help="folder with the window volumes")
    ap.add_argument("--ref", default="0006_0_w02_p0490-1046", help="reference window (file name without .tif)")
    ap.add_argument("--targets", nargs="*", default=["0007_0_w00_p0000-0556", "0007_0_w01_p0245-0801",
                                                     "0007_0_w02_p0295-0851"])
    ap.add_argument("--out", help="output folder (default: <dir>/analysis)")
    ap.add_argument("--block", type=int, default=64, help="slices per registration block")
    ap.add_argument("--erode", type=int, default=4, help="mask erosion (voxels) to exclude surfaces")
    ap.add_argument("--k", type=float, default=4.0, help="threshold in robust sigmas")
    ap.add_argument("--coat-band", type=int, default=6, help="voxels excluded around the bright near-surface layer")
    ap.add_argument("--min-voxels", type=int, default=30, help="smallest dark region reported")
    ap.add_argument("--registration", choices=("refined", "phase"), default="refined",
                    help="refined: phase correlation + grey-value least-squares refinement over the specimen cross-section "
                         "incl. its faces (hole excluded), cubic resampling; "
                         "phase: phase correlation only (biased; kept to reproduce results up to series_v4)")
    ap.add_argument("--mask-method", choices=("geometric", "legacy"), default="geometric",
                    help="geometric: specimen faces + hole model (specimen_mask.py); legacy: Otsu threshold (WRONG "
                         "for these volumes, kept only to reproduce old results)")
    ap.add_argument("--surface-band", type=int, default=12, help="voxels excluded below the outer faces (geometric)")
    ap.add_argument("--hole-band", type=int, default=2, help="voxels excluded at the hole wall (geometric)")
    ap.add_argument("--bright-dilate", type=int, default=2, help="dilation of the excluded bright voxels (geometric)")
    ap.add_argument("--hole-d-mm", type=float, help="hole diameter (default: results_hole)")
    ap.add_argument("--smooth", type=float, default=1.5, help="Gaussian sigma (voxels) before region detection")
    ap.add_argument("--n-figs", type=int, default=3, help="axial figures for the largest regions")
    ap.add_argument("--z", type=int, nargs="*", help="extra axial slices to plot")
    args = ap.parse_args()

    from scipy import ndimage as ndi
    folder = Path(args.dir)
    out = Path(args.out) if args.out else folder / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))
    mu_range = cfg["mu_range"]
    ref, ref_info = load_volume(folder, args.ref, mu_range)
    log(f"reference {args.ref}: {ref.shape}, slices {ref_info['slices']}")
    if args.mask_method == "geometric":
        import specimen_mask as smk
        mask, material, _, minfo = smk.build_mask(
            ref, ref_info["slices"][0], float(ref_info["voxel_mm"]), folder=folder, hole_d_mm=args.hole_d_mm,
            surface_band=args.surface_band, hole_band=args.hole_band, bright_dilate=args.bright_dilate)
        (out / f"mask_{args.ref}.json").write_text(json.dumps(minfo, indent=1), encoding="utf-8")
        z0 = ref_info["slices"][0]
        smk.qc_figure(out / f"mask_{args.ref}.png", ref, mask, material, z0,
                      [z0 + ref.shape[0] // 4, int(round(minfo["hole"]["slice"])), z0 + 3 * ref.shape[0] // 4],
                      f"analysis mask, reference {args.ref}")
        log(f"specimen body {minfo['body_area_mm2_median']:.2f} mm2 per slice "
            f"({minfo.get('body_area_check', 'no expected area')}); analysed {minfo['mask_voxels_per_slice_median']:.0f} "
            f"voxels per slice ({100 * minfo['mask_fraction_of_body_median']:.0f} % of the body)")
        args.reg_region = smk.registration_region(material, z0, minfo["hole"])
        del material
    else:
        mask = legacy_mask(ref, args.erode, args.coat_band)
    log(f"specimen mask: {mask.sum()} voxels")
    res = [analyse(args, args.ref, t, mu_range, ref, ref_info, mask, out) for t in args.targets]
    keys = ["target", "target_load_N", "median_D", "sigma_D", "sigma_D_smoothed", "dark_voxels", "n_regions"]
    import pandas as pd
    pd.DataFrame([{k: r[k] for k in keys} for r in res]).to_csv(out / "summary.csv", index=False)
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
