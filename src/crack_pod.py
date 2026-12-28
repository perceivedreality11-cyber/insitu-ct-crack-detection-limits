#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
crack_pod.py
End-to-end detection capability of the in-situ CT difference analysis, determined by inserting
synthetic cracks into the MEASURED data in the PROJECTION domain.

Why projection domain: the windows are short-scan reconstructions with direction-dependent
resolution and artefacts. A crack drawn into the volume would ignore that. Here the crack is
forward-projected with the scan geometry, the crack-only projections go through exactly the same
reconstruction code as the real data (insitu_recon.reconstruct: cosine weights, Parker weights,
ramp filter, back-projection), and the result is added to the measured window volume. This is
valid because every step of the reconstruction is linear in the -log projections.

Sub-commands
  pod       probability of detection (POD) as a function of crack opening and crack length
            1. crack model: thin sheet of removed material, opening w along the loading axis,
               footprint = through-thickness strips next to the hole column (length a on each
               side) or the full section; surface either planar or following the measured
               fracture-surface relief (fracture_surface.py output);
            2. response kernels K (per window type, site, footprint ring) for a reference opening;
            3. for every pre-fracture step comparison: registered difference D exactly as in
               analyze_windows.py; the kernel is shifted with the same block registration and
               added, scaled by w / w_ref (openings up to about one voxel);
            4. three statistics, the same ones the series analysis uses: largest per-slice dark
               fraction, most negative per-slice anomaly (in SD), largest connected dark region;
            5. decision thresholds = the most extreme value of each statistic in the within-step
               control comparisons over the core slices. Reference and target of a control are two
               windows of the same scan. The specimen was loaded continuously, so the load changed
               between the two windows; the controls are assumed, not known, to contain no new
               damage (any such damage raises the thresholds). control_sets.py compares thresholds
               from all controls with thresholds from the controls of one window type;
            6. smallest detected opening w* per trial -> empirical POD(w), a50, a90 and the
               one-sided 95 % upper bound a90/95 (order statistics; cluster bootstrap over
               comparisons as a check).
  tradeoff  temporal resolution against detectability: the same slab is reconstructed from
            windows of different length; for each length the noise of the difference between two
            consecutive scans and the opening at which the crack response reaches the detection
            level are reported.
  selftest  projector / reconstruction consistency on a synthetic geometry (no data needed).

Nothing in this script changes the measured data; all inserted cracks are synthetic and are
labelled as such in every output file.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import insitu_recon as ir          # noqa: E402
import analyze_windows as aw       # noqa: E402
import series_analysis as sa       # noqa: E402


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


# ----------------------------------------------------------------------------------------------
# masks, hole, contrast map
# ----------------------------------------------------------------------------------------------
def build_mask(ref, z_first, vox, args):
    """Analysis mask and material body (specimen minus hole) of a reference volume.
    geometric (default): specimen_mask.py (faces + hole model; v3). legacy: Otsu threshold, which keeps only
    the bright near-surface rim of these volumes (used up to v2; kept only to reproduce old numbers)."""
    if getattr(args, "mask_method", "geometric") == "legacy":
        import analyze_windows as aw_
        from scipy import ndimage as ndi
        sm = ndi.gaussian_filter(ref, 2.0)
        mid = sm[sm.shape[0] // 2]
        p1, p95 = np.percentile(mid, [1, 95])
        raw = sm > aw_.otsu(mid[(mid > p1) & (mid < p95)])
        body = np.stack([ndi.binary_fill_holes(m) for m in raw])
        return aw_.legacy_mask(ref, args.erode, args.coat_band), body, sm, dict(method="legacy")
    import specimen_mask as smk
    return smk.build_mask(ref, z_first, vox, folder=args.dir, hole_d_mm=args.hole_d_mm, hole_z=tuple(getattr(args, "hole_z", (360, 550))),
                          surface_band=args.surface_band, hole_band=args.hole_band, bright_dilate=args.bright_dilate)


def locate_hole(v, z_first, z_from, z_to, face_margin_vox):
    """Hole centre (slice, col), area-equivalent radius (voxels) and the void / material levels."""
    import hole_measure as hm
    zr = (max(z_from - z_first, 0), min(z_to - z_first, v.shape[0]))
    y0, y1 = hm.specimen_rows(v, zr)
    A = v[zr[0]:zr[1], y0 + face_margin_vox:y1 - face_margin_vox + 1, :].mean(axis=1)
    (zc, xc), r0, hole, mat, _ = hm.find_hole(A)
    return dict(slice=float(zc + zr[0] + z_first), col=float(xc), r_vox=float(r0), mu_void=float(hole),
                mu_material=float(mat), rows=(int(y0), int(y1)))


# ----------------------------------------------------------------------------------------------
# crack geometry
# ----------------------------------------------------------------------------------------------
def measured_relief(args, shape_rc, x_c, vox):
    """Relief (in slices) of the measured fracture surface mapped onto the in-situ cross-section.
    The half-hole groove of the height map is aligned with the hole column; the groove band is
    bridged by linear interpolation because there is no material inside the hole."""
    from scipy import ndimage as ndi
    import fracture_mate as fm
    d = Path(args.fracture_dir)
    H = np.load(d / f"{args.surface_half}_height_mm.npy")
    F = np.load(d / f"{args.surface_half}_footprint_bin2.npy").astype(bool) & np.isfinite(H)
    st = json.loads((d / f"{args.surface_half}_stats.json").read_text(encoding="utf-8"))
    vb = float(st["height_map_grid_mm"])
    k, b, _ = fm.find_groove(H, ndi.binary_erosion(F, iterations=15), vb)
    band = fm.groove_mask(H.shape, k, b, args.groove_half_mm / vb)
    fit = F & ~band
    yy, xx = np.nonzero(fit)
    A = np.c_[xx, yy, np.ones(len(xx))]
    c, *_ = np.linalg.lstsq(A, H[fit], rcond=None)
    gy, gx = np.mgrid[:H.shape[0], :H.shape[1]]
    R = H - (c[0] * gx + c[1] * gy + c[2])
    R[~fit] = np.nan
    # bridge the groove band along the direction across the groove (rows of the height map)
    for j in range(R.shape[1]):
        col = R[:, j]
        ok = np.isfinite(col)
        if ok.sum() > 10:
            ii = np.arange(len(col))
            inside = (ii >= ii[ok].min()) & (ii <= ii[ok].max())
            col[inside & ~ok] = np.interp(ii[inside & ~ok], ii[ok], col[ok])
    bad = ~np.isfinite(R)
    if bad.any():
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
        R = R[tuple(idx)]
    R = ndi.gaussian_filter(R, max(vox / vb, 1.0) * 0.5)          # band-limit to the in-situ voxel
    nr, nc = shape_rc
    rr, cc = np.mgrid[:nr, :nc].astype(np.float64)
    fy, fx = np.nonzero(F)
    j_mid = 0.5 * (fx.min() + fx.max())
    jH = j_mid + (rr - (nr - 1) / 2) * vox / vb                    # along the groove <-> thickness rows
    iH = (k * jH + b) + (cc - x_c) * vox / vb                      # across the groove <-> width columns
    S = ndi.map_coordinates(R, [iH, jH], order=1, mode="nearest") / vox
    return S.astype(np.float32), dict(source=args.surface_half, grid_mm=vb, groove_slope=k,
                                      relief_sd_um=float(np.std(S) * vox * 1e3),
                                      relief_range_um=[float(S.min() * vox * 1e3), float(S.max() * vox * 1e3)])


def hole_radius_vox(args, folder, hole, vox):
    """Hole radius in voxels: --hole-d-mm, else results_hole (hole_measure.py), else the estimate."""
    d_mm = args.hole_d_mm
    hs = Path(folder).parent / "results_hole" / "hole_summary.json"
    if d_mm is None and hs.exists():
        d_mm = json.loads(hs.read_text(encoding="utf-8"))["d_median_of_volume_medians_mm"]
    return (d_mm / 2 / vox) if d_mm else hole["r_vox"]


def crack_coverage(contrast, body, amask, relief, site, z_first, x_c, r_lo, r_hi, vox):
    """How much of a crack lies in the region the difference analysis evaluates (analysis mask).
    Returns the crack area and the fractions of its area and of its signal (attenuation deficit)
    that fall inside the mask."""
    nz, nr, nc = contrast.shape
    rr, cc = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    sel = (np.abs(cc - x_c) > r_lo) & (np.abs(cc - x_c) <= r_hi)
    zs = site + (relief if relief is not None else 0.0)
    zi = np.clip(np.rint(np.broadcast_to(zs, (nr, nc)) - z_first).astype(int), 0, nz - 1)
    a = contrast[zi, rr, cc] * body[zi, rr, cc] * sel
    m = amask[zi, rr, cc]
    on = a > 0
    return dict(area_mm2=float(on.sum() * vox * vox),
                area_fraction_analysed=float((on & m).sum() / max(on.sum(), 1)),
                signal_fraction_analysed=float((a * m).sum() / max(a.sum(), 1e-12)))


def ring_edges(args, r_h_vox, vox):
    e = [0.0] + [a / vox for a in args.lengths_mm] + [np.inf]
    return [(r_h_vox + e[i], r_h_vox + e[i + 1]) for i in range(len(e) - 1)]


def shape_names(args):
    return [f"a={a:g}mm" for a in args.lengths_mm] + ["full-section"]


def crack_elements(contrast, body, relief, z_site, z_first, x_c, ring, geo, crop, w_ref_mm, ss):
    """Sheet elements of one footprint ring: positions (X, Y in mm, slice) and integrated attenuation
    (1/mm * mm^3). contrast: (Z, H, W) material-minus-void attenuation, body: specimen mask."""
    nz, nr, nc = contrast.shape
    off = (np.arange(ss) + 0.5) / ss - 0.5
    rr, cc = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    out = []
    for dr in off:
        for dc in off:
            r = rr + dr; c = cc + dc
            sel = (np.abs(c - x_c) > ring[0]) & (np.abs(c - x_c) <= ring[1])
            if not sel.any():
                continue
            r, c = r[sel], c[sel]
            ri, ci = rr[sel], cc[sel]
            zs = z_site + (relief[ri, ci] if relief is not None else 0.0)
            zi = np.clip(np.rint(zs - z_first).astype(int), 0, nz - 1)
            amp = contrast[zi, ri, ci] * body[zi, ri, ci]
            keep = amp > 0
            X = ((c[keep] + crop[2]) - (geo.N - 1) / 2 + geo.shift_px[1]) * geo.vox
            Y = -((r[keep] + crop[0]) - (geo.N - 1) / 2 + geo.shift_px[0]) * geo.vox
            out.append(np.c_[X, Y, np.asarray(zs)[keep] if np.ndim(zs) else np.full(keep.sum(), zs),
                             -amp[keep] * w_ref_mm * (geo.vox / ss) ** 2])
    return np.concatenate(out) if out else np.zeros((0, 4))


# ----------------------------------------------------------------------------------------------
# projection-domain insertion
# ----------------------------------------------------------------------------------------------
def splat_projections(el, scan, geo, idx, rows, ncols, device, chunk=16):
    """Line integrals of point-like sheet elements on the detector (rows[0]:rows[1], all columns).
    Geometry formulas are the ones used by insitu_recon.reconstruct, so projector and
    reconstruction are consistent by construction. Total detector signal of an element with
    integrated attenuation m:  m * (sdd / (sod + s))^2 * (L / sdd) / du^2  (bilinear splat)."""
    import torch
    r0, r1 = rows
    nr = r1 - r0
    beta = geo.rot * np.asarray(idx, float) * math.radians(scan.angle_step_deg())
    X = torch.tensor(el[:, 0], dtype=torch.float32, device=device)
    Y = torch.tensor(el[:, 1], dtype=torch.float32, device=device)
    Z = torch.tensor(el[:, 2], dtype=torch.float32, device=device)
    m = torch.tensor(el[:, 3], dtype=torch.float32, device=device)
    out = torch.zeros((len(idx), nr * ncols), dtype=torch.float32, device=device)
    for b0 in range(0, len(idx), chunk):
        bt = torch.tensor(beta[b0:b0 + chunk], dtype=torch.float32, device=device)[:, None]
        c, s = torch.cos(bt), torch.sin(bt)
        tt = X[None] * c + Y[None] * s
        ss = -X[None] * s + Y[None] * c
        M = scan.sod / (scan.sod + ss)
        col = geo.cor + tt * M * (scan.sdd / scan.sod) / scan.du
        row = scan.cv + (Z[None] - scan.cv) * geo.kz * M
        u = (col - geo.cor) * scan.du
        v = (row - scan.cv) * scan.du
        amp = m[None] * (scan.sdd / (scan.sod + ss)) ** 2 * torch.sqrt(scan.sdd ** 2 + u ** 2 + v ** 2) / scan.sdd / scan.du ** 2
        row = row - r0
        c0 = torch.floor(col); r0f = torch.floor(row)
        fc = col - c0; fr = row - r0f
        c0 = c0.long(); r0i = r0f.long()
        acc = out[b0:b0 + bt.shape[0]]
        for dr, wr in ((0, 1 - fr), (1, fr)):
            for dc, wc in ((0, 1 - fc), (1, fc)):
                rr = r0i + dr; cc = c0 + dc
                ok = (rr >= 0) & (rr < nr) & (cc >= 0) & (cc < ncols)
                lin = torch.where(ok, rr * ncols + cc, torch.zeros_like(rr))
                acc.scatter_add_(1, lin, torch.where(ok, amp * wr * wc, torch.zeros_like(amp)))
    return out.view(len(idx), nr, ncols).cpu().numpy()


def reconstruct_delta(el, scan, geo, idx, z_list, crop, det_shape, device, rargs, full_scan=False, blur=(0.0, 0.0)):
    """Crack-only volume: projections of the elements -> the unmodified insitu_recon.reconstruct.
    blur = (sigma_rows, sigma_columns) in detector pixels: Gaussian blur of the crack-only projections
    (focal spot + detector) applied before the reconstruction; (0, 0) = no blur (versions <= 5)."""
    nrows, ncols = det_shape
    rows = geo.rows_needed(min(z_list), max(z_list), crop, nrows)
    dP = splat_projections(el, scan, geo, idx, rows, ncols, device)
    if blur[0] > 0 or blur[1] > 0:
        from scipy.ndimage import gaussian_filter
        dP = gaussian_filter(dP, sigma=(0.0, float(blur[0]), float(blur[1])), mode="constant").astype(np.float32)
    orig = ir.load_window
    orig_log = ir.log

    def fake_load(scan_, idx_, rows_, flat_, dark_, ring_prof=None):
        assert tuple(rows_) == tuple(rows) and len(idx_) == dP.shape[0]
        return dP

    ir.load_window = fake_load
    ir.log = lambda *a, **k: None
    try:
        vol = ir.reconstruct(scan, list(idx), geo, list(z_list), crop, np.zeros((nrows, ncols), np.float32),
                             None, device, rargs, full_scan=full_scan, ring_prof=None)
    finally:
        ir.load_window = orig
        ir.log = orig_log
    return vol


def detector_shape(scan):
    f = scan.flats[0] if scan.flats else scan.proj[min(scan.proj)]
    import tifffile
    with tifffile.TiffFile(str(f)) as t:
        return tuple(t.pages[0].shape[-2:])


def pick_device(name):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ----------------------------------------------------------------------------------------------
# pair analysis (same operations as analyze_windows.analyse + series_analysis.metrics)
# ----------------------------------------------------------------------------------------------
def reg_region(material, z_first, minfo, mask):
    """Region used for the registration (specimen cross-section incl. faces, hole excluded); legacy mask: the mask."""
    if minfo.get("hole") is None:
        return mask
    import specimen_mask as smk
    return smk.registration_region(material, z_first, minfo["hole"])


def pair_baseline(args, folder, mu_range, ref_tag, tgt_tag):
    from scipy import ndimage as ndi
    ref, ref_info = aw.load_volume(folder, ref_tag, mu_range)
    tgt, tgt_info = aw.load_volume(folder, tgt_tag, mu_range)
    z_first = ref_info["slices"][0]
    mask, material, _, minfo = build_mask(ref, z_first, float(ref_info["voxel_mm"]), args)
    region = reg_region(material, z_first, minfo, mask)
    del material
    reg, shifts = aw.register_blockwise(ref, tgt, args.block, weight=region)
    D = reg - ref
    del reg
    d = D[mask]
    med = float(np.median(d)); sigma = float(1.4826 * np.median(np.abs(d - med)))
    thr = med - args.k * sigma
    Ds = ndi.gaussian_filter(D, args.smooth)
    ds = Ds[mask]
    med_s = float(np.median(ds)); sigma_s = float(1.4826 * np.median(np.abs(ds - med_s)))
    thr_s = med_s - args.k * sigma_s
    del d, ds
    n = mask.reshape(mask.shape[0], -1).sum(1).astype(np.float64)
    valid = n >= 100
    sumD = np.where(mask, D, 0).reshape(D.shape[0], -1).sum(1, dtype=np.float64)
    cnt = ((D < thr) & mask).reshape(D.shape[0], -1).sum(1).astype(np.float64)
    B = SimpleNamespace(ref_tag=ref_tag, tgt_tag=tgt_tag, z_first=z_first, mask=mask, minfo=minfo, region=region if args.verify_full else None, D=D, Ds=Ds, shifts=shifts,
                        thr=thr, thr_s=thr_s, sigma=sigma, sigma_s=sigma_s, n=n, valid=valid, sumD=sumD, cnt=cnt,
                        tgt=tgt if args.verify_full else None, ref=ref if args.verify_full else None,
                        tgt_info=tgt_info, ref_info=ref_info)
    z = z_first + np.arange(D.shape[0])
    B.z = z
    B.mw = int(getattr(args, "median_window", 51))
    B.core = valid & (z >= args.core[0]) & (z <= args.core[1])
    B.sd = float(anomaly(B, sumD)[B.core].std())
    return B


def anomaly(B, sumD):
    """Per-slice mean difference minus its 51-slice running median (valid slices only)."""
    from scipy.ndimage import median_filter
    out = np.full(len(sumD), np.nan)
    m = sumD[B.valid] / B.n[B.valid]
    out[B.valid] = m - median_filter(m, getattr(B, "mw", 51), mode="nearest")
    return out


def region_sizes_core(B, args):
    """Largest connected dark region (smoothed difference) with centroid in the core slices."""
    from scipy import ndimage as ndi
    dark = (B.Ds < B.thr_s) & B.mask
    lab, n = ndi.label(dark, structure=np.ones((3, 3, 3)))
    if n == 0:
        return 0
    sizes = ndi.sum(dark, lab, index=np.arange(1, n + 1))
    cz = np.array(ndi.center_of_mass(dark, lab, index=np.arange(1, n + 1)))[:, 0] + B.z_first
    ok = (cz >= args.core[0]) & (cz <= args.core[1]) & (sizes >= args.min_voxels)
    return int(sizes[ok].max()) if ok.any() else 0


def null_statistics(B, args):
    a = anomaly(B, B.sumD)
    frac = B.cnt / np.maximum(B.n, 1)
    return dict(frac_max=float(frac[B.core].max()), anom_max=float((-a[B.core] / B.sd).max()),
                region_max=region_sizes_core(B, args), sigma=B.sigma, sigma_s=B.sigma_s, sd_anomaly=B.sd)


def shift_kernel(K, zk0, B, pad):
    """Bring a kernel given in the target frame (slices zk0 ...) into the reference frame with the
    block shifts of this comparison. Returns the shifted kernel and its first volume index."""
    from scipy.ndimage import shift as nd_shift
    i0 = zk0 - B.z_first - pad
    nz = K.shape[0] + 2 * pad
    Kp = np.zeros((nz,) + K.shape[1:], np.float32)
    Kp[pad:pad + K.shape[0]] = K
    out = np.zeros_like(Kp)
    for s in B.shifts:
        a, b = max(s["z_from"], i0), min(s["z_to"] + 1, i0 + nz)
        if a >= b:
            continue
        moved = nd_shift(Kp, (s["dz"], s["dy"], s["dx"]), order=s.get("order", 1), mode="constant", cval=0.0)
        out[a - i0:b - i0] = moved[a - i0:b - i0]
    lo, hi = max(i0, 0), min(i0 + nz, B.D.shape[0])
    return out[lo - i0:hi - i0], lo


def trial_statistics(B, Ksh, i0, args, scales):
    """The three detection statistics for the kernel scaled by each value in scales (0 = baseline)."""
    from scipy import ndimage as ndi
    from scipy.ndimage import median_filter
    nz = Ksh.shape[0]
    sl = slice(i0, i0 + nz)
    Ks = ndi.gaussian_filter(Ksh, args.smooth)
    m = B.mask[sl]
    if not m.any():
        return None
    # support = where the crack response is strong INSIDE the analysed region. (v1 took the maximum over
    # the whole slab; when that maximum lay in an excluded strip - hole wall, bright surface layer - the
    # trial was dropped instead of being evaluated.)
    amax = float(np.abs(Ks)[m].max())
    if amax == 0:
        return None
    support = (np.abs(Ks) >= 0.2 * amax) & m

    def box(a, pad):
        rr = np.nonzero(a.any(axis=(0, 2)))[0]; cc = np.nonzero(a.any(axis=(0, 1)))[0]
        return (slice(None), slice(max(rr.min() - pad, 0), rr.max() + pad + 1), slice(max(cc.min() - pad, 0), cc.max() + pad + 1))

    ba = box(np.abs(Ksh) > 1e-3 * float(np.abs(Ksh).max()), 2)     # voxels whose value changes noticeably
    bb = box(support, 12)                                          # region search around the crack response
    Dl, ml, Kl = B.D[sl][ba], m[ba], Ksh[ba]
    Dsl, mls, Ksl, sup = B.Ds[sl][bb], m[bb], Ks[bb], support[bb]
    base_cnt = ((Dl < B.thr) & ml).reshape(nz, -1).sum(1)
    SK = np.where(m, Ksh, 0).reshape(nz, -1).sum(1, dtype=np.float64)
    nsl, vsl = B.n[sl], B.valid[sl]
    st = np.ones((3, 3, 3))
    res = []
    for f in scales:
        cnt = B.cnt[sl] + ((Dl + f * Kl < B.thr) & ml).reshape(nz, -1).sum(1) - base_cnt
        frac = float((cnt[vsl] / nsl[vsl]).max()) if vsl.any() else 0.0
        sumD = B.sumD.copy(); sumD[sl] += f * SK
        prof = sumD[B.valid] / B.n[B.valid]
        an = np.full(len(sumD), np.nan); an[B.valid] = prof - median_filter(prof, getattr(B, "mw", 51), mode="nearest")
        a_loc = an[sl][vsl]
        anom = float((-a_loc / B.sd).max()) if a_loc.size else 0.0
        dark = (Dsl + f * Ksl < B.thr_s) & mls
        lab, n = ndi.label(dark, structure=st)
        reg = 0
        if n:
            hit = np.unique(lab[sup & dark])
            hit = hit[hit > 0]
            if hit.size:
                reg = int(np.bincount(lab.ravel(), minlength=n + 1)[hit].max())
        res.append((frac, anom, reg))
    return np.array(res, float)


def verify_full(B, K, zk0, Ksh, i0, args, f):
    """Check of the linear superposition: insert the crack into the target volume, register again
    and recompute the statistics from scratch."""
    from scipy import ndimage as ndi
    tgt = B.tgt.copy()
    a = zk0 - B.z_first
    tgt[a:a + K.shape[0]] += f * K
    reg, _ = aw.register_blockwise(B.ref, tgt, args.block, weight=B.region if B.region is not None else B.mask)
    D2 = reg - B.ref
    del reg, tgt
    nz = Ksh.shape[0]; sl = slice(i0, i0 + nz)
    m = B.mask[sl]
    cnt = ((D2[sl] < B.thr) & m).reshape(nz, -1).sum(1)
    frac = float((cnt[B.valid[sl]] / B.n[sl][B.valid[sl]]).max())
    sumD = np.where(B.mask, D2, 0).reshape(D2.shape[0], -1).sum(1, dtype=np.float64)
    an = anomaly(B, sumD)
    anom = float((-an[sl][B.valid[sl]] / B.sd).max())
    Ks = ndi.gaussian_filter(Ksh, args.smooth)
    sup = (np.abs(Ks) >= 0.2 * float(np.abs(Ks)[m].max())) & m
    rr = np.nonzero(sup.any(axis=(0, 2)))[0]; cc = np.nonzero(sup.any(axis=(0, 1)))[0]
    bb = (slice(None), slice(max(rr.min() - 12, 0), rr.max() + 13), slice(max(cc.min() - 12, 0), cc.max() + 13))
    Ds2 = ndi.gaussian_filter(D2, args.smooth)[sl][bb]
    sup, m = sup[bb], m[bb]
    dark = (Ds2 < B.thr_s) & m
    lab, n = ndi.label(dark, structure=np.ones((3, 3, 3)))
    reg_sz = 0
    if n:
        hit = np.unique(lab[sup & dark]); hit = hit[hit > 0]
        if hit.size:
            reg_sz = int(np.bincount(lab.ravel(), minlength=n + 1)[hit].max())
    return [frac, anom, reg_sz]


# ----------------------------------------------------------------------------------------------
# POD statistics
# ----------------------------------------------------------------------------------------------
def first_detected(hit, openings):
    """Smallest opening from which the crack is detected at every larger opening (inf if never)."""
    ok = np.logical_and.accumulate(hit[::-1])[::-1]
    return float(openings[np.argmax(ok)]) if ok.any() else float("inf")


def binom_cdf(k, n, p):
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def pod_summary(wstar, groups, rng, n_boot=2000):
    """a50, a90 (empirical quantiles of the smallest detected opening), the distribution-free
    one-sided 95 % upper bound of a90, and a cluster bootstrap (clusters = comparisons)."""
    w = np.sort(np.asarray(wstar, float))
    n = len(w)
    if n == 0:
        return dict(n_trials=0)

    def q(x, p):
        x = np.sort(x); k = int(math.ceil(p * len(x))) - 1
        return float(x[min(max(k, 0), len(x) - 1)])

    rank = None
    for r in range(1, n + 1):
        if binom_cdf(r - 1, n, 0.9) >= 0.95:
            rank = r
            break
    out = dict(n_trials=n, n_detected=int(np.isfinite(w).sum()), a50=q(w, 0.5), a90=q(w, 0.9),
               a90_95=float(w[rank - 1]) if rank is not None else float("inf"),
               a90_95_rank=rank, min_detected=float(w[0]), max=float(w[-1]))
    g = np.asarray(groups)
    ug = np.unique(g)
    if len(ug) >= 3:
        byg = {u: np.asarray(wstar, float)[g == u] for u in ug}
        b = [q(np.concatenate([byg[u] for u in rng.choice(ug, len(ug))]), 0.9) for _ in range(n_boot)]
        out["a90_boot95"] = q(np.array(b), 0.95)
    return out


def jf(x):
    """JSON-safe float (inf / nan -> None)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jf(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def clean(d):
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [clean(v) for v in d]
    return jf(d)


# ----------------------------------------------------------------------------------------------
# sub-command: pod
# ----------------------------------------------------------------------------------------------
def window_key(info):
    return int(info["first_projection"]), int(info["last_projection"])


CRIT = ["dark_fraction", "anomaly", "region"]


def cmd_pod(args):
    rng = np.random.default_rng(0)
    folder = Path(args.dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    kdir = Path(args.kernel_dir) if getattr(args, "kernel_dir", None) else out / "kernels"
    kdir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    log(f"device: {device}")
    cfg = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))
    mu_range, crop = cfg["mu_range"], tuple(cfg["crop"])
    wins = sa.discover(folder)
    jobs = sa.plan(wins)
    last = args.last_prefracture_scan
    pre = [s for s in wins if s <= last]
    steps = [(j["ref"], t) for j in jobs if j["kind"] == "step" for t in j["targets"] if PAT_scan(t) in pre]
    controls = [(j["ref"], t) for j in jobs if j["kind"] == "control" for t in j["targets"]
                if args.all_controls or PAT_scan(t) in pre]
    if getattr(args, "control_orientation", "within") == "step":
        # Controls in the SAME orientation and angular offset as the step comparisons: a step is
        # window j of scan k minus the last window of scan k-1, so the control is window j of scan k
        # minus the last window of scan k (same scan; loading continued). Only scans whose last window covers the
        # same projections as the step references are used (scan 0007 ends with 295-851 and is left out).
        def wkey(tag):
            return window_key(json.loads((folder / f"{tag}.json").read_text(encoding="utf-8")))
        step_ref_keys = {wkey(r) for r, _ in steps}
        controls = []
        for s in pre:
            ws = wins[s]
            if len(ws) < 2 or wkey(ws[-1]) not in step_ref_keys:
                continue
            controls += [(ws[-1], t) for t in ws[:-1]]
        log(f"controls in step orientation (window j of scan k minus the last window of scan k): {len(controls)}")
    if getattr(args, "extra_matched", False):
        # additional MATCHED step comparisons: window j of scan k minus window j of scan k-1 whenever both cover
        # the same projections (the standard steps use the last window of scan k-1 as reference)
        def wkey2(tag):
            return window_key(json.loads((folder / f"{tag}.json").read_text(encoding="utf-8")))
        have = set(steps)
        extra = []
        for a, b in zip(pre[:-1], pre[1:]):
            refs = {wkey2(t): t for t in wins[a]}
            for t in wins[b]:
                r = refs.get(wkey2(t))
                if r is not None and (r, t) not in have:
                    extra.append((r, t))
        steps = steps + extra
        log(f"extra matched step comparisons (window j of scan k minus window j of scan k-1): {len(extra)}")
    if args.max_pairs:
        steps = steps[:args.max_pairs]; controls = controls[:args.max_pairs]
        log(f"QUICK TEST: only the first {args.max_pairs} step and control comparison(s); the numbers of this pass "
            "are preliminary and are replaced by the full run")
    log(f"{len(steps)} pre-fracture step comparisons, {len(controls)} control comparisons")

    # ---- reference volume: contrast map, hole, sites --------------------------------------
    mid = pre[len(pre) // 2]
    kref = args.kernel_ref or wins[mid][len(wins[mid]) // 2]
    vref, iref = aw.load_volume(folder, kref, mu_range)
    z_first = iref["slices"][0]
    vox = float(iref["voxel_mm"])
    amask, body, sm, minfo = build_mask(vref, z_first, vox, args)      # body = material (specimen minus hole)
    (out / "mask_info.json").write_text(json.dumps(clean(minfo), indent=1), encoding="utf-8")
    if minfo.get("method") != "legacy":
        import specimen_mask as smk
        smk.qc_figure(out / "mask_reference.png", vref, amask, body, z_first,
                      [z_first + vref.shape[0] // 4, int(round(minfo["hole"]["slice"])), z_first + 3 * vref.shape[0] // 4],
                      f"analysis mask, reference {kref}")
        log(f"mask: body {minfo['body_area_mm2_median']:.2f} mm2 per slice ({minfo.get('body_area_check', '-')}), "
            f"analysed {100 * minfo['mask_fraction_of_body_median']:.0f} % of the body")
    hole = locate_hole(vref, z_first, args.hole_z[0], args.hole_z[1], int(round(0.3 / vox)))
    r_h = hole_radius_vox(args, folder, hole, vox)
    contrast = np.clip(sm - hole["mu_void"], 0, None).astype(np.float32)
    ctag = ""
    if getattr(args, "contrast_mode", "map") == "uniform":
        # sensitivity case: one uniform material-minus-void contrast instead of the smoothed attenuation map
        contrast = np.full_like(contrast, float(hole["mu_material"] - hole["mu_void"]))
        ctag = "_uniform"
        log(f"uniform crack contrast {hole['mu_material'] - hole['mu_void']:.4f} 1/mm (material minus void)")
    del sm, vref
    zs0 = int(round(hole["slice"]))

    def site_list(offsets):
        return [zs0 + o for o in offsets if args.core[0] + 40 <= zs0 + o <= args.core[1] - 40]

    log(f"reference volume {kref}: hole at slice {hole['slice']:.1f}, column {hole['col']:.1f}, "
        f"radius used {r_h * vox * 1e3:.0f} um; void level {hole['mu_void']:.3f}, material {hole['mu_material']:.3f} 1/mm")
    surf = {}
    for sname in args.surfaces:
        if sname == "planar":
            surf[sname] = dict(relief=None, info=None, sites=site_list(args.site_offsets), half=args.kernel_half)
        else:
            R, info = measured_relief(args, contrast.shape[1:], hole["col"], vox)
            b2 = body[min(max(zs0 - z_first, 0), body.shape[0] - 1)]
            lo_r, hi_r = np.percentile(R[b2], [0.5, 99.5])          # isolated protrusions are clipped
            R = np.clip(R, lo_r, hi_r)
            info.update(relief_sd_um=float(R[b2].std() * vox * 1e3),
                        relief_range_um=[float(lo_r * vox * 1e3), float(hi_r * vox * 1e3)],
                        clipped_to_percentiles=[0.5, 99.5])
            surf[sname] = dict(relief=R, info=info, sites=site_list(args.measured_site_offsets),
                               half=args.kernel_half + int(math.ceil(float(np.abs(R).max()))))
            log(f"measured fracture relief mapped: SD {info['relief_sd_um']:.0f} um, "
                f"range {info['relief_range_um'][0]:.0f} .. {info['relief_range_um'][1]:.0f} um")
        log(f"surface '{sname}': crack planes at slices {surf[sname]['sites']}")
    rings = ring_edges(args, r_h, vox)
    names = shape_names(args)
    w_ref_mm = args.w_ref_um / 1e3
    openings = np.geomspace(args.w_min_um, args.w_max_um, args.n_openings)
    scales = np.r_[0.0, openings / args.w_ref_um]
    coverage = {}
    for sname, S in surf.items():
        for site in S["sites"]:
            for ri, nm in enumerate(names):
                coverage[f"{sname}|{site}|{nm}"] = crack_coverage(contrast, body, amask, S["relief"], site, z_first,
                                                                 hole["col"], rings[0][0], rings[ri][1], vox)
    del amask
    for sname, S in surf.items():
        for nm in names:
            c = [coverage[f"{sname}|{site}|{nm}"]["signal_fraction_analysed"] for site in S["sites"]]
            log(f"  crack signal inside the analysed region, {sname} {nm}: " + ", ".join(
                f"slice {st}: {100 * x:.0f} %" for st, x in zip(S["sites"], c)))
    blur = (float(args.blur_sigma_row_px if args.blur_sigma_row_px is not None else args.blur_sigma_px),
            float(args.blur_sigma_px))
    btag = "" if blur == (0.0, 0.0) else f"_blur{blur[0]:.2f}x{blur[1]:.2f}"
    if btag:
        log(f"crack-only projections blurred with a Gaussian of sigma {blur[0]:.2f} (rows) x {blur[1]:.2f} (columns) "
            "detector pixels before reconstruction")
    config = dict(version=5, registration='least squares, cross-section incl. faces', mask=getattr(args, 'mask_method', 'geometric'), surfaces={k: v["sites"] for k, v in surf.items()}, shapes=names, openings=np.round(openings, 6).tolist(),
                  w_ref_um=args.w_ref_um, k=args.k, smooth=args.smooth, core=list(args.core), kernel_ref=kref)
    if getattr(args, "median_window", 51) != 51:
        config["median_window"] = int(args.median_window)
    config_ctrl = dict(config)          # controls carry no crack: independent of the blur, re-usable
    if ctag:
        config["contrast_mode"] = "uniform"
    if btag:
        config["blur_px"] = list(blur)

    # ---- kernels -------------------------------------------------------------------------
    types = {}
    for _, t in steps + controls:
        info = json.loads((folder / f"{t}.json").read_text(encoding="utf-8"))
        types.setdefault(window_key(info), info["scan"])
    scan_cache = {}
    rargs = SimpleNamespace(pad=args.pad, zchunk=16, batch=8)

    def kernel(sname, wk, site, ri):
        f = kdir / f"K_{sname}_p{wk[0]:04d}-{wk[1]:04d}_z{site}_ring{ri}{btag}{ctag}.npz"
        if f.exists():
            return np.load(f)["K"].astype(np.float32)
        sc_name = types[wk]
        if sc_name not in scan_cache:
            sc = ir.Scan(Path(args.data) / sc_name)
            cor = sc.cor_rec if sc.cor_rec is not None else sc.cor_acq
            scan_cache[sc_name] = (sc, ir.Geometry(sc, cor, args.rot_sign, args.parker_sign, (0.0, 0.0)), detector_shape(sc))
        sc, geo, det = scan_cache[sc_name]
        S = surf[sname]
        el = crack_elements(contrast, body, S["relief"], site, z_first, hole["col"], rings[ri], geo, crop, w_ref_mm, args.ss)
        z_list = list(range(site - S["half"], site + S["half"] + 1))
        t0 = time.time()
        if len(el) == 0:
            K = np.zeros((len(z_list), crop[1] - crop[0], crop[3] - crop[2]), np.float32)
        else:
            K = reconstruct_delta(el, sc, geo, list(range(wk[0], wk[1] + 1)), z_list, crop, det, device, rargs,
                                  blur=blur)
        np.savez_compressed(f, K=K.astype(np.float16), site=site, window=np.array(wk), ring=ri,
                            w_ref_um=args.w_ref_um, n_elements=len(el), blur_px=np.array(blur))
        log(f"  kernel {sname}, window {wk[0]}-{wk[1]}, site {site}, ring {ri}: {len(el)} elements, "
            f"min {K.min():+.4f} 1/mm, {time.time() - t0:.1f} s")
        return K.astype(np.float16).astype(np.float32)

    n_k = sum(len(v["sites"]) for v in surf.values()) * len(types) * len(rings)
    log(f"response kernels: {n_k} (reference opening {args.w_ref_um:g} um); existing ones are re-used")
    for sname, S in surf.items():
        for wk in types:
            for site in S["sites"]:
                for ri in range(len(rings)):
                    kernel(sname, wk, site, ri)

    def evaluate(B, sc_list, keep_last=False):
        """Trial statistics for every surface / site / shape. keep_last: also return the arrays of the
        first full-section trial (used for the check of the linear superposition)."""
        wk = window_key(B.tgt_info)
        rows, kept = [], None
        for sname, S in surf.items():
            for site in S["sites"]:
                Kc = None
                for ri, nm in enumerate(names):
                    K = kernel(sname, wk, site, ri)
                    Kc = K if Kc is None else Kc + K              # footprints are nested: cumulative rings
                    Ksh, i0 = shift_kernel(Kc, site - S["half"], B, args.kpad)
                    St = trial_statistics(B, Ksh, i0, args, sc_list)
                    if St is None:
                        continue
                    rows.append(dict(surface=sname, site=site, shape=nm, stats=St.tolist()))
                    if keep_last and kept is None and ri == len(names) - 1:
                        kept = (rows[-1], Kc.copy(), Ksh, i0, St, S)
        return rows, kept

    def cached(f, cfg=None):
        if f.exists() and not args.redo:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("config") == clean(config if cfg is None else cfg):
                return d
        return None

    # ---- controls: thresholds ------------------------------------------------------------
    cache = out / "pairs"; cache.mkdir(exist_ok=True)
    nulls = []
    for ci, (ref_tag, tgt_tag) in enumerate(controls):
        f = cache / f"control__{tgt_tag}__minus__{ref_tag}.json"
        d = cached(f, config_ctrl)
        if d is None:
            log(f"control {ci + 1}/{len(controls)}: {tgt_tag} minus {ref_tag}")
            B = pair_baseline(args, folder, mu_range, ref_tag, tgt_tag)
            d = dict(config=config_ctrl, reference=ref_tag, target=tgt_tag, **null_statistics(B, args),
                     local=evaluate(B, [0.0])[0])
            f.write_text(json.dumps(clean(d)), encoding="utf-8")
            del B
        nulls.append(d)
    if not nulls:
        raise SystemExit("no control comparisons found")
    Tg = np.array([max(r["frac_max"] for r in nulls), max(r["anom_max"] for r in nulls),
                   max(r["region_max"] for r in nulls)], float)
    Tl = {}
    for r in nulls:
        for q in r["local"]:
            key = (q["surface"], q["shape"])
            v = np.array(q["stats"][0], float)
            Tl[key] = np.maximum(Tl[key], v) if key in Tl else v
    n_loc = {k: sum(1 for r in nulls for q in r["local"] if (q["surface"], q["shape"]) == k) for k in Tl}
    log(f"global thresholds from {len(nulls)} controls (most extreme value in the core): dark fraction "
        f"{100 * Tg[0]:.4f} %, anomaly {Tg[1]:.2f} SD, region {Tg[2]:.0f} voxels")

    # ---- steps: insertion ----------------------------------------------------------------
    trials, ver, step_nulls = [], [], []
    for pi, (ref_tag, tgt_tag) in enumerate(steps):
        f = cache / f"step__{tgt_tag}__minus__{ref_tag}.json"
        d = cached(f)
        if d is None:
            log(f"step {pi + 1}/{len(steps)}: {tgt_tag} minus {ref_tag}")
            do_ver = args.verify_full and pi < args.verify_full
            args_v = args.verify_full
            args.verify_full = 1 if do_ver else 0
            B = pair_baseline(args, folder, mu_range, ref_tag, tgt_tag)
            args.verify_full = args_v
            rows, kept = evaluate(B, scales, keep_last=bool(do_ver))
            for r in rows:
                r.update(reference=ref_tag, target=tgt_tag, load_N=B.tgt_info.get("load_end_N"),
                         sigma=B.sigma, sigma_s=B.sigma_s)
            v_here = []
            if do_ver and kept is not None:
                r, Kc, Ksh, i0, St, S = kept
                j = int(np.argmin(np.abs(openings - args.verify_um)))
                full = verify_full(B, Kc, r["site"] - S["half"], Ksh, i0, args, scales[1 + j])
                v_here.append(dict(target=tgt_tag, surface=r["surface"], site=r["site"], shape=r["shape"],
                                   opening_um=float(openings[j]), superposition=St[1 + j].tolist(), full_reanalysis=full))
                log(f"  check of linear superposition at {openings[j]:.2f} um: superposition "
                    f"{np.round(St[1 + j], 5).tolist()} vs full re-analysis {np.round(full, 5).tolist()}")
            d = dict(config=config, rows=rows, verification=v_here)
            f.write_text(json.dumps(clean(d)), encoding="utf-8")
            del B, kept
        if getattr(args, "step_nulls", False) and "null" not in d:
            log(f"  baseline statistics (no crack) of {tgt_tag} minus {ref_tag}")
            Bn = pair_baseline(args, folder, mu_range, ref_tag, tgt_tag)
            d["null"] = null_statistics(Bn, args)
            d["profile"] = dict(z=Bn.z.tolist(), n=Bn.n.tolist(), sumD=Bn.sumD.tolist())
            f.write_text(json.dumps(clean(d)), encoding="utf-8")
            del Bn
        if "null" in d:
            step_nulls.append(dict(reference=ref_tag, target=tgt_tag, **{k: d["null"][k] for k in
                                   ("frac_max", "anom_max", "region_max", "sigma", "sigma_s", "sd_anomaly")}))
        trials += d["rows"]
        ver += d.get("verification", [])

    # ---- POD ----------------------------------------------------------------------------
    import pandas as pd
    if step_nulls:
        pd.DataFrame(step_nulls).to_csv(out / "step_nulls.csv", index=False, encoding="utf-8-sig")
    recs = []
    for r in trials:
        S = np.array(r["stats"], float)
        b, S = S[0], S[1:]
        rec = dict(surface=r["surface"], reference=r["reference"], target=r["target"], site=r["site"],
                   shape=r["shape"], load_N=r["load_N"])
        for rule, T in (("global", Tg), ("local", Tl[(r["surface"], r["shape"])])):
            hit = S > T[None]
            rec[f"{rule}_baseline_exceeds"] = bool((b > T).any())
            for k, c in enumerate(CRIT):
                rec[f"{rule}_wstar_{c}_um"] = first_detected(hit[:, k], openings)
            rec[f"{rule}_wstar_any_um"] = first_detected(hit.any(1), openings)
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(out / "pod_trials.csv", index=False, encoding="utf-8-sig")
    summ = dict(note="All cracks are SYNTHETIC, inserted in the projection domain. Openings up to about one voxel; "
                     f"responses scale linearly with opening (voxel {vox * 1e3:.2f} um). null/None = not detected "
                     "within the range tested.",
                kernel_reference=kref, blur_px_rows_columns=list(blur), hole=hole, hole_radius_vox=r_h, shapes=names, openings_um=openings.tolist(),
                w_ref_um=args.w_ref_um, surfaces={k: dict(sites=v["sites"], relief=v["info"]) for k, v in surf.items()},
                decision_rules=dict(
                    **{"global": "REPORTED. Statistic above its most extreme value anywhere in the core slices of the "
                                 "control comparisons."},
                    local="NOT USED: thresholds from the controls at the same planes and footprints only; with 8 "
                          "controls these thresholds are too low (many trials exceed them without any crack)."),
                coverage=coverage,
                thresholds_global=dict(dark_fraction=Tg[0], anomaly_SD=Tg[1], region_voxels=Tg[2], n_controls=len(nulls)),
                control_orientation=getattr(args, "control_orientation", "within"),
                thresholds_by_control_target_window={w: dict(
                    dark_fraction=max(r["frac_max"] for r in nulls if r["target"].split("_", 2)[2] == w),
                    anomaly_SD=max(r["anom_max"] for r in nulls if r["target"].split("_", 2)[2] == w),
                    region_voxels=max(r["region_max"] for r in nulls if r["target"].split("_", 2)[2] == w),
                    n_controls=sum(1 for r in nulls if r["target"].split("_", 2)[2] == w))
                    for w in sorted({r["target"].split("_", 2)[2] for r in nulls})},
                thresholds_local={f"{k[0]}|{k[1]}": dict(dark_fraction=v[0], anomaly_SD=v[1], region_voxels=v[2],
                                                         n_null=n_loc[k]) for k, v in Tl.items()},
                controls=[{k: v for k, v in r.items() if k not in ("local", "config")} for r in nulls],
                n_steps=len(steps), verification=ver, results={})
    for sname in surf:
        summ["results"][sname] = {}
        for nm in names:
            d = df[(df["surface"] == sname) & (df["shape"] == nm)] if len(df) else df
            res = {}
            for rule in ("global", "local"):
                v = d[~d[f"{rule}_baseline_exceeds"]] if len(d) else d
                res[rule] = {c: pod_summary(v[f"{rule}_wstar_{c}_um"].values, v["target"].values, rng) for c in CRIT + ["any"]}
                res[rule]["n_baseline_exceeding"] = int(d[f"{rule}_baseline_exceeds"].sum()) if len(d) else 0
            summ["results"][sname][nm] = res
    summ["results_by_site_global"] = {}
    for sname, S in surf.items():
        for site in S["sites"]:
            for nm in names:
                d = df[(df["surface"] == sname) & (df["shape"] == nm) & (df["site"] == site)] if len(df) else df
                v = d[~d["global_baseline_exceeds"]] if len(d) else d
                summ["results_by_site_global"][f"{sname}|{site}|{nm}"] = dict(
                    any=pod_summary(v["global_wstar_any_um"].values, v["target"].values, rng),
                    n_baseline_exceeding=int(d["global_baseline_exceeds"].sum()) if len(d) else 0,
                    coverage=coverage[f"{sname}|{site}|{nm}"])
    (out / "pod_summary.json").write_text(json.dumps(clean(summ), indent=1, ensure_ascii=False), encoding="utf-8")

    if len(df):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(surf), figsize=(6.2 * len(surf), 4.2), constrained_layout=True, squeeze=False)
        for a_, sname in zip(ax[0], surf):
            zh = int(round(hole["slice"]))
            for i, nm in enumerate(names):
                d = df[(df["surface"] == sname) & (df["shape"] == nm)]
                d = d[~d["global_baseline_exceeds"]]
                for sub, ls, lab in ((d, "-", "all planes"), (d[d["site"] == zh], ":", "hole plane")):
                    w = sub["global_wstar_any_um"].values
                    if len(w):
                        a_.step(openings, [(w <= o).mean() for o in openings], where="post", ls=ls, color=f"C{i}",
                                label=f"{nm}, {lab} (n={len(w)})")
            a_.axhline(0.9, color="0.5", lw=0.8, ls=":")
            a_.set_xscale("log"); a_.set_ylim(-0.03, 1.03)
            a_.set_xlabel("crack opening (µm)"); a_.set_ylabel("probability of detection")
            a_.set_title(f"{sname} crack surface (synthetic cracks, projection-domain insertion)", fontsize=9)
            a_.legend(fontsize=7)
        fig.savefig(out / "pod_curves.png", dpi=180); plt.close(fig)
    for sname in surf:
        for nm in names:
            for rule in ("global",):
                r = summ["results"][sname][nm][rule]["any"]
                if r.get("n_trials"):
                    log(f"{sname:8s} {nm:13s} {rule:6s}: n = {r['n_trials']:3d}, a50 = {r['a50']:.2f} um, "
                        f"a90 = {r['a90']:.2f} um, a90/95 = {r['a90_95']:.2f} um")
    log(f"done -> {out}")


def PAT_scan(tag):
    return sa.PAT.match(tag).group(1)


# ----------------------------------------------------------------------------------------------
# sub-command: tradeoff
# ----------------------------------------------------------------------------------------------
def cmd_tradeoff(args):
    from scipy import ndimage as ndi
    from scipy.ndimage import shift as nd_shift
    import pandas as pd
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    log(f"device: {device}")
    cfg = json.loads((Path(args.dir) / "recon_config.json").read_text(encoding="utf-8"))
    crop = tuple(cfg["crop"])
    scans = [ir.Scan(Path(args.data) / s) for s in args.scans]
    rargs = SimpleNamespace(pad=args.pad, zchunk=16, batch=8)
    z_list = list(range(args.z[0], args.z[1] + 1))
    data = []
    for sc in scans:
        cor = sc.cor_rec if sc.cor_rec is not None else sc.cor_acq
        geo = ir.Geometry(sc, cor, args.rot_sign, args.parker_sign, (0.0, 0.0))
        flat, dark = sc.flat_dark()
        ring = ir.ring_profile(sc, [i for i in range(0, sc.n, 4) if i in sc.proj], flat, dark, 15)
        data.append((sc, geo, flat, dark, ring))
        log(f"{sc.name}: ring profile ready")
    sc0, geo0 = data[0][0], data[0][1]
    Lmin, half_fan = ir.min_short_scan(sc0, geo0.cor)
    lengths = sorted(set([max(n, Lmin) for n in args.lengths] + [sc0.n]))
    det = flat.shape
    vox = sc0.voxel
    rows = []
    ref_full, setup = None, None
    for N in sorted(lengths, reverse=True):
        full = N >= sc0.n
        a = 0 if full else int(round(args.centre - N / 2))
        a = min(max(a, 0), sc0.n - N)
        idx = list(range(a, a + N))
        vols = []
        for sc, geo, flat, dark, ring in data:
            ir_log = ir.log; ir.log = lambda *x, **k: None
            try:
                vols.append(ir.reconstruct(sc, idx, geo, z_list, crop, flat, dark, device, rargs, full_scan=full, ring_prof=ring))
            finally:
                ir.log = ir_log
        A, Bv = vols
        if setup is None:                       # first pass = full scan: mask, hole, contrast, site
            mask, body, sm, minfo_t = build_mask(A, z_list[0], vox, args)
            region_t = reg_region(body, z_list[0], minfo_t, mask)
            hole = locate_hole(A, z_list[0], z_list[0], z_list[-1], int(round(0.3 / vox)))
            r_h = hole_radius_vox(args, args.dir, hole, vox)
            contrast = np.clip(sm - hole["mu_void"], 0, None).astype(np.float32)
            site = int(round(hole["slice"])) + args.site_offset
            rings = [(r_h, r_h + args.length_mm / vox), (r_h + args.length_mm / vox, np.inf)]
            setup = True
            ref_full = A.copy()
            log(f"hole at slice {hole['slice']:.1f}, column {hole['col']:.1f}; test site slice {site}")
        s, _ = aw.phase_shift3(A, Bv)
        s, _ = aw.lk_refine(A, Bv, s, region_t)
        D = nd_shift(Bv, s, order=aw.INTERP_ORDER, mode="nearest") - A
        d = D[mask]; med = float(np.median(d)); sigma = float(1.4826 * np.median(np.abs(d - med)))
        Ds = ndi.gaussian_filter(D, args.smooth)[mask]
        sigma_s = float(1.4826 * np.median(np.abs(Ds - np.median(Ds))))
        e = 20
        corr_full = float(np.corrcoef(A[:, e:-e, e:-e].ravel(), ref_full[:, e:-e, e:-e].ravel())[0, 1])
        ven = ir.vendor_compare(sc0, A, z_list, crop, args.vendor_z)
        rec = dict(n_projections=N, angular_range_deg=round(N * sc0.angle_step_deg(), 1),
                   duration_s=round(N * args.exposure_s, 1), first_projection=a, mode="full scan" if full else "short scan (Parker)",
                   sigma_D=sigma, sigma_D_smoothed=sigma_s, corr_with_own_full_scan=corr_full,
                   corr_with_vendor=float(np.mean([v["correlation"] for v in ven])) if ven else None,
                   registration_shift_vox=[round(float(x), 3) for x in s])
        zk = list(range(site - args.kernel_half, site + args.kernel_half + 1))
        Kc = None
        for nm, ring in zip((f"a={args.length_mm:g}mm", "full-section"), rings):
            el = crack_elements(contrast, body, None, site, z_list[0], hole["col"], ring, geo0, crop, args.w_ref_um / 1e3, args.ss)
            K = reconstruct_delta(el, sc0, geo0, idx, zk, crop, det, device, rargs, full_scan=full)
            Kc = K if Kc is None else Kc + K
            Ks = ndi.gaussian_filter(Kc, args.smooth)
            mk = mask[zk[0] - z_list[0]:zk[-1] - z_list[0] + 1]
            vals = np.sort(Ks[mk])
            v = float(vals[min(args.min_voxels, len(vals)) - 1])          # min_voxels-th most negative response
            rec[f"response_{nm}_per_um"] = v / args.w_ref_um
            rec[f"w_detect_{nm}_um"] = float(args.k * sigma_s / abs(v) * args.w_ref_um) if v < 0 else None
        rows.append(rec)
        log(f"N = {N:4d} ({rec['angular_range_deg']:.0f} deg, {rec['duration_s']:.0f} s): sigma_s {sigma_s:.5f}, "
            f"corr with full scan {corr_full:.3f}, w_detect " +
            ", ".join(f"{k[9:-3]} {v:.2f} um" for k, v in rec.items() if k.startswith("w_detect") and v))
    df = pd.DataFrame(rows).sort_values("n_projections")
    df.to_csv(out / "tradeoff.csv", index=False, encoding="utf-8-sig")
    (out / "tradeoff.json").write_text(json.dumps(clean(dict(
        scans=args.scans, slices=args.z, site=site, hole=hole, k=args.k, min_voxels=args.min_voxels,
        criterion=f"opening at which the smoothed crack response is below -{args.k:g} sigma in at least "
                  f"{args.min_voxels} voxels (noise-free expectation)", rows=df.to_dict("records"))), indent=1), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    t = df["duration_s"]
    ax[0].plot(t, df["sigma_D_smoothed"], "o-"); ax[0].set_ylabel("noise of the smoothed difference (1/mm)")
    for c in [c for c in df.columns if c.startswith("w_detect")]:
        ax[1].plot(t, df[c], "o-", label=c[9:-3])
    ax[1].set_ylabel("detectable opening (µm)"); ax[1].legend(fontsize=8)
    ax[2].plot(t, df["corr_with_own_full_scan"], "o-", label="own full-scan reconstruction")
    if df["corr_with_vendor"].notna().any():
        ax[2].plot(t, df["corr_with_vendor"], "s--", label="vendor reconstruction")
    ax[2].set_ylabel("correlation"); ax[2].legend(fontsize=8)
    for a_ in ax:
        a_.set_xlabel("time span of the window (s)")
    fig.suptitle("Temporal resolution against detectability (synthetic planar crack, projection-domain insertion)", fontsize=10)
    fig.savefig(out / "tradeoff.png", dpi=180); plt.close(fig)
    log(f"done -> {out}")


# ----------------------------------------------------------------------------------------------
# sub-command: selftest
# ----------------------------------------------------------------------------------------------
def fake_scan(n=360, ncols=192, nrows=96, sod=44.0, sdd=550.0, du=0.15):
    vox = du * sod / sdd
    s = SimpleNamespace(sdd=sdd, sod=sod, du=du, cv=(nrows - 1) / 2 + 0.3, voi=(0, ncols, 0, ncols, 0, nrows - 1),
                        voxel=vox, n=n, last_angle=360.0, name="fake")
    s.angle_step_deg = lambda: s.last_angle / s.n
    return s


def cmd_selftest(args):
    device = pick_device(args.device)
    sc = fake_scan()
    N = sc.voi[1]
    rargs = SimpleNamespace(pad=64, zchunk=16, batch=8)
    crop = (30, 162, 40, 150)
    ok = True
    for rot, psign in ((-1, 1), (1, -1)):          # the two consistent sign conventions
        geo = ir.Geometry(sc, cor=(N - 1) / 2 + 1.7, rot_sign=rot, parker_sign=psign)
        Lmin, _ = ir.min_short_scan(sc, geo.cor)
        z0 = 60.0
        # a small square sheet, 9 x 9 voxels, off-centre, sub-voxel position, integrated attenuation 1 each
        rr, cc = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), indexing="ij")
        r_c, c_c = 70.3, 55.6                                  # position in crop coordinates
        X = ((c_c + cc.ravel() + crop[2]) - (N - 1) / 2) * geo.vox
        Y = -((r_c + rr.ravel() + crop[0]) - (N - 1) / 2) * geo.vox
        m = -0.4 * 0.5 * geo.vox * geo.vox ** 2                # contrast 0.4 1/mm, opening 0.5 voxel
        el = np.c_[X, Y, np.full(X.size, z0), np.full(X.size, m)]
        z_list = list(range(52, 69))
        for name, idx, full in (("full scan", list(range(sc.n)), True), ("short scan", list(range(40, 40 + Lmin)), False)):
            K = reconstruct_delta(el, sc, geo, idx, z_list, crop, (96, N), device, rargs, full_scan=full)
            tot = K.sum() * geo.vox ** 3
            w = np.clip(-K, 0, None)
            rr0, cc0 = int(round(r_c)), int(round(c_c))   # centroid in a local box (short-scan streaks excluded)
            w[:, :rr0 - 9], w[:, rr0 + 10:], w[:, :, :cc0 - 9], w[:, :, cc0 + 10:] = 0, 0, 0, 0
            zc = (w.sum((1, 2)) * np.array(z_list)).sum() / w.sum()
            rc = (w.sum((0, 2)) * np.arange(K.shape[1])).sum() / w.sum()
            cc_ = (w.sum((0, 1)) * np.arange(K.shape[2])).sum() / w.sum()
            exp = m * X.size
            good = abs(tot / exp - 1) < 0.08 and abs(zc - z0) < 0.15 and abs(rc - r_c) < 0.2 and abs(cc_ - c_c) < 0.2
            ok &= good
            log(f"rot {rot:+d} / parker {psign:+d}, {name}: integral {tot / exp:.3f} of expected; centroid slice {zc:.2f} (true {z0}), "
                f"row {rc:.2f} (true {r_c}), col {cc_:.2f} (true {c_c}); peak {K.min():+.4f} 1/mm  "
                f"[{'OK' if good else 'FAIL'}]")
        # projection-domain blur: the integral is kept, the peak drops, the centroid stays
        Kb = reconstruct_delta(el, sc, geo, list(range(40, 40 + Lmin)), z_list, crop, (96, N), device, rargs,
                               blur=(1.0, 1.0))
        Ku = reconstruct_delta(el, sc, geo, list(range(40, 40 + Lmin)), z_list, crop, (96, N), device, rargs)
        ratio = Kb.sum() / Ku.sum()
        pz_b, pz_u = Kb.sum((1, 2)).min(), Ku.sum((1, 2)).min()
        good = abs(ratio - 1) < 0.03 and pz_b > pz_u
        ok &= good
        log(f"rot {rot:+d}: blur sigma 1 px keeps {ratio:.3f} of the integral; slice-sum peak {pz_b / pz_u:.2f} of the "
            f"unblurred one [{'OK' if good else 'FAIL'}]")
    # order-statistic bound: with n = 29 the largest value is the 90/95 bound (classical 29-of-29 rule)
    r = pod_summary(np.arange(1, 30, dtype=float), np.arange(29) % 7, np.random.default_rng(0), 200)
    good = r["a90_95_rank"] == 29
    ok &= good
    log(f"order statistics: n = 29 -> rank {r['a90_95_rank']} [{'OK' if good else 'FAIL'}]")
    good = first_detected(np.array([0, 1, 0, 1, 1], bool), np.array([1., 2, 3, 4, 5])) == 4.0
    ok &= good
    log(f"first-detected rule [{'OK' if good else 'FAIL'}]")
    log("SELFTEST " + ("PASSED" if ok else "FAILED"))
    if not ok:
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------

def cmd_regions(args):
    """Position, size and surroundings of the largest dark regions of selected comparisons (no inserted cracks)."""
    from scipy import ndimage as ndi
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    folder = Path(args.dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))
    args.verify_full = 0
    rows = []
    for pair in args.pairs:
        ref_tag, tgt_tag = pair.split(":")
        log(f"{tgt_tag} - {ref_tag}")
        B = pair_baseline(args, folder, cfg["mu_range"], ref_tag, tgt_tag)
        vox_mm = float(B.ref_info["voxel_mm"]); H = B.minfo["hole"]
        dark = (B.Ds < B.thr_s) & B.mask
        lab, n = ndi.label(dark, structure=np.ones((3, 3, 3)))
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        sizes = ndi.sum(dark, lab, index=idx)
        com = np.array(ndi.center_of_mass(dark, lab, index=idx))
        meanD = ndi.mean(B.Ds, lab, index=idx)
        cz = com[:, 0] + B.z_first
        ok = (cz >= args.core[0]) & (cz <= args.core[1]) & (sizes >= args.min_voxels)
        order = idx[ok][np.argsort(-sizes[ok])][:args.top]
        objs = ndi.find_objects(lab)
        # in-plane distance (voxels) of every analysed voxel to the nearest voxel outside the analysis mask
        for rank, k in enumerate(order, 1):
            sl = objs[k - 1]; z0, z1 = sl[0].start, sl[0].stop
            reg = lab[sl] == k
            dist = np.stack([ndi.distance_transform_edt(B.mask[z]) for z in range(z0, z1)])
            dist = dist[(slice(None),) + sl[1:]]
            zc, yc, xc = com[k - 1]; zc_abs = zc + B.z_first
            hole_col = H["col_a"] + H["col_b"] * yc
            d_hole = np.hypot(xc - hole_col, zc_abs - H["slice"]) - H["r_vox"]
            rows.append(dict(reference=ref_tag, target=tgt_tag, rank=rank, voxels=int(sizes[k - 1]),
                             volume_mm3=float(sizes[k - 1] * vox_mm ** 3), centroid_slice=float(zc_abs),
                             centroid_row=float(yc), centroid_col=float(xc), slices=f"{z0 + B.z_first}-{z1 - 1 + B.z_first}",
                             rows=f"{sl[1].start}-{sl[1].stop - 1}", cols=f"{sl[2].start}-{sl[2].stop - 1}",
                             mean_Ds=float(meanD[k - 1]), threshold_Ds=float(B.thr_s),
                             dist_to_hole_wall_mm=float(d_hole * vox_mm), hole_slice=float(H["slice"]),
                             min_dist_to_mask_edge_vox=float(dist[reg].min()), median_dist_to_mask_edge_vox=float(np.median(dist[reg]))))
            if rank == 1:
                zi, yi = int(round(zc)), int(round(yc))
                fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
                for a_, img, m_, ttl in [(ax[0], B.Ds[zi], lab[zi] == k, f"slice {zi + B.z_first}"),
                                         (ax[1], B.Ds[:, yi, :], lab[:, yi, :] == k, f"row {yi} (slices vertical)")]:
                    a_.imshow(img, cmap="gray", vmin=-0.015, vmax=0.015, origin="lower" if a_ is ax[1] else "upper")
                    if m_.any():
                        a_.contour(m_, levels=[0.5], colors="r", linewidths=0.8, origin="lower" if a_ is ax[1] else "upper")
                    a_.set_title(ttl)
                fig.suptitle(f"{tgt_tag} - {ref_tag}: largest dark region, {int(sizes[k - 1])} voxels")
                fig.tight_layout(); fig.savefig(out / f"region__{tgt_tag}__minus__{ref_tag}.png", dpi=150); plt.close(fig)
        del B
    pd.DataFrame(rows).to_csv(out / "regions.csv", index=False, encoding="utf-8-sig")
    log(f"written {out / 'regions.csv'}")


def cmd_zonemap(args):
    """Where in the cross-section a slice-mean change sits: sums of D (no inserted crack) per slice and per
    lateral bin (distance from the hole axis across the width) and per thickness bin, plus slab-mean maps."""
    from scipy import ndimage as ndi
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    folder = Path(args.dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))
    args.verify_full = 0
    for pair in args.pairs:
        ref_tag, tgt_tag = pair.split(":")
        f = out / f"zonemap__{tgt_tag}__minus__{ref_tag}.npz"
        if f.exists() and not args.redo:
            log(f"exists: {f.name}"); continue
        log(f"{tgt_tag} - {ref_tag}")
        B = pair_baseline(args, folder, cfg["mu_range"], ref_tag, tgt_tag)
        vox = float(B.ref_info["voxel_mm"]); H = B.minfo["hole"]
        nz, ny, nx = B.D.shape
        rr = np.arange(ny, dtype=np.float64)[:, None]; cc = np.arange(nx, dtype=np.float64)[None, :]
        xrel = (cc - (H["col_a"] + H["col_b"] * rr)) * vox                       # mm across the width, 0 = hole axis
        nxb = int(round(2 * args.xmax_mm / args.bin_mm))
        xb = np.clip(np.floor((xrel + args.xmax_mm) / args.bin_mm).astype(int), 0, nxb - 1)
        rb = np.clip((np.broadcast_to(rr, (ny, nx)) * vox / args.bin_mm).astype(int), 0, None)
        nrb = int(rb.max()) + 1
        Sx = np.zeros((nz, nxb)); Nx = np.zeros((nz, nxb)); Sr = np.zeros((nz, nrb)); Nr = np.zeros((nz, nrb))
        for k in range(nz):
            m = B.mask[k]
            if not m.any():
                continue
            d = B.D[k][m]
            Sx[k] = np.bincount(xb[m], weights=d, minlength=nxb); Nx[k] = np.bincount(xb[m], minlength=nxb)
            Sr[k] = np.bincount(rb[m], weights=d, minlength=nrb); Nr[k] = np.bincount(rb[m], minlength=nrb)
        maps = {}
        for a, b in args.slabs:
            i0, i1 = a - B.z_first, b - B.z_first + 1
            s_ = np.where(B.mask[i0:i1], B.D[i0:i1], 0).sum(0); n_ = B.mask[i0:i1].sum(0)
            maps[f"map_{a}_{b}"] = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan).astype(np.float32)
        np.savez_compressed(f, z=B.z, Sx=Sx, Nx=Nx, Sr=Sr, Nr=Nr, x_edges_mm=-args.xmax_mm + args.bin_mm * np.arange(nxb + 1),
                            r_bin_mm=args.bin_mm, vox_mm=vox, hole_slice=H["slice"], hole_col_a=H["col_a"], hole_col_b=H["col_b"],
                            hole_r_vox=H["r_vox"], sigma=B.sigma,
                            shift_z_from=np.array([s_["z_from"] for s_ in B.shifts]) + B.z_first,
                            shift_z_to=np.array([s_["z_to"] for s_ in B.shifts]) + B.z_first,
                            shift_dz=np.array([s_["dz"] for s_ in B.shifts]), shift_dy=np.array([s_["dy"] for s_ in B.shifts]),
                            shift_dx=np.array([s_["dx"] for s_ in B.shifts]),
                            shift_refined=np.array([s_["refined"] for s_ in B.shifts]), **maps)
        fig, ax = plt.subplots(1, len(maps), figsize=(4.2 * len(maps), 4))
        ax = np.atleast_1d(ax)
        for a_, (k, mp) in zip(ax, maps.items()):
            sm = ndi.gaussian_filter(np.nan_to_num(mp), 4) / np.maximum(ndi.gaussian_filter((~np.isnan(mp)).astype(float), 4), 1e-6)
            sm[np.isnan(mp)] = np.nan
            a_.imshow(sm, cmap="RdBu", vmin=-0.004, vmax=0.004); a_.set_title(k.replace("map_", "slices ").replace("_", "-"))
        fig.suptitle(f"{tgt_tag} - {ref_tag}: slab-mean D (Gaussian 4 px), mm-1")
        fig.tight_layout(); fig.savefig(out / f"zonemap__{tgt_tag}__minus__{ref_tag}.png", dpi=120); plt.close(fig)
        del B
    log("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dir", default=r"results_v3", help="folder with the window volumes")
        p.add_argument("--data", default=r"data/insitu_scans", help="raw scan folders")
        p.add_argument("--out", required=True)
        p.add_argument("--kernel-dir", help="folder with existing response kernels to re-use (default: <out>/kernels)")
        p.add_argument("--device", default="auto")
        p.add_argument("--rot-sign", type=int, default=-1); p.add_argument("--parker-sign", type=int, default=1)
        p.add_argument("--pad", type=int, default=256)
        p.add_argument("--erode", type=int, default=4); p.add_argument("--coat-band", type=int, default=6)
        p.add_argument("--mask-method", choices=("geometric", "legacy"), default="geometric")
        p.add_argument("--surface-band", type=int, default=12); p.add_argument("--hole-band", type=int, default=2)
        p.add_argument("--bright-dilate", type=int, default=2)
        p.add_argument("--k", type=float, default=4.0); p.add_argument("--smooth", type=float, default=1.5)
        p.add_argument("--min-voxels", type=int, default=30)
        p.add_argument("--w-ref-um", type=float, default=6.0, help="opening used to compute the response kernels")
        p.add_argument("--ss", type=int, default=2, help="sheet elements per voxel edge")
        p.add_argument("--kernel-half", type=int, default=10, help="slices kept on each side of the crack plane")
        p.add_argument("--hole-d-mm", type=float, help="hole diameter (default: results_hole, else estimated)")
        p.add_argument("--blur-sigma-px", type=float, default=0.0,
                       help="Gaussian blur (sigma, detector px) of the crack-only projections; 0 = none")
        p.add_argument("--blur-sigma-row-px", type=float, default=None, help="sigma along detector rows (default: same)")

    p = sub.add_parser("pod"); common(p)
    p.add_argument("--surfaces", nargs="+", choices=("planar", "measured"), default=["planar"],
                   help="planar sheet and / or the relief of the measured fracture surface")
    p.add_argument("--measured-site-offsets", type=int, nargs="*", default=[0, -130, 130])
    p.add_argument("--fracture-dir", default=r"results_fracture_v2")
    p.add_argument("--surface-half", default="301-110kV")
    p.add_argument("--groove-half-mm", type=float, default=0.3)
    p.add_argument("--lengths-mm", type=float, nargs="*", default=[0.25, 0.5, 1.0],
                   help="crack length on each side of the hole column (through the thickness)")
    p.add_argument("--site-offsets", type=int, nargs="*", default=[0, -160, -80, 80, 160],
                   help="crack planes, in slices relative to the hole centre")
    p.add_argument("--hole-z", type=int, nargs=2, default=(360, 550))
    p.add_argument("--core", type=int, nargs=2, default=(200, 700))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--kpad", type=int, default=8)
    p.add_argument("--w-min-um", type=float, default=0.3); p.add_argument("--w-max-um", type=float, default=12.0)
    p.add_argument("--n-openings", type=int, default=16)
    p.add_argument("--last-prefracture-scan", default="0007_0")
    p.add_argument("--all-controls", action="store_true", help="also use controls of post-fracture scans")
    p.add_argument("--control-orientation", choices=("within", "step"), default="within",
                   help="within: last minus first window of each scan (up to v4); step: every other window of scan k "
                        "minus the last window of scan k, i.e. the same orientation and angular offset as the steps")
    p.add_argument("--kernel-ref", help="window volume used for the contrast map and the hole position")
    p.add_argument("--verify-full", type=int, default=1, help="number of full re-analysis checks of the superposition")
    p.add_argument("--verify-um", type=float, default=3.0)
    p.add_argument("--max-pairs", type=int, default=0, help="quick test: use only the first n comparisons")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--extra-matched", action="store_true",
                   help="add matched steps: window j of scan k minus window j of scan k-1 (same projections)")
    p.add_argument("--step-nulls", action="store_true",
                   help="store the no-crack statistics and slice-mean profile of every step comparison")
    p.add_argument("--median-window", type=int, default=51, help="running-median length (slices) of the slice anomaly")
    p.add_argument("--contrast-mode", choices=("map", "uniform"), default="map",
                   help="crack contrast: smoothed attenuation map (default) or one uniform material-minus-void value")

    p = sub.add_parser("tradeoff"); common(p)
    p.add_argument("--scans", nargs=2, default=["0005_0", "0006_0"], help="two consecutive pre-fracture scans")
    p.add_argument("--lengths", type=int, nargs="*", default=[557, 640, 720, 800, 880, 960, 1040])
    p.add_argument("--centre", type=float, default=523.0, help="projection index at the centre of every window")
    p.add_argument("--z", type=int, nargs=2, default=(380, 520), help="slab reconstructed (vendor slice numbers)")
    p.add_argument("--site-offset", type=int, default=0)
    p.add_argument("--length-mm", type=float, default=0.5)
    p.add_argument("--exposure-s", type=float, default=0.4)
    p.add_argument("--vendor-z", type=int, nargs="*", default=[430, 440, 450, 460, 470])

    p = sub.add_parser("regions"); common(p)
    p.add_argument("--pairs", nargs="+", required=True, help="reference_tag:target_tag")
    p.add_argument("--core", type=int, nargs=2, default=(200, 700))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--hole-z", type=int, nargs=2, default=(360, 550))
    p.add_argument("--median-window", type=int, default=51)
    p.add_argument("--top", type=int, default=5)

    p = sub.add_parser("zonemap"); common(p)
    p.add_argument("--pairs", nargs="+", required=True, help="reference_tag:target_tag")
    p.add_argument("--core", type=int, nargs=2, default=(200, 700))
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--hole-z", type=int, nargs=2, default=(360, 550))
    p.add_argument("--median-window", type=int, default=51)
    p.add_argument("--bin-mm", type=float, default=0.125)
    p.add_argument("--xmax-mm", type=float, default=2.5)
    p.add_argument("--slabs", type=int, nargs=2, action="append", default=None,
                   help="slab for a mean map (first and last slice); repeatable")
    p.add_argument("--redo", action="store_true")

    p = sub.add_parser("selftest")
    p.add_argument("--device", default="auto")

    args = ap.parse_args()
    if getattr(args, "cmd", "") == "zonemap" and not args.slabs:
        args.slabs = [(440, 459), (360, 379), (480, 499), (520, 539)]
    {"pod": cmd_pod, "tradeoff": cmd_tradeoff, "regions": cmd_regions, "zonemap": cmd_zonemap, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
