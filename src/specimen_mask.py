#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
specimen_mask.py
Analysis mask for the window volumes (shared by analyze_windows.py and crack_pod.py).

Why a geometric mask: in the short-scan reconstructions the attenuation of the material interior
(~0.10-0.14 1/mm, cupping) is close to the apparent 'air' level outside (~0.08-0.10 1/mm, offset),
so a global grey-level threshold does not separate specimen and air. The earlier Otsu threshold fell
inside the material peak and kept only the brighter near-surface rim (~40 000 of ~113 000 voxels
per slice). Here the specimen is located from its faces instead:

  1. body: for every block of slices (default 32) the four faces are located on the block-mean image
     (steepest rise from outside, refined to the level midway between the local outside and inside
     values, as in hole_measure.edge_extent), fitted with robust straight lines, and the polygon
     between them is the body. Line parameters are median-filtered over neighbouring blocks.
  2. hole: through-hole along the rows (thickness direction), modelled as a cylinder whose column
     varies linearly with the row (axis tilt), centre slice and tilt fitted on the data, radius from
     the CT-measured diameter (results_hole) when available.
  3. analysis mask = body minus hole, minus a band of --surface-band voxels below the outer faces
     (bright near-surface layer, edge blur; difference noise rises steeply there), minus --hole-band
     voxels at the hole wall, minus voxels brighter than the 99.5th percentile of the interior
     material (bright particles / layer remnants) dilated by --bright-dilate voxels in-plane.

The function returns the mask, the material body (body minus hole; used to place synthetic cracks),
the smoothed volume and a dictionary of checks (body area per slice vs the expected section area).
"""
import json
from pathlib import Path

import numpy as np


def _edge_pos(q, out_px=(6, 16), in_px=6, search=0.45, min_step=0.01):
    """Left edge of a 1-D profile (outside -> specimen), sub-pixel; nan if no clear edge."""
    n = len(q)
    m = int(search * n)
    lo = out_px[1]
    if m <= lo + 2:
        return np.nan
    g = np.gradient(q)
    i = lo + int(np.argmax(g[lo:m]))
    outside = np.median(q[i - out_px[1]:i - out_px[0]])
    inside = q[i:i + in_px + 1].max()
    if inside - outside < min_step:
        return np.nan
    mid = 0.5 * (outside + inside)
    seg = q[i - out_px[0]:i + in_px + 1]
    k = int(np.argmax(seg > mid))
    if k == 0:
        return np.nan
    j = i - out_px[0] + k
    return j - 1 + (mid - q[j - 1]) / (q[j] - q[j - 1])


def _fit_line(t, s):
    """Robust fit s = a + b t (iterative 2.5 MAD rejection). Returns (a, b), inlier fraction, rms."""
    ok = np.isfinite(s)
    if ok.sum() < 10:
        return (np.nan, np.nan), 0.0, np.nan
    c = (np.nan, np.nan)
    for _ in range(6):
        A = np.c_[np.ones(ok.sum()), t[ok]]
        c, *_ = np.linalg.lstsq(A, s[ok], rcond=None)
        r = s - (c[0] + c[1] * t)
        mad = 1.4826 * np.nanmedian(np.abs(r[ok]))
        ok2 = np.isfinite(s) & (np.abs(r) <= max(2.5 * mad, 0.5))
        if (ok2 == ok).all() or ok2.sum() < 10:
            break
        ok = ok2
    r = s - (c[0] + c[1] * t)
    return (float(c[0]), float(c[1])), float(ok.mean()), float(np.std(r[ok]))


def face_lines(M, band=0.6):
    """Four face lines of the cross-section on a (block-mean) image M (rows = y, cols = x).
    left/right: col = a + b*row; top/bottom: row = a + b*col."""
    from scipy import ndimage as ndi
    q = ndi.gaussian_filter(M.astype(np.float64), 1.0)
    nr, nc = q.shape

    def rough(p):
        lvl = 0.5 * (np.percentile(p, 5) + np.percentile(p, 95))
        idx = np.nonzero(p > lvl)[0]
        return idx.min(), idx.max()

    r0, r1 = rough(q.mean(1))
    c0, c1 = rough(q.mean(0))
    rows = np.arange(int(r0 + (1 - band) / 2 * (r1 - r0)), int(r1 - (1 - band) / 2 * (r1 - r0)))
    cols = np.arange(int(c0 + (1 - band) / 2 * (c1 - c0)), int(c1 - (1 - band) / 2 * (c1 - c0)))
    L = np.array([_edge_pos(q[r]) for r in rows])
    R = np.array([nc - 1 - _edge_pos(q[r][::-1]) for r in rows])
    T = np.array([_edge_pos(q[:, c]) for c in cols])
    B = np.array([nr - 1 - _edge_pos(q[:, c][::-1]) for c in cols])
    out = {}
    for name, t, s in (("left", rows, L), ("right", rows, R), ("top", cols, T), ("bottom", cols, B)):
        c, frac, rms = _fit_line(t.astype(float), s)
        out[name] = dict(a=c[0], b=c[1], inliers=frac, rms=rms)
    return out


def polygon(lines, shape):
    rr, cc = np.mgrid[:shape[0], :shape[1]].astype(np.float64)
    L, R, T, B = (lines[k] for k in ("left", "right", "top", "bottom"))
    return ((cc >= L["a"] + L["b"] * rr) & (cc <= R["a"] + R["b"] * rr) &
            (rr >= T["a"] + T["b"] * cc) & (rr <= B["a"] + B["b"] * cc))


def body_from_faces(vol, block=32, smooth_blocks=5):
    """Per-slice body (bool, same shape as vol) and the per-block face lines."""
    from scipy.ndimage import median_filter
    nz = vol.shape[0]
    starts = list(range(0, nz, block))
    P = []
    for s in starts:
        lines = face_lines(vol[s:s + block].mean(0))
        P.append([lines[k][p] for k in ("left", "right", "top", "bottom") for p in ("a", "b")])
    P = np.array(P, float)
    # fill failed blocks from neighbours, then median-filter every parameter over blocks
    for j in range(P.shape[1]):
        col = P[:, j]
        bad = ~np.isfinite(col)
        if bad.all():
            raise RuntimeError("specimen faces not found in any block")
        if bad.any():
            idx = np.arange(len(col))
            col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
        if len(col) >= smooth_blocks:
            P[:, j] = median_filter(col, smooth_blocks, mode="nearest")
    body = np.zeros(vol.shape, bool)
    keys = ("left", "right", "top", "bottom")
    for i, s in enumerate(starts):
        lines = {k: dict(a=P[i, 2 * n], b=P[i, 2 * n + 1]) for n, k in enumerate(keys)}
        body[s:s + block] = polygon(lines, vol.shape[1:])[None]
    return body, dict(block=block, starts=starts, params=P.tolist(), order="left a,b; right a,b; top a,b; bottom a,b")


def fit_hole(v, body, z_first, z_range=None, r_vox=None):
    """Through-hole (axis along the rows) fitted on the volume: centre slice, column(row) line, radius."""
    from scipy import ndimage as ndi
    import hole_measure as hm
    nz = v.shape[0]
    a, b = (0, nz) if z_range is None else (max(z_range[0] - z_first, 0), min(z_range[1] - z_first, nz))
    if b - a < 16:
        a, b = 0, nz
    rows = np.nonzero(body[(a + b) // 2].any(1))[0]
    y0, y1 = int(rows.min()), int(rows.max())
    m = int(0.15 * (y1 - y0))
    A = v[a:b, y0 + m:y1 - m, :].mean(axis=1)
    (zc, xc), r0, hole_lvl, mat_lvl, _ = hm.find_hole(A)
    zc += a
    zi = int(round(zc))
    half = max(int(r0 * 0.6), 3)
    yb = np.arange(y0 + m, y1 - m - 16, 16)
    xs = []
    for y in yb:
        p = ndi.gaussian_filter1d(v[max(zi - half, 0):zi + half + 1, y:y + 16, :].mean(axis=(0, 1)), 1.5)
        lo, hi = int(xc - 2.5 * r0), int(xc + 2.5 * r0)
        seg = p[lo:hi]
        ref = np.median(np.r_[p[max(lo - 20, 0):lo], p[hi:hi + 20]])
        w = np.where(seg < 0.5 * (seg.min() + ref), ref - seg, 0.0)
        xs.append(lo + (w * np.arange(len(seg))).sum() / max(w.sum(), 1e-12))
    xs = np.array(xs)
    c = np.polyfit(yb + 8, xs, 1)
    return dict(slice=float(zc + z_first), col_a=float(c[1]), col_b=float(c[0]),
                col_at_mid_row=float(c[1] + c[0] * 0.5 * (y0 + y1)),
                r_vox=float(r_vox) if r_vox else float(r0), r_vox_estimate=float(r0),
                mu_void=float(hole_lvl), mu_material=float(mat_lvl), rows=(y0, y1),
                tilt_deg=float(np.degrees(np.arctan(c[0]))))


def hole_distance(shape, z_first, H):
    """Signed distance (voxels) from the modelled hole wall: < 0 inside the hole."""
    nz, nr, nc = shape
    zz = (z_first + np.arange(nz, dtype=np.float32))[:, None, None]
    rr = np.arange(nr, dtype=np.float32)[None, :, None]
    cc = np.arange(nc, dtype=np.float32)[None, None, :]
    xc = H["col_a"] + H["col_b"] * rr
    return np.sqrt((cc - xc) ** 2 + (zz - H["slice"]) ** 2) - H["r_vox"]


def hole_results(folder):
    """Hole diameter and gross section area measured by hole_measure.py (results_hole), if present."""
    hs = Path(folder).parent / "results_hole" / "hole_summary.json"
    if hs.exists():
        j = json.loads(hs.read_text(encoding="utf-8"))
        return j.get("d_median_of_volume_medians_mm"), (j.get("section") or {}).get("gross_area_mm2")
    return None, None


def build_mask(ref, z_first, vox, folder=None, hole_d_mm=None, hole_z=(360, 550), surface_band=12,
               hole_band=2, bright_dilate=2, bright_pct=99.5, block=32, expect_area_mm2=None, interior_depth=30):
    """Returns mask (analysed voxels), material (body minus hole), sm (Gaussian-smoothed ref) and info."""
    from scipy import ndimage as ndi
    sm = ndi.gaussian_filter(ref, 2.0)
    body, faces = body_from_faces(ref, block=block)
    d_res, area_res = hole_results(folder) if folder else (None, None)
    if hole_d_mm:
        r_vox, d_src = hole_d_mm / 2 / vox, "argument"
    elif d_res:
        r_vox, d_src = d_res / 2 / vox, "results_hole"
    else:
        r_vox, d_src = None, "estimate from this volume"
    if expect_area_mm2 is None:
        expect_area_mm2 = area_res
    H = fit_hole(ref, body, z_first, hole_z, r_vox)
    dh = hole_distance(ref.shape, z_first, H)
    material = body & (dh > 0)
    # depth below the outer faces (in-plane), slice by slice (the body is constant within a block)
    depth_ok = np.zeros(ref.shape, bool)
    deep = np.zeros(ref.shape, bool)
    for s in faces["starts"]:
        e = ndi.distance_transform_edt(body[s])
        depth_ok[s:s + block] = (e > surface_band)[None]
        deep[s:s + block] = (e > interior_depth)[None]
    interior = material & deep & (dh > 10)                 # reference material, clear of the surface layer
    del deep
    t_bright = float(np.percentile(sm[interior], bright_pct))
    bright = sm > t_bright
    if bright_dilate > 0:
        bright = ndi.binary_dilation(bright, structure=np.ones((1, 3, 3)), iterations=bright_dilate)
    mask = material & depth_ok & (dh > hole_band) & ~bright
    del dh, bright, interior, depth_ok
    area = body.reshape(body.shape[0], -1).sum(1) * vox * vox
    n_mask = mask.reshape(mask.shape[0], -1).sum(1)
    info = dict(method="geometric faces + hole model", block=block, surface_band_vox=surface_band,
                hole_band_vox=hole_band, bright_threshold=t_bright, bright_percentile=bright_pct, interior_depth_vox=interior_depth,
                bright_dilate_vox=bright_dilate, hole=H, hole_radius_source=d_src,
                body_area_mm2_median=float(np.median(area)), body_area_mm2_p5_p95=[float(np.percentile(area, 5)), float(np.percentile(area, 95))],
                mask_voxels_per_slice_median=float(np.median(n_mask)),
                body_area_mm2_by_block=[float(area[i]) for i in faces["starts"]],
                mask_voxels_by_block=[int(n_mask[i]) for i in faces["starts"]],
                mask_fraction_of_body_median=float(np.median(n_mask / np.maximum(body.reshape(body.shape[0], -1).sum(1), 1))),
                faces=faces)
    if expect_area_mm2:
        dev = info["body_area_mm2_median"] / expect_area_mm2 - 1
        info["body_area_vs_expected"] = float(dev)
        info["body_area_check"] = "ok" if abs(dev) <= 0.05 else "WARNING: body area differs by more than 5 % from the expected section area"
    return mask, material, sm, info


def registration_region(material, z_first, hole, grow=10, hole_clear=10):
    """Voxels used to estimate the rigid shift between two volumes: the whole specimen cross-section grown by
    `grow` voxels in-plane (so that the four faces, which carry the strong x / y gradients, are inside), without
    the neighbourhood of the hole (`hole_clear` voxels around the wall). The hole wall is left out on purpose:
    its residual displacement after registration (hole_wall_change.py) is then an independent check."""
    from scipy import ndimage as ndi
    dh = hole_distance(material.shape, z_first, hole)
    body = material | (dh <= 0)
    region = ndi.binary_dilation(body, structure=np.ones((1, 3, 3)), iterations=grow) if grow > 0 else body
    region &= dh > hole_clear
    return region


def qc_figure(path, ref, mask, material, z_first, slices, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [s for s in slices if z_first <= s < z_first + ref.shape[0]]
    fig, ax = plt.subplots(1, len(shown), figsize=(4.6 * len(shown), 4.8), squeeze=False)
    k0 = ref.shape[0] // 2
    lo, hi = np.percentile(ref[k0], [1, 99])
    for a, s in zip(ax[0], shown):
        k = s - z_first
        g = np.clip((ref[k] - lo) / (hi - lo), 0, 1)
        rgb = np.dstack([g] * 3)
        ex = material[k] & ~mask[k]
        rgb[ex] = 0.45 * rgb[ex] + 0.55 * np.array([1.0, 0.15, 0.15])
        rgb[mask[k]] = 0.75 * rgb[mask[k]] + 0.25 * np.array([0.1, 0.8, 0.2])
        a.imshow(rgb, interpolation="nearest")
        a.set_title(f"slice {s}: analysed {mask[k].sum()} / material {material[k].sum()}", fontsize=8)
        a.axis("off")
    fig.suptitle(title + "  (green = analysed, red = material excluded)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    """Check of the mask on one window volume (writes mask_<tag>.json / .png); exit code 1 if the body area
    differs by more than 5 % from the section area measured by hole_measure.py."""
    import argparse
    import analyze_windows as aw
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--dir", default=r"results_v3")
    ap.add_argument("--tag", default="0006_0_w02_p0490-1046")
    ap.add_argument("--out", default=r"results_mask")
    a = ap.parse_args()
    folder, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    ref, info = aw.load_volume(folder, a.tag, mu_range)
    z0 = info["slices"][0]
    mask, material, _, minfo = build_mask(ref, z0, float(info["voxel_mm"]), folder=folder)
    (out / f"mask_{a.tag}.json").write_text(json.dumps(minfo, indent=1), encoding="utf-8")
    qc_figure(out / f"mask_{a.tag}.png", ref, mask, material, z0,
              [z0 + ref.shape[0] // 4, int(round(minfo["hole"]["slice"])), z0 + 3 * ref.shape[0] // 4], f"analysis mask, {a.tag}")
    print(f"body area {minfo['body_area_mm2_median']:.3f} mm2 per slice (5-95 %: {minfo['body_area_mm2_p5_p95'][0]:.3f}"
          f"-{minfo['body_area_mm2_p5_p95'][1]:.3f}); check: {minfo.get('body_area_check', 'no expected area')}")
    print(f"hole: slice {minfo['hole']['slice']:.1f}, tilt {minfo['hole']['tilt_deg']:.1f} deg, radius {minfo['hole']['r_vox']:.1f} voxels "
          f"({minfo['hole_radius_source']}); analysed {minfo['mask_voxels_per_slice_median']:.0f} voxels per slice "
          f"({100 * minfo['mask_fraction_of_body_median']:.0f} % of the body)", flush=True)
    if str(minfo.get("body_area_check", "ok")).startswith("WARNING"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
