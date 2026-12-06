"""Orientation of each fracture half relative to the in situ volumes, and fracture height per ligament.

1. In a post-fracture in situ window (default 0008_0_w02_p0490-1046) the gap between the halves is
   located in every column of the specimen (slice of the minimum of the smoothed profile along z),
   giving an in situ fracture height map; the hole column is fitted per row.
2. The relief of each half (results of fracture_surface.py, plane removed, hole groove masked) is
   resampled onto the in situ cross-section for the four combinations of flips along the thickness
   and the width and for a range of shifts along the thickness, and correlated with the in situ map.
   The best combination gives --width-sign for post_fracture_damage.py.

Usage:
    python fracture_orientation.py --dir results_v3 --fracture-dir results_fracture_v2 --out results_post_fracture
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--window", default="0008_0_w02_p0490-1046")
    ap.add_argument("--z", type=int, nargs=2, default=(380, 540))
    ap.add_argument("--fracture-dir", required=True)
    ap.add_argument("--halves", nargs="+", default=["301-110kV", "302-110kV"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from scipy import ndimage as ndi
    import analyze_windows as aw
    import fracture_mate as fm
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.dir) / "recon_config.json").read_text(encoding="utf-8"))
    V, info = aw.load_volume(a.dir, a.window, cfg["mu_range"])
    z0 = info["slices"][0]; vox = float(info["voxel_mm"])
    V = V[a.z[0] - z0:a.z[1] - z0]
    sm = ndi.gaussian_filter(V, (1.0, 1.5, 1.5))
    ref = np.r_[sm[:20], sm[-20:]].mean(0)
    body = ref > 0.5 * (np.percentile(ref, 5) + np.median(ref[ref > np.median(ref)]))
    body = ndi.binary_fill_holes(ndi.binary_opening(body, iterations=3))
    hs = sm[20:40].mean(0)
    rows = np.where(body.any(1))[0]; r0, r1 = rows.min() + 15, rows.max() - 15
    cc = np.array([170 + np.argmin(ndi.uniform_filter1d(hs[r, 170:260], 9)) for r in range(r0, r1)], float)
    kb = np.polyfit(np.arange(r0, r1), cc, 1)
    zg = np.argmin(sm, axis=0).astype(float) + a.z[0]
    ok = body & ((np.median(sm, axis=0) - sm.min(0)) > 0.02)
    nr, nc = zg.shape
    R_, C_ = np.mgrid[:nr, :nc].astype(float)
    xc = kb[0] * R_ + kb[1]
    ok &= np.abs(C_ - xc) > 25
    xmm = (C_ - xc) * vox
    res = dict(window=a.window, hole_col=[float(kb[0]), float(kb[1])])
    for side, s in (("left", (xmm < -0.3) & (xmm > -1.5)), ("right", (xmm > 0.3) & (xmm < 1.5))):
        res[f"gap_slice_percentiles_5_25_50_75_95_{side}"] = [float(v) for v in np.percentile(zg[ok & s], [5, 25, 50, 75, 95])]
    A = np.c_[C_[ok], R_[ok], np.ones(ok.sum())]; c, *_ = np.linalg.lstsq(A, zg[ok], rcond=None)
    Gs = np.where(ok, zg - (c[0] * C_ + c[1] * R_ + c[2]), 0.0)
    Gs = ndi.gaussian_filter(Gs, 3) / np.maximum(ndi.gaussian_filter(ok.astype(float), 3), 1e-6) * vox
    rmid = 0.5 * (rows.min() + rows.max())
    for h in a.halves:
        d = Path(a.fracture_dir)
        st = json.loads((d / f"{h}_stats.json").read_text(encoding="utf-8")); vb = float(st["height_map_grid_mm"])
        H = np.load(d / f"{h}_height_mm.npy"); F = np.load(d / f"{h}_footprint_bin2.npy").astype(bool) & np.isfinite(H)
        k, b, _ = fm.find_groove(H, ndi.binary_erosion(F, iterations=15), vb)
        fit = F & ~fm.groove_mask(H.shape, k, b, 0.3 / vb)
        yy, xx = np.nonzero(fit); A = np.c_[xx, yy, np.ones(len(xx))]; cc_, *_ = np.linalg.lstsq(A, H[fit], rcond=None)
        gy, gx = np.mgrid[:H.shape[0], :H.shape[1]]
        Rr = H - (cc_[0] * gx + cc_[1] * gy + cc_[2]); Rr[~fit] = np.nan
        valid = np.isfinite(Rr)
        Rs = ndi.gaussian_filter(np.where(valid, Rr, 0.0), 1.5) / np.maximum(ndi.gaussian_filter(valid.astype(float), 1.5), 1e-6)
        fy, fx = np.nonzero(F); jmid = 0.5 * (fx.min() + fx.max())
        table = []
        for s_t in (1, -1):
            for s_w in (1, -1):
                for dj in range(-40, 41, 2):
                    jH = jmid + dj + s_t * (R_ - rmid) * vox / vb
                    iH = (k * jH + b) + s_w * (C_ - xc) * vox / vb
                    S = ndi.map_coordinates(np.where(valid, Rs, 0.0), [iH, jH], order=1, cval=0.0)
                    Vm = ndi.map_coordinates(valid.astype(float), [iH, jH], order=1, cval=0.0) > 0.99
                    m = ok & Vm & (np.abs(C_ - xc) > 30)
                    if m.sum() < 5000:
                        continue
                    x_, y_ = S[m] - S[m].mean(), Gs[m] - Gs[m].mean()
                    table.append((float(x_ @ y_ / np.sqrt((x_ @ x_) * (y_ @ y_))), s_t, s_w, dj))
        best = max(table, key=lambda t: abs(t[0]))
        per = {f"{st_},{sw_}": max((abs(t[0]) for t in table if t[1] == st_ and t[2] == sw_), default=None)
               for st_ in (1, -1) for sw_ in (1, -1)}
        res[h] = dict(r=best[0], thickness_sign=best[1], width_sign=best[2], shift_px=best[3], max_abs_r_by_orientation=per)
        print(h, res[h], flush=True)
    (out / "fracture_orientation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
