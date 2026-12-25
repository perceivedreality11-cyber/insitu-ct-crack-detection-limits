#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
force_decreases.py
Force decreases during loading at a constant grip displacement rate.

1. Lists every interval in which the logged force falls by more than --min-drop N, with its duration and the
   grip displacement during it.
2. Finds the projection at which the main force rise in the last part of each scan begins.
3. Tracks the axial position of three specimen bands (above, at and below the hole) in the projections.
   Projections of equal angle in a scan and in the reference scan are registered with a Gauss-Newton
   least-squares fit (shift in both directions and intensity offset). The motion within the reference scan is
   taken as linear between its first and last projection, which have nearly the same angle.
4. Fits the displacement of each band at equal angles with one coefficient per micrometre of grip displacement
   and an angle-dependent coefficient per newton, which absorbs the change of magnification caused by the
   lateral motion of the specimen.

Input: raw scans and load log (--data) and the output of `insitu_recon.py timeline` (--timeline).
Output: decreases.csv, rise_onsets.csv, tracking.csv, tracking_fit.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

BANDS = dict(top=(60, 300), hole=(330, 570), bottom=(660, 900))      # detector rows
COLS = (90, 600)                                                     # detector columns


def read_force(data, timeline):
    """Time (s, log clock), force (N) and grip displacement (um) up to the peak force; origin of the log clock."""
    for p in sorted(Path(data).rglob("*.csv")):
        try:
            head = pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns
        except Exception:
            continue
        if "Load" in [c.strip() for c in head]:
            break
    else:
        raise SystemExit("no load log found")
    d = pd.read_csv(p, encoding="utf-8-sig", skiprows=[1])
    d.columns = [c.strip() for c in d.columns]
    d = d.apply(pd.to_numeric, errors="coerce").dropna(subset=["Time"])
    n = int(d.Load.values.argmax()) + 1
    t0 = json.load(open(Path(timeline) / "timeline.json", encoding="utf-8"))["load_log"]["t0"]
    return d.Time.values[:n], d.Load.values[:n], d.Position.values[:n] * 1000.0, t0


def decreases(t, f, x, h):
    out, rising, hi, lo = [], True, 0, 0
    for i in range(len(f)):
        if rising:
            if f[i] > f[hi]:
                hi = i
            elif f[hi] - f[i] > h:
                rising, lo = False, i
        elif f[i] < f[lo]:
            lo = i
        elif f[i] - f[lo] > h:
            out.append(dict(t_max=t[hi], t_min=t[lo], F_max=f[hi], F_min=f[lo], drop_N=f[hi] - f[lo],
                            duration_s=t[lo] - t[hi], grip_um=x[lo] - x[hi]))
            rising, hi = True, i
    return pd.DataFrame(out)


def rise_onset(v, first=600, rate=0.5, dt=0.4):
    """Last projection before the steepest 60-projection rise (from `first`) with a force rate below `rate`."""
    r = (v[20:] - v[:-20]) / (20 * dt)
    d = v[60:] - v[:-60]
    j = first + int(np.argmax(d[first:])) + 30
    while j > first and r[j - 10] > rate:
        j -= 1
    return j


def shift(a, b, rows, cols, n_iter=8, sig=1.5):
    """(dy, dx) in pixels with b(y + dy, x + dx) = a(y, x); dy > 0 = b displaced to larger rows (downwards)."""
    hp = lambda im: im - ndi.gaussian_filter(im, (25, 25))
    a, b = hp(ndi.gaussian_filter(a, sig)), hp(ndi.gaussian_filter(b, sig))
    yy, xx = np.mgrid[rows[0]:rows[1], cols[0]:cols[1]].astype(np.float32)
    ref, co, dy, dx = a[rows[0]:rows[1], cols[0]:cols[1]], ndi.spline_filter(b, order=3), 0.0, 0.0
    for _ in range(n_iter):
        w = ndi.map_coordinates(co, [yy + dy, xx + dx], order=3, prefilter=False, mode="nearest")
        gy, gx = np.gradient(w)
        e = ref - w
        q = 1 / (1 + (e / (3 * 1.4826 * np.median(np.abs(e - np.median(e))) + 1e-9)) ** 2)
        q[:3] = q[-3:] = 0
        q[:, :3] = q[:, -3:] = 0
        g = np.stack([gy.ravel(), gx.ravel(), np.ones(gy.size)], 1)
        gq = g * q.ravel()[:, None]
        s = np.linalg.solve(gq.T @ g, gq.T @ e.ravel())
        dy, dx = dy + s[0], dx + s[1]
        if abs(s[0]) + abs(s[1]) < 1e-4:
            break
    return dy, dx


def fit_band(g, col, vox, idxs, lam=0.3):
    """Displacement at equal angles = c * grip + h(angle) * force; h is weakly smoothed over the angle."""
    y = g[col + "_px"].values * vox
    H = np.zeros((len(g), len(idxs)))
    for j, i in enumerate(idxs):
        m = (g["index"] == i).values
        H[m, j] = g.dF.values[m]
    A = np.c_[g.dG.values, H]
    D = np.zeros((len(idxs) - 1, A.shape[1]))
    for j in range(len(idxs) - 1):
        D[j, 1 + j], D[j, 2 + j] = -lam, lam
    p, *_ = np.linalg.lstsq(np.r_[A, D], np.r_[y, np.zeros(len(D))], rcond=None)
    r = y - A @ p
    return p[0], r.std(ddof=0), np.abs(r).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/insitu_scans")
    ap.add_argument("--timeline", default="results_v3", help="output folder of insitu_recon.py timeline")
    ap.add_argument("--out", default="results_force")
    ap.add_argument("--min-drop", type=float, default=5.0)
    ap.add_argument("--reference", default="0004_0")
    ap.add_argument("--scans", nargs="*", default=["0003_0", "0005_0", "0006_0", "0007_0"])
    ap.add_argument("--step", type=int, default=24, help="use every n-th projection (missing files are skipped)")
    ap.add_argument("--last-prefracture", default="0007_0:851", help="scan:last projection used")
    ap.add_argument("--vox-um", type=float, default=11.968)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t, f, x, t0 = read_force(a.data, a.timeline)
    P = pd.read_csv(Path(a.timeline) / "timeline_projections.csv")
    P["tl"] = (pd.to_datetime(P.time) - pd.Timestamp("1970-01-01")).dt.total_seconds() - 8 * 3600 - t0
    E = decreases(t, f, x, a.min_drop)
    E.round(3).to_csv(out / "decreases.csv", index=False)
    print(E.round(1).to_string())
    fs, fl = a.last_prefracture.split(":")
    rows = []
    for s, g in P.groupby("scan"):
        v = np.interp(g.sort_values("index").tl.values, t, f)
        if g.tl.min() > t[-1]:
            continue
        v = v[:int(fl) - 4] if s == fs else v
        rows.append(dict(scan=s, mean_rate_N_s=(v[-1] - v[0]) / (0.4 * (len(v) - 1)), onset=rise_onset(v)))
    pd.DataFrame(rows).round(3).to_csv(out / "rise_onsets.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())

    data = Path(a.data)
    flat = tifffile.imread(sorted((data / "0000_0").glob("io*.tif"))[0]).astype(np.float32)
    name = lambda s, i: data / s / f"scan_{i:06d}.tif"
    load = lambda s, i: -np.log(np.clip(tifffile.imread(name(s, i)).astype(np.float32), 1, None) / flat)
    last = int(P[P.scan == a.reference]["index"].max())
    drift = {k: shift(load(a.reference, 0), load(a.reference, last), v, COLS)[0] for k, v in BANDS.items()}
    print("drift within the reference scan (px):", {k: round(v, 3) for k, v in drift.items()})
    rows = []
    for s in a.scans:
        for i in list(range(0, last, a.step)) + [last]:
            if (s == fs and i > int(fl)) or not name(s, i).exists() or not name(a.reference, i).exists():
                continue
            r, A, B = dict(scan=s, index=i), load(a.reference, i), load(s, i)
            for k, v in BANDS.items():
                r[k + "_px"], r[k + "_dx_px"] = shift(A, B, v, COLS)
            rows.append(r)
    T = pd.DataFrame(rows).merge(P[["scan", "index", "tl"]], on=["scan", "index"])
    R = P[P.scan == a.reference].set_index("index").tl
    T["force_N"], T["grip"] = np.interp(T.tl, t, f), np.interp(T.tl, t, x)
    T["dF"] = T.force_N - np.interp(R.reindex(T["index"]).values, t, f)
    T["dG"] = T.grip - np.interp(R.reindex(T["index"]).values, t, x)
    for k in BANDS:
        T[f"u_{k}_um"] = (T[k + "_px"] + drift[k] * T["index"] / last) * a.vox_um
    T.round(4).to_csv(out / "tracking.csv", index=False)
    n = T.groupby("index").size()
    idxs = sorted(n[n >= 3].index)
    g = T[T["index"].isin(idxs)].reset_index(drop=True).assign(dF=lambda d: d.dF / 100)
    res = [dict(band=k, um_per_um_grip=c, residual_sd_um=s, residual_max_um=m)
           for k in BANDS for c, s, m in [fit_band(g, k, a.vox_um, idxs)]]
    pd.DataFrame(res).round(3).to_csv(out / "tracking_fit.csv", index=False)
    print(len(g), "projections at", len(idxs), "angles")
    print(pd.DataFrame(res).round(3).to_string())


if __name__ == "__main__":
    main()
