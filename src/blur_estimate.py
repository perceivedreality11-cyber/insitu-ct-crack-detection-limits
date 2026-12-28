#!/usr/bin/env python
"""
blur_estimate.py - upper and lower estimates of the detector-plane blur of the in situ scans,
from the projections themselves (no extra acquisition).

  edge   slanted-edge analysis of the outer flank of the specimen's lateral face in the projections
         near 0 deg, where that face is nearly parallel to the rays (projections 1041-1046 of a scan).
         The edge position is found per detector row, a straight line is fitted, and the pixels are
         sorted by their distance to the line (oversampled edge-spread function). An error function
         is fitted to the outer flank, from 4 px outside the edge to the bright surface ridge.
         The fitted sigma contains the system blur plus the residual tilt of the face, the waviness
         of the edge and the bright surface layer -> UPPER estimate of the system blur.
  noise  correlation of the quantum noise between neighbouring pixels in the difference of two
         consecutive projections (high-pass filtered). For a Gaussian blur of white noise the lag-1
         correlation is exp(-1/(4 sigma^2)). Noise is blurred only by the detector, not by the focal
         spot -> estimate of the DETECTOR part of the blur (lower estimate of the system blur).

All values are in detector pixels (binned, 0.1496 mm); one detector pixel corresponds to one voxel
(11.97 um) at the rotation axis.

Run:  python blur_estimate.py --scan "<data>/0004_0" --out results_blur
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit
from scipy.special import erf


def neglog(scan, i, flat, dark):
    import tifffile
    a = tifffile.imread(str(scan / f"scan_{i:06d}.tif")).astype(np.float32)
    return -np.log(np.clip((a - dark) / np.clip(flat - dark, 1, None), 1e-4, None))


def erf_edge(x, x0, s, a, b):
    return a + b * 0.5 * (1 + erf((x - x0) / (np.sqrt(2) * s)))


def edge_sigma(p, rows, xc, half=14):
    xs = []
    for r in rows:
        y = p[r, xc - half:xc + half]
        g = np.gradient(y)
        k = int(np.argmax(g[half - 5:half + 5])) + half - 5
        a, b, c = g[k - 1], g[k], g[k + 1]
        xs.append(xc - half + k + 0.5 * (a - c) / (a - 2 * b + c))
    xs = np.array(xs)
    A = np.polyfit(rows, xs, 1); res = xs - np.polyval(A, rows)
    keep = np.abs(res) < 3 * res.std()
    A = np.polyfit(rows[keep], xs[keep], 1); res = xs[keep] - np.polyval(A, rows[keep])
    X = np.concatenate([np.arange(xc - half, xc + half) - np.polyval(A, r) for r in rows[keep]])
    Y = np.concatenate([p[r, xc - half:xc + half] for r in rows[keep]])
    bins = np.arange(-10, 8, 0.2); c = 0.5 * (bins[1:] + bins[:-1])
    med = np.array([np.median(Y[(X >= a) & (X < b)]) for a, b in zip(bins[:-1], bins[1:])])
    j0 = np.where(c > -1)[0][0]
    kp = int(np.argmax(med[(c > -1) & (c < 3)])) + j0          # bright surface ridge
    sel = (X > -4) & (X < c[kp])
    po, pc = curve_fit(erf_edge, X[sel], Y[sel], p0=[0, 0.8, Y[sel].min(), np.ptp(Y[sel])])
    return dict(sigma_px=float(abs(po[1])), sigma_err_px=float(np.sqrt(pc[1, 1])), edge_tilt_px_per_row=float(A[0]),
                edge_residual_rms_px=float(res.std())), (X, Y, c, med, po, c[kp])


def noise_sigma(scan, pairs, flat, dark, region):
    import tifffile
    rx, ry = [], []
    for i in pairs:
        a = tifffile.imread(str(scan / f"scan_{i:06d}.tif")).astype(np.float32)
        b = tifffile.imread(str(scan / f"scan_{i + 1:06d}.tif")).astype(np.float32)
        d = (a - b)[region]; d = d - gaussian_filter(d, 4); v = (d * d).mean()
        rx.append((d[:, :-1] * d[:, 1:]).mean() / v); ry.append((d[:-1] * d[1:]).mean() / v)
    rx, ry = float(np.mean(rx)), float(np.mean(ry))
    sig = lambda r: float(np.sqrt(-1 / (4 * np.log(r))))
    return dict(lag1_corr_columns=rx, lag1_corr_rows=ry, sigma_columns_px=sig(rx), sigma_rows_px=sig(ry), n_pairs=len(pairs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="raw scan folder, e.g. .../0004_0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge-proj", type=int, nargs="*", default=[1041, 1042, 1043, 1044, 1045, 1046])
    ap.add_argument("--edge-col", type=int, default=171, help="approximate column of the left lateral face")
    ap.add_argument("--rows", type=int, nargs=2, default=(250, 420), help="detector rows (between shoulder and hole)")
    ap.add_argument("--noise-proj", type=int, nargs="*", default=[1, 3, 5, 7, 9, 517, 519, 521, 523, 525])
    args = ap.parse_args()
    import tifffile
    scan = Path(args.scan); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    flat = np.mean([tifffile.imread(str(f)).astype(np.float32) for f in sorted(scan.glob("io*.tif"))], 0)
    dark = np.mean([tifffile.imread(str(f)).astype(np.float32) for f in sorted(scan.glob("di*.tif"))], 0)
    rows = np.arange(*args.rows)
    edges, keep = {}, {}
    for i in args.edge_proj:
        r, k = edge_sigma(neglog(scan, i, flat, dark), rows, args.edge_col)
        edges[str(i)] = r; keep[i] = k
        print(f"projection {i}: edge sigma {r['sigma_px']:.2f} +- {r['sigma_err_px']:.2f} px "
              f"(edge residual {r['edge_residual_rms_px']:.2f} px)")
    best = min(edges, key=lambda k: edges[k]["sigma_px"])
    noise = {}
    for name, reg in (("outside_specimen", (slice(50, 900), slice(600, 690))),
                      ("specimen", (slice(250, 420), slice(260, 420)))):
        noise[name] = noise_sigma(scan, args.noise_proj, flat, dark, reg)
        n = noise[name]
        print(f"noise {name}: lag-1 correlation {n['lag1_corr_columns']:.3f} (columns) {n['lag1_corr_rows']:.3f} (rows) "
              f"-> sigma {n['sigma_columns_px']:.2f} / {n['sigma_rows_px']:.2f} px")
    res = dict(note="detector pixels (0.1496 mm); 1 px = 1 voxel (11.97 um) at the rotation axis",
               scan=scan.name, edge=edges, sharpest_edge_projection=int(best),
               upper_estimate_sigma_px=edges[best]["sigma_px"], noise=noise)
    (out / "blur_estimate.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X, Y, c, med, po, xpk = keep[int(best)]
    fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
    ax.plot(X, Y, ",", color="0.6"); ax.plot(c, med, "k", lw=1)
    xx = np.linspace(-4, xpk, 100); ax.plot(xx, erf_edge(xx, *po), "r", lw=1.5)
    ax.set_xlim(-10, 8); ax.set_xlabel("distance to edge (detector px)"); ax.set_ylabel("-ln(I/I0)")
    ax.set_title(f"projection {best}: sigma = {edges[best]['sigma_px']:.2f} px", fontsize=9)
    fig.savefig(out / "edge_spread.png", dpi=200)
    print(f"written {out / 'blur_estimate.json'}")


if __name__ == "__main__":
    main()
