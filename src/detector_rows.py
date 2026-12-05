"""Row profiles of the flat-field-corrected projections, per scan and reconstruction window.

Checks whether a change between scans is tied to particular detector rows (for example near the
central row, which maps onto the cone-beam mid-plane slice, here slice ~480): for every scan and
window the mean of -ln(I/I0) over each band of detector columns is computed per detector row.
Static objects cancel when two scans are compared, so the difference between matched windows of
consecutive scans shows row-wise changes of the detector or of the specimen.

Usage:
    python detector_rows.py --data <raw scan folders> --out results_detector_rows
Output: rows.npz (prof[scan, window, band, row], flat_rows[scan, row]) and rows_diff.png.
"""
import argparse
from pathlib import Path

import numpy as np

import insitu_recon as ir

WINDOWS = {"w00": (0, 556), "w01": (245, 801), "w02": (490, 1046)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scans", nargs="*", default=[f"{k:04d}_0" for k in range(9)])
    ap.add_argument("--bands", type=int, default=8, help="number of equal bands of detector columns")
    ap.add_argument("--step", type=int, default=2, help="use every n-th projection")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prof, flats, names = [], [], []
    for s in a.scans:
        sc = ir.Scan(Path(a.data) / s)
        flat, dark = sc.flat_dark()
        den = np.clip(flat - dark, 1.0, None)
        nb = a.bands; edges = np.linspace(0, flat.shape[1], nb + 1).astype(int)
        P = np.zeros((len(WINDOWS), nb, flat.shape[0]))
        for w, (i0, i1) in enumerate(WINDOWS.values()):
            if s == "0007_0" and w == 2:
                i0, i1 = 295, 851          # last pre-fracture window of the fracture scan
            idx = [i for i in range(i0, i1 + 1, a.step) if i in sc.proj]
            acc = np.zeros_like(flat, dtype=np.float64)
            for i in idx:
                acc += -np.log(np.clip((ir.read_tif(sc.proj[i]).astype(np.float32) - dark) / den, 1e-4, None))
            acc /= len(idx)
            for b in range(nb):
                P[w, b] = acc[:, edges[b]:edges[b + 1]].mean(1)
        prof.append(P); flats.append((flat - dark).mean(1)); names.append(s)
        print(s, "done", flush=True)
    prof = np.array(prof); flats = np.array(flats)
    np.savez_compressed(out / "rows.npz", prof=prof, flat_rows=flats, scans=np.array(names),
                        windows=np.array(list(WINDOWS)), band_edges=edges)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
        for w in range(3):
            for k in range(1, len(names)):
                d = (prof[k, w] - prof[k - 1, w]).mean(0)
                ax[w].plot(d, np.arange(d.size), lw=0.7, label=f"{names[k][:4]}-{names[k - 1][:4]}")
            ax[w].axhline(480, color="k", lw=0.5, ls=":"); ax[w].set_title(list(WINDOWS)[w]); ax[w].invert_yaxis()
            ax[w].set_xlabel("change of row mean of -ln(I/I0)")
        ax[0].set_ylabel("detector row"); ax[-1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "rows_diff.png", dpi=130)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
