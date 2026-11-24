"""
hole_mask_check.py - do hole voxels left in the analysis mask cause the dark slices near the hole?

The analysis mask (specimen_mask.build_mask) removes the hole as a cylinder of constant radius
(results_hole median, 18.1 voxels) with a constant centre slice. hole_measure.py found the real hole
to vary along its axis (d 0.37-0.49 mm, centre slice varying per row). Voxels inside the measured hole
but outside the cylinder stay in the mask, mostly at slices ~465-468, where several matched-step dark
slices lie (461, 465, 471).

Test: for the six angle-matched steps (w02 of scan k minus w02 of scan k-1) the difference volume is
computed exactly as in crack_pod / series_v5 (same mask, same registration). The slice means are then
recomputed with an additional exclusion: every voxel within (measured major radius + band) of the
measured hole centre of its row (hole_rows_<reference>.csv; rows between measurements interpolated,
rows outside the measured range take the nearest measurement). Both profiles are compared.

Output (--out): hole_mask_check.csv (one line per step), profiles_<step>.csv (slice, n and mean for
both masks), hole_mask_check.json.
Run:  python hole_mask_check.py
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=r"results_v3")
    p.add_argument("--hole-dir", default=r"results_hole")
    p.add_argument("--out", default=r"results_holemask")
    p.add_argument("--band", type=float, default=2.0, help="voxels added to the measured radius (as hole_band)")
    p.add_argument("--zone", type=int, nargs=2, default=(420, 500))
    p.add_argument("--core", type=int, nargs=2, default=(200, 700))
    args = p.parse_args()

    import pandas as pd
    import analyze_windows as aw
    import series_analysis as sa
    import crack_pod as cp

    folder = Path(args.dir)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    wins = sa.discover(folder)
    scans = list(wins)
    pairs = []
    for a, b in zip(scans[:-1], scans[1:]):
        ref, tgt = wins[a][-1], wins[b][-1]
        if ref.split("_", 2)[2] == tgt.split("_", 2)[2]:              # identical projection range only
            pairs.append((ref, tgt))
    print(f"{len(pairs)} angle-matched steps")

    # same settings as crack_pod pod / series_v5 (defaults of crack_pod)
    a = SimpleNamespace(block=64, verify_full=0, k=4.0, smooth=1.5, core=tuple(args.core), mask_method="geometric",
                        dir=str(folder), hole_d_mm=None, hole_z=(360, 550), surface_band=12, hole_band=2,
                        bright_dilate=2)
    rows, summary = [], {}
    for ref_tag, tgt_tag in pairs:
        print(f"{tgt_tag} minus {ref_tag}")
        B = cp.pair_baseline(a, folder, mu_range, ref_tag, tgt_tag)
        nz, nr, nc = B.D.shape
        H = pd.read_csv(Path(args.hole_dir) / f"hole_rows_{ref_tag}.csv").sort_values("row")
        rr = np.arange(nr)
        zc = np.interp(rr, H.row.values, H.centre_slice.values)
        xc = np.interp(rr, H.row.values, H.centre_col.values)
        vox_mm = float(B.ref_info["voxel_mm"])
        rmaj = np.interp(rr, H.row.values, H.d_major_mm.values) / 2 / vox_mm
        zz = (B.z_first + np.arange(nz, dtype=np.float32))[:, None, None]
        cc = np.arange(nc, dtype=np.float32)[None, None, :]
        excl = np.sqrt((cc - xc[None, :, None]) ** 2 + (zz - zc[None, :, None]) ** 2) <= (rmaj[None, :, None] + args.band)
        m2 = B.mask & ~excl
        removed = (B.mask & excl).reshape(nz, -1).sum(1)
        del excl
        n1 = B.mask.reshape(nz, -1).sum(1).astype(float)
        n2 = m2.reshape(nz, -1).sum(1).astype(float)
        s2 = np.where(m2, B.D, 0).reshape(nz, -1).sum(1, dtype=np.float64)
        mean1 = B.sumD / np.maximum(n1, 1)
        mean2 = s2 / np.maximum(n2, 1)
        z = B.z
        prof = pd.DataFrame(dict(slice=z, n_mask=n1, mean_mask=mean1, n_removed=removed, n_corrected=n2, mean_corrected=mean2))
        prof.to_csv(out / f"profiles_{tgt_tag[:4]}_minus_{ref_tag[:4]}.csv", index=False, encoding="utf-8-sig")
        v = n2 >= 100
        core = v & (z >= args.core[0]) & (z <= args.core[1])
        zone = v & (z >= args.zone[0]) & (z <= args.zone[1])
        far = core & ~zone
        r = dict(reference=ref_tag, target=tgt_tag, max_removed_per_slice=int(removed.max()),
                 slice_of_max_removed=int(z[np.argmax(removed)]),
                 removed_total=int(removed.sum()))
        for lab, mm in (("mask", mean1), ("corrected", mean2)):
            base = np.median(mm[far]); sd = 1.4826 * np.median(np.abs(mm[far] - base))
            d = mm - base
            i = int(np.argmin(np.where(zone, d, np.inf)))
            r[f"{lab}_D_min"] = float(d[i]); r[f"{lab}_D_min_slice"] = int(z[i]); r[f"{lab}_D_min_SD"] = float(d[i] / sd)
            r[f"{lab}_I_zone"] = float(d[zone].sum())
        rows.append(r)
        print(f"  removed up to {r['max_removed_per_slice']} voxels/slice (slice {r['slice_of_max_removed']}); strongest dark slice "
              f"{r['mask_D_min']:+.2e} @ {r['mask_D_min_slice']} -> {r['corrected_D_min']:+.2e} @ {r['corrected_D_min_slice']}; "
              f"zone integral {r['mask_I_zone']:+.2e} -> {r['corrected_I_zone']:+.2e}")
        del B
    T = pd.DataFrame(rows)
    T.to_csv(out / "hole_mask_check.csv", index=False, encoding="utf-8-sig")
    (out / "hole_mask_check.json").write_text(json.dumps(dict(band_vox=args.band, zone=args.zone, core=args.core,
                                                              steps=rows), indent=1), encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
