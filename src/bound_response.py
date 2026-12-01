"""
bound_response.py - in-mask slice-mean response of the synthetic-crack kernels and the
equivalent-opening upper bounds of the pre-fracture steps.

Why: the upper bounds so far divided slice-mean signals by 1.55e-3 1/mm per um, which is the
30th-most-negative SMOOTHED VOXEL response of the trade-off kernel, not a slice-mean response.
This script measures the slice-mean response inside the real analysis mask (specimen_mask.build_mask,
same settings as crack_pod / series_v5) and gives two bounds per step:

  peak bound       w = (|D_min| + 2 sd_far) / |R_peak|   valid for a planar crack normal to the loading axis
  integrated bound w = (-I_zone + 2 sd_I)  / |R_int|     I_zone = sum of the slice means over slices 420-500;
                                                         insensitive to fracture-surface relief (the void volume
                                                         depends only on opening x projected area)

Inputs (read only): window volume (results_v3), kernels (results_pod_v3/kernels), slice profiles
(results_v3/series_v5). Output: <out>/response.json, <out>/bounds.csv.

Run:  python bound_response.py
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def slice_mean_response(K, mask_slab, w_ref_um):
    """Slice mean of kernel K inside mask_slab, per um of opening (1/mm per um), one value per slice."""
    n = mask_slab.reshape(mask_slab.shape[0], -1).sum(1).astype(float)
    s = np.where(mask_slab, K, 0).reshape(K.shape[0], -1).sum(1, dtype=np.float64)
    return s / np.maximum(n, 1) / w_ref_um


def kernel_responses(args, mask, z_first):
    out = {}
    for surf in ("planar", "measured"):
        files = [Path(args.kernels) / f"K_{surf}_{args.window}_z{args.site}_ring{i}{args.kernel_tag}.npz" for i in range(4)]
        if not all(f.exists() for f in files):
            print(f"  {surf}: kernels missing, skipped")
            continue
        ring = [np.load(f) for f in files]
        w_ref = float(ring[0]["w_ref_um"])
        for shape, idx in (("pm0.5mm", [0, 1]), ("full-section", [0, 1, 2, 3])):
            K = sum(ring[i]["K"].astype(np.float32) for i in idx)
            half = (K.shape[0] - 1) // 2
            i0 = args.site - half - z_first
            if K.shape[1:] != mask.shape[1:]:
                raise SystemExit(f"kernel in-plane size {K.shape[1:]} differs from the volume {mask.shape[1:]}")
            prof = slice_mean_response(K, mask[i0:i0 + K.shape[0]], w_ref)
            out[f"{surf}|{shape}"] = dict(peak_per_um=float(prof.min()), peak_slice=int(args.site - half + np.argmin(prof)),
                                          integral_per_um=float(prof.sum()), n_slices=int(K.shape[0]),
                                          profile_per_um=[float(x) for x in prof])
            print(f"  {surf:8s} {shape:12s}: peak {prof.min():+.3e}  integral {prof.sum():+.3e}  1/mm per um "
                  f"(peak/integral {prof.min() / prof.sum():.3f})")
    return out


def bounds(args, resp):
    import pandas as pd
    rows = []
    for f in sorted(glob.glob(os.path.join(args.series, "step_*", "*_slices.csv"))):
        grp = os.path.basename(os.path.dirname(f))
        tgt, ref = os.path.basename(f).replace("_slices.csv", "").split("__minus__")
        matched = tgt.split("_", 2)[2] == ref.split("_", 2)[2]        # identical projection range
        df = pd.read_csv(f)
        z, m, n = df.slice.values, df.mean_D.values, df.n_voxels.values
        v = n >= 100
        core = v & (z >= args.core[0]) & (z <= args.core[1])
        zone = v & (z >= args.zone[0]) & (z <= args.zone[1])
        far = core & ~zone
        base = np.median(m[far]); sd = 1.4826 * np.median(np.abs(m[far] - base))
        d = m - base
        i = int(np.argmin(np.where(zone, d, np.inf)))
        I = float(d[zone].sum()); L = int(zone.sum())
        zf, dfar = z[far], d[far]
        sums = [dfar[(zf >= a) & (zf < a + L)].sum() for a in range(args.core[0], args.core[1] - L + 1, 10)
                if ((zf >= a) & (zf < a + L)).sum() == L]
        sI = float(np.std(sums)) if len(sums) > 3 else float("nan")
        r = dict(comparison=grp, target=tgt, reference=ref, matched=matched, sd_far=sd, D_min=float(d[i]),
                 D_min_slice=int(z[i]), I_zone=I, sd_I=sI, n_windows_sd_I=len(sums))
        for key, R in resp.items():
            r[f"peak_bound_um|{key}"] = (-d[i] + 2 * sd) / abs(R["peak_per_um"])
            r[f"int_bound_um|{key}"] = (-I + 2 * sI) / abs(R["integral_per_um"])
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=r"results_v3")
    p.add_argument("--ref", default="0004_0_w02_p0490-1046", help="window volume that defines the analysis mask")
    p.add_argument("--kernels", default=r"results_pod_v3/kernels")
    p.add_argument("--window", default="p0490-1046")
    p.add_argument("--kernel-tag", default="", help="suffix of blurred kernels, e.g. _blur0.80x0.80")
    p.add_argument("--site", type=int, default=446)
    p.add_argument("--series", default=r"results_v3/series_v5")
    p.add_argument("--out", default=r"results_bounds")
    p.add_argument("--core", type=int, nargs=2, default=(200, 700))
    p.add_argument("--zone", type=int, nargs=2, default=(420, 500))
    args = p.parse_args()

    import analyze_windows as aw
    import specimen_mask as smk
    folder = Path(args.dir)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    ref, info = aw.load_volume(folder, args.ref, mu_range)
    z_first, vox = int(info["slices"][0]), float(info["voxel_mm"])
    print(f"mask from {args.ref} (slices from {z_first}), same settings as crack_pod / series_v5")
    mask, _, _, minfo = smk.build_mask(ref, z_first, vox, folder=folder, hole_z=(360, 550),
                                       surface_band=12, hole_band=2, bright_dilate=2)
    del ref
    print(f"  analysed voxels per slice (median) {minfo['mask_voxels_per_slice_median']:.0f}")
    print("slice-mean response inside the mask:")
    resp = kernel_responses(args, mask, z_first)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "response.json").write_text(json.dumps(dict(reference=args.ref, window=args.window, site=args.site,
                                                       responses=resp), indent=1), encoding="utf-8")
    B = bounds(args, resp)
    B.to_csv(out / "bounds.csv", index=False, encoding="utf-8-sig")
    cols = ["comparison", "matched", "D_min", "D_min_slice"] + [c for c in B.columns if "bound" in c]
    with np.printoptions(precision=3):
        print(B[cols].round(3).to_string(index=False))
    print(f"written: {out / 'response.json'}, {out / 'bounds.csv'}")


if __name__ == "__main__":
    main()
