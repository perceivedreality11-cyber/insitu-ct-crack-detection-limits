"""
plane_response.py - in-mask slice-mean response of the synthetic-crack kernels for every tested crack plane.

Why: the POD depends strongly on the crack plane; a likely cause is the cone-beam geometry (a plane far from
the mid-plane, slice 479.8, is spread over more detector rows, so its peak slice-mean response falls).
This script measures, for every kernel in results_pod_v3/kernels, the peak and integrated slice-mean response
per um of opening inside the analysis mask (same mask as crack_pod / bound_response), for the full section and
the +-0.5 mm strips.

Output: <out>/plane_response.csv with one row per window range, crack surface, plane and footprint.

Run:  python plane_response.py --dir results_v3 --kernels results_pod_v3/kernels --out results_plane_response
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="results_v3")
    p.add_argument("--ref", default="0004_0_w02_p0490-1046", help="window volume that defines the analysis mask")
    p.add_argument("--kernels", default="results_pod_v3/kernels")
    p.add_argument("--out", default="results_plane_response")
    p.add_argument("--windows", nargs="+", default=["p0000-0556", "p0245-0801", "p0490-1046", "p0295-0851"])
    p.add_argument("--planar", type=int, nargs="+", default=[286, 366, 446, 526, 606])
    p.add_argument("--measured", type=int, nargs="+", default=[316, 446, 576])
    p.add_argument("--midplane", type=float, default=479.8, help="slice of the cone-beam mid-plane")
    args = p.parse_args()

    import analyze_windows as aw
    import specimen_mask as smk
    from bound_response import slice_mean_response
    folder = Path(args.dir)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    ref, info = aw.load_volume(folder, args.ref, mu_range)
    z_first, vox = int(info["slices"][0]), float(info["voxel_mm"])
    mask, _, _, minfo = smk.build_mask(ref, z_first, vox, folder=folder, hole_z=(360, 550),
                                       surface_band=12, hole_band=2, bright_dilate=2)
    del ref
    print(f"mask from {args.ref}; analysed voxels per slice (median) {minfo['mask_voxels_per_slice_median']:.0f}")
    rows = []
    for win in args.windows:
        for surf, sites in (("planar", args.planar), ("measured", args.measured)):
            for site in sites:
                files = [Path(args.kernels) / f"K_{surf}_{win}_z{site}_ring{i}.npz" for i in range(4)]
                if not all(f.exists() for f in files):
                    print(f"  {win} {surf} z{site}: kernels missing, skipped")
                    continue
                ring = [np.load(f) for f in files]
                w_ref = float(ring[0]["w_ref_um"])
                for shape, idx in (("pm0.5mm", [0, 1]), ("full-section", [0, 1, 2, 3])):
                    K = sum(ring[i]["K"].astype(np.float32) for i in idx)
                    half = (K.shape[0] - 1) // 2
                    i0 = site - half - z_first
                    prof = slice_mean_response(K, mask[i0:i0 + K.shape[0]], w_ref)
                    # rows of the detector over which the plane is spread at the specimen faces is not computed here;
                    # the width of the response profile (slices with |R| > half of the peak) is reported instead
                    fwhm = int((prof < 0.5 * prof.min()).sum())
                    rows.append(dict(window=win, surface=surf, plane=site, distance_from_midplane=round(abs(site - args.midplane), 1),
                                     footprint=shape, peak_per_um=float(prof.min()), peak_slice=int(site - half + np.argmin(prof)),
                                     integral_per_um=float(prof.sum()), halfmax_width_slices=fwhm))
                    r = rows[-1]
                    print(f"  {win} {surf:8s} z{site} {shape:12s} peak {r['peak_per_um']:+.3e} at {r['peak_slice']}  "
                          f"integral {r['integral_per_um']:+.3e}  half-max width {fwhm} slices")
    import pandas as pd
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "plane_response.csv", index=False, encoding="utf-8-sig")
    print(f"written: {out / 'plane_response.csv'}")


if __name__ == "__main__":
    main()
