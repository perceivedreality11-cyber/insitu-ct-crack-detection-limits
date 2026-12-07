"""Assemble the vendor full-scan reconstructions into window-like volumes for crack_pod.py.

Each scan's vendor slices (recon/scan_000zzz.tif) are cropped to the grid of the short-scan windows
(rows/cols of recon_config.json, shifted by the measured vendor offset of about 4 px), scaled with one
common linear range into uint16 and written as '<scan>_vf_p0000-<n-1>.tif' with a json file like those of
insitu_recon.py, so that crack_pod.py (regions, zonemap) can compare them directly. The vendor full-scan
reconstruction of the fracture scan combines intact and fractured states and must not be compared.

Usage:
    python vendor_volume.py --data <scan folders> --ref-dir results_v3 --out results_vendor --scans 0000_0 ... 0006_0
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref-dir", required=True, help="folder with recon_config.json and timeline.json of the windows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scans", nargs="+", required=True)
    ap.add_argument("--offset", type=int, nargs=2, default=(4, 4), help="vendor grid offset (rows, cols) in px")
    a = ap.parse_args()
    import tifffile
    import insitu_recon as ir
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.ref_dir) / "recon_config.json").read_text(encoding="utf-8"))
    r0, r1, c0, c1 = cfg["crop"]
    r0, r1, c0, c1 = r0 + a.offset[0], r1 + a.offset[0], c0 + a.offset[1], c1 + a.offset[1]
    lo = hi = None
    for s in a.scans:
        sc = ir.Scan(Path(a.data) / s)
        z0, z1 = sc.voi[4], sc.voi[5]
        zs = [z for z in range(z0, z1 + 1) if (sc.vendor_slices / f"scan_{z:06d}.tif").exists()]
        vol = np.stack([ir.read_tif(sc.vendor_slices / f"scan_{z:06d}.tif").astype(np.float32)[r0:r1, c0:c1] for z in zs])
        if lo is None:
            p0, p1 = np.percentile(vol[::8], [0.01, 99.99]); span = p1 - p0
            lo, hi = float(p0 - 0.2 * span), float(p1 + 0.2 * span)
        q = np.clip((vol - lo) / (hi - lo) * 65535.0, 0, 65535).astype(np.uint16)
        tag = f"{s}_vf_p0000-{sc.n - 1:04d}"
        tifffile.imwrite(out / f"{tag}.tif", q)
        info = dict(scan=s, window="vf", first_projection=0, last_projection=sc.n - 1, mode="vendor full-scan FDK",
                    voxel_mm=sc.voxel, slices=[zs[0], zs[-1]], crop_rows_cols=[r0, r1, c0, c1],
                    vendor_units_range=[lo, hi], note="vendor values, scaled linearly; units are those of the vendor software")
        (out / f"{tag}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(s, "slices", zs[0], "-", zs[-1], "->", tag, flush=True)
        if len(zs) != z1 - z0 + 1:
            print(f"  warning: {z1 - z0 + 1 - len(zs)} vendor slices missing", flush=True)
    (out / "recon_config.json").write_text(json.dumps(dict(crop=[r0, r1, c0, c1], mu_range=[lo, hi]), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
