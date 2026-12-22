"""
zonemap_stats.py - statistics of the zone around the hole from the files written by `crack_pod.py zonemap`.

Sub-commands
  bounds  zone integral I (slices 420-500), its far-field noise sigma_I and the integrated upper bounds (2-sigma and
          t margin) of every comparison in a folder (used for the comparisons over several load steps and for the
          reconstruction variants); responses per um are taken from `bound_response.py` output (--response).
  ligaments  mean difference of the right- and left-hand ligament (0.25-1.5 mm from the hole axis, slices 440-459),
          each lateral bin referred to its own far-field mean.
  arc     the same ligament means taken from the 440-459 maps, averaged over the comparisons of one window, with and
          without a ring of given radii about the rotation axis (ring-type artefact).
  strain  axial strain of the core and extension across the hole plane from the registration block shifts
          (needs zonemap files that contain shift_dz).

Run:  python zonemap_stats.py bounds --dir results_zonemap_multistep --response w00=results_bounds_w00/response.json ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

LATE = ("0004", "0005", "0006")          # reference scans of the last three load steps


def parse_name(f):
    tgt, ref = Path(f).stem[len("zonemap__"):].split("__minus__")
    return ref[:4], tgt[:4], tgt.split("_")[2]          # reference scan, target scan, window


def slice_means(d):
    z, N = d["z"], d["Nx"].sum(1)
    v = N >= 100
    m = np.where(v, d["Sx"].sum(1) / np.maximum(N, 1), np.nan)
    zone = v & (z >= 420) & (z <= 500)
    far = v & (z >= 200) & (z <= 700) & ~((z >= 420) & (z <= 500))
    return z, m, zone, far


def zone_integral(d):
    """I, sigma_I and whether I is more negative than every far-field sum (step 10), as in bound_response.py."""
    z, m, zone, far = slice_means(d)
    dd = m - np.median(m[far]); n = zone.sum(); zf, df = z[far], dd[far]
    sums = np.array([df[(zf >= a) & (zf < a + n)].sum() for a in range(200, 701 - n, 10)
                     if ((zf >= a) & (zf < a + n)).sum() == n])
    I = dd[zone].sum()
    return I, sums.std(), I < -np.abs(sums).max()


def cmd_bounds(args, files):
    R = {}
    for r in args.response:
        w, p = r.split("=", 1)
        q = json.loads(Path(p).read_text(encoding="utf-8"))["responses"]
        R[w] = [abs(q[k]["integral_per_um"]) for k in ("planar|full-section", "planar|pm0.5mm")]
    print("reference target window  I(1e-3/mm) sigma_I  I/sigma_I below_far  equiv  full_2s full_t  strip_2s strip_t (um)")
    for f in files:
        r, t, w = parse_name(f); I, s, below = zone_integral(np.load(f))
        if w not in R:
            print(f"{r} {t} {w}  {I*1e3:8.2f} {s*1e3:6.2f} {I/s:7.2f} {below}"); continue
        full, strip = R[w]; b = max(-I, 0)
        print(f"{r} {t} {w}  {I*1e3:8.2f} {s*1e3:6.2f} {I/s:7.2f} {below!s:5s} {-I/full:6.2f}  {(b+2*s)/full:6.2f} "
              f"{(b+3.31*s)/full:6.2f}  {(b+2*s)/strip:6.2f} {(b+3.31*s)/strip:6.2f}")


def cmd_ligaments(args, files):
    print("reference target window  right  left  (1e-3 per mm)")
    for f in files:
        d = np.load(f); z, _, _, far = slice_means(d); Sx, Nx = d["Sx"], d["Nx"]
        xe = d["x_edges_mm"]; xc = 0.5 * (xe[1:] + xe[:-1]); h = (z >= 440) & (z <= 459)
        base = Sx[far].sum(0) / np.maximum(Nx[far].sum(0), 1)
        S, N = (Sx[h] - base * Nx[h]).sum(0), Nx[h].sum(0)
        val = [S[s].sum() / N[s].sum() / args.scale * 1e3
               for s in ((xc > 0.25) & (xc < 1.5), (xc < -0.25) & (xc > -1.5))]
        print(*parse_name(f), f"{val[0]:+.3f} {val[1]:+.3f}")


def cmd_arc(args, files):
    groups = {}
    for f in files:
        r, _, w = parse_name(f)
        if r in LATE: groups.setdefault(w, []).append(np.load(f))
    print("window n side  all  without_ring  (1e-3 per mm)")
    for w, D in sorted(groups.items()):
        M = [d["map_440_459"] - np.nanmedian((d["map_360_379"] + d["map_520_539"]) / 2) for d in D]
        n = np.sum([np.isfinite(m) for m in M], 0)
        M = np.where(n > 0, np.nansum(M, 0) / np.maximum(n, 1), np.nan) / args.scale * 1e3
        y, x = np.indices(M.shape); vox = float(D[0]["vox_mm"])
        rad = np.hypot(y - args.axis[0], x - args.axis[1]) * vox
        dx = (x - (float(D[0]["hole_col_a"]) + float(D[0]["hole_col_b"]) * y)) * vox
        ring = (rad >= args.ring[0]) & (rad < args.ring[1])
        for side, s in (("right", (dx > 0.25) & (dx < 1.5)), ("left", (dx < -0.25) & (dx > -1.5))):
            s = s & np.isfinite(M)
            print(f"{w} {len(D)} {side:5s} {M[s].mean():+.3f} {M[s & ~ring].mean():+.3f}")


def cmd_strain(args, files):
    print("reference target window  core_strain(1e-4)  hole_pair(1e-4)  ratio  excess_extension_um")
    for f in files:
        d = np.load(f)
        if "shift_dz" not in d.files: raise SystemExit(f"{f}: no block shifts; run crack_pod.py zonemap again")
        zc, dz = (d["shift_z_from"] + d["shift_z_to"]) / 2, d["shift_dz"]
        core = (zc >= 200) & (zc <= 700); mean = -np.polyfit(zc[core], dz[core], 1)[0]
        i, j = np.argmin(abs(zc - 397.5)), np.argmin(abs(zc - 461.5))          # blocks on either side of the hole plane
        pair = -(dz[j] - dz[i]) / (zc[j] - zc[i])
        print(*parse_name(f), f"{mean*1e4:6.2f} {pair*1e4:6.2f} {pair/mean:5.2f} "
                              f"{(pair-mean)*(zc[j]-zc[i])*float(d['vox_mm'])*1e3:5.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("bounds", "ligaments", "arc", "strain"):
        q = sub.add_parser(name); q.add_argument("--dir", required=True)
        if name == "bounds": q.add_argument("--response", action="append", default=[], help="<window>=<response.json>")
        if name in ("ligaments", "arc"):
            q.add_argument("--scale", type=float, default=1.0, help="grey values per mm^-1 (vendor volumes: 3.97e4)")
        if name == "arc":
            q.add_argument("--axis", type=float, nargs=2, default=(288.5, 224.5), help="row and column of the rotation axis")
            q.add_argument("--ring", type=float, nargs=2, default=(0.4, 0.8), help="inner and outer radius (mm)")
    args = p.parse_args()
    files = sorted(Path(args.dir).glob("zonemap__*.npz"))
    if not files: raise SystemExit(f"no zonemap__*.npz in {args.dir}")
    globals()[f"cmd_{args.cmd}"](args, files)


if __name__ == "__main__":
    main()
