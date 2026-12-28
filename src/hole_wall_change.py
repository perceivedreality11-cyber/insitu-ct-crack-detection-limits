#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
hole_wall_change.py
Does the hole wall move between scans, and in which direction?

With the full-section mask, comparisons of windows covering the same projection range in successive
scans (w02 of scan k minus w02 of scan k-1) show small negative slice means exactly at the top and bottom
tangent slices of the hole. Three explanations predict different angular patterns of the change at the
hole wall (angle theta in the x-z plane around the hole axis; 90 deg = towards higher slice numbers):
  - rigid shift along z left by the registration        -> dipole (sin theta): darker on one side, brighter on the other
  - elongation of the hole along the loading axis       -> cos 2theta < 0: darker at 90 / 270 deg, not at 0 / 180 deg
  - uniform recession / lower attenuation of the wall   -> constant: darker all round
For every comparison the wall displacement is estimated per 45-degree sector from the difference integrated
across the wall:  dr(theta) = -(sum over shells of mean D * shell width) / (mu_material - mu_void),
and the profile is fitted with c0 + c1 cos + s1 sin + c2 cos2theta. The same estimate around a virtual hole
(same axis, shifted by +-160 slices into solid material) gives the noise level of the method.

Reads window volumes from results_v3; writes only to --out.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import analyze_windows as aw
import series_analysis as sa
import specimen_mask as smk

SHELLS = [(-4, -2), (-2, 0), (0, 2), (2, 4)]
SECTORS = np.arange(0, 360, 45)


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


def wall_profile(D, keep, z_first, H, zc, rows):
    """Mean D per (shell, sector) around an axis at slice zc (column line and radius from H)."""
    lo, hi = int(zc - H["r_vox"] - 12), int(zc + H["r_vox"] + 13)
    a, b = max(lo - z_first, 0), min(hi - z_first, D.shape[0])
    sub = D[a:b, rows[0]:rows[1]]
    kp = keep[a:b, rows[0]:rows[1]]
    zz = (z_first + np.arange(a, b, dtype=np.float32))[:, None, None]
    rr = np.arange(rows[0], rows[1], dtype=np.float32)[None, :, None]
    cc = np.arange(D.shape[2], dtype=np.float32)[None, None, :]
    shp = sub.shape
    dx = np.broadcast_to(cc - (H["col_a"] + H["col_b"] * rr), shp)
    dz = np.broadcast_to(zz - zc, shp)
    dist = np.sqrt(dx ** 2 + dz ** 2) - H["r_vox"]
    ang = (np.degrees(np.arctan2(dz, dx)) + 360.0 + 22.5) % 360.0
    sec = (ang // 45).astype(int)
    M = np.full((len(SHELLS), len(SECTORS)), np.nan)
    N = np.zeros_like(M, dtype=int)
    for i, (s0, s1) in enumerate(SHELLS):
        sh = (dist >= s0) & (dist < s1) & kp
        for j in range(len(SECTORS)):
            sel = sh & (sec == j)
            N[i, j] = int(sel.sum())
            if N[i, j] >= 50:
                M[i, j] = float(sub[sel].mean())
    return M, N


def displacement(M, dmu, vox_um):
    """Wall displacement per sector (um, > 0 = wall moves into the material / hole grows)."""
    w = np.array([s1 - s0 for s0, s1 in SHELLS], float)[:, None]
    integ = np.nansum(M * w, axis=0)
    dr_vox = -integ / dmu
    th = np.radians(SECTORS)
    A = np.c_[np.ones_like(th), np.cos(th), np.sin(th), np.cos(2 * th)]
    coef, *_ = np.linalg.lstsq(A, dr_vox, rcond=None)
    return dr_vox * vox_um, dict(uniform_um=coef[0] * vox_um, cos_um=coef[1] * vox_um,
                                 sin_um=coef[2] * vox_um, cos2_um=coef[3] * vox_um)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=r"results_v3")
    ap.add_argument("--out", default=r"results_holewall")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--virtual-offsets", type=int, nargs="*", default=[-160, 160])
    ap.add_argument("--last-prefracture-scan", default="0007_0")
    ap.add_argument("--kinds", nargs="+", default=["step-matched", "step-mismatched", "control"])
    ap.add_argument("--check-matched-um", type=float,
                    help="exit with code 1 if the median rigid residual (sqrt(cos^2 + sin^2)) of the matched steps exceeds this value")
    args = ap.parse_args()
    folder, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mu_range = json.loads((folder / "recon_config.json").read_text(encoding="utf-8"))["mu_range"]
    wins = sa.discover(folder)
    scans = [s for s in wins if s <= args.last_prefracture_scan]
    rng = lambda t: t.split("_p")[-1]
    pairs = []
    for k in range(1, len(scans)):
        ref = wins[scans[k - 1]][-1]
        for t in wins[scans[k]]:
            pairs.append(("step-matched" if rng(t) == rng(ref) else "step-mismatched", ref, t))
    for s in scans:
        pairs.append(("control", wins[s][-1], wins[s][0]))
    pairs = [p for p in pairs if p[0] in args.kinds]
    log(f"{len(pairs)} comparisons")
    rows_out, cache = [], {}
    for kind, ref_tag, tgt_tag in pairs:
        ref, info = aw.load_volume(folder, ref_tag, mu_range)
        z0, vox = info["slices"][0], float(info["voxel_mm"])
        mask, material, _, minfo = smk.build_mask(ref, z0, vox, folder=folder)
        H = minfo["hole"]
        dmu = H["mu_material"] - H["mu_void"]
        body_rows = np.nonzero(material[int(round(H["slice"])) - z0].any(1))[0]
        rows = (int(body_rows.min()) + 15, int(body_rows.max()) - 15)
        # material outside the near-surface band and not bright; the hole itself is allowed (shells reach inside)
        dh = smk.hole_distance(ref.shape, z0, H)
        keep = mask | ((dh > -6) & (dh <= 2))                    # analysed material + hole-wall band + hole interior
        del dh
        tgt, _ = aw.load_volume(folder, tgt_tag, mu_range)
        reg, shifts = aw.register_blockwise(ref, tgt, args.block, weight=smk.registration_region(material, z0, H))
        D = reg - ref
        del reg, tgt
        for label, zc in [("hole", H["slice"])] + [(f"virtual{o:+d}", H["slice"] + o) for o in args.virtual_offsets]:
            if label.startswith("virtual"):
                kp = mask.copy()                         # solid material only
            else:
                kp = keep
            M, N = wall_profile(D, kp, z0, H, zc, rows)
            dr, fit = displacement(M, dmu, vox * 1e3)
            near = [b for b in shifts if b["z_from"] <= zc - z0 <= b["z_to"]]
            rows_out.append(dict(kind=kind, reference=ref_tag, target=tgt_tag, axis=label, axis_slice=float(zc),
                                 block_shift_zyx=[near[0]["dz"], near[0]["dy"], near[0]["dx"]] if near else None,
                                 block_phase_corr_zyx=near[0].get("phase_corr") if near else None,
                                 dmu=float(dmu), dr_um_by_sector=[round(float(x), 4) for x in dr],
                                 n_by_shell_sector=N.tolist(), **{k: round(float(v), 4) for k, v in fit.items()}))
            log(f"{kind:16s} {tgt_tag} - {ref_tag} [{label}]: uniform {fit['uniform_um']:+.3f} um, "
                f"cos2 {fit['cos2_um']:+.3f} um, sin {fit['sin_um']:+.3f} um, cos {fit['cos_um']:+.3f} um")
        del D, ref, mask, material, keep
    (out / "hole_wall_change.json").write_text(json.dumps(dict(
        note="dr > 0: the wall moves into the material (hole grows). sectors: 0 = +x (width), 90 = +z (higher slice, "
             "loading axis), 180 = -x, 270 = -z. virtual axes: same geometry in solid material (noise of the estimate).",
        sectors_deg=SECTORS.tolist(), shells_vox=SHELLS, results=rows_out), indent=1), encoding="utf-8")
    import pandas as pd
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("dr_um_by_sector", "n_by_shell_sector")} for r in rows_out])
    df.to_csv(out / "hole_wall_change.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for r in rows_out:
        st = dict(color={"step-matched": "C3", "step-mismatched": "C1", "control": "C0"}[r["kind"]],
                  alpha=0.9 if r["axis"] == "hole" else 0.25, lw=1.2 if r["axis"] == "hole" else 0.8)
        ax[0 if r["axis"] == "hole" else 1].plot(SECTORS, r["dr_um_by_sector"], marker="o", ms=3, **st)
    for a, t in zip(ax, ["hole wall", "virtual holes in solid material (noise)"]):
        a.axhline(0, color="k", lw=0.6)
        a.set_xticks(SECTORS)
        a.set_xlabel("sector (deg): 0 = +x, 90 = +z (loading axis), 180 = -x, 270 = -z")
        a.set_ylabel("wall displacement (um), > 0 = hole grows")
        a.set_title(t + "   red: matched windows, orange: other steps, blue: controls", fontsize=9)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "hole_wall_change.png", dpi=130)
    log(f"done -> {out}")
    m = df[(df.kind == "step-matched") & (df.axis == "hole")]
    if len(m):
        amp = np.sqrt(m.cos_um ** 2 + m.sin_um ** 2)
        log(f"matched steps, rigid residual of the hole wall: median {amp.median():.2f} um, max {amp.max():.2f} um; "
            f"uniform {m.uniform_um.min():+.2f} to {m.uniform_um.max():+.2f} um; cos2 {m.cos2_um.min():+.2f} to {m.cos2_um.max():+.2f} um")
        if args.check_matched_um is not None and amp.median() > args.check_matched_um:
            log(f"CHECK FAILED: median residual above {args.check_matched_um:g} um -> registration still not good enough")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
