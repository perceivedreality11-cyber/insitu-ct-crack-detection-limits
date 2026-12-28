#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
series_analysis.py
Runs analyze_windows.py over the whole scan series and collects one summary table.

Comparisons
  step     : every window of scan k  minus  the last window of scan k-1
  control  : last window of scan k   minus  the first window of scan k (same scan; loading continued during it)
The comparison of the post-fracture scan with the last pre-fracture window acts as a
positive control (a real, fully opened crack must be detected).

Metrics per comparison (slice numbering as in the reconstructions)
  zone      : slices of the eventual fracture zone (default 441-474)
  core      : slices used for statistics away from the volume ends (default 200-700)
  zone_min_anomaly_SD : most negative per-slice mean difference in the zone after removing
                        a 51-slice running median, in units of its SD over the core
  zone_max_dark_pct   : max % of specimen voxels darker than median - k*sigma in the zone
  core_regions_n / core_regions_mm3 / largest_region_mm3 : dark regions (smoothed
                        difference) whose centroid lies in the core slices
Everything is re-computed from the files written by analyze_windows.py.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAT = re.compile(r"^(\d{4}_\d+)_(w\d{2}|full)_p(\d{4})-(\d{4})$")


def log(m):
    print(time.strftime("[%H:%M:%S] ") + str(m), flush=True)


def discover(folder):
    wins = {}
    for f in sorted(Path(folder).glob("*.tif")):
        m = PAT.match(f.stem)
        if m and (f.with_suffix(".json")).exists() and m.group(2) != "full":
            wins.setdefault(m.group(1), []).append((int(m.group(3)), f.stem))
    return {k: [t for _, t in sorted(v)] for k, v in sorted(wins.items())}


def plan(wins):
    scans = list(wins)
    jobs = []
    for k in range(1, len(scans)):
        jobs.append(dict(kind="step", name=f"step_{scans[k - 1][:4]}_to_{scans[k][:4]}",
                         ref=wins[scans[k - 1]][-1], targets=wins[scans[k]]))
    for s in scans:
        if len(wins[s]) >= 2:
            jobs.append(dict(kind="control", name=f"control_{s[:4]}", ref=wins[s][0], targets=[wins[s][-1]]))
    return jobs


def run_job(job, args, out_root):
    out = out_root / job["name"]
    done = all((out / f"{t}__minus__{job['ref']}_summary.json").exists() for t in job["targets"])
    if done and not args.redo:
        log(f"{job['name']}: already done, skipped")
        return
    cmd = [sys.executable, str(HERE / "analyze_windows.py"), "--dir", str(args.dir), "--out", str(out),
           "--ref", job["ref"], "--targets", *job["targets"],
           "--z", *[str(z) for z in args.preview_z], "--n-figs", "2"]
    log(f"{job['name']}: {job['ref']} -> {', '.join(job['targets'])}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"analyze_windows.py failed for {job['name']}")


def metrics(out_root, job, target, args):
    import pandas as pd
    from scipy.ndimage import median_filter
    base = out_root / job["name"] / f"{target}__minus__{job['ref']}"
    summ = json.loads(Path(f"{base}_summary.json").read_text(encoding="utf-8"))
    sl = pd.read_csv(f"{base}_slices.csv").sort_values("slice")
    z, m = sl["slice"].values, sl["mean_D"].values
    anom = m - median_filter(m, 51, mode="nearest")
    core = (z >= args.core[0]) & (z <= args.core[1])
    zone = (z >= args.zone[0]) & (z <= args.zone[1])
    sd = float(anom[core].std()) if core.any() else float("nan")
    i = int(np.argmin(anom[zone])) if zone.any() else None
    try:
        reg = pd.read_csv(f"{base}_dark_regions.csv")
    except Exception:
        reg = pd.DataFrame()
    if len(reg):
        rc = reg[(reg["centroid_slice"] >= args.core[0]) & (reg["centroid_slice"] <= args.core[1])]
    else:
        rc = reg
    big = rc.iloc[0] if len(rc) else None
    return dict(kind=job["kind"], comparison=job["name"], reference=job["ref"], target=target,
                target_time=" .. ".join(str(t) for t in summ.get("target_time", []) if t),
                target_load_N=summ.get("target_load_N"),
                sigma_D=round(summ["sigma_D"], 5), sigma_D_smoothed=round(summ["sigma_D_smoothed"], 5),
                zone_min_anomaly_SD=round(float(anom[zone][i] / sd), 2) if i is not None and sd > 0 else None,
                zone_min_anomaly_slice=int(z[zone][i]) if i is not None else None,
                zone_max_dark_pct=round(100 * float(sl["frac_dark"].values[zone].max()), 4) if zone.any() else None,
                core_dark_pct_p99=round(100 * float(np.percentile(sl["frac_dark"].values[core], 99)), 4) if core.any() else None,
                core_regions_n=int(len(rc)),
                core_regions_mm3=round(float(rc["volume_mm3"].sum()), 5) if len(rc) else 0.0,
                largest_region_mm3=round(float(big["volume_mm3"]), 5) if big is not None else 0.0,
                largest_region_slice=float(big["centroid_slice"]) if big is not None else None,
                largest_region_rowcol=f"{big['centroid_row']:.0f},{big['centroid_col']:.0f}" if big is not None else "")


def plot(df, path, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    x = np.arange(len(df))
    col = ["C3" if k == "step" else "C0" for k in df["kind"]]
    ax[0].bar(x, df["zone_min_anomaly_SD"].astype(float), color=col)
    ax[0].axhline(-3, color="k", lw=0.8, ls="--")
    ax[0].set_ylabel(f"zone {args.zone[0]}-{args.zone[1]}\nmin anomaly (SD)")
    ax[1].bar(x, df["zone_max_dark_pct"].astype(float), color=col)
    ax[1].set_ylabel("zone max dark\nvoxels (%)"); ax[1].set_yscale("symlog", linthresh=0.01)
    ax[2].bar(x, df["core_regions_mm3"].astype(float), color=col)
    ax[2].set_ylabel(f"dark regions in core\n{args.core[0]}-{args.core[1]} (mm$^3$)"); ax[2].set_yscale("symlog", linthresh=1e-4)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"{c}\n{t.split('_p')[0]}" for c, t in zip(df["comparison"], df["target"])],
                          rotation=90, fontsize=6)
    ax[0].set_title("red: consecutive load steps; blue: within-step controls", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=r"results_v3")
    ap.add_argument("--out", help="default: <dir>/series")
    ap.add_argument("--zone", type=int, nargs=2, default=(441, 474), help="eventual fracture zone (slices)")
    ap.add_argument("--core", type=int, nargs=2, default=(200, 700), help="slices used for statistics")
    ap.add_argument("--preview-z", type=int, nargs="*", default=[445, 460])
    ap.add_argument("--redo", action="store_true", help="re-run comparisons that already exist")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out_root = Path(args.out) if args.out else Path(args.dir) / "series"
    out_root.mkdir(parents=True, exist_ok=True)
    wins = discover(args.dir)
    log("windows found: " + "; ".join(f"{k}: {len(v)}" for k, v in wins.items()))
    jobs = plan(wins)
    if not args.summary_only:
        for j in jobs:
            run_job(j, args, out_root)
    import pandas as pd
    rows = []
    for j in jobs:
        for t in j["targets"]:
            try:
                rows.append(metrics(out_root, j, t, args))
            except FileNotFoundError:
                log(f"missing results for {j['name']} / {t}")
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "series_summary.csv", index=False, encoding="utf-8-sig")
    if len(df):
        plot(df, out_root / "series_summary.png", args)
    log(f"done -> {out_root / 'series_summary.csv'}")


if __name__ == "__main__":
    main()
