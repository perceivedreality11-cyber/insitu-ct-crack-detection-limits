#!/usr/bin/env python
"""
pod_ci.py - detection limits and their confidence bounds from a crack_pod.py trial table.

For every surface (planar / measured), comparison type (mismatched / matched), plane set (all planes,
hole plane) and footprint, the script reports
  n       trials evaluated (trials whose baseline already exceeded a threshold are excluded)
  det     trials detected within the tested range
  a50/a90 smallest tested opening at which POD >= 0.5 / >= 0.9 (order statistics)
  a90/95  smallest tested opening at which the one-sided 95 % Clopper-Pearson lower bound of POD
          reaches 0.9 (needs n >= 29)
  pod_hi, ci_lo, ci_hi  POD at the largest tested opening with its two-sided 95 % Clopper-Pearson interval
Matched = target window covering the same projection range as the reference (w02, 490-1046).
Trials at different planes of one comparison share its background, so the intervals assume an
independence that does not hold (w* depends mainly on the crack plane) and overstate the precision.
The article therefore reports a50 and a90 only, as empirical values for the tested planes; the
a90/95 and Clopper-Pearson columns are given for information and are not used in it.

Run:  python pod_ci.py --trials results_pod_v5/pod_trials.csv --out results_pod_v5/pod_ci.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import beta


def a_q(ws, q, grid):
    for g in grid:
        if (ws <= g + 1e-9).mean() >= q:
            return g
    return np.nan


def a90_95(ws, grid):
    n = len(ws)
    for g in grid:
        k = int((ws <= g + 1e-9).sum())
        if k > 0 and beta.ppf(0.05, k, n - k + 1) >= 0.9:
            return g
    return np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", required=True, help="pod_trials.csv written by crack_pod.py pod")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hole-site", type=int, default=446)
    ap.add_argument("--matched-tag", default="w02_p0490-1046")
    args = ap.parse_args()
    d = pd.read_csv(args.trials)
    d["matched"] = d.target.str.contains(args.matched_tag)
    w = d.global_wstar_any_um
    grid = np.array(sorted(set(w[np.isfinite(w)])))
    rows = []
    for surf in sorted(d.surface.unique()):
        for m in (False, True):
            for sites in ("all", args.hole_site):
                for shp in sorted(d["shape"].unique()):
                    s = d[(d.surface == surf) & (d.matched == m) & (d["shape"] == shp) & (~d.global_baseline_exceeds)]
                    if sites != "all":
                        s = s[s.site == sites]
                    if len(s) == 0:
                        continue
                    ws = s.global_wstar_any_um.values
                    n, k = len(ws), int(np.isfinite(ws).sum())
                    rows.append(dict(surface=surf, comparison="matched" if m else "mismatched", planes=sites,
                                     shape=shp, n=n, det=k, a50=a_q(ws, .5, grid), a90=a_q(ws, .9, grid),
                                     a90_95=a90_95(ws, grid), pod_hi=k / n,
                                     ci_lo=beta.ppf(.025, k, n - k + 1) if k > 0 else 0.0,
                                     ci_hi=beta.ppf(.975, k + 1, n - k) if k < n else 1.0))
    r = pd.DataFrame(rows)
    r.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200):
        print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
