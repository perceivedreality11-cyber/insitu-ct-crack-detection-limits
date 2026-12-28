#!/usr/bin/env python
"""
control_sets.py - how the decision thresholds and the POD depend on the set of controls.

The controls of crack_pod.py (--control-orientation step) are of two types: window w00 or w01 of scan k
minus the last window of the same scan. This script evaluates the mismatched step comparisons with

  pooled   thresholds = largest values of all controls (the rule used in the article);
  by_type  thresholds = largest values of the controls whose target window is the same as that of the
           comparison (w00 or w01). A comparison whose projection range has no control of its own
           (w02 of scan 0007) is evaluated with the pooled thresholds and marked as such.

If a comparison without a crack is exchangeable with the n controls that set a threshold, it exceeds that
threshold with a probability of at most 1/(n + 1); for three statistics combined by "any" the false-call
probability is at most 3/(n + 1): 0.20 for n = 14 and 0.375 for n = 7. The pooled thresholds are never lower
than those by type, so the limit for n = 7 holds for the pooled rule as well. The limits follow from the
construction of the thresholds; they are not measured rates. The controls were acquired while loading
continued, so they are assumed, not known, to contain no new damage.

No images are needed: the script reads the pair files and the summary written by
``crack_pod.py pod --control-orientation step --step-nulls``.

Run:  python control_sets.py --pairs results_pod_v7/pairs --summary results_pod_v7/pod_summary.json \\
          --out results_control_sets

Output: control_maxima.csv, step_baselines.csv, trials.csv, pod_by_control_set.csv, a90_leave_out.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

STATS = ("frac_max", "anom_max", "region_max")


def window(tag):
    return tag.split("_")[2]


def first_detected(hit, openings):
    ok = np.logical_and.accumulate(hit[::-1])[::-1]
    return float(openings[np.argmax(ok)]) if ok.any() else np.inf


def order_stats(w):
    w = np.sort(np.asarray(w, float)); n = len(w)
    if n == 0:
        return dict(n=0, detected=0, a50=np.nan, a90=np.nan)
    return dict(n=n, detected=int(np.isfinite(w).sum()), a50=w[int(np.ceil(0.5 * n)) - 1],
                a90=w[int(np.ceil(0.9 * n)) - 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hole-site", type=int, default=446)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.summary, encoding="utf-8") as fh:
        S = json.load(fh)
    if S.get("control_orientation") != "step":
        raise SystemExit("the summary was not computed with --control-orientation step")
    openings = np.asarray(S["openings_um"], float)

    C = pd.DataFrame(S["controls"])
    C["type"] = C.target.map(window)
    C[["reference", "target", "type", *STATS, "sigma"]].to_csv(os.path.join(a.out, "control_maxima.csv"), index=False)
    pooled = C[list(STATS)].max().to_numpy(float)
    by_type = {t: g[list(STATS)].max().to_numpy(float) for t, g in C.groupby("type")}
    n_type = C.groupby("type").size().to_dict()
    rng = C.groupby("type")[list(STATS)].agg(["min", "max"])

    base, rows = [], []
    for f in sorted(glob.glob(os.path.join(a.pairs, "step__*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        r0 = d["rows"][0]
        ref, tgt = r0["reference"], r0["target"]
        if ref.split("_")[-1] == tgt.split("_")[-1]:
            continue                                                     # matched: same projection range
        t = window(tgt)
        own = by_type.get(t)
        thr = dict(pooled=pooled, by_type=pooled if own is None else own)
        if "null" not in d:
            raise SystemExit(f"{f}: run crack_pod.py with --step-nulls first")
        x = np.array([d["null"][k] for k in STATS], float)
        base.append(dict(reference=ref, target=tgt, type=t, has_own_controls=own is not None,
                         **dict(zip(STATS, x)),
                         **{f"exceeds_{k}": "+".join(s for s, b in zip(STATS, x > v) if b) for k, v in thr.items()}))
        for r in d["rows"]:
            s = np.asarray(r["stats"], float)
            for k, v in thr.items():
                hit = (s > v).any(1)
                rows.append(dict(thresholds=k, reference=ref, target=tgt, type=t, has_own_controls=own is not None,
                                 surface=r["surface"], site=r["site"], shape=r["shape"],
                                 baseline_exceeds=bool(hit[0]), wstar_um=first_detected(hit[1:], openings)))
    B, T = pd.DataFrame(base), pd.DataFrame(rows)
    B.to_csv(os.path.join(a.out, "step_baselines.csv"), index=False)
    T.to_csv(os.path.join(a.out, "trials.csv"), index=False)

    sets = [("all mismatched", T.type != ""), ("with own controls", T.has_own_controls)]
    sets += [(f"{t} targets", T.type == t) for t in sorted(by_type)]
    out = []
    for name, m in sets:
        for k in ("pooled", "by_type"):
            for (surf, shape), g in T[m & (T.thresholds == k)].groupby(["surface", "shape"]):
                for planes, gg in (("all", g), ("hole", g[g.site == a.hole_site])):
                    out.append(dict(comparisons=name, n_comparisons=gg.target.nunique(), thresholds=k, surface=surf,
                                    planes=planes, shape=shape, excluded=int(gg.baseline_exceeds.sum()),
                                    **order_stats(gg[~gg.baseline_exceeds].wstar_um)))
    P = pd.DataFrame(out)
    P.to_csv(os.path.join(a.out, "pod_by_control_set.csv"), index=False)

    lo = []
    F = T[(T.surface == "planar") & (T["shape"] == "full-section") & ~T.baseline_exceeds]
    for name, m in (("all mismatched", F.type != ""), ("with own controls", F.has_own_controls)):
        for k in ("pooled", "by_type"):
            g = F[m & (F.thresholds == k)]
            lo.append(dict(comparisons=name, thresholds=k, left_out="none", **order_stats(g.wstar_um)))
            for s in sorted(g.site.unique()):
                lo.append(dict(comparisons=name, thresholds=k, left_out=f"plane {s}", **order_stats(g[g.site != s].wstar_um)))
            for s in sorted(g.target.str[:4].unique()):
                lo.append(dict(comparisons=name, thresholds=k, left_out=f"target scan {s}",
                               **order_stats(g[g.target.str[:4] != s].wstar_um)))
    L = pd.DataFrame(lo)
    L.to_csv(os.path.join(a.out, "a90_leave_out.csv"), index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 200):
        print(f"pooled thresholds (n = {len(C)}): {pooled}; false-call limit 3/{len(C) + 1} = {3 / (len(C) + 1):.3f}")
        for t, v in by_type.items():
            print(f"{t} thresholds (n = {n_type[t]}): {v}; false-call limit 3/{n_type[t] + 1} = {3 / (n_type[t] + 1):.3f}")
        print(rng.T.to_string()); print(B.to_string(index=False))
        print(P.round(3).to_string(index=False)); print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
