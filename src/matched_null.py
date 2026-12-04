"""Matched comparisons as their own reference distribution, and upper bounds for every matched comparison.

Reads the pair files written by ``crack_pod.py --extra-matched --step-nulls`` and the crack responses written by
``bound_response.py`` for each window range, and reports

1. the statistics of every matched comparison without an inserted crack (dark fraction, darkening anomaly,
   largest dark region) and the leave-one-out test against the largest values of the other matched comparisons;
2. the probability of detection (a50, a90, a90/95) with the control thresholds and with the leave-one-out
   matched thresholds;
3. the integrated and peak equivalent-opening upper bounds of every matched comparison, with a 2-sigma margin
   and with the empirical margin (largest magnitude of the 81-slice far-field sums).

Usage:
    python matched_null.py --pairs <results_pod_v7>/pairs --summary <results_pod_v7>/pod_summary.json \
        --response w00=<results_bounds_w00>/response.json --response w01=<results_bounds_w01>/response.json \
        --response w02=<results_bounds>/response.json --out <output folder>
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import beta

CORE, ZONE, ZW = (200, 700), (420, 500), 81


def win(tag):
    return tag.split("_")[2]


def first_detected(hit, openings):
    ok = np.logical_and.accumulate(hit[::-1])[::-1]
    return float(openings[np.argmax(ok)]) if ok.any() else np.inf


def cp_lower(k, n, a=0.05):
    return 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)


def summarise(w, openings):
    w = np.sort(w); n = len(w)
    if n == 0:
        return dict(n=0)
    a9095 = next((o for o in openings if cp_lower((w <= o + 1e-9).sum(), n) >= 0.9), np.inf) if n >= 29 else np.nan
    return dict(n=n, detected_within_range=int(np.isfinite(w).sum()), a50=w[int(np.ceil(0.5 * n)) - 1],
                a90=w[int(np.ceil(0.9 * n)) - 1], a90_95=a9095)


def trials(pairs, thr_of, openings):
    rows = []
    for p in pairs:
        T = thr_of(p)
        for r in p["d"]["rows"]:
            s = np.asarray(r["stats"], float); hit = (s > T).any(1)
            rows.append(dict(reference=p["ref"], target=p["tgt"], surface=r["surface"], site=r["site"], shape=r["shape"],
                             baseline_exceeds=bool(hit[0]), wstar_um=first_detected(hit[1:], openings)))
    return pd.DataFrame(rows)


def pod_table(T, openings):
    out = []
    for (surf, shape), g in T.groupby(["surface", "shape"]):
        for plane, gg in [("all", g), ("hole", g[g.site == 446])]:
            s = summarise(gg[~gg.baseline_exceeds].wstar_um.values, openings)
            out.append(dict(surface=surf, shape=shape, planes=plane, excluded=int(gg.baseline_exceeds.sum()), **s))
    return pd.DataFrame(out)


def bounds(p, R):
    pr = p["d"]["profile"]; z = np.asarray(pr["z"]); n = np.asarray(pr["n"], float); s = np.asarray(pr["sumD"])
    v = n >= 100; m = np.where(v, s / np.maximum(n, 1), np.nan)
    core = v & (z >= CORE[0]) & (z <= CORE[1]); zone = v & (z >= ZONE[0]) & (z <= ZONE[1]); far = core & ~zone
    base = np.median(m[far]); sd_far = 1.4826 * np.median(np.abs(m[far] - base)); d = m - base
    i = np.nanargmin(np.where(zone, d, np.inf)); I = d[zone].sum()
    zf, df = z[far], d[far]
    sums10 = [df[(zf >= a) & (zf < a + ZW)].sum() for a in range(CORE[0], CORE[1] - ZW + 1, 10) if ((zf >= a) & (zf < a + ZW)).sum() == ZW]
    sI = np.std(sums10)
    null = np.array([d[(z >= a) & (z < a + ZW)].sum() for a in range(CORE[0], CORE[1] - ZW + 2)
                     if (far & (z >= a) & (z < a + ZW)).sum() == ZW])
    emp = np.abs(null).max()
    an = np.full(len(z), np.nan); an[v] = m[v] - median_filter(m[v], 51, mode="nearest")
    out = dict(reference=p["ref"], target=p["tgt"], window=win(p["tgt"]), I_zone=I, sigma_I=sI, I_over_sigma=I / sI,
               I_below_all_far_sums=bool(I < null.min()), n_far_sums=len(null), D_min=d[i], D_min_slice=int(z[i]), sd_far=sd_far)
    for key, r in R.items():
        out[f"int_2s_um|{key}"] = (max(-I, 0) + 2 * sI) / abs(r["integral_per_um"])
        out[f"int_emp_um|{key}"] = (max(-I, 0) + emp) / abs(r["integral_per_um"])
        out[f"peak_2s_um|{key}"] = (max(-d[i], 0) + 2 * sd_far) / abs(r["peak_per_um"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True); ap.add_argument("--summary", required=True)
    ap.add_argument("--response", action="append", default=[], help="window=path/to/response.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = json.load(open(a.summary)); openings = np.asarray(S["openings_um"])
    TG = S["thresholds_global"]; Tg = np.array([TG["dark_fraction"], TG["anomaly_SD"], TG["region_voxels"]])
    resp = {k: json.load(open(v))["responses"] for k, v in (x.split("=", 1) for x in a.response)}
    P = []
    for f in sorted(glob.glob(os.path.join(a.pairs, "step__*.json"))):
        d = json.load(open(f)); r0 = d["rows"][0]
        if win(r0["reference"]) == win(r0["target"]) and r0["reference"].split("_")[-1] == r0["target"].split("_")[-1]:
            if "null" not in d or "profile" not in d:
                raise SystemExit(f"{f}: run crack_pod.py with --step-nulls first")
            P.append(dict(ref=r0["reference"], tgt=r0["target"], d=d))
    X = np.array([[p["d"]["null"][k] for k in ("frac_max", "anom_max", "region_max")] for p in P])
    loo = [np.delete(X, i, 0).max(0) for i in range(len(P))]
    nulls = pd.DataFrame([dict(reference=p["ref"], target=p["tgt"], dark_fraction=x[0], anomaly_SD=x[1], region_voxels=x[2],
                               exceeds_control_thresholds=bool((x > Tg).any()), exceeds_loo_matched=bool((x > t).any()))
                          for p, x, t in zip(P, X, loo)])
    nulls.to_csv(os.path.join(a.out, "matched_nulls.csv"), index=False)
    key = {(p["ref"], p["tgt"]): t for p, t in zip(P, loo)}
    for lab, thr in [("control", lambda p: Tg), ("loo_matched", lambda p: key[(p["ref"], p["tgt"])])]:
        T = trials(P, thr, openings); T.to_csv(os.path.join(a.out, f"matched_trials_{lab}.csv"), index=False)
        pod_table(T, openings).to_csv(os.path.join(a.out, f"matched_pod_{lab}.csv"), index=False)
    if resp:
        B = pd.DataFrame([bounds(p, resp[win(p["tgt"])]) for p in P])
        B.to_csv(os.path.join(a.out, "matched_bounds.csv"), index=False)
    print(f"{len(P)} matched comparisons; exceed control thresholds: {int(nulls.exceeds_control_thresholds.sum())}; "
          f"leave-one-out exceedances: {int(nulls.exceeds_loo_matched.sum())}")


if __name__ == "__main__":
    main()
