#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
insitu_recon.py
Time-resolved short-scan reconstruction for continuous-loading in-situ X-ray CT
(TESCAN UniTOM HR, smooth 360-degree scans, Acquila 1.6 file layout).

Sub-commands
------------
  check      Report PyTorch / CUDA status (RTX 50-series needs a CUDA >= 12.8 build).
  timeline   Align projection time stamps with the load and temperature logs and
             detect, from the images themselves, the projection at which the
             specimen fractured.
  recon      Reconstruct sliding angular windows (short-scan FDK with Parker
             weights) from each scan; optionally the full 360-degree scan as well.

Every number this script uses for geometry is read from the scanner's own
files (data set settings.ini, *.acq.*.xml, recon/*.rec.*.xml, scan settings.txt).
Nothing about the specimen is hard-coded.

Typical use (Windows, Anaconda Prompt):
  python insitu_recon.py check
  python insitu_recon.py timeline
  python insitu_recon.py recon --scans 0006_0 0007_0
"""
import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

DEFAULT_DATA = r"data/insitu_scans"
DEFAULT_OUT = r"results"


# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)


def acquisition_utc_offset(scan_dir):
    """UTC offset (hours) of the acquisition computer, from the same scan start written
    twice by the scanner: 'Start = ... UTC' (Acquisition settings XRE.txt) and the
    local 'date: m/d/Y; time: h:m:s PM' after START (scan settings.txt)."""
    try:
        xre = Path(scan_dir, "Acquisition settings XRE.txt").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'Start\s*=\s*"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[\d.]*\s*UTC"', xre)
        ss = Path(scan_dir, "scan settings.txt").read_text(encoding="utf-8", errors="ignore")
        n = re.search(r"START\s*date:\s*([\d/]+);\s*time:\s*([\d:]+\s*[AP]M)", ss)
        if not (m and n):
            return None
        utc = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        loc = datetime.strptime(n.group(1) + " " + n.group(2).replace(" ", ""), "%m/%d/%Y %I:%M:%S%p")
        return round((loc - utc).total_seconds() / 900.0) * 0.25
    except Exception:
        return None


def tz_from_arg(hours, data_root=None):
    """Time zone used for folder-name times and for reporting.
    Default: the acquisition computer's zone, read from the scan files (the folder
    names were written there). Fallback: this computer's zone."""
    if hours is not None:
        return timezone(timedelta(hours=float(hours)))
    if data_root is not None:
        for d in sorted(Path(data_root).iterdir()):
            if d.is_dir() and re.fullmatch(r"\d{4}_\d+", d.name):
                off = acquisition_utc_offset(d)
                if off is not None:
                    log(f"acquisition time zone from {d.name}: UTC{off:+g} h")
                    return timezone(timedelta(hours=off))
    log("WARNING: acquisition time zone not found in scan files; using this computer's zone")
    return datetime.now().astimezone().tzinfo


def fmt_time(epoch, tz):
    return datetime.fromtimestamp(epoch, tz).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4]


def read_tif(path):
    import tifffile
    return tifffile.imread(str(path))


def read_paramset(path):
    """TESCAN ParameterSet XML -> {Name: Value}."""
    import xml.etree.ElementTree as ET
    out = {}
    for p in ET.parse(str(path)).getroot().iter("Parameter"):
        n, v = p.findtext("Name"), p.findtext("Value")
        if n is not None:
            out[n.strip()] = (v or "").strip()
    return out


def read_ini(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def read_colon_txt(path):
    """'Key : value ; speed : ...' lines -> {Key: value} (first field only)."""
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        first = line.split(";")[0]
        if ":" in first:
            k, v = first.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def first_glob(folder, pattern):
    hits = sorted(Path(folder).glob(pattern))
    return hits[0] if hits else None


# ----------------------------------------------------------------------------
# scan metadata
# ----------------------------------------------------------------------------
class Scan:
    """One CT scan folder such as 0007_0."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.name = self.dir.name
        ini = read_ini(self.dir / "data set settings.ini")
        acq_p = first_glob(self.dir, "*.acq.*.xml")
        rec_p = first_glob(self.dir / "recon", "*.rec.*.xml")
        acq = read_paramset(acq_p) if acq_p else {}
        rec = read_paramset(rec_p) if rec_p else {}
        sset = read_colon_txt(self.dir / "scan settings.txt")

        self.sdd = float(ini.get("source_detector_distance", acq.get("SourceDetectorDistance")))
        self.sod = float(ini.get("source_object_distance", acq.get("SourceObjectDistance")))
        self.du = float(ini.get("pixel_size", acq.get("DetectorPixelSize")))
        self.cv = float(ini.get("vertical_centre", acq.get("VerticalCenter")))
        self.hc = float(ini.get("horizontal_centre", acq.get("HorizontalCenter")))
        self.cor_acq = float(ini.get("rotation_axis_position", acq.get("RotationCenter")))
        # the vendor reconstruction refines the rotation centre; use it when present
        self.cor_rec = float(rec["RotationCenter"]) if "RotationCenter" in rec else None
        self.last_angle = float(ini.get("last_angle", acq.get("LastAngle", 360)))
        self.voxel = float(rec["VoxelSize"]) if "VoxelSize" in rec else self.du * self.sod / self.sdd
        voi = rec.get("VolumeOfInterest", "")
        if voi.count(";") == 5:
            x0, x1, y0, y1, z0, z1 = [int(float(v)) for v in voi.split(";")]
        else:
            x0, x1, y0, y1, z0, z1 = 0, int(acq.get("ProjectionWidth", 698)), 0, int(acq.get("ProjectionWidth", 698)), 0, int(acq.get("ProjectionHeight", 959)) - 1
        self.voi = (x0, x1, y0, y1, z0, z1)
        self.pi_x = float(sset.get("PI_X", 0.0))
        self.pi_y = float(sset.get("PI_Y", 0.0))

        self.proj = {}
        for p in self.dir.glob("scan_*.tif"):
            m = re.search(r"scan_(\d+)\.tif$", p.name)
            if m:
                self.proj[int(m.group(1))] = p
        self.n = int(acq.get("NumberOfProjections", 0)) or (max(self.proj) + 1 if self.proj else 0)
        self.flats = sorted(self.dir.glob("io*.tif"))
        self.darks = sorted(self.dir.glob("di*.tif"))
        self.vendor_slices = self.dir / "recon"

    def angle_step_deg(self):
        return self.last_angle / self.n

    def flat_dark(self):
        if not self.flats or not self.darks:
            raise RuntimeError(f"{self.name}: flat (io*.tif) or dark (di*.tif) image missing")
        flat = np.mean([read_tif(p).astype(np.float32) for p in self.flats], axis=0)
        dark = np.mean([read_tif(p).astype(np.float32) for p in self.darks], axis=0)
        return flat, dark

    def projection_mtimes(self):
        idx = np.array(sorted(self.proj))
        mt = np.array([os.path.getmtime(self.proj[i]) for i in idx])
        return idx, mt

    def time_model(self):
        """Linear fit time = a + b*index to the projection file times."""
        idx, mt = self.projection_mtimes()
        keep = np.ones(idx.size, bool)
        # robust: start from the median slope, then iteratively drop files whose
        # time is > 5 s off the line (e.g. files copied or touched later)
        b = float(np.median(np.diff(mt) / np.diff(idx))) if idx.size > 1 else 0.4
        a = float(np.median(mt - b * idx))
        for _ in range(5):
            keep = np.abs(mt - (a + b * idx)) < 5.0
            if keep.sum() < 10:
                raise RuntimeError(f"{self.name}: projection file times are not consistent with a scan")
            A = np.vstack([np.ones(keep.sum()), idx[keep].astype(float)]).T
            (a, b), *_ = np.linalg.lstsq(A, mt[keep], rcond=None)
        resid = mt[keep] - (a + b * idx[keep])
        n_out = int((~keep).sum())
        if n_out:
            log(f"{self.name}: {n_out} projection file(s) ignored for timing (modification time off the scan line)")
        return dict(a=float(a), b=float(b), rms=float(np.sqrt(np.mean(resid ** 2))),
                    maxabs=float(np.max(np.abs(resid))), n_files=int(idx.size), n_outliers=n_out)


def list_scans(data_root, names=None):
    root = Path(data_root)
    found = sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"\d{4}_\d+", p.name))
    if names:
        found = [p for p in found if p.name in names]
        missing = set(names) - {p.name for p in found}
        if missing:
            raise SystemExit(f"scan folder(s) not found: {sorted(missing)}")
    return [Scan(p) for p in found]


# ----------------------------------------------------------------------------
# load / temperature logs
# ----------------------------------------------------------------------------
def _folder_time(path, tz):
    """Start time from a folder name such as test20260822_164100 or 20260822_153157."""
    for part in reversed(Path(path).parts):
        m = re.search(r"(\d{8})_(\d{6})", part)
        if m:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=tz)
            return dt.timestamp(), part
    return None, None


def find_logs(data_root):
    import pandas as pd
    load_csv = temp_csv = None
    for p in sorted(Path(data_root).rglob("*.csv")):
        try:
            head = pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns
        except Exception:
            continue
        cols = [c.strip() for c in head]
        if "Load" in cols and load_csv is None:
            load_csv = p
        if "Temperature" in cols and temp_csv is None:
            temp_csv = p
    return load_csv, temp_csv


def read_log(path, tz, t0_override=None):
    """Returns DataFrame with absolute epoch column 'epoch'. Row 2 of the file holds units."""
    import pandas as pd
    df = pd.read_csv(path, encoding="utf-8-sig", skiprows=[1])
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["Time"])
    if t0_override is not None:
        t0, how = t0_override, "user-supplied --load-t0"
    else:
        t0, folder = _folder_time(path.parent, tz)
        how = f"folder name '{folder}'"
        if t0 is None:
            t0 = os.path.getmtime(path) - float(df["Time"].iloc[-1])
            how = "file modification time minus last 'Time' value"
    df["epoch"] = t0 + df["Time"].astype(float)
    alt_t0 = os.path.getmtime(path) - float(df["Time"].iloc[-1])
    return df, dict(file=str(path), t0=t0, t0_source=how, t0_alternative_from_mtime=alt_t0)


def load_fracture(df):
    i_max = int(df["Load"].values.argmax())
    lmax = float(df["Load"].values[i_max])
    after = np.where(df["Load"].values[i_max:] < 0.5 * lmax)[0]
    if after.size == 0:
        return None
    j = i_max + int(after[0])
    return dict(peak_load_N=lmax, peak_time_s=float(df["Time"].iloc[i_max]),
                peak_epoch=float(df["epoch"].iloc[i_max]),
                drop_time_s=float(df["Time"].iloc[j]), drop_epoch=float(df["epoch"].iloc[j]),
                load_after_drop_N=float(df["Load"].iloc[j]))


# ----------------------------------------------------------------------------
# image-based change (fracture) detection
# ----------------------------------------------------------------------------
def change_scores(prev, cur, step=1):
    """For each projection index present in both scans, compare same-angle
    projections. Score = maximum over detector rows of the row-averaged
    |log I_cur - log I_prev| (5-row running mean)."""
    common = sorted(set(prev.proj) & set(cur.proj))[::step]
    k = np.ones(5) / 5.0
    idx, sc, rows = [], [], []
    for n, i in enumerate(common):
        a = np.log(np.clip(read_tif(cur.proj[i]).astype(np.float32), 1, None))
        b = np.log(np.clip(read_tif(prev.proj[i]).astype(np.float32), 1, None))
        prof = np.convolve(np.abs(a - b).mean(axis=1), k, mode="same")
        idx.append(i); sc.append(float(prof.max())); rows.append(int(prof.argmax()))
        if n % 200 == 0:
            log(f"  {cur.name} vs {prev.name}: projection {i}")
    return np.array(idx), np.array(sc), np.array(rows)


def detect_event(idx, sc, min_ratio=3.0, min_run=3, min_quiet=10):
    """First abrupt low->high step in the change score.
    Baseline = 10th percentile, plateau = 99th percentile. A step is accepted only
    if plateau >= min_ratio * baseline; the threshold is half-way between them,
    so gradual deformation under increasing load does not trigger it."""
    if idx.size < min_quiet + min_run:
        return None, None
    base = float(np.percentile(sc, 10))
    top = float(np.percentile(sc, 99))
    thr = base + 0.5 * (top - base)
    if top < min_ratio * base:
        return None, dict(threshold=thr, baseline=base, plateau=top, note="no abrupt step")
    high = sc > thr
    quiet = 0
    for n in range(idx.size):
        if not high[n]:
            quiet += 1
            continue
        if quiet >= min_quiet and n + min_run <= idx.size and high[n:n + min_run].all():
            return int(idx[n]), dict(threshold=thr, baseline=base, plateau=top,
                                     last_quiet_index=int(idx[n - 1]))
        quiet = 0
    return None, dict(threshold=thr, baseline=base, plateau=top,
                      changed_from_start=bool(high[:min_run].all()))


# ----------------------------------------------------------------------------
# sub-command: check
# ----------------------------------------------------------------------------
def cmd_check(args):
    print("python :", sys.version.split()[0], "@", sys.executable)
    for mod in ("numpy", "scipy", "pandas", "tifffile", "matplotlib", "PIL"):
        try:
            m = __import__(mod)
            print(f"{mod:10s}: {m.__version__}")
        except Exception as e:
            print(f"{mod:10s}: MISSING ({e})")
    try:
        import torch
    except Exception as e:
        print("torch     : MISSING", e)
        return
    print("torch     :", torch.__version__, "| built with CUDA:", torch.version.cuda)
    ok = torch.cuda.is_available()
    print("cuda available:", ok)
    if ok:
        print("device    :", torch.cuda.get_device_name(0),
              "| capability:", torch.cuda.get_device_capability(0))
        print("arch list :", torch.cuda.get_arch_list())
        try:
            x = torch.randn(256, 256, device="cuda")
            torch.cuda.synchronize(); float((x @ x).sum())
            print("CUDA test : OK")
        except Exception as e:
            print("CUDA test : FAILED ->", e)
    else:
        print("\nNo usable GPU. If torch.version.cuda is None this is a CPU-only build.\n"
              "The script still runs on CPU (slower). For the RTX 50 series install a\n"
              "CUDA 12.8+ build, e.g.  pip install torch --index-url https://download.pytorch.org/whl/cu130")


# ----------------------------------------------------------------------------
# sub-command: timeline
# ----------------------------------------------------------------------------
def cmd_timeline(args):
    import pandas as pd
    tz = tz_from_arg(args.tz, args.data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    scans = list_scans(args.data, args.scans)
    load_csv, temp_csv = find_logs(args.data)
    log(f"load log: {load_csv}\ntemperature log: {temp_csv}")
    lt0 = None
    if args.load_t0:
        lt0 = datetime.strptime(args.load_t0, "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz).timestamp()
    L, Linfo = read_log(load_csv, tz, lt0) if load_csv else (None, None)
    T, Tinfo = read_log(temp_csv, tz) if temp_csv else (None, None)

    def interp(df, col, ep):
        if df is None or col not in df:
            return np.full(np.shape(ep), np.nan)
        return np.interp(ep, df["epoch"].values, df[col].values, left=np.nan, right=np.nan)

    models, detect = {}, {}
    for sc_ in scans:
        models[sc_.name] = sc_.time_model()

    # 1) image-based change detection (independent of every clock)
    cache = {}
    cache_p = out / "change_scores.npz"
    if cache_p.exists() and not args.recompute_scores:
        z = np.load(cache_p)
        cache = {k: z[k] for k in z.files}
        log(f"re-using image change scores from {cache_p.name} (use --recompute-scores to redo)")
    if not args.skip_detect:
        for prev, cur in zip(scans[:-1], scans[1:]):
            if cur.name in cache:
                i, sc = cache[cur.name][0].astype(int), cache[cur.name][1]
                r = np.zeros_like(i)
            else:
                log(f"change detection {cur.name} vs {prev.name} (step {args.detect_step}) ...")
                i, sc, r = change_scores(prev, cur, args.detect_step)
            ev, info = detect_event(i, sc)
            d = dict(index=ev, info=info, indices=i.tolist(), scores=sc.tolist(), rows=r.tolist())
            if ev is not None:
                tm = models[cur.name]
                # event time = midpoint between last unchanged and first changed projection
                d["event_epoch"] = tm["a"] + tm["b"] * 0.5 * (ev + info["last_quiet_index"])
                d["event_uncertainty_s"] = round(0.5 * tm["b"] * (ev - info["last_quiet_index"]), 2)
                d["time"] = fmt_time(d["event_epoch"], tz)
                log(f"  -> change between projection {info['last_quiet_index']} and {ev} ({d['time']})")
            detect[cur.name] = d

    # 2) load-based fracture; pick the image event that matches it; sync the load clock
    lf = load_fracture(L) if L is not None else None
    events = {k: d for k, d in detect.items() if d.get("index") is not None}
    fracture_scan = None
    if lf and events:
        best = min(events, key=lambda k: abs(events[k]["event_epoch"] - lf["drop_epoch"]))
        delta = events[best]["event_epoch"] - lf["drop_epoch"]
        if abs(delta) <= args.sync_window:
            fracture_scan = best
            if not args.no_sync:
                L["epoch"] = L["epoch"] + delta
                Linfo["t0_before_sync"] = Linfo["t0"]
                Linfo["t0"] = Linfo["t0"] + delta
                Linfo["sync_offset_s"] = round(delta, 3)
                Linfo["sync_method"] = ("load-log clock shifted so that the load drop coincides with the "
                                        "image-detected fracture (uncertainty = event_uncertainty_s)")
                log(f"load-log clock shifted by {delta:+.2f} s to match the image-detected fracture in {best}")
                lf = load_fracture(L)
        else:
            log(f"WARNING: nearest image event ({best}) is {delta:+.1f} s from the load drop "
                f"(> {args.sync_window} s); no fracture assigned, clocks not synchronised")
    elif events:
        fracture_scan = list(events)[-1]
        log(f"WARNING: no load log / no load drop; last image event ({fracture_scan}) treated as fracture")
    if lf:
        lf["peak_time"] = fmt_time(lf["peak_epoch"], tz); lf["drop_time"] = fmt_time(lf["drop_epoch"], tz)
        log(f"load log: peak {lf['peak_load_N']:.1f} N at {lf['peak_time']}, drop below 50% at {lf['drop_time']}")
        for d in events.values():
            d["seconds_after_load_drop"] = round(d["event_epoch"] - lf["drop_epoch"], 2)
    for k, d in events.items():
        d["is_fracture"] = (k == fracture_scan)
        if k != fracture_scan:
            log(f"note: image change event in {k} at projection {d['index']} is NOT the final fracture; "
                f"windows for {k} are planned over the whole scan (see timeline.json)")

    # 3) per-projection table and per-scan summary
    rows, summ = [], []
    for s in scans:
        tm = models[s.name]
        idx = np.arange(s.n)
        ep = tm["a"] + tm["b"] * idx
        load = interp(L, "Load", ep); pos = interp(L, "Position", ep); tmp = interp(T, "Temperature", ep)
        for i in idx:
            rows.append(dict(scan=s.name, index=int(i), angle_deg=float(i * s.angle_step_deg()),
                             time=fmt_time(ep[i], tz), load_N=load[i], position_mm=pos[i], temperature_C=tmp[i]))
        summ.append(dict(scan=s.name, n_proj=s.n, start=fmt_time(ep[0], tz), end=fmt_time(ep[-1], tz),
                         s_per_projection=round(tm["b"], 4), timestamp_fit_rms_s=round(tm["rms"], 3),
                         load_start_N=round(float(load[0]), 1), load_end_N=round(float(load[-1]), 1),
                         load_min_N=round(float(np.nanmin(load)), 1), load_max_N=round(float(np.nanmax(load)), 1),
                         crosshead_change_um=round(float((pos[-1] - pos[0]) * 1000), 2),
                         temp_mean_C=round(float(np.nanmean(tmp)), 2)))
        log(f"{s.name}: {summ[-1]['start']} -> {summ[-1]['end']}, load {summ[-1]['load_start_N']} -> {summ[-1]['load_end_N']} N")

    pd.DataFrame(rows).to_csv(out / "timeline_projections.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "timeline_scans.csv", index=False, encoding="utf-8-sig")
    meta = dict(created=datetime.now().isoformat(timespec="seconds"), data=str(args.data),
                timezone=str(tz), load_log=Linfo, temperature_log=Tinfo, load_fracture=lf,
                time_models=models,
                fracture_index=({fracture_scan: detect[fracture_scan]["index"]} if fracture_scan else {}),
                other_change_events={k: v["index"] for k, v in detect.items()
                                     if v.get("index") is not None and k != fracture_scan},
                detection={k: {kk: vv for kk, vv in v.items() if kk not in ("indices", "scores", "rows")}
                           for k, v in detect.items()},
                notes=["Projection times = linear fit to file modification times.",
                       "Load-log clock: initial origin from load_log.t0_source; if sync_offset_s is present the "
                       "load clock was shifted to make the load drop coincide with the image-detected fracture.",
                       "Image-based detection is independent of both clocks."])
    (out / "timeline.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(out / "change_scores.npz", **{k: np.array([v["indices"], v["scores"]]) for k, v in detect.items()})
    _plot_timeline(out, L, summ, models, detect, lf, tz)
    log(f"written: {out / 'timeline.json'}")


def _plot_timeline(out, L, summ, models, detect, lf, tz):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw=dict(height_ratios=[2, 1]))
    if L is not None:
        t0 = L["epoch"].values[0]
        ax[0].plot((L["epoch"].values - t0) / 60, L["Load"].values, lw=0.6, color="0.2")
        for k, (name, tm) in enumerate(models.items()):
            n = next(s["n_proj"] for s in summ if s["scan"] == name)
            a, b = (tm["a"] - t0) / 60, (tm["a"] + tm["b"] * (n - 1) - t0) / 60
            ax[0].axvspan(a, b, color=("C0" if k % 2 else "C1"), alpha=0.15)
            ax[0].text((a + b) / 2, ax[0].get_ylim()[1] * 0.95, name[:4], ha="center", va="top", fontsize=7)
            if name in detect and detect[name].get("index") is not None:
                te = (tm["a"] + tm["b"] * detect[name]["index"] - t0) / 60
                ax[0].axvline(te, color="r", lw=1, ls="--")
        if lf:
            ax[0].axvline((lf["drop_epoch"] - t0) / 60, color="k", lw=0.8, ls=":")
        ax[0].set_xlabel("time since load-log start (min)"); ax[0].set_ylabel("load (N)")
        ax[0].set_title("Load history and CT scan windows (shaded); red dashed: image-detected change; dotted: load drop")
    for name, d in detect.items():
        ax[1].plot(d["indices"], d["scores"], lw=0.7, label=name)
    ax[1].set_xlabel("projection index"); ax[1].set_ylabel("change score"); ax[1].legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(out / "timeline.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# reconstruction core
# ----------------------------------------------------------------------------
def parker_weights(beta_rel, gamma, delta):
    """Parker (1982) short-scan weights. beta_rel in [0, pi+2*delta], gamma = fan angle."""
    B = beta_rel[:, None]
    G = np.clip(gamma[None, :], -delta + 1e-9, delta - 1e-9)
    w = np.ones((beta_rel.size, gamma.size))
    m1 = B < 2 * (delta - G)
    w = np.where(m1, np.sin(np.pi / 4 * B / (delta - G)) ** 2, w)
    m3 = B > np.pi - 2 * G
    w = np.where(m3, np.sin(np.pi / 4 * (np.pi + 2 * delta - B) / (delta + G)) ** 2, w)
    w = np.where(B > np.pi + 2 * delta, 0.0, w)
    return w.astype(np.float32)


def min_short_scan(scan, cor):
    """Smallest number of projections covering 180 deg + full fan."""
    u_max = max(cor, (int(scan.voi[1]) - 1) - cor) * scan.du
    half_fan = math.degrees(math.atan(u_max / scan.sdd))
    span = 180.0 + 2 * half_fan
    return int(math.ceil(span / scan.angle_step_deg())) + 1, half_fan


def ring_profile(scan, idx, flat, dark, ring_width=15):
    """Detector column offsets (ring-artefact source) estimated from projections
    spread over the whole usable part of the scan: mean -log image minus its
    median-filtered version along detector columns."""
    from scipy.ndimage import median_filter
    den = np.clip(flat - dark, 1.0, None)
    acc = np.zeros(flat.shape, np.float64)
    for i in idx:
        acc += -np.log(np.clip((read_tif(scan.proj[i]).astype(np.float32) - dark) / den, 1e-4, None))
    m = (acc / len(idx)).astype(np.float32)
    return m - median_filter(m, size=(1, ring_width), mode="nearest")


def load_window(scan, idx, rows, flat, dark, ring_prof=None):
    """-log(normalised intensity) for the given projections and detector rows."""
    r0, r1 = rows
    f = flat[r0:r1]; dk = dark[r0:r1]
    den = np.clip(f - dk, 1.0, None)
    P = np.empty((len(idx), r1 - r0, flat.shape[1]), np.float32)
    for k, i in enumerate(idx):
        raw = read_tif(scan.proj[i])[r0:r1].astype(np.float32)
        P[k] = -np.log(np.clip((raw - dk) / den, 1e-4, None))
    if ring_prof is not None:
        P -= ring_prof[r0:r1][None]
    return P


def ramp_filter(P, du_iso, pad, torch, device):
    """Shepp-Logan ramp filter along detector rows, with smooth edge extension
    to reduce truncation artefacts from the furnace walls outside the field of view."""
    nb, nr, nc = P.shape
    n = 1 << int(math.ceil(math.log2(nc + 2 * pad)))
    f = np.fft.rfftfreq(n, d=du_iso)
    H = torch.tensor(np.abs(f) * np.sinc(f * du_iso), dtype=torch.float32, device=device)
    taper = torch.tensor(np.cos(np.linspace(0, np.pi / 2, pad)) ** 2, dtype=torch.float32, device=device)
    out = torch.empty((nb, nr, nc), dtype=torch.float32, device=device)
    for b0 in range(0, nb, 32):
        x = torch.as_tensor(P[b0:b0 + 32], device=device)
        left = x[..., :1] * taper.flip(0)
        right = x[..., -1:] * taper
        xp = torch.cat([left, x, right], dim=-1)
        xp = torch.nn.functional.pad(xp, (0, n - xp.shape[-1]))
        y = torch.fft.irfft(torch.fft.rfft(xp, dim=-1) * H, n=n, dim=-1)
        out[b0:b0 + 32] = y[..., pad:pad + nc]
    return out


class Geometry:
    def __init__(self, scan, cor, rot_sign=-1, parker_sign=+1, shift_px=(0.0, 0.0)):
        self.s = scan
        self.cor = cor
        self.rot = rot_sign
        self.psign = parker_sign
        self.vox = scan.voxel
        self.N = scan.voi[1] - scan.voi[0]
        # optional in-plane shift of the output grid (rows, cols in voxels); the
        # rotation axis is at the grid centre when both are zero
        self.shift_px = (float(shift_px[0]), float(shift_px[1]))
        self.kz = scan.voxel * scan.sdd / (scan.sod * scan.du)

    def xy(self, crop):
        r0, r1, c0, c1 = crop
        c = np.arange(c0, c1); r = np.arange(r0, r1)
        X = (c[None, :] - (self.N - 1) / 2 + self.shift_px[1]) * self.vox
        Y = -(r[:, None] - (self.N - 1) / 2 + self.shift_px[0]) * self.vox
        return np.broadcast_to(X, (r.size, c.size)).copy(), np.broadcast_to(Y, (r.size, c.size)).copy()

    def rows_needed(self, z0, z1, crop, nrows):
        X, Y = self.xy(crop)
        R = float(np.sqrt(X ** 2 + Y ** 2).max())
        Ms = [self.s.sod / (self.s.sod + R), self.s.sod / (self.s.sod - R)]
        vals = [self.s.cv + (z - self.s.cv) * self.kz * M for z in (z0, z1) for M in Ms]
        return max(0, int(math.floor(min(vals))) - 2), min(nrows, int(math.ceil(max(vals))) + 3)


def reconstruct(scan, idx, geo, z_list, crop, flat, dark, device, args, full_scan=False, ring_prof=None):
    """FDK reconstruction of the slices z_list (vendor slice numbering) inside crop."""
    import torch
    nrows = flat.shape[0]
    r0, r1 = geo.rows_needed(min(z_list), max(z_list), crop, nrows)
    t = time.time()
    P = load_window(scan, idx, (r0, r1), flat, dark, ring_prof)
    log(f"    loaded {len(idx)} projections, rows {r0}-{r1} ({time.time() - t:.1f} s)")
    nb, nr, nc = P.shape
    beta = np.asarray(idx, float) * math.radians(scan.angle_step_deg())
    u = (np.arange(nc) - geo.cor) * scan.du
    v = (np.arange(r0, r1) - scan.cv) * scan.du
    cosw = (scan.sdd / np.sqrt(scan.sdd ** 2 + u[None, :] ** 2 + v[:, None] ** 2)).astype(np.float32)
    P *= cosw[None]
    if full_scan:
        wts = np.full(nb, 0.5 * math.radians(scan.angle_step_deg()) * (idx[1] - idx[0]))
    else:
        brel = beta - beta[0]
        delta = (brel[-1] - math.pi) / 2
        if delta <= 0:
            raise RuntimeError("angular range shorter than 180 degrees")
        gamma = geo.psign * np.arctan(u / scan.sdd)
        P *= parker_weights(brel, gamma, delta)[:, None, :]
        wts = np.gradient(beta)
    du_iso = scan.du * scan.sod / scan.sdd
    F = ramp_filter(P, du_iso, args.pad, torch, device)
    del P

    X, Y = geo.xy(crop)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    Yt = torch.tensor(Y, dtype=torch.float32, device=device)
    H, W = X.shape
    z_all = np.asarray(z_list, float)
    vol = np.empty((len(z_list), H, W), np.float32)
    beta_t = torch.tensor(geo.rot * beta, dtype=torch.float32, device=device)
    w_t = torch.tensor(wts, dtype=torch.float32, device=device)
    Fi = F[:, None]  # (nb,1,nr,nc)
    t = time.time()
    for z0 in range(0, len(z_list), args.zchunk):
        zz = torch.tensor(z_all[z0:z0 + args.zchunk], dtype=torch.float32, device=device)
        Zc = zz.numel()
        acc = torch.zeros((Zc, H, W), dtype=torch.float32, device=device)
        for b0 in range(0, nb, args.batch):
            c = torch.cos(beta_t[b0:b0 + args.batch])[:, None, None]
            s = torch.sin(beta_t[b0:b0 + args.batch])[:, None, None]
            B = c.shape[0]
            tt = Xt[None] * c + Yt[None] * s
            ss = -Xt[None] * s + Yt[None] * c
            M = scan.sod / (scan.sod + ss)                                   # (B,H,W)
            col = geo.cor + tt * M * (scan.sdd / scan.sod) / scan.du
            row = scan.cv - r0 + (zz[None, :, None, None] - scan.cv) * geo.kz * M[:, None]  # (B,Zc,H,W)
            gx = (2 * col / (nc - 1) - 1)[:, None].expand(B, Zc, H, W)
            gy = 2 * row / (nr - 1) - 1
            grid = torch.stack([gx, gy], dim=-1).reshape(B, Zc * H, W, 2)
            smp = torch.nn.functional.grid_sample(Fi[b0:b0 + B], grid, mode="bilinear",
                                                  padding_mode="zeros", align_corners=True)
            acc += (smp.view(B, Zc, H, W) * (M * M * w_t[b0:b0 + B, None, None])[:, None]).sum(0)
        vol[z0:z0 + Zc] = acc.cpu().numpy()
        if (z0 // args.zchunk) % 10 == 0:
            log(f"    slices {z_list[z0]}-{z_list[min(z0 + Zc, len(z_list)) - 1]} done ({time.time() - t:.1f} s)")
    del F, Fi
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return vol


def otsu(x):
    h, e = np.histogram(x, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def plan_windows(scan, L, usable, stride, full):
    win = []
    if full and usable >= scan.n:
        win.append(("full", 0, scan.n))
    if usable >= L:
        starts = list(range(0, usable - L + 1, stride))
        if starts[-1] != usable - L:
            starts.append(usable - L)
        for k, st in enumerate(starts):
            win.append((f"w{k:02d}", st, st + L))
    return win


def subpixel_shift(a, b):
    """Translation of b relative to a by phase correlation (parabolic sub-pixel)."""
    a = (a - a.mean()) / (a.std() + 1e-12); b = (b - b.mean()) / (b.std() + 1e-12)
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b)); F /= np.abs(F) + 1e-9
    Rr = np.abs(np.fft.ifft2(F)); i = np.unravel_index(Rr.argmax(), Rr.shape)
    out = []
    for ax in (0, 1):
        im = list(i); ip = list(i)
        im[ax] = (i[ax] - 1) % Rr.shape[ax]; ip[ax] = (i[ax] + 1) % Rr.shape[ax]
        c0, cm, cp = Rr[i], Rr[tuple(im)], Rr[tuple(ip)]
        k = i[ax] if i[ax] < Rr.shape[ax] // 2 else i[ax] - Rr.shape[ax]
        den = cm - 2 * c0 + cp
        out.append(float(k + (0.5 * (cm - cp) / den if den != 0 else 0.0)))
    k0, k1 = int(round(out[0])), int(round(out[1]))
    e = 20
    corr = float(np.corrcoef(np.roll(a, (-k0, -k1), (0, 1))[e:-e, e:-e].ravel(), b[e:-e, e:-e].ravel())[0, 1])
    return [round(out[0], 2), round(out[1], 2)], round(corr, 4)


def vendor_compare(scan, vol, z_list, crop, zs):
    """Agreement with the scanner's own full-scan reconstruction of the same scan."""
    res = []
    for z in (zs or [z_list[len(z_list) // 2]]):
        f = scan.vendor_slices / f"scan_{z:06d}.tif"
        if z_list[0] <= z <= z_list[-1] and f.exists():
            ven = read_tif(f).astype(np.float32)[crop[0]:crop[1], crop[2]:crop[3]]
            sh, cc = subpixel_shift(vol[z - z_list[0]], ven)
            res.append(dict(z=z, shift_px=sh, correlation=cc))
    return res


def to_png(img, path, lo=None, hi=None):
    from PIL import Image
    if lo is None:
        lo, hi = np.percentile(img, [0.5, 99.8])
    a = np.clip((img - lo) / max(hi - lo, 1e-12), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(path)


# ----------------------------------------------------------------------------
# sub-command: recon
# ----------------------------------------------------------------------------
def cmd_recon(args):
    import torch
    import tifffile
    tz = tz_from_arg(args.tz, args.data)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                               "  -- CPU mode is slow; see 'python insitu_recon.py check'"))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tl_path = out / "timeline.json"
    tl = json.loads(tl_path.read_text(encoding="utf-8")) if tl_path.exists() else {}
    if not tl:
        log("timeline.json not found: run 'timeline' first, otherwise no fracture-aware window planning")
    frac = tl.get("fracture_index", {})
    models = tl.get("time_models", {})
    lt = tl.get("load_log") or {}

    Ldf = None
    if lt.get("file") and Path(lt["file"]).exists():
        Ldf, _ = read_log(Path(lt["file"]), tz, lt.get("t0"))
    elif lt.get("file"):
        log(f"load log not found ({lt['file']}): window loads not added")

    run_cfg_p = out / "recon_config.json"
    run_cfg = json.loads(run_cfg_p.read_text(encoding="utf-8")) if run_cfg_p.exists() else {}
    crop = tuple(args.crop) if args.crop else (tuple(run_cfg["crop"]) if "crop" in run_cfg else None)

    for scan in list_scans(args.data, args.scans):
        cor = args.cor if args.cor is not None else (scan.cor_rec if scan.cor_rec is not None else scan.cor_acq)
        geo = Geometry(scan, cor, args.rot_sign, args.parker_sign, args.shift_px)
        L, half_fan = min_short_scan(scan, cor)
        if args.window_proj:
            L = max(L, args.window_proj)
        fi = frac.get(scan.name)
        usable = (fi - args.margin) if fi is not None else scan.n
        if args.windows:
            wins = []
            for k, w in enumerate(args.windows):
                a, b = [int(v) for v in w.split(":")]
                wins.append((f"m{k:02d}", a, b))
        else:
            wins = plan_windows(scan, L, usable, args.stride, args.full)
        log(f"{scan.name}: COR {cor:.3f}, half-fan {half_fan:.2f} deg, min short-scan {L} proj "
            f"({L * scan.angle_step_deg():.1f} deg), fracture index {fi}, usable 0..{usable - 1}, windows {[(w[0], w[1], w[2]) for w in wins]}")
        if not wins:
            log(f"{scan.name}: no window fits before the fracture; skipped")
            continue
        if args.skip_existing:
            todo = [w for w in wins
                    if not ((out / f"{scan.name}_{w[0]}_p{w[1]:04d}-{w[2] - 1:04d}.tif").exists()
                            and (out / f"{scan.name}_{w[0]}_p{w[1]:04d}-{w[2] - 1:04d}.json").exists())]
            if len(todo) < len(wins):
                log(f"{scan.name}: {len(wins) - len(todo)} window(s) already reconstructed, skipped")
            wins = todo
            if not wins:
                continue
        flat, dark = scan.flat_dark()
        ring_prof = None
        if getattr(args, "ring_from", None):
            if getattr(args, "_ring_cache", None) is None:
                rs = next(s_ for s_ in list_scans(args.data, [args.ring_from]))
                rf, rd = rs.flat_dark()
                rfi = frac.get(rs.name)
                rus = (rfi - args.margin) if rfi is not None else rs.n
                rix = [i for i in range(0, rus, 4) if i in rs.proj]
                args._ring_cache = ring_profile(rs, rix, rf, rd, args.ring_width)
                log(f"common ring profile from scan {rs.name} ({len(rix)} projections), used for every scan")
            ring_prof = args._ring_cache
        elif not args.no_ring:
            ridx = [i for i in range(0, usable, 4) if i in scan.proj]
            t = time.time()
            ring_prof = ring_profile(scan, ridx, flat, dark, args.ring_width)
            log(f"{scan.name}: ring profile from {len(ridx)} projections (0..{usable - 1}, every 4th), {time.time() - t:.1f} s")
        z0v, z1v = scan.voi[4], scan.voi[5]
        z_range = (args.z[0], args.z[1]) if args.z else (z0v, z1v)
        z_list = list(range(z_range[0], z_range[1] + 1))

        complete = [w for w in wins if all(i in scan.proj for i in range(w[1], w[2], max(1, args.step)))]
        if not complete:
            log(f"{scan.name}: projection files missing for every planned window; skipped")
            continue
        if crop is None:
            zc = int(np.median(z_list))
            idx = [i for i in range(complete[0][1], complete[0][2], max(1, args.step))]
            full_crop = (0, geo.N, 0, geo.N)
            sl = reconstruct(scan, idx, geo, [zc], full_crop, flat, dark, device, args,
                             full_scan=(complete[0][0] == "full"), ring_prof=ring_prof)[0]
            yy, xx = np.mgrid[:geo.N, :geo.N]
            inside = (yy - geo.N / 2) ** 2 + (xx - geo.N / 2) ** 2 < (0.42 * geo.N) ** 2
            m = (sl > otsu(sl[inside])) & inside
            ys, xs = np.where(m)
            mg = args.crop_margin
            crop = (max(0, ys.min() - mg), min(geo.N, ys.max() + mg + 1),
                    max(0, xs.min() - mg), min(geo.N, xs.max() + mg + 1))
            crop = tuple(int(v) for v in crop)
            log(f"auto crop (rows r0,r1, cols c0,c1) = {crop}; reused for all windows")
            to_png(sl, out / f"autocrop_{scan.name}_z{zc}.png")
        run_cfg["crop"] = list(crop)
        run_cfg_p.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

        for (wname, a, b) in wins:
            idx = list(range(a, b, max(1, args.step)))
            missing = [i for i in idx if i not in scan.proj]
            if missing:
                log(f"  {wname}: {len(missing)} projection files missing (e.g. {missing[:3]}); skipped")
                continue
            tag = f"{scan.name}_{wname}_p{a:04d}-{b - 1:04d}"
            log(f"  {tag}: {len(idx)} projections, {len(idx) * scan.angle_step_deg() * max(1, args.step):.1f} deg")
            t = time.time()
            vol = reconstruct(scan, idx, geo, z_list, crop, flat, dark, device, args,
                              full_scan=(wname == "full"), ring_prof=ring_prof)
            log(f"  {tag}: reconstructed in {time.time() - t:.1f} s")

            info = dict(scan=scan.name, window=wname, first_projection=a, last_projection=b - 1,
                        n_projections_used=len(idx), step=args.step,
                        angular_range_deg=round((b - a) * scan.angle_step_deg(), 2),
                        mode="full-scan FDK" if wname == "full" else "short-scan FDK (Parker)",
                        rotation_centre_px=cor, rot_sign=args.rot_sign, parker_sign=args.parker_sign,
                        grid_shift_px=list(geo.shift_px), voxel_mm=scan.voxel,
                        slices=[z_list[0], z_list[-1]], crop_rows_cols=list(crop),
                        ring_correction=(f"common column offsets from scan {args.ring_from}" if getattr(args, "ring_from", None)
                                         else "column offsets from every 4th projection of the usable scan"
                                         if not args.no_ring else "off"), truncation_pad_px=args.pad,
                        mu_units="1/mm (linear attenuation, uncalibrated polychromatic)")
            tm = models.get(scan.name)
            if tm:
                e0, e1 = tm["a"] + tm["b"] * a, tm["a"] + tm["b"] * (b - 1)
                info.update(time_start=fmt_time(e0, tz), time_end=fmt_time(e1, tz),
                            time_mid=fmt_time((e0 + e1) / 2, tz), duration_s=round(e1 - e0, 1))
                if Ldf is not None:
                    m = (Ldf["epoch"] >= e0) & (Ldf["epoch"] <= e1)
                    if m.any():
                        seg = Ldf[m]
                        info.update(load_start_N=round(float(seg["Load"].iloc[0]), 1),
                                    load_end_N=round(float(seg["Load"].iloc[-1]), 1),
                                    load_min_N=round(float(seg["Load"].min()), 1),
                                    load_max_N=round(float(seg["Load"].max()), 1),
                                    crosshead_change_um=round(float(seg["Position"].iloc[-1] - seg["Position"].iloc[0]) * 1000, 2))
            if args.mu_range:
                lo_mu, hi_mu = args.mu_range
            elif "mu_range" in run_cfg:
                lo_mu, hi_mu = run_cfg["mu_range"]
            else:
                p_lo, p_hi = np.percentile(vol, [0.05, 99.95])
                pad_mu = 0.1 * (p_hi - p_lo)
                lo_mu, hi_mu = float(p_lo - pad_mu), float(p_hi + pad_mu)
                run_cfg["mu_range"] = [lo_mu, hi_mu]
                run_cfg_p.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
                log(f"  uint16 scaling fixed for this output folder: mu {lo_mu:.4f} .. {hi_mu:.4f} 1/mm")
            info["vendor_comparison"] = vendor_compare(scan, vol, z_list, crop, args.preview_z)
            for vc in info["vendor_comparison"]:
                log(f"  vs vendor slice z{vc['z']}: shift (rows, cols) {vc['shift_px']} px, correlation {vc['correlation']}")
            if not args.no_volume:
                vq = np.clip((vol - lo_mu) / (hi_mu - lo_mu), 0, 1) * 65535
                tifffile.imwrite(out / f"{tag}.tif", vq.astype(np.uint16), imagej=True,
                                 resolution=(1 / scan.voxel, 1 / scan.voxel),
                                 metadata=dict(spacing=scan.voxel, unit="mm"))
                info["uint16_to_mu"] = f"mu = {lo_mu} + value/65535*({hi_mu}-{lo_mu})"
            (out / f"{tag}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

            pv = out / "previews"; pv.mkdir(exist_ok=True)
            mid = vol[len(z_list) // 2]
            msk = mid > otsu(mid)
            vals = mid[msk] if msk.sum() > 1000 else mid.ravel()
            lo_s, hi_s = np.percentile(vals, [1, 99])
            lo, hi = lo_s - 0.6 * (hi_s - lo_s), hi_s + 0.3 * (hi_s - lo_s)
            for z in (args.preview_z or [z_list[len(z_list) // 2]]):
                if z_list[0] <= z <= z_list[-1]:
                    k = z - z_list[0]
                    to_png(vol[k], pv / f"{tag}_axial_z{z}.png", lo, hi)
                    vs = scan.vendor_slices / f"scan_{z:06d}.tif"
                    if vs.exists():
                        vv = read_tif(vs).astype(np.float32)[crop[0]:crop[1], crop[2]:crop[3]]
                        to_png(vv, pv / f"vendor_{scan.name}_axial_z{z}.png")
            to_png(vol[:, vol.shape[1] // 2, :], pv / f"{tag}_xz_mid.png", lo, hi)
            to_png(vol[:, :, vol.shape[2] // 4], pv / f"{tag}_yz_quarter.png", lo, hi)
            to_png(vol[:, :, 3 * vol.shape[2] // 4], pv / f"{tag}_yz_threequarter.png", lo, hi)
            del vol
    log("done")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default=DEFAULT_DATA, help="experiment folder containing 0000_0 ... 0008_0")
        p.add_argument("--out", default=DEFAULT_OUT, help="output folder")
        p.add_argument("--scans", nargs="*", help="scan folders to use, e.g. 0006_0 0007_0 (default: all)")
        p.add_argument("--tz", type=float, default=None,
                       help="UTC offset (h) of the acquisition computer (default: read from the scan files)")

    sub.add_parser("check")
    p = sub.add_parser("timeline"); common(p)
    p.add_argument("--detect-step", type=int, default=1, help="use every n-th projection for change detection")
    p.add_argument("--skip-detect", action="store_true")
    p.add_argument("--recompute-scores", action="store_true",
                   help="re-read all projections for change detection instead of re-using change_scores.npz")
    p.add_argument("--load-t0", help="override load-log start, 'YYYY-mm-dd HH:MM:SS' local time")
    p.add_argument("--no-sync", action="store_true",
                   help="do not shift the load-log clock to the image-detected fracture")
    p.add_argument("--sync-window", type=float, default=30.0,
                   help="max |image event - load drop| (s) for the event to count as the fracture")

    p = sub.add_parser("recon"); common(p)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--stride", type=int, default=245, help="projections between window starts")
    p.add_argument("--window-proj", type=int, default=0, help="window length in projections (min: auto)")
    p.add_argument("--windows", nargs="*", help="manual windows 'first:last+1', e.g. 294:850")
    p.add_argument("--margin", type=int, default=3, help="projections excluded before the detected fracture")
    p.add_argument("--full", action="store_true", help="also reconstruct the full 360-degree scan")
    p.add_argument("--z", type=int, nargs=2, help="slice range (vendor numbering), default = vendor VOI")
    p.add_argument("--crop", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"))
    p.add_argument("--crop-margin", type=int, default=30)
    p.add_argument("--step", type=int, default=1, help="use every n-th projection (quick preview only)")
    p.add_argument("--cor", type=float, help="rotation centre (detector px); default from vendor recon xml")
    p.add_argument("--rot-sign", type=int, default=-1, choices=(-1, 1))
    p.add_argument("--parker-sign", type=int, default=1, choices=(-1, 1))
    p.add_argument("--shift-px", type=float, nargs=2, default=(0.0, 0.0), metavar=("DROW", "DCOL"),
                   help="shift of the output grid in voxels (default 0 0 = rotation axis at centre)")
    p.add_argument("--no-ring", action="store_true")
    p.add_argument("--ring-from", help="use the ring profile of this scan (e.g. 0004_0) for every scan")
    p.add_argument("--ring-width", type=int, default=15)
    p.add_argument("--pad", type=int, default=256, help="edge extension (px) against truncation")
    p.add_argument("--batch", type=int, default=8, help="projections per GPU batch")
    p.add_argument("--zchunk", type=int, default=16, help="slices per GPU chunk")
    p.add_argument("--mu-range", type=float, nargs=2,
                   help="attenuation range (1/mm) mapped to uint16 0..65535 "
                        "(default: set from the first window, then reused for the whole output folder)")
    p.add_argument("--no-volume", action="store_true", help="previews only, no TIFF volume")
    p.add_argument("--skip-existing", action="store_true", help="skip windows whose .tif and .json already exist")
    p.add_argument("--preview-z", type=int, nargs="*", help="axial slices for PNG previews")

    args = ap.parse_args()
    {"check": cmd_check, "timeline": cmd_timeline, "recon": cmd_recon}[args.cmd](args)


if __name__ == "__main__":
    main()
