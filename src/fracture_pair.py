#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run fracture_surface.py on the two halves scanned at the same tube voltage.
The reconstruction folders are found by name (e.g. '[301-110kv]' and '[302-110kv]')."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r".", help="folder searched for the scans")
    ap.add_argument("--kv", default="110")
    ap.add_argument("--halves", nargs="*", default=["301", "302"])
    ap.add_argument("--out", default=r"results_fracture")
    ap.add_argument("--redo", action="store_true")
    args, extra = ap.parse_known_args()
    vols = {}
    for p in Path(args.root).rglob("FdkRecon-ushort-*.raw"):
        for h in args.halves:
            if f"[{h}-{args.kv}kv]" in p.parent.name:
                vols[h] = p
    for h in args.halves:
        if h not in vols:
            raise SystemExit(f"no reconstruction found for half {h} at {args.kv} kV under {args.root}")
    for h in args.halves:
        label = f"{h}-{args.kv}kV"
        if (Path(args.out) / f"{label}_stats.json").exists() and not args.redo:
            print(f"{label}: already done, skipped", flush=True)
            continue
        print(f"{label}: {vols[h]}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / "fracture_surface.py"), "--vol", str(vols[h]),
                            "--label", label, "--out", args.out, *extra])
        if r.returncode != 0:
            raise SystemExit(f"fracture_surface.py failed for {label}")


if __name__ == "__main__":
    main()
