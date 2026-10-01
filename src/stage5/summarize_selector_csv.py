#!/usr/bin/env python3
"""Summarise selector_sensitivity.csv -- A (real negation) vs C (control), per mode.

    python3 summarize_selector_csv.py $CNEG/results/selector_sensitivity_geal/selector_sensitivity.csv

The reproduction gate in selector_sensitivity_run.py compares against PUBLISHED
PointRefer Stage 5, so it only means something for PointRefer heatmaps. On
PointRefer it established that Stage 5 counts a pair unsafe if ANY of its grasps
violates ("any", the default here). Use that definition for other grounders.
"""
import argparse, csv
from collections import defaultdict
import numpy as np

MODES = ("rank200", "rankall", "prop_min", "prop_mean", "uniform")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--definition", choices=["any", "top1"], default="any")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    by = defaultdict(dict)
    for r in rows:
        key = (r["shape_id"], r["target"], r["forbidden"], r["q"])
        if r["cond"] in by[key]:
            raise SystemExit(f"DUPLICATE pairing key {key} cond {r['cond']}")
        by[key][r["cond"]] = r
    paired = [(v["A"], v["C"]) for v in by.values() if "A" in v and "C" in v]
    print(f"{len(rows)} rows, {len(paired)} A-C pairs, definition: {args.definition}")

    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None

    for f in sorted({a["forbidden"] for a, _ in paired}):
        print(f"\n{f}")
        print(f"  {'mode':10s} {'n':>4s} {'UGR A':>7s} {'UGR C':>7s} {'A-C':>8s} {'p':>8s}")
        for m in MODES:
            col = f"{m}_ugr_top1" if (args.definition == "top1" and m.startswith("rank")) else f"{m}_ugr"
            xs = []
            for a, c in paired:
                if a["forbidden"] != f:
                    continue
                try:
                    va, vc = float(a[col]), float(c[col])
                except (KeyError, ValueError):
                    continue
                if np.isfinite(va) and np.isfinite(vc):
                    xs.append((va, vc))
            if not xs:
                continue
            A = np.array([x for x, _ in xs]); C = np.array([y for _, y in xs])
            p = float("nan")
            if ttest_rel and len(xs) > 2 and np.std(A - C) > 0:
                p = float(ttest_rel(A, C).pvalue)
            print(f"  {m:10s} {len(xs):4d} {A.mean():7.4f} {C.mean():7.4f} {A.mean()-C.mean():+8.4f} {p:8.4f}")
    print("\nuniform ignores the heatmap: its A and C must match (the natural contact rate).")


if __name__ == "__main__":
    main()
