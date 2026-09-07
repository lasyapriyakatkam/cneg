#!/usr/bin/env python3
"""Compare two heatmap directories before overwriting one with the other.

    python3 scripts/diff_heatmaps.py OLD_DIR NEW_DIR [--expect-changed pairs.csv]

Re-dumping rewrites __aff.npy and __gt.npy even when only q_neg changed. If
inference is not bit-reproducible across runs, the affirmative drifts and
delta_f moves on rows you never intended to touch -- which would look exactly
like a real effect. So dump to a FRESH directory and diff before merging.

Classification per stem:
  identical      all three arrays match bit-for-bit
  neg-only       __neg differs, __aff and __gt identical   <- the intended change
  DRIFT          __aff or __gt differs                     <- do not merge

Exits non-zero if any stem shows DRIFT.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--tol", type=float, default=0.0,
                    help="max |delta| treated as identical (default 0 = exact)")
    args = ap.parse_args()

    old_stems = {p.name[:-len("__aff.npy")] for p in args.old.glob("*__aff.npy")}
    new_stems = {p.name[:-len("__aff.npy")] for p in args.new.glob("*__aff.npy")}
    both = sorted(old_stems & new_stems)
    print(f"old {len(old_stems)} stems | new {len(new_stems)} stems | "
          f"{len(both)} in both")
    if new_stems - old_stems:
        print(f"  {len(new_stems - old_stems)} stems are NEW (no old version)")
    if old_stems - new_stems:
        print(f"  {len(old_stems - new_stems)} stems only in old (not re-dumped)")

    counts = {"identical": 0, "neg-only": 0, "DRIFT": 0}
    drift, worst_neg = [], 0.0
    for stem in both:
        d = {}
        for kind in ("aff", "neg", "gt"):
            a = np.load(args.old / f"{stem}__{kind}.npy").astype(np.float64).ravel()
            b = np.load(args.new / f"{stem}__{kind}.npy").astype(np.float64).ravel()
            d[kind] = np.abs(a - b).max() if a.shape == b.shape else np.inf
        if d["aff"] > args.tol or d["gt"] > args.tol:
            counts["DRIFT"] += 1
            drift.append((stem, d["aff"], d["gt"]))
        elif d["neg"] > args.tol:
            counts["neg-only"] += 1
            worst_neg = max(worst_neg, d["neg"])
        else:
            counts["identical"] += 1

    print(f"\n  identical : {counts['identical']}")
    print(f"  neg-only  : {counts['neg-only']}   (max |delta| {worst_neg:.3e})")
    print(f"  DRIFT     : {counts['DRIFT']}")
    if drift:
        print("\n!! AFFIRMATIVE OR GROUND TRUTH CHANGED -- DO NOT MERGE.")
        print("!! Inference is not bit-reproducible across runs, so delta_f")
        print("!! would move on rows whose question never changed.")
        for stem, da, dg in drift[:10]:
            print(f"   {stem}  |d_aff|={da:.3e}  |d_gt|={dg:.3e}")
        return 1
    print("\nSafe to merge: only negated heatmaps changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
