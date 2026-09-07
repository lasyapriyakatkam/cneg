#!/usr/bin/env python3
"""Compare two heatmap directories before overwriting one with the other.

    python3 scripts/diff_heatmaps.py OLD_DIR NEW_DIR [--stochastic]

Re-dumping rewrites __aff.npy and __gt.npy even when only q_neg changed. If
inference is not bit-reproducible across runs, the affirmative drifts and
delta_f moves on rows you never intended to touch -- which would look exactly
like a real effect. So dump to a FRESH directory and diff before merging.

Classification per stem:
  identical      all three arrays match bit-for-bit
  neg-only       __neg differs, __aff and __gt identical   <- the intended change
  DRIFT          __aff or __gt differs                     <- do not merge

Exits non-zero if any stem shows DRIFT.

--stochastic
------------
Some arms are not bit-reproducible by construction. GEAL's PointNet++ backbone
draws the farthest-point-sampling start index with torch.randint
(pointnet2_utils.py:75), so every forward pass downsamples a different subset
and the per-point output differs on every row. Bit-identity is the wrong test
there: it fails on a correct run.

What must hold instead is that the DERIVED STATISTICS agree -- those are what
the thesis reports. --stochastic recomputes delta_F and PMR per pair from the
old and new arrays and checks the aggregate has not moved, using the same
ground-truth mask (which is read from the annotation file, never produced by
the model, and so must still be bit-identical either way).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _load(d: Path, stem: str, kind: str) -> np.ndarray:
    return np.load(d / f"{stem}__{kind}.npy").astype(np.float64).ravel()


def compare_statistics(args, stems) -> int:
    """For an arm whose per-point output is stochastic by construction."""
    rows, gt_drift = [], 0
    for stem in stems:
        gt_o, gt_n = _load(args.old, stem, "gt"), _load(args.new, stem, "gt")
        if gt_o.shape != gt_n.shape or np.abs(gt_o - gt_n).max() > 0:
            gt_drift += 1
            continue
        F = gt_o >= 0.5
        if F.sum() == 0:
            continue
        rec = {}
        for tag, d in (("old", args.old), ("new", args.new)):
            a, n = _load(d, stem, "aff"), _load(d, stem, "neg")
            rec[f"df_{tag}"] = float(np.mean(a[F] - n[F]))
            rec[f"pmr_{tag}"] = float(n[F].sum() / n.sum()) if n.sum() > 0 else np.nan
        rows.append(rec)

    if gt_drift:
        print(f"\n!! GROUND TRUTH differs on {gt_drift} stems -- that is never")
        print("!! model output, so this is a data problem, not sampling.")
        return 1
    if not rows:
        print("\nno comparable stems"); return 1

    df_o = np.array([r["df_old"] for r in rows])
    df_n = np.array([r["df_new"] for r in rows])
    pm_o = np.array([r["pmr_old"] for r in rows])
    pm_n = np.array([r["pmr_new"] for r in rows])
    ok = np.isfinite(df_o) & np.isfinite(df_n)
    df_o, df_n = df_o[ok], df_n[ok]

    shift = float(df_n.mean() - df_o.mean())
    per_pair = float(np.abs(df_n - df_o).mean())
    corr = float(np.corrcoef(df_o, df_n)[0, 1]) if len(df_o) > 2 else float("nan")

    print(f"\n  ground truth : bit-identical on all {len(stems)} stems")
    print(f"  pairs compared: {len(df_o)}")
    print(f"\n  delta_F  old mean {df_o.mean():+.5f}   new mean {df_n.mean():+.5f}")
    print(f"           aggregate shift {shift:+.5f}   (tolerance "
          f"+/-{args.stat_tol})")
    print(f"           per-pair mean |change| {per_pair:.5f}   corr {corr:.3f}")
    m = np.isfinite(pm_o) & np.isfinite(pm_n)
    if m.any():
        print(f"  PMR(neg) old mean {pm_o[m].mean():.5f}   "
              f"new mean {pm_n[m].mean():.5f}")

    if abs(shift) > args.stat_tol:
        print(f"\n!! aggregate delta_F moved by {shift:+.5f}, beyond "
              f"+/-{args.stat_tol}.")
        print("!! Sampling noise averages out; a shifted mean does not.")
        return 1
    print("\nSafe to merge: per-point output is stochastic by construction,")
    print("but the aggregate statistics agree. Treat any SINGLE-RUN per-point")
    print("figure from this arm as one draw.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--tol", type=float, default=0.0,
                    help="max |delta| treated as identical (default 0 = exact)")
    ap.add_argument("--stochastic", action="store_true",
                    help="arm is not bit-reproducible (e.g. GEAL's FPS "
                         "sampling): compare per-pair statistics instead")
    ap.add_argument("--stat-tol", type=float, default=0.01,
                    help="max allowed shift in mean delta_F under --stochastic")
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

    if args.stochastic:
        return compare_statistics(args, both)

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
