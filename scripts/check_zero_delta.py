#!/usr/bin/env python3
"""Positive-control check: q_aff == q_neg must give delta_f == 0.0 exactly.

    python3 scripts/check_zero_delta.py per_pair.csv --arm pointrefer

The positive control asks the identical question in both halves of the pair, so
any nonzero delta_f is the pipeline's own noise rather than an effect of
negation. It is the cheapest test that the measurement means anything: if this
is not exactly zero, every reported delta_f contains that noise.

The diagnosis differs by arm, so --arm selects the message:

  pointrefer  a nonzero result means inference is nondeterministic.
  geal        GEAL's per-point output IS stochastic -- pointnet2_utils.py:75
              draws the farthest-point-sampling start index with torch.randint.
              dump_heatmaps_geal.py works around that by seeding per pair from
              the stem, so BOTH halves get the same draw. A nonzero result here
              means that seeding is not taking effect, and every GEAL delta_f
              is mixing the text manipulation with sampling noise.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

DIAGNOSIS = {
    "pointrefer": [
        "Inference is nondeterministic: the same question scored twice gave",
        "different answers. Every measured delta_f carries that noise.",
    ],
    "geal": [
        "Per-pair seeding is NOT taking effect. Both halves of a pair are",
        "supposed to share one farthest-point-sampling draw; they are not, so",
        "every GEAL delta_f mixes the text manipulation with FPS noise.",
        "Check the torch.manual_seed(pair_seed) call in score(), and that",
        "nothing re-seeds or consumes the RNG between the two score() calls.",
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--arm", default="pointrefer", choices=sorted(DIAGNOSIS))
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    if not len(d):
        print("  !! no rows -- the dump produced nothing"); return 1

    bad = int((d.delta_f != 0.0).sum())
    print(f"  rows                   : {len(d)}")
    print(f"  delta_f == 0.0 exactly : {len(d)-bad}/{len(d)}")
    print(f"  max |delta_f|          : {d.delta_f.abs().max():.3e}")
    if {"pmr_aff", "pmr_neg"} <= set(d.columns):
        same = int((d.pmr_aff == d.pmr_neg).sum())
        print(f"  pmr_aff == pmr_neg     : {same}/{len(d)}  "
              f"(max gap {np.abs(d.pmr_aff - d.pmr_neg).max():.3e})")

    if bad:
        print(f"\n  !! {bad} row(s) with q_aff == q_neg gave delta_f != 0.")
        for line in DIAGNOSIS[args.arm]:
            print(f"  !! {line}")
        worst = d.reindex(d.delta_f.abs().sort_values(ascending=False).index)
        print("\n  worst rows:")
        for _, r in worst.head(3).iterrows():
            print(f"    {r.shape_id}  {r.get('affordance','')}  "
                  f"delta_f={r.delta_f:+.3e}")
        return 1
    print(f"\n  ok: {args.arm} positive control is exactly zero.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
