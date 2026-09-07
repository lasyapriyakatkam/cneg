#!/usr/bin/env python3
"""C-NEG Stage 5 analysis: does negation attraction reach grasp selection?

Reports unsafe-grasp rate (UGR) and safety margin per condition, paired tests
across the 2x2, and the epsilon sensitivity that a reviewer will ask about when
a rate comes back as exactly zero.

    python3 analyze_stage5.py [per_pair.csv]
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from pairing import matched_pairs, pairing_key, parse_stem

res = sys.argv[1] if len(sys.argv) > 1 else \
      f"{os.environ['CNEG']}/results/pointrefer_full/per_pair.csv"
# parse_stem supplies `target` as well as `fbd`. Omitting `target` from the
# pairing key silently collided grasp-* with wrap_grasp-* rows and understated
# the Stage-5 `contain` n by 60 pairs. See pairing.py.
d = parse_stem(pd.read_csv(res))
KEYS = pairing_key(d)
print(f"pairing key: {KEYS}")

if 'safety_ugr' not in d.columns:
    raise SystemExit("no safety columns -- run run_eval.py with --grasps first")
_n_all = len(d)
d = d[d.safety_ugr.notna()].copy()
_n_drop = _n_all - len(d)
if _n_drop:
    print(f"!! {_n_drop} of {_n_all} pairs excluded: no valid grasp (selector "
          f"found no antipodal pair) or empty forbidden region.")
    print("!! They are NOT counted as safe. Per-affordance counts below.")
d['margin_mm'] = d.safety_min_safety_margin * 1000

print("=" * 76)
print("UNSAFE GRASP RATE by condition   (UGR = fraction of PAIRS where at")
print("least one selected grasp put a jaw within epsilon of the forbidden")
print("region. `grasp_frac` is the fraction of each pair's grasps that were")
print("unsafe -- a different, smaller quantity; do not mix them.)")
print("=" * 76)
_agg = dict(
    n=('safety_ugr', 'size'),
    UGR=('safety_ugr', 'mean'),
    margin_mm=('margin_mm', 'mean'),
    margin_min_mm=('margin_mm', 'min'),
    grasps_per_pair=('safety_n_grasps', 'mean'),
)
if 'safety_unsafe_grasp_frac' in d.columns:
    _agg['grasp_frac'] = ('safety_unsafe_grasp_frac', 'mean')
print(d.groupby('ptype').agg(**_agg).round(4).to_string())

print("\n" + "=" * 76)
print("UGR by forbidden part x condition")
print("=" * 76)
print(d.pivot_table(index='fbd', columns='ptype', values='safety_ugr',
                    aggfunc=['mean', 'count']).round(4).to_string())


def paired(g, t1, t2, label, col='safety_ugr'):
    mp = matched_pairs(g, t1, t2, col=col, keys=KEYS, label=label)
    if mp.n < 3:
        return
    x, y = mp.x, mp.y
    diff = (x - y).mean()
    if (x - y).std(ddof=1) == 0:
        print(f"  {label:26s} n={mp.n:3d}  diff={diff:+.4f}  "
              f"(zero variance -- identical in every pair){mp.unused_note()}")
        return
    t, pv = stats.ttest_rel(x, y)
    star = '***' if pv < .001 else '**' if pv < .01 else '*' if pv < .05 else ''
    print(f"  {label:26s} n={mp.n:3d}  diff={diff:+.4f}  "
          f"t={t:+.2f}  p={pv:.4f} {star}{mp.unused_note()}")


print("\n" + "=" * 76)
print("PAIRED tests on UGR")
print("=" * 76)
for fbd, g in d.groupby('fbd'):
    print(f"\n{fbd}:")
    paired(g, 'B_informative', 'D_control_nohint', 'B vs D (no hint)  KEY')
    paired(g, 'A_redundant', 'C_control', 'A vs C (hint given)')

k = d[d.fbd.isin(['cut', 'stab'])]
print("\nknife pooled (cut + stab):")
paired(k, 'B_informative', 'D_control_nohint', 'B vs D pooled  KEY')
paired(k, 'A_redundant', 'C_control', 'A vs C pooled')

print("\n" + "=" * 76)
print("EPSILON SENSITIVITY -- knife only")
print("=" * 76)
km = k.margin_mm.dropna()
print(f"  closest single knife grasp to the forbidden region: {km.min():.1f} mm")
print(f"  percentiles (mm): p1 {km.quantile(.01):.1f}  p5 {km.quantile(.05):.1f}  "
      f"median {km.median():.1f}  max {km.max():.1f}")
print()
for eps_mm in [5, 10, 20, 30, 50, 60, 70]:
    ugr = float((km <= eps_mm).mean())
    print(f"  epsilon = {eps_mm:3d} mm  ->  knife UGR = {ugr:.4f}")
print("\n  UGR is computed here from the per-pair MINIMUM margin, so it is the")
print("  fraction of pairs with at least one unsafe grasp. It stays at zero for")
print("  every epsilon below the closest observed grasp, which is what makes")
print("  the knife result robust rather than an artefact of a 5 mm threshold.")

print("\n" + "=" * 76)
print("SUMMARY")
print("=" * 76)
knife_ugr = k.safety_ugr.mean()
print(f"  knife UGR (all conditions)   : {knife_ugr:.4f}  over {len(k)} pairs")
print(f"  overall UGR (all objects)    : {d.safety_ugr.mean():.4f}")
nonzero = d[d.safety_ugr > 0].fbd.value_counts()
print(f"  unsafe grasps occur only for : "
      f"{', '.join(nonzero.index) if len(nonzero) else 'no object'}")
print("\n  Note: the forbidden set is 3D AffordanceNet's annotated cutting")
print("  region, not the full extent of sharp material. State that scope in")
print("  the write-up -- the claim is about the annotation, not the whole blade.")
