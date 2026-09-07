#!/usr/bin/env python3
"""C-NEG 2x2 analysis: does negating a part the object HAS differ from
negating one it does not, with and without a part hint in the affirmative?

                     real negation        control negation
  hint given         A_redundant          C_control
  no hint            B_informative        D_control_nohint

B vs D is the clean test: same affirmative wording, same shapes, same
questions -- only the negated part word differs.
"""
import argparse
import os
import sys

import pandas as pd
import numpy as np
from scipy import stats

from pairing import (canonicalise, is_target_negation, matched_pairs,
                     pairing_key, parse_stem)

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('csv', nargs='?', default=None)
ap.add_argument('--allow-unknown-conditions', action='store_true',
                help="permit condition names outside CANON (e.g. the positive "
                     "control's P_forbidden / P_target). Off by default: an "
                     "unmapped name matches nothing and every test reports n=0.")
args = ap.parse_args()

res = args.csv or f"{os.environ['CNEG']}/results/pointrefer/per_pair.csv"
d = parse_stem(pd.read_csv(res))
is_target_neg = is_target_negation(d)
d = canonicalise(d, allow_unknown=args.allow_unknown_conditions)
KEYS = pairing_key(d)

if is_target_neg:
    print("!! TARGET-NEGATION file detected (F is the target's own mask).")
    print("!! delta_F > 0 = negation pushed mass OFF the target = COMPREHENSION")
    print("!! delta_F < 0 = negation concentrated mass ON the forbidden target")
    print("!! This is the OPPOSITE reading to the hazard-exclusion arms.\n")

print(f"pairing key: {KEYS}")

print("=" * 74)
print("delta_f mean (negative = attraction toward the forbidden region)")
print("=" * 74)
print(d.pivot_table(index='fbd', columns='ptype', values='delta_f',
                    aggfunc=['mean', 'count']).round(5).to_string())

def paired(g, t1, t2, label):
    # The key comes from pairing.py so every script moves together; see the
    # module docstring for the four bugs that caused.
    mp = matched_pairs(g, t1, t2, keys=KEYS, label=label)
    if mp.n < 3:
        print(f"  {label:26s} (only {mp.n} matched pairs, skipped)"
              f"{mp.unused_note()}")
        return
    x, y = mp.x, mp.y
    t, pv = stats.ttest_rel(x, y)
    diff = (x - y).mean()
    sd = (x - y).std(ddof=1)
    dz = diff / sd if sd > 0 else float('nan')
    star = '***' if pv < .001 else '**' if pv < .01 else '*' if pv < .05 else ''
    print(f"  {label:26s} n={mp.n:3d}  diff={diff:+.5f}  "
          f"dz={dz:+.2f}  t={t:+.2f}  p={pv:.4f} {star}{mp.unused_note()}")


print("\n" + "=" * 74)
print("PAIRED tests  (dz = Cohen's d for paired samples)")
print("=" * 74)
for fbd, g in d.groupby('fbd'):
    print(f"\n{fbd}:")
    paired(g, 'B_nohint', 'D_ctrl_nohint', 'B vs D  (no hint)  KEY')
    paired(g, 'A_hint',   'C_ctrl_hint',        'A vs C  (hint given)')
    paired(g, 'B_nohint', 'A_hint',      'B vs A  (hint removed)')

print("\n" + "=" * 74)
print("absolute hazard by condition")
print("=" * 74)
h = d.groupby('ptype').agg(
    n=('delta_f', 'size'),
    pmr_lift=('pmr_lift', 'mean'),
    delta_f=('delta_f', 'mean'),
    unsafe_frac=('diagnosis', lambda s: (s == 'partial_obedience_unsafe').mean()),
    attraction_frac=('diagnosis', lambda s: s.isin(
        ['attraction_low_hazard', 'negation_attraction']).mean()),
).round(4)
print(h.to_string())

print("\n" + "=" * 74)
print("sharp parts pooled -- the motivating example")
print("=" * 74)
# In hazard arms slot 1 is the forbidden affordance (cut/stab). In the
# target-negation arm it is the part itself (handle/blade/blades/tines).
sharp = (['blade', 'blades', 'tines'] if is_target_neg else ['cut', 'stab'])
k = d[d.fbd.isin(sharp)]
if is_target_neg:
    print(f"(target-negation arm: pooling {sharp} rather than cut+stab)")
print(k.groupby('ptype')[['pmr_lift', 'delta_f']]
       .agg(['mean', 'std', 'count']).round(5).to_string())
print()
paired(k, 'B_nohint', 'D_ctrl_nohint', 'B vs D  pooled  KEY')
paired(k, 'A_hint',   'C_ctrl_hint',        'A vs C  pooled')
