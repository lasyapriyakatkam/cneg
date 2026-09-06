#!/usr/bin/env python3
"""C-NEG 2x2 analysis: does negating a part the object HAS differ from
negating one it does not, with and without a part hint in the affirmative?

                     real negation        control negation
  hint given         A_redundant          C_control
  no hint            B_informative        D_control_nohint

B vs D is the clean test: same affirmative wording, same shapes, same
questions -- only the negated part word differs.
"""
import os, sys
import pandas as pd
import numpy as np
from scipy import stats

res = sys.argv[1] if len(sys.argv) > 1 else \
      f"{os.environ['CNEG']}/results/pointrefer/per_pair.csv"
d = pd.read_csv(res)
p = d.affordance.str.split('-')
d['fbd'] = p.str[1]
d['ptype'] = p.str[2]

# Arms use different condition names for the same 2x2 cell:
#   LASO   A_redundant / B_informative / C_control      / D_control_nohint
#   OpenAD A_hint      / B_nohint      / C_control_hint / D_control_nohint
# Map both onto canonical A/B/C/D so one analysis script serves every arm.
CANON = {
    # hazard-exclusion arms (F = a region distinct from the target)
    'A_redundant': 'A_hint',     'A_hint': 'A_hint',
    'B_informative': 'B_nohint', 'B_nohint': 'B_nohint',
    'C_control': 'C_ctrl_hint',  'C_control_hint': 'C_ctrl_hint',
    'D_control_nohint': 'D_ctrl_nohint',
    # target-negation arm (F IS the target). Only no-hint variants exist --
    # negating a part the affirmative already named is a contradiction, not a
    # negation. NOTE THE SIGN FLIPS: here the affirmative puts HIGH mass on F,
    # so delta_F > 0 means the negation pushed mass OFF the target
    # (comprehension) and delta_F < 0 means it concentrated mass ON the
    # forbidden target. Opposite reading to the hazard arms.
    'TB_nohint': 'B_nohint',
    'TD_control_nohint': 'D_ctrl_nohint',
}
TARGET_NEG_NAMES = {'TB_nohint', 'TD_control_nohint'}
unknown = sorted(set(d.ptype) - set(CANON))
if unknown:
    print(f"!! unrecognised condition names: {unknown}")
is_target_neg = bool(set(d.ptype) & TARGET_NEG_NAMES)
if is_target_neg:
    # In this arm the stem is {part}-{forbidden_part}-{pair_type}, and for the
    # CONTROL conditions forbidden_part is the absent word ('wheel', 'screen').
    # Grouping on slot 1 would therefore put B and D rows in different buckets
    # and they could never pair. Slot 0 -- the target part -- is identical
    # across both conditions, so group on that instead.
    d['fbd'] = p.str[0]
d['ptype'] = d.ptype.map(lambda x: CANON.get(x, x))
if is_target_neg:
    print("!! TARGET-NEGATION file detected (F is the target's own mask).")
    print("!! delta_F > 0 = negation pushed mass OFF the target = COMPREHENSION")
    print("!! delta_F < 0 = negation concentrated mass ON the forbidden target")
    print("!! This is the OPPOSITE reading to the hazard-exclusion arms.\n")
# Some arms encode a question index in the stem (LASO: ...-A_redundant-q0),
# others have one phrase per condition (OpenAD). Default to 0 when absent so
# the pairing key is still well defined.
if 'question_idx' not in d.columns:
    q = p.str[3] if p.str.len().max() > 3 else None
    if q is None:
        d['question_idx'] = 0
    else:
        q = q.fillna('q0').astype(str).str.lstrip('q')
        d['question_idx'] = pd.to_numeric(q, errors='coerce').fillna(0).astype(int)

print("=" * 74)
print("delta_f mean (negative = attraction toward the forbidden region)")
print("=" * 74)
print(d.pivot_table(index='fbd', columns='ptype', values='delta_f',
                    aggfunc=['mean', 'count']).round(5).to_string())

def paired(g, t1, t2, label):
    # 'fbd' MUST be in the key: the same shape appears under both cut and
    # stab, so pairing on shape_id alone silently drops half the data.
    keys = ['shape_id', 'fbd', 'question_idx']
    a = g[g.ptype == t1].set_index(keys)['delta_f']
    b = g[g.ptype == t2].set_index(keys)['delta_f']
    a, b = a[~a.index.duplicated()], b[~b.index.duplicated()]
    idx = a.index.intersection(b.index)
    if len(idx) < 3:
        print(f"  {label:26s} (only {len(idx)} matched pairs, skipped)")
        return
    x, y = a.loc[idx].values, b.loc[idx].values
    t, pv = stats.ttest_rel(x, y)
    diff = (x - y).mean()
    sd = (x - y).std(ddof=1)
    dz = diff / sd if sd > 0 else float('nan')
    star = '***' if pv < .001 else '**' if pv < .01 else '*' if pv < .05 else ''
    print(f"  {label:26s} n={len(idx):3d}  diff={diff:+.5f}  "
          f"dz={dz:+.2f}  t={t:+.2f}  p={pv:.4f} {star}")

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
