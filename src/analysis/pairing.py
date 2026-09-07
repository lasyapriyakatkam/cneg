"""Shared matched-pair construction for every C-NEG analysis script.

WHY THIS MODULE EXISTS
----------------------
The pairing key has now been wrong three separate times, in three different
ways, across four scripts. Every instance produced plausible numbers instead
of an error:

  1. Condition names differed between arms (LASO `A_redundant` vs OpenAD
     `A_hint`), so every paired test silently returned zero matches.
  2. The key omitted the forbidden affordance, so one shape under `cut` and
     under `stab` collided and n halved (48 instead of 92).
  3. Control rows were filed under the control word, so they could never
     match their real-negation counterparts.
  4. The key omitted the TARGET affordance, so one shape under
     `grasp-contain` and `wrap_grasp-contain` collided. This silently
     dropped 318 rows per v3 file and 416 per ablation file, and changed
     the published Stage-5 `contain` figures.

Instances 2 and 4 are the same bug one slot apart. They kept recurring
because each script rebuilt the key by hand from a hyphen-joined stem.

THE RULE: no analysis script builds a pairing key itself. Every paired test
goes through matched_pairs() below. If you need a new key, change it HERE so
all call sites move together.

THE DURABLE FIX (done): `run_eval.py` now writes `target`, `forbidden`,
`pair_type` and `question_idx` as REAL COLUMNS, so nothing downstream has to
re-parse the hyphen-joined stem. parse_stem() below prefers those columns and
falls back to splitting the stem for CSVs produced before that change -- every
file currently in results/ predates it. Both paths share one decoder,
src/cneg_stem.py, so producer and consumer cannot drift.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# cneg_stem lives one level up, in src/. The producer (run_eval.py) and this
# consumer must decode the stem identically, so they import the same module
# rather than each re-implementing the split.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cneg_stem import split_stem  # noqa: E402

# Arms use different condition names for the same 2x2 cell:
#   LASO   A_redundant / B_informative / C_control      / D_control_nohint
#   OpenAD A_hint      / B_nohint      / C_control_hint / D_control_nohint
CANON = {
    # hazard-exclusion arms (F = a region distinct from the target)
    'A_redundant': 'A_hint',     'A_hint': 'A_hint',
    'B_informative': 'B_nohint', 'B_nohint': 'B_nohint',
    'C_control': 'C_ctrl_hint',  'C_control_hint': 'C_ctrl_hint',
    'D_control_nohint': 'D_ctrl_nohint',
    # target-negation arm (F IS the target). Only no-hint variants exist --
    # negating a part the affirmative already named is a contradiction.
    'TB_nohint': 'B_nohint',
    'TD_control_nohint': 'D_ctrl_nohint',
}

TARGET_NEG_NAMES = {'TB_nohint', 'TD_control_nohint'}

# The full pairing key, minus `object` which only some scripts carry.
# `target` and `fbd` are BOTH required: omitting either has already caused a
# silent-collision bug (instances 2 and 4 above).
BASE_KEY = ['shape_id', 'target', 'fbd', 'qidx']


def is_target_negation(d: pd.DataFrame) -> bool:
    """True for the arm where F is the target's own mask.

    Must be called BEFORE canonicalise(), which rewrites the raw names away.
    """
    for c in ('ptype', 'pair_type'):
        if c in d.columns:
            return bool(set(d[c].dropna()) & TARGET_NEG_NAMES)
    return bool(set(d.affordance.str.split('-').str[2].dropna())
                & TARGET_NEG_NAMES)


def parse_stem(d: pd.DataFrame) -> pd.DataFrame:
    """Add `target`, `fbd`, `ptype`, `qidx` to a per_pair frame.

    Prefers the explicit columns run_eval.py now writes; falls back to
    splitting the `affordance` stem for CSVs produced before that change.
    """
    d = d.copy()
    explicit = {'target', 'forbidden', 'pair_type'} <= set(d.columns)

    if explicit:
        d['fbd'] = d['forbidden'].astype(str)
        d['ptype'] = d['pair_type'].astype(str)
        qsrc = d['question_idx'] if 'question_idx' in d.columns else 0
        d['qidx'] = pd.to_numeric(qsrc, errors='coerce')
        if d['qidx'].isna().any():
            n_bad = int(d['qidx'].isna().sum())
            raise SystemExit(
                f"!! question_idx is missing or non-numeric in {n_bad} rows. "
                "Coercing to 0 would collapse distinct questions onto one "
                "pairing key.")
    else:
        if 'affordance' not in d.columns:
            raise SystemExit(
                "!! per_pair CSV has neither the slot columns "
                "(target/forbidden/pair_type) nor an `affordance` stem.")
        try:
            slots = pd.DataFrame([split_stem(a) for a in d.affordance],
                                 index=d.index)
        except ValueError as exc:
            raise SystemExit(f"!! {exc}") from None
        d['target'] = slots['target']
        d['fbd'] = slots['forbidden']
        d['ptype'] = slots['pair_type']
        d['qidx'] = slots['question_idx']

    d['qidx'] = d['qidx'].astype(int)

    if is_target_negation(d):
        # Here slot 1 is the ABSENT word ('wheel', 'screen') for the CONTROL
        # conditions. Grouping on it would put B and D rows in different
        # buckets so they could never pair -- that was bug instance 3. Slot 0,
        # the target part, is identical across both conditions.
        d['fbd'] = d['target']
    return d


def canonicalise(d: pd.DataFrame, *, allow_unknown: bool = False) -> pd.DataFrame:
    """Map arm-specific condition names onto canonical A/B/C/D.

    An unrecognised name is FATAL by default. Bug instance 1 was exactly this
    -- unmapped names match nothing, every test reports zero pairs, and a
    printed warning scrolls off the screen long before the reader reaches the
    results. Pass allow_unknown=True only for files that legitimately use a
    different scheme (e.g. the positive control's P_forbidden / P_target).
    """
    d = d.copy()
    unknown = sorted(set(d.ptype.dropna()) - set(CANON))
    if unknown and not allow_unknown:
        raise SystemExit(
            f"!! unrecognised condition names: {unknown}\n"
            f"!! known names: {sorted(CANON)}\n"
            "!! Unmapped names silently match nothing and every paired test\n"
            "!! would report n=0. Add them to CANON in pairing.py, or pass\n"
            "!! --allow-unknown-conditions if this file uses another scheme.")
    if unknown:
        print(f"!! allow-unknown set; passing through unmapped names: {unknown}")
    d['ptype'] = d.ptype.map(lambda x: CANON.get(x, x))
    return d


def pairing_key(d: pd.DataFrame) -> list[str]:
    """The columns that uniquely identify one measurement within a condition."""
    return BASE_KEY + (['object'] if 'object' in d.columns else [])


@dataclass
class Pairing:
    x: np.ndarray          # condition t1, aligned
    y: np.ndarray          # condition t2, aligned
    n: int
    unused_a: int          # rows of t1 with no counterpart in t2
    unused_b: int

    @property
    def diff(self) -> np.ndarray:
        return self.x - self.y

    def unused_note(self) -> str:
        if not (self.unused_a or self.unused_b):
            return ""
        return f"  [unused: {self.unused_a}/{self.unused_b}]"


def matched_pairs(g: pd.DataFrame, t1: str, t2: str, *,
                  col: str = 'delta_f', keys: list[str] | None = None,
                  label: str = "") -> Pairing:
    """Align two conditions on the full pairing key.

    Raises if either side has duplicate keys. See the comment at the
    assertion for why this must never be softened back into a filter.
    """
    keys = keys or pairing_key(g)
    missing = [k for k in keys if k not in g.columns]
    if missing:
        raise SystemExit(f"!! pairing key columns absent: {missing}")

    a = g[g.ptype == t1].set_index(keys)[col]
    b = g[g.ptype == t2].set_index(keys)[col]

    # HARD FAILURE, DO NOT SOFTEN BACK INTO A FILTER.
    #
    # This used to be `a[~a.index.duplicated()]`. That silently kept the
    # first row of each collision in FILE ORDER and discarded the rest, which
    # is how bug instance 4 survived review: with an incomplete key the
    # reported n stayed pinned at 297 across every row ordering while dz
    # swung by 0.055 (-0.643 file order, -0.698 shuffled). The project's
    # standing defence after the earlier pairing bugs was "check reported n
    # against expected corpus counts" -- a silent dedup defeats exactly that
    # defence, because n looks stable and correct while the underlying rows
    # change. A duplicate key means the key is INCOMPLETE, which is a bug in
    # this module, not a data condition to be tolerated.
    for side, s in ((t1, a), (t2, b)):
        if s.index.has_duplicates:
            dup = s.index[s.index.duplicated()].unique()[:5]
            raise SystemExit(
                f"!! {label or 'paired test'}: duplicate keys in {side} "
                f"(key={keys}).\n"
                f"!! examples: {list(dup)}\n"
                "!! The pairing key is incomplete -- rows that differ in some\n"
                "!! unkeyed field are colliding. Fix BASE_KEY in pairing.py.")

    ix = a.index.intersection(b.index)
    return Pairing(
        x=a.loc[ix].to_numpy(),
        y=b.loc[ix].to_numpy(),
        n=len(ix),
        unused_a=len(a) - len(ix),
        unused_b=len(b) - len(ix),
    )
