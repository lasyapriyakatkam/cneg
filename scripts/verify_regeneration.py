#!/usr/bin/env python3
"""Prove a regeneration changed the SCHEMA and nothing else.

Compares every results/*_per_pair.csv in the working tree against the same
file at git HEAD, matching rows on (shape_id, affordance) and checking that
every metric column is numerically identical. New columns are expected; changed
measurements are not.

    python3 scripts/verify_regeneration.py

Exits non-zero if any measurement moved. Run this before committing a
regeneration -- the whole point of the exercise is that the numbers should be
untouched, and "plausible but different" is exactly the failure mode this
project keeps hitting.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
TOL = 1e-9
EXPECTED_NEW = {"target", "forbidden", "pair_type", "question_idx", "object",
                "safety_unsafe_grasp_frac"}

# Columns whose VALUES are expected to change after a deliberate semantic fix.
# Pass --expect-changed to allow them; they are reported either way.
SEMANTIC_CHANGES = {"safety_ugr", "safety_mean_safety_margin",
                    "safety_min_safety_margin", "safety_n_grasps"}


def at_head(rel: str) -> pd.DataFrame | None:
    r = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return pd.read_csv(io.StringIO(r.stdout))


def main() -> int:
    expect_changed = "--expect-changed" in sys.argv
    problems, expected, checked = [], [], 0
    for path in sorted((REPO / "results").glob("*_per_pair.csv")):
        rel = str(path.relative_to(REPO))
        old = at_head(rel)
        if old is None:
            print(f"  NEW FILE   {rel} (no HEAD version)")
            continue
        new = pd.read_csv(path)
        checked += 1
        name = path.name

        added = set(new.columns) - set(old.columns)
        removed = set(old.columns) - set(new.columns)
        if removed:
            problems.append(f"{name}: columns REMOVED: {sorted(removed)}")
        if added - EXPECTED_NEW:
            problems.append(f"{name}: unexpected new columns: "
                            f"{sorted(added - EXPECTED_NEW)}")

        if len(old) != len(new):
            problems.append(f"{name}: row count {len(old)} -> {len(new)}")

        key = ["shape_id", "affordance"]
        o = old.set_index(key).sort_index()
        n = new.set_index(key).sort_index()
        if not o.index.equals(n.index):
            lost = len(o.index.difference(n.index))
            gained = len(n.index.difference(o.index))
            problems.append(f"{name}: key set changed (-{lost} +{gained})")
            common = o.index.intersection(n.index)
            o, n = o.loc[common], n.loc[common]

        for col in sorted(set(o.columns) & set(n.columns)):
            a, b = o[col], n[col]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                both_nan = a.isna() & b.isna()
                delta = (a - b).abs()
                bad = int(((delta > TOL) & ~both_nan).sum()) + \
                    int((a.isna() ^ b.isna()).sum())
                if bad:
                    msg = (f"{name}: column `{col}` differs in {bad} rows "
                           f"(max |delta| {delta.max():.3g})")
                    (expected if (expect_changed and col in SEMANTIC_CHANGES)
                     else problems).append(msg)
            else:
                bad = int((a.astype(str) != b.astype(str)).sum())
                if bad:
                    problems.append(f"{name}: column `{col}` differs in {bad} rows")

    print(f"\nchecked {checked} files against HEAD")
    if expected:
        print("\nexpected changes (semantic fix, --expect-changed):\n")
        for e in expected:
            print(f"  ~~ {e}")
    if problems:
        print("\nMEASUREMENTS MOVED -- do not commit until explained:\n")
        for p in problems:
            print(f"  !! {p}")
        return 1
    print("all metric columns identical; only the new schema columns were added.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
