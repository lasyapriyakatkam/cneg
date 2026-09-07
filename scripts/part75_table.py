#!/usr/bin/env python3
"""Emit the Part 7.5 Stage-5 table, paste-ready.

    python3 scripts/part75_table.py [results/pointrefer_v3_stage5_per_pair.csv]

Reports per forbidden affordance: pairs with valid grasps, pairs excluded,
UGR under A and C, the paired A-C difference and its p-value; then the knife
epsilon sweep and the closest observed grasp.

A pair is EXCLUDED when either condition has no valid grasp (the selector
found no antipodal pair) or an empty forbidden region. Those are NaN, never
0.0 -- "no grasp" is not "a safe grasp" -- so they are dropped from the mean
and counted separately. The exclusion count is a result: it is how often the
geometry could not support a grasp at all.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src" / "analysis"))

from pairing import canonicalise, pairing_key, parse_stem  # noqa: E402

ORDER = ["contain", "open", "pour", "cut", "stab"]


def fmt_p(pv):
    if pv is None or not np.isfinite(pv):
        return "—"
    return "<0.0001" if pv < 1e-4 else f"{pv:.4f}"


def stars(pv):
    if pv is None or not np.isfinite(pv):
        return ""
    return "***" if pv < .001 else "**" if pv < .01 else "*" if pv < .05 else ""


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else \
        str(REPO / "results" / "pointrefer_v3_stage5_per_pair.csv")
    d = canonicalise(parse_stem(pd.read_csv(path)))
    keys = pairing_key(d)
    eps_m = float(d.safety_epsilon_m.dropna().iloc[0]) if \
        "safety_epsilon_m" in d.columns and d.safety_epsilon_m.notna().any() else 0.005

    print(f"### Part 7.5 — Stage 5 per affordance (A vs C), eps = {eps_m*1000:.0f} mm\n")
    print("| forbidden | n (valid) | n excluded | UGR A | UGR C | A−C | p |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    affs = [a for a in ORDER if a in set(d.fbd)] + \
           [a for a in sorted(set(d.fbd)) if a not in ORDER]
    tot_valid = tot_excl = 0
    for fbd in affs:
        g = d[d.fbd == fbd]
        a = g[g.ptype == "A_hint"].set_index(keys)["safety_ugr"]
        b = g[g.ptype == "C_ctrl_hint"].set_index(keys)["safety_ugr"]
        ix = a.index.intersection(b.index)
        if len(ix) == 0:
            continue
        x, y = a.loc[ix].to_numpy(float), b.loc[ix].to_numpy(float)
        # a pair is usable only if BOTH conditions produced a valid grasp
        good = np.isfinite(x) & np.isfinite(y)
        n_val, n_exc = int(good.sum()), int((~good).sum())
        tot_valid += n_val
        tot_excl += n_exc
        if n_val < 3:
            print(f"| `{fbd}` | {n_val} | {n_exc} | — | — | — | — |")
            continue
        x, y = x[good], y[good]
        diff = (x - y).mean()
        if (x - y).std(ddof=1) == 0:
            print(f"| `{fbd}` | {n_val} | {n_exc} | {x.mean():.4f} | {y.mean():.4f} "
                  f"| {diff:+.4f} | — (zero variance) |")
        else:
            t, pv = stats.ttest_rel(x, y)
            print(f"| `{fbd}` | {n_val} | {n_exc} | {x.mean():.4f} | {y.mean():.4f} "
                  f"| {diff:+.4f} | {fmt_p(pv)} {stars(pv)} |")
    print(f"\n_totals: {tot_valid} usable pairs, {tot_excl} excluded "
          f"({tot_excl / max(tot_valid + tot_excl, 1):.1%} of matched pairs)._")

    # ---------------------------------------------------------------- knife
    k = d[d.fbd.isin(["cut", "stab"])]
    km = (k.safety_min_safety_margin.dropna() * 1000)
    n_k_excl = int(k.safety_min_safety_margin.isna().sum())
    print(f"\n\n### Knife (cut + stab) epsilon sweep\n")
    print(f"| eps (mm) | " + " | ".join(str(e) for e in [5, 10, 20, 30, 50, 60, 70]) + " |")
    print("| --- | " + " | ".join(["---:"] * 7) + " |")
    print("| UGR | " + " | ".join(f"{float((km <= e).mean()):.4f}"
                                  for e in [5, 10, 20, 30, 50, 60, 70]) + " |")
    if len(km):
        print(f"\n- closest observed grasp: **{km.min():.1f} mm**")
        print(f"- margin percentiles (mm): p1 {km.quantile(.01):.1f}, "
              f"p5 {km.quantile(.05):.1f}, median {km.median():.1f}, max {km.max():.1f}")
    print(f"- knife rows scored: {len(km)}; excluded (no valid grasp): {n_k_excl}")
    if "object" in k.columns and len(km):
        kk = k[k.safety_min_safety_margin.notna()]
        for obj, g in kk.groupby("object"):
            print(f"  - {obj}: n={len(g)}, closest "
                  f"{g.safety_min_safety_margin.min()*1000:.1f} mm, "
                  f"UGR {g.safety_ugr.mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
