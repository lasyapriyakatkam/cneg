#!/usr/bin/env python3
"""Emit the three tables affected by the corpus fixes, paste-ready.

    python3 scripts/corpus_fix_tables.py            # current results/
    python3 scripts/corpus_fix_tables.py > after.md # then diff against before.md

  1. knife pooled B-vs-D  (PointRefer, OpenAD, GEAL)   -- the headline
  2. A-vs-C on the v1 corpus (v2 retired)
  3. v3 per-affordance A-vs-C  (PointRefer, GEAL, GEAL-unseen)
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
from pairing import canonicalise, matched_pairs, pairing_key, parse_stem  # noqa: E402


def load(name):
    d = canonicalise(parse_stem(pd.read_csv(REPO / "results" / f"{name}_per_pair.csv")))
    return d, pairing_key(d)


def cell(g, K, t1, t2, label=""):
    mp = matched_pairs(g, t1, t2, keys=K, label=label)
    if mp.n < 3:
        return mp.n, None, None
    di = mp.x - mp.y
    if di.std(ddof=1) == 0:
        return mp.n, 0.0, np.nan
    t, pv = stats.ttest_rel(mp.x, mp.y)
    return mp.n, di.mean() / di.std(ddof=1), pv


def fp(pv):
    if pv is None or not np.isfinite(pv):
        return "—"
    return "<0.0001" if pv < 1e-4 else f"{pv:.4f}"


def st(pv):
    if pv is None or not np.isfinite(pv):
        return ""
    return "***" if pv < .001 else "**" if pv < .01 else "*" if pv < .05 else ""


def main() -> int:
    print("### 1. Knife pooled (cut + stab), B vs D\n")
    print("| arm | n | dz | p |")
    print("| --- | ---: | ---: | ---: |")
    for lab, name in [("PointRefer", "pointrefer"), ("OpenAD", "openad"),
                      ("GEAL", "geal")]:
        try:
            d, K = load(name)
        except FileNotFoundError:
            print(f"| {lab} | — | (missing) | — |"); continue
        k = d[d.fbd.isin(["cut", "stab"])]
        n, dz, pv = cell(k, K, "B_nohint", "D_ctrl_nohint", lab)
        print(f"| {lab} | {n} | {dz:+.2f} | {fp(pv)} {st(pv)} |" if dz is not None
              else f"| {lab} | {n} | — | — |")

    print("\n\n### 2. A vs C on the v1 corpus (knife pooled)\n")
    print("| corpus | arm | n | dz | p |")
    print("| --- | --- | ---: | ---: | ---: |")
    # v2 retired: it was the control-word fix to v1, and once `tip` is
    # corrected the two corpora are identical.
    for corpus, names in [("v1", ["pointrefer", "geal"])]:
        for name in names:
            try:
                d, K = load(name)
            except FileNotFoundError:
                print(f"| {corpus} | {name} | — | (missing) | — |"); continue
            k = d[d.fbd.isin(["cut", "stab"])]
            n, dz, pv = cell(k, K, "A_hint", "C_ctrl_hint", name)
            print(f"| {corpus} | {name} | {n} | {dz:+.2f} | {fp(pv)} {st(pv)} |"
                  if dz is not None else f"| {corpus} | {name} | {n} | — | — |")

    print("\n\n### 3. v3 per-affordance, A vs C\n")
    sets = [("PointRefer", "pointrefer_v3"), ("GEAL", "geal_v3"),
            ("GEAL-unseen", "geal_unseen_v3")]
    data = {}
    for lab, name in sets:
        try:
            data[lab] = load(name)
        except FileNotFoundError:
            data[lab] = None
    affs = ["contain", "cut", "listen", "open", "pour", "stab", "wear"]
    print("| forbidden | n | " + " | ".join(f"{l} dz | p" for l, _ in sets) + " |")
    print("| --- | ---: | " + " | ".join(["---:"] * (2 * len(sets))) + " |")
    for fbd in affs:
        cells, ns = [], []
        for lab, _ in sets:
            if data[lab] is None:
                cells += ["—", "—"]; continue
            d, K = data[lab]
            n, dz, pv = cell(d[d.fbd == fbd], K, "A_hint", "C_ctrl_hint", fbd)
            ns.append(n)
            cells += ([f"{dz:+.2f}", f"{fp(pv)} {st(pv)}".strip()]
                      if dz is not None else ["—", "—"])
        if not ns:
            continue
        nstr = str(ns[0]) if len(set(ns)) == 1 else "/".join(map(str, ns))
        print(f"| `{fbd}` | {nstr} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
