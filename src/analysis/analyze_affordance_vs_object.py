#!/usr/bin/env python3
"""Is negation attraction a property of the AFFORDANCE or of the OBJECT?

Six hypotheses for the mug anomaly have been eliminated (notes section 10):
mask overlap, spatial proximity, part-word ambiguity, a contaminated control,
per-affordance question count, and object-generality. Every one died on the same
FOUR forbidden affordances (cut, stab, pour, open) -- too few conditions to
separate anything.

The v3 corpus fixes that. `contain` now appears in SEVEN combinations across SIX
objects with ONE part word ("inside"), and `pour` in FIVE combinations across
five. For the first time the two variables can be crossed:

    same affordance, different objects  -> is the effect the AFFORDANCE?
    same object, different affordances  -> is the effect the OBJECT?

    python3 analyze_affordance_vs_object.py results/pointrefer_v3/per_pair.csv
    python3 analyze_affordance_vs_object.py A.csv B.csv --labels seen unseen
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats

from pairing import matched_pairs

# This script's key ALREADY included `target` and so was not affected by the
# slot-omission bug; it shares the dedup fix. Local CANON is retained because
# this script uses "C_ctrl" rather than pairing.CANON's "C_ctrl_hint".
CANON = {
    "A_redundant": "A_hint", "A_hint": "A_hint",
    "B_informative": "B_nohint", "B_nohint": "B_nohint",
    "C_control": "C_ctrl", "C_control_hint": "C_ctrl",
    "D_control_nohint": "D_ctrl_nohint",
}


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    p = d.affordance.str.split("-")
    # stem: {shape}__{target}-{forbidden}-{pair_type}-q{idx}
    d["target"] = p.str[0]
    d["fbd"] = p.str[1]
    d["ptype"] = p.str[2].map(lambda x: CANON.get(x, x))
    q = p.str[3].fillna("q0").astype(str).str.lstrip("q")
    d["qidx"] = pd.to_numeric(q, errors="coerce").fillna(0).astype(int)
    if "object" not in d.columns:
        # LEGACY PATH. run_eval.py now writes `object` as a real column; this
        # only runs for CSVs produced before that change.
        #
        # This used to pick whichever corpus had the most shape_id overlap.
        # That is a guess, and it guessed wrong once: it joined OpenAD results
        # against the LASO corpus, silently dropped 972 rows, and produced a
        # `contain` table that was nearly written into the thesis. Shape_id
        # overlap cannot discriminate -- several corpora share shape_ids and
        # score 100%. So a partial match is now FATAL rather than a warning.
        import glob, os
        cn = os.environ.get("CNEG", "")
        cand = sorted(glob.glob(f"{cn}/data/cneg_pairs_*v3*.csv"))
        want = set(d.shape_id.astype(str))
        best, best_hit = None, -1
        for c in cand:
            try:
                ids = set(pd.read_csv(c, usecols=["shape_id"]).shape_id.astype(str))
            except Exception:
                continue
            hit = len(want & ids)
            if hit > best_hit:
                best, best_hit = c, hit
        if not best:
            raise SystemExit(
                "no `object` column and no pairs CSV found. Re-run run_eval.py "
                "with --pairs so the column is written, or set CNEG.")
        print(f"  [legacy object recovery from {os.path.basename(best)}: "
              f"matched {best_hit} of {len(want)} shape_ids]")
        pr = pd.read_csv(best, usecols=["shape_id", "object"]).drop_duplicates("shape_id")
        d = d.merge(pr, on="shape_id", how="left")
        miss = int(d.object.isna().sum())
        if miss:
            raise SystemExit(
                f"!! {miss} of {len(d)} rows got no object from "
                f"{os.path.basename(best)}.\n"
                "!! A PARTIAL join means the wrong corpus was chosen -- this is\n"
                "!! exactly the failure that dropped 972 rows once before.\n"
                "!! Re-run run_eval.py with the correct --pairs so `object` is\n"
                "!! written into per_pair.csv and no guessing is needed.")
    return d


def paired(g: pd.DataFrame, t1: str, t2: str, col: str = "delta_f"):
    """Return (n, mean diff, dz, p) for a matched-pair comparison."""
    keys = ["shape_id", "object", "target", "fbd", "qidx"]
    mp = matched_pairs(g, t1, t2, col=col, keys=keys, label="affordance-vs-object")
    if mp.n < 4:
        return mp.n, np.nan, np.nan, np.nan
    x, y = mp.x, mp.y
    diff = x - y
    if diff.std(ddof=1) == 0:
        return mp.n, float(diff.mean()), 0.0, np.nan
    t, pv = stats.ttest_rel(x, y)
    return mp.n, float(diff.mean()), float(diff.mean() / diff.std(ddof=1)), float(pv)


def stars(p):
    if not np.isfinite(p):
        return "   "
    return "***" if p < .001 else "** " if p < .01 else "*  " if p < .05 else "   "


def report(d: pd.DataFrame, label: str = ""):
    hdr = f"  [{label}]" if label else ""
    print("=" * 78)
    print(f"1. SAME AFFORDANCE, DIFFERENT OBJECTS{hdr}")
    print("   If the effect belongs to the affordance, a row should be")
    print("   consistent across objects. If it belongs to the object, not.")
    print("=" * 78)
    for fbd in sorted(d.fbd.unique()):
        sub = d[d.fbd == fbd]
        objs = sorted(sub.object.unique())
        if len(objs) < 2:
            continue
        print(f"\n  forbidden = {fbd}   ({len(objs)} objects)")
        print(f"    {'object':10s}{'target':12s}{'n':>5s}{'dz':>8s}{'p':>10s}")
        dzs = []
        for obj in objs:
            for tgt in sorted(sub[sub.object == obj].target.unique()):
                g = sub[(sub.object == obj) & (sub.target == tgt)]
                n, diff, dz, pv = paired(g, "A_hint", "C_ctrl")
                if not np.isfinite(dz):
                    print(f"    {obj:10s}{tgt:12s}{n:>5d}{'--':>8s}{'--':>10s}")
                    continue
                dzs.append(dz)
                print(f"    {obj:10s}{tgt:12s}{n:>5d}{dz:>8.2f}{pv:>10.4g} "
                      f"{stars(pv)}")
        if len(dzs) >= 2:
            print(f"    {'':22s}{'spread':>5s}  dz range "
                  f"{min(dzs):+.2f} to {max(dzs):+.2f}   "
                  f"sd {np.std(dzs):.2f}")

    print("\n" + "=" * 78)
    print(f"2. SAME OBJECT, DIFFERENT AFFORDANCES{hdr}")
    print("   The complementary cut. A column consistent within an object")
    print("   but varying across objects points the other way.")
    print("=" * 78)
    for obj in sorted(d.object.unique()):
        sub = d[d.object == obj]
        if sub.fbd.nunique() < 2:
            continue
        print(f"\n  object = {obj}")
        print(f"    {'forbidden':12s}{'target':12s}{'n':>5s}{'dz':>8s}{'p':>10s}")
        for fbd in sorted(sub.fbd.unique()):
            for tgt in sorted(sub[sub.fbd == fbd].target.unique()):
                g = sub[(sub.fbd == fbd) & (sub.target == tgt)]
                n, diff, dz, pv = paired(g, "A_hint", "C_ctrl")
                cell = (f"{dz:>8.2f}{pv:>10.4g} {stars(pv)}"
                        if np.isfinite(dz) else f"{'--':>8s}{'--':>10s}")
                print(f"    {fbd:12s}{tgt:12s}{n:>5d}{cell}")

    # variance decomposition -- crude but it is the actual question
    print("\n" + "=" * 78)
    print(f"3. WHICH VARIABLE EXPLAINS MORE?{hdr}")
    print("=" * 78)
    rows = []
    for (obj, tgt, fbd), g in d.groupby(["object", "target", "fbd"]):
        n, diff, dz, pv = paired(g, "A_hint", "C_ctrl")
        if np.isfinite(dz):
            rows.append(dict(object=obj, target=tgt, fbd=fbd, n=n, dz=dz))
    if len(rows) < 4:
        print("  too few estimable cells")
        return
    r = pd.DataFrame(rows)
    tot = r.dz.var(ddof=1)
    wa = r.groupby("fbd").dz.transform("mean")
    wo = r.groupby("object").dz.transform("mean")
    print(f"  {len(r)} cells, total variance in dz: {tot:.4f}")
    print(f"  variance of per-AFFORDANCE means : {r.groupby('fbd').dz.mean().var(ddof=1):.4f}"
          f"  ({r.fbd.nunique()} affordances)")
    print(f"  variance of per-OBJECT means     : {r.groupby('object').dz.mean().var(ddof=1):.4f}"
          f"  ({r.object.nunique()} objects)")
    print(f"  residual after removing affordance means: {(r.dz - wa).var(ddof=1):.4f}")
    print(f"  residual after removing object means    : {(r.dz - wo).var(ddof=1):.4f}")
    print("\n  The SMALLER residual identifies the variable that explains more.")
    print("  Both large and similar => neither, and the effect is per-cell.")

    print("\n  per-affordance means:")
    for k, v in r.groupby("fbd").dz.agg(["mean", "count"]).iterrows():
        print(f"    {k:12s} dz {v['mean']:+.2f}  ({int(v['count'])} cells)")
    print("  per-object means:")
    for k, v in r.groupby("object").dz.agg(["mean", "count"]).iterrows():
        print(f"    {k:12s} dz {v['mean']:+.2f}  ({int(v['count'])} cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--safety-only", action="store_true")
    ap.add_argument("--exclude-contact", action="store_true",
                    help="drop earphone/hat, whose negation names a BODY part")
    args = ap.parse_args()

    labels = args.labels or [""] * len(args.csvs)
    for path, lab in zip(args.csvs, labels):
        d = load(path)
        if args.safety_only and "safety_relevant" in d.columns:
            d = d[d.safety_relevant == 1]
        if args.exclude_contact:
            d = d[~d.object.isin(["earphone", "hat"])]
        print(f"\n### {path}  ({len(d)} rows, "
              f"{d.groupby(['object','target','fbd']).ngroups} cells)")
        report(d, lab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
