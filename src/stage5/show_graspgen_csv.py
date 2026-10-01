import csv, sys
from collections import defaultdict
import numpy as np
from scipy.stats import ttest_rel
RULES = ("conf_top", "seggrasp", "seggrasp_top", "aograsp", "prop_mean")
rows = list(csv.DictReader(open(sys.argv[1])))
by = defaultdict(dict)
for r in rows:
    by[(r["shape_id"], r["target"], r["forbidden"], r["q"])][r["cond"]] = r
paired = [(v["A"], v["C"]) for v in by.values() if "A" in v and "C" in v]
print(f"{len(rows)} rows, {len(paired)} A-C pairs")
for f in sorted({a["forbidden"] for a, _ in paired}):
    print(f"\n{f}\n  {'rule':12s} {'n':>4s} {'UGR A':>7s} {'UGR C':>7s} {'A-C':>8s} {'p':>8s}  no-grasp")
    for rn in RULES:
        xs = [(float(a[rn]), float(c[rn])) for a, c in paired if a["forbidden"] == f]
        nog = sum(1 for a, c in xs if not (np.isfinite(a) and np.isfinite(c)))
        xs = [(a, c) for a, c in xs if np.isfinite(a) and np.isfinite(c)]
        if not xs:
            print(f"  {rn:12s}    0       --      --       --       --  {nog}"); continue
        A = np.array([a for a, _ in xs]); C = np.array([c for _, c in xs])
        p = float(ttest_rel(A, C).pvalue) if len(xs) > 2 and np.std(A - C) > 0 else float("nan")
        print(f"  {rn:12s} {len(xs):4d} {A.mean():7.4f} {C.mean():7.4f} {A.mean()-C.mean():+8.4f} {p:8.4f}  {nog}")
