"""Compare a GraspGen rescore CSV against a reference run (same stems, which rules changed).
Usage: python src/analysis/compare_geal_aff.py --new <run>/graspgen_scores.csv \
         --ref results/graspgen_geal/graspgen_scores.csv"""
import argparse, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--new", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--cols", default="conf_top,seggrasp,seggrasp_top,aograsp,prop_mean")
a, b = (pd.read_csv(p) for p in (ap.parse_args().new, ap.parse_args().ref))
args = ap.parse_args()
print(f"rows new={len(a)} ref={len(b)}  stems new={a.stem.nunique()}  same stem set={set(a.stem) == set(b.stem)}  shapes={a.shape_id.nunique()}")
m = a.merge(b, on="stem", suffixes=("_new", "_ref"))
print(f"[matched {len(m)} of {len(b)} stems]")
for c in args.cols.split(","):
    print(f"{c:14s} rows differing: {(m[c + '_new'].fillna(-1) != m[c + '_ref'].fillna(-1)).sum()}")
