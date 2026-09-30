#!/usr/bin/env python3
"""Run the five selector modes on real Stage 5 heatmaps.

    conda activate cneg_metrics
    export CNEG=/scratch/katkam_l_neu/cneg
    python3 selector_sensitivity_run.py \
        --data $CNEG/data/LASO_dataset --split test \
        --heatmaps $CNEG/heatmaps/pointrefer_v3 \
        --pairs $CNEG/benchmark/cneg_pairs_test_v3.csv \
        --out $CNEG/results/selector_sensitivity --limit 20      # smoke test first

Everything that defines a grasp is IMPORTED from make_grasps.py -- to_metres,
estimate_normals, the gripper widths, the object lookup -- so this reuses the
pipeline's own geometry rather than a copy of it.

REPRODUCTION GATE. Before any other mode is interpreted, rank200 must reproduce
the published Stage 5 UGR. This script computes it two ways, because the
definition of "pair is unsafe" is not visible from make_grasps.py:
    any   -- unsafe if ANY of the n_grasps grasps puts a jaw within eps
    top1  -- unsafe if the TOP-ranked grasp does
Whichever matches the published table is the Stage 5 definition; the other
modes are then reported under that same definition. If neither matches, STOP:
the reimplementation differs from the pipeline and nothing else is comparable.

Pairing A (real negation) against C (control) uses the key
(shape_id, target, forbidden, question_idx) and RAISES on duplicates -- the
same rule src/analysis/pairing.py enforces, after that bug class recurred four
times.
"""
from __future__ import annotations
import argparse, csv, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

# Published Stage 5, PointRefer v3 (corrected object scale + antipodal)
PUBLISHED = {"contain": (213, 0.0939, 0.1080), "open": (192, 0.1458, 0.1146),
             "pour": (211, 0.0995, 0.1232), "cut": (63, 0.0, 0.0), "stab": (69, 0.0, 0.0)}


def import_pipeline(repo: Path):
    for p in (repo / "src", repo / "src" / "stage5"):
        sys.path.insert(0, str(p))
    import make_grasps as mg
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import selector_sensitivity as ss
    return mg, ss


def parse_stem(stem):
    sid, rest = stem.split("__", 1)
    parts = rest.split("-")
    if len(parts) != 4 or not parts[3].startswith("q"):
        return None
    target, forbidden, typ, q = parts
    return sid, target, forbidden, typ[0], int(q[1:])


def stats_for(ss, pts, heat, N, F, mg, eps, n_grasps):
    """selector_stats, plus the top-1 variant of the rank modes."""
    res = ss.selector_stats(pts, heat, N, F, eps=eps, n_grasps=n_grasps,
                            min_width=mg.GRIPPER_MIN_WIDTH_M,
                            max_width=mg.GRIPPER_MAX_WIDTH_M)
    dF = ss.dist_to_region(pts, F)
    for mode, tm in (("rank200", 200), ("rankall", len(pts))):
        gi, gj, smin, _ = ss.antipodal_pairs(pts, heat, N, top_m=tm,
                                             min_width=mg.GRIPPER_MIN_WIDTH_M,
                                             max_width=mg.GRIPPER_MAX_WIDTH_M,
                                             antipodal_deg=30.0)
        if len(gi):
            k = int(np.argmax(smin))
            res[mode]["ugr_top1"] = float((dF[gi[k]] < eps) or (dF[gj[k]] < eps))
        else:
            res[mode]["ugr_top1"] = np.nan
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.expanduser("~/cneg-release"), type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--heatmaps", required=True, type=Path)
    ap.add_argument("--pairs", type=Path, nargs="*", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mg, ss = import_pipeline(args.repo)
    obj_map = mg.load_object_map(args.pairs) if args.pairs else {}
    objects = mg.load_objects(args.data, args.split, "laso")
    negs = sorted(args.heatmaps.glob("*__neg.npy"))
    if args.limit:
        negs = negs[: args.limit]
    print(f"[data] {len(objects)} shapes   [heat] {len(negs)} negated heatmaps")
    args.out.mkdir(parents=True, exist_ok=True)

    rows, seen, skipped = [], set(), defaultdict(int)
    for k, npth in enumerate(negs, 1):
        stem = npth.name[: -len("__neg.npy")]
        key = parse_stem(stem)
        if key is None:
            skipped["unparsed stem"] += 1; continue
        sid, target, forbidden, cond, q = key
        if (sid, target, forbidden, q, cond) in seen:
            raise SystemExit(f"DUPLICATE pairing key for {stem} -- stop")
        seen.add((sid, target, forbidden, q, cond))
        if sid not in objects:
            skipped["shape not in split"] += 1; continue
        gtp = args.heatmaps / f"{stem}__gt.npy"
        if not gtp.exists():
            skipped["no __gt.npy"] += 1; continue

        obj = ""
        mp = args.heatmaps / f"{stem}__meta.json"
        if mp.exists():
            try:
                obj = json.load(open(mp)).get("object", "") or ""
            except (json.JSONDecodeError, OSError):
                obj = ""
        obj = obj or obj_map.get(sid, "")
        if not obj:
            skipped["no object -> no scale"] += 1; continue

        pts = mg.as_n3(objects[sid])
        heat = np.load(npth).astype(np.float64).reshape(-1)
        F = np.load(gtp).reshape(-1) >= 0.5
        if len(heat) != len(pts) or len(F) != len(pts):
            skipped["size mismatch"] += 1; continue
        pts_m, _ = mg.to_metres(pts, obj)
        N = mg.estimate_normals(pts_m)

        res = stats_for(ss, pts_m, heat, N, F, mg, args.eps, args.n_grasps)
        row = dict(stem=stem, shape_id=sid, target=target, forbidden=forbidden,
                   cond=cond, q=q)
        for m, r in res.items():
            row[f"{m}_q"] = r["q"]; row[f"{m}_ugr"] = r["ugr"]
            row[f"{m}_npairs"] = r["n_pairs"]
            if "ugr_top1" in r:
                row[f"{m}_ugr_top1"] = r["ugr_top1"]
        rows.append(row)
        if k % 100 == 0:
            print(f"  {k}/{len(negs)}")

    out_csv = args.out / "selector_sensitivity.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {out_csv}")
    for why, n in skipped.items():
        print(f"  skipped {n}: {why}")

    # ---- pair A against C ---------------------------------------------------
    by = defaultdict(dict)
    for r in rows:
        by[(r["shape_id"], r["target"], r["forbidden"], r["q"])][r["cond"]] = r
    paired = [(v["A"], v["C"]) for v in by.values() if "A" in v and "C" in v]
    print(f"\n[pairs] {len(paired)} A-C pairs")

    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None

    def summarise(col, fbd):
        xs = [(a[col], c[col]) for a, c in paired if a["forbidden"] == fbd]
        xs = [(a, c) for a, c in xs if np.isfinite(a) and np.isfinite(c)]
        if not xs:
            return None
        A = np.array([a for a, _ in xs]); C = np.array([c for _, c in xs])
        p = float("nan")
        if ttest_rel and len(xs) > 2 and np.std(A - C) > 0:
            p = float(ttest_rel(A, C).pvalue)
        return len(xs), A.mean(), C.mean(), A.mean() - C.mean(), p

    fbds = sorted({a["forbidden"] for a, _ in paired})

    # ---- 1. reproduction gate ---------------------------------------------
    print("\n=== 1. REPRODUCTION GATE: rank200 vs published Stage 5 ===")
    print(f"{'forbidden':9s} {'published A/C':>16s}  {'any-of-10 A/C':>16s}  {'top-1 A/C':>16s}")
    agree = {"ugr": 0, "ugr_top1": 0}; checked = 0
    for f in fbds:
        if f not in PUBLISHED:
            continue
        pn, pa, pc = PUBLISHED[f]
        cells = []
        for col in ("ugr", "ugr_top1"):
            s = summarise(f"rank200_{col}", f)
            if s is None:
                cells.append("        --      "); continue
            n, a, c, _, _ = s
            if abs(a - pa) < 0.002 and abs(c - pc) < 0.002:
                agree[col] += 1
            cells.append(f"{a:.4f}/{c:.4f} n={n}")
        checked += 1
        print(f"{f:9s} {pa:.4f}/{pc:.4f} n={pn:<3d}  {cells[0]:>16s}  {cells[1]:>16s}")
    if not args.limit:
        best = max(agree, key=agree.get)
        if agree[best] < checked:
            print(f"\n!! NEITHER definition reproduces all {checked} published rows "
                  f"(any-of-10 {agree['ugr']}, top-1 {agree['ugr_top1']}). "
                  "Do not interpret the other modes until this is resolved.")
            definition = None
        else:
            definition = best
            print(f"\nreproduced with the '{'any-of-10' if best == 'ugr' else 'top-1'}' definition")
    else:
        definition = "ugr"
        print("\n(--limit set: gate not decisive on a partial run)")

    # ---- 2. every mode, A vs C ---------------------------------------------
    if definition is not None:
        print("\n=== 2. UGR by selector mode, real negation (A) vs control (C) ===")
        for f in fbds:
            print(f"\n{f}")
            print(f"  {'mode':10s} {'n':>4s} {'UGR A':>7s} {'UGR C':>7s} {'A-C':>8s} {'p':>8s}")
            for m in ss.MODES:
                col = (f"{m}_ugr_top1" if (definition == "ugr_top1" and m.startswith("rank"))
                       else f"{m}_ugr")
                s = summarise(col, f)
                if s:
                    n, a, c, dlt, p = s
                    print(f"  {m:10s} {n:4d} {a:7.4f} {c:7.4f} {dlt:+8.4f} {p:8.4f}")
        print("\nuniform ignores the heatmap: its A and C must match. Its level is the")
        print("NATURAL contact rate -- near zero means a floor effect for that affordance.")


if __name__ == "__main__":
    main()
