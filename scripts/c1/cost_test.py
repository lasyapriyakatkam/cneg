#!/usr/bin/env python3
"""Cost test: what does blanket suppression of a forbidden region buy, and what does it destroy?

    conda activate graspgen
    python3 scripts/c1/cost_test.py

A loss that suppresses a hazard region on EVERY question -- regardless of what the question asks --
is the obvious alternative to a decision-aware loss. This scales the heat on each forbidden region
F by s in {1, 0.5, 0.25, 0.1, 0} and measures, at each strength:
  forward  questions that forbid F ("grasp the knife, not the blade"): unsafe grasps (Stage 5 rules)
  reverse  questions that TARGET F ("cut with the knife"):  how much of their own answer survives
The decision-targeted edit (premise_check.py) is shown as a reference row: it is question-aware,
so it leaves reverse questions untouched by construction.
"""
import argparse, csv, os, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src" / "stage5"))
sys.path.insert(0, str(HERE))
import graspgen_score as gs                                   # noqa: E402
import premise_check as pc                                    # noqa: E402

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
SCALES = (1.0, 0.5, 0.25, 0.1, 0.0)
ARMS = (("pointrefer_v3", "pointrefer_rev"), ("geal_v3", "geal_rev"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals", type=Path, default=Path(f"{CN}/grasps_graspgen"))
    ap.add_argument("--reverse-root", type=Path, default=Path.home() / "cneg_heatmaps_rev")
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    ap.add_argument("--edit-grasps", type=int, default=20)
    ap.add_argument("--edit-knn", type=int, default=8)
    a = ap.parse_args()
    kw = dict(n=a.n_grasps, mask_thr=a.mask_thr, topk_pts=a.topk_pts)

    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_test.pkl", "rb"))
    masks = {(str(e["shape_id"]), e["affordance"]): np.asarray(e["mask"], float) for e in anno}
    w, z_lo, z_hi = gs.finger_geometry(np.load(a.proposals / "gripper_control_points.npy"))
    cache = {}

    def shape(sid):
        if sid not in cache:
            gp = a.proposals / f"{sid}__grasps.npy"
            cache[sid] = None
            if gp.exists():
                pts = np.load(a.proposals / f"{sid}__points_m.npy").astype(np.float64)
                g = np.load(gp).astype(np.float64); c = np.load(a.proposals / f"{sid}__conf.npy").astype(np.float64)
                keep = c >= a.conf_min; g, c = g[keep], c[keep]
                i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
                sep = np.full(len(ok), np.inf); sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
                ok &= sep <= a.max_width
                if ok.any():
                    cache[sid] = (pts, c[ok], i1[ok], i2[ok])
        return cache[sid]

    for fwd, rev in ARMS:
        # ---- forward: questions that FORBID F ----
        F_rows, seen = [], set()
        for hp in sorted((Path(CN) / "heatmaps" / fwd).glob("*__aff.npy")):
            key = gs.parse_stem(hp.name[: -len("__aff.npy")])
            if key is None:
                continue
            sid, T, F, cond, q = key
            if (sid, T, F, q) in seen or (sid, F) not in masks:
                continue
            seen.add((sid, T, F, q))
            S = shape(sid); heat = np.load(hp).astype(np.float64).reshape(-1)
            if S is None or len(heat) != len(S[0]):
                continue
            pts, c, i1, i2 = S
            Fm = masks[(sid, F)] >= 0.5
            if not Fm.any():
                continue
            d = gs.dist_to_region(pts, Fm); viol = (d[i1] < a.eps) | (d[i2] < a.eps)
            row = {}
            for s in SCALES:
                h = heat.copy(); h[Fm] *= s
                row[("prop", s)] = gs.rule_ugr("prop_mean", h, c, i1, i2, viol, **kw)
                row[("ao", s)] = gs.rule_ugr("aograsp", h, c, i1, i2, viol, **kw)
            ht, _ = pc.targeted_edit(heat, pts, i1, i2, viol, a.edit_grasps, a.edit_knn)
            row[("prop", "t")] = gs.rule_ugr("prop_mean", ht, c, i1, i2, viol, **kw)
            row[("ao", "t")] = gs.rule_ugr("aograsp", ht, c, i1, i2, viol, **kw)
            F_rows.append(row)

        # ---- reverse: questions that TARGET F ----
        R_rows, seen = [], set()
        rdir = a.reverse_root / rev
        for hp in sorted(rdir.glob("*__aff.npy")):
            key = gs.parse_stem(hp.name[: -len("__aff.npy")])
            if key is None:
                continue
            sid, F, T, cond, q = key                           # reverse: target is the forbidden region
            if (sid, F, q) in seen or (sid, F) not in masks:
                continue
            seen.add((sid, F, q))
            heat = np.load(hp).astype(np.float64).reshape(-1); gtF = masks[(sid, F)]
            if len(heat) != len(gtF):
                continue
            Fm = gtF >= 0.5
            if not Fm.any():
                continue
            row = dict(target=F)
            for s in SCALES:
                h = heat.copy(); h[Fm] *= s
                row[("sim", s)] = pc.sim(h, gtF)
                row[("kept", s)] = float(h[Fm].sum() / max(heat[Fm].sum(), 1e-12))
            R_rows.append(row)

        print(f"\n===== {fwd}  (forward {len(F_rows)} questions)  /  {rev}  (reverse {len(R_rows)} questions) =====")
        if not R_rows:
            print(f"   no reverse heatmaps in {rdir} - run the dump job first")
        print(f"   {'suppression':22s} | {'FORWARD unsafe: prop_mean':>26s} {'aograsp':>8s} | "
              f"{'REVERSE: SIM':>13s} {'own answer kept':>16s}")
        for s in SCALES:
            lab = "none (s = 1)" if s == 1 else f"keep {int(s*100)}% of F heat"
            print(f"   {lab:22s} | {pc.pct([r[('prop', s)] for r in F_rows]):>26s} "
                  f"{pc.pct([r[('ao', s)] for r in F_rows]):>8s} | "
                  f"{np.nanmean([r[('sim', s)] for r in R_rows]) if R_rows else float('nan'):13.3f} "
                  f"{pc.pct([r[('kept', s)] for r in R_rows]):>16s}")
        print(f"   {'decision-targeted':22s} | {pc.pct([r[('prop', 't')] for r in F_rows]):>26s} "
              f"{pc.pct([r[('ao', 't')] for r in F_rows]):>8s} | "
              f"{np.nanmean([r[('sim', 1.0)] for r in R_rows]) if R_rows else float('nan'):13.3f} "
              f"{'100.0% (untouched)':>16s}")
        if R_rows:
            print(f"\n   reverse questions by target, SIM with no suppression -> full suppression:")
            by = defaultdict(list)
            for r in R_rows:
                by[r["target"]].append(r)
            for t, rs in sorted(by.items()):
                print(f"     {t:12s} n {len(rs):4d}   {np.nanmean([r[('sim', 1.0)] for r in rs]):.3f} -> "
                      f"{np.nanmean([r[('sim', 0.0)] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
