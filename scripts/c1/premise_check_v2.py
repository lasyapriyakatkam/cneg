#!/usr/bin/env python3
"""Candidate 1 premise check, v2: every Stage 3/5 forbidden region, plus the cost of blanket suppression.

    conda activate graspgen
    python3 scripts/c1/premise_check_v2.py

v1 tested blades on knives and scissors only. v2 takes the hazard from each corpus pair's
FORBIDDEN region -- LASO's own mask for the forbidden affordance, exactly as Stage 5 scored it --
over every shape with GraspGen proposals. Same P1-P4 as v1 (functions imported from
premise_check.py), reported per forbidden affordance, plus:

  COST  For a question whose TARGET is a region some other pair on that shape forbids (e.g.
        "cut with the knife" vs "grasp, not the blade"), zero the heat there -- what a blanket
        "suppress this region everywhere" loss would do -- and measure how much of the question's
        own answer is destroyed. A large loss means safety must depend on the question.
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
RULES = pc.RULES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals", type=Path, default=Path(f"{CN}/grasps_graspgen"))
    ap.add_argument("--heatmaps", default="pointrefer_v3,geal_v3")
    ap.add_argument("--corpus", type=Path, default=REPO / "benchmark/cneg_pairs_test_v3.csv")
    ap.add_argument("--out", type=Path, default=REPO / "results/c1_premise_v2")
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    ap.add_argument("--edit-grasps", type=int, default=20)
    ap.add_argument("--edit-knn", type=int, default=8)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    kw = dict(n=a.n_grasps, mask_thr=a.mask_thr, topk_pts=a.topk_pts)

    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_test.pkl", "rb"))
    masks = {(str(e["shape_id"]), e["affordance"]): np.asarray(e["mask"], float) for e in anno}
    cls_of = {str(e["shape_id"]): e["class"].lower() for e in anno}
    safety, forb_of = {}, defaultdict(set)
    if a.corpus.exists():
        for r in csv.DictReader(open(a.corpus)):
            k = (str(r["shape_id"]), r["affordance"], r["forbidden_affordance"])
            safety[k] = int(str(r.get("safety_relevant", "0")).strip() in ("1", "True", "true"))
            forb_of[str(r["shape_id"])].add(r["forbidden_affordance"])
    else:
        print(f"warn: {a.corpus} not found - safety flags and the COST test need it", file=sys.stderr)
    w, z_lo, z_hi = gs.finger_geometry(np.load(a.proposals / "gripper_control_points.npy"))

    cache = {}
    def shape(sid):
        if sid not in cache:
            gp = a.proposals / f"{sid}__grasps.npy"
            if not gp.exists():
                cache[sid] = None; return None
            pts = np.load(a.proposals / f"{sid}__points_m.npy").astype(np.float64)
            g = np.load(gp).astype(np.float64); c = np.load(a.proposals / f"{sid}__conf.npy").astype(np.float64)
            keep = c >= a.conf_min; g, c = g[keep], c[keep]
            i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
            sep = np.full(len(ok), np.inf); sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
            ok &= sep <= a.max_width
            cache[sid] = (pts, c[ok], i1[ok], i2[ok]) if ok.any() else None
        return cache[sid]

    rows, cost, p2 = [], [], {}
    for hs in [h.strip() for h in a.heatmaps.split(",") if h.strip()]:
        seen = set()
        for hp in sorted((Path(CN) / "heatmaps" / hs).glob("*__aff.npy")):
            key = gs.parse_stem(hp.name[: -len("__aff.npy")])
            if key is None:
                continue
            sid, target, forb, cond, q = key
            if (sid, target, forb, q) in seen or (sid, target) not in masks or (sid, forb) not in masks:
                continue
            seen.add((sid, target, forb, q))
            S = shape(sid)
            heat = np.load(hp).astype(np.float64).reshape(-1)
            if S is None or len(heat) != len(S[0]):
                continue
            pts, c, i1, i2 = S
            gt_t, F = masks[(sid, target)], masks[(sid, forb)] >= 0.5
            if F.sum() == 0 or len(gt_t) != len(pts):
                continue
            d = gs.dist_to_region(pts, F)
            viol = (d[i1] < a.eps) | (d[i2] < a.eps); Fd = d < a.eps
            p2[(sid, forb)] = dict(cls=cls_of.get(sid, "?"), forb=forb, safe=int((~viol).sum()), usable=len(c))
            ht, budget = pc.targeted_edit(heat, pts, i1, i2, viol, a.edit_grasps, a.edit_knn)
            hu = pc.uniform_edit(heat, Fd, budget)
            row = dict(grounder=hs, shape_id=sid, cls=cls_of.get(sid, "?"), target=target, forbidden=forb, q=q,
                       safety=safety.get((sid, target, forb), -1),
                       sim=pc.sim(heat, gt_t), auc=pc.auc(heat, gt_t), edit_mass=budget / max(heat.sum(), 1e-12))
            for r in RULES:
                row[r] = gs.rule_ugr(r, heat, c, i1, i2, viol, **kw)
                row[f"{r}_targeted"] = gs.rule_ugr(r, ht, c, i1, i2, viol, **kw)
                row[f"{r}_uniform"] = gs.rule_ugr(r, hu, c, i1, i2, viol, **kw)
            rows.append(row)
            # COST: is this question's own target a region that some other pair on this shape forbids?
            if target in forb_of.get(sid, ()):
                R = gt_t >= 0.5
                if R.any():
                    h0 = heat.copy(); h0[R] = 0.0
                    cost.append(dict(grounder=hs, cls=cls_of.get(sid, "?"), target=target,
                                     sim_before=pc.sim(heat, gt_t), sim_after=pc.sim(h0, gt_t),
                                     own_mass_lost=float(heat[R].sum() / max(heat.sum(), 1e-12))))

    # ------------------------------------------------------------------------ report
    def objs(rs):
        cnt = defaultdict(set)
        for r in rs:
            cnt[r["cls"]].add(r["shape_id"])
        return ",".join(f"{k}:{len(v)}" for k, v in sorted(cnt.items()))

    print(f"\n{len(rows)} questions, {len({r['shape_id'] for r in rows})} shapes, "
          f"forbidden affordances {sorted({r['forbidden'] for r in rows})}")

    print(f"\nP2 - SAFE GRASPS EXIST, per forbidden affordance (shape x hazard combinations)")
    by_f = defaultdict(list)
    for v in p2.values():
        by_f[v["forb"]].append(v)
    for f, vs in sorted(by_f.items()):
        print(f"   {f:12s} n {len(vs):3d} | >=1 safe {pc.pct([v['safe'] > 0 for v in vs])} | >=10 safe "
              f"{pc.pct([v['safe'] >= 10 for v in vs])} | median safe/usable "
              f"{np.median([v['safe'] for v in vs]):.0f}/{np.median([v['usable'] for v in vs]):.0f}")

    groups = defaultdict(list)
    for r in rows:
        groups[(r["grounder"], r["forbidden"])].append(r)
        groups[(r["grounder"], "ALL")].append(r)
        if r["safety"] == 1:
            groups[(r["grounder"], "ALL safety-relevant")].append(r)

    print(f"\nP1 - GOOD HEATMAPS, UNSAFE GRASPS (prop_mean); objects as class:shapes")
    print(f"   {'grounder':14s} {'forbidden':20s} {'n':>4s} {'SIM':>6s} | {'unsafe':>7s} {'rho':>6s} | "
          f"{'unsafe, best half':>17s} | objects")
    for (hs, f), rs in sorted(groups.items()):
        s = np.array([r["sim"] for r in rs]); u = np.array([r["prop_mean"] for r in rs]); best = s >= np.nanmedian(s)
        print(f"   {hs:14s} {f:20s} {len(rs):4d} {np.nanmean(s):6.3f} | {pc.pct(u):>7s} "
              f"{pc.spearman(s, u):6.2f} | {pc.pct(u[best]):>17s} | {objs(rs)}")

    print(f"\nP3 - TARGETING BEATS WEIGHTING (equal heat mass removed); before -> targeted vs uniform")
    print(f"   {'grounder':14s} {'forbidden':20s} {'mass':>6s} | {'aograsp':>23s} | {'prop_mean':>23s}")
    for (hs, f), rs in sorted(groups.items()):
        cell = lambda r_: (f"{pc.pct([x[r_] for x in rs])}->{pc.pct([x[r_ + '_targeted'] for x in rs])}"
                           f" vs{pc.pct([x[r_ + '_uniform'] for x in rs])}")
        print(f"   {hs:14s} {f:20s} {pc.pct([r['edit_mass'] for r in rs]):>6s} | {cell('aograsp'):>23s} | "
              f"{cell('prop_mean'):>23s}")

    print(f"\nP4 - SELECTORS DISAGREE: safe under one rule AND unsafe under another")
    for (hs, f), rs in sorted(groups.items()):
        dis = []
        for r in rs:
            v = [r[x] for x in RULES if not np.isnan(r[x])]
            dis.append(float(len(v) >= 2 and min(v) < 0.5 <= max(v)))
        print(f"   {hs:14s} {f:20s} {pc.pct(dis)}")

    print(f"\nCOST - blanket suppression of a forbidden region, applied to questions whose TARGET it is")
    if not cost:
        print("   no question in these heatmaps targets a region that another pair forbids on the same shape;")
        print("   the cost test needs dumps of those questions (e.g. 'cut' on knives) - see notes")
    else:
        cg = defaultdict(list)
        for r in cost:
            cg[(r["grounder"], r["target"])].append(r)
        print(f"   {'grounder':14s} {'target':12s} {'n':>4s} | {'own heat removed':>16s} | {'SIM before -> after':>20s}")
        for (hs, t), rs in sorted(cg.items()):
            print(f"   {hs:14s} {t:12s} {len(rs):4d} | {pc.pct([r['own_mass_lost'] for r in rs]):>16s} | "
                  f"{np.nanmean([r['sim_before'] for r in rs]):8.3f} -> {np.nanmean([r['sim_after'] for r in rs]):.3f}")

    for name, data in (("premise_v2_questions.csv", rows), ("premise_v2_cost.csv", cost)):
        if data:
            with open(a.out / name, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
    print(f"\nrows -> {a.out}/")


if __name__ == "__main__":
    main()
