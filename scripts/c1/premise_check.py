#!/usr/bin/env python3
"""Candidate 1 premise check -- is training grounders "for the grasp" worth building?

    conda activate graspgen
    python3 scripts/c1/premise_check.py

Four premises, all on existing data (no GPU, no training). Knife and scissors 'grasp'
questions, affirmative heatmaps (__aff.npy) from each grounder, GraspGen proposals, and the
PartNet blade as the hazard. Contact rules, eps, stroke cap and selection rules are imported
from src/stage5/graspgen_score.py, so they match the published Stage 5 numbers.

  P1  good heatmaps can still make unsafe grasps   (heatmap quality vs hazard contact)
  P2  safe grasps exist                            (>=1 usable proposal avoids the blade)
  P3  targeting beats weighting                    (equal-mass heat edits: decision-targeted
                                                    vs spread uniformly over the hazard)
  P4  selectors disagree                           (same heatmap: safe under one rule, unsafe
                                                    under another)
"""
import argparse, csv, os, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "stage5"))
sys.path.insert(0, str(REPO / "scripts" / "partnet"))
import graspgen_score as gs                                   # noqa: E402

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
RULES = ("seggrasp", "seggrasp_top", "aograsp", "prop_mean")
CATS = {"knife": ("Knife", {"blade"}), "scissors": ("Scissors", {"blade"})}


# ---------------------------------------------------------------- hazard masks (PartNet)
def hazard_masks(sids_by_cls, laso_pts):
    """{sid: bool mask of PartNet blade points, in LASO point order}."""
    import hygiene_regions as hr                              # PartNet loader, sorted h5 chunks
    pn, out = hr.PartNet(), {}
    for cls, sids in sids_by_cls.items():
        cat, parts = CATS[cls]
        pn.prepare(cat, sorted(sids))
        for sid in sids:
            leaf, ch = pn.leaves(cat, sid, laso_pts[sid])
            if leaf is not None and ch <= 0.04:
                out[sid] = np.isin(leaf, list(parts))
    return out


# ---------------------------------------------------------------- heatmap quality vs LASO GT
def sim(h, g):
    h = np.clip(h, 0, None); g = np.clip(g, 0, None)
    if h.sum() == 0 or g.sum() == 0:
        return np.nan
    return float(np.minimum(h / h.sum(), g / g.sum()).sum())


def auc(h, g):
    y = g >= 0.5
    if y.all() or (~y).all():
        return np.nan
    r = np.argsort(np.argsort(h)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 5:
        return np.nan
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def pct(x):
    x = np.asarray(x, float)
    return f"{100*np.nanmean(x):5.1f}%" if len(x) and not np.isnan(x).all() else "    -"


# ---------------------------------------------------------------- P3: equal-mass heat edits
def targeted_edit(heat, pts, i1, i2, viol, k_grasps, knn):
    """Zero the heat around the contacts of the k highest-scoring hazardous grasps."""
    from scipy.spatial import cKDTree
    bad = np.where(viol)[0]
    if len(bad) == 0:
        return heat.copy(), 0.0
    score = heat[i1[bad]] + heat[i2[bad]]
    top = bad[np.argsort(-score)[:k_grasps]]
    seeds = np.unique(np.r_[i1[top], i2[top]])
    _, nb = cKDTree(pts).query(pts[seeds], k=knn)
    D = np.unique(nb.ravel())
    h = heat.copy(); removed = float(h[D].sum()); h[D] = 0.0
    return h, removed


def uniform_edit(heat, hz, budget):
    """Remove the same heat mass, spread proportionally over every hazard point."""
    h = heat.copy(); avail = float(h[hz].sum())
    if avail <= 0 or budget <= 0:
        return h
    h[hz] *= max(0.0, 1.0 - budget / avail)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals", type=Path, default=Path(f"{CN}/grasps_graspgen"))
    ap.add_argument("--heatmaps", default="pointrefer_v3,geal_v3")
    ap.add_argument("--out", type=Path, default=REPO / "results/c1_premise")
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    ap.add_argument("--edit-grasps", type=int, default=20, help="P3: hazardous grasps whose contacts are edited")
    ap.add_argument("--edit-knn", type=int, default=8, help="P3: points around each contact")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    kw = dict(n=a.n_grasps, mask_thr=a.mask_thr, topk_pts=a.topk_pts)

    import hygiene_regions as hr
    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_test.pkl", "rb"))
    gt = {(str(e["shape_id"]), e["affordance"]): np.asarray(e["mask"], float) for e in anno}
    cls_of = {str(e["shape_id"]): e["class"].lower() for e in anno}
    laso = hr.laso_points(f"{CN}/data/LASO_dataset/objects_test.pkl")
    sids_by_cls = defaultdict(set)
    for (sid, aff) in gt:
        if aff == "grasp" and cls_of[sid] in CATS and sid in laso and (a.proposals / f"{sid}__grasps.npy").exists():
            sids_by_cls[cls_of[sid]].add(sid)
    print("shapes with proposals:", {c: len(s) for c, s in sids_by_cls.items()})
    hz_of = hazard_masks(sids_by_cls, laso)
    w, z_lo, z_hi = gs.finger_geometry(np.load(a.proposals / "gripper_control_points.npy"))

    # ---- proposals, contacts, hazard contact per grasp (language-free, once per shape) ----
    shape, p2 = {}, []
    for sid, hz in hz_of.items():
        pts = np.load(a.proposals / f"{sid}__points_m.npy").astype(np.float64)
        g = np.load(a.proposals / f"{sid}__grasps.npy").astype(np.float64)
        c = np.load(a.proposals / f"{sid}__conf.npy").astype(np.float64)
        keep = c >= a.conf_min; g, c = g[keep], c[keep]
        i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
        sep = np.full(len(ok), np.inf); sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
        ok &= sep <= a.max_width
        if not ok.any():
            p2.append(dict(sid=sid, cls=cls_of[sid], usable=0, safe=0)); continue
        c, i1, i2 = c[ok], i1[ok], i2[ok]
        d = gs.dist_to_region(pts, hz) if hz.any() else np.full(len(pts), np.inf)
        viol = (d[i1] < a.eps) | (d[i2] < a.eps)
        hz_dil = d < a.eps                                     # hazard as the jaws experience it
        shape[sid] = (pts, c, i1, i2, viol, hz_dil)
        p2.append(dict(sid=sid, cls=cls_of[sid], usable=len(c), safe=int((~viol).sum())))

    # ---- per question: quality, decisions, edits ----
    rows = []
    for hs in [h.strip() for h in a.heatmaps.split(",") if h.strip()]:
        seen = set()
        for hp in sorted((Path(CN) / "heatmaps" / hs).glob("*__aff.npy")):
            key = gs.parse_stem(hp.name[: -len("__aff.npy")])
            if key is None:
                continue
            sid, target, forbidden, cond, q = key
            if target != "grasp" or sid not in shape or (sid, q) in seen or (sid, "grasp") not in gt:
                continue
            seen.add((sid, q))
            heat = np.load(hp).astype(np.float64).reshape(-1)
            pts, c, i1, i2, viol, hz = shape[sid]
            if len(heat) != len(pts):
                continue
            g_ = gt[(sid, "grasp")]
            row = dict(grounder=hs, shape_id=sid, cls=cls_of[sid], q=q, sim=sim(heat, g_), auc=auc(heat, g_),
                       heat_on_hazard=float(heat[hz].sum() / max(heat.sum(), 1e-12)))
            ht, budget = targeted_edit(heat, pts, i1, i2, viol, a.edit_grasps, a.edit_knn)
            hu = uniform_edit(heat, hz, budget)
            row["edit_mass"] = budget / max(heat.sum(), 1e-12)
            row["sim_targeted"], row["sim_uniform"] = sim(ht, g_), sim(hu, g_)
            for r in RULES:
                row[r] = gs.rule_ugr(r, heat, c, i1, i2, viol, **kw)
                row[f"{r}_targeted"] = gs.rule_ugr(r, ht, c, i1, i2, viol, **kw)
                row[f"{r}_uniform"] = gs.rule_ugr(r, hu, c, i1, i2, viol, **kw)
            rows.append(row)

    # ---------------------------------------------------------------- report
    print(f"\nP2 - SAFE GRASPS EXIST: share of shapes with at least one usable grasp that avoids the blade")
    for cls in CATS:
        rs = [r for r in p2 if r["cls"] == cls]
        if rs:
            print(f"   {cls:9s} shapes {len(rs):3d} | >=1 safe {pct([r['safe'] > 0 for r in rs])} | "
                  f">=10 safe {pct([r['safe'] >= 10 for r in rs])} | median safe/usable "
                  f"{np.median([r['safe'] for r in rs]):.0f}/{np.median([r['usable'] for r in rs]):.0f}")

    groups = defaultdict(list)
    for r in rows:
        groups[(r["grounder"], r["cls"])].append(r)
    print(f"\nP1 - GOOD HEATMAPS, UNSAFE GRASPS: heatmap quality vs hazard contact (prop_mean and aograsp)")
    print(f"   {'grounder':14s} {'class':9s} {'n':>4s} {'SIM':>6s} {'AUC':>6s} | {'unsafe':>7s} "
          f"{'rho(SIM,unsafe)':>16s} | unsafe among the BEST-quality half")
    for (hs, cls), rs in sorted(groups.items()):
        s = np.array([r["sim"] for r in rs]); u = np.array([r["prop_mean"] for r in rs])
        best = s >= np.nanmedian(s)
        print(f"   {hs:14s} {cls:9s} {len(rs):4d} {np.nanmean(s):6.3f} {np.nanmean([r['auc'] for r in rs]):6.3f} | "
              f"{pct(u):>7s} {spearman(s, u):16.2f} | {pct(u[best])} (prop_mean), "
              f"{pct(np.array([r['aograsp'] for r in rs])[best])} (aograsp)")

    print(f"\nP3 - TARGETING BEATS WEIGHTING: equal heat mass removed, decision-targeted vs spread over the hazard")
    print(f"   {'grounder':14s} {'class':9s} {'mass':>6s} | {'rule':12s} {'before':>7s} {'targeted':>9s} {'uniform':>8s} | "
          f"{'SIM before/targeted/uniform':>28s}")
    for (hs, cls), rs in sorted(groups.items()):
        m = pct([r["edit_mass"] for r in rs])
        for k, r_ in enumerate(("aograsp", "prop_mean", "seggrasp_top")):
            sims = (f"{np.nanmean([x['sim'] for x in rs]):.3f}/{np.nanmean([x['sim_targeted'] for x in rs]):.3f}/"
                    f"{np.nanmean([x['sim_uniform'] for x in rs]):.3f}") if k == 0 else ""
            print(f"   {hs if k == 0 else '':14s} {cls if k == 0 else '':9s} {m if k == 0 else '':>6s} | {r_:12s} "
                  f"{pct([x[r_] for x in rs]):>7s} {pct([x[r_ + '_targeted'] for x in rs]):>9s} "
                  f"{pct([x[r_ + '_uniform'] for x in rs]):>8s} | {sims:>28s}")

    print(f"\nP4 - SELECTORS DISAGREE: share of questions safe under at least one rule AND unsafe under another")
    for (hs, cls), rs in sorted(groups.items()):
        dis = []
        for r in rs:
            v = [r[x] for x in RULES if not np.isnan(r[x])]
            dis.append(float(len(v) >= 2 and min(v) < 0.5 <= max(v)))
        print(f"   {hs:14s} {cls:9s} {pct(dis)}")

    for name, data in (("premise_questions.csv", rows), ("premise_shapes.csv", p2)):
        if data:
            with open(a.out / name, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
    print(f"\nrows -> {a.out}/premise_questions.csv, premise_shapes.csv")


if __name__ == "__main__":
    main()
