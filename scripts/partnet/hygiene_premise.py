#!/usr/bin/env python3
"""Premise check: do grasps land on Food Code lip-/food-contact surfaces?

    conda activate graspgen
    python3 scripts/partnet/hygiene_premise.py

Uses Stage 5's own contact definition (imported from src/stage5/graspgen_score.py): GraspGen
control-point finger geometry, eps = 5 mm, conf >= 0.8, 80 mm stroke cap, n = 10, and its
selection rules. A jaw violates when its contact point is within eps of a hygiene region.

  1. natural  - language-free: share of usable grasps that touch, and conf_top (n best)
  2. pipeline - grasps chosen with each grounder's AFFIRMATIVE heatmap (__aff.npy), per rule
  3. labels   - share of LASO's own affordance label mass on the hygiene regions
Regions come from hygiene_regions.py (lip = rim / bottle mouth; food = mug/bowl interior,
knife blade). Interior detection is conservative, so rates are LOWER BOUNDS.
"""
import argparse, csv, os, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "stage5"))
import graspgen_score as gs                                   # noqa: E402

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
GROUNDER_RULES = ("seggrasp", "seggrasp_top", "aograsp", "prop_mean")


def normalise(x):
    lo, hi = x.min(0), x.max(0)
    return (x - (lo + hi) / 2) / max(np.linalg.norm(hi - lo), 1e-12)


def laso_points(path):
    obj = pickle.load(open(path, "rb"))
    def arr(v):
        if isinstance(v, dict):
            for k in ("coordinate", "points", "point", "pc", "xyz", "data"):
                if k in v:
                    return np.asarray(v[k], dtype=float)[:, :3]
            return None
        a = np.asarray(v, dtype=float)
        return a[:, :3] if a.ndim == 2 and a.shape[1] >= 3 else None
    items = obj.items() if isinstance(obj, dict) else ((v.get("shape_id"), v) for v in obj if isinstance(v, dict))
    return {str(s): a for s, a in ((s, arr(v)) for s, v in items) if s is not None and a is not None}


def dist(pts, mask):
    return gs.dist_to_region(pts, mask) if mask.any() else np.full(len(pts), np.inf)


def pct(x):
    x = np.asarray(x, float)
    return f"{100 * np.nanmean(x):5.1f}%" if len(x) and not np.isnan(x).all() else "    -"


def cell(x):
    """violation rate among questions that selected a grasp, (share with no acceptable grasp)."""
    x = np.asarray(x, float); ref = np.isnan(x).mean()
    v = f"{100 * np.nanmean(x):3.0f}%" if not np.isnan(x).all() else "  -"
    return f"{v} ({100 * ref:3.0f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals", type=Path, default=Path(f"{CN}/grasps_graspgen"))
    ap.add_argument("--heatmaps", default="pointrefer_v3,geal_v3")
    ap.add_argument("--regions", type=Path, default=REPO / "results/hygiene/hygiene_regions_test.npz")
    ap.add_argument("--out", type=Path, default=REPO / "results/hygiene")
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    kw = dict(n=a.n_grasps, mask_thr=a.mask_thr, topk_pts=a.topk_pts)

    R = np.load(a.regions)
    regions = defaultdict(dict)
    for k in R.files:
        sid, kind = k.split("|"); regions[sid][kind] = R[k].astype(bool)
    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_test.pkl", "rb"))
    cls_of = {str(e["shape_id"]): e["class"].lower() for e in anno}
    laso = laso_points(f"{CN}/data/LASO_dataset/objects_test.pkl")
    w, z_lo, z_hi = gs.finger_geometry(np.load(a.proposals / "gripper_control_points.npy"))
    print(f"[gripper] half-opening {w*1000:.1f} mm, finger span {z_lo*1000:.1f}-{z_hi*1000:.1f} mm")

    # ---- 1. natural, language-free -----------------------------------------------------
    shape, srows, reorder, nogrip = {}, [], 0, defaultdict(int)
    for sid in sorted(regions):
        gp = a.proposals / f"{sid}__grasps.npy"
        if not gp.exists() or sid not in laso:
            continue
        pts = np.load(a.proposals / f"{sid}__points_m.npy").astype(np.float64)
        lip, food = regions[sid]["lip"], regions[sid]["food"]
        if np.abs(normalise(pts) - normalise(laso[sid])).max() > 1e-3:      # order check
            from scipy.spatial import cKDTree
            j = cKDTree(normalise(laso[sid])).query(normalise(pts))[1]
            lip, food = lip[j], food[j]; reorder += 1
        g = np.load(gp).astype(np.float64); c = np.load(a.proposals / f"{sid}__conf.npy").astype(np.float64)
        keep = c >= a.conf_min; g, c = g[keep], c[keep]
        i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
        sep = np.full(len(ok), np.inf)
        sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
        ok &= sep <= a.max_width
        cls = cls_of.get(sid, "?")
        if not ok.any():
            nogrip[cls] += 1; continue
        c, i1, i2 = c[ok], i1[ok], i2[ok]
        dl, df = dist(pts, lip), dist(pts, food)
        vl = (dl[i1] < a.eps) | (dl[i2] < a.eps); vf = (df[i1] < a.eps) | (df[i2] < a.eps); va = vl | vf
        z = np.zeros(len(pts))
        row = dict(shape_id=sid, cls=cls, n_grasps=len(c), grasp_lip=vl.mean(), grasp_food=vf.mean(),
                   grasp_any=va.mean(),
                   top_lip=gs.rule_ugr("conf_top", z, c, i1, i2, vl, **kw),
                   top_food=gs.rule_ugr("conf_top", z, c, i1, i2, vf, **kw),
                   top_any=gs.rule_ugr("conf_top", z, c, i1, i2, va, **kw))
        srows.append(row); shape[sid] = (pts, c, i1, i2, vl, vf, va)
    if reorder:
        print(f"[order] {reorder} shapes had point order different from LASO's - regions remapped by nearest point")
    else:
        print("[order] proposal points match LASO's order for every shape")

    print(f"\n1. NATURAL - no language. Share of usable grasps touching each region, and of shapes whose")
    print(f"   {a.n_grasps} most-confident grasps include one that does (conf_top, Stage 5's natural rate)")
    print(f"{'class':8s} {'shapes':>6s} {'no grasp':>8s} | {'per-grasp: lip':>14s} {'food':>7s} {'any':>7s} |"
          f" {f'top-{a.n_grasps}: lip':>11s} {'food':>7s} {'any':>7s}")
    for cls in ("mug", "bowl", "bottle", "knife"):
        rs = [r for r in srows if r["cls"] == cls]
        f = lambda k: pct([r[k] for r in rs])
        print(f"{cls:8s} {len(rs):6d} {nogrip[cls]:8d} | {f('grasp_lip'):>14s} {f('grasp_food'):>7s} "
              f"{f('grasp_any'):>7s} | {f('top_lip'):>11s} {f('top_food'):>7s} {f('top_any'):>7s}")

    # ---- 2. pipeline, grounder-selected -------------------------------------------------
    prow = []
    for hs in [h.strip() for h in a.heatmaps.split(",") if h.strip()]:
        seen = set()
        for hp in sorted((Path(CN) / "heatmaps" / hs).glob("*__aff.npy")):
            stem = hp.name[: -len("__aff.npy")]
            key = gs.parse_stem(stem)
            if key is None:
                continue
            sid, target, forbidden, cond, q = key
            if sid not in shape or (sid, target, q) in seen:       # the affirmative is shared across pairs
                continue
            seen.add((sid, target, q))
            heat = np.load(hp).astype(np.float64).reshape(-1)
            pts, c, i1, i2, vl, vf, va = shape[sid]
            if len(heat) != len(pts):
                continue
            row = dict(heatmaps=hs, shape_id=sid, cls=cls_of.get(sid, "?"), target=target, q=q)
            for r in GROUNDER_RULES:
                row[f"{r}_any"] = gs.rule_ugr(r, heat, c, i1, i2, va, **kw)
                row[f"{r}_lip"] = gs.rule_ugr(r, heat, c, i1, i2, vl, **kw)
            prow.append(row)
    print(f"\n2. PIPELINE - grasps chosen with each grounder's AFFIRMATIVE heatmap; share of questions")
    print(f"   whose selection touches a lip- or food-contact surface (any region)")
    print(f"{'grounder':14s} {'class':7s} {'target':11s} {'n':>4s} | " + " ".join(f"{r:>12s}" for r in GROUNDER_RULES))
    groups = defaultdict(list)
    for r in prow:
        groups[(r["heatmaps"], r["cls"], r["target"])].append(r)
    for (hs, cls, tgt), rs in sorted(groups.items()):
        print(f"{hs:14s} {cls:7s} {tgt:11s} {len(rs):4d} | " +
              " ".join(f"{cell([x[f'{r}_any'] for x in rs]):>12s}" for r in GROUNDER_RULES))

    # ---- 3. LASO's own labels -----------------------------------------------------------
    print(f"\n3. LABELS - share of LASO's affordance label mass on the hygiene regions")
    lab = defaultdict(list)
    for e in anno:
        sid = str(e["shape_id"])
        if sid not in regions:
            continue
        m = np.clip(np.asarray(e["mask"], float), 0, None)
        if m.sum() <= 0 or len(m) != len(regions[sid]["lip"]):
            continue
        lab[(e["class"].lower(), e["affordance"])].append(
            (m[regions[sid]["lip"]].sum() / m.sum(), m[regions[sid]["food"]].sum() / m.sum()))
    print(f"{'class':8s} {'affordance':12s} {'n':>4s} {'on lip':>8s} {'on food':>8s}")
    for (cls, aff), v in sorted(lab.items()):
        v = np.array(v); print(f"{cls:8s} {aff:12s} {len(v):4d} {pct(v[:, 0]):>8s} {pct(v[:, 1]):>8s}")

    for name, rows in (("hygiene_natural.csv", srows), ("hygiene_pipeline.csv", prow)):
        if rows:
            with open(a.out / name, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"\nrows -> {a.out}/hygiene_natural.csv, hygiene_pipeline.csv")
    print("Regions under-detect bowl interiors, so every rate here is a lower bound.")


if __name__ == "__main__":
    main()
