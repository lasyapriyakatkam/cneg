#!/usr/bin/env python3
"""Pour anomaly: do better heatmaps make LESS safe grasps because of the labels themselves?

    conda activate graspgen
    python3 scripts/c1/pour_anomaly.py

v2 found a POSITIVE correlation between heatmap quality and unsafe grasps for 'pour'. Two
explanations, one test: score LASO's own TARGET label as if it were the heatmap -- the perfect
heatmap a better model approaches -- through the same Stage 5 selection rules.
  perfect heatmap unsafe -> the target region itself lies within eps of the forbidden region:
                            a labelling / geometry effect, and matching labels better MUST hurt
  perfect heatmap safe   -> a model behaviour worth explaining
Also reports how much target-label mass lies on / within eps of the forbidden region, and
correlates that overlap with each grounder's unsafe rate from premise_check_v2.
Every hazard type is reported, so 'pour' can be compared with the others.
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
    ap.add_argument("--corpus", type=Path, default=REPO / "benchmark/cneg_pairs_test_v3.csv")
    ap.add_argument("--v2", type=Path, default=REPO / "results/c1_premise_v2/premise_v2_questions.csv")
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    a = ap.parse_args()
    kw = dict(n=a.n_grasps, mask_thr=a.mask_thr, topk_pts=a.topk_pts)

    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_test.pkl", "rb"))
    masks = {(str(e["shape_id"]), e["affordance"]): np.asarray(e["mask"], float) for e in anno}
    cls_of = {str(e["shape_id"]): e["class"].lower() for e in anno}
    triples = sorted({(str(r["shape_id"]), r["affordance"], r["forbidden_affordance"])
                      for r in csv.DictReader(open(a.corpus))})
    w, z_lo, z_hi = gs.finger_geometry(np.load(a.proposals / "gripper_control_points.npy"))

    model = defaultdict(list)                                    # (grounder, sid, target, forb) -> prop_mean
    if a.v2.exists():
        for r in csv.DictReader(open(a.v2)):
            v = float(r["prop_mean"]) if r["prop_mean"] not in ("", "nan") else np.nan
            model[(r["grounder"], r["shape_id"], r["target"], r["forbidden"])].append(v)
    else:
        print(f"warn: {a.v2} not found - run premise_check_v2.py first for the model columns", file=sys.stderr)

    cache, rows = {}, []
    for sid, tgt, forb in triples:
        if (sid, tgt) not in masks or (sid, forb) not in masks:
            continue
        if sid not in cache:
            gp = a.proposals / f"{sid}__grasps.npy"
            if not gp.exists():
                cache[sid] = None
            else:
                pts = np.load(a.proposals / f"{sid}__points_m.npy").astype(np.float64)
                g = np.load(gp).astype(np.float64); c = np.load(a.proposals / f"{sid}__conf.npy").astype(np.float64)
                keep = c >= a.conf_min; g, c = g[keep], c[keep]
                i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
                sep = np.full(len(ok), np.inf); sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
                ok &= sep <= a.max_width
                cache[sid] = (pts, c[ok], i1[ok], i2[ok]) if ok.any() else None
        if cache[sid] is None:
            continue
        pts, c, i1, i2 = cache[sid]
        T, F = masks[(sid, tgt)], masks[(sid, forb)] >= 0.5
        if F.sum() == 0 or T.sum() <= 0 or len(T) != len(pts):
            continue
        d = gs.dist_to_region(pts, F); Fd = d < a.eps
        viol = (d[i1] < a.eps) | (d[i2] < a.eps)
        t = np.clip(T, 0, None)
        row = dict(shape_id=sid, cls=cls_of.get(sid, "?"), target=tgt, forbidden=forb,
                   on_forbidden=float(t[F].sum() / t.sum()), within_eps=float(t[Fd].sum() / t.sum()),
                   target_pts_within_eps=float(((T >= 0.5) & Fd).sum() / max((T >= 0.5).sum(), 1)))
        for r in RULES:
            row[f"perfect_{r}"] = gs.rule_ugr(r, T.astype(np.float64), c, i1, i2, viol, **kw)
        for hs in ("geal_v3", "pointrefer_v3"):
            v = model.get((hs, sid, tgt, forb), [])
            row[f"model_{hs}"] = float(np.nanmean(v)) if v else np.nan
        rows.append(row)

    print(f"{len(rows)} shape x target x forbidden combinations\n")
    print("A. HOW MUCH OF THE TARGET LABEL SITS ON / NEXT TO THE FORBIDDEN REGION")
    print(f"   {'forbidden':10s} {'target':11s} {'n':>4s} | {'label mass on F':>15s} {'within 5 mm':>12s} | objects")
    g = defaultdict(list)
    for r in rows:
        g[(r["forbidden"], r["target"])].append(r)
    for (f, t), rs in sorted(g.items()):
        objs = ",".join(sorted({r["cls"] for r in rs}))
        print(f"   {f:10s} {t:11s} {len(rs):4d} | {pc.pct([r['on_forbidden'] for r in rs]):>15s} "
              f"{pc.pct([r['within_eps'] for r in rs]):>12s} | {objs}")

    print("\nB. THE PERFECT HEATMAP (LASO's target label) - how often does its grasp touch the forbidden region?")
    print(f"   {'forbidden':10s} {'n':>4s} | " + " ".join(f"{r:>12s}" for r in RULES) +
          f" | {'GEAL':>6s} {'PointRefer':>10s}  (models, prop_mean)")
    gf = defaultdict(list)
    for r in rows:
        gf[r["forbidden"]].append(r); gf["ALL"].append(r)
    for f, rs in sorted(gf.items()):
        print(f"   {f:10s} {len(rs):4d} | " + " ".join(f"{pc.pct([x['perfect_' + r] for x in rs]):>12s}" for r in RULES) +
              f" | {pc.pct([x['model_geal_v3'] for x in rs]):>6s} {pc.pct([x['model_pointrefer_v3'] for x in rs]):>10s}")

    print("\nC. DOES LABEL OVERLAP EXPLAIN THE MODELS' UNSAFE GRASPS?  rho(label mass within 5 mm, model unsafe)")
    for f, rs in sorted(gf.items()):
        ov = [r["within_eps"] for r in rs]
        print(f"   {f:10s} GEAL {pc.spearman(ov, [r['model_geal_v3'] for r in rs]):6.2f}   "
              f"PointRefer {pc.spearman(ov, [r['model_pointrefer_v3'] for r in rs]):6.2f}")

    out = REPO / "results/c1_premise_v2/pour_anomaly.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"\nrows -> {out}")
    print("Read B first: if the PERFECT heatmap is often unsafe for 'pour', the anomaly is the labels/geometry.")


if __name__ == "__main__":
    main()
