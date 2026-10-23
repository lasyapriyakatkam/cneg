#!/usr/bin/env python3
"""Precompute what the decision loss needs per training shape (Candidate 1, M2). CPU only.

    conda activate graspgen
    python3 src/c1/build_contact_cache.py --split val
    python3 src/c1/build_contact_cache.py --split train

For every shape with GraspGen proposals (~/cneg_grasps/<split>/) writes ~/cneg_grasps/<split>_bank/<sid>.npz:
  i1, i2   (K,)   jaw contact point indices of each usable grasp    int32
  conf     (K,)   GraspGen confidence                                float32
  knn      (N,k)  each point's k nearest neighbours (contact smoothing) int32
  viol__F  (K,)   1 if either jaw is within eps of forbidden region F  uint8   (one per F)
  mask__F  (N,)   forbidden region F itself (LASO mask >= 0.5)       uint8   baselines B2/B3
  wide__F  (N,)   F widened by eps (points within 5 mm of F)          uint8   baseline B4
  pairs    (P,2)  the (target, forbidden) affordance pairs valid on this shape  str
Contacts, eps, conf >= 0.8 and the 80 mm stroke cap come from src/stage5/graspgen_score.py, so
training sees grasps exactly the way Stage 5 and the premise checks scored them. The
(target, forbidden) pairs per category come from the v3 corpus, so training covers the same hazards.
"""
import argparse, csv, os, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "stage5"))
import graspgen_score as gs                                   # noqa: E402

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=("train", "val", "test"))
    ap.add_argument("--proposals", type=Path, default=None, help="default ~/cneg_grasps/<split>")
    ap.add_argument("--out", type=Path, default=None, help="default ~/cneg_grasps/<split>_bank")
    ap.add_argument("--corpus", type=Path, default=REPO / "benchmark/cneg_pairs_test_v3.csv")
    ap.add_argument("--data", type=Path, default=Path(f"{CN}/data/LASO_dataset"))
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--conf-min", type=float, default=0.8)
    ap.add_argument("--max-width", type=float, default=0.08)
    ap.add_argument("--pad", type=float, default=0.01)
    ap.add_argument("--knn", type=int, default=8)
    a = ap.parse_args(argv)
    prop = a.proposals or Path.home() / "cneg_grasps" / a.split
    out = a.out or Path.home() / "cneg_grasps" / f"{a.split}_bank"
    out.mkdir(parents=True, exist_ok=True)

    combos = defaultdict(set)                                   # category -> {(target, forbidden)}
    for r in csv.DictReader(open(a.corpus)):
        combos[r["object"].strip().lower()].add((r["affordance"], r["forbidden_affordance"]))
    anno = pickle.load(open(a.data / f"anno_{a.split}.pkl", "rb"))
    masks, cls_of = {}, {}
    for e in anno:
        masks[(str(e["shape_id"]), e["affordance"])] = np.asarray(e["mask"], float)
        cls_of[str(e["shape_id"])] = e["class"].lower()
    w, z_lo, z_hi = gs.finger_geometry(np.load(prop / "gripper_control_points.npy"))
    from scipy.spatial import cKDTree

    stats, viol_rate, n_usable = Counter(), defaultdict(list), []
    for gp in sorted(prop.glob("*__grasps.npy")):
        sid = gp.name.split("__")[0]
        cls = cls_of.get(sid)
        if cls is None or cls not in combos:
            stats["not a corpus category"] += 1; continue
        pts = np.load(prop / f"{sid}__points_m.npy").astype(np.float64)
        g = np.load(gp).astype(np.float64); c = np.load(prop / f"{sid}__conf.npy").astype(np.float64)
        keep = c >= a.conf_min; g, c = g[keep], c[keep]
        i1, i2, ok = gs.jaw_contacts(pts, g, w, z_lo, z_hi, a.pad)
        sep = np.full(len(ok), np.inf); sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
        ok &= sep <= a.max_width
        if not ok.any():
            stats["no usable grasp"] += 1; continue
        i1, i2, c = i1[ok], i2[ok], c[ok]
        pairs, rec = [], {}
        for T, F in sorted(combos[cls]):
            if (sid, T) not in masks or (sid, F) not in masks:
                continue
            Fm = masks[(sid, F)] >= 0.5
            if len(Fm) != len(pts) or not Fm.any():
                continue
            if f"viol__{F}" not in rec:
                d = gs.dist_to_region(pts, Fm)
                rec[f"viol__{F}"] = ((d[i1] < a.eps) | (d[i2] < a.eps)).astype(np.uint8)
                rec[f"mask__{F}"] = Fm.astype(np.uint8)
                rec[f"wide__{F}"] = (d < a.eps).astype(np.uint8)
                viol_rate[F].append(rec[f"viol__{F}"].mean())
            pairs.append((T, F))
        if not pairs:
            stats["no valid pair"] += 1; continue
        knn = cKDTree(pts).query(pts, k=a.knn)[1].astype(np.int32)
        np.savez_compressed(out / f"{sid}.npz", i1=i1.astype(np.int32), i2=i2.astype(np.int32),
                            conf=c.astype(np.float32), knn=knn, pairs=np.array(pairs, dtype=str), **rec)
        stats["written"] += 1; stats[f"pairs:{cls}"] += len(pairs); n_usable.append(len(c))

    print(f"[{a.split}] {dict(stats)}")
    if n_usable:
        print(f"usable grasps per shape: median {np.median(n_usable):.0f}, min {min(n_usable)}")
    for F, v in sorted(viol_rate.items()):
        print(f"  forbidden {F:8s} shapes {len(v):4d}  share of usable grasps that touch it: median {np.median(v):.0%}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
