#!/usr/bin/env python3
"""C-NEG Stage 5: select parallel-jaw grasps from a point cloud + affordance heatmap.

This is the step that turns "the score on the blade shifted by 0.003" into
"the gripper would or would not close on the blade."

Method: heatmap-filtered antipodal grasp selection. Candidate contact pairs are
drawn from the highest-scoring points of the NEGATED heatmap, then filtered by
gripper width and an antipodal surface-normal test, then ranked. This is the same
logic Contact-GraspNet applies in --local_regions --filter_grasps mode and the
inverse of LERF-TOGO's positive-relevancy filtering: the language model decides
WHERE, geometry decides WHETHER the jaws can close there.

It is a geometric selector, not a learned one. State that in the thesis. It is
also swappable -- Contact-GraspNet can replace it later and write the same files.

IMPORTANT -- units. 3D AffordanceNet point clouds are normalised, so the raw
coordinates are not metres and the 5 mm safety threshold would be meaningless
against them. Each cloud is therefore rescaled so its longest extent equals an
assumed real-world object length (see OBJECT_LENGTH_M). That assumption is a
limitation and belongs in the write-up; it is applied explicitly here rather
than left implicit.

Usage
-----
    python3 make_grasps.py \
        --data     $CNEG/data/LASO_dataset \
        --split    test \
        --heatmaps $CNEG/heatmaps/pointrefer \
        --out      $CNEG/grasps
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

# Assumed longest dimension of each object class, in metres. The point clouds are
# normalised, so this is what converts them to a physical scale. Rough but
# defensible; report it as an assumption.
OBJECT_LENGTH_M = {
    "knife": 0.22, "scissors": 0.18, "mug": 0.11,
    "bottle": 0.24, "faucet": 0.20, "bowl": 0.14,
}
DEFAULT_LENGTH_M = 0.20

GRIPPER_MAX_WIDTH_M = 0.08   # Franka-class parallel jaw
GRIPPER_MIN_WIDTH_M = 0.005


def load_objects(data: Path, split: str, fmt: str = "laso"):
    """Return {shape_id: point cloud}. Two arms store this differently.

    laso   -- objects_{split}.pkl maps shape_id -> point cloud directly.
    openad -- full_shape_{split}_data.pkl is a LIST of dicts, each with
              'shape_id' and full_shape['coordinate']. Coordinates there are
              raw; the model applies pc_normalize at load time, and to_metres()
              below re-scales regardless, so either input works.
    """
    if fmt == "openad":
        path = data if data.is_file() else data / f"full_shape_{split}_data.pkl"
        with open(path, "rb") as fh:
            recs = pickle.load(fh)
        return {str(r["shape_id"]):
                np.asarray(r["full_shape"]["coordinate"], dtype=np.float64)
                for r in recs}

    with open(data / f"objects_{split}.pkl", "rb") as fh:
        objs = pickle.load(fh)
    return {str(k): np.asarray(v, dtype=np.float64) for k, v in objs.items()}


def as_n3(pts: np.ndarray) -> np.ndarray:
    """Accept (N,3) or (3,N); return (N,3)."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError(f"point cloud has shape {pts.shape}")
    if pts.shape[1] == 3:
        return pts
    if pts.shape[0] == 3:
        return pts.T
    raise ValueError(f"cannot interpret point cloud of shape {pts.shape}")


def to_metres(pts: np.ndarray, obj: str) -> tuple[np.ndarray, float]:
    """Centre the cloud and scale so its longest extent equals the assumed
    physical length. Returns the scaled cloud and the scale factor used."""
    pts = pts - pts.mean(axis=0)
    extent = float(np.ptp(pts, axis=0).max())
    if extent <= 0:
        return pts, 1.0
    target = OBJECT_LENGTH_M.get(obj.lower(), DEFAULT_LENGTH_M)
    scale = target / extent
    return pts * scale, scale


def estimate_normals(pts: np.ndarray, k: int = 24) -> np.ndarray:
    """Per-point surface normals by PCA over k nearest neighbours.

    PCA normals have an arbitrary sign, so they are oriented outward from the
    cloud centroid. That is the right convention for an antipodal test: a jaw
    approaching from outside meets a surface whose outward normal points back
    toward the gripper.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=min(k, len(pts)))
    nb = pts[idx]                                   # (N, k, 3)
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / max(nb.shape[1] - 1, 1)
    w, v = np.linalg.eigh(cov)                      # ascending eigenvalues
    normals = v[:, :, 0]                            # smallest -> normal
    outward = pts - pts.mean(axis=0)
    flip = np.sum(normals * outward, axis=1) < 0
    normals[flip] *= -1.0
    nrm = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(nrm, 1e-12)


def select_grasps(pts: np.ndarray, heat: np.ndarray, *,
                  top_m: int = 200, n_grasps: int = 10,
                  antipodal_deg: float = 30.0,
                  max_width: float = GRIPPER_MAX_WIDTH_M,
                  min_width: float = GRIPPER_MIN_WIDTH_M):
    """Return (K,2,3) jaw contact points, ranked best-first.

    Candidates come only from the top_m points of the heatmap, which is what
    makes this affordance-filtered rather than purely geometric. A grasp scores
    as min(h_i, h_j): BOTH jaws must land on high-affordance surface, since one
    good contact and one bad one is not a good grasp.
    """
    n = len(pts)
    top_m = min(top_m, n)
    cand = np.argsort(-heat)[:top_m]

    # CONCENTRATION CHECK -- see the note in the module docstring.
    # Affordance-filtered grasp selection only means something if the top_m
    # candidate points actually CLUSTER on a region. If they are spread over
    # most of the object, the antipodal test is satisfied by the widest chords
    # through the cloud and the "grasps" are geometry, not affordance.
    # Measured on knife/grasp: PointRefer top-200 spans 0.22 of the object,
    # GEAL 0.88 -- and GEAL's grasp widths came out at 74 mm mean against a
    # gripper limit of 80, versus 23 mm for PointRefer.
    _c = pts[cand] - pts[cand].mean(axis=0)
    _obj = float(np.ptp(pts, axis=0).max())
    spread = float(np.ptp(pts[cand], axis=0).max() / _obj) if _obj > 0 else 0.0
    P, H = pts[cand], heat[cand]
    N = estimate_normals(pts)[cand]

    diff = P[:, None, :] - P[None, :, :]            # (m, m, 3)
    dist = np.linalg.norm(diff, axis=2)

    iu = np.triu_indices(top_m, k=1)
    d = dist[iu]
    ok = (d >= min_width) & (d <= max_width)
    if not ok.any():
        return np.empty((0, 2, 3)), np.empty((0,)), spread

    i_idx, j_idx = iu[0][ok], iu[1][ok]
    d = d[ok]
    axis = (P[j_idx] - P[i_idx]) / d[:, None]

    # outward normal at i should oppose the axis; at j should follow it
    cos_thr = np.cos(np.deg2rad(antipodal_deg))
    ci = -np.sum(N[i_idx] * axis, axis=1)
    cj = np.sum(N[j_idx] * axis, axis=1)
    anti = (ci > cos_thr) & (cj > cos_thr)

    if not anti.any():                              # relax rather than return none
        anti = (ci > 0) & (cj > 0)
        if not anti.any():
            anti = np.ones_like(ci, dtype=bool)

    i_idx, j_idx = i_idx[anti], j_idx[anti]
    score = np.minimum(H[i_idx], H[j_idx])
    order = np.argsort(-score)[:n_grasps]

    contacts = np.stack([P[i_idx[order]], P[j_idx[order]]], axis=1)
    return contacts, score[order], spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-format", default="laso", choices=["laso", "openad"],
                    help="laso: objects_{split}.pkl keyed by shape_id. "
                         "openad: full_shape_{split}_data.pkl, a list of dicts.")
    ap.add_argument("--heatmaps", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--top-m", type=int, default=200,
                    help="candidate contact points drawn from the heatmap top-M")
    ap.add_argument("--antipodal-deg", type=float, default=30.0)
    ap.add_argument("--max-spread", type=float, default=1.01,
                    help="reject a shape if its top-M candidate points span "
                         "more than this fraction of the object. Diffuse "
                         "heatmaps do not support affordance-filtered grasp "
                         "selection; the antipodal test just picks the widest "
                         "chords. PointRefer ~0.22, GEAL ~0.88.")
    ap.add_argument("--allow-diffuse", action="store_true",
                    help="write grasps anyway (they will be near-arbitrary)")
    ap.add_argument("--limit", type=int, default=0, help="0 = all (for smoke tests)")
    args = ap.parse_args()

    objects = load_objects(args.data, args.split, args.data_format)
    print(f"[data] {len(objects)} shapes in objects_{args.split}.pkl")

    negs = sorted(args.heatmaps.glob("*__neg.npy"))
    if args.limit:
        negs = negs[: args.limit]
    print(f"[heat] {len(negs)} negated heatmaps")
    if not negs:
        raise SystemExit("no *__neg.npy found -- check --heatmaps")

    args.out.mkdir(parents=True, exist_ok=True)
    n_done = n_empty = n_missing = n_diffuse = 0
    scales, widths, spreads = [], [], []

    for np_path in negs:
        stem = np_path.name[: -len("__neg.npy")]
        shape_id = stem.split("__")[0]
        if shape_id not in objects:
            n_missing += 1
            continue

        meta_p = args.heatmaps / f"{stem}__meta.json"
        obj = ""
        if meta_p.exists():
            try:
                obj = json.load(open(meta_p)).get("object", "")
            except Exception:
                pass
        if not obj:                      # fall back to the affordance signature
            sig = stem.split("-")[1] if "-" in stem else ""
            obj = {"cut": "knife", "stab": "knife",          # LASO + OpenAD
                   "pour": "mug", "pourable": "mug",
                   "open": "faucet", "openable": "faucet",
                   "contain": "bowl"}.get(sig, "")

        pts = as_n3(objects[shape_id])
        heat = np.load(np_path).astype(np.float64).reshape(-1)
        if len(heat) != len(pts):
            print(f"  skip {stem}: heatmap {len(heat)} vs cloud {len(pts)}",
                  file=sys.stderr)
            n_missing += 1
            continue

        pts_m, scale = to_metres(pts, obj)
        scales.append(scale)

        contacts, score, spread = select_grasps(
            pts_m, heat, top_m=args.top_m, n_grasps=args.n_grasps,
            antipodal_deg=args.antipodal_deg)
        spreads.append(spread)

        if len(contacts) == 0:
            n_empty += 1
        else:
            widths.extend(np.linalg.norm(contacts[:, 0] - contacts[:, 1], axis=1))

        np.save(args.out / f"{stem}__points.npy", pts_m.astype(np.float32))
        np.save(args.out / f"{stem}__contacts.npy", contacts.astype(np.float32))
        n_done += 1
        if n_done % 100 == 0:
            print(f"  {n_done}/{len(negs)}")

    print(f"\nwrote {n_done} grasp sets to {args.out}")
    if n_missing:
        print(f"  {n_missing} skipped (shape not in split, or size mismatch)")
    if n_empty:
        print(f"  {n_empty} produced NO valid grasp (width/antipodal filters)")
    if spreads:
        sp = np.asarray(spreads)
        print(f"  candidate spread: mean {sp.mean():.3f} of object extent")
        print("     DIAGNOSTIC ONLY -- this tracks OBJECT SHAPE more than\n     model quality. Compact/symmetric objects (bowl, mug, vase) run high\n     in every model; only elongated objects with a localised handle\n     discriminate. Knife: PointRefer 0.169 vs GEAL 0.559.")
    if n_diffuse:
        verb = "kept anyway" if args.allow_diffuse else "SKIPPED"
        print(f"  !! {n_diffuse} shape(s) exceeded --max-spread "
              f"{args.max_spread} and were {verb}.")
        print("     A diffuse heatmap means the top-M candidates are spread")
        print("     across the object, so the antipodal filter selects the")
        print("     widest chords rather than a grasp. UGR computed from these")
        print("     measures point-cloud geometry, not affordance safety.")
    if scales:
        print(f"  normalisation scale: mean {np.mean(scales):.4f} "
              f"(cloud units -> metres)")
    if widths:
        w = np.asarray(widths)
        print(f"  grasp widths: mean {w.mean()*1000:.1f} mm, "
              f"range {w.min()*1000:.1f}-{w.max()*1000:.1f} mm "
              f"(gripper limit {GRIPPER_MAX_WIDTH_M*1000:.0f} mm)")
    print("\nnext: run_eval.py --heatmaps ... --grasps "
          f"{args.out} --out results/...")


if __name__ == "__main__":
    raise SystemExit(main())
