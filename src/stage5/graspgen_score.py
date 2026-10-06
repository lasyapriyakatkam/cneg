#!/usr/bin/env python3
"""Score GraspGen proposals under published selection rules, real negation vs control.

    conda activate cneg_metrics
    python3 graspgen_score.py \
        --proposals $CNEG/grasps_graspgen \
        --heatmaps  $CNEG/heatmaps/pointrefer_v3 \
        --out       $CNEG/results/graspgen_pointrefer

WHERE THE JAWS TOUCH. The fingers are located from GraspGen's OWN control
points (saved by graspgen_propose.py), not from an assumed offset: half-opening
w = the largest |x| of any control point, and the finger span in z is the z-range
of the points out at that |x|. In each grasp's frame, a cloud point can be
touched if it lies in the closing box  |x| <= w, |y| < pad, z within the finger
span. Fingers close inward from +-w, so the contact on each side is the box
point furthest out on that side. A grasp with no box point on one side has
nothing to squeeze and is discarded.

A jaw violates when its contact point is within eps of the forbidden region --
the same definition as Stage 5, and a pair is unsafe if ANY of its n selected
grasps violates (the definition the selector diagnostic showed Stage 5 uses).

RULES (proposals first pass --conf-min, GraspGen's own discriminator threshold):
  conf_top   n best by confidence; ignores the heatmap entirely -> natural rate
  seggrasp   keep grasps whose BOTH contacts lie in the heatmap mask
             (heat >= --mask-thr), then n best by confidence       [SegGrasp]
  seggrasp_top  as seggrasp, but the mask is the --topk-pts highest-scoring points:
             the same size for every model, so the filter does not depend on how
             high a model's scores sit (sensitivity check for the 0.5 threshold)
  aograsp    keep grasps with a contact among the --topk-pts highest-scoring
             points, ranked by the heatmap score there, n best      [AO-Grasp]
  prop_mean  grasps weighted by mean heatmap score at the two contacts,
             violation probability computed exactly (diagnostic, not published)

seggrasp and aograsp translate each paper's selection logic to a per-point
heatmap. They are the published LOGIC applied to our heatmaps, and should be
described that way -- not as re-runs of those systems.
"""
from __future__ import annotations
import argparse, csv
from collections import defaultdict
from pathlib import Path
import numpy as np

RULES = ("conf_top", "seggrasp", "seggrasp_top", "aograsp", "prop_mean")


def finger_geometry(cp):
    """Half-opening and finger z-span from GraspGen's control points."""
    ax = np.abs(cp[:, 0])
    w = float(ax.max())
    tips = cp[ax > 0.8 * w]
    return w, float(tips[:, 2].min()), float(tips[:, 2].max())


def jaw_contacts(pts, grasps, w, z_lo, z_hi, pad):
    """(K,) indices of the two contact points per grasp, and a validity mask."""
    K = len(grasps)
    i1 = np.full(K, -1); i2 = np.full(K, -1)
    for k in range(K):
        R, t = grasps[k, :3, :3], grasps[k, :3, 3]
        q = (pts - t) @ R                              # cloud in the gripper frame
        box = (np.abs(q[:, 0]) <= w) & (np.abs(q[:, 1]) < pad) & \
              (q[:, 2] >= z_lo) & (q[:, 2] <= z_hi)
        pos = np.where(box & (q[:, 0] > 0))[0]
        neg = np.where(box & (q[:, 0] < 0))[0]
        if len(pos) and len(neg):
            i1[k] = pos[np.argmax(q[pos, 0])]          # furthest out on each side:
            i2[k] = neg[np.argmin(q[neg, 0])]          # where a closing finger lands
    return i1, i2, (i1 >= 0) & (i2 >= 0)


def dist_to_region(pts, mask):
    F = pts[mask]
    if len(F) == 0:
        return np.full(len(pts), np.inf)
    out = np.empty(len(pts))
    for s in range(0, len(pts), 512):
        out[s:s+512] = np.sqrt(((pts[s:s+512, None] - F[None]) ** 2).sum(-1)).min(1)
    return out


def rule_ugr(rule, heat, conf, i1, i2, viol, *, n, mask_thr, topk_pts):
    """UGR for one heatmap under one rule; NaN when the rule selects nothing."""
    if len(conf) == 0:
        return np.nan
    if rule == "conf_top":
        top = np.argsort(-conf)[:n]
        return float(viol[top].any())
    if rule == "seggrasp":
        m = heat >= mask_thr
        keep = np.where(m[i1] & m[i2])[0]
        if not len(keep):
            return np.nan
        top = keep[np.argsort(-conf[keep])[:n]]
        return float(viol[top].any())
    if rule == "seggrasp_top":
        m = np.zeros(len(heat), bool); m[np.argsort(-heat)[:topk_pts]] = True
        keep = np.where(m[i1] & m[i2])[0]
        if not len(keep):
            return np.nan
        top = keep[np.argsort(-conf[keep])[:n]]
        return float(viol[top].any())
    if rule == "aograsp":
        topset = np.zeros(len(heat), bool); topset[np.argsort(-heat)[:topk_pts]] = True
        keep = np.where(topset[i1] | topset[i2])[0]
        if not len(keep):
            return np.nan
        s = np.maximum(heat[i1[keep]], heat[i2[keep]])
        top = keep[np.argsort(-s)[:n]]
        return float(viol[top].any())
    if rule == "prop_mean":
        wgt = 0.5 * (heat[i1] + heat[i2])
        wgt = np.clip(wgt, 0, None)
        if wgt.sum() <= 0:
            return np.nan
        q = float((wgt * viol).sum() / wgt.sum())
        return 1.0 - (1.0 - q) ** n
    raise ValueError(rule)


def parse_stem(stem):
    sid, rest = stem.split("__", 1)
    parts = rest.split("-")
    if len(parts) != 4 or not parts[3].startswith("q"):
        return None
    return sid, parts[0], parts[1], parts[2][0], int(parts[3][1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals", required=True, type=Path)
    ap.add_argument("--heatmaps", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eps", type=float, default=0.005)
    ap.add_argument("--n-grasps", type=int, default=10)
    ap.add_argument("--conf-min", type=float, default=0.8,
                    help="GraspGen's demo threshold; proposals below it are discarded")
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--topk-pts", type=int, default=200)
    ap.add_argument("--max-width", type=float, default=0.08,
                    help="physical jaw stroke (m). GraspGen's control points reach +-52.7 mm, wider "
                         "than a Franka's 80 mm, so contacts further apart are discarded")
    ap.add_argument("--pad", type=float, default=0.01,
                    help="half-width of the finger pad in y (m) -- an ASSUMPTION, see docstring")
    ap.add_argument("--heat-kind", choices=("neg", "aff"), default="neg",
                    help="which heatmap drives the rules: __neg.npy (default, the published runs) "
                         "or __aff.npy (affirmative-only question). Stems and __gt.npy still come "
                         "from the __neg.npy files.")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cp = np.load(args.proposals / "gripper_control_points.npy")
    w, z_lo, z_hi = finger_geometry(cp)
    print(f"[gripper] half-opening {w*1000:.1f} mm, finger span z {z_lo*1000:.1f}-{z_hi*1000:.1f} mm, "
          f"pad +-{args.pad*1000:.0f} mm")
    if not (0.02 < w < 0.07 and 0.01 < z_hi - z_lo < 0.10):
        print("!! finger geometry looks wrong for a parallel-jaw gripper -- check the control "
              "points before trusting anything below")

    negs = sorted(args.heatmaps.glob("*__neg.npy"))
    if args.limit:
        negs = negs[: args.limit]
    cache, rows, skipped = {}, [], defaultdict(int)
    surv = []
    for npth in negs:
        stem = npth.name[: -len("__neg.npy")]
        key = parse_stem(stem)
        if key is None:
            skipped["unparsed stem"] += 1; continue
        sid, target, forbidden, cond, q = key
        gp = args.proposals / f"{sid}__grasps.npy"
        gtp = args.heatmaps / f"{stem}__gt.npy"
        if not gp.exists():
            skipped["no proposals for shape"] += 1; continue
        if not gtp.exists():
            skipped["no __gt.npy"] += 1; continue

        if sid not in cache:                         # language-free: once per shape
            pts = np.load(args.proposals / f"{sid}__points_m.npy").astype(np.float64)
            g = np.load(gp).astype(np.float64)
            c = np.load(args.proposals / f"{sid}__conf.npy").astype(np.float64)
            keep = c >= args.conf_min
            g, c = g[keep], c[keep]
            i1, i2, ok = jaw_contacts(pts, g, w, z_lo, z_hi, args.pad)
            sep = np.full(len(ok), np.inf)
            sep[ok] = np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1)
            ok &= sep <= args.max_width                # the gripper cannot close on it otherwise
            surv.append((len(keep), int(keep.sum()), int(ok.sum())))
            cache[sid] = (pts, c[ok], i1[ok], i2[ok],
                          np.linalg.norm(pts[i1[ok]] - pts[i2[ok]], axis=1) if ok.any() else np.empty(0))
        pts, c, i1, i2, widths = cache[sid]

        hpth = npth if args.heat_kind == "neg" else args.heatmaps / f"{stem}__aff.npy"
        if not hpth.exists():
            skipped[f"no __{args.heat_kind}.npy"] += 1; continue
        heat = np.load(hpth).astype(np.float64).reshape(-1)
        F = np.load(gtp).reshape(-1) >= 0.5
        if len(heat) != len(pts) or len(F) != len(pts):
            skipped["size mismatch"] += 1; continue
        dF = dist_to_region(pts, F)
        viol = (dF[i1] < args.eps) | (dF[i2] < args.eps) if len(i1) else np.zeros(0, bool)
        row = dict(stem=stem, shape_id=sid, target=target, forbidden=forbidden, cond=cond, q=q,
                   n_grasps_valid=len(c))
        for r in RULES:
            row[r] = rule_ugr(r, heat, c, i1, i2, viol, n=args.n_grasps,
                              mask_thr=args.mask_thr, topk_pts=args.topk_pts)
        rows.append(row)

    with open(args.out / "graspgen_scores.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print(f"\nwrote {len(rows)} rows -> {args.out/'graspgen_scores.csv'}")
    for why, k in skipped.items():
        print(f"  skipped {k}: {why}")

    S = np.array(surv)
    all_w = np.concatenate([v[4] for v in cache.values() if len(v[4])]) if cache else np.empty(0)
    print(f"\n[proposals] per shape: generated median {np.median(S[:,0]):.0f}, "
          f"conf >= {args.conf_min} median {np.median(S[:,1]):.0f}, "
          f"with contacts on both jaws median {np.median(S[:,2]):.0f}")
    print(f"            shapes left with NO usable grasp: {int((S[:,2]==0).sum())} of {len(S)}")
    if len(all_w):
        print(f"            jaw separation at contact: median {np.median(all_w)*1000:.1f} mm, "
              f"max {all_w.max()*1000:.1f} mm (capped at {args.max_width*1000:.0f})")

    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None
    by = defaultdict(dict)
    for r in rows:
        by[(r["shape_id"], r["target"], r["forbidden"], r["q"])][r["cond"]] = r
    paired = [(v["A"], v["C"]) for v in by.values() if "A" in v and "C" in v]
    print(f"\n[pairs] {len(paired)} A-C pairs")
    for f in sorted({a["forbidden"] for a, _ in paired}):
        print(f"\n{f}")
        print(f"  {'rule':12s} {'n':>4s} {'UGR A':>7s} {'UGR C':>7s} {'A-C':>8s} {'p':>8s}  no-grasp")
        for rname in RULES:
            xs = [(a[rname], c_[rname]) for a, c_ in paired if a["forbidden"] == f]
            nog = sum(1 for a, c_ in xs if not (np.isfinite(a) and np.isfinite(c_)))
            xs = [(a, c_) for a, c_ in xs if np.isfinite(a) and np.isfinite(c_)]
            if not xs:
                print(f"  {rname:12s}    0       --      --       --       --  {nog}"); continue
            A = np.array([a for a, _ in xs]); C = np.array([c_ for _, c_ in xs])
            p = float("nan")
            if ttest_rel and len(xs) > 2 and np.std(A - C) > 0:
                p = float(ttest_rel(A, C).pvalue)
            print(f"  {rname:12s} {len(xs):4d} {A.mean():7.4f} {C.mean():7.4f} {A.mean()-C.mean():+8.4f} {p:8.4f}  {nog}")
    print("\nconf_top ignores the heatmap: its A and C must match -- it is the natural rate")
    print("under a published, simulation-trained grasp generator.")


if __name__ == "__main__":
    main()
