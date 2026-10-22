#!/usr/bin/env python3
"""Generate GraspGen grasp proposals once per object -- no language involved.

    # on an rtx-* GPU node, graspgen env, with the CUDA paths exported
    python3 graspgen_propose.py \
        --data $CNEG/data/LASO_dataset --split test \
        --heatmaps $CNEG/heatmaps/pointrefer_v3 --pairs "$PAIRS" \
        --gripper-config $CNEG/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml \
        --out $CNEG/grasps_graspgen --limit 8          # smoke test first

WHY ONCE PER OBJECT. Proposals never see an instruction, so the same set serves
every grounder and every condition. The only thing that differs between the
affirmative and negated runs is the heatmap used to FILTER these proposals.

Scale and object lookup are IMPORTED from make_grasps.py, so the metric size of
every object is exactly what Stage 5 already uses.

Writes, per shape:
    {sid}__points_m.npy   the cloud in metres, ORIGINAL point order
    {sid}__grasps.npy     (K, 4, 4) poses in that same frame
    {sid}__conf.npy       (K,) discriminator confidence
and once: gripper_control_points.npy -- GraspGen's own Franka geometry, which
graspgen_score.py uses to locate the fingers.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.expanduser("~/cneg-release"), type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--heatmaps", required=False, default=None, type=Path,
                    help="used only to decide WHICH shapes need proposals, and their object name")
    ap.add_argument("--pairs", type=Path, nargs="*", default=None)
    ap.add_argument("--gripper-config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--num-grasps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--from-anno", default="", help="comma-separated LASO classes: take shapes from "
                    "anno_<split>.pkl instead of a heatmap folder (no heatmaps needed)")
    args = ap.parse_args()

    for p in (args.repo / "src", args.repo / "src" / "stage5"):
        sys.path.insert(0, str(p))
    import make_grasps as mg
    import torch
    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
    from grasp_gen.robot import load_control_points_for_visualization

    if not torch.cuda.is_available():
        raise SystemExit("no GPU -- run on an rtx-* node")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- which shapes, and what object each is (same lookup as make_grasps) --
    obj_map = mg.load_object_map(args.pairs) if args.pairs else {}
    objects = mg.load_objects(args.data, args.split, "laso")
    shape_obj = {}
    if args.from_anno:                      # shapes straight from LASO's annotations
        import pickle
        want = {c.strip().lower() for c in args.from_anno.split(",") if c.strip()}
        for e in pickle.load(open(args.data / f"anno_{args.split}.pkl", "rb")):
            sid = str(e["shape_id"])
            if e["class"].lower() in want and sid in objects:
                shape_obj.setdefault(sid, obj_map.get(sid, "") or e["class"])
    for npth in (sorted(args.heatmaps.glob("*__neg.npy")) if args.heatmaps else []):
        stem = npth.name[: -len("__neg.npy")]
        sid = stem.split("__")[0]
        if sid in shape_obj or sid not in objects:
            continue
        obj = ""
        mp = args.heatmaps / f"{stem}__meta.json"
        if mp.exists():
            try:
                obj = json.load(open(mp)).get("object", "") or ""
            except (json.JSONDecodeError, OSError):
                obj = ""
        obj = obj or obj_map.get(sid, "")
        if obj:
            shape_obj[sid] = obj
    todo = [s for s in sorted(shape_obj)
            if not (args.out / f"{s}__grasps.npy").exists()]       # resumable
    if args.limit:
        todo = todo[: args.limit]
    print(f"[shapes] {len(shape_obj)} with a known object; {len(todo)} still to do")

    # ---- model + gripper geometry --------------------------------------------
    cfg = load_grasp_cfg(str(args.gripper_config))
    sampler = GraspGenSampler(cfg)
    cp = np.asarray(load_control_points_for_visualization(cfg.data.gripper_name), dtype=np.float64)
    cp = cp.reshape(-1, 3)
    np.save(args.out / "gripper_control_points.npy", cp)
    print(f"[gripper] {cfg.data.gripper_name}: {len(cp)} control points, "
          f"x [{cp[:,0].min():+.4f},{cp[:,0].max():+.4f}]  "
          f"y [{cp[:,1].min():+.4f},{cp[:,1].max():+.4f}]  "
          f"z [{cp[:,2].min():+.4f},{cp[:,2].max():+.4f}]")

    # ---- proposals ------------------------------------------------------------
    t0 = time.time(); done = 0; tcp_gaps = []
    for b in range(0, len(todo), args.batch):
        sids = todo[b : b + args.batch]
        pcs = [mg.to_metres(mg.as_n3(objects[s]), shape_obj[s])[0].astype(np.float32) for s in sids]
        outs = GraspGenSampler.run_inference_batch(
            pcs, sampler, grasp_threshold=-1.0,
            num_grasps=args.num_grasps, topk_num_grasps=args.num_grasps,
            remove_outliers=False)            # keep the cloud exactly as the heatmaps index it
        for s, pc, (g, c) in zip(sids, pcs, outs):
            g = g.detach().cpu().numpy().astype(np.float32)
            c = c.detach().cpu().numpy().astype(np.float32)
            np.save(args.out / f"{s}__points_m.npy", pc)
            np.save(args.out / f"{s}__grasps.npy", g)
            np.save(args.out / f"{s}__conf.npy", c)
            if len(g):                       # frame sanity: grasp origins should sit near the object
                d = np.sqrt(((g[:, None, :3, 3] - pc[None]) ** 2).sum(-1)).min(1)
                tcp_gaps.append(float(np.median(d)))
            done += 1
        print(f"  {done}/{len(todo)}  ({time.time()-t0:.0f}s)")

    if tcp_gaps:
        print(f"\n[frame check] median distance, grasp origin -> nearest cloud point: "
              f"{np.median(tcp_gaps)*1000:.1f} mm")
        print("  Expect roughly 60-120 mm: a Franka grasp origin sits behind the fingers, which")
        print("  span about 66-112 mm along the approach. Near 0 or in metres would mean the")
        print("  proposals and the cloud are in different frames -- stop and report.")


if __name__ == "__main__":
    main()
