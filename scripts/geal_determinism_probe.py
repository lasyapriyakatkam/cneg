#!/usr/bin/env python3
"""Locate the source of GEAL's non-determinism.

Gate A found that all three GEAL arms drift on 100% of rows with |d_aff| of
0.26-0.58, while PointRefer is clean and ground truth is bit-identical
everywhere. So it is GEAL's inference, not the corpus or the data loader.

Run this in the cneg_geal env, on a GPU node, TWICE with the same --save path:

    srun --gres=gpu:1 --time=0:30:00 --pty bash
    conda activate cneg_geal
    python3 scripts/geal_determinism_probe.py --repo $HOME/grounders/geal \
        --ckpt $HOME/grounders/geal/ckpt/laso_seen.pt \
        --data $CNEG/data/LASO_dataset \
        --pairs benchmark/cneg_pairs_test_v3.csv --save /tmp/geal_probe.npz
    # then, in a SEPARATE process:
    python3 scripts/geal_determinism_probe.py ... --save /tmp/geal_probe.npz

It separates three independent causes:

  TEST 1  un-restored weights. Instantiates the model twice IN ONE PROCESS and
          loads the same checkpoint into both. Any parameter that differs is
          not in the checkpoint, so load_state_dict(strict=False) left it at a
          fresh random init -- which is different in every process. This is the
          prime suspect: dump_heatmaps_geal.py prints "architecture does not
          match the checkpoint -- stop." and then does not stop.

  TEST 2  sampling inside forward(). Scores the same input twice back to back
          in one process. Any difference is randomness in the forward pass
          (dropout left on, stochastic point grouping, Gaussian-splat
          sampling), independent of how weights were loaded.

  TEST 3  cross-process. Compares this run against the saved arrays from a
          previous process. Large here but zero in TEST 2 points at TEST 1 or
          at ordering (VIEWPOINTS iterated from a set, whose order varies with
          PYTHONHASHSEED).

It also reports module training flags after .eval(), the VIEWPOINTS container
type, and the cuDNN determinism settings.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np


def normalize_point_cloud(pc: np.ndarray) -> np.ndarray:
    pc = pc - pc.mean(axis=0)
    return pc / np.max(np.sqrt((pc ** 2).sum(axis=1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--config", default="config/evaluation.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--save", type=Path, default=Path("/tmp/geal_probe.npz"))
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    import torch
    import yaml
    from model.branch_3d import Branch3D
    from dataset.data_utils import VIEWPOINTS

    cfg = yaml.safe_load(open(args.repo / args.config))["model_3d"]
    print(f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', '<unset>')}  "
          f"torch={torch.__version__}  cuda={torch.version.cuda}")
    print(f"cudnn.deterministic={torch.backends.cudnn.deterministic}  "
          f"benchmark={torch.backends.cudnn.benchmark}")

    # ---------------------------------------------------------- VIEWPOINTS
    print("\n" + "=" * 70)
    print("VIEWPOINTS container")
    print("=" * 70)
    print(f"  type={type(VIEWPOINTS).__name__}  len={len(VIEWPOINTS)}")
    print(f"  first two: {list(VIEWPOINTS)[:2]}")
    if isinstance(VIEWPOINTS, (set, frozenset)):
        print("  !! it is a SET -- iteration order varies with PYTHONHASHSEED,")
        print("  !! so viewpoint 0 (the one forward() reads) changes per process.")
    else:
        print("  ok: ordered container, viewpoint 0 is stable across processes.")

    # ---------------------------------------------- TEST 1: un-restored weights
    print("\n" + "=" * 70)
    print("TEST 1  un-restored weights (two inits, one process, same ckpt)")
    print("=" * 70)
    sd = torch.load(args.ckpt, map_location="cpu")
    sd = sd.get("model", sd)
    torch.manual_seed(0)
    m1 = Branch3D(cfg)
    miss, unexp = m1.load_state_dict(sd, strict=False)
    torch.manual_seed(12345)                      # different seed on purpose
    m2 = Branch3D(cfg)
    m2.load_state_dict(sd, strict=False)

    print(f"  checkpoint: {len(miss)} MISSING keys, {len(unexp)} unexpected")
    if miss:
        for k in miss[:8]:
            print(f"    missing: {k}")
        if len(miss) > 8:
            print(f"    ... and {len(miss)-8} more")

    d1, d2 = dict(m1.named_parameters()), dict(m2.named_parameters())
    differing = [k for k in d1 if not torch.equal(d1[k].data, d2[k].data)]
    n_elem = sum(d1[k].numel() for k in differing)
    total = sum(p.numel() for p in d1.values())
    print(f"\n  parameters differing between the two loads: "
          f"{len(differing)}/{len(d1)} tensors, "
          f"{n_elem}/{total} elements ({n_elem/max(total,1):.1%})")
    for k in differing[:8]:
        print(f"    random per process: {k}  {tuple(d1[k].shape)}")
    if differing:
        print("\n  >>> CAUSE FOUND. These weights are NOT in the checkpoint, so")
        print("  >>> load_state_dict(strict=False) left them randomly")
        print("  >>> initialised -- differently in every process. Every GEAL")
        print("  >>> number in the thesis is partly a function of that draw.")
    else:
        print("  ok: the checkpoint fully determines the weights.")

    del m2
    model = m1.cuda().eval()

    # ------------------------------------------------- modules still training
    train_mode = [n for n, m in model.named_modules() if m.training]
    drops = [n for n, m in model.named_modules()
             if m.__class__.__name__.lower().startswith("dropout")]
    print(f"\n  modules still in training mode after .eval(): {len(train_mode)}")
    for n in train_mode[:5]:
        print(f"    {n}")
    print(f"  dropout modules present: {len(drops)}")

    # ------------------------------------------------------------- load data
    with open(args.data / f"anno_{args.split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    with open(args.data / f"objects_{args.split}.pkl", "rb") as fh:
        objects = pickle.load(fh)
    masks, cls_of = {}, {}
    for a in anno:
        sid = str(a["shape_id"])
        masks.setdefault(sid, {})[a["affordance"]] = np.asarray(
            a["mask"], dtype=np.float64).reshape(-1)
        cls_of[sid] = a["class"]
    rows = [r for r in csv.DictReader(open(args.pairs))
            if str(r["shape_id"]) in objects and str(r["shape_id"]) in masks]
    rows = rows[: args.n]
    print(f"\n  probing {len(rows)} pairs")

    @torch.no_grad()
    def score(pts, obj_cls, text):
        q = [(f"This is a depth map of a {obj_cls} viewed {vp}. {text}",)
             for vp in VIEWPOINTS]
        p = torch.from_numpy(pts.T).float().unsqueeze(0).cuda()
        out = model(q, p)
        out = out[0] if isinstance(out, tuple) else out
        return out[0].float().cpu().numpy()

    # ------------------------------------------- TEST 2: sampling in forward
    print("\n" + "=" * 70)
    print("TEST 2  same input scored twice, same process")
    print("=" * 70)
    first, second = [], []
    for r in rows:
        sid = str(r["shape_id"])
        pts = normalize_point_cloud(np.asarray(objects[sid], dtype=np.float64))
        c = cls_of[sid]
        first.append(score(pts, c, r["q_aff"]))
        second.append(score(pts, c, r["q_aff"]))
    A, Bv = np.stack(first), np.stack(second)
    d_in = np.abs(A - Bv)
    print(f"  max |delta| = {d_in.max():.6e}   mean = {d_in.mean():.6e}")
    print(f"  rows differing at all: {int((d_in.max(axis=1) > 0).sum())}/{len(rows)}")
    if d_in.max() > 1e-5:
        print("  >>> forward() SAMPLES. Randomness inside the model, not just")
        print("  >>> at init: dropout left on, stochastic grouping, or splat")
        print("  >>> sampling. This also means a single dump is one draw.")
    elif d_in.max() > 0:
        print("  tiny nonzero: non-deterministic cuDNN kernels, not sampling.")
    else:
        print("  ok: bit-identical within the process.")

    # -------------------------------------------------- TEST 3: cross-process
    print("\n" + "=" * 70)
    print("TEST 3  this process vs a previous one")
    print("=" * 70)
    ids = np.array([f"{r['shape_id']}|{r.get('pair_type','')}|"
                    f"{r.get('question_idx','0')}" for r in rows])
    if args.save.exists():
        prev = np.load(args.save, allow_pickle=True)
        if list(prev["ids"]) != list(ids):
            print("  saved run used different rows -- delete --save and redo.")
        else:
            d_x = np.abs(prev["aff"] - A)
            print(f"  max |delta| = {d_x.max():.6e}   mean = {d_x.mean():.6e}")
            print(f"  rows differing: {int((d_x.max(axis=1) > 0).sum())}/{len(rows)}")
            if d_x.max() > 1e-5:
                print("  >>> CROSS-PROCESS DRIFT CONFIRMED. With TEST 2 clean,")
                print("  >>> the cause is per-process state: un-restored weights")
                print("  >>> (TEST 1) or set-ordered VIEWPOINTS, not sampling.")
            else:
                print("  ok: reproducible across processes.")
    else:
        print(f"  no previous run at {args.save} -- saving. Re-run this script")
        print("  in a SEPARATE process with the same --save to get the number.")
    np.savez(args.save, aff=A, ids=ids)

    print("\n" + "=" * 70)
    print("READING THE RESULT")
    print("=" * 70)
    print("  TEST 1 differing + TEST 2 clean + TEST 3 drift -> un-restored weights")
    print("  TEST 2 drift                                   -> sampling in forward")
    print("  TEST 1 clean + TEST 2 clean + TEST 3 drift     -> ordering/env state")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
