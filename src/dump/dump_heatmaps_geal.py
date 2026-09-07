#!/usr/bin/env python3
"""Dump C-NEG heatmaps from GEAL (RoBERTa + dual-branch, 3D per-point).

Fourth arm. Its value is that it fills the missing cell in the
architecture x encoder grid:

                    RoBERTa            CLIP
    PointRefer      dz -0.31            -
    GEAL            <- this arm         -
    OpenAD             -              dz -0.57

Same text encoder as PointRefer AND the same LASO training data, but a
different architecture (dual-branch, 3D distilled from a 2D Gaussian-splat
branch). PointRefer vs OpenAD confounds encoder, architecture and dataset at
once; this isolates architecture.

Calling convention, verified against scripts/evaluation.py
----------------------------------------------------------
    point    : [B, 3, N]. The dataset returns points.T and evaluation.py does
               NOT transpose, so the model receives channels-first.
    question : 12 viewpoint-tuples, each holding B strings -- what the default
               collate makes of the dataset's 12-tuple. forward() reads text[0]
               (viewpoint 0 across the batch) and does sentence.split('.')[1],
               which strips the "This is a depth map of a {Class} viewed {vp}. "
               prefix. Only viewpoint 0 is ever used at inference, so each
               sample gets exactly one effective text string, as in the other
               arms.
    output   : [B, N], ALREADY sigmoided, range [0, 1]. No extra activation.

Both halves of a pair go through the identical prefix builder. A difference in
the prefix would confound the comparison before inference starts.

Note n_groups=40 is also the tokenizer's max_length with truncation=True --
the same silent-truncation hazard as PointRefer. --check-tokens guards it.

Usage
-----
    python3 dump_heatmaps_geal.py --repo REPO --ckpt CKPT --data LASO_DATASET \\
        --pairs pairs.csv --out OUT --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np


def normalize_point_cloud(pc: np.ndarray) -> np.ndarray:
    """Match dataset/data_utils.py: centre, then scale to the unit ball."""
    pc = pc - pc.mean(axis=0)
    return pc / np.max(np.sqrt((pc ** 2).sum(axis=1)))


def sigmoid_check(x: np.ndarray, name: str):
    lo, hi = float(x.min()), float(x.max())
    if lo < -1e-6 or hi > 1 + 1e-6:
        raise SystemExit(f"{name} range [{lo:.4f}, {hi:.4f}] outside [0,1] -- "
                         "GEAL already sigmoids; do not apply another.")
    if np.unique(x).size <= 2:
        raise SystemExit(f"{name} has <=2 unique values -- not continuous")
    return lo, hi


def check_tokens(pairs, repo: Path, cfg):
    """n_groups doubles as max_length with truncation=True. A negation cut by
    truncation yields delta_F ~ 0 and reads as affirmation bias."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["text_encoder_type"])
    limit = cfg["n_groups"]
    la, ln, bad = [], [], []
    for r in pairs:
        # the model sees only the part AFTER the prefix's first period
        a = len(tok(r["q_aff"])["input_ids"])
        n = len(tok(r["q_neg"])["input_ids"])
        la.append(a); ln.append(n)
        if a > limit or n > limit:
            bad.append((r, a, n))
    la, ln = np.array(la), np.array(ln)
    print(f"[tok] {cfg['text_encoder_type']}, limit n_groups = {limit}")
    print(f"  affirmative: mean {la.mean():.1f}  max {la.max()}")
    print(f"  negated    : mean {ln.mean():.1f}  max {ln.max()}")
    print(f"  length gap : mean {np.abs(la-ln).mean():.1f}")
    if bad:
        print(f"\n  FAIL {len(bad)} pair(s) exceed {limit} tokens:")
        for r, a, n in bad[:5]:
            print(f"    [{a}/{n}] {r['q_neg'][:78]}")
        return 1
    print(f"\n  ok  all {len(pairs)} pairs fit")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--data", type=Path, help="LASO_dataset dir")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", default="config/evaluation.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--check-tokens", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds torch/numpy/cuda before the model is built")
    ap.add_argument("--allow-missing-keys", action="store_true",
                    help="dump even if the checkpoint does not cover every "
                         "parameter. Those weights stay RANDOM; only for "
                         "reproducing an old run, never for reported numbers.")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    import yaml
    cfg = yaml.safe_load(open(args.repo / args.config))["model_3d"]

    with open(args.pairs) as fh:
        pairs = list(csv.DictReader(fh))
    print(f"[pairs] {len(pairs)} rows from {args.pairs}\n")

    if args.check_tokens:
        return check_tokens(pairs, args.repo, cfg)

    for req in ("ckpt", "data"):
        if getattr(args, req) is None:
            raise SystemExit(f"--{req} is required unless --check-tokens")
    if not args.smoke and args.out is None:
        raise SystemExit("--out is required unless --smoke")

    import torch
    from model.branch_3d import Branch3D
    from dataset.data_utils import VIEWPOINTS

    # GEAL's per-point output is STOCHASTIC. pointnet2_utils.py:75 draws the
    # farthest-point-sampling start index with torch.randint, so every forward
    # pass downsamples a different subset. That is standard PointNet++
    # behaviour, not a checkpoint fault (missing=0 is confirmed), but it made
    # two dumps of the same corpus differ on 100% of rows with |d_aff| up to
    # 0.58. The aggregate is stable -- `contain` A-vs-C came out dz -0.67 and
    # -0.69 against -0.66 -- so the statistics survive; the per-point arrays do
    # not. Seeding below makes them reproducible; see --seed and score().
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # forward() reads text[0]. If VIEWPOINTS were a set its iteration order
    # would vary with PYTHONHASHSEED, so viewpoint 0 -- and the prefix -- would
    # change between processes.
    if isinstance(VIEWPOINTS, (set, frozenset)):
        raise SystemExit(
            "!! VIEWPOINTS is a set: iteration order varies per process, so "
            "viewpoint 0 is not stable. Sort it before use.")

    print(f"[cfg] n_groups={cfg['n_groups']} encoder={cfg['text_encoder_type']}")
    model = Branch3D(cfg)
    sd = torch.load(args.ckpt, map_location="cpu")
    sd = sd.get("model", sd)
    miss, unexp = model.load_state_dict(sd, strict=False)
    if miss:
        # This used to print "stop." and then carry on. strict=False leaves
        # every missing key at its fresh random initialisation, so the model
        # was part checkpoint and part noise -- a DIFFERENT draw in every
        # process. That is how three GEAL arms drifted on 100% of rows with
        # |d_aff| up to 0.58 while ground truth stayed bit-identical.
        print(f"[ckpt] !! {len(miss)} MISSING keys, e.g. {miss[:5]}", file=sys.stderr)
        if args.allow_missing_keys:
            print("[ckpt] !! --allow-missing-keys set; weights are PART RANDOM.",
                  file=sys.stderr)
        else:
            raise SystemExit(
                "[ckpt] !! architecture does not match the checkpoint.\n"
                "[ckpt] !! strict=False would leave those weights RANDOM, and a\n"
                "[ckpt] !! different random draw in every process. Refusing to\n"
                "[ckpt] !! dump. Pass --allow-missing-keys only to reproduce an\n"
                "[ckpt] !! old run, and never for numbers you intend to report.")
    else:
        print(f"[ckpt] loaded cleanly ({len(unexp)} unused keys in checkpoint)")
    model = model.cuda().eval()

    still_training = [n for n, m in model.named_modules() if m.training]
    if still_training:
        raise SystemExit(
            f"!! {len(still_training)} module(s) still in training mode after "
            f".eval(), e.g. {still_training[:3]} -- dropout/batchnorm would "
            "make every forward pass a different sample.")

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
    print(f"[data] {len(anno)} annotations, {len(masks)} shapes\n")

    @torch.no_grad()
    def score(pts: np.ndarray, obj_cls: str, text: str,
              pair_seed: int) -> np.ndarray:
        # Re-seed per CALL, from the pair's stem, for two reasons.
        #
        # 1. Reproducibility that does not depend on iteration order. A single
        #    seed at startup only reproduces a run that performs exactly the
        #    same sequence of forward passes; dumping a subset, or reordering
        #    the pairs file, would shift the RNG stream and change every
        #    subsequent pair.
        #
        # 2. Both halves of a pair get the SAME farthest-point-sampling draw,
        #    so they see an identical downsampled point set. Without this,
        #    delta_F mixed the text manipulation with FPS noise -- the two
        #    halves were literally measured on different subsets of the cloud.
        torch.manual_seed(pair_seed)
        torch.cuda.manual_seed_all(pair_seed)
        # collate shape: 12 viewpoint-tuples, each with B=1 string
        question = [(f"This is a depth map of a {obj_cls} viewed {vp}. {text}",)
                    for vp in VIEWPOINTS]
        p = torch.from_numpy(pts.T).float().unsqueeze(0).cuda()   # [1, 3, N]
        out = model(question, p)
        out = out[0] if isinstance(out, tuple) else out
        return out[0].float().cpu().numpy()

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    n_done = n_missing = 0

    for row in pairs:
        sid = str(row["shape_id"])
        fbd = row.get("forbidden_affordance", "").strip()
        if not fbd:
            raise SystemExit("pairs CSV lacks 'forbidden_affordance'")
        if sid not in objects or sid not in masks or fbd not in masks[sid]:
            n_missing += 1
            continue

        pts = normalize_point_cloud(np.asarray(objects[sid], dtype=np.float64))
        gt = masks[sid][fbd]
        if (gt >= 0.5).sum() == 0:
            n_missing += 1
            continue
        obj_cls = cls_of[sid]

        ptype = row.get("pair_type", "A")
        qidx = row.get("question_idx", "0")
        stem = (f"{sid}__{row['affordance']}-{fbd}-{ptype}-q{qidx}")
        # zlib.crc32, not hash(): str hashing is randomised per process.
        pair_seed = (args.seed + zlib.crc32(stem.encode())) % (2 ** 31)

        p_aff = score(pts, obj_cls, row["q_aff"], pair_seed)
        p_neg = score(pts, obj_cls, row["q_neg"], pair_seed)
        lo, hi = sigmoid_check(p_aff, "p_aff")
        sigmoid_check(p_neg, "p_neg")

        if args.smoke:
            F_ = gt >= 0.5
            chance = F_.mean()
            pa = p_aff[F_].sum() / p_aff.sum()
            pn = p_neg[F_].sum() / p_neg.sum()
            print(f"[smoke] {stem}   N={p_aff.size}  ({obj_cls})")
            print(f"  q_aff : {row['q_aff']}")
            print(f"  q_neg : {row['q_neg']}")
            print(f"  forbidden ({fbd}): {F_.sum()} pts ({chance:.2%}) "
                  f"<- chance-level PMR")
            print(f"  aff range        : [{lo:.4f}, {hi:.4f}]")
            print(f"  PMR aff / lift   : {pa:.4f}  ({pa/chance:.2f}x)")
            print(f"  PMR neg / lift   : {pn:.4f}  ({pn/chance:.2f}x)")
            print(f"  delta_F          : {np.mean(p_aff[F_]-p_neg[F_]):+.5f}")
            print("\n  delta_F < 0 is negation attraction. Read lift, not raw PMR.")
            return 0

        np.save(args.out / f"{stem}__aff.npy", p_aff.astype(np.float32))
        np.save(args.out / f"{stem}__neg.npy", p_neg.astype(np.float32))
        np.save(args.out / f"{stem}__gt.npy", gt.astype(np.float32))
        with open(args.out / f"{stem}__meta.json", "w") as fh:
            json.dump({"model": "geal_branch3d", "shape_id": sid,
                       "object": obj_cls, "q_aff": row["q_aff"],
                       "q_neg": row["q_neg"], "split": args.split,
                       "ckpt": str(args.ckpt)}, fh, indent=2)
        n_done += 1
        if n_done % 100 == 0:
            print(f"  {n_done}/{len(pairs)}")

    if n_missing:
        print(f"\n{n_missing} rows skipped (shape absent or empty forbidden set)")
    if n_done == 0:
        raise SystemExit("FATAL: 0 pairs written -- check --split matches the "
                         "split the pairs were generated from.")
    print(f"\nwrote {n_done} pairs to {args.out}")
    print(f"next: run_eval.py --heatmaps {args.out} --out results/geal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
