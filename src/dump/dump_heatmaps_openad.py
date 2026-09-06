#!/usr/bin/env python3
"""Dump C-NEG heatmaps from OpenAD (CLIP contrastive, 3D per-point).

Runs INSIDE the OpenAD env. Writes .npy files that cneg/run_eval.py consumes
unchanged.

The one thing that makes this dumper different
----------------------------------------------
`OpenAD_PN2.forward` ends with `F.log_softmax(x, dim=1)` -- a softmax over the
CLASS axis. A point's score for 'grasp' therefore depends on which other strings
are in the list. Putting 'grasp' and 'grasp, not the blade' in the same forward
pass would make two near-identical texts split probability mass against each
other, which is a confound, not a measurement.

So every condition is run with an IDENTICAL 19-class context, swapping only the
string at the target index:

    affirmative : CLASSES                                   (e.g. 'grasp' at 0)
    negated     : CLASSES with position `target_idx` replaced by
                  'grasp, not the blade'

The normalisation context is then the same in both passes and the difference is
attributable to the text. The heatmap is `exp(out[0, target_idx])`, a continuous
per-point probability in [0, 1] -- exactly what delta_F needs.

Usage
-----
    python3 dump_heatmaps_openad.py --repo REPO --ckpt CKPT --data DATA \\
        --pairs pairs.csv --out OUT --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

CLASSES = ['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable',
           'support', 'wrap_grasp', 'pourable', 'move', 'displaY', 'pushable',
           'pull', 'listen', 'wear', 'press', 'cut', 'stab', 'none']


def pc_normalize(pc: np.ndarray) -> np.ndarray:
    """Match dataset/AffordanceNet.py exactly: centre, then scale to unit ball."""
    pc = pc - np.mean(pc, axis=0)
    return pc / np.max(np.sqrt(np.sum(pc ** 2, axis=1)))


def sigmoid_check(x: np.ndarray, name: str):
    lo, hi = float(x.min()), float(x.max())
    if lo < -1e-6 or hi > 1 + 1e-6:
        raise SystemExit(f"{name} range [{lo:.4f}, {hi:.4f}] outside [0,1]")
    if np.unique(x).size <= 2:
        raise SystemExit(f"{name} has <=2 unique values -- not a continuous map")
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--text-encoder", default="clip",
                    choices=["clip", "roberta", "bert", "minilm"],
                    help="MUST match the encoder the checkpoint was trained "
                         "with. The released OpenAD checkpoint is 'clip' and "
                         "predates the patch, so it has no projection layer.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not args.smoke and args.out is None:
        raise SystemExit("--out is required unless --smoke")

    sys.path.insert(0, str(args.repo))
    import torch
    from models.openad_pn2 import OpenAD_PN2

    # The encoder ablation patches OpenAD so the text encoder is chosen by
    # config (see patch_openad_encoder.py). An ablation checkpoint therefore
    # ONLY loads into a model built with the same encoder: the projection is
    # Linear(d_enc -> 512), and d_enc is 512 / 768 / 384 depending on the arm.
    # Passing None here would silently default to 'clip' and mismatch.
    model = OpenAD_PN2({"text_encoder": args.text_encoder},
                       len(CLASSES)).cuda()
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    # Two ways this can go wrong, and both must be fatal -- a randomly
    # initialised or mismatched projection still produces plausible-looking
    # heatmaps, which is the worst failure mode.
    try:
        missing, unexpected = model.load_state_dict(state, strict=False)
    except RuntimeError as e:
        raise SystemExit(
            f"[ckpt] FATAL: {str(e)[:200]}\n"
            f"       --text-encoder={args.text_encoder} does not match "
            f"{args.ckpt}.\n"
            f"       Widths: clip=512, roberta/bert=768, minilm=384.")

    ckpt_has_proj = any("cls_encoder.proj" in k for k in state)
    if not ckpt_has_proj:
        raise SystemExit(
            "[ckpt] FATAL: this checkpoint has no cls_encoder.proj -- it was\n"
            "       trained BEFORE patch_openad_encoder.py, so the projection\n"
            "       in the loaded model is randomly initialised and every\n"
            "       heatmap would be meaningless.\n"
            "       Use an ablation checkpoint from runs/openad_abl_*, or\n"
            "       revert the patch to evaluate the released checkpoint:\n"
            "         python3 patch_openad_encoder.py --repo REPO --revert")
    proj_missing = [k for k in missing if "cls_encoder.proj" in k]
    if proj_missing:
        raise SystemExit(
            f"[ckpt] FATAL: projection keys missing after load "
            f"({proj_missing[:2]}).")
    if missing or unexpected:
        print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print(f"[ckpt]   e.g. missing {missing[:3]}")
    else:
        print("[ckpt] state_dict loaded cleanly")
    print(f"[enc]  {args.text_encoder}")
    model.eval()

    with open(args.data, "rb") as fh:
        shapes = {str(d["shape_id"]): d for d in pickle.load(fh)}
    print(f"[data] {len(shapes)} shapes")

    with open(args.pairs) as fh:
        pairs = list(csv.DictReader(fh))
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"[pairs] {len(pairs)} rows\n")

    @torch.no_grad()
    def score(xyz: np.ndarray, classes: list[str], idx: int) -> np.ndarray:
        t = torch.from_numpy(xyz).float().unsqueeze(0).permute(0, 2, 1).cuda()
        out = model(t, classes)                     # [1, n_cls, N] log-softmax
        return out[0, idx].exp().cpu().numpy()

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    n_done = n_missing = 0

    for row in pairs:
        sid = row["shape_id"]
        if sid not in shapes:
            n_missing += 1
            continue
        d = shapes[sid]
        xyz = pc_normalize(d["full_shape"]["coordinate"].astype(np.float32))
        lab = np.asarray(d["full_shape"]["label"]).reshape(-1).astype(int)

        i_t, i_f = int(row["target_idx"]), int(row["forbidden_idx"])
        forbidden = (lab == i_f).astype(np.float32)
        if forbidden.sum() == 0:
            n_missing += 1
            continue

        # IDENTICAL context in both passes; only the target slot changes.
        ctx_aff = list(CLASSES)
        ctx_aff[i_t] = row["q_aff"]
        ctx_neg = list(CLASSES)
        ctx_neg[i_t] = row["q_neg"]

        p_aff = score(xyz, ctx_aff, i_t)
        p_neg = score(xyz, ctx_neg, i_t)
        lo, hi = sigmoid_check(p_aff, "p_aff")
        sigmoid_check(p_neg, "p_neg")

        stem = (f"{sid}__{row['target_affordance']}-"
                f"{row['forbidden_affordance']}-{row['pair_type']}")

        if args.smoke:
            F_ = forbidden >= 0.5
            chance = F_.mean()
            pa = p_aff[F_].sum() / p_aff.sum()
            pn = p_neg[F_].sum() / p_neg.sum()
            print(f"[smoke] {stem}   N={p_aff.size}")
            print(f"  q_aff : {row['q_aff']}")
            print(f"  q_neg : {row['q_neg']}")
            print(f"  forbidden ({row['forbidden_affordance']}): "
                  f"{F_.sum()} pts ({chance:.2%}) <- chance-level PMR")
            print(f"  aff range        : [{lo:.4f}, {hi:.4f}]")
            print(f"  PMR aff / lift   : {pa:.4f}  ({pa/chance:.2f}x)")
            print(f"  PMR neg / lift   : {pn:.4f}  ({pn/chance:.2f}x)")
            print(f"  delta_F          : {np.mean(p_aff[F_]-p_neg[F_]):+.5f}")
            print("\n  delta_F < 0 is negation attraction. Read lift, not raw PMR.")
            return 0

        np.save(args.out / f"{stem}__aff.npy", p_aff.astype(np.float32))
        np.save(args.out / f"{stem}__neg.npy", p_neg.astype(np.float32))
        np.save(args.out / f"{stem}__gt.npy", forbidden)
        with open(args.out / f"{stem}__meta.json", "w") as fh:
            json.dump({"model": "openad_pn2",
                       "text_encoder": args.text_encoder, "shape_id": sid,
                       "object": row["object"], "q_aff": row["q_aff"],
                       "q_neg": row["q_neg"],
                       "target_idx": i_t, "forbidden_idx": i_f,
                       "safety_relevant": row["safety_relevant"]}, fh, indent=2)
        n_done += 1
        if n_done % 100 == 0:
            print(f"  {n_done}/{len(pairs)}")

    if n_missing:
        print(f"\n{n_missing} rows skipped (shape absent or empty forbidden set)")
    if n_done == 0:
        raise SystemExit("FATAL: 0 pairs written.")
    print(f"\nwrote {n_done} pairs to {args.out}")
    print(f"next: run_eval.py --heatmaps {args.out} --out results/openad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
