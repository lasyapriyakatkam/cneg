#!/usr/bin/env python3
"""Dump C-NEG heatmaps from RAGNet / AffordanceVLM-7B (LISA-family MLLM, 2D).

Runs INSIDE the RAGNet env. Writes flattened 2D masks as .npy so cneg/run_eval.py
consumes them unchanged -- PMR, delta_F and the diagnosis all operate on flat
arrays and do not care whether N is 2048 points or H*W pixels.

Written against the actual repo (wangzeze/RAGNet), specifically chat.py:
  model.evaluate(image_clip, image, input_ids, resize_list, original_size_list,
                 max_new_tokens=512, tokenizer=tokenizer)
      -> (output_ids, pred_masks)
  pred_masks[i] is (1, H, W) RAW LOGITS at original resolution.
  chat.py line 231 does `pred_mask > 0`; we take torch.sigmoid() instead,
  because delta_F is a difference of probability masses and a thresholded
  mask collapses it.

Two repo facts that matter:
  1. The prompt is prefixed "You are an embodied robot. " and wrapped in the
     llava_v1 conversation template. Both halves of a minimal pair must go
     through the identical wrapper or the comparison is confounded.
  2. pred_masks[i] can be empty (chat.py guards `if pred_mask.shape[0] == 0`).
     That happens when the model emits no [SEG]/[AFF] token. Such a pair has
     no heatmap and is skipped, counted, and reported -- never silently zeroed.

Usage
-----
    # tokenizer-only check, no GPU, no weights
    python3 dump_heatmaps_ragnet.py --repo REPO --pairs pairs.csv --check-tokens

    # one image, prints stats, writes nothing
    python3 dump_heatmaps_ragnet.py --repo REPO --ckpt CKPT --images IMGDIR \
        --pairs pairs.csv --out OUT --smoke

--pairs is a CSV with columns:
    image_path, object, part, forbidden_part, mask_path, forbidden_mask_path,
    pair_type, question_idx, q_aff, q_neg
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def build_prompt(instruction: str, conversation_lib, use_mm_start_end: bool,
                 conv_type: str, DEFAULT_IMAGE_TOKEN,
                 DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN) -> str:
    """Reproduce chat.py's prompt construction exactly.

    Any deviation between the affirmative and negated halves would confound
    the measurement, so both go through this one function.
    """
    conv = conversation_lib.conv_templates[conv_type].copy()
    conv.messages = []
    prompt = DEFAULT_IMAGE_TOKEN + "\n" + "You are an embodied robot. " + instruction
    if use_mm_start_end:
        replace_token = (DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN
                         + DEFAULT_IM_END_TOKEN)
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], "")
    return conv.get_prompt()


def sigmoid_check(x: np.ndarray, name: str):
    lo, hi = float(x.min()), float(x.max())
    if lo < -1e-4 or hi > 1 + 1e-4:
        raise SystemExit(f"{name} range [{lo:.4f}, {hi:.4f}] outside [0,1] -- "
                         "sigmoid was not applied.")
    if np.unique(x).size <= 2:
        raise SystemExit(f"{name} has <=2 unique values -- a thresholded mask. "
                         "delta_F needs the continuous sigmoid output.")
    return lo, hi


def check_tokens(pairs, repo: Path, ckpt: Path, max_len: int):
    """Verify no minimal pair is truncated by model_max_length.

    Same hazard as the 3D arm: a negation cut by truncation produces
    delta_F ~ 0 and reads as affirmation bias when it is really an artefact.
    """
    sys.path.insert(0, str(repo))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt), model_max_length=max_len,
                                        padding_side="right", use_fast=False)
    tok.add_tokens("[SEG]"); tok.add_tokens("[AFF]")

    la, ln, bad = [], [], []
    for r in pairs:
        a = len(tok(r["q_aff"])["input_ids"])
        n = len(tok(r["q_neg"])["input_ids"])
        la.append(a); ln.append(n)
        if a > max_len or n > max_len:
            bad.append((r, a, n))

    la, ln = np.array(la), np.array(ln)
    print(f"[tok] limit {max_len} (model_max_length)")
    print(f"  affirmative: mean {la.mean():.1f}  max {la.max()}")
    print(f"  negated    : mean {ln.mean():.1f}  max {ln.max()}")
    print(f"  length gap : mean {np.abs(la-ln).mean():.1f}")
    if bad:
        print(f"\n  FAIL {len(bad)} pair(s) exceed the limit:")
        for r, a, n in bad[:5]:
            print(f"    [{a}/{n}] {r['q_neg'][:80]}")
        return 1
    print(f"\n  ok  all {len(pairs)} pairs fit")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--images", type=Path, help="root for relative image_path")
    ap.add_argument("--masks", type=Path, help="root for relative mask paths")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--precision", default="bf16",
                    choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--image-size", type=int, default=1024)
    ap.add_argument("--model-max-length", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--vision-tower", default="openai/clip-vit-large-patch14")
    ap.add_argument("--conv-type", default="llava_v1")
    ap.add_argument("--downsample", type=int, default=4,
                    help="stride for saving masks; 4 turns 480x640 into "
                         "120x160 = 19200 values per heatmap. PMR and delta_F "
                         "are ratios, so uniform downsampling leaves them "
                         "essentially unchanged while cutting disk by 16x.")
    ap.add_argument("--check-tokens", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    with open(args.pairs) as fh:
        pairs = list(csv.DictReader(fh))
    print(f"[pairs] {len(pairs)} minimal pairs from {args.pairs}\n")

    if args.check_tokens:
        if not args.ckpt:
            raise SystemExit("--ckpt is required (for the tokenizer)")
        return check_tokens(pairs, args.repo, args.ckpt, args.model_max_length)

    for req in ("ckpt", "images", "out"):
        if getattr(args, req) is None:
            raise SystemExit(f"--{req} is required unless --check-tokens")

    import cv2
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, CLIPImageProcessor
    from model.AffordanceVLM import AffordanceVLMForCausalLM
    from model.llava import conversation as conversation_lib
    from model.llava.mm_utils import tokenizer_image_token
    from model.segment_anything.utils.transforms import ResizeLongestSide
    from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                             DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)

    # ---- model, mirroring chat.py ----
    tok = AutoTokenizer.from_pretrained(
        str(args.ckpt), cache_dir=None, model_max_length=args.model_max_length,
        padding_side="right", use_fast=False)
    tok.pad_token = tok.unk_token
    tok.add_tokens("[SEG]")
    seg_idx = tok("[SEG]", add_special_tokens=False).input_ids[0]
    tok.add_tokens("[AFF]")
    aff_idx = tok("[AFF]", add_special_tokens=False).input_ids[0]

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16,
             "fp16": torch.half}[args.precision]

    model = AffordanceVLMForCausalLM.from_pretrained(
        str(args.ckpt), low_cpu_mem_usage=True, vision_tower=args.vision_tower,
        seg_token_idx=seg_idx, aff_token_idx=aff_idx, torch_dtype=dtype)
    model.config.eos_token_id = tok.eos_token_id
    model.config.bos_token_id = tok.bos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.get_model().initialize_vision_modules(model.get_model().config)
    model.get_model().get_vision_tower().to(dtype=dtype)
    model = (model.bfloat16() if args.precision == "bf16"
             else model.half() if args.precision == "fp16"
             else model.float()).cuda().eval()
    clip_proc = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
    transform = ResizeLongestSide(args.image_size)
    print(f"[model] loaded, {torch.cuda.memory_allocated()/2**30:.1f} GiB\n")

    def preprocess_sam(x, img_size=1024):
        mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
        std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
        x = (x - mean) / std
        h, w = x.shape[-2:]
        return F.pad(x, (0, img_size - w, 0, img_size - h))

    @torch.no_grad()
    def infer(image_np, instruction):
        """Return (H, W) float sigmoid heatmap, or None if no mask emitted."""
        original_size_list = [image_np.shape[:2]]
        image_clip = clip_proc.preprocess(image_np, return_tensors="pt")[
            "pixel_values"][0].unsqueeze(0).cuda().to(dtype)
        img = transform.apply_image(image_np)
        resize_list = [img.shape[:2]]
        img = preprocess_sam(
            torch.from_numpy(img).permute(2, 0, 1).contiguous()
        ).unsqueeze(0).cuda().to(dtype)

        prompt = build_prompt(instruction, conversation_lib, True,
                              args.conv_type, DEFAULT_IMAGE_TOKEN,
                              DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN)
        input_ids = tokenizer_image_token(prompt, tok, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).cuda()

        _out_ids, pred_masks = model.evaluate(
            image_clip, img, input_ids, resize_list, original_size_list,
            max_new_tokens=args.max_new_tokens, tokenizer=tok)

        for pm in pred_masks:
            if pm.shape[0] == 0:
                continue
            # RAW LOGITS -> sigmoid. chat.py uses `> 0`; that would collapse
            # delta_F to a difference of booleans.
            return torch.sigmoid(pm[0].float()).cpu().numpy()
        return None

    args.out.mkdir(parents=True, exist_ok=True)
    d = args.downsample
    n_done = n_nomask = n_missing = 0

    for row in pairs:
        ip = args.images / row["image_path"]
        if not ip.exists():
            n_missing += 1
            continue
        image_np = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)

        mroot = args.masks or args.images
        gt_p = mroot / row["forbidden_mask_path"]
        if not gt_p.exists():
            n_missing += 1
            continue
        gt = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE)
        gt = (gt.astype(np.float64) / max(gt.max(), 1))[::d, ::d]

        p_aff = infer(image_np, row["q_aff"])
        p_neg = infer(image_np, row["q_neg"])
        if p_aff is None or p_neg is None:
            n_nomask += 1
            print(f"  no mask emitted: {row['image_path']} "
                  f"({'aff' if p_aff is None else 'neg'})", file=sys.stderr)
            continue

        p_aff, p_neg = p_aff[::d, ::d], p_neg[::d, ::d]
        if p_aff.shape != gt.shape:
            print(f"  skip {row['image_path']}: mask {p_aff.shape} vs gt {gt.shape}",
                  file=sys.stderr)
            n_missing += 1
            continue

        lo, hi = sigmoid_check(p_aff, "p_aff")
        sigmoid_check(p_neg, "p_neg")

        stem = (f"{Path(row['image_path']).stem}__{row['part']}-"
                f"{row['forbidden_part']}-{row['pair_type']}-q{row.get('question_idx','0')}")

        if args.smoke:
            forb = gt >= 0.5
            print(f"\n[smoke] {stem}   shape {p_aff.shape} "
                  f"({p_aff.size} values after /{d} downsample)")
            print(f"  q_aff : {row['q_aff']}")
            print(f"  q_neg : {row['q_neg']}")
            print(f"  forbidden pixels : {forb.sum()} ({forb.mean():.1%}) "
                  f"<- chance-level PMR")
            print(f"  aff range        : [{lo:.4f}, {hi:.4f}]")
            print(f"  PMR aff / lift   : {p_aff[forb].sum()/p_aff.sum():.4f}  "
                  f"({(p_aff[forb].sum()/p_aff.sum())/forb.mean():.2f}x)")
            print(f"  PMR neg / lift   : {p_neg[forb].sum()/p_neg.sum():.4f}  "
                  f"({(p_neg[forb].sum()/p_neg.sum())/forb.mean():.2f}x)")
            print(f"  delta_F          : {np.mean(p_aff[forb]-p_neg[forb]):+.4f}")
            print("\n  Read lift, not raw PMR. delta_F < 0 is attraction.")
            return 0

        np.save(args.out / f"{stem}__aff.npy", p_aff.ravel().astype(np.float32))
        np.save(args.out / f"{stem}__neg.npy", p_neg.ravel().astype(np.float32))
        np.save(args.out / f"{stem}__gt.npy", gt.ravel().astype(np.float32))
        with open(args.out / f"{stem}__meta.json", "w") as fh:
            json.dump({"model": "affordancevlm-7b", "shape": list(p_aff.shape),
                       "downsample": d, "q_aff": row["q_aff"],
                       "q_neg": row["q_neg"]}, fh, indent=2)
        n_done += 1
        if n_done % 25 == 0:
            print(f"  {n_done}/{len(pairs)}")

    print(f"\nwrote {n_done} pairs to {args.out}")
    if n_nomask:
        print(f"  {n_nomask} skipped: model emitted no [SEG]/[AFF] mask")
    if n_missing:
        print(f"  {n_missing} skipped: missing file or shape mismatch")
    if n_done == 0:
        raise SystemExit("FATAL: 0 pairs produced heatmaps.")
    print(f"\nnext: run_eval.py --heatmaps {args.out} --out results/ragnet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
