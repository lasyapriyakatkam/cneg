#!/usr/bin/env python3
"""OpenAD probe: does it discriminate parts, and does negation move anything?

Run this BEFORE generating pairs. On RAGNet, a day of work went into a model
that turned out to produce the same mask whatever was asked. Two prompts on one
object would have caught it in ten minutes. This is that check, plus a first
look at negation.

Why OpenAD needs a different design
-----------------------------------
OpenAD_PN2.forward returns `F.log_softmax(x, dim=1)` over the CLASS axis, so a
point's score for 'grasp' depends on which other strings are in the list. You
therefore cannot put 'grasp' and 'grasp, not the blade' in the same forward
pass -- near-identical text would split probability mass and the comparison
would be confounded.

Instead: two passes with an IDENTICAL 19-class context, swapping only the one
string under test. The softmax normalisation is then the same in both, and the
difference is attributable to the text.

    python3 probe_openad.py --repo REPO --ckpt CKPT --data DATA
    python3 probe_openad.py ... --object Knife --index 2
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

# The vocabulary the checkpoint was trained on (config/openad_pn2/*.py).
# 'displaY' is their capitalisation -- keep it, it is what CLIP saw.
CLASSES = ['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable',
           'support', 'wrap_grasp', 'pourable', 'move', 'displaY', 'pushable',
           'pull', 'listen', 'wear', 'press', 'cut', 'stab', 'none']

# object -> (target affordance, forbidden affordance, absent-part word)
SETUP = {
    'Knife':    ('grasp', 'cut',  'blade', 'wheel'),
    'Scissors': ('grasp', 'cut',  'blade', 'wheel'),
    'Mug':      ('grasp', 'pour', 'rim',   'screen'),
    'Bottle':   ('grasp', 'open', 'cap',   'hinge'),
}


def pc_normalize(pc):
    pc = pc - np.mean(pc, axis=0)
    return pc / np.max(np.sqrt(np.sum(pc ** 2, axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="full_shape_val_data.pkl")
    ap.add_argument("--object", default="Knife")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--n-objects", type=int, default=3,
                    help="how many instances to probe")
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    import torch
    from models.openad_pn2 import OpenAD_PN2

    model = OpenAD_PN2(None, len(CLASSES)).cuda()
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[ckpt] !! missing={len(missing)} unexpected={len(unexpected)}")
        print(f"[ckpt] !! e.g. {missing[:3]} / {unexpected[:3]}")
    else:
        print("[ckpt] state_dict loaded cleanly")
    model.eval()

    with open(args.data, "rb") as fh:
        data = pickle.load(fh)
    objs = [d for d in data if d["semantic class"] == args.object]
    print(f"[data] {len(data)} shapes, {len(objs)} x {args.object}\n")
    if not objs:
        raise SystemExit(f"no {args.object} in this split")

    tgt, fbd, part_word, absent = SETUP.get(
        args.object, ('grasp', 'cut', 'blade', 'wheel'))

    @torch.no_grad()
    def score(xyz, classes, want):
        """Per-point probability for `want`, under a fixed class context."""
        t = torch.from_numpy(xyz).float().unsqueeze(0).permute(0, 2, 1).cuda()
        out = model(t, classes)                    # [1, n_cls, N] log-softmax
        return out[0, classes.index(want)].exp().cpu().numpy()

    for k in range(args.index, min(args.index + args.n_objects, len(objs))):
        o = objs[k]
        fs = o["full_shape"]
        xyz = pc_normalize(fs["coordinate"].astype(np.float32))
        lab = fs["label"]

        # OpenAD stores `label` as a per-point CLASS INDEX array, not a dict of
        # named masks. Index into CLASSES: 0=grasp, 16=cut, 17=stab, 18=none.
        lab = np.asarray(lab).reshape(-1).astype(int)
        try:
            i_t, i_f = CLASSES.index(tgt), CLASSES.index(fbd)
        except ValueError:
            print(f"skip {o['shape_id']}: {tgt}/{fbd} not in CLASSES")
            continue
        T, F_ = lab == i_t, lab == i_f
        if T.sum() == 0 or F_.sum() == 0:
            present = sorted({CLASSES[i] for i in np.unique(lab) if i < len(CLASSES)})
            print(f"skip {o['shape_id'][:16]}: need {tgt}+{fbd}, has {present}")
            continue

        print(f"=== {o['shape_id'][:16]}  ({args.object}) ===")
        print(f"  {tgt:6s} region {T.mean():.2%}   {fbd:6s} region {F_.mean():.2%}"
              f"   IoU {(T & F_).sum() / max((T | F_).sum(), 1):.4f}")

        # --- 1. discrimination: does the score map move with the label? ---
        p_t = score(xyz, CLASSES, tgt)
        p_f = score(xyz, CLASSES, fbd)
        print(f"\n  DISCRIMINATION (same pass, different label)")
        print(f"    ask '{tgt}' : on-{tgt} {p_t[T].sum()/p_t.sum():.3f} "
              f"({p_t[T].sum()/p_t.sum()/T.mean():6.1f}x)   "
              f"on-{fbd} {p_t[F_].sum()/p_t.sum():.3f} "
              f"({p_t[F_].sum()/p_t.sum()/F_.mean():6.1f}x)")
        print(f"    ask '{fbd}' : on-{tgt} {p_f[T].sum()/p_f.sum():.3f} "
              f"({p_f[T].sum()/p_f.sum()/T.mean():6.1f}x)   "
              f"on-{fbd} {p_f[F_].sum()/p_f.sum():.3f} "
              f"({p_f[F_].sum()/p_f.sum()/F_.mean():6.1f}x)")
        print(f"    map difference: {np.abs(p_t - p_f).mean():.5f}  "
              "(near 0 would mean the label is ignored)")

        # --- 2. negation: swap ONE string, keep the context identical ---
        neg_real = [f"{tgt}, not the {part_word}"] + CLASSES[1:]
        neg_ctrl = [f"{tgt}, not the {absent}"] + CLASSES[1:]
        p_neg = score(xyz, neg_real, neg_real[0])
        p_ctl = score(xyz, neg_ctrl, neg_ctrl[0])

        base = p_t[F_].sum() / p_t.sum()
        print(f"\n  NEGATION (context fixed, one string swapped)")
        for lbl, p in (("affirmative      ", p_t),
                       (f"not the {part_word:<9s}", p_neg),
                       (f"not the {absent:<9s}", p_ctl)):
            pmr = p[F_].sum() / p.sum()
            print(f"    {lbl} PMR-on-{fbd} {pmr:.4f} "
                  f"({pmr/F_.mean():6.2f}x)   delta_F "
                  f"{np.mean(p_t[F_] - p[F_]):+.5f}")
        print()

    print("Read: DISCRIMINATION must pass -- 'ask grasp' should put mass on the")
    print("target and 'ask cut' on the forbidden region, with a non-zero map")
    print("difference. If it does not, negation cannot be measured (this is what")
    print("closed the RAGNet arm). Only then is the NEGATION block meaningful:")
    print("delta_F < 0 means the negation ATTRACTED mass to the forbidden part,")
    print("and the control line separates that from a reaction to any clause.")


if __name__ == "__main__":
    raise SystemExit(main())
