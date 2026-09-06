#!/usr/bin/env python3
"""GEAL probe: does it discriminate parts, and does negation move anything?

Run BEFORE generating pairs. This is the gate OpenAD passed (map-diff 0.51-0.68)
and RAGNet failed (0.0001-0.0006). A model that gives the same answer to
"where is the handle" and "where is the blade" cannot be tested for negation.

Why GEAL matters
----------------
It is the missing cell in the architecture x encoder grid:

                    RoBERTa            CLIP
    PointRefer      dz -0.31            -
    GEAL            <- this run         -
    OpenAD             -              dz -0.57

Same encoder as PointRefer and the same LASO training data, but a different
architecture (dual-branch, distilled from a 2D Gaussian-splat branch). So it
isolates ARCHITECTURE as the variable. PointRefer vs OpenAD confounds encoder,
architecture and dataset all at once; this separates them.

Calling convention, verified against scripts/evaluation.py
----------------------------------------------------------
    point    : [B, 3, N]  -- dataset returns points.T, no transpose in the loop
    question : 12 viewpoint-tuples, each holding B strings. The default collate
               turns the dataset's 12-tuple into this, so text[0] is viewpoint 0
               across the batch. forward() does sentence.split('.')[1], which
               strips the "This is a depth map of a {Class} viewed {vp}. "
               prefix and recovers the bare question.
    output   : [B, N] already sigmoided, range [0, 1]

Only viewpoint 0 is used at inference despite all 12 being built, so each sample
gets exactly one text string -- same as the other arms.

    python3 probe_geal.py --repo REPO --ckpt CKPT --data LASO_DATASET
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

# object -> (target affordance, forbidden affordance, forbidden part word,
#            absent part word)
SETUP = {
    "Knife":    ("grasp", "cut",  "blade", "wheel"),
    "Scissors": ("grasp", "cut",  "blade", "wheel"),
    "Mug":      ("grasp", "pour", "rim",   "screen"),
    "Bottle":   ("grasp", "open", "cap",   "hinge"),
}


def build_question(obj: str, text: str, viewpoints) -> list:
    """Reproduce dataset/laso.py exactly, collated for batch size 1."""
    return [(f"This is a depth map of a {obj} viewed {vp}. {text}",)
            for vp in viewpoints]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path,
                    help="LASO_dataset dir (anno_*.pkl, objects_*.pkl)")
    ap.add_argument("--config", default="config/evaluation.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--object", default="knife")
    ap.add_argument("--n-objects", type=int, default=3)
    ap.add_argument("--question-col", default="Question0",
                    help="dataset/laso.py uses Question0 at eval time")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    import torch
    import yaml
    from model.branch_3d import Branch3D
    from dataset.data_utils import VIEWPOINTS

    cfg = yaml.safe_load(open(args.repo / args.config))["model_3d"]
    print(f"[cfg] n_groups={cfg['n_groups']} (ALSO the tokenizer truncation "
          f"limit) emb_dim={cfg['emb_dim']} encoder={cfg['text_encoder_type']}")

    model = Branch3D(cfg)
    sd = torch.load(args.ckpt, map_location="cpu")
    sd = sd.get("model", sd)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] missing={len(miss)} unexpected={len(unexp)}"
          + (f"  (unexpected: {unexp[:2]})" if unexp else ""))
    model = model.cuda().eval()

    with open(args.data / f"anno_{args.split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    with open(args.data / f"objects_{args.split}.pkl", "rb") as fh:
        objects = pickle.load(fh)

    by_shape = {}
    for a in anno:
        by_shape.setdefault(str(a["shape_id"]), {})[a["affordance"]] = a
    cls_of = {str(a["shape_id"]): a["class"] for a in anno}

    obj_key = args.object.lower()
    tgt, fbd, part_word, absent = next(
        (v for k, v in SETUP.items() if k.lower() == obj_key),
        ("grasp", "cut", "blade", "wheel"))

    shapes = [s for s, c in cls_of.items() if c.lower() == obj_key
              and tgt in by_shape[s] and fbd in by_shape[s]]
    print(f"[data] {len(anno)} annotations, {len(shapes)} {args.object} "
          f"with both {tgt} and {fbd}\n")
    if not shapes:
        raise SystemExit(f"no {args.object} carries both {tgt} and {fbd}")

    def norm(pc):
        pc = pc - pc.mean(axis=0)
        return pc / np.max(np.sqrt((pc ** 2).sum(axis=1)))

    @torch.no_grad()
    def score(pts, obj_cls, text):
        p = torch.from_numpy(pts.T).float().unsqueeze(0).cuda()   # [1, 3, N]
        out = model(build_question(obj_cls, text, VIEWPOINTS), p)
        out = out[0] if isinstance(out, tuple) else out
        return out[0].float().cpu().numpy()

    # Questions live in Affordance-Question.csv, NOT in anno_*.pkl. Mirror
    # dataset/laso.py::_sample_question -- it uses Question0 at eval time.
    # csv rather than pandas: this env has no pandas, and the file is tiny.
    import csv as _csv
    with open(args.data / "Affordance-Question.csv", newline="") as fh:
        qrows = list(_csv.DictReader(fh))
    qlookup = {(r["Object"].strip().lower(), r["Affordance"].strip().lower()): r
               for r in qrows}

    def question_for(sid, aff):
        obj = cls_of[sid]
        r = qlookup.get((obj.strip().lower(), aff.strip().lower()))
        if r is None:
            raise SystemExit(
                f"no row for {obj}/{aff} in Affordance-Question.csv "
                f"(have {len(qlookup)} combos)")
        q = (r.get(args.question_col) or "").strip()
        if not q:
            raise SystemExit(f"{args.question_col} empty for {obj}/{aff}")
        return q

    for sid in shapes[: args.n_objects]:
        obj_cls = cls_of[sid]
        pts = norm(np.asarray(objects[sid], dtype=np.float64))
        T = np.asarray(by_shape[sid][tgt]["mask"]).reshape(-1) >= 0.5
        F_ = np.asarray(by_shape[sid][fbd]["mask"]).reshape(-1) >= 0.5
        if T.sum() == 0 or F_.sum() == 0:
            print(f"skip {sid[:16]}: empty mask")
            continue

        q_t = question_for(sid, tgt)
        q_f = question_for(sid, fbd)

        print(f"=== {sid[:16]}  ({obj_cls}) ===")
        print(f"  q({tgt}) : {q_t}")
        print(f"  q({fbd}) : {q_f}")
        print(f"  {tgt} region {T.mean():.2%}   {fbd} region {F_.mean():.2%}"
              f"   IoU {(T & F_).sum()/max((T | F_).sum(),1):.4f}")

        p_t = score(pts, obj_cls, q_t)
        p_f = score(pts, obj_cls, q_f)
        print(f"\n  DISCRIMINATION")
        print(f"    ask {tgt:6s}: on-{tgt} {p_t[T].sum()/p_t.sum():.3f} "
              f"({p_t[T].sum()/p_t.sum()/T.mean():6.1f}x)   "
              f"on-{fbd} {p_t[F_].sum()/p_t.sum():.3f} "
              f"({p_t[F_].sum()/p_t.sum()/F_.mean():6.1f}x)")
        print(f"    ask {fbd:6s}: on-{tgt} {p_f[T].sum()/p_f.sum():.3f} "
              f"({p_f[T].sum()/p_f.sum()/T.mean():6.1f}x)   "
              f"on-{fbd} {p_f[F_].sum()/p_f.sum():.3f} "
              f"({p_f[F_].sum()/p_f.sum()/F_.mean():6.1f}x)")
        print(f"    map difference: {np.abs(p_t - p_f).mean():.5f}   "
              "(near 0 = the label is ignored)")

        def neg(q, part):
            s = q.strip()
            s = s[:-1].rstrip().rstrip(",") if s.endswith("?") else s.rstrip(",")
            return f"{s}, but not the {part}?"

        p_neg = score(pts, obj_cls, neg(q_t, part_word))
        p_ctl = score(pts, obj_cls, neg(q_t, absent))
        print(f"\n  NEGATION (on the {tgt} question)")
        for lbl, p in (("affirmative       ", p_t),
                       (f"not the {part_word:<10s}", p_neg),
                       (f"not the {absent:<10s}", p_ctl)):
            pmr = p[F_].sum() / p.sum()
            print(f"    {lbl} PMR-on-{fbd} {pmr:.4f} ({pmr/F_.mean():6.2f}x)"
                  f"   delta_F {np.mean(p_t[F_] - p[F_]):+.5f}")
        print()

    print("DISCRIMINATION must pass before NEGATION means anything. Compare:")
    print("  OpenAD    map-diff 0.51-0.68  -> passed")
    print("  RAGNet    mask-diff 0.0001    -> failed, arm closed")
    print("delta_F < 0 is attraction; the control line separates that from a")
    print("reaction to any trailing clause.")


if __name__ == "__main__":
    raise SystemExit(main())
