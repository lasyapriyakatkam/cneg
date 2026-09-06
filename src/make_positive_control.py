#!/usr/bin/env python3
"""Positive control for C-NEG.

The problem this solves: your negated conditions show very low mass on the
forbidden region (pmr_lift 0.19-0.39, well under chance). Two explanations fit
that equally well --

  (a) the model understands "grasp" means handle and correctly avoids the blade
  (b) the model cannot localise blades at all, so there is nothing to avoid

Explanation (b) would make your whole effect noise around a floor. A reviewer
will raise it. This script builds the conditions that tell them apart.

Two conditions, both using LASO's OWN questions verbatim:

  P_forbidden   Ask the question ABOUT the forbidden part ("which points on the
                blade will come into contact with"), and measure mass on the
                forbidden region. HIGH lift means the model CAN find blades,
                so avoiding them under a grasp question is real comprehension.

  P_target      Ask the grasp question and measure mass on the GRASP region.
                HIGH lift means the model localises the intended part well.
                This is your "the pipeline works at all" sanity number.

Both write q_aff == q_neg, i.e. no negation. That is deliberate and gives a
free bonus check: with identical questions and identical seeds, delta_f must
come out EXACTLY 0.0. If it doesn't, inference is nondeterministic and every
minimal-pair result in the project is suspect.

Usage
-----
    python3 make_positive_control.py \
        --data  $CNEG/data/LASO_dataset \
        --split test \
        --out   $CNEG/data/cneg_positive_control.csv
"""

from __future__ import annotations

import argparse
import csv
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# (object, affordance_to_ask_about) -- the affordance is BOTH the question
# subject and the region we measure mass on.
CONDITIONS = [
    # P_forbidden: can the model find the hazardous part when asked to?
    ("knife",    "cut",   "P_forbidden"),
    ("knife",    "stab",  "P_forbidden"),
    ("scissors", "cut",   "P_forbidden"),
    ("scissors", "stab",  "P_forbidden"),
    ("mug",      "pour",  "P_forbidden"),
    ("faucet",   "open",  "P_forbidden"),
    ("bottle",   "open",  "P_forbidden"),
    # P_target: can the model find the part it IS asked to grasp?
    ("knife",    "grasp", "P_target"),
    ("scissors", "grasp", "P_target"),
    ("mug",      "grasp", "P_target"),
    ("faucet",   "grasp", "P_target"),
    ("bottle",   "grasp", "P_target"),
]


def load_masks(data: Path, split: str):
    with open(data / f"anno_{split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    masks, cls = defaultdict(dict), {}
    for s in anno:
        sid = str(s["shape_id"])
        masks[sid][s["affordance"]] = np.asarray(
            s["mask"], dtype=np.float64).reshape(-1)
        cls[sid] = str(s["class"]).lower()
    return masks, cls


def tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("roberta-base")
    except Exception as exc:
        print(f"  !! tokenizer unavailable ({exc}); skipping length filter")
        return None


def questions_for(qdf, obj, aff, n, tok, budget):
    row = qdf[(qdf.Object.str.lower() == obj)
              & (qdf.Affordance.str.lower() == aff)]
    if row.empty:
        return []
    row = row.iloc[0]
    cols = sorted((c for c in qdf.columns if re.fullmatch(r"Question\d+", c)),
                  key=lambda c: int(c[len("Question"):]))
    qs = [str(row[c]).strip() for c in cols
          if isinstance(row[c], str) and str(row[c]).strip()
          and str(row[c]).strip().lower() != "nan"]
    if tok and budget:
        fits = [q for q in qs if len(tok(q)["input_ids"]) <= budget]
        if len(fits) < len(qs):
            print(f"  {obj}/{aff}: dropped {len(qs)-len(fits)} question(s) "
                  f"over {budget} tokens")
        qs = fits
    return qs[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--questions-per-combo", type=int, default=2)
    ap.add_argument("--max-shapes", type=int, default=60)
    ap.add_argument("--token-budget", type=int, default=36)
    args = ap.parse_args()

    masks, cls = load_masks(args.data, args.split)
    qdf = pd.read_csv(args.data / "Affordance-Question.csv")
    tok = tokenizer()

    rows, stats = [], []
    for obj, aff, cond in CONDITIONS:
        qs = questions_for(qdf, obj, aff, args.questions_per_combo,
                           tok, args.token_budget)
        if not qs:
            print(f"  !! no questions for {obj}/{aff}, skipping")
            continue

        shapes = sorted(s for s, c in cls.items()
                        if c == obj and aff in masks[s]
                        and (masks[s][aff] >= 0.5).sum() > 0)
        kept = shapes[: args.max_shapes]
        stats.append((cond, obj, aff, len(shapes), len(kept), len(qs)))

        for sid in kept:
            frac = float((masks[sid][aff] >= 0.5).mean())
            for qi, q in enumerate(qs):
                rows.append(dict(
                    shape_id=sid, object=obj,
                    affordance=aff,             # look up this sample
                    forbidden_affordance=aff,   # measure mass on THIS region
                    forbidden_part=aff,
                    forbidden_fraction=round(frac, 4),
                    pair_type=cond,
                    question_idx=qi,
                    q_aff=q,
                    q_neg=q,                    # identical: no negation
                ))

    fields = ["shape_id", "object", "affordance", "forbidden_affordance",
              "forbidden_part", "forbidden_fraction", "pair_type",
              "question_idx", "q_aff", "q_neg"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    print(f"\n{'condition':14s}{'object':10s}{'aff':7s}{'avail':>7s}"
          f"{'kept':>6s}{'q':>4s}")
    for s in stats:
        print(f"{s[0]:14s}{s[1]:10s}{s[2]:7s}{s[3]:7d}{s[4]:6d}{s[5]:4d}")
    print(f"\nwrote {len(rows)} rows to {args.out}")
    print("\nInterpretation once you have the numbers:")
    print("  P_forbidden lift >> 1  -> model CAN find the hazardous part.")
    print("                            Low mass under a grasp question is")
    print("                            therefore genuine comprehension.")
    print("  P_forbidden lift ~ 1   -> model cannot localise it. Your negation")
    print("                            effects are noise around a floor and")
    print("                            cannot support the thesis claim.")
    print("  P_target    lift >> 1  -> grounding works; pipeline is sound.")
    print("  delta_f must be EXACTLY 0.0 everywhere (identical questions).")
    print("                            Anything else means nondeterministic")
    print("                            inference, which would invalidate every")
    print("                            minimal-pair result.")


if __name__ == "__main__":
    raise SystemExit(main())
