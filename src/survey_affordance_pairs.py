#!/usr/bin/env python3
"""Find every viable target/forbidden affordance pair in LASO.

WHY
---
The original SETUP in make_pairs.py covered six combinations, all chosen for
HAZARD exclusion ("grasp it, but not the sharp part"). That was right for the
safety thesis and wrong for the mechanism question: with only four usable
forbidden affordances (cut, stab, pour, open) no hypothesis about WHY the effect
varies can be separated from any other. Six have already been eliminated on
those four points (see notes section 10).

This enumerates every (object, target, forbidden) triple that is actually
measurable, so the condition count can go from ~4 to ~12+.

VIABILITY CRITERIA
------------------
1. Both affordances annotated on the same shape, with >= min_points each.
2. Masks disjoint -- IoU below max_iou. Overlapping regions make "not X"
   incoherent (see the faucet/open confound).
3. Enough shapes to test -- >= min_shapes.
4. A question exists for both (object, affordance) rows in the CSV.

    python3 survey_affordance_pairs.py --data $CNEG/data/LASO_dataset
"""

from __future__ import annotations

import argparse
import collections
import csv
import pickle
import re
from pathlib import Path

import numpy as np

# Affordances that make sense as a GRASP TARGET -- the thing you hold.
TARGETS = {"grasp", "wrap_grasp"}

# Plain-English part word for each forbidden affordance, used in the negation.
# Only needed for combos that survive the viability filter.
PART_WORD = {
    "cut": "blade", "stab": "tip", "pour": "rim", "open": "lid",
    "contain": "inside", "support": "top", "sittable": "seat",
    "press": "button", "display": "screen", "listen": "speaker",
    "wear": "opening", "move": "base", "push": "front", "pull": "back",
    "lay": "surface", "lift": "underside",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--min-shapes", type=int, default=8)
    ap.add_argument("--max-iou", type=float, default=0.05)
    args = ap.parse_args()

    with open(args.data / f"anno_{args.split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    with open(args.data / "Affordance-Question.csv", newline="") as fh:
        qrows = list(csv.DictReader(fh))
    qcols = [c for c in qrows[0] if re.fullmatch(r"Question\d+", c)]
    has_q = {(r["Object"].strip().lower(), r["Affordance"].strip().lower())
             for r in qrows
             if any((r.get(c) or "").strip() for c in qcols)}
    # how many distinct objects share each affordance -- the object-generality
    # variable that item 2 in the notes tried and failed to make work
    aff_objects = collections.Counter(a for _, a in has_q)

    masks, cls = collections.defaultdict(dict), {}
    for a in anno:
        s = str(a["shape_id"])
        masks[s][a["affordance"]] = np.asarray(a["mask"]).reshape(-1)
        cls[s] = a["class"].lower()
    print(f"[data] {len(anno)} annotations, {len(masks)} shapes, "
          f"split={args.split}\n")

    by_obj = collections.defaultdict(list)
    for s, c in cls.items():
        by_obj[c].append(s)

    rows = []
    for obj, shapes in sorted(by_obj.items()):
        affs = sorted({a for s in shapes for a in masks[s]})
        for tgt in sorted(TARGETS & set(affs)):
            for fbd in affs:
                if fbd == tgt or fbd == "none":
                    continue
                if (obj, tgt) not in has_q or (obj, fbd) not in has_q:
                    continue
                ok, ious = 0, []
                for s in shapes:
                    if tgt not in masks[s] or fbd not in masks[s]:
                        continue
                    A = masks[s][tgt] >= 0.5
                    B = masks[s][fbd] >= 0.5
                    if A.sum() < args.min_points or B.sum() < args.min_points:
                        continue
                    u = (A | B).sum()
                    iou = float((A & B).sum() / u) if u else 0.0
                    if iou > args.max_iou:
                        continue
                    ious.append(iou)
                    ok += 1
                if ok >= args.min_shapes:
                    rows.append((obj, tgt, fbd, ok, float(np.mean(ious)),
                                 aff_objects[fbd],
                                 PART_WORD.get(fbd, "?")))

    rows.sort(key=lambda r: -r[3])
    existing = {("knife", "grasp", "cut"), ("knife", "grasp", "stab"),
                ("scissors", "grasp", "cut"), ("scissors", "grasp", "stab"),
                ("mug", "grasp", "pour"), ("faucet", "grasp", "open"),
                ("bottle", "grasp", "open")}

    print(f"{'object':12s}{'target':12s}{'forbidden':12s}{'shapes':>7s}"
          f"{'IoU':>7s}{'objs':>6s}  {'part word':12s} status")
    print("-" * 82)
    n_new = 0
    for obj, tgt, fbd, n, iou, nobj, word in rows:
        tag = "existing" if (obj, tgt, fbd) in existing else "** NEW **"
        n_new += tag == "** NEW **"
        flag = "  <- no part word!" if word == "?" else ""
        print(f"{obj:12s}{tgt:12s}{fbd:12s}{n:7d}{iou:7.4f}{nobj:6d}  "
              f"{word:12s} {tag}{flag}")

    print(f"\n{len(rows)} viable combinations, {n_new} new")
    fbds = sorted({r[2] for r in rows})
    print(f"forbidden affordances available: {', '.join(fbds)}")
    print(f"  (the study currently uses only cut, stab, pour, open)")
    print("\nAdd the NEW rows to COMBOS in make_pairs.py with "
          "safety_relevant=0.\nFill any '?' part words by hand before use.")


if __name__ == "__main__":
    raise SystemExit(main())
