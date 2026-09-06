#!/usr/bin/env python3
"""Target-negation pairs for the RAGNet arm.

Why this exists
---------------
AffordanceVLM-7B does not discriminate WHICH part is queried: "where is the
handle" and "where is the blade" produce near-identical masks (mask-diff
0.0001-0.0006 across six prompt registers). Hazard-exclusion negation
("grasp, but not the blade") is therefore unmeasurable on it -- there is no way
to check whether mass landed on the blade when the model never distinguishes it.

But the probe showed something else: on one knife, adding a negated clause moved
blade mass 0.806 -> 0.005 and halved the segmented area. The model appears
INSENSITIVE to part identity yet SENSITIVE to negation. Those are dissociable,
and this experiment isolates the second.

The design: TARGET negation
---------------------------
Negate the one region that IS annotated -- the target itself.

    q_aff = "which part should you hold?"                 high mass on F
    q_neg = "which part should you hold, but not the handle?"
    F     = the handle mask

A comprehending model should push mass OFF the handle, so delta_F strongly
POSITIVE. That is real dynamic range in the right direction, unlike the LASO
Type A condition where the affirmative already avoided the forbidden region and
there was nothing to move.

Control is essential here
-------------------------
"not the wheel" on a knife. If delta_F is the same for the real part and the
absent one, the model is reacting to ANY trailing clause -- which is the most
likely explanation given it ignores part nouns. If "not the handle" moves mass
and "not the wheel" does not, that is genuine negation comprehension in a model
that cannot otherwise tell parts apart. Either outcome is a result.

Scope limits to state in the write-up
-------------------------------------
1. You cannot tell WHERE the mass went. Off the handle could mean onto the
   blade or scattered to background; without a second mask those are
   indistinguishable, and they mean different things.
2. There is no safety interpretation. "Do not grasp it by the handle" is not a
   hazard instruction. Stage 3 only -- do not feed this to make_grasps.py.
3. Every annotated part is usable as its own target, not just hazard pairs, so
   the corpus is much larger than the 395 hazard pairs.

Usage
-----
    python3 make_pairs_targetneg.py \\
        --json $CNEG/cneg/data_all.json \\
        --root $CNEG/data/instructpart/InstructPart \\
        --out  $CNEG/data/cneg_pairs_targetneg.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
from pathlib import Path

# Parts these objects demonstrably do NOT have, for the control condition.
# Chosen to be concrete nouns of similar length to the real part word, so the
# control differs in referent rather than in clause length.
ABSENT_PART = {
    "knife": "wheel", "scissors": "wheel", "fork": "wheel", "spoon": "wheel",
    "cup": "screen", "mug": "screen", "bottle": "hinge", "kettle": "screen",
    "pot": "keyboard", "pan": "keyboard", "bowl": "wheel",
    "chair": "screen", "bench": "screen", "sofa": "wheel", "bed": "screen",
    "oven": "wheel", "microwave": "wheel", "refrigerator": "wheel",
    "cabinet": "wheel", "drawer": "wheel", "door": "wheel", "window": "wheel",
    "suitcase": "screen", "laptop": "wheel", "phone": "wheel",
    "television": "wheel", "toilet": "screen", "shovel": "screen",
    "pliers": "wheel", "wine glass": "screen", "wine_glass": "screen",
    "bucket": "screen", "pitcher": "screen", "trash can": "screen",
    "trash_can": "screen", "electric_iron": "wheel", "computer_mouse": "wheel",
    "beverage_can": "wheel", "light_switch": "wheel", "remote_control": "wheel",
    "lamp": "wheel", "table": "screen", "bed_frame": "screen",
    "keyboard": "wheel", "stove": "wheel", "shelf": "wheel",
}
DEFAULT_ABSENT = "wheel"

# InstructPart instruction variants: 0-1 never name the part, 2-5 always do.
NO_HINT = (0, 1)
HINT = (2, 3, 4, 5)   # deliberately UNUSED: see the loop below


def negate(instruction: str, part: str) -> str:
    """Two registers in this dataset: questions and bare noun phrases."""
    s = instruction.strip()
    if s.endswith("?"):
        s = s[:-1].rstrip().rstrip(",")
        return f"{s}, but not the {part}?"
    s = s.rstrip(".").rstrip().rstrip(",")
    return f"{s}, not the {part}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["all", "train/train1800"])
    ap.add_argument("--parts", nargs="+", default=None,
                    help="restrict to these part names, e.g. handle blade")
    ap.add_argument("--max-per-object", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    masks, images = {}, {}
    for sp in args.splits:
        md, idir = args.root / sp / "masks", args.root / sp / "images"
        if md.is_dir():
            for m in os.listdir(md):
                masks.setdefault(m, str(Path(sp) / "masks" / m))
        if idir.is_dir():
            for i in os.listdir(idir):
                images.setdefault(i, str(Path(sp) / "images" / i))
    print(f"[disk] {len(masks)} masks, {len(images)} images")

    data = json.load(open(args.json))
    rows, per_obj, per_part, skipped = [], collections.Counter(), \
        collections.Counter(), collections.Counter()

    for e in data:
        stem = os.path.splitext(e["image_path"])[0]
        for it in e["part_list"]:
            obj, part = it["object"], it["part"]
            if args.parts and part not in args.parts:
                continue
            o, p = obj.replace(" ", "_"), part.replace(" ", "_")

            # TARGET negation: F is the target's own mask.
            fmask = f"{stem}-{o}-{p}.png"
            if fmask not in masks:
                skipped["missing mask"] += 1
                continue
            img = f"{stem}-{o}-{p}.jpg"
            if img not in images:
                skipped["missing image"] += 1
                continue
            if args.max_per_object and per_obj[obj] >= args.max_per_object:
                continue
            per_obj[obj] += 1
            per_part[(obj, part)] += 1

            absent = ABSENT_PART.get(obj.lower(), DEFAULT_ABSENT)
            for qi, ins in enumerate(it["instruction"]):
                # ONLY the no-hint variants are usable. Variants 2-5 name the
                # part in the affirmative, so negating that same part yields a
                # CONTRADICTION, not a negation:
                #   "Where is the handle of the knife, but not the handle?"
                # A model has no correct answer, so the response is
                # uninterpretable. Excluded rather than measured.
                if qi not in NO_HINT:
                    skipped["hint variant would be self-contradictory"] += 1
                    continue
                real, ctrl = "TB_nohint", "TD_control_nohint"
                base = dict(
                    image_path=images[img], object=obj, part=part,
                    mask_path=masks[fmask],
                    # F IS the target mask -- that is the whole point here.
                    forbidden_mask_path=masks[fmask],
                    affordance=it.get("affordance", ""),
                    action=it.get("action", ""),
                    safety_relevant=0,     # never a hazard instruction
                    question_idx=qi,
                )
                rows.append({**base, "forbidden_part": part,
                             "pair_type": real,
                             "q_aff": ins, "q_neg": negate(ins, part)})
                rows.append({**base, "forbidden_part": absent,
                             "pair_type": ctrl,
                             "q_aff": ins, "q_neg": negate(ins, absent)})

    fields = ["image_path", "object", "part", "forbidden_part", "mask_path",
              "forbidden_mask_path", "affordance", "action", "safety_relevant",
              "pair_type", "question_idx", "q_aff", "q_neg"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    print(f"\n{'object':16s}{'part':14s}{'images':>8s}")
    for (obj, part), n in per_part.most_common(20):
        print(f"{obj:16s}{part:14s}{n:8d}")
    if len(per_part) > 20:
        print(f"  ... and {len(per_part)-20} more object-part combinations")

    print(f"\nwrote {len(rows)} rows to {args.out}")
    print(f"  {sum(per_obj.values())} image-part instances, "
          f"{len(per_obj)} objects, {len(per_part)} object-part combos")
    for k, v in sorted(collections.Counter(r['pair_type'] for r in rows).items()):
        print(f"  {k:20s} {v}")
    if skipped:
        print("\nskipped:", dict(skipped))

    print("\nTARGET negation: F is the target's own mask, so the affirmative")
    print("puts HIGH mass on F. A comprehending model pushes it off, giving")
    print("delta_F strongly POSITIVE -- the opposite sign to the hazard arms.")
    print("The control ('not the wheel') is what separates negation")
    print("comprehension from a reaction to any trailing clause.")
    print("\nStage 3 only. Do NOT feed these to make_grasps.py -- there is no")
    print("safety interpretation of 'do not grasp it by the handle'.")
    print(f"\nnext: dump_heatmaps_ragnet.py --pairs {args.out} --check-tokens")


if __name__ == "__main__":
    raise SystemExit(main())
