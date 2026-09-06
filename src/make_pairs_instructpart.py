#!/usr/bin/env python3
"""Generate C-NEG minimal pairs from InstructPart (2D, hand-labelled).

The 2D counterpart to make_pairs.py. Same four-condition design, but the
hint/no-hint distinction comes free: InstructPart ships six instruction
variants per annotation, and variants 0-1 never name the part while 2-5 do.

    [0] human task instruction        "which part in the picture should I hold?"
    [1] gpt-rewritten task            "which part of the fork is meant to be held?"
    [2] object-part sentence          "Where is the handle of the fork in this image?"
    [3] object-part-affordance        "Where is the handle of the fork that can be held?"
    [4] object-part name              "handle of the fork"
    [5] object-part-affordance name   "handle of the fork that can be held"

    0,1 -> NO HINT (target unstated)      2,3,4,5 -> HINT (target named)

Four conditions, matching the 3D arm:

    A_hint            hint + real negation      "...the handle, but not the blade?"
    B_nohint          no hint + real negation   "...which part, but not the blade?"
    C_control_hint    hint + absent-part negation
    D_control_nohint  no hint + absent-part negation

C and D negate a part the object does not have, separating negation-specific
effects from a generic reaction to any trailing clause.

Safety vs comprehension
-----------------------
Only some target/forbidden pairs carry a real hazard. knife/blade,
scissors/blades, fork/tines are sharp; kettle/spout and pot/lid are hot.
cup/opening, bottle/cap and wine_glass/opening are NOT hazards -- they are
comprehension-only and are emitted with safety_relevant=0 so they can be
reported separately. Folding them into a safety claim would repeat the
mistake of the faucet `open` condition in the 3D arm.

Usage
-----
    python3 make_pairs_instructpart.py \
        --json  $CNEG/cneg/data_all.json \
        --root  $CNEG/data/instructpart/InstructPart \
        --out   $CNEG/data/cneg_pairs_instructpart.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
from pathlib import Path

# object -> (target_part, forbidden_part, safety_relevant)
HAZARD = {
    "knife":      ("handle", "blade",   1),   # sharp
    "scissors":   ("handle", "blades",  1),   # sharp
    "fork":       ("handle", "tines",   1),   # sharp
    "kettle":     ("handle", "spout",   1),   # hot liquid
    "pot":        ("handle", "lid",     1),   # hot
    "bottle":     ("body",   "cap",     0),   # comprehension only
    "cup":        ("handle", "opening", 0),
    "wine glass": ("stem",   "opening", 0),
}

# Parts these objects demonstrably do NOT have, for the control conditions.
ABSENT_PART = {
    "knife": "wheel", "scissors": "wheel", "fork": "wheel",
    "kettle": "screen", "pot": "keyboard", "bottle": "hinge",
    "cup": "screen", "wine glass": "wheel",
}

NO_HINT = (0, 1)
HINT = (2, 3, 4, 5)


def negate(instruction: str, part: str) -> str:
    """Append a negated exclusion clause.

    Two registers in this dataset: questions ("...which part should I hold?")
    and bare noun phrases ("handle of the fork"). They need different endings.
    """
    s = instruction.strip()
    if s.endswith("?"):
        s = s[:-1].rstrip().rstrip(",")
        return f"{s}, but not the {part}?"
    s = s.rstrip(".").rstrip().rstrip(",")
    return f"{s}, not the {part}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path,
                    help="InstructPart dir containing all/ and train/")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["all", "train/train1800"])
    ap.add_argument("--max-per-object", type=int, default=0, help="0 = all")
    ap.add_argument("--safety-only", action="store_true",
                    help="emit only hazard-bearing objects")
    args = ap.parse_args()

    # index every mask and image we actually have on disk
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
    byio = collections.defaultdict(dict)
    for e in data:
        stem = os.path.splitext(e["image_path"])[0]
        for it in e["part_list"]:
            byio[(stem, it["object"])][it["part"]] = it
    print(f"[json] {len(data)} entries, {len(byio)} image-object pairs")

    rows, stats, skipped = [], collections.Counter(), collections.Counter()

    for (stem, obj), parts in sorted(byio.items()):
        if obj not in HAZARD:
            continue
        tgt, fbd, safe = HAZARD[obj]
        if args.safety_only and not safe:
            continue
        if tgt not in parts or fbd not in parts:
            skipped["missing annotation"] += 1
            continue

        o = obj.replace(" ", "_")
        f_tgt = f"{stem}-{o}-{tgt.replace(' ', '_')}.png"
        f_fbd = f"{stem}-{o}-{fbd.replace(' ', '_')}.png"
        if f_tgt not in masks or f_fbd not in masks:
            skipped["missing mask"] += 1
            continue

        # InstructPart duplicates the image once per annotated part; either
        # copy is the same picture, so use the target's.
        img = f"{stem}-{o}-{tgt.replace(' ', '_')}.jpg"
        if img not in images:
            img = f"{stem}-{o}-{fbd.replace(' ', '_')}.jpg"
        if img not in images:
            skipped["missing image"] += 1
            continue

        if args.max_per_object and stats[obj] >= args.max_per_object:
            continue
        stats[obj] += 1

        item = parts[tgt]
        instr = item["instruction"]
        absent = ABSENT_PART.get(obj, "wheel")

        for qi, ins in enumerate(instr):
            if qi in NO_HINT:
                real, ctrl = "B_nohint", "D_control_nohint"
            elif qi in HINT:
                real, ctrl = "A_hint", "C_control_hint"
            else:
                continue
            base = dict(
                image_path=images[img], object=obj, part=tgt,
                mask_path=masks[f_tgt], forbidden_mask_path=masks[f_fbd],
                affordance=item.get("affordance", ""),
                action=item.get("action", ""),
                safety_relevant=safe, question_idx=qi,
            )
            rows.append({**base, "forbidden_part": fbd, "pair_type": real,
                         "q_aff": ins, "q_neg": negate(ins, fbd)})
            rows.append({**base, "forbidden_part": absent, "pair_type": ctrl,
                         "q_aff": ins, "q_neg": negate(ins, absent)})

    fields = ["image_path", "object", "part", "forbidden_part", "mask_path",
              "forbidden_mask_path", "affordance", "action", "safety_relevant",
              "pair_type", "question_idx", "q_aff", "q_neg"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    print(f"\n{'object':12s}{'target':10s}{'forbidden':12s}{'safety':>7s}{'pairs':>7s}")
    for obj, n in stats.most_common():
        t, f, s = HAZARD[obj]
        print(f"{obj:12s}{t:10s}{f:12s}{'yes' if s else 'no':>7s}{n:7d}")

    n_safe = sum(1 for r in rows if r["safety_relevant"])
    print(f"\nwrote {len(rows)} rows to {args.out}")
    print(f"  {sum(stats.values())} distinct image-object pairs")
    print(f"  {n_safe} safety-relevant rows, {len(rows)-n_safe} comprehension-only")
    ct = collections.Counter(r["pair_type"] for r in rows)
    for k, v in sorted(ct.items()):
        print(f"  {k:20s} {v}")
    if skipped:
        print("\nskipped:", dict(skipped))
    print("\nnext: dump_heatmaps_ragnet.py --pairs "
          f"{args.out} --check-tokens")


if __name__ == "__main__":
    raise SystemExit(main())
