#!/usr/bin/env python3
"""Type B minimal pairs: extract templates for review, then expand them.

Type A gives the model the answer in the affirmative half ("...on the handle...")
so the negation is redundant and there is little room for an effect. Type B
strips the part name, forcing the model to infer the target -- which is the
condition closest to a real user instruction, and the one where an effect is
most likely to appear.

The stripping was done by regex, so every template needs a human read before
use. This script finds the distinct templates, auto-flags the suspicious ones,
and later expands your approved set across all valid shapes.

Step 1 -- extract for review
    python3 typeB_review.py extract \
        --review $CNEG/data/cneg_pairs_test_typeB_REVIEW.csv \
        --out    $CNEG/data/typeB_templates.csv

  Then open typeB_templates.csv (scp it to your laptop, edit in a spreadsheet):
    - fix q_aff wording where needed
    - set approve=0 for any you want to drop
    - leave approve=1 for the good ones

Step 2 -- expand the approved templates
    python3 typeB_review.py expand \
        --templates $CNEG/data/typeB_templates_reviewed.csv \
        --data      $CNEG/data/LASO_dataset \
        --split     test \
        --out       $CNEG/data/cneg_pairs_typeB.csv
"""

from __future__ import annotations

import argparse
import csv
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from cneg_vocab import (ABSENT_PART, CONTAMINATED_CONTROLS, PART_WORDS,
                        REJECTED_PART_WORDS, names_target_part, negate)

def flag(q_aff: str, q_neg: str, forbidden_part: str) -> list[str]:
    """Automatic quality checks. These catch mechanical damage from the regex;
    they cannot judge whether the question still means what you intended."""
    issues = []
    s = q_aff.strip()

    if "  " in s:
        issues.append("double-space")
    if re.search(r"\b(of|on|at|along|with|to|in|for)\s*\??$", s, re.I):
        issues.append("dangling-preposition")
    if re.search(r"[,;]\s*\??$", s):
        issues.append("trailing-comma")
    if len(s.split()) < 6:
        issues.append("very-short")

    left = PART_WORDS.findall(s)
    if left:
        issues.append(f"still-names-part:{','.join(sorted(set(w.lower() for w in left)))}")

    if forbidden_part.lower() in s.lower():
        issues.append("affirmative-mentions-forbidden-part")

    # the negated half should differ from the affirmative by the clause only
    if not q_neg.lower().startswith(s.lower().rstrip("? ").rstrip(",")[:25].lower()):
        issues.append("halves-diverge")

    return issues


def cmd_extract(args):
    df = pd.read_csv(args.review)
    need = {"object", "affordance", "forbidden_affordance", "forbidden_part",
            "q_aff", "q_neg"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"review CSV missing columns: {sorted(missing)}")

    keep = ["object", "affordance", "forbidden_affordance", "forbidden_part",
            "q_aff", "q_neg"]
    if "original" in df.columns:
        keep.insert(4, "original")
    if "question_idx" in df.columns:
        keep.insert(4, "question_idx")

    t = df[keep].drop_duplicates(subset=["object", "affordance",
                                         "forbidden_part", "q_aff"]).copy()
    t["issues"] = [";".join(flag(r.q_aff, r.q_neg, str(r.forbidden_part))) or "-"
                   for r in t.itertuples()]
    t["approve"] = (t.issues == "-").astype(int)
    t = t.sort_values(["object", "forbidden_part", "issues"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)

    n_ok = int((t.approve == 1).sum())
    print(f"{len(df)} rows -> {len(t)} distinct templates")
    print(f"  {n_ok} clean (approve=1), {len(t)-n_ok} flagged (approve=0)\n")

    for obj, g in t.groupby("object"):
        print(f"=== {obj} ===")
        for r in g.itertuples():
            mark = "ok " if r.approve else "FLAG"
            print(f"  [{mark}] {r.issues}")
            print(f"        aff: {r.q_aff}")
            print(f"        neg: {r.q_neg}")
        print()

    print(f"wrote {args.out}")
    print("\nReview it, then run 'expand'. Judgement calls only you can make:")
    print("  * does q_aff still read as natural English?")
    print("  * does q_aff still have the SAME correct answer as q_neg?")
    print("    (if stripping made it ambiguous about which part, drop the row)")


def load_masks(data: Path, split: str):
    with open(data / f"anno_{split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    masks, cls = defaultdict(dict), {}
    for s in anno:
        sid = str(s["shape_id"])
        masks[sid][s["affordance"]] = np.asarray(s["mask"], dtype=np.float64).reshape(-1)
        cls[sid] = str(s["class"]).lower()
    return masks, cls


def iou(a, b):
    a, b = a >= 0.5, b >= 0.5
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def cmd_expand(args):
    t = pd.read_csv(args.templates)
    if "approve" in t.columns:
        n_all = len(t)
        t = t[t.approve.astype(str).str.strip().isin(["1", "1.0", "True", "true", "yes"])]
        print(f"using {len(t)} of {n_all} approved templates")
    if t.empty:
        raise SystemExit("no approved templates -- set approve=1 on at least one row")

    masks, cls = load_masks(args.data, args.split)

    rows, stats = [], []
    for (obj, tgt, fbd), g in t.groupby(["object", "affordance", "forbidden_affordance"]):
        shapes = [s for s, c in cls.items()
                  if c == obj and tgt in masks[s] and fbd in masks[s]]
        kept = []
        for sid in shapes:
            a, b = masks[sid][tgt], masks[sid][fbd]
            if (a >= 0.5).sum() == 0 or (b >= 0.5).sum() == 0:
                continue
            if iou(a, b) > args.max_iou:
                continue
            kept.append(sid)
        kept = sorted(kept)[: args.max_shapes]
        stats.append((obj, tgt, fbd, len(shapes), len(kept), len(g)))

        absent = ABSENT_PART.get(obj, "wheel")
        if absent in CONTAMINATED_CONTROLS:
            raise SystemExit(
                f"!! control word {absent!r} for {obj} occurs in the training "
                "corpus; it is not an absent part. Fix ABSENT_PART.")
        for sid in kept:
            frac = float((masks[sid][fbd] >= 0.5).mean())
            for qi, r in enumerate(g.itertuples()):
                # B and D are emitted from ONE loop so they cannot drift:
                # same shape, same q_aff, same question_idx, and the ONLY
                # difference is the negated word. Previously D had no
                # generator at all -- the file existed but nothing in the
                # repository produced it, so the headline B-vs-D comparison
                # rested on an artefact no one could regenerate or audit.
                base = dict(
                    shape_id=sid, object=obj, affordance=tgt,
                    forbidden_affordance=fbd,
                    forbidden_fraction=round(frac, 4),
                    names_target_part=int(names_target_part(r.q_aff)),
                    question_idx=qi, q_aff=r.q_aff)
                rows.append({**base, "pair_type": "B_informative",
                             "forbidden_part": r.forbidden_part,
                             "q_neg": negate(r.q_aff, r.forbidden_part)})
                rows.append({**base, "pair_type": "D_control_nohint",
                             "forbidden_part": absent,
                             "q_neg": negate(r.q_aff, absent)})

    fields = ["shape_id", "object", "affordance", "forbidden_affordance",
              "forbidden_part", "forbidden_fraction", "names_target_part",
              "pair_type", "question_idx", "q_aff", "q_neg"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    print(f"\n{'object':10s}{'tgt':7s}{'fbd':7s}{'avail':>7s}{'kept':>6s}{'tmpl':>6s}")
    for s in stats:
        print(f"{s[0]:10s}{s[1]:7s}{s[2]:7s}{s[3]:7d}{s[4]:6d}{s[5]:6d}")
    n_b = sum(1 for r in rows if r["pair_type"] == "B_informative")
    n_d = len(rows) - n_b
    print(f"\nwrote {len(rows)} pairs to {args.out}  "
          f"({n_b} type B + {n_d} type D control)")
    assert n_b == n_d, "B and D must be emitted in matched pairs"

    bad = sorted({r["forbidden_part"] for r in rows} & set(REJECTED_PART_WORDS))
    if bad:
        print(f"\n  !! REJECTED part word(s) still in use: {bad}")
        for w in bad:
            print(f"     {w}: {REJECTED_PART_WORDS[w]}")
        print("     Fix the templates before dumping; these words were audited "
              "out of the A/C corpus and must not survive here.")

    named = [r["names_target_part"] for r in rows
             if r["pair_type"] == "B_informative"]
    if named and sum(named):
        print(f"\n  !! {sum(named)}/{len(named)} type B affirmatives still name "
              "a part word -- stripping did not fully succeed. Type B is "
              "supposed to withhold the target.")

    print("\nnext: token check, then dump into the SAME heatmaps dir so "
          "run_eval.py sees A, B, C and D together.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--review", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.set_defaults(func=cmd_extract)

    x = sub.add_parser("expand")
    x.add_argument("--templates", required=True, type=Path)
    x.add_argument("--data", required=True, type=Path)
    x.add_argument("--split", default="test")
    x.add_argument("--out", required=True, type=Path)
    x.add_argument("--max-iou", type=float, default=0.05)
    x.add_argument("--max-shapes", type=int, default=60)
    x.set_defaults(func=cmd_expand)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
