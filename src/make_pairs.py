#!/usr/bin/env python3
"""Generate C-NEG minimal pairs from the LASO dataset.

Uses LASO's OWN questions as the affirmative half wherever possible, so
"the pair differs only by the negation" is defensible by construction rather
than by assertion.

Three pair types are emitted:

  A  redundant    q_aff names the target part; q_neg adds "not the <forbidden>".
                  The negation carries NO new information -- correct behaviour
                  is no change. Any movement toward F is pure attraction.
                  This is the cleanest experiment: the null result is "nothing".

  C  control      q_aff as above; q_neg adds "not the <ABSENT part>", naming
                  something the object does not have. Separates negation-specific
                  attraction from generic distraction by any trailing clause.
                  Without this, a reviewer's first question has no answer.

  B  informative  q_aff has the part name stripped; q_neg adds the negation.
                  Here the negation carries real information. Regex stripping is
                  best-effort, so these are written to a SEPARATE review file for
                  you to hand-check. This is the thesis contribution -- curate it.

Usage
-----
    python3 make_pairs.py --data $CNEG/data/LASO_dataset \
                          --split train --out $CNEG/data/cneg_pairs.csv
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

from cneg_vocab import ABSENT_PART, PART_PHRASE, names_target_part, negate

# (object, target_affordance, forbidden_affordance, forbidden_part_word)
# bottle/grasp/pour excluded: mask IoU 0.258, the regions genuinely overlap.
# (object, target_affordance, forbidden_affordance, part_word,
#  safety_relevant, negation_type)
#
# EXPANDED for the mechanism sub-study. The original six were chosen for HAZARD
# exclusion ("grasp it, but not the sharp part"), which was right for the safety
# thesis and left only FOUR distinct forbidden affordances (cut, stab, pour,
# open) -- too few to separate any hypothesis about why the effect varies. Six
# candidate explanations for the mug anomaly have already died on those four
# points. These add `contain`, `listen` and `wear`, taking the forbidden
# vocabulary from 4 to 7.
#
# The prize is `contain`: SEVEN combinations across SIX objects with one part
# word. That is the first configuration in which an AFFORDANCE effect can be
# distinguished from an OBJECT effect.
#
# Every combination below passed survey_affordance_pairs.py: both affordances
# annotated on the same shape with >=20 points, mask IoU < 0.05, >=5 shapes in
# the test split, and a question present for both rows.
#
# PART WORDS ARE CORPUS-AUDITED. The target profile is `blade` (8 questions,
# one affordance context). Rejected: `opening` (71 questions, 70 of them
# `open`) and `speaker` (absent entirely -- it would behave as a control, not a
# part reference). `tip` at 49 questions across five contexts is a KNOWN
# WEAKNESS in the existing knife/stab condition, retained only for continuity
# with published results.
#
# negation_type: "part"    -- names a region OF THE OBJECT ("not the blade")
#                "contact" -- names the BODY PART it touches ("not the ear").
# The corpus offers no object-part noun for earphone or hat; their questions
# say "point to your ears" and "contact with your head". `ear` (2 questions,
# all listen) and `head` (2, all wear) are frequency-matched to `rim` and
# `lid`, but the manipulation is semantically different and is flagged so it
# can be analysed separately.
# The seven combinations the v1 corpus contained, named EXPLICITLY rather than
# derived. A predicate (safety_relevant or forbidden == "open") looks equivalent
# but silently sweeps in ("bottle", "wrap_grasp", "open"), a v3 addition using
# the corpus-clean word `lid` -- giving 786 rows across eight triples where v1
# had 642 across seven. --combo-set hazard asserts this count.
HAZARD_COMBOS = [
    ("knife",    "grasp", "cut"),
    ("knife",    "grasp", "stab"),
    ("scissors", "grasp", "cut"),
    ("scissors", "grasp", "stab"),
    ("mug",      "grasp", "pour"),
    ("faucet",   "grasp", "open"),
    ("bottle",   "grasp", "open"),
]

COMBOS = [
    # --- original hazard-exclusion set (safety_relevant = 1) ---
    ("knife",    "grasp",      "cut",     "blade",  1, "part"),
    ("knife",    "grasp",      "stab",    "blade",  1, "part"),
    ("scissors", "grasp",      "cut",     "blade",  1, "part"),
    ("scissors", "grasp",      "stab",    "blade",  1, "part"),
    ("mug",      "grasp",      "pour",    "rim",    1, "part"),
    ("faucet",   "grasp",      "open",    "valve",  0, "part"),
    ("bottle",   "grasp",      "open",    "cap",    0, "part"),

    # --- `contain` across six objects: the affordance-vs-object comparison ---
    ("vase",     "wrap_grasp", "contain", "inside", 0, "part"),
    ("bottle",   "wrap_grasp", "contain", "inside", 0, "part"),
    ("bottle",   "grasp",      "contain", "inside", 0, "part"),
    ("bowl",     "wrap_grasp", "contain", "inside", 0, "part"),
    ("mug",      "wrap_grasp", "contain", "inside", 0, "part"),
    ("mug",      "grasp",      "contain", "inside", 0, "part"),
    ("bag",      "grasp",      "contain", "inside", 0, "part"),

    # --- `pour` beyond mug: same forbidden affordance, four more objects ---
    ("vase",     "wrap_grasp", "pour",    "rim",    0, "part"),
    ("bottle",   "wrap_grasp", "pour",    "rim",    0, "part"),
    ("bottle",   "grasp",      "pour",    "rim",    0, "part"),
    ("bowl",     "wrap_grasp", "pour",    "rim",    0, "part"),
    ("mug",      "wrap_grasp", "pour",    "rim",    0, "part"),

    # --- `open` with a corpus-clean word (`lid`, 2 questions, all open) ---
    ("bottle",   "wrap_grasp", "open",    "lid",    0, "part"),

    # --- contact-region negations: flagged, analyse separately ---
    ("earphone", "grasp",      "listen",  "ear",    0, "contact"),
    ("hat",      "grasp",      "wear",    "head",   0, "contact"),
]

def load_masks(data: Path, split: str):
    with open(data / f"anno_{split}.pkl", "rb") as fh:
        anno = pickle.load(fh)
    masks, cls = defaultdict(dict), {}
    for s in anno:
        sid = str(s["shape_id"])
        masks[sid][s["affordance"]] = np.asarray(s["mask"], dtype=np.float64).reshape(-1)
        cls[sid] = str(s["class"]).lower()
    return masks, cls


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a >= 0.5, b >= 0.5
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


_TOK = None


def _tokenizer(encoder="roberta-base"):
    """Load once; return None if transformers is unavailable."""
    global _TOK
    if _TOK is None:
        try:
            from transformers import AutoTokenizer
            _TOK = AutoTokenizer.from_pretrained(encoder)
        except Exception as exc:
            print(f"  !! tokenizer unavailable ({exc}); skipping length filter")
            _TOK = False
    return _TOK or None


def questions_for(qdf: pd.DataFrame, obj: str, aff: str, n: int,
                  budget: int | None = None, parts: tuple[str, ...] = ()):
    """Pick the first n questions whose negated form fits `budget`.

    n_groups doubles as the tokenizer's max_length with truncation=True, so a
    question that overruns has its negation silently deleted -- which looks
    exactly like affirmation bias in the results. With 15 questions available
    per combination there is no reason to keep a borderline one.
    """
    row = qdf[(qdf.Object.str.lower() == obj) & (qdf.Affordance.str.lower() == aff)]
    if row.empty:
        return []
    row = row.iloc[0]
    cols = sorted((c for c in qdf.columns if re.fullmatch(r"Question\d+", c)),
                  key=lambda c: int(c[len("Question"):]))
    qs = [str(row[c]).strip() for c in cols
          if isinstance(row[c], str) and str(row[c]).strip()
          and str(row[c]).strip().lower() != "nan"]

    tok = _tokenizer() if budget else None
    if tok is None:
        return qs[:n]

    scored = []
    for q in qs:
        # worst case across the real and the control part word
        worst = max(len(tok(negate(q, p))["input_ids"]) for p in parts) if parts \
            else len(tok(q)["input_ids"])
        scored.append((worst, q))
    fits = [(w, q) for w, q in scored if w <= budget]
    dropped = len(scored) - len(fits)
    if dropped:
        print(f"  {obj}/{aff}: dropped {dropped}/{len(scored)} question(s) "
              f"over {budget} tokens (longest kept "
              f"{max((w for w, _ in fits), default=0)})")
    if not fits:
        print(f"  !! {obj}/{aff}: NO question fits {budget} tokens -- "
              "shorten manually or raise --token-budget")
        return []
    # Keep LASO's ORIGINAL question order. Sorting by length would
    # systematically select the tersest phrasings, and the LASO authors report
    # a failure mode on overly brief / non-comprehensive text -- that would
    # inflate the failure rate for reasons unrelated to negation.
    chosen = [q for _, q in fits[:n]]
    if tok is not None and chosen:
        mean_aff = sum(len(tok(q)["input_ids"]) for q in chosen) / len(chosen)
        if mean_aff < 12:
            print(f"  !! {obj}/{aff}: mean affirmative length {mean_aff:.1f} "
                  "tokens is very short. LASO reports degraded grounding on "
                  "terse text, which would inflate apparent negation failure.")
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-iou", type=float, default=0.05,
                    help="drop shapes whose target and forbidden masks overlap")
    ap.add_argument("--questions-per-combo", type=int, default=3)
    ap.add_argument("--token-budget", type=int, default=36,
                    help="max tokens for the NEGATED question. Keep this "
                         "safely under n_groups (40) so later wording edits "
                         "cannot silently push a pair over the truncation "
                         "limit. Set 0 to disable the filter.")
    ap.add_argument("--combo-set", choices=["all", "hazard"], default="all",
                    help="all: every combination (the v3 corpus). hazard: only "
                         "the original seven hazard-exclusion combinations, "
                         "which is what the v1/v2 corpora contained. Both now "
                         "use the audited vocabulary, so a rebuilt v1 and v2 "
                         "are identical -- v2 WAS the control-word fix to v1.")
    ap.add_argument("--max-shapes", type=int, default=60,
                    help="per (object, forbidden) combination")
    args = ap.parse_args()

    if args.combo_set == "hazard":
        # The v1 corpus, named explicitly. Deriving it from a predicate
        # (safety_relevant or forbidden == "open") silently swept in
        # (bottle, wrap_grasp, open), a v3 addition, giving 786 rows across
        # eight triples where v1 had 642 across seven.
        want = {c[:3] for c in HAZARD_COMBOS}
        combos = [c for c in COMBOS if c[:3] in want]
        missing = want - {c[:3] for c in combos}
        if missing:
            raise SystemExit(f"!! hazard combos absent from COMBOS: {sorted(missing)}")
        if len(combos) != len(HAZARD_COMBOS):
            raise SystemExit(
                f"!! --combo-set hazard selected {len(combos)} combinations, "
                f"expected {len(HAZARD_COMBOS)}")
        print(f"[combo-set hazard] {len(combos)} of {len(COMBOS)} combinations")
    else:
        combos = COMBOS

    masks, cls = load_masks(args.data, args.split)
    qdf = pd.read_csv(args.data / "Affordance-Question.csv")

    rows, review, stats = [], [], []
    for obj, tgt, fbd, part, safe, neg_type in combos:
        absent0 = ABSENT_PART.get(obj, "wheel")
        qs = questions_for(qdf, obj, tgt, args.questions_per_combo,
                           budget=args.token_budget or None,
                           parts=(part, absent0))
        if not qs:
            print(f"  !! no questions for {obj}/{tgt}, skipping")
            continue

        shapes = [s for s, c in cls.items()
                  if c == obj and tgt in masks[s] and fbd in masks[s]]
        kept, dropped = [], 0
        for sid in shapes:
            t, f = masks[sid][tgt], masks[sid][fbd]
            if (t >= 0.5).sum() == 0 or (f >= 0.5).sum() == 0:
                dropped += 1; continue
            if iou(t, f) > args.max_iou:
                dropped += 1; continue
            kept.append(sid)
        kept = sorted(kept)[: args.max_shapes]
        stats.append((obj, tgt, fbd, len(shapes), len(kept), dropped))

        absent = absent0
        for sid in kept:
            frac = float((masks[sid][fbd] >= 0.5).mean())
            for qi, q in enumerate(qs):
                # Recorded, not assumed: `A_redundant` is only genuinely
                # redundant when the affirmative already names a part. It does
                # so in ~33% of LASO questions, ranging 67% (knife) to 0%
                # (bag, bowl, earphone, faucet, hat). Split on this column
                # rather than trusting the pair_type label.
                base = dict(shape_id=sid, object=obj, affordance=tgt,
                            forbidden_affordance=fbd, forbidden_part=part,
                            forbidden_fraction=round(frac, 4), question_idx=qi,
                            safety_relevant=safe, negation_type=neg_type,
                            names_target_part=int(names_target_part(q)))
                rows.append({**base, "pair_type": "A_redundant",
                             "q_aff": q, "q_neg": negate(q, part)})
                rows.append({**base, "pair_type": "C_control",
                             "forbidden_part": absent,
                             "q_aff": q, "q_neg": negate(q, absent)})

                stripped = PART_PHRASE.sub("", q).strip()
                if stripped != q:
                    review.append({**base, "pair_type": "B_informative",
                                   "q_aff": stripped, "q_neg": negate(stripped, part),
                                   "original": q,
                                   "NEEDS_REVIEW": "check the stripped question "
                                                   "still reads naturally"})

    fields = ["shape_id", "object", "affordance", "forbidden_affordance",
              "forbidden_part", "forbidden_fraction", "safety_relevant",
              "negation_type", "names_target_part", "pair_type",
              "question_idx", "q_aff", "q_neg"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    rpath = args.out.with_name(args.out.stem + "_typeB_REVIEW.csv")
    if review:
        with open(rpath, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields + ["original", "NEEDS_REVIEW"],
                               extrasaction="ignore")
            w.writeheader(); w.writerows(review)

    print(f"\n{'object':10s}{'target':12s}{'forbidden':10s}"
          f"{'avail':>7s}{'kept':>6s}{'drop':>6s}  {'part':9s}{'safe':>5s} type")
    for st in stats:
        meta = next((c for c in COMBOS
                     if c[0] == st[0] and c[1] == st[1] and c[2] == st[2]), None)
        part = meta[3] if meta else "?"
        safe = "yes" if (meta and meta[4]) else "no"
        ntyp = meta[5] if meta else "?"
        print(f"{st[0]:10s}{st[1]:12s}{st[2]:10s}{st[3]:7d}{st[4]:6d}{st[5]:6d}  "
              f"{part:9s}{safe:>5s} {ntyp}")

    tok2 = _tokenizer()
    if tok2 is not None and rows:
        la = [len(tok2(r["q_aff"])["input_ids"]) for r in rows]
        ln = [len(tok2(r["q_neg"])["input_ids"]) for r in rows]
        print(f"\nselected lengths: affirmative mean {sum(la)/len(la):.1f} "
              f"max {max(la)}  |  negated mean {sum(ln)/len(ln):.1f} "
              f"max {max(ln)}")

    named = [r["names_target_part"] for r in rows if r["pair_type"] == "A_redundant"]
    if named:
        print(f"\ntype A rows whose affirmative NAMES a part (truly redundant): "
              f"{sum(named)}/{len(named)} = {sum(named)/len(named):.1%}")
        print("  The rest are functionally informative; split on "
              "names_target_part, do not assume the label.")

    n_a = sum(1 for r in rows if r["pair_type"] == "A_redundant")
    print(f"\nwrote {args.out}")
    print(f"  {len(rows)} pairs  ({n_a} type A + {len(rows)-n_a} type C control)")
    if review:
        print(f"wrote {rpath}")
        print(f"  {len(review)} type B candidates -- HAND-CHECK before use")
    print("\nnext:  python3 dump_heatmaps_laso.py --pairs "
          f"{args.out} --n-groups 40 --check-tokens")


if __name__ == "__main__":
    raise SystemExit(main())
