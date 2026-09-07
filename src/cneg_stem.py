"""Canonical decoder for the C-NEG heatmap stem.

The dump scripts pack four fields into one hyphen-joined string:

    {target}-{forbidden}-{pair_type}[-q{index}]

e.g.  grasp-cut-A_redundant-q0        (LASO / GEAL, 4 slots)
      grasp-contain-A_hint            (OpenAD, 3 slots, no question index)

This module is the ONE place that convention is decoded. It is a dependency-
free leaf imported by BOTH sides:

  * the producer -- run_eval.py, which now writes the four fields as real CSV
    columns so no downstream consumer has to re-parse anything;
  * the consumer -- analysis/pairing.py, which falls back to parsing for the
    CSVs written before that change.

Keeping one decoder matters because re-parsing this string by hand is what
caused four separate pairing bugs (see analysis/pairing.py for the history).
Two of them were the same off-by-one-slot mistake made independently in
different scripts.
"""

from __future__ import annotations

# Column names run_eval.py writes, in stem order.
SLOT_FIELDS = ("target", "forbidden", "pair_type", "question_idx")


def split_stem(affordance: str) -> dict:
    """Decode one `affordance` stem into its four fields.

    Raises ValueError on anything that does not match the convention. A stem
    with an unexpected slot count silently misaligns EVERY field, so this must
    never guess: `grasp-cut-A_redundant` and `grasp-cut-A_redundant-q0` are
    both valid, but `grasp-cut` is not.
    """
    parts = str(affordance).split("-")
    if len(parts) not in (3, 4):
        raise ValueError(
            f"stem {affordance!r} has {len(parts)} slots, expected 3 or 4 "
            f"({{target}}-{{forbidden}}-{{pair_type}}[-q{{index}}]); "
            "every field would be misaligned")

    target, forbidden, pair_type = parts[0], parts[1], parts[2]
    if not (target and forbidden and pair_type):
        raise ValueError(f"stem {affordance!r} has an empty slot")

    if len(parts) == 4:
        raw = parts[3]
        digits = raw[1:] if raw[:1] == "q" else raw
        try:
            question_idx = int(digits)
        except ValueError:
            # Do NOT fall back to 0: that collapses distinct questions onto
            # one pairing key, which is a silent data-loss bug.
            raise ValueError(
                f"stem {affordance!r} has an unparseable question index "
                f"{raw!r}; expected q0, q1, ...") from None
    else:
        # 3-slot arms have exactly one phrase per condition. 0 is the real
        # index here, not a placeholder for a missing one.
        question_idx = 0

    return {
        "target": target,
        "forbidden": forbidden,
        "pair_type": pair_type,
        "question_idx": question_idx,
    }
