"""Shared negation phrasing and part vocabulary for the LASO-schema corpora.

make_pairs.py builds types A and C; typeB_review.py builds types B and D. They
must agree on the negation template, the control words and the part vocabulary,
or the four conditions stop being a clean 2x2. They previously did not agree:
the `tip` -> `blade` and `screen` -> `hinge` corrections were applied to the A/C
corpus and never reached B/D, so the headline B-vs-D comparison still ran on
both rejected words. One module, imported by both, is what prevents that.

Same rationale as cneg_stem.py and cneg_corpus.py.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- vocabulary

# Parts these objects demonstrably do NOT have, for the control condition.
# ALL verified to occur ZERO times in the 870-question LASO corpus.
# `screen` (4 questions, all `display`) and `keyboard` (17, all `press`) were
# found contaminated in the audit and must never reappear here.
ABSENT_PART = {
    "knife": "wheel", "scissors": "wheel", "mug": "hinge",
    "faucet": "seat", "bottle": "wheel", "vase": "wheel",
    "bowl": "wheel", "bag": "hinge", "earphone": "wheel", "hat": "hinge",
}

CONTAMINATED_CONTROLS = {"screen", "keyboard"}

# Real part words rejected by the corpus audit, with the reason.
REJECTED_PART_WORDS = {
    "tip": "49 questions across five affordances; LASO's own stab questions "
           "say `blade`. Invented by this project.",
}

# Word-level part vocabulary. Used to DETECT whether an affirmative already
# names a part region (see names_target_part).
PART_WORDS = re.compile(
    r"\b(handle|blade|tip|rim|grip|body|spout|cap|lid|valve|knob|neck|mouth"
    r"|inside|side|strap|brim)\b",
    re.IGNORECASE,
)

# Prepositional part phrase. Used to STRIP the part name for type B. Narrower
# than PART_WORDS on purpose: it only removes a trailing modifier, it does not
# try to rewrite a sentence.
PART_PHRASE = re.compile(
    r"\s*(?:on|of|at|along)\s+(?:the\s+)?"
    r"(handle|blade|tip|rim|grip|body|spout|cap|lid|valve|knob|neck|mouth)\b",
    re.IGNORECASE,
)


def names_target_part(q_aff: str) -> bool:
    """Does the affirmative half already name a part region?

    This is what makes a pair REDUNDANT (the negation adds nothing) rather than
    INFORMATIVE. It was previously assumed rather than recorded: make_pairs.py
    emitted `A_redundant` for every LASO question, but only 33% of them name a
    part, and the rate ranges from 67% (knife, scissors) to 0% (bag, bowl,
    earphone, faucet, hat). Emitting it as a column lets the analysis split on
    the real property instead of trusting the label.
    """
    return bool(PART_WORDS.search(str(q_aff)))


# ------------------------------------------------------------------ negation

_TERMINAL = re.compile(r"\s*([?.!]+)\s*$")


def negate(question: str, part: str) -> str:
    """Append the exclusion clause, preserving the sentence's own register.

    LASO mixes two registers. Most rows are questions ("...which points will
    your palm touch?"), but ~15% are imperatives or declaratives ("Describe
    your grasp method on the knife."). The previous implementation stripped a
    trailing `?` but not a trailing `.`, producing

        "Describe your grasp method on the knife., but not the blade?"

    -- a stray period mid-sentence and a declarative forced into a question, on
    342 of 2268 v3 rows. The defect sat in the NEGATED half only, which is the
    half being measured.

    The exclusion clause is identical in both registers so the manipulation
    stays constant; only the sentence-final punctuation follows the original.
    """
    q = str(question).strip()
    m = _TERMINAL.search(q)
    end = "?" if (m and "?" in m.group(1)) else "." if m else "?"
    q = _TERMINAL.sub("", q).rstrip().rstrip(",").rstrip()
    return f"{q}, but not the {part}{end}"
