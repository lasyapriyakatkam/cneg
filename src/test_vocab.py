"""Regression tests for the negation template and part vocabulary.

Each test pins a defect that reached the corpus and was measured.
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cneg_vocab import (ABSENT_PART, CONTAMINATED_CONTROLS,  # noqa: E402
                        REJECTED_PART_WORDS, names_target_part, negate)


# ---------------------------------------------------------------- negate()

def test_question_keeps_question_mark():
    assert negate("which points will your palm touch?", "blade") == \
        "which points will your palm touch, but not the blade?"


def test_declarative_keeps_period_and_loses_the_stray_dot():
    """The bug: a trailing '.' was not stripped, so the negated half read
    'Describe your grasp method on the knife., but not the blade?' -- a stray
    period mid-sentence and a declarative forced into a question. 342 of 2268
    v3 rows, in the negated half only."""
    out = negate("Describe your grasp method on the knife.", "blade")
    assert out == "Describe your grasp method on the knife, but not the blade."
    assert "., but not" not in out


def test_laso_space_before_question_mark():
    assert negate("at which points ?", "rim") == "at which points, but not the rim?"


def test_trailing_comma_is_absorbed():
    assert negate("grasp the mug,", "rim") == "grasp the mug, but not the rim?"


@pytest.mark.parametrize("q", [
    "which points will your palm touch?",
    "Describe your grasp method on the knife.",
    "at which points ?",
])
def test_clause_is_identical_in_both_registers(q):
    """Only the sentence-final punctuation may vary; the manipulation itself
    must be constant, or the negation differs across rows."""
    assert re.search(r", but not the blade[?.]$", negate(q, "blade"))


# ------------------------------------------------------------ vocabulary

def test_no_control_word_is_a_known_contaminated_one():
    """`screen` (4 `display` questions) and `keyboard` (17 `press`) are not
    absent parts. They were audited out of A/C but survived in type D."""
    assert not (set(ABSENT_PART.values()) & CONTAMINATED_CONTROLS)


def test_rejected_part_words_are_recorded_with_a_reason():
    assert "tip" in REJECTED_PART_WORDS and REJECTED_PART_WORDS["tip"]


def test_names_target_part_detects_redundancy():
    assert names_target_part("at which points on the handle will your palm touch?")
    assert not names_target_part("how would you grasp this object?")
