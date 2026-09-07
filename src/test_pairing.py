"""Regression tests for the pairing key and the stem decoder.

Each test here corresponds to a bug that actually happened and shipped
plausible numbers. See src/analysis/pairing.py for the full history.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "analysis"))

from cneg_stem import split_stem                                  # noqa: E402
from pairing import (BASE_KEY, canonicalise, matched_pairs,       # noqa: E402
                     parse_stem)


# --------------------------------------------------------------- stem decode

def test_four_slot_stem():
    assert split_stem("grasp-cut-A_redundant-q0") == {
        "target": "grasp", "forbidden": "cut",
        "pair_type": "A_redundant", "question_idx": 0}


def test_three_slot_stem_gets_index_zero():
    assert split_stem("grasp-contain-A_hint")["question_idx"] == 0


def test_underscores_in_slots_survive():
    s = split_stem("wrap_grasp-contain-D_control_nohint-q11")
    assert s["target"] == "wrap_grasp"
    assert s["pair_type"] == "D_control_nohint"
    assert s["question_idx"] == 11


@pytest.mark.parametrize("bad", [
    "grasp-cut",                       # too few slots
    "grasp-cut-A-q0-extra",            # too many
    "grasp-cut-A_redundant-qX",        # unparseable index
    "grasp--A_redundant-q0",           # empty slot
])
def test_malformed_stem_raises_rather_than_guessing(bad):
    # Guessing here misaligns every field silently.
    with pytest.raises(ValueError):
        split_stem(bad)


# ---------------------------------------------------------------- pairing key

def test_key_contains_both_target_and_forbidden():
    # Omitting either has caused a silent-collision bug (instances 2 and 4).
    assert "target" in BASE_KEY and "fbd" in BASE_KEY


def _frame():
    """One shape, one forbidden part, two DIFFERENT targets, two conditions.

    Under a key without `target` the two rows collide -- this is bug 4.
    """
    rows = []
    for tgt, val in (("grasp", 0.10), ("wrap_grasp", 0.20)):
        for pt, delta in (("A_redundant", 0.0), ("C_control", 0.05)):
            rows.append({"shape_id": "mug1",
                         "affordance": f"{tgt}-contain-{pt}-q0",
                         "delta_f": val + delta})
    return canonicalise(parse_stem(pd.DataFrame(rows)))


def test_distinct_targets_do_not_collide():
    d = _frame()
    mp = matched_pairs(d, "A_hint", "C_ctrl_hint")
    assert mp.n == 2, "grasp and wrap_grasp must pair separately"
    assert mp.unused_a == 0 and mp.unused_b == 0


def test_incomplete_key_is_a_hard_failure_not_a_silent_filter():
    # The old code did a[~a.index.duplicated()] here, which kept the first row
    # in FILE ORDER and dropped the rest: n stayed stable while the result
    # moved with row ordering. That must now be impossible.
    d = _frame()
    with pytest.raises(SystemExit, match="duplicate keys"):
        matched_pairs(d, "A_hint", "C_ctrl_hint",
                      keys=["shape_id", "fbd", "qidx"])


def test_unused_rows_are_reported():
    d = _frame()
    d = d[~((d.target == "wrap_grasp") & (d.ptype == "C_ctrl_hint"))]
    mp = matched_pairs(d, "A_hint", "C_ctrl_hint")
    assert mp.n == 1 and mp.unused_a == 1
    assert "unused" in mp.unused_note()


# ------------------------------------------------------------ condition names

def test_unknown_condition_names_are_fatal():
    # Bug 1: unmapped names match nothing and every test reports n=0.
    d = parse_stem(pd.DataFrame([{"shape_id": "s1",
                                  "affordance": "grasp-cut-P_forbidden-q0",
                                  "delta_f": 0.1}]))
    with pytest.raises(SystemExit, match="unrecognised condition names"):
        canonicalise(d)
    canonicalise(d, allow_unknown=True)          # explicit override works


# -------------------------------------------------------- columns vs parsing

def test_explicit_columns_match_parsed_stem():
    rows = [{"shape_id": "s1", "affordance": "wrap_grasp-contain-A_redundant-q2",
             "delta_f": 0.1}]
    legacy = pd.DataFrame(rows)
    modern = legacy.assign(**split_stem(rows[0]["affordance"]))
    a, b = parse_stem(legacy), parse_stem(modern)
    for c in ("target", "fbd", "ptype", "qidx"):
        assert a[c].iloc[0] == b[c].iloc[0]


def test_target_negation_regroups_onto_the_target_slot():
    # Bug 3: control rows filed under the control word ('wheel') could never
    # match their real-negation counterparts. fbd must come from slot 0.
    d = parse_stem(pd.DataFrame([
        {"shape_id": "k1", "affordance": "handle-blade-TB_nohint-q0",
         "delta_f": 0.1},
        {"shape_id": "k1", "affordance": "handle-wheel-TD_control_nohint-q0",
         "delta_f": 0.2}]))
    assert set(d.fbd) == {"handle"}
    mp = matched_pairs(canonicalise(d), "B_nohint", "D_ctrl_nohint")
    assert mp.n == 1


# ------------------------------------------------------- object recovery

def test_object_map_reads_shape_id_and_image_path(tmp_path):
    """RAGNet's corpus keys on image_path; its shape_id is that path's stem."""
    from cneg_corpus import load_object_map
    a = tmp_path / "a.csv"
    a.write_text("shape_id,object\nknife001,knife\n")
    b = tmp_path / "b.csv"
    b.write_text("image_path,object\nall/images/img_a-faucet-handle.jpg,faucet\n")
    m = load_object_map([a, b])
    assert m == {"knife001": "knife", "img_a-faucet-handle": "faucet"}


def test_object_map_rejects_conflicting_corpora(tmp_path):
    from cneg_corpus import load_object_map
    a = tmp_path / "a.csv"
    a.write_text("shape_id,object\ns1,knife\n")
    b = tmp_path / "b.csv"
    b.write_text("shape_id,object\ns1,mug\n")
    with pytest.raises(SystemExit, match="corpora disagree"):
        load_object_map([a, b])


def test_object_map_requires_an_object_column(tmp_path):
    from cneg_corpus import load_object_map
    a = tmp_path / "a.csv"
    a.write_text("shape_id,thing\ns1,knife\n")
    with pytest.raises(SystemExit, match="no `object` column"):
        load_object_map([a])
