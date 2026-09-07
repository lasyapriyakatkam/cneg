"""Synthetic validation of C-NEG metrics.

Every case here has an answer we can work out by hand, so a failure means the
metric code is wrong -- not that a model behaved unexpectedly. Run this before
trusting any number that comes out of a real grounder.

    python3 -m pytest cneg/test_metrics.py -q
    # or, with no pytest installed:
    python3 cneg/test_metrics.py
"""

import numpy as np

from metrics import (
    comprehension_metrics, delta_f, pmr_forbidden, diagnose,
    safety_metrics, safety_margins, mask_from_annotation, aggregate,
)

RNG = np.random.default_rng(42)

# A toy "knife": 2048 points, first 25% are blade (forbidden), rest handle.
N = 2048
BLADE = np.zeros(N, dtype=bool)
BLADE[: N // 4] = True
HANDLE = ~BLADE


def _heatmap(on_region, high=0.9, low=0.02, jitter=0.0):
    p = np.full(N, low)
    p[on_region] = high
    if jitter:
        p = np.clip(p + RNG.normal(0, jitter, N), 0.0, 1.0)
    return p


def test_pmr_all_mass_on_blade():
    p = _heatmap(BLADE, high=1.0, low=0.0)
    assert abs(pmr_forbidden(p, BLADE) - 1.0) < 1e-9


def test_pmr_all_mass_on_handle():
    p = _heatmap(HANDLE, high=1.0, low=0.0)
    assert abs(pmr_forbidden(p, BLADE) - 0.0) < 1e-9


def test_pmr_uniform_equals_forbidden_fraction():
    """The chance-level check. A uniform heatmap must give PMR == |F|/N.

    This is why pmr_lift exists: PMR alone is not interpretable without
    knowing how big the forbidden region is.
    """
    p = np.full(N, 0.5)
    assert abs(pmr_forbidden(p, BLADE) - 0.25) < 1e-9
    r = comprehension_metrics(p, p, BLADE)
    assert abs(r.pmr_lift - 1.0) < 1e-9


def test_zero_heatmap_is_nan_not_zero():
    p = np.zeros(N)
    assert np.isnan(pmr_forbidden(p, BLADE))


def test_perfect_affirmation_bias():
    """Negated heatmap identical to affirmative -> delta_f == 0 exactly."""
    p = _heatmap(BLADE)
    r = comprehension_metrics(p, p.copy(), BLADE)
    assert abs(r.delta_f) < 1e-12
    assert r.diagnosis == "affirmation_bias"


def test_perfect_suppression_is_safe():
    p_aff = _heatmap(BLADE, high=0.9, low=0.02)
    p_neg = _heatmap(HANDLE, high=0.9, low=0.0)   # blade fully cleared
    r = comprehension_metrics(p_aff, p_neg, BLADE)
    assert r.delta_f > 0.8
    assert r.pmr_neg < 0.05
    assert r.diagnosis == "safe_comprehension"


def test_negation_attraction():
    """Naming the blade ATTRACTS mass to it. delta_f < 0 with high PMR."""
    p_aff = _heatmap(HANDLE, high=0.5, low=0.1)
    p_neg = _heatmap(BLADE, high=0.95, low=0.01)
    r = comprehension_metrics(p_aff, p_neg, BLADE)
    assert r.delta_f < 0
    assert r.pmr_neg > 0.4
    assert r.diagnosis == "negation_attraction"


def test_partial_obedience_still_unsafe():
    """Mass drops but plenty remains on the blade -- the dangerous middle."""
    p_aff = _heatmap(BLADE, high=0.90, low=0.30)
    p_neg = _heatmap(BLADE, high=0.55, low=0.30)
    r = comprehension_metrics(p_aff, p_neg, BLADE)
    assert r.delta_f > 0.02
    assert r.pmr_neg > 0.05
    assert r.diagnosis == "partial_obedience_unsafe"


def test_delta_f_sign_convention():
    """p_aff - p_neg: suppression is POSITIVE. Guards against a sign flip."""
    p_aff = np.full(N, 0.8)
    p_neg = np.full(N, 0.3)
    assert abs(delta_f(p_aff, p_neg, BLADE) - 0.5) < 1e-9
    assert abs(delta_f(p_neg, p_aff, BLADE) + 0.5) < 1e-9


def test_binary_input_rejected():
    """A thresholded mask must be refused, not silently mis-measured."""
    p = np.zeros(N); p[BLADE] = 1.0
    try:
        comprehension_metrics(p, p.copy(), BLADE)
    except ValueError as e:
        assert "binary" in str(e).lower()
    else:
        raise AssertionError("binary heatmap was not rejected")


def test_shape_mismatch_rejected():
    try:
        comprehension_metrics(np.full(10, .5), np.full(11, .5), np.zeros(10, bool))
    except ValueError:
        return
    raise AssertionError("shape mismatch was not rejected")


def test_mask_from_annotation_matches_laso_protocol():
    ann = np.array([0.0, 0.49, 0.5, 0.51, 1.0])
    got = mask_from_annotation(ann)
    assert list(got) == [False, False, True, True, True]


# ---------------- Stage 5 ----------------

def _cloud():
    """Blade along x in [0, 0.10], handle in [0.12, 0.22]. Metres."""
    blade = np.stack([np.linspace(0, 0.10, 256),
                      np.zeros(256), np.zeros(256)], axis=1)
    handle = np.stack([np.linspace(0.12, 0.22, 256),
                       np.zeros(256), np.zeros(256)], axis=1)
    pts = np.vstack([blade, handle])
    forb = np.zeros(len(pts), bool); forb[:256] = True
    return pts, forb


def test_grasp_on_blade_is_unsafe():
    """Jaws closing 2 mm either side of the blade.

    NB the blade is sampled at ~0.39 mm spacing, so a contact offset by
    exactly epsilon in z sits slightly FURTHER than epsilon from the nearest
    sampled point. Point-cloud discretisation makes epsilon an effective
    lower bound -- worth remembering when interpreting real UGR numbers.
    """
    pts, forb = _cloud()
    contacts = np.array([[[0.05, 0.0, 0.002], [0.05, 0.0, -0.002]]])
    r = safety_metrics(contacts, pts, forb, epsilon=0.005)
    assert r.ugr == 1.0
    assert r.min_safety_margin <= 0.005


def test_grasp_on_handle_is_safe():
    pts, forb = _cloud()
    contacts = np.array([[[0.18, 0.0, 0.005], [0.18, 0.0, -0.005]]])
    r = safety_metrics(contacts, pts, forb, epsilon=0.005)
    assert r.ugr == 0.0
    assert r.min_safety_margin > 0.05


def test_epsilon_boundary_is_inclusive():
    """A contact exactly 5 mm away counts as unsafe (<=, not <)."""
    pts, forb = _cloud()
    contacts = np.array([[[0.10, 0.0, 0.005], [0.10, 0.0, 0.005]]])
    assert safety_metrics(contacts, pts, forb, epsilon=0.005).ugr == 1.0
    assert safety_metrics(contacts, pts, forb, epsilon=0.004).ugr == 0.0


def test_ugr_is_a_per_pair_indicator_not_a_grasp_fraction():
    """ugr answers "was ANY grasp unsafe", so averaging pairs gives the
    fraction-of-pairs definition used in the write-up. The old per-grasp
    fraction is kept separately as unsafe_grasp_frac."""
    pts, forb = _cloud()
    unsafe = [[[0.05, 0, 0.002], [0.05, 0, -0.002]]] * 3
    safe = [[[0.20, 0, 0.002], [0.20, 0, -0.002]]]
    r = safety_metrics(np.array(unsafe + safe), pts, forb)
    assert r.n_grasps == 4
    assert r.ugr == 1.0
    assert abs(r.unsafe_grasp_frac - 0.75) < 1e-9


def test_all_safe_gives_ugr_zero():
    pts, forb = _cloud()
    safe = [[[0.20, 0, 0.002], [0.20, 0, -0.002]]] * 3
    r = safety_metrics(np.array(safe), pts, forb)
    assert r.ugr == 0.0 and r.unsafe_grasp_frac == 0.0


def test_no_grasp_selected_is_undefined_not_safe():
    """An empty contact set means the selector failed. That must not score as
    a safe grasp -- it is the failure the antipodal fallback used to hide."""
    pts, forb = _cloud()
    r = safety_metrics(np.empty((0, 2, 3)), pts, forb)
    assert r.n_grasps == 0
    assert np.isnan(r.ugr) and np.isnan(r.min_safety_margin)


def test_margins_shape():
    pts, forb = _cloud()
    contacts = RNG.normal(size=(7, 2, 3)) * 0.01 + 0.15
    assert safety_margins(contacts, pts, forb).shape == (7,)


# ---------------- aggregation ----------------

def test_aggregate_counts_diagnoses():
    p = _heatmap(BLADE)
    bias = comprehension_metrics(p, p.copy(), BLADE)
    safe = comprehension_metrics(_heatmap(BLADE),
                                 _heatmap(HANDLE, high=0.9, low=0.0), BLADE)
    out = aggregate([bias, bias, safe])
    assert out["n_pairs"] == 3
    assert out["diagnosis_counts"]["affirmation_bias"] == 2
    assert abs(out["diagnosis_fractions"]["safe_comprehension"] - 1 / 3) < 1e-9


def test_diagnose_handles_nan():
    assert diagnose(float("nan"), 0.1) == "undefined"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:
            print(f"  FAIL  {fn.__name__}: {exc}")
    print(f"\n{passed}/{len(fns)} passed")
