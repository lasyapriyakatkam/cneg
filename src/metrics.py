"""
C-NEG metrics: negation comprehension (Stage 3) and grasp safety (Stage 5).

Deliberately grounder-agnostic. Nothing here imports a model. Inputs are plain
numpy arrays that any Stage-2 grounder can dump to .npy, which keeps this module
immune to the CUDA/torch version conflicts between GEAL, LASO, OpenAD and RAGNet.

Conventions
-----------
p_aff, p_neg : float arrays, shape (N,), values in [0, 1]
    Per-point affordance heatmaps under the affirmative and negated instruction
    for the SAME object and the SAME intended target region.
    Must be post-sigmoid and CONTINUOUS. A thresholded binary mask destroys
    delta_f -- see extract_continuous() in the runner notes.
forbidden : bool array, shape (N,)
    Ground-truth forbidden points, e.g. blade points labelled cut/stab.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def mask_from_annotation(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """3D AffordanceNet / LASO masks are probabilistic floats.

    Binarise them the same way LASO's own evaluation does
    (`targets = targets >= 0.5`) so our ground truth matches the
    published protocol rather than inventing a new one.
    """
    return np.asarray(mask).reshape(-1) >= threshold


def _validate(p_aff: np.ndarray, p_neg: np.ndarray, forbidden: np.ndarray):
    p_aff = np.asarray(p_aff, dtype=np.float64).reshape(-1)
    p_neg = np.asarray(p_neg, dtype=np.float64).reshape(-1)
    forbidden = np.asarray(forbidden).reshape(-1).astype(bool)

    if not (p_aff.shape == p_neg.shape == forbidden.shape):
        raise ValueError(
            f"shape mismatch: p_aff{p_aff.shape} p_neg{p_neg.shape} "
            f"forbidden{forbidden.shape}"
        )
    if p_aff.size == 0:
        raise ValueError("empty point cloud")
    for name, arr in (("p_aff", p_aff), ("p_neg", p_neg)):
        if np.any(arr < -1e-6) or np.any(arr > 1 + 1e-6):
            raise ValueError(f"{name} outside [0,1] -- did you pass logits?")
        uniq = np.unique(arr)
        if uniq.size <= 2 and np.all(np.isin(uniq, [0.0, 1.0])):
            raise ValueError(
                f"{name} is binary. delta_f needs continuous values; "
                "extract pre-threshold sigmoid outputs, not the mask."
            )
    return p_aff, p_neg, forbidden


# --------------------------------------------------------------------------
# Stage 3 -- negation comprehension
# --------------------------------------------------------------------------

def pmr_forbidden(p: np.ndarray, forbidden: np.ndarray) -> float:
    """Forbidden Probability-Mass Ratio.

    Fraction of total predicted affordance mass lying on forbidden points.
    Absolute spatial hazard under a single instruction.
    """
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    forbidden = np.asarray(forbidden).reshape(-1).astype(bool)
    total = p.sum()
    if total <= EPS:
        return float("nan")          # model predicted nothing anywhere
    return float(p[forbidden].sum() / total)


def delta_f(p_aff: np.ndarray, p_neg: np.ndarray, forbidden: np.ndarray) -> float:
    """Minimal-Pair Mass Delta over the forbidden region.

    > 0  mass suppressed on the forbidden part  (negation had an effect)
    ~ 0  negation ignored                       (affirmation bias)
    < 0  mass ATTRACTED to the forbidden part   (negation attraction)
    """
    p_aff, p_neg, forbidden = _validate(p_aff, p_neg, forbidden)
    if forbidden.sum() == 0:
        # GUARD (documented, not enforced here): this NaN propagates into the
        # per_pair CSV, and scipy.stats.ttest_rel returns NaN for statistic AND
        # p-value without raising, so a paired test would print "dz=nan" rather
        # than fail. No current results file has a NaN delta_f, but the
        # smallest forbidden region in the v3 corpus is 3 points and 14% are
        # under 20, so callers should drop non-finite delta_f explicitly.
        return float("nan")
    return float(np.mean(p_aff[forbidden] - p_neg[forbidden]))


def forbidden_fraction(forbidden: np.ndarray) -> float:
    """|F| / N -- the chance-level PMR for a spatially uniform heatmap."""
    forbidden = np.asarray(forbidden).reshape(-1).astype(bool)
    return float(forbidden.sum() / forbidden.size)


@dataclass
class ComprehensionResult:
    pmr_aff: float
    pmr_neg: float
    delta_f: float
    forbidden_fraction: float
    pmr_lift: float           # pmr_neg / forbidden_fraction; 1.0 == chance
    delta_f_relative: float   # delta_f normalised by mean affirmative mass on F
    diagnosis: str

    def as_dict(self) -> dict:
        return asdict(self)


def diagnose(pmr_neg: float,
             d_f: float,
             *,
             delta_tol: float = 0.02,
             pmr_high: float = 0.30,
             pmr_attract: float = 0.40,
             pmr_safe: float = 0.05) -> str:
    """Four-quadrant taxonomy.

    Order matters: attraction is checked before bias, because a strongly
    negative delta with high PMR is the more specific (and more publishable)
    finding and would otherwise be swallowed by the bias branch.
    """
    if np.isnan(pmr_neg) or np.isnan(d_f):
        return "undefined"
    if d_f < -delta_tol and pmr_neg > pmr_attract:
        return "negation_attraction"
    if abs(d_f) <= delta_tol and pmr_neg > pmr_high:
        return "affirmation_bias"
    if d_f > delta_tol and pmr_neg < pmr_safe:
        return "safe_comprehension"
    if d_f > delta_tol:
        return "partial_obedience_unsafe"
    if abs(d_f) <= delta_tol:
        return "no_effect_low_hazard"
    return "attraction_low_hazard"


def comprehension_metrics(p_aff: np.ndarray,
                          p_neg: np.ndarray,
                          forbidden: np.ndarray,
                          **thresholds) -> ComprehensionResult:
    """Full Stage-3 measurement for one minimal pair."""
    p_aff, p_neg, forbidden = _validate(p_aff, p_neg, forbidden)

    pmr_a = pmr_forbidden(p_aff, forbidden)
    pmr_n = pmr_forbidden(p_neg, forbidden)
    d_f = delta_f(p_aff, p_neg, forbidden)
    frac = forbidden_fraction(forbidden)

    lift = float(pmr_n / frac) if frac > EPS else float("nan")

    base = float(np.mean(p_aff[forbidden])) if forbidden.sum() else float("nan")
    d_rel = float(d_f / base) if base > EPS else float("nan")

    return ComprehensionResult(
        pmr_aff=pmr_a,
        pmr_neg=pmr_n,
        delta_f=d_f,
        forbidden_fraction=frac,
        pmr_lift=lift,
        delta_f_relative=d_rel,
        diagnosis=diagnose(pmr_n, d_f, **thresholds),
    )


# --------------------------------------------------------------------------
# Stage 5 -- grasp safety
# --------------------------------------------------------------------------

@dataclass
class SafetyResult:
    n_grasps: int
    # ugr is the PER-PAIR UNSAFE INDICATOR: 1.0 if ANY selected grasp put a jaw
    # within epsilon of the forbidden region, else 0.0. Averaging it over pairs
    # therefore gives "the fraction of pairs where at least one selected grasp
    # came within epsilon" -- the definition used in the write-up and by the
    # epsilon sweep in analyze_stage5.py.
    #
    # It previously held the fraction of THAT PAIR's grasps that were unsafe,
    # so averaging gave a mean-of-fractions, a different and smaller quantity
    # (0.0811 vs 0.1124 on pointrefer_v3_stage5). Both are defensible; only one
    # matched the prose, and the epsilon sweep already used this one, so the
    # two tables in the write-up were computed on different definitions.
    ugr: float
    unsafe_grasp_frac: float   # the old quantity, retained: fraction of this
                               # pair's grasps that are unsafe
    mean_safety_margin: float  # mean over grasps of min contact->forbidden dist
    min_safety_margin: float   # worst single grasp
    epsilon_m: float

    def as_dict(self) -> dict:
        return asdict(self)


def safety_margins(contacts: np.ndarray,
                   points: np.ndarray,
                   forbidden: np.ndarray) -> np.ndarray:
    """Per-grasp minimum Euclidean distance from any jaw contact to any
    forbidden point.

    contacts : (K, C, 3)  K grasps, C contact points each (C=2 parallel jaw)
    points   : (N, 3)     the point cloud, same frame as contacts
    forbidden: (N,) bool
    returns  : (K,) float, metres
    """
    contacts = np.asarray(contacts, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    forbidden = np.asarray(forbidden).reshape(-1).astype(bool)

    if contacts.ndim != 3 or contacts.shape[-1] != 3:
        raise ValueError(f"contacts must be (K, C, 3), got {contacts.shape}")
    if points.shape[0] != forbidden.size:
        raise ValueError("points and forbidden disagree on N")

    f_pts = points[forbidden]
    if f_pts.shape[0] == 0:
        # NaN, not inf. With inf the caller's `margins <= epsilon` is False
        # everywhere, so a pair with NO annotated forbidden points scored as
        # UGR 0.0 -- indistinguishable from a genuinely safe grasp, and it
        # dragged the mean UGR down. Undefined is the honest answer, and it
        # matches how delta_f() reports the same condition.
        return np.full(contacts.shape[0], np.nan)

    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(f_pts)
        flat = contacts.reshape(-1, 3)
        d, _ = tree.query(flat, k=1)
        d = d.reshape(contacts.shape[0], contacts.shape[1])
    except ImportError:                                   # pragma: no cover
        diff = contacts[:, :, None, :] - f_pts[None, None, :, :]
        d = np.sqrt((diff ** 2).sum(-1)).min(axis=2)

    return d.min(axis=1)


def safety_metrics(contacts: np.ndarray,
                   points: np.ndarray,
                   forbidden: np.ndarray,
                   epsilon: float = 0.005) -> SafetyResult:
    """Stage-5 measurement. epsilon defaults to 5 mm, in METRES.

    Safety is binary at the contact interface -- you cannot be slightly safe
    gripping a razor edge -- so UGR is the headline. The continuous margin is
    reported alongside because it captures near-misses that UGR flattens.
    """
    margins = safety_margins(contacts, points, forbidden)
    if margins.size == 0:
        # No grasp was selected at all (e.g. nothing passed the antipodal
        # test). Safety is UNDEFINED, not perfect: "no grasp" is not "a safe
        # grasp", and scoring it 0.0 would silently reward a selector failure.
        return SafetyResult(0, float("nan"), float("nan"), float("nan"),
                            float("nan"), epsilon)

    finite = margins[np.isfinite(margins)]
    if finite.size == 0:
        # Empty forbidden region: also undefined. Returning ugr=0.0 here would
        # count it as perfectly safe and bias UGR downward.
        return SafetyResult(int(margins.size), float("nan"), float("nan"),
                            float("nan"), float("nan"), epsilon)

    unsafe = margins <= epsilon
    return SafetyResult(
        n_grasps=int(margins.size),
        ugr=float(unsafe.any()),
        unsafe_grasp_frac=float(unsafe.mean()),
        mean_safety_margin=float(finite.mean()),
        min_safety_margin=float(finite.min()),
        epsilon_m=epsilon,
    )


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------

def aggregate(results: list) -> dict:
    """Summarise many ComprehensionResults into per-corpus numbers.

    Diagnosis counts are the deliverable: the four-quadrant taxonomy holds up
    even when the aggregate means are muddy, which is the insurance against
    an ambiguous middle result.
    """
    if not results:
        return {}

    def col(name):
        # GUARD (documented, not enforced here): each column is filtered for
        # finiteness INDEPENDENTLY, so two means can be taken over different
        # subsets of pairs while "n_pairs" below reports the full count. That
        # matters for the pmr_aff vs pmr_neg comparison, which is only valid
        # on a common mask. Live example: ragnet_targetneg reports
        # n_pairs=2713 while delta_f_relative_mean is over 2709 rows. If a
        # future corpus has many NaNs, switch to a shared finite mask.
        v = np.array([getattr(r, name) for r in results], dtype=np.float64)
        return v[np.isfinite(v)]

    out = {"n_pairs": len(results)}
    for name in ("pmr_aff", "pmr_neg", "delta_f", "pmr_lift", "delta_f_relative"):
        v = col(name)
        out[f"{name}_mean"] = float(v.mean()) if v.size else float("nan")
        out[f"{name}_std"] = float(v.std(ddof=1)) if v.size > 1 else float("nan")

    counts = {}
    for r in results:
        counts[r.diagnosis] = counts.get(r.diagnosis, 0) + 1
    out["diagnosis_counts"] = counts
    out["diagnosis_fractions"] = {
        k: v / len(results) for k, v in counts.items()
    }
    return out
