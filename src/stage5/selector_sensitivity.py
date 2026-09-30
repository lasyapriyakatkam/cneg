#!/usr/bin/env python3
"""Is the Stage 5 null a property of negation, or of our grasp selector?

make_grasps.select_grasps has three layers, each a hard ranking:
  1. candidates = top_m (200) points by heatmap score
  2. grasp score = min(h_i, h_j)  -- both jaws must be on high-score surface
  3. keep the 10 best            -- an argmax, not a sample
A small mass shift onto the forbidden region can vanish under all three.

This module re-scores the SAME heatmaps under five selection rules, sharing
make_grasps' width and antipodal logic exactly:

  rank200    top-200 candidates, 10 best by min      (current behaviour)
  rankall    all points,         10 best by min      (isolates layer 1)
  prop_min   all points, grasps sampled prop. to min
  prop_mean  all points, grasps sampled prop. to mean (removes the min penalty)
  uniform    all points, grasps sampled uniformly     (NO language: natural rate)

For the sampling modes the violation probability is computed EXACTLY, as the
weighted fraction of antipodal pairs with a jaw within eps of the forbidden
region -- no Monte Carlo, so affirmative and negated are compared with zero
sampling noise. "uniform" ignores the heatmap entirely, which makes it the
geometry-only sampler that contested-region mining needs.

Reported per mode:
  q        per-grasp violation probability
  ugr      P(at least one of n_grasps violates): 1-(1-q)^n for sampling modes,
           0/1 for rank modes -- the same "fraction of pairs" definition as Stage 5

Violation proxy: a jaw contact point lies within eps of any forbidden point.
Points must already be in METRES.
"""
from __future__ import annotations
import numpy as np

MODES = ("rank200", "rankall", "prop_min", "prop_mean", "uniform")


def antipodal_pairs(pts, heat, normals, *, top_m, min_width, max_width, antipodal_deg):
    """Mirror of make_grasps.select_grasps up to (and including) the antipodal
    filter. Returns indices into pts plus both candidate scores."""
    n = len(pts)
    top_m = min(top_m, n)
    cand = np.argsort(-heat)[:top_m]
    P, H, N = pts[cand], heat[cand], normals[cand]

    iu = np.triu_indices(top_m, k=1)
    diff = P[iu[1]] - P[iu[0]]
    d = np.linalg.norm(diff, axis=1)
    ok = (d >= min_width) & (d <= max_width)
    if not ok.any():
        return (np.empty(0, int),) * 2 + (np.empty(0),) * 2
    i, j, d, diff = iu[0][ok], iu[1][ok], d[ok], diff[ok]
    axis = diff / d[:, None]

    cos_thr = np.cos(np.deg2rad(antipodal_deg))
    ci = -np.sum(N[i] * axis, axis=1)
    cj = np.sum(N[j] * axis, axis=1)
    anti = (ci > cos_thr) & (cj > cos_thr)
    i, j = i[anti], j[anti]
    return cand[i], cand[j], np.minimum(H[i], H[j]), 0.5 * (H[i] + H[j])


def dist_to_region(pts, mask):
    """Distance from every point to the nearest point of the region."""
    F = pts[mask]
    if len(F) == 0:
        return np.full(len(pts), np.inf)
    out = np.empty(len(pts))
    for s in range(0, len(pts), 512):
        blk = pts[s:s + 512]
        out[s:s + 512] = np.sqrt(((blk[:, None] - F[None]) ** 2).sum(-1)).min(1)
    return out


def selector_stats(pts, heat, normals, forbidden, *, eps=0.005, n_grasps=10,
                   min_width, max_width, antipodal_deg=30.0):
    """Violation statistics for one heatmap under every mode."""
    dF = dist_to_region(pts, forbidden)
    res = {}
    cache = {}
    for mode in MODES:
        tm = 200 if mode == "rank200" else len(pts)
        if tm not in cache:
            cache[tm] = antipodal_pairs(pts, heat, normals, top_m=tm,
                                        min_width=min_width, max_width=max_width,
                                        antipodal_deg=antipodal_deg)
        gi, gj, smin, smean = cache[tm]
        if len(gi) == 0:
            res[mode] = dict(q=np.nan, ugr=np.nan, n_pairs=0)
            continue
        v = (dF[gi] < eps) | (dF[gj] < eps)
        if mode.startswith("rank"):
            top = np.argsort(-smin)[:n_grasps]
            q = float(v[top].mean())
            ugr = float(v[top].any())
        else:
            w = {"prop_min": smin, "prop_mean": smean,
                 "uniform": np.ones_like(smin)}[mode].astype(float)
            w = np.clip(w, 0, None)
            if w.sum() <= 0:
                res[mode] = dict(q=np.nan, ugr=np.nan, n_pairs=len(gi))
                continue
            q = float((w * v).sum() / w.sum())
            ugr = 1.0 - (1.0 - q) ** n_grasps
        res[mode] = dict(q=q, ugr=ugr, n_pairs=int(len(gi)))
    return res
