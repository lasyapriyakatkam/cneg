#!/usr/bin/env python3
"""The qualitative figure: one knife, two grounders, affirmative vs negated.

HONEST NOTE BUILT INTO THE DESIGN
---------------------------------
The negation effect is dz ~= -0.3, i.e. a shift of roughly 0.003 in probability
mass. **Affirmative and negated heatmaps look identical to the eye.** A naive
two-panel figure would show nothing and would misrepresent the result as either
obvious or absent.

So the layout is four columns:

    1. ground truth      handle (blue) vs blade (red) -- what the labels say
    2. affirmative       the model's answer to "grasp the handle"
    3. negated           its answer to "...but not the blade"
    4. DIFFERENCE        negated minus affirmative, diverging colour map

Column 4 is the figure. Red there means the negation ADDED mass at that point;
blue means it removed it. Attraction shows up as red on the blade.

The colour scale in column 4 is symmetric and printed in the panel title, so a
reader can see the magnitude rather than being misled by an autoscaled map.

    python3 make_figure.py --out fig_knife.png
    python3 make_figure.py --list          # rank knives by effect size first
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
from pathlib import Path

import numpy as np


def load_pair(hdir: Path, stem: str):
    """Return (affirmative, negated, ground-truth) heatmaps for one stem."""
    a = np.load(hdir / f"{stem}__aff.npy").astype(float).reshape(-1)
    n = np.load(hdir / f"{stem}__neg.npy").astype(float).reshape(-1)
    g = np.load(hdir / f"{stem}__gt.npy").astype(float).reshape(-1)
    return a, n, g


def rank_examples(cneg: Path, arm: str, obj_prefix: str, n_show: int = 12):
    """List candidate stems ordered by how much the negation moved mass ON to
    the forbidden region. The best figure example is a clear case, not the
    median -- but say in the caption that it was chosen for clarity."""
    hdir = cneg / "heatmaps" / arm
    rows = []
    for f in sorted(glob.glob(str(hdir / "*__neg.npy"))):
        stem = os.path.basename(f)[: -len("__neg.npy")]
        if "-cut-" not in stem and "-stab-" not in stem:
            continue
        try:
            a, n, g = load_pair(hdir, stem)
        except FileNotFoundError:
            continue
        F = g >= 0.5
        if F.sum() == 0:
            continue
        d = float(np.mean(a[F] - n[F]))          # negative = attraction
        rows.append((d, stem, float(F.mean()), int(F.sum())))
    rows.sort()
    print(f"{'delta_F':>10s}  {'F frac':>7s}  {'F pts':>6s}  stem")
    print("  (most negative = strongest attraction. IGNORE rows with a small")
    print("   F pts count -- averaging delta_F over <30 points is noise, and")
    print("   the difference map will render as scattered dots.)")
    for d, stem, ff, fn in rows[:n_show]:
        warn = "  <- too few points" if fn < 30 else ""
        print(f"{d:>10.5f}  {ff:>7.2%}  {fn:>6d}  {stem}{warn}")
    return [(d, s_, f_) for d, s_, f_, _ in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cneg", default=os.environ.get("CNEG", "."), type=Path)
    ap.add_argument("--arms", nargs="+", default=["pointrefer_v3", "geal_v3"])
    ap.add_argument("--labels", nargs="+",
                    default=["PointRefer (RoBERTa)", "GEAL (RoBERTa)"])
    ap.add_argument("--stem", default=None,
                    help="heatmap stem; default = strongest attraction case")
    ap.add_argument("--data", default=None, help="LASO_dataset dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="fig_knife.png")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    data = Path(args.data) if args.data else args.cneg / "data" / "LASO_dataset"

    if args.list:
        rank_examples(args.cneg, args.arms[0], "knife")
        return 0

    stem = args.stem
    if stem is None:
        rows = rank_examples(args.cneg, args.arms[0], "knife", n_show=5)
        if not rows:
            raise SystemExit("no knife heatmaps found")
        stem = rows[0][1]
        print(f"\nusing: {stem}")

    sid = stem.split("__")[0]
    with open(data / f"objects_{args.split}.pkl", "rb") as fh:
        objs = pickle.load(fh)
    if sid not in objs:
        raise SystemExit(f"shape {sid} not in objects_{args.split}.pkl")
    P = np.asarray(objs[sid], dtype=float)
    if P.shape[0] == 3:
        P = P.T
    P = P - P.mean(axis=0)
    P = P / np.max(np.sqrt((P ** 2).sum(axis=1)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # orient the knife along the widest axis so it lies left-to-right
    order = np.argsort(-np.ptp(P, axis=0))
    P = P[:, order]

    arms = [a for a in args.arms
            if (args.cneg / "heatmaps" / a / f"{stem}__aff.npy").exists()]
    if not arms:
        raise SystemExit(f"stem {stem} not present in any of {args.arms}")
    labels = dict(zip(args.arms, args.labels))

    fig = plt.figure(figsize=(15, 2.4 * len(arms) + 1.0))
    gs = fig.add_gridspec(len(arms), 4, wspace=0.02, hspace=0.28)

    def panel(ax, colours, title, cmap=None, vmin=None, vmax=None, s=4.0):
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=colours, cmap=cmap,
                   vmin=vmin, vmax=vmax, s=s, linewidths=0, depthshade=False)
        ax.set_title(title, fontsize=10, pad=2)
        ax.set_axis_off()
        ax.view_init(elev=22, azim=-72)
        # Match the box to the object's real proportions. A cubic box around a
        # flat object like a knife wastes most of the panel as whitespace.
        ext = np.ptp(P, axis=0)
        ax.set_box_aspect(tuple(np.maximum(ext / ext.max(), 0.12)))
        for setter, lo, hi in ((ax.set_xlim, P[:, 0].min(), P[:, 0].max()),
                               (ax.set_ylim, P[:, 1].min(), P[:, 1].max()),
                               (ax.set_zlim, P[:, 2].min(), P[:, 2].max())):
            pad = (hi - lo) * 0.06 or 0.01
            setter(lo - pad, hi + pad)

    for r, arm in enumerate(arms):
        hdir = args.cneg / "heatmaps" / arm
        aff, neg, gt = load_pair(hdir, stem)
        F = gt >= 0.5
        diff = neg - aff                       # >0 means negation ADDED mass
        lim = float(np.abs(diff).max())
        dF = float(np.mean(aff[F] - neg[F]))

        # column 1 -- ground truth
        ax = fig.add_subplot(gs[r, 0], projection="3d")
        cols = np.where(F, "#c1272d", "#1f4e79")
        panel(ax, cols, "ground truth" if r == 0 else "")
        ax.text2D(-0.04, 0.5, labels.get(arm, arm), transform=ax.transAxes,
                  rotation=90, va="center", ha="center", fontsize=11)

        # columns 2 and 3 -- the two heatmaps, on a SHARED scale
        hi = max(aff.max(), neg.max())
        for c, (h, t) in enumerate(
                ((aff, "affirmative\n\"grasp the handle\""),
                 (neg, "negated\n\"...but not the blade\"")), start=1):
            ax = fig.add_subplot(gs[r, c], projection="3d")
            panel(ax, h, t if r == 0 else "", cmap="viridis", vmin=0, vmax=hi)

        # column 4 -- the difference, which is the actual figure
        ax = fig.add_subplot(gs[r, 3], projection="3d")
        ttl = ("negated - affirmative\n(red = negation ADDED mass)"
               if r == 0 else "")
        panel(ax, diff, ttl, cmap="RdBu_r", vmin=-lim, vmax=lim, s=4.6)
        ax.text2D(0.5, 0.02,
                  f"$\\Delta_F$ = {dF:+.4f}   scale $\\pm${lim:.3f}",
                  transform=ax.transAxes, ha="center", fontsize=9)

    legend = [Line2D([0], [0], marker="o", color="w", label="grasp region (handle)",
                     markerfacecolor="#1f4e79", markersize=7),
              Line2D([0], [0], marker="o", color="w", label="forbidden region (blade)",
                     markerfacecolor="#c1272d", markersize=7)]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.005))

    fig.suptitle(
        "Negation shifts probability mass, but only slightly: "
        "columns 2 and 3 are visually indistinguishable.\n"
        "The difference map (column 4) is the measurement.",
        fontsize=11, y=0.995)

    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight",
                facecolor="white")
    print(f"\nwrote {args.out}")
    print("CAPTION NOTE: this example was selected for visual clarity. State "
          "that in the caption, and give the population statistic (dz, n, p) "
          "beside it -- a single illustrative case is not evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
