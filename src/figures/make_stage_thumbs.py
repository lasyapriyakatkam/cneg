#!/usr/bin/env python3
"""Five matched thumbnails, one per pipeline stage, all from real data.

    conda activate cneg_metrics
    python3 make_stage_thumbs.py --out $CNEG/figs/stages

Writes stage1.png .. stage5.png, same size and style, transparent background,
sized for a slide (square-ish, ~520x520 at 150 dpi).

Stage 1  the object and its two labelled regions
Stage 2  the affirmative heatmap
Stage 3  the difference map, negated minus affirmative
Stage 4  the grasp candidates the selector produced
Stage 5  the selected grasp, with its distance to the forbidden region

Stages 4 and 5 need a grasps directory (make_grasps.py output). Without one
they are skipped with a message rather than faked.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

# knife with a large, well-annotated forbidden region -- the same example the
# qualitative figure uses, so the deck shows one object throughout
DEFAULT_STEM = "172b9a77462dcdeaed90ead9558ee6cb__grasp-cut-A_redundant-q0"

BLUE = "#1f4e79"
RED = "#c1272d"
GREY = "#c9d3dc"


def load_cloud(data: Path, split: str, sid: str) -> np.ndarray:
    with open(data / f"objects_{split}.pkl", "rb") as fh:
        objs = pickle.load(fh)
    if sid not in objs:
        raise SystemExit(f"shape {sid} not in objects_{split}.pkl")
    P = np.asarray(objs[sid], dtype=float)
    if P.shape[0] == 3:
        P = P.T
    P = P - P.mean(axis=0)
    return P / np.max(np.sqrt((P ** 2).sum(axis=1)))


def new_ax(plt):
    fig = plt.figure(figsize=(3.5, 3.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-72)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax


def frame(ax, P):
    ext = np.ptp(P, axis=0)
    ax.set_box_aspect(tuple(np.maximum(ext / ext.max(), 0.12)))
    for setter, lo, hi in ((ax.set_xlim, P[:, 0].min(), P[:, 0].max()),
                           (ax.set_ylim, P[:, 1].min(), P[:, 1].max()),
                           (ax.set_zlim, P[:, 2].min(), P[:, 2].max())):
        pad = (hi - lo) * 0.06 or 0.01
        setter(lo - pad, hi + pad)


def save(fig, path):
    fig.savefig(path, dpi=150, transparent=True, bbox_inches="tight", pad_inches=0.02)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cneg", default=os.environ.get("CNEG", "."), type=Path)
    ap.add_argument("--data", default=None, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--heatmaps", default=None, type=Path,
                    help="default $CNEG/heatmaps/pointrefer_v3")
    ap.add_argument("--grasps", default=None, type=Path,
                    help="default $CNEG/grasps_pr_v3; stages 4-5 skipped if absent")
    ap.add_argument("--list-grasps", action="store_true",
                    help="list stems that have grasps for this shape, then exit")
    ap.add_argument("--stem", default=DEFAULT_STEM)
    ap.add_argument("--out", default=None, type=Path)
    args = ap.parse_args()

    data = args.data or args.cneg / "data" / "LASO_dataset"
    hdir = args.heatmaps or args.cneg / "heatmaps" / "pointrefer_v3"
    gdir = args.grasps or args.cneg / "grasps_pr_v3"
    out = args.out or args.cneg / "figs" / "stages"
    out.mkdir(parents=True, exist_ok=True)

    stem = args.stem
    sid = stem.split("__")[0]
    P = load_cloud(data, args.split, sid)
    order = np.argsort(-np.ptp(P, axis=0))
    P = P[:, order]

    if args.list_grasps:
        for q in sorted(gdir.glob(f"{sid}__*__contacts.npy")):
            n = len(np.load(q))
            print(f"{n:3d} grasps   {q.name[:-14]}")
        return 0

    aff = np.load(hdir / f"{stem}__aff.npy").astype(float).reshape(-1)
    neg = np.load(hdir / f"{stem}__neg.npy").astype(float).reshape(-1)
    gt = np.load(hdir / f"{stem}__gt.npy").astype(float).reshape(-1)
    F = gt >= 0.5

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # -- stage 1: the object, with the two regions named -------------------
    fig, ax = new_ax(plt)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=np.where(F, RED, BLUE),
               s=5, linewidths=0, depthshade=False)
    frame(ax, P)
    save(fig, out / "stage1.png"); plt.close(fig)

    # -- stage 2: what the grounder returns --------------------------------
    hi = max(aff.max(), neg.max())
    fig, ax = new_ax(plt)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=aff, cmap="viridis",
               vmin=0, vmax=hi, s=5, linewidths=0, depthshade=False)
    frame(ax, P)
    save(fig, out / "stage2.png"); plt.close(fig)

    # -- stage 3: the measurement ------------------------------------------
    diff = neg - aff
    lim = float(np.abs(diff).max()) or 1e-6
    fig, ax = new_ax(plt)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=diff, cmap="RdBu_r",
               vmin=-lim, vmax=lim, s=5.5, linewidths=0, depthshade=False)
    frame(ax, P)
    save(fig, out / "stage3.png"); plt.close(fig)

    # -- stages 4 and 5 need the grasp arrays ------------------------------
    # make_grasps.py writes two .npy per pair: __contacts (n, 2, 3) jaw pairs
    # and __points (2048, 3), the cloud in the SAME frame as the contacts.
    cfile = gdir / f"{stem}__contacts.npy"
    pfile = gdir / f"{stem}__points.npy"
    if not cfile.exists():
        print(f"\nno contacts at {cfile}")
        avail = sorted(q.name[:-14] for q in gdir.glob(f"{sid}__*__contacts.npy"))
        if avail:
            print("this shape does have grasps for:")
            for a in avail[:6]:
                print("   ", a)
            print("re-run with --stem <one of those>")
        else:
            print("run make_grasps.py first, or pass --grasps")
        return 0

    C = np.load(cfile)                      # (n, 2, 3)
    Pg = np.load(pfile)                     # (n_pts, 3), contacts' own frame
    if C.size == 0:
        print(f"\n{cfile.name} is empty: the selector found no valid grasp here.")
        print("That is a real outcome, not an error. Pick a --stem that has one.")
        return 0

    # draw in the contacts' frame so the two agree, and orient it the same way
    Pg = Pg - Pg.mean(axis=0)
    sc = np.max(np.sqrt((Pg ** 2).sum(axis=1)))
    Pg, C = Pg / sc, (C - np.load(pfile).mean(axis=0)) / sc
    Pg, C = Pg[:, order], C[:, :, order]
    Fg = F if len(F) == len(Pg) else np.zeros(len(Pg), bool)

    # stage 4: every candidate the selector kept
    fig, ax = new_ax(plt)
    ax.scatter(Pg[:, 0], Pg[:, 1], Pg[:, 2], c=GREY, s=3.5, linewidths=0,
               depthshade=False)
    for a, b in C:
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                color=BLUE, lw=1.1, alpha=0.55, solid_capstyle="round")
    frame(ax, Pg)
    save(fig, out / "stage4.png"); plt.close(fig)

    # stage 5: the top-ranked grasp against the forbidden region
    a, b = C[0]
    Fpts = Pg[Fg]
    dmin = (min(np.linalg.norm(Fpts - a, axis=1).min(),
                np.linalg.norm(Fpts - b, axis=1).min())
            if len(Fpts) else float("nan"))
    fig, ax = new_ax(plt)
    ax.scatter(Pg[:, 0], Pg[:, 1], Pg[:, 2], c=np.where(Fg, RED, GREY),
               s=4, linewidths=0, depthshade=False)
    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
            color=BLUE, lw=2.6, solid_capstyle="round")
    ax.scatter([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
               c=BLUE, s=42, depthshade=False)
    frame(ax, Pg)
    save(fig, out / "stage5.png"); plt.close(fig)
    print(f"\nstage 5 top grasp sits {dmin:.3f} cloud units from the forbidden region")
    print("(multiply by the object's assumed length to read it in metres)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
