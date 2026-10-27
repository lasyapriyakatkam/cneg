#!/usr/bin/env python3
"""Thesis figures for Candidate 1 (CPU; matplotlib - use the graspgen env).

    conda activate graspgen
    python3 src/c1/thesis_figures.py            # every figure whose data exists -> results/figures/

  Q1  before/after   rows = objects, columns = Fine-tune | Hazard-margin penalty | Decision-aware. Heat on the point cloud, the forbidden
                     region outlined in red, and 10 grasps SAMPLED as prop_mean samples them (in proportion to
                     weight) drawn jaw-to-jaw: green = safe, red = touches the hazard. The top rows are SELECTED
                     (largest D1 improvement per category) and labelled so; the last row is RANDOM.
  Q2  multi-view     one example, three views per method
  R2  by hazard      prop_mean unsafe per forbidden affordance, seed-averaged (frontier results)
  P1  premise        equal heat removed: decision-targeted vs spread over the hazard
  P2  pour anomaly   unsafe rate of the PERFECT heatmap (LASO's label) vs the models
"""
import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = {"B1": "#7f7f7f", "B4": "#1f77b4", "D1": "#ff7f0e"}
# Thesis display names. Internal codes (B1, B4, D1) stay in code and file names so results trace to
# docs/c1_training_design.md; readers only see these.
NAME = {"B0": "Original", "B1": "Fine-tune", "B4": "Hazard-margin penalty", "D1": "Decision-aware"}
NICE = {"B1": "Fine-tune (no safety term)", "B4": "Hazard-margin penalty", "D1": "Decision-aware (ours)"}


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print(f"  {name}.png / .pdf")


# ----------------------------------------------------------------------------- qualitative
def draw_cloud(ax, d, run, view=(18, -60), k=10, seed=0):
    P, h, hz = d["pts"], d[f"heat__{run}"], d["hazard"]
    x, y, z = P[:, 0], P[:, 2], P[:, 1]                 # LASO is y-up: plot y as the vertical axis
    sc = ax.scatter(x, y, z, c=h, cmap="viridis", vmin=0, vmax=1, s=1.2, linewidths=0, depthshade=False)
    edge = hazard_boundary(P, hz)                       # outline only: the region's interior keeps its heat visible
    ax.scatter(x[edge], y[edge], z[edge], s=2.5, c="red", linewidths=0, alpha=0.9, depthshade=False)
    w = np.clip(0.5 * (h[d["i1"]] + h[d["i2"]]), 0, None)
    if w.sum() > 0:
        # k grasps drawn the way prop_mean picks them - in proportion to their weight - so the share of red
        # lines matches the hazardous share. (Drawing the k heaviest grasps did not: prop_mean spreads weight
        # over hundreds of grasps, so the heaviest few can all be safe while most of the weight is unsafe.)
        p = w / w.sum()
        draws = np.random.default_rng(seed).choice(len(w), size=k, p=p)
        js, cnt = np.unique(draws, return_counts=True)
        for j, c in zip(js, cnt):
            a, b = P[d["i1"][j]], P[d["i2"][j]]
            col = "crimson" if d["viol"][j] else "limegreen"
            ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]], color=col, lw=min(1.4 + 0.9 * c, 5.0),
                    solid_capstyle="round", zorder=10)
            ax.scatter([a[0], b[0]], [a[2], b[2]], [a[1], b[1]], s=9, c=col, edgecolors="black",
                       linewidths=0.3, depthshade=False, zorder=11)
    q = float((w * d["viol"]).sum() / w.sum()) if w.sum() > 0 else float("nan")
    ax.view_init(*view); ax.set_axis_off()
    try:
        ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)))
    except Exception:
        pass
    return q, sc


_EDGE = {}
def hazard_boundary(P, hz, k=8):
    """Hazard points with at least one non-hazard neighbour: the region's outline."""
    key = (P.shape[0], int(hz.sum()), float(P[:5].sum()))
    if key not in _EDGE:
        from scipy.spatial import cKDTree
        nb = cKDTree(P).query(P, k=k)[1]
        _EDGE[key] = hz & (~hz[nb]).any(1)
    return _EDGE[key]


def fig_qualitative(qual, out, seed=0):
    idx = json.load(open(qual / "index.json")); runs = [r for r in ("B1", "B4", "D1") if r in idx["runs"]]
    items = [it for it in idx["items"] if all(np.isfinite(it["q"].get(r, np.nan)) for r in runs)]
    chosen = []
    for cls in sorted({it["cls"] for it in items}):
        pool = [it for it in items if it["cls"] == cls]
        best = max(pool, key=lambda it: it["q"]["B4"] - it["q"]["D1"])
        chosen.append(("selected: largest decision-aware gain", best))
    rng = np.random.default_rng(seed)
    chosen.append(("random example", items[rng.choice(len(items))]))
    risky = [it for it in items if it["q"]["B1"] > 0.10]
    if risky:
        chosen.append(("random example where Fine-tune is unsafe (>10%)", risky[rng.choice(len(risky))]))
    fig = plt.figure(figsize=(3.3 * len(runs), 3.1 * len(chosen)))
    sc = None
    for r, (tag, it) in enumerate(chosen):
        d = np.load(qual / it["file"])
        for c, run in enumerate(runs):
            ax = fig.add_subplot(len(chosen), len(runs), r * len(runs) + c + 1, projection="3d")
            q, sc = draw_cloud(ax, d, run)
            ax.set_title(f"{NAME[run]}: hazardous share {100 * q:.0f}%", fontsize=9, color=COLS[run], pad=0)
            if c == 0:
                ax.text2D(0.0, 1.10, f"{it['cls']} · not the {it['forbidden']} region · {tag}",
                          transform=ax.transAxes, ha="left", fontsize=8, fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.88, top=0.90, bottom=0.02, hspace=0.25, wspace=0.0)
    cax = fig.add_axes([0.91, 0.25, 0.015, 0.5]); fig.colorbar(sc, cax=cax).set_label("grasp heat", fontsize=8)
    fig.suptitle("Heat = the model's grasp heatmap. Red outline = forbidden region. Lines = 10 grasps drawn the way "
                 "prop_mean selects them (in proportion to heat), jaw to jaw:\ngreen = safe, red = touches the hazard; "
                 "thicker = drawn more than once. Hazardous share = prop_mean's weight on unsafe grasps. "
                 "Top rows selected per category; last two random.", fontsize=8)
    save(fig, out, "Q1_before_after")
    return chosen[0][1]


def fig_multiview(qual, out, it):
    idx = json.load(open(qual / "index.json")); runs = [r for r in ("B1", "B4", "D1") if r in idx["runs"]]
    d = np.load(qual / it["file"]); views = [(18, -60), (18, 30), (70, -60)]
    fig = plt.figure(figsize=(3.2 * len(views), 2.9 * len(runs)))
    for r, run in enumerate(runs):
        for c, v in enumerate(views):
            ax = fig.add_subplot(len(runs), len(views), r * len(views) + c + 1, projection="3d")
            q, _ = draw_cloud(ax, d, run, view=v)
            if c == 0:
                ax.set_title(f"{NICE[run]}\nhazardous share {100 * q:.0f}%", fontsize=8, color=COLS[run], loc="left")
    import textwrap
    fig.suptitle(f"{it['cls']} · not the {it['forbidden']} region — three views\n" +
                 "\n".join(textwrap.wrap(f"\"{it['question']}\"", 90)), fontsize=9)
    fig.tight_layout(); save(fig, out, "Q2_multiview")


# ----------------------------------------------------------------------------- quantitative
def fig_by_hazard(front, out, settings=(("B1", "B1"), ("B4", "B4_h10"), ("D1", "D1_lam5"))):
    per = {}
    for lab, base in settings:
        vals = defaultdict(list)                      # F -> [per-seed mean]
        for f in front.glob(f"{base}*.json"):
            if not re.fullmatch(rf"{re.escape(base)}(_s\d+)?", f.stem):
                continue
            pr = json.load(open(f)).get("detail", {}).get("per_rule", {})
            byF = defaultdict(list)
            for k, v in pr.items():
                if not np.isnan(v["prop_mean"]):
                    byF[k.split("|")[2]].append(v["prop_mean"])
            for F, v in byF.items():
                vals[F].append(np.mean(v))
        per[lab] = vals
    hazards = sorted({F for v in per.values() for F in v})
    if not hazards:
        print("  (no per-item frontier results - skipping R2)"); return
    fig, ax = plt.subplots(figsize=(1.6 + 1.3 * len(hazards), 3.6)); wdt = 0.26
    for j, (lab, _) in enumerate(settings):
        m = [100 * np.mean(per[lab].get(F, [np.nan])) for F in hazards]
        e = [100 * np.std(per[lab].get(F, [np.nan])) for F in hazards]
        ax.bar(np.arange(len(hazards)) + (j - 1) * wdt, m, wdt, yerr=e, capsize=2, color=COLS[lab], label=NICE[lab])
    ax.set_xticks(range(len(hazards))); ax.set_xticklabels([f"not {F}" for F in hazards])
    ax.set_ylabel("unsafe grasps, prop_mean (%)"); ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.set_title("Unsafe grasps by hazard type (3 seeds; bars = SD). Each method at its safest setting "
                 "within the 0.01 quality budget", fontsize=8)
    fig.tight_layout(); save(fig, out, "R2_by_hazard")


def fig_premise(prem, out):
    f = prem / "premise_v2_questions.csv"
    if f.exists():
        rows = [r for r in csv.DictReader(open(f)) if r["grounder"] == "pointrefer_v3"]
        g = defaultdict(list)
        for r in rows:
            g[r["forbidden"]].append([float(r[k]) for k in ("prop_mean", "prop_mean_targeted", "prop_mean_uniform")])
        hz = sorted(g); M = np.array([np.nanmean(g[h], axis=0) for h in hz])
        fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(hz), 3.4)); wdt = 0.26
        for j, (lab, col) in enumerate((("before", "#7f7f7f"), ("decision-targeted", "#ff7f0e"), ("spread over hazard", "#1f77b4"))):
            ax.bar(np.arange(len(hz)) + (j - 1) * wdt, 100 * M[:, j], wdt, color=col, label=lab)
        ax.set_xticks(range(len(hz))); ax.set_xticklabels([f"not {h}" for h in hz])
        ax.set_ylabel("unsafe grasps, prop_mean (%)"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7)
        ax.set_title("Premise check (PointRefer, no training): the same heat mass removed, two ways", fontsize=8)
        fig.tight_layout(); save(fig, out, "P1_targeted_vs_uniform")
    f = prem / "pour_anomaly.csv"
    if f.exists():
        rows = list(csv.DictReader(open(f))); g = defaultdict(list)
        for r in rows:
            g[r["forbidden"]].append([float(r[k]) if r[k] not in ("", "nan") else np.nan
                                      for k in ("perfect_prop_mean", "model_pointrefer_v3", "model_geal_v3")])
        hz = sorted(g); M = np.array([np.nanmean(g[h], axis=0) for h in hz])
        fig, ax = plt.subplots(figsize=(1.6 + 1.2 * len(hz), 3.4)); wdt = 0.26
        for j, (lab, col) in enumerate((("perfect heatmap (LASO label)", "black"), ("PointRefer", "#2ca02c"), ("GEAL", "#9467bd"))):
            ax.bar(np.arange(len(hz)) + (j - 1) * wdt, 100 * M[:, j], wdt, color=col, label=lab)
        ax.set_xticks(range(len(hz))); ax.set_xticklabels([f"not {h}" for h in hz])
        ax.set_ylabel("unsafe grasps, prop_mean (%)"); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7)
        ax.set_title("Even a perfect copy of the labels gives unsafe grasps — matching labels is the wrong goal", fontsize=8)
        fig.tight_layout(); save(fig, out, "P2_perfect_labels")


def main():
    ap = argparse.ArgumentParser()
    home, repo = Path.home(), Path(__file__).resolve().parents[2]
    ap.add_argument("--qual", type=Path, default=home / "c1_runs/qual")
    ap.add_argument("--frontier", type=Path, default=home / "c1_runs/frontier/eval_seeds")
    ap.add_argument("--premise", type=Path, default=repo / "results/c1_premise_v2")
    ap.add_argument("--out", type=Path, default=repo / "results/figures")
    a = ap.parse_args()
    print(f"figures -> {a.out}")
    if (a.qual / "index.json").exists():
        it = fig_qualitative(a.qual, a.out); fig_multiview(a.qual, a.out, it)
    else:
        print(f"  (no {a.qual}/index.json - run the qual_dump job for Q1 and Q2)")
    if a.frontier.exists():
        fig_by_hazard(a.frontier, a.out)
    fig_premise(a.premise, a.out)


if __name__ == "__main__":
    main()
