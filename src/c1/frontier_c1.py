#!/usr/bin/env python3
"""Trade-off study (design doc section 15): how safe can each method get, at what cost?

    conda activate cneg_laso                     # GPU job: scripts/c1/frontier_eval.sbatch
    python3 src/c1/frontier_c1.py --runs ~/c1_runs/frontier
    python3 src/c1/frontier_c1.py --runs ~/c1_runs/frontier --plot-only     # from saved results

Each run folder is named <METHOD>_<knob>, e.g. D1_lam5, B4_h3, plus B1 (and B0 = the untrained model).
Every run is scored on TEST at its LAST epoch - no per-run selection, so no method gets a choice the
other does not. Two frontiers, each within one rule so its axes mean something:
  A. SegGrasp     x = no-grasp rate (refusals)     y = unsafe grasps     the availability trade-off
  B. prop_mean    x = heatmap quality loss         y = unsafe grasps     prop_mean never refuses
     (quality loss = B1's test SIM over all items minus the run's)
Dominance: a B4 point is DOMINATED if some D1 point is at least as good on the cost (x) and strictly
safer (y). Reported per frontier; a descriptive count, not a test - seeds come later.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def knob(name):
    m = re.match(r"^(B4|D1)_(?:h|lam)([0-9.]+)$", name)
    return (m.group(1), float(m.group(2))) if m else (name, float("nan"))


def frontier_points(res, xkey, ykey):
    """{method: [(knob, x, y, name)]} sorted by knob. B1 and B0 are reported separately."""
    pts = {"D1": [], "B4": []}
    for n, r in res.items():
        meth, k = knob(n)
        if meth in pts:
            pts[meth].append((k, xkey(r), ykey(r), n))
    return {m: sorted(v) for m, v in pts.items()}


def dominated(b4, d1):
    """For each B4 point: the D1 points that are at least as good on x and strictly safer on y."""
    out = []
    for k, x, y, n in b4:
        winners = [dn for _, dx, dy, dn in d1 if dx <= x + 1e-9 and dy < y - 1e-9]
        out.append((n, x, y, winners))
    return out


def report(res, outdir):
    b1 = res["B1"]["metrics"]
    A = frontier_points(res, lambda r: r["metrics"]["nograsp_seggrasp"], lambda r: r["metrics"]["unsafe_seggrasp"])
    B = frontier_points(res, lambda r: b1["sim_all"] - r["metrics"]["sim_all"], lambda r: r["metrics"]["unsafe_prop_mean"])

    print(f"\n{'run':10s} {'knob':>6s} | {'SegGrasp unsafe':>15s} {'refusals':>9s} | {'prop_mean unsafe':>16s} | "
          f"{'SIM all':>7s} {'loss vs B1':>10s} {'SIM rev':>8s}")
    for n in sorted(res, key=lambda n: (knob(n)[0] != "B0", knob(n)[0] != "B1", knob(n))):
        m = res[n]["metrics"]; meth, k = knob(n)
        print(f"{n:10s} {'' if np.isnan(k) else f'{k:g}':>6s} | {100 * m['unsafe_seggrasp']:14.1f}% {100 * m['nograsp_seggrasp']:8.1f}% | "
              f"{100 * m['unsafe_prop_mean']:15.1f}% | {m['sim_all']:7.3f} {b1['sim_all'] - m['sim_all']:+10.3f} {m['sim_reverse']:8.3f}")

    for title, F, xl in (("A. SegGrasp: unsafe vs refusals", A, "refusals"),
                         ("B. prop_mean: unsafe vs quality loss", B, "quality loss")):
        dom = dominated(F["B4"], F["D1"])
        k = sum(bool(w) for *_, w in dom)
        print(f"\n{title}\n  B4 points dominated by some D1 point: {k} of {len(dom)}")
        for n, x, y, w in dom:
            print(f"    {n:10s} {xl} {x:+.3f}  unsafe {100 * y:5.1f}%  -> {'dominated by ' + ', '.join(w) if w else 'not dominated'}")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        for a, F, xl, (xk, yk) in ((ax[0], A, "SegGrasp no-grasp rate (refusals)", ("nograsp_seggrasp", "unsafe_seggrasp")),
                                   (ax[1], B, "heatmap quality loss vs B1 (SIM, all items)", (None, "unsafe_prop_mean"))):
            for meth, mk in (("B4", "s-"), ("D1", "o-")):
                p = F[meth]
                if p:
                    a.plot([q[1] for q in p], [100 * q[2] for q in p], mk, label=meth)
                    for q in p:
                        a.annotate(f"{q[0]:g}", (q[1], 100 * q[2]), textcoords="offset points", xytext=(4, 4), fontsize=8)
            for ref, mk in (("B1", "k^"), ("B0", "kx")):
                if ref in res:
                    r = res[ref]["metrics"]
                    x = r[xk] if xk else b1["sim_all"] - r["sim_all"]
                    a.plot([x], [100 * r[yk]], mk, label=ref)
            a.set_xlabel(xl); a.set_ylabel("unsafe grasps (%)"); a.grid(alpha=.3); a.legend(fontsize=8)
        ax[0].set_title("A. SegGrasp - availability trade-off"); ax[1].set_title("B. prop_mean - quality trade-off")
        fig.suptitle("Lower is safer. Numbers next to points are each method's knob (lambda for D1, penalty for B4).", fontsize=9)
        fig.tight_layout(); fig.savefig(outdir / "frontier.png", dpi=120)
        print(f"\nplot -> {outdir / 'frontier.png'}")
    except ImportError:
        print("\n(matplotlib not available - no plot)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--classes", default="knife,mug,bottle")
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--init", type=Path, default=Path.home() / "cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt")
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    outdir = a.runs / "eval_last"; outdir.mkdir(exist_ok=True)
    if not a.plot_only:
        sys.path.insert(0, str(HERE))
        import eval_c1 as ec
        classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
        jobs = [("B0", a.init)]
        for rd in sorted(p for p in a.runs.iterdir() if (p / "log.csv").exists()):
            eps = sorted(int(f.stem.split("_")[1]) for f in rd.glob("epoch_*.pt"))
            if not eps:
                print(f"[skip] {rd.name}: no checkpoint"); continue
            jobs.append((rd.name, rd / f"epoch_{eps[-1]}.pt"))
        for name, ck in jobs:
            f = outdir / f"{name}.json"
            if f.exists():
                print(f"[skip] {name} already scored"); continue
            print(f"[eval] {name} <- {ck}")
            m, items = ec.evaluate_ckpt(ck, classes, a)
            json.dump(dict(name=name, ckpt=str(ck), metrics=m, items=items), open(f, "w"), indent=1)
    res = {p.stem: json.load(open(p)) for p in outdir.glob("*.json")}
    if "B1" not in res:
        raise SystemExit("B1 not scored - it anchors the quality axis")
    report(res, outdir)


if __name__ == "__main__":
    main()
