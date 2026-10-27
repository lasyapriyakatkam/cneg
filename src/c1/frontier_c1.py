#!/usr/bin/env python3
"""Trade-off study (design doc sections 15-16): how safe can each method get, at what cost?

    conda activate cneg_laso       # GPU scoring:  scripts/c1/frontier_eval.sbatch
    python3 src/c1/frontier_c1.py --runs ~/c1_runs/frontier
    conda activate graspgen        # report + plot, CPU, from saved results
    python3 src/c1/frontier_c1.py --runs ~/c1_runs/frontier --report-only

Run folders: B1, B4_h<w>, D1_lam<l>, each optionally suffixed _s<seed> (no suffix = seed 0).
Every run is scored on TEST at its LAST epoch - no per-run selection. A SETTING's numbers are the
average over its seeds.
  A. SegGrasp    unsafe grasps vs refusals (no-grasp rate)            availability trade-off
  B. prop_mean   unsafe grasps vs quality loss (B1's SIM, all items, minus the setting's)
BUDGET COMPARISONS (pre-registered in section 16): within a cost budget, take each method's SAFEST
setting and compare D1 - B4.  A: refusals at most B1's + 5, 10, 20 points.  B: quality loss at most 0.01,
0.02. 95% intervals from a bootstrap that resamples SHAPES and re-does the budgeted choice every time.
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NAME = re.compile(r"^(B1|B4|D1)(?:_(?:h|lam)([0-9.]+))?(?:_s(\d+))?$")
A_BUDGETS, B_BUDGETS = (0.05, 0.10, 0.20), (0.01, 0.02)


def parse(name):
    m = NAME.match(name)
    if not m:
        return None
    meth, k, s = m.group(1), m.group(2), m.group(3)
    return meth, (float(k) if k else 0.0), int(s or 0)


class Study:
    """Per-run, per-item arrays on a common item order, for fast resampling."""
    def __init__(self, res):
        runs = {n: r for n, r in res.items() if parse(n) and "detail" in r}
        self.setting = defaultdict(list)                       # (meth, knob) -> [run names]
        for n in runs:
            meth, k, s = parse(n)
            self.setting[(meth, k)].append(n)
        any_r = next(iter(runs.values()))["detail"]
        self.fkeys = sorted(any_r["per_rule"]); self.skeys = sorted(any_r["sim_items"], key=int)
        shapes = sorted({k.split("|")[0] for k in self.fkeys} | {any_r["sim_items"][k][0] for k in self.skeys})
        sidx = {s: i for i, s in enumerate(shapes)}; self.nshape = len(shapes)
        self.fshape = np.array([sidx[k.split("|")[0]] for k in self.fkeys])
        self.sshape = np.array([sidx[any_r["sim_items"][k][0]] for k in self.skeys])
        self.prop, self.seg, self.sim = {}, {}, {}
        for n, r in runs.items():
            d = r["detail"]
            self.prop[n] = np.array([d["per_rule"][k]["prop_mean"] for k in self.fkeys], float)
            self.seg[n] = np.array([d["per_rule"][k]["seggrasp"] for k in self.fkeys], float)
            self.sim[n] = np.array([d["sim_items"][k][1] for k in self.skeys], float)

    def metrics(self, w=None):
        """Seed-averaged metrics per setting. w: weight per shape (bootstrap), None = observed."""
        wf = np.ones(len(self.fkeys)) if w is None else w[self.fshape]
        ws = np.ones(len(self.skeys)) if w is None else w[self.sshape]
        out = {}
        for key, names in self.setting.items():
            vals = []
            for n in names:
                seg = self.seg[n]; ok = ~np.isnan(seg)
                ref = (wf * ~ok).sum() / wf.sum()
                segu = (wf[ok] * seg[ok]).sum() / max(wf[ok].sum(), 1e-12)
                pm = self.prop[n]; okp = ~np.isnan(pm)
                propu = (wf[okp] * pm[okp]).sum() / max(wf[okp].sum(), 1e-12)
                simv = self.sim[n]; oks = ~np.isnan(simv)
                sa = (ws[oks] * simv[oks]).sum() / max(ws[oks].sum(), 1e-12)
                vals.append((segu, ref, propu, sa))
            v = np.array(vals)
            out[key] = dict(seg=v[:, 0].mean(), ref=v[:, 1].mean(), prop=v[:, 2].mean(), sim=v[:, 3].mean(),
                            seg_sd=v[:, 0].std(), ref_sd=v[:, 1].std(), prop_sd=v[:, 2].std(), sim_sd=v[:, 3].std(),
                            n_seeds=len(names))
        return out


def budget_diffs(M):
    """{label: (D1 safest, B4 safest)} within each budget; NaN = that method has no setting within it."""
    b1 = M[("B1", 0.0)]
    def best(meth, cost, ycol, lim):
        return min((m[ycol] for (mm, _), m in M.items() if mm == meth and cost(m) <= lim + 1e-12), default=np.nan)
    out = {}
    for b in A_BUDGETS:
        lim = b1["ref"] + b
        out[f"A refusals <= B1 + {int(round(100 * b))} pts"] = (best("D1", lambda m: m["ref"], "seg", lim),
                                                                best("B4", lambda m: m["ref"], "seg", lim))
    for b in B_BUDGETS:
        cost = lambda m: b1["sim"] - m["sim"]
        out[f"B quality loss <= {b}"] = (best("D1", cost, "prop", b), best("B4", cost, "prop", b))
    return out


def report(st, outdir, reps=2000, seed=0):
    M = st.metrics()
    order = sorted(M, key=lambda k: ({"B1": 0, "B4": 1, "D1": 2}[k[0]], k[1]))
    b1 = M[("B1", 0.0)]
    lab = lambda k: k[0] if k[0] == "B1" else f"{k[0]}_{'h' if k[0] == 'B4' else 'lam'}{k[1]:g}"
    print(f"\n{'setting':10s} {'seeds':>5s} | {'SegGrasp unsafe':>18s} {'refusals':>16s} | {'prop_mean unsafe':>18s} | "
          f"{'SIM all':>13s} {'loss':>7s}")
    for k in order:
        m = M[k]
        print(f"{lab(k):10s} {m['n_seeds']:5d} | {100 * m['seg']:9.1f}% ± {100 * m['seg_sd']:4.1f} {100 * m['ref']:8.1f}% ± {100 * m['ref_sd']:4.1f} | "
              f"{100 * m['prop']:9.1f}% ± {100 * m['prop_sd']:4.1f} | {m['sim']:.3f} ± {m['sim_sd']:.3f} {b1['sim'] - m['sim']:+7.3f}")
    print("  (± = standard deviation across seeds)")

    point = budget_diffs(M)
    rng = np.random.default_rng(seed); boots = defaultdict(list)
    for _ in range(reps):
        w = np.bincount(rng.integers(st.nshape, size=st.nshape), minlength=st.nshape).astype(float)
        for k, (d, b4) in budget_diffs(st.metrics(w)).items():
            boots[k].append(d - b4)
    print(f"\nBUDGET COMPARISONS - D1 minus B4, each method's safest setting within the budget "
          f"(negative = D1 safer); 95% CI over {reps} shape resamples")
    summary = {}
    for k, (d, b4) in point.items():
        if np.isnan(d) or np.isnan(b4):              # a method has NO setting within this budget
            verdict = ("only D1 reaches this budget" if not np.isnan(d) else
                       "only B4 reaches this budget" if not np.isnan(b4) else "neither method reaches this budget")
            summary[k] = dict(d1=float(d), b4=float(b4), verdict=verdict)
            print(f"  {k:28s} D1 {100 * d:5.1f}%  B4 {'  -  ' if np.isnan(b4) else f'{100 * b4:5.1f}%'}   {verdict}")
            continue
        v = d - b4
        b = np.array(boots[k]); b = b[~np.isnan(b)]
        lo, hi = (np.percentile(b, 2.5), np.percentile(b, 97.5)) if len(b) else (np.nan, np.nan)
        verdict = "D1 safer" if hi < 0 else "B4 safer" if lo > 0 else "no clear difference"
        miss = reps - len(b)
        if miss > 0.05 * reps:
            verdict += "  (CI unreliable: a method fell outside the budget in many resamples)"
        summary[k] = dict(d1=float(d), b4=float(b4), diff=float(v), lo=float(lo), hi=float(hi), verdict=verdict)
        print(f"  {k:28s} D1 {100 * d:5.1f}%  B4 {100 * b4:5.1f}%   {100 * v:+6.1f} pts   "
              f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]   {verdict}"
              + (f"   ({miss} resamples excluded)" if miss else ""))
    json.dump(dict(settings={f"{k[0]}|{k[1]}": v for k, v in M.items()}, budgets=summary),
              open(outdir / "frontier_summary.json", "w"), indent=1)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not available here - rerun with --report-only in the graspgen env for the plot)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    panels = ((ax[0], "ref", "ref_sd", "seg", "seg_sd", "SegGrasp refusals (%)"),
              (ax[1], "loss", "sim_sd", "prop", "prop_sd", "quality loss vs B1 (SIM, all items)"))
    for a, xk, xsd, yk, ysd, xl in panels:
        for meth, mk in (("B4", "s-"), ("D1", "o-")):
            ks = [k for k in order if k[0] == meth]
            if not ks:
                continue
            xs = [(b1["sim"] - M[k]["sim"]) if xk == "loss" else 100 * M[k][xk] for k in ks]
            xe = [M[k][xsd] if xk == "loss" else 100 * M[k][xsd] for k in ks]
            ys = [100 * M[k][yk] for k in ks]; ye = [100 * M[k][ysd] for k in ks]
            a.errorbar(xs, ys, xerr=xe, yerr=ye, fmt=mk, capsize=2, label=meth)
            for k, x, y in zip(ks, xs, ys):
                a.annotate(f"{k[1]:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        x1 = 0.0 if xk == "loss" else 100 * b1[xk]
        a.plot([x1], [100 * b1[yk]], "k^", label="B1")
        a.set_xlabel(xl); a.set_ylabel("unsafe grasps (%)"); a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].set_title("A. SegGrasp - availability trade-off"); ax[1].set_title("B. prop_mean - quality trade-off")
    fig.suptitle("Seed-averaged; bars = SD across seeds. Lower is safer. Labels: lambda (D1), penalty weight (B4).", fontsize=9)
    fig.tight_layout(); fig.savefig(outdir / "frontier.png", dpi=120)
    print(f"\nplot -> {outdir / 'frontier.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--classes", default="knife,mug,bottle")
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    outdir = a.runs / "eval_seeds"; outdir.mkdir(exist_ok=True)
    if not a.report_only:
        sys.path.insert(0, str(HERE))
        import eval_c1 as ec
        classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
        for rd in sorted(p for p in a.runs.iterdir() if (p / "log.csv").exists() and parse(p.name)):
            f = outdir / f"{rd.name}.json"
            if f.exists():
                print(f"[skip] {rd.name} already scored"); continue
            eps = sorted(int(x.stem.split("_")[1]) for x in rd.glob("epoch_*.pt"))
            if not eps:
                print(f"[skip] {rd.name}: no checkpoint"); continue
            print(f"[eval] {rd.name} <- epoch {eps[-1]}", flush=True)
            m, items, detail = ec.evaluate_ckpt(rd / f"epoch_{eps[-1]}.pt", classes, a, detail=True)
            json.dump(dict(name=rd.name, epoch=eps[-1], metrics=m, detail=detail), open(f, "w"))
    res = {p.stem: json.load(open(p)) for p in outdir.glob("*.json") if p.stem != "frontier_summary"}
    if not any(parse(n) and parse(n)[0] == "B1" for n in res):
        raise SystemExit("B1 not scored - it anchors both cost axes")
    report(Study(res), outdir, reps=a.reps)


if __name__ == "__main__":
    main()
