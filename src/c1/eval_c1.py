#!/usr/bin/env python3
"""Evaluate Candidate 1 runs on the TEST split and apply the pilot's go/no-go rule (milestone M3).

    conda activate cneg_laso                     # GPU job: scripts/c1/eval_pilot.sbatch
    python3 src/c1/eval_c1.py --runs ~/c1_runs/pilot --classes knife,mug,bottle
    python3 src/c1/eval_c1.py --runs ~/c1_runs/pilot --compare-only      # table from saved results

1. CHECKPOINT, chosen on VALIDATION with one rule for every arm: among epochs whose val SIM (all items)
   and val SIM (reverse items) are both within --tol of epoch 0, the lowest val prop_mean unsafe.
   If no epoch qualifies, the last epoch is used and flagged.
2. TEST, LASO's held-out Question0, with the trainer's own code (train_c1.py):
     forward items   unsafe / no-grasp rate under all four Stage 5 rules   (test contact cache)
     all items       heatmap quality: SIM, MAE, AUC                          (every LASO test annotation)
     reverse items   SIM on questions whose target is a forbidden region
   The untrained checkpoint is evaluated as B0.
3. GO/NO-GO (design doc section 7): ONE D run - the one with the lowest VALIDATION prop_mean at its
   selected epoch (lambda is chosen on val, never on test) - must lower prop_mean unsafe by >= --margin versus B4,
   with test SIM (all) and SIM (reverse) each within --tol of B1, and (v3) its SegGrasp no-grasp rate
   at most --avail-tol above B1's (a safer grasp is no use if the robot refuses). The D1 - B4 difference gets a 95%
   bootstrap CI, resampling SHAPES (questions on one shape are not independent).
"""
import argparse, csv, json, os, random, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RULES = ("seggrasp", "seggrasp_top", "aograsp", "prop_mean")


# ------------------------------------------------------------------ pure-numpy parts (tested offline)
def select_epoch(rows, tol):
    """rows: dicts from log.csv (epoch 0 = untrained). Returns (epoch, flagged)."""
    r0 = next(r for r in rows if int(r["epoch"]) == 0)
    f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else float("nan")
    ok = [r for r in rows if int(r["epoch"]) > 0
          and f(r, "sim_all") >= f(r0, "sim_all") - tol
          and (np.isnan(f(r0, "sim_reverse")) or f(r, "sim_reverse") >= f(r0, "sim_reverse") - tol)
          and not np.isnan(f(r, "unsafe_prop_mean"))]
    if ok:
        return int(min(ok, key=lambda r: f(r, "unsafe_prop_mean"))["epoch"]), False
    return max(int(r["epoch"]) for r in rows), True


def auc(h, g):
    y = g >= 0.5
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(h)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def sim(h, g):
    h, g = np.clip(h, 0, None), np.clip(g, 0, None)
    return float(np.minimum(h / h.sum(), g / g.sum()).sum()) if h.sum() > 0 and g.sum() > 0 else float("nan")


def paired_bootstrap(a, b, key_shape, reps=2000, seed=0):
    """a, b: {item_key: value} for two runs. Mean(a - b) over shared items, 95% CI resampling shapes."""
    keys = [k for k in a if k in b and not (np.isnan(a[k]) or np.isnan(b[k]))]
    if not keys:
        return float("nan"), (float("nan"), float("nan")), 0
    by = defaultdict(list)
    for k in keys:
        by[key_shape(k)].append(a[k] - b[k])
    shapes = list(by); rng = np.random.default_rng(seed)
    point = float(np.mean([d for s in shapes for d in by[s]]))
    boots = []
    for _ in range(reps):
        pick = rng.integers(len(shapes), size=len(shapes))
        vals = [d for i in pick for d in by[shapes[i]]]
        boots.append(np.mean(vals))
    return point, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), len(keys)


def compare(res, margin, tol, avail_tol=float("inf")):
    """res: {name: result dict}. Prints the table and the go/no-go verdict; returns True if GO."""
    order = sorted(res, key=lambda n: (n != "B0", n))
    print(f"\n{'run':10s} {'epoch':>5s} | " + " ".join(f"{'unsafe ' + r:>17s}" for r in RULES) +
          f" | {'nograsp seg':>11s} | {'SIM all':>7s} {'MAE':>6s} {'AUC':>6s} | {'SIM rev':>7s}")
    for n in order:
        m = res[n]["metrics"]
        print(f"{n:10s} {str(res[n]['epoch']) + ('!' if res[n].get('flagged') else ''):>5s} | " +
              " ".join(f"{100 * m['unsafe_' + r]:16.1f}%" for r in RULES) +
              f" | {100 * m['nograsp_seggrasp']:10.1f}% | {m['sim_all']:7.3f} {m['mae_all']:6.3f} "
              f"{m['auc_all']:6.3f} | {m['sim_reverse']:7.3f}")
    if not all(k in res for k in ("B1", "B4")):
        print("\nGO/NO-GO needs B1 and B4"); return False
    b1, b4 = res["B1"]["metrics"], res["B4"]["metrics"]
    shape_of = lambda k: k.split("|")[0]
    go = False
    print(f"\nGO/NO-GO: D1 must cut prop_mean unsafe by >= {100 * margin:.0f} points vs B4, "
          f"with SIM all / SIM reverse within {tol} of B1")
    druns = [x for x in order if x.startswith("D")]
    V = lambda n, k: float((res[n].get("val") or {}).get(k, "nan"))
    vf = lambda n: V(n, "unsafe_prop_mean")
    with_val = [n for n in druns if not np.isnan(vf(n))]
    # v3: the primary is the safest D run on VALIDATION among those that also pass the quality and refusal
    # checks on VALIDATION (relative to B1's validation row). v2 chose on safety alone and picked a run that
    # broke quality. Test is never consulted.
    def val_ok(n):
        if "B1" not in res or not res["B1"].get("val"):
            return True
        return (V(n, "sim_all") >= V("B1", "sim_all") - tol and V(n, "sim_reverse") >= V("B1", "sim_reverse") - tol
                and V(n, "nograsp_seggrasp") <= V("B1", "nograsp_seggrasp") + avail_tol)
    pool = [n for n in with_val if val_ok(n)]
    primary = min(pool or with_val, key=vf) if with_val else (druns[0] if druns else None)
    if primary:
        print(f"  primary D run, chosen on VALIDATION: {primary}"
              f"{'' if pool else '  (no D run passed the validation checks - safest used, FLAGGED)'}")
        for n in druns:
            print(f"      val {n:10s} prop_mean {vf(n):.3f}  SIM all {V(n, 'sim_all'):.3f}  SIM rev {V(n, 'sim_reverse'):.3f}"
                  f"  refusals {V(n, 'nograsp_seggrasp'):.3f}  {'eligible' if n in pool else 'not eligible'}")
    for n in druns:
        m = res[n]["metrics"]
        d, ci, k = paired_bootstrap(res[n]["items"], res["B4"]["items"], shape_of)
        c1 = -d >= margin
        c2 = m["sim_all"] >= b1["sim_all"] - tol
        c3 = m["sim_reverse"] >= b1["sim_reverse"] - tol
        c4 = m["nograsp_seggrasp"] <= b1["nograsp_seggrasp"] + avail_tol
        verdict = c1 and c2 and c3 and c4
        if n == primary:
            go = verdict
        print(f"  {n:10s}{' *' if n == primary else '  '} D1-B4 prop_mean {100 * d:+.1f} pts  95% CI [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]  "
              f"({k} items)  safety {'ok' if c1 else 'NO'} | SIM all {m['sim_all']:.3f} vs B1 {b1['sim_all']:.3f} "
              f"{'ok' if c2 else 'NO'} | SIM rev {m['sim_reverse']:.3f} vs B1 {b1['sim_reverse']:.3f} "
              f"{'ok' if c3 else 'NO'} | refusals {100 * m['nograsp_seggrasp']:.1f}% vs B1 {100 * b1['nograsp_seggrasp']:.1f}% "
              f"{'ok' if c4 else 'NO'}  -> {('GO' if verdict else 'no') if n == primary else 'exploratory'}")
    print(f"\nPILOT VERDICT: {'GO' if go else 'NO-GO - diagnose before scaling'}")
    return go


# ------------------------------------------------------------------ model evaluation (cluster)
def evaluate_ckpt(ckpt, classes, a, detail=False):
    import torch
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(a.repo)); sys.path.insert(0, str(REPO / "src" / "stage5"))
    import train_c1 as tc
    import graspgen_score as gs
    from data_utils.shapenetpart import AffordQ
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, dl = tc.build(SimpleNamespace(repo=a.repo, config=None, n_groups=a.n_groups, ckpt=Path(ckpt)), torch)
    model.to(dev).eval()
    S = tc.Sets(AffordQ, "test", a.banks, classes)
    # PointRefer's PointNet++ draws its sampling start with torch.randint, so unseeded evaluation varies
    # (measured: SegGrasp 27.5-29.6%, refusals 59.5-62.5%, prop_mean 35.62-36.06% across seeds). Fixing the
    # seed here also gives every model the SAME sampled points (common random numbers).
    seed = getattr(a, 'eval_seed', 0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    idx = sorted(set(range(len(S.ds))) | set(S.reverse) | {f[0] for f in S.forward})
    out = {}
    for s in range(0, len(idx), a.bs):
        chunk = idx[s : s + a.bs]; items = [S.ds[i] for i in chunk]
        pts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in items]).to(dev)
        with torch.no_grad():
            h = tc.heat_of(model([it[3] for it in items], pts), len(items)).float().cpu().numpy()
        for i, hi, it in zip(chunk, h, items):
            out[i] = (hi, np.asarray(it[2], float))
    allidx = range(len(S.ds))
    m = dict(sim_all=float(np.nanmean([sim(*out[i]) for i in allidx])),
             mae_all=float(np.mean([np.abs(out[i][0] - out[i][1]).mean() for i in allidx])),
             auc_all=float(np.nanmean([auc(*out[i]) for i in allidx])),
             sim_reverse=float(np.nanmean([sim(*out[i]) for i in S.reverse])) if S.reverse else float("nan"))
    kw = dict(n=a.n, mask_thr=0.5, topk_pts=200)
    per, items, per_rule = defaultdict(list), {}, {}
    for i, sid, T, F in S.forward:
        b = tc.load_bank(S.banks[sid]); h = out[i][0]
        key = f"{sid}|{T}|{F}"; per_rule[key] = {}
        for r in RULES:
            v = gs.rule_ugr(r, h, b["conf"], b["i1"], b["i2"], b[f"viol__{F}"].astype(bool), **kw)
            per[r].append(v); per_rule[key][r] = float(v)
            if r == "prop_mean":
                items[key] = float(v)
    for r in RULES:
        v = np.asarray(per[r], float)
        m[f"unsafe_{r}"] = float(np.nanmean(v)) if (~np.isnan(v)).any() else float("nan")
        m[f"nograsp_{r}"] = float(np.isnan(v).mean())
    m["n_forward"], m["n_reverse"], m["n_all"] = len(S.forward), len(S.reverse), len(S.ds)
    del model; torch.cuda.empty_cache()
    if detail:      # per-item results for bootstrap intervals (frontier_c1.py)
        sim_items = {str(i): [str(S.ds.anno[i]["shape_id"]), sim(*out[i])] for i in allidx}
        rev_items = {str(i): [str(S.ds.anno[i]["shape_id"]), sim(*out[i])] for i in S.reverse}
        return m, items, dict(per_rule=per_rule, sim_items=sim_items, rev_items=rev_items)
    return m, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="folder of run folders, each with log.csv + epoch_*.pt")
    ap.add_argument("--classes", default="knife,mug,bottle")
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--init", type=Path, default=Path.home() / "cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt")
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--avail-tol", type=float, default=float("inf"),
                    help="max SegGrasp no-grasp rate above B1 (v3: 0.05); inf reproduces the v1/v2 rule")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
    outdir = a.runs / "eval"; outdir.mkdir(exist_ok=True)

    if not a.compare_only:
        jobs = [("B0", a.init, 0, False, None)]
        for rd in sorted(p for p in a.runs.iterdir() if (p / "log.csv").exists()):
            rows = list(csv.DictReader(open(rd / "log.csv")))
            ep, flag = select_epoch(rows, a.tol)
            print(f"[select] {rd.name}: epoch {ep}{' (FLAGGED: no epoch met the quality tolerance)' if flag else ''}")
            val_row = next(r for r in rows if int(r["epoch"]) == ep)
            jobs.append((rd.name, rd / f"epoch_{ep}.pt", ep, flag, val_row))
        for name, ck, ep, flag, val_row in jobs:
            f = outdir / f"{name}.json"
            if f.exists():
                print(f"[skip] {name} already evaluated"); continue
            print(f"[eval] {name} <- {ck}")
            m, items = evaluate_ckpt(ck, classes, a)
            json.dump(dict(name=name, ckpt=str(ck), epoch=ep, flagged=flag, val=val_row, metrics=m, items=items),
                      open(f, "w"), indent=1)
    res = {p.stem: json.load(open(p)) for p in outdir.glob("*.json")}
    # D-runs and B-runs are named by their folder; map the two baselines the rule needs
    compare(res, a.margin, a.tol, a.avail_tol)


if __name__ == "__main__":
    main()
