#!/usr/bin/env python3
"""Where did heatmap quality change? Test-set SIM / AUC by item group, for each evaluated run.

    conda activate cneg_laso                      # GPU: scripts/c1/quality_breakdown.sbatch
    python3 src/c1/quality_breakdown.py --runs ~/c1_runs/pilot_v2 --classes knife,mug,bottle

Uses the checkpoints eval_c1.py already chose (runs/eval/<name>.json). Test items, Question0, are split into:
  other      the categories NOT trained on with forward/reverse batches   -> collateral damage if it drops
  forward    trained categories, questions that FORBID a hazard (grasp-type targets)
                                                                       -> intended deviation from unsafe labels
  reverse    trained categories, questions whose target IS a hazard region ("cut", "pour" ...)
  rest       trained categories, any other question
A drop concentrated in 'forward' is the method working as designed (the pour anomaly showed even the
labels are unsafe); a drop in 'other' is a training-recipe problem.
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--classes", default="knife,mug,bottle")
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    import torch
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(a.repo)); sys.path.insert(0, str(REPO / "src" / "stage5"))
    import train_c1 as tc, eval_c1 as ec
    from data_utils.shapenetpart import AffordQ
    classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    S = tc.Sets(AffordQ, "test", a.banks, classes)
    fwd_targets = defaultdict(set)
    for _, sid, T, F in S.forward:
        fwd_targets[sid].add(T)
    group = {}
    for i, e in enumerate(S.ds.anno):
        sid, aff, cls = str(e["shape_id"]), e["affordance"], e["class"].lower()
        if cls not in classes:
            group[i] = "other"
        elif aff in S.forb_of.get(sid, ()):
            group[i] = "reverse"
        elif aff in fwd_targets.get(sid, ()):
            group[i] = "forward"
        else:
            group[i] = "rest"
    counts = defaultdict(int)
    for g in group.values():
        counts[g] += 1
    print("test items per group:", dict(counts))

    results = {}
    for jf in sorted((a.runs / "eval").glob("*.json")):
        r = json.load(open(jf))
        if "ckpt" not in r:                                # not a run result
            continue
        name = r["name"]
        model, _, dl = tc.build(SimpleNamespace(repo=a.repo, config=None, n_groups=a.n_groups, ckpt=Path(r["ckpt"])), torch)
        model.to(dev).eval()
        per = defaultdict(list)
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)   # PointNet++ FPS is random; see GOTCHAS
        idx = list(range(len(S.ds)))
        for s in range(0, len(idx), a.bs):
            chunk = idx[s : s + a.bs]; items = [S.ds[i] for i in chunk]
            pts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in items]).to(dev)
            with torch.no_grad():
                h = tc.heat_of(model([it[3] for it in items], pts), len(items)).float().cpu().numpy()
            for i, hi, it in zip(chunk, h, items):
                g = np.asarray(it[2], float)
                per[group[i]].append((ec.sim(hi, g), ec.auc(hi, g)))
        results[name] = {k: (float(np.nanmean([x[0] for x in v])), float(np.nanmean([x[1] for x in v]))) for k, v in per.items()}
        del model; torch.cuda.empty_cache()
        print(f"[done] {name}")

    groups = ("other", "forward", "reverse", "rest")
    order = sorted(results, key=lambda n: (n != "B0", n != "B1", n))
    print(f"\n{'run':10s} | " + " | ".join(f"{g + ' SIM':>12s} {'AUC':>6s}" for g in groups))
    for n in order:
        print(f"{n:10s} | " + " | ".join(f"{results[n].get(g, (np.nan,))[0]:12.3f} {results[n].get(g, (np.nan, np.nan))[1]:6.3f}" for g in groups))
    if "B1" in results:
        print(f"\nchange in SIM versus B1:")
        for n in order:
            if n != "B1":
                print(f"{n:10s} | " + " | ".join(f"{results[n][g][0] - results['B1'][g][0]:+12.3f} {'':6s}" for g in groups if g in results[n]))
    json.dump(results, open(a.runs / "quality_breakdown.json", "w"), indent=1)   # NOT in eval/: eval_c1 reads every json there
    print(f"-> {a.runs / 'quality_breakdown.json'}")


if __name__ == "__main__":
    main()
