#!/usr/bin/env python3
"""Dump everything the qualitative thesis figures need (GPU; scripts/c1/qual_dump.sbatch).

    conda activate cneg_laso
    python3 src/c1/qual_dump.py --run B1=~/c1_runs/frontier/B1/epoch_6.pt \
        --run B4=~/c1_runs/frontier/B4_h10/epoch_6.pt --run D1=~/c1_runs/frontier/D1_lam5/epoch_6.pt

For every TEST forward item (knife/mug/bottle by default; Question0, as in evaluation) writes one
compressed file to --out/<sid>__<target>__<forbidden>.npz with:
  pts (N,3)  LASO points        target (N,)  LASO target label     hazard (N,)  forbidden region (>= 0.5)
  i1, i2, viol (K,)  usable grasp contacts and hazard contact (Stage 5 definition, test contact cache)
  heat__<RUN> (N,)   each run's heatmap          question, cls
and index.json with each run's prop_mean hazardous share q per item, for choosing examples honestly.
"""
import argparse, json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=checkpoint path (repeatable)")
    ap.add_argument("--classes", default="knife,mug,bottle")
    ap.add_argument("--out", type=Path, default=Path.home() / "c1_runs/qual")
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    import torch
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(a.repo))
    import train_c1 as tc
    from data_utils.shapenetpart import AffordQ
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
    runs = [(r.split("=", 1)[0], Path(r.split("=", 1)[1]).expanduser()) for r in a.run]
    a.out.mkdir(parents=True, exist_ok=True)

    S = tc.Sets(AffordQ, "test", a.banks, classes)
    anno = S.ds.anno
    masks = {(str(e["shape_id"]), e["affordance"]): np.asarray(e["mask"], np.float32) for e in anno}
    idx = [f[0] for f in S.forward]
    heats = {}
    for name, ck in runs:
        model, _, dl = tc.build(SimpleNamespace(repo=a.repo, config=None, n_groups=a.n_groups, ckpt=ck), torch)
        model.to(dev).eval(); h_all = {}
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)   # PointNet++ FPS is random; see GOTCHAS
        for s in range(0, len(idx), a.bs):
            chunk = idx[s : s + a.bs]; items = [S.ds[i] for i in chunk]
            pts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in items]).to(dev)
            with torch.no_grad():
                h = tc.heat_of(model([it[3] for it in items], pts), len(items)).float().cpu().numpy()
            for i, hi in zip(chunk, h):
                h_all[i] = hi
        heats[name] = h_all
        del model; torch.cuda.empty_cache(); print(f"[done] {name}", flush=True)

    index = []
    for i, sid, T, F in S.forward:
        pt, _, gt, q, _ = S.ds[i]
        b = tc.load_bank(S.banks[sid])
        rec = dict(pts=pt.T.astype(np.float32), target=np.asarray(gt, np.float32),
                   hazard=(masks[(sid, F)] >= 0.5), i1=b["i1"], i2=b["i2"], viol=b[f"viol__{F}"].astype(bool),
                   question=np.array(q), cls=np.array(S.cls_of[sid]))
        qs = {}
        for name, _ in runs:
            h = heats[name][i]; rec[f"heat__{name}"] = h.astype(np.float32)
            w = np.clip(0.5 * (h[b["i1"]] + h[b["i2"]]), 0, None)
            qs[name] = float((w * rec["viol"]).sum() / w.sum()) if w.sum() > 0 else float("nan")
        fn = f"{sid}__{T}__{F}.npz"
        np.savez_compressed(a.out / fn, **rec)
        index.append(dict(file=fn, shape_id=sid, cls=S.cls_of[sid], target=T, forbidden=F, question=q, q=qs))
    json.dump(dict(runs=[n for n, _ in runs], items=index), open(a.out / "index.json", "w"), indent=1)
    print(f"{len(index)} items -> {a.out}")


if __name__ == "__main__":
    main()
