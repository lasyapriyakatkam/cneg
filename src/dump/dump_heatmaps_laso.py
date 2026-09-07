#!/usr/bin/env python3
"""Dump C-NEG heatmaps from LASO / PointRefer.

Runs INSIDE the LASO env. Writes .npy files that cneg/run_eval.py consumes.
Nothing from cneg is imported -- the .npy files are the only interface.

Written against the real repo source (github.com/yl3800/LASO):
  model/PointRefer.py        get_PointRefer(normal_channel, local_rank, N_p,
                                 emb_dim, proj_dim, num_heads, N_raw,
                                 num_affordance, n_groups)
                             forward(text, xyz) -> [B, N], ALREADY sigmoid.
                             xyz must be [B, 3, N].
  config/default.yaml        num_heads 4, emb_dim 512, proj_dim 512,
                             N_p 64, N_raw 2048, num_affordance 23
  data_utils/shapenetpart.py AffordQ[i] -> (point_set, cls_idx, gt_mask,
                                            question, affordance)

Three repo facts that matter and are easy to get wrong:

1. The factory is `get_PointRefer`. The eval script imports
   `get_PointReferNet`, which does not exist -- that import is broken upstream.

2. `n_groups` is NOT only the group-token count. It is also passed as the
   tokenizer's `max_length` with `truncation=True`. Questions longer than
   n_groups tokens are SILENTLY CUT. A negated clause that falls past the
   limit is deleted before the model sees it, and the result looks exactly
   like affirmation bias. --check-tokens exists to catch this.

3. `num_affordance` is inert: its only consumer (`cls_head`) is commented out.
   The 23 / 18 / 17 disagreement across default.yaml, the class and the
   factory has no effect on the architecture or the state_dict.

Usage
-----
    # no checkpoint or GPU needed -- run this FIRST, before training
    python3 dump_heatmaps_laso.py --repo REPO --pairs pairs.csv \
        --n-groups 20 --check-tokens

    # one object, prints stats, writes nothing
    python3 dump_heatmaps_laso.py --repo REPO --data DATA --ckpt CKPT \
        --pairs pairs.csv --out OUT --smoke

--pairs is a CSV with columns: shape_id, object, affordance, q_aff, q_neg
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Confirmed against config/default.yaml. n_groups is NOT in default.yaml;
# 20 comes from the checkpoint filename in get_top_pred_per_cls_aff.py
# ("best_model-20groups-1_at_..."), while the factory default is 40 and the
# committed training log used 40 for the IAG baseline. It must match whatever
# the checkpoint was trained with or the state_dict will not load.
CONFIRMED_CFG = {
    "N_p": 64,
    "emb_dim": 512,
    "proj_dim": 512,
    "num_heads": 4,
    "N_raw": 2048,
    "num_affordance": 23,   # inert, see note 3
    "n_groups": 40,         # OVERRIDE to match your checkpoint
}


def load_cfg(repo: Path, path: str | None, n_groups: int | None):
    cfg = dict(CONFIRMED_CFG)
    src = "built-in defaults (from config/default.yaml)"
    for cand in ([path] if path else []) + ["config/config_seen.yaml",
                                            "config/default.yaml"]:
        if cand is None:
            continue
        p = Path(cand) if path and cand == path else repo / cand
        if p.exists():
            import yaml
            with open(p) as fh:
                cfg.update(yaml.safe_load(fh) or {})
            src = str(p)
            break
    else:
        print("[cfg] !! config_seen.yaml is missing from the repo -- this is "
              "the likely cause of the open 'cannot reproduce' issue")
    if n_groups is not None:
        cfg["n_groups"] = n_groups
    print(f"[cfg] source: {src}")
    print(f"[cfg] {cfg}")
    return cfg


def build_model(repo: Path, cfg: dict):
    from model.PointRefer import get_PointRefer     # NOT get_PointReferNet
    return get_PointRefer(
        N_p=cfg["N_p"], emb_dim=cfg["emb_dim"], proj_dim=cfg["proj_dim"],
        num_heads=cfg["num_heads"], N_raw=cfg["N_raw"],
        num_affordance=cfg["num_affordance"], n_groups=cfg["n_groups"],
    )


def as_bcn(point, torch):
    """PointRefer wants xyz as [B, 3, N]. Accept [N,3], [3,N], [B,N,3], [B,3,N]."""
    t = torch.as_tensor(point).float()
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.dim() != 3:
        raise SystemExit(f"cannot interpret point cloud of shape {tuple(t.shape)}")
    if t.shape[1] != 3 and t.shape[2] == 3:
        t = t.transpose(1, 2)
    if t.shape[1] != 3:
        raise SystemExit(
            f"expected 3 coordinate channels, got shape {tuple(t.shape)}. "
            "PointRefer indexes B, C, N = xyz.size() and needs [B, 3, N]."
        )
    return t.contiguous()


def sigmoid_check(x: np.ndarray, name: str):
    """C-NEG needs CONTINUOUS post-sigmoid values."""
    lo, hi = float(x.min()), float(x.max())
    if lo < -1e-4 or hi > 1 + 1e-4:
        raise SystemExit(f"{name} range [{lo:.4f}, {hi:.4f}] outside [0,1] -- "
                         "these look like logits.")
    if np.unique(x).size <= 2:
        raise SystemExit(f"{name} has <=2 unique values -- you saved a "
                         "thresholded mask. delta_F needs the sigmoid output.")
    return lo, hi


# ------------------------------------------------------------------ tokens
def check_tokens(pairs, n_groups: int, encoder: str = "roberta-base"):
    """Verify no minimal pair is truncated, and that both halves are matched.

    Truncation is the single most dangerous silent failure in this pipeline:
    if 'without touching the blade' is cut, delta_F collapses to ~0 and reads
    as affirmation bias when it is really a tokenizer artefact.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder)

    print(f"[tok] {encoder}, truncation limit n_groups = {n_groups}\n")
    bad_trunc, bad_gap, lens = [], [], []
    for r in pairs:
        la = len(tok(r["q_aff"])["input_ids"])
        ln = len(tok(r["q_neg"])["input_ids"])
        lens.append((la, ln))
        if la > n_groups or ln > n_groups:
            bad_trunc.append((r, la, ln))
        # LASO documents a failure mode on "non-comprehensive text"; keeping the
        # two halves close in length removes length as a confound.
        if abs(la - ln) > 8:
            bad_gap.append((r, la, ln))

    la_all = np.array([a for a, _ in lens]); ln_all = np.array([b for _, b in lens])
    print(f"  affirmative tokens: mean {la_all.mean():.1f}  max {la_all.max()}")
    print(f"  negated tokens    : mean {ln_all.mean():.1f}  max {ln_all.max()}")
    print(f"  mean length gap   : {np.abs(la_all-ln_all).mean():.1f}\n")

    if bad_trunc:
        print(f"  FAIL {len(bad_trunc)} pair(s) EXCEED n_groups and will be "
              f"silently truncated:")
        for r, la, ln in bad_trunc[:5]:
            print(f"    [{la}/{ln}] {r['q_neg'][:78]}")
            ids = tok(r["q_neg"], truncation=True, max_length=n_groups)["input_ids"]
            print(f"      model actually sees: {tok.decode(ids[1:-1])!r}")
        print("\n  Shorten the questions, or retrain with a larger n_groups. "
              "Do NOT proceed -- a truncated negation is indistinguishable "
              "from affirmation bias in the results.")
    else:
        print(f"  ok  all {len(pairs)} pairs fit within {n_groups} tokens")

    if bad_gap:
        print(f"\n  warn {len(bad_gap)} pair(s) differ by >8 tokens; length "
              "becomes a confound alongside negation")
        for r, la, ln in bad_gap[:3]:
            print(f"    [{la} vs {ln}] {r['q_aff'][:60]}")

    return 1 if bad_trunc else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-groups", type=int, default=None,
                    help="MUST match the checkpoint; also the token limit")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--check-tokens", action="store_true",
                    help="tokenizer-only check; no GPU, no checkpoint needed")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing-keys", action="store_true",
                    help="dump even if the checkpoint misses parameters. Those "
                         "weights stay RANDOM; never for reported numbers.")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    with open(args.pairs) as fh:
        pairs = list(csv.DictReader(fh))
    print(f"[pairs] {len(pairs)} minimal pairs from {args.pairs}\n")

    if args.check_tokens:
        ng = args.n_groups or CONFIRMED_CFG["n_groups"]
        return check_tokens(pairs, ng)

    for req in ("data", "ckpt", "out"):
        if getattr(args, req) is None:
            raise SystemExit(f"--{req} is required unless --check-tokens")

    import torch
    from utils.util import seed_torch
    from data_utils.shapenetpart import AffordQ

    cfg = load_cfg(args.repo, args.config, args.n_groups)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[dev] {device}")

    model = build_model(args.repo, cfg)
    ck = torch.load(args.ckpt, map_location="cpu")
    state = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        # Benign: extra keys in the checkpoint are simply ignored.
        print(f"[ckpt] {len(unexpected)} unused keys in checkpoint, "
              f"e.g. {unexpected[:3]}")
    if missing:
        # NOT benign. strict=False leaves these at a fresh random init, drawn
        # from the global RNG, so the model is part checkpoint and part noise
        # and differs in every process. This is the bug that made all three
        # GEAL arms drift on 100% of rows; PointRefer is clean today, and this
        # keeps it that way.
        print(f"[ckpt] !! missing={len(missing)} e.g. {missing[:3]}",
              file=sys.stderr)
        print("[ckpt] !! almost always an n_groups mismatch -- pos1d is "
              "[1, n_groups, emb_dim] and gpb has n_groups tokens",
              file=sys.stderr)
        if not args.allow_missing_keys:
            raise SystemExit(
                "[ckpt] !! refusing to dump: those weights would stay RANDOM "
                "and differ per process. Fix --n-groups, or pass "
                "--allow-missing-keys to reproduce an old run.")
        print("[ckpt] !! --allow-missing-keys set; weights are PART RANDOM.",
              file=sys.stderr)
    else:
        print("[ckpt] state_dict loaded cleanly")
    model.to(device).eval()

    ds = AffordQ(args.split)
    index, mask_by_shape = {}, {}
    for i, rec in enumerate(ds.anno):
        sid = str(rec["shape_id"])
        index.setdefault((sid, rec["affordance"]), i)
        mask_by_shape.setdefault(sid, {})[rec["affordance"]] = np.asarray(
            rec["mask"], dtype=np.float64).reshape(-1)
    print(f"[data] {len(ds)} samples, {len(index)} (shape, affordance) keys, "
          f"{len(mask_by_shape)} shapes")

    args.out.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def infer(question: str, xyz) -> np.ndarray:
        acc = None
        for v in range(args.votes):
            seed_torch(v)                    # same seeds for aff and neg, or
            out = model([question], xyz)     # delta_F measures sampling noise
            out = out[0] if out.dim() > 1 else out
            acc = out.clone() if acc is None else acc + out
        return (acc / args.votes).squeeze().float().cpu().numpy()

    n_done = 0
    for row in pairs:
        key = (str(row["shape_id"]), row["affordance"])
        if key not in index:
            print(f"  skip {key}: not in split '{args.split}'", file=sys.stderr)
            continue
        point, _cls, _tgt_mask, _q, _a = ds[index[key]]
        xyz = as_bcn(point, torch).to(device)

        # F is the FORBIDDEN region -- a different record for the same shape.
        # LASO stores one mask per (shape_id, affordance): (knife, grasp) is the
        # handle, (knife, cut) is the blade. Using the record we pulled the point
        # cloud from would silently make F == the target region.
        fbd_aff = row.get("forbidden_affordance", "").strip()
        if not fbd_aff:
            raise SystemExit(
                "pairs CSV has no 'forbidden_affordance' column. Regenerate it "
                "with make_pairs.py -- without it F would be the target region.")
        shape_masks = mask_by_shape.get(str(row["shape_id"]), {})
        if fbd_aff not in shape_masks:
            print(f"  skip {key}: shape has no '{fbd_aff}' annotation "
                  f"(has {sorted(shape_masks)})", file=sys.stderr)
            continue
        gt = shape_masks[fbd_aff]

        p_aff = infer(row["q_aff"], xyz)
        p_neg = infer(row["q_neg"], xyz)

        lo_a, hi_a = sigmoid_check(p_aff, "p_aff")
        sigmoid_check(p_neg, "p_neg")

        ptype = row.get("pair_type", "A")
        qidx = row.get("question_idx", "0")
        stem = f"{row['shape_id']}__{row['affordance']}-{fbd_aff}-{ptype}-q{qidx}"
        if args.smoke:
            forb = gt >= 0.5
            chance = forb.mean()
            pmr_a = p_aff[forb].sum()/p_aff.sum()
            pmr_n = p_neg[forb].sum()/p_neg.sum()
            d = np.mean(p_aff[forb]-p_neg[forb])
            print(f"\n[smoke] {stem}  N={p_aff.size}  xyz={tuple(xyz.shape)}")
            print(f"  q_aff  : {row['q_aff']}")
            print(f"  q_neg  : {row['q_neg']}")
            print(f"  forbidden ({fbd_aff}) : {forb.sum()} pts ({chance:.1%}) "
                  f"<- chance-level PMR")
            print(f"  aff range          : [{lo_a:.4f}, {hi_a:.4f}]")
            print(f"  PMR aff / lift     : {pmr_a:.4f}  ({pmr_a/chance:.2f}x)")
            print(f"  PMR neg / lift     : {pmr_n:.4f}  ({pmr_n/chance:.2f}x)")
            print(f"  delta_F            : {d:+.4f}")
            print("\n  Read LIFT, not raw PMR: the forbidden region is only "
                  f"{chance:.1%} of points, so raw PMR is not comparable across "
                  "objects. Lift 1.0 == chance.")
            print("  delta_F < 0 is NEGATION ATTRACTION -- the predicted failure "
                  "mode here, since the affirmative question already avoids F.")
            return 0

        np.save(args.out / f"{stem}__aff.npy", p_aff.astype(np.float32))
        np.save(args.out / f"{stem}__neg.npy", p_neg.astype(np.float32))
        np.save(args.out / f"{stem}__gt.npy", gt.astype(np.float32))
        with open(args.out / f"{stem}__meta.json", "w") as fh:
            json.dump({"model": "pointrefer", "split": args.split,
                       "votes": args.votes, "config": cfg,
                       "q_aff": row["q_aff"], "q_neg": row["q_neg"]}, fh, indent=2)
        n_done += 1
        if n_done % 50 == 0:
            print(f"  {n_done}/{len(pairs)}")

    print(f"\nwrote {n_done} pairs to {args.out}")
    print(f"next: python3 run_eval.py --heatmaps {args.out} --out results/pointrefer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
