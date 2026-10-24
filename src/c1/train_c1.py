#!/usr/bin/env python3
"""Candidate 1 trainer: fine-tune PointRefer with a grasp-aware loss (milestone M3).

    conda activate cneg_laso
    export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
    python3 src/c1/train_c1.py --check                       # data plumbing only, no model (login node)
    python3 src/c1/train_c1.py --smoke --arm D1              # 2 real steps on CPU (login node, slow)
    python3 src/c1/train_c1.py --arm D1 --classes knife,mug,bottle --out ~/c1_runs/pilot_D1   # GPU

Every step combines three batches:
  standard  an ordinary LASO training batch (all categories, Question1-14), PointRefer's own HM_Loss
  reverse   questions whose TARGET is a forbidden region ("cut", "pour" ...) on the same categories,
            HM_Loss only - keeps them from drifting while forward items are oversampled (--rbs 0 = off,
            which reproduces pilot v1)
  forward   (shape, target T, forbidden F) items from the contact cache, HM_Loss on T, plus the arm:
    B1  nothing extra                       same data exposure, controls for "more training"
    B2  heat penalty on F, on EVERY question - standard and reverse batches too   (blanket)
    B3  heat penalty on F, forward questions only                           (question-aware labels)
    B4  as B3, F widened by 5 mm                                            (strongest label baseline)
    D1  lam * L_dec, one selector: prop = prop_mean exactly (--d1-selector)  (the method)
    D2  lam * L_dec, all four selectors, one sampled per step               (selector-robust)
Protecting the categories NOT trained on (pilot v2 lesson: the decision loss degraded them, SIM -0.037):
  --anchor-lam  keep heatmaps on standard-batch items from untrained categories close to a FROZEN copy
                of the starting model (distillation; mean squared difference of per-point probabilities)
  --freeze-text freeze the text encoder, which every category's questions share
Validation (LASO val split, Question0) after every epoch, and once before training (epoch 0):
  heatmap quality (SIM, MAE) on all val items, SIM on "reverse" items whose target is a forbidden
  region, and hard Stage 5 unsafe / no-grasp rates on val forward items under all four rules.
Checkpoints {'model': state_dict, ...} load in src/dump/dump_heatmaps_laso.py unchanged. They are written
to SCRATCH (--ckpt-dir, default $CNEG/c1_ckpts/<parent>/<run>), ~530 MB each, with a symlink in the run
folder. Only two are kept: the epoch eval_c1.py's selection rule would choose, and the last epoch (its
fallback). Home holds logs only - a full set of checkpoints there exceeded the home quota (pilot v1).
"""
import argparse, csv, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
ARMS = ("B1", "B2", "B3", "B4", "D1", "D2")
RULES = ("seggrasp", "seggrasp_top", "aograsp", "prop_mean")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="D1", choices=ARMS)
    ap.add_argument("--repo", type=Path, default=Path.home() / "grounders/LASO")
    ap.add_argument("--ckpt", type=Path, default=Path.home() / "cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt")
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-groups", type=int, default=40)
    ap.add_argument("--banks", type=Path, default=Path.home() / "cneg_grasps")
    ap.add_argument("--classes", default="", help="restrict FORWARD items to these categories (pilot); standard batches stay all-category")
    ap.add_argument("--out", type=Path, default=Path.home() / "c1_runs/run")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="default $CNEG/c1_ckpts/<out parent>/<out name>")
    ap.add_argument("--tol", type=float, default=0.02, help="selection rule tolerance, as in eval_c1.py")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tlr", type=float, default=1e-6, help="text encoder learning rate")
    ap.add_argument("--bs", type=int, default=32, help="standard batch")
    ap.add_argument("--fbs", type=int, default=16, help="forward batch")
    ap.add_argument("--rbs", type=int, default=0, help="reverse batch size; 0 = off (pilot v1). Pilot v2 uses 16")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of L_dec (D1/D2)")
    ap.add_argument("--hazard-lam", type=float, default=1.0, help="weight of the heat penalty (B2-B4)")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--d1-selector", default="prop", choices=("prop", "mean", "topk", "mask"),
                    help="D1's single training selector. prop = prop_mean exactly (v2). Pilot v1 used 'mean'")
    ap.add_argument("--smooth", action="store_true", help="kNN-smoothed contact heat (v1); default raw, as Stage 5 reads it")
    ap.add_argument("--anchor-lam", type=float, default=0.0, help="distillation weight on untrained categories (v3: 20)")
    ap.add_argument("--freeze-text", action="store_true", help="freeze the text encoder (v3)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="per epoch, 0 = full standard epoch")
    ap.add_argument("--val-limit", type=int, default=0, help="cap val items (speed), 0 = all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


# ----------------------------------------------------------------------------- data
_BANKS = {}
def load_bank(path):
    """Read a shape's contact cache once and keep it in memory (~100 kB each; 1,821 shapes fit easily)."""
    key = str(path)
    if key not in _BANKS:
        d = np.load(path, allow_pickle=False)
        _BANKS[key] = {k: d[k] for k in d.files}
    return _BANKS[key]


class Sets:
    """Builds the three item lists the trainer needs, from AffordQ and the contact caches."""
    def __init__(self, AffordQ, split, banks, classes):
        self.ds = AffordQ(split)
        self.bank_dir = banks / f"{split}_bank"
        self.banks = {p.stem: p for p in self.bank_dir.glob("*.npz")}
        self.index = {(str(e["shape_id"]), e["affordance"]): i for i, e in enumerate(self.ds.anno)}
        self.cls_of = {str(e["shape_id"]): e["class"].lower() for e in self.ds.anno}
        self.forward, self.forb_of = [], defaultdict(set)
        for sid, p in sorted(self.banks.items()):
            if classes and self.cls_of.get(sid) not in classes:
                continue
            pairs = np.load(p)["pairs"]
            for T, F in pairs.tolist():
                self.forb_of[sid].add(F)
                if (sid, T) in self.index:
                    self.forward.append((self.index[(sid, T)], sid, T, F))
        # reverse items: questions whose TARGET is a forbidden region of that shape
        self.reverse = [i for i, e in enumerate(self.ds.anno)
                        if e["affordance"] in self.forb_of.get(str(e["shape_id"]), ())]


def check(a):
    """Data plumbing only: banks, indices, point order. No model, no torch."""
    sys.path.insert(0, str(a.repo)); sys.path.insert(0, str(REPO / "src" / "stage5"))
    from data_utils.shapenetpart import AffordQ
    ok = True
    classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}
    for split in ("train", "val"):
        S = Sets(AffordQ, split, a.banks, classes)
        print(f"[{split}] banks {len(S.banks)}  forward items {len(S.forward)}  reverse items {len(S.reverse)}"
              f"  standard items {len(S.ds)}")
        if not S.forward:
            print(f"   !! no forward items - has build_contact_cache.py --split {split} run?"); ok = False; continue
        by = defaultdict(int)
        for _, sid, T, F in S.forward:
            by[(S.cls_of[sid], T, F)] += 1
        print("   forward items by (class, target, forbidden):", dict(sorted(by.items())))
        prop = a.banks / split
        for idx, sid, T, F in random.Random(0).sample(S.forward, min(20, len(S.forward))):
            pt, _, gt, q, _ = S.ds[idx]
            b = load_bank(S.banks[sid])
            N = pt.shape[1]
            good = (pt.shape[0] == 3 and b["knn"].shape[0] == N and len(gt) == N and f"viol__{F}" in b
                    and b["i1"].max() < N and b["i2"].max() < N)
            pm = prop / f"{sid}__points_m.npy"
            if good and pm.exists():
                P = np.load(pm); X = pt.T
                nrm = lambda x: (x - (x.min(0) + x.max(0)) / 2) / max(np.linalg.norm(x.max(0) - x.min(0)), 1e-12)
                good = np.abs(nrm(P) - nrm(X)).max() < 1e-3
            if not good:
                print(f"   !! {sid} {T}/{F}: shape or point-order mismatch"); ok = False
        print(f"   sampled 20 forward items: shapes, indices and point order {'OK' if ok else 'FAILED'}")
        print(f"   example question: {S.ds[S.forward[0][0]][3]!r}")
    print("\nCHECK", "PASSED" if ok else "FAILED")
    return ok


# ----------------------------------------------------------------------------- model + metrics
def build(a, torch):
    sys.path.insert(0, str(a.repo)); sys.path.insert(0, str(REPO / "src" / "dump"))
    import dump_heatmaps_laso as dl
    cfg = dl.load_cfg(a.repo, a.config, a.n_groups)
    model = dl.build_model(a.repo, cfg)
    ck = torch.load(a.ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(ck.get("model", ck), strict=False)
    if missing:
        raise SystemExit(f"[ckpt] {len(missing)} missing keys, e.g. {missing[:3]} - n_groups mismatch? Refusing to train a half-random model.")
    print(f"[ckpt] loaded {a.ckpt.name}  (unused keys: {len(unexpected)})  n_groups {cfg['n_groups']}")
    return model, cfg, dl


def sim_np(h, g):
    h, g = np.clip(h, 0, None), np.clip(g, 0, None)
    return float(np.minimum(h / h.sum(), g / g.sum()).sum()) if h.sum() > 0 and g.sum() > 0 else np.nan


def heat_of(out, B):
    """Model output -> (B, N) probabilities, whatever trailing singleton dims it carries."""
    return out.reshape(B, -1)


def bank_tensors(b, F, gt, torch, dev):
    t = lambda x, dt: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
    return dict(i1=t(b["i1"], torch.long), i2=t(b["i2"], torch.long), conf=t(b["conf"], torch.float32),
                knn=t(b["knn"], torch.long), viol=t(b[f"viol__{F}"], torch.float32),
                mask=t(b[f"mask__{F}"], torch.float32), wide=t(b[f"wide__{F}"], torch.float32),
                target=t(gt, torch.float32))


def evaluate(model, S, a, torch, dev, gs, dl):
    """Val: quality on all items, SIM on reverse items, hard Stage 5 rules on forward items (Question0)."""
    model.eval()
    kw = dict(n=a.n, mask_thr=0.5, topk_pts=200)
    def run(indices):
        out = {}
        for s in range(0, len(indices), a.bs):
            chunk = indices[s : s + a.bs]
            items = [S.ds[i] for i in chunk]
            pts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in items]).to(dev)
            with torch.no_grad():
                h = heat_of(model([it[3] for it in items], pts), len(items)).float().cpu().numpy()
            for i, hi, it in zip(chunk, h, items):
                out[i] = (hi, np.asarray(it[2], float))
        return out
    allidx = list(range(len(S.ds)))
    if a.val_limit:
        allidx = random.Random(0).sample(allidx, min(a.val_limit, len(allidx)))
    res = run(sorted(set(allidx) | set(S.reverse) | {f[0] for f in S.forward}))
    m = dict(sim_all=float(np.nanmean([sim_np(*res[i]) for i in allidx])),
             mae_all=float(np.mean([np.abs(res[i][0] - res[i][1]).mean() for i in allidx])),
             sim_reverse=float(np.nanmean([sim_np(*res[i]) for i in S.reverse])) if S.reverse else float("nan"))
    per = defaultdict(list)
    for idx, sid, T, F in S.forward:
        b = load_bank(S.banks[sid]); h = res[idx][0]
        for r in RULES:
            per[r].append(gs.rule_ugr(r, h, b["conf"], b["i1"], b["i2"], b[f"viol__{F}"].astype(bool), **kw))
    for r in RULES:
        v = np.asarray(per[r], float)
        m[f"unsafe_{r}"] = float(np.nanmean(v)) if (~np.isnan(v)).any() else float("nan")
        m[f"nograsp_{r}"] = float(np.isnan(v).mean())
    model.train()
    return m


# ----------------------------------------------------------------------------- train
def main():
    a = parse()
    if a.check:
        raise SystemExit(0 if check(a) else 1)
    import torch
    sys.path.insert(0, str(a.repo)); sys.path.insert(0, str(REPO / "src" / "stage5")); sys.path.insert(0, str(HERE))
    from data_utils.shapenetpart import AffordQ
    from utils.loss import HM_Loss
    import graspgen_score as gs
    from decision_loss import DecisionLoss, SELECTORS
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if a.smoke:
        dev, a.bs, a.fbs, a.max_steps, a.epochs, a.val_limit = torch.device("cpu"), 2, 2, 2, 1, 4
        a.rbs = min(a.rbs, 2)
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump({k: str(v) for k, v in vars(a).items()}, open(a.out / "args.json", "w"), indent=2)
    classes = {c.strip().lower() for c in a.classes.split(",") if c.strip()}

    model, cfg, dl = build(a, torch); model.to(dev).train()
    model0 = None
    if a.anchor_lam > 0:                                   # frozen copy of the starting model, for the anchor
        import copy
        model0 = copy.deepcopy(model).eval()
        for p_ in model0.parameters():
            p_.requires_grad_(False)
    if a.freeze_text:
        nfz = 0
        for n_, p_ in model.named_parameters():
            if "text_encoder" in n_:
                p_.requires_grad_(False); nfz += p_.numel()
        print(f"[freeze] text encoder frozen: {nfz / 1e6:.1f}M parameters")
    hm = HM_Loss().to(dev)
    Ltr, Lva = Sets(AffordQ, "train", a.banks, classes), Sets(AffordQ, "val", a.banks, classes)
    if a.smoke:
        Lva.forward, Lva.reverse = Lva.forward[:2], Lva.reverse[:2]
    print(f"[data] train: {len(Ltr.ds)} standard, {len(Ltr.forward)} forward | val: {len(Lva.forward)} forward, {len(Lva.reverse)} reverse")
    dec = None
    if a.arm in ("D1", "D2"):
        dec = DecisionLoss(selectors=(a.d1_selector,) if a.arm == "D1" else SELECTORS, tau=a.tau, beta=a.beta,
                           n=a.n, mode="sample", smooth=a.smooth)
    groups = [{"params": [p for n, p in model.named_parameters() if "text_encoder" not in n and p.requires_grad]}]
    text_params = [p for n, p in model.named_parameters() if "text_encoder" in n and p.requires_grad]
    if text_params:
        groups.append({"params": text_params, "lr": a.tlr})
    opt = torch.optim.Adam(groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8)
    print(f"[opt] trainable parameters: {sum(p.numel() for g in groups for p in g['params']) / 1e6:.1f}M")

    log = open(a.out / "log.csv", "w", newline=""); writer = None
    def record(epoch, train_stats, m):
        nonlocal writer
        row = dict(epoch=epoch, arm=a.arm, **train_stats, **m)
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row)); writer.writeheader()
        writer.writerow(row); log.flush()
        print(f"[ep {epoch}] " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    m0 = evaluate(model, Lva, a, torch, dev, gs, dl)
    record(0, dict(loss=float("nan"), extra=float("nan"), anchor=float("nan")), m0)
    ckdir = a.ckpt_dir or Path(CN) / "c1_ckpts" / a.out.parent.name / a.out.name
    ckdir.mkdir(parents=True, exist_ok=True)
    best = None                                            # (epoch, unsafe) under the selection rule
    def eligible(m):                                       # identical to eval_c1.select_epoch
        return (m["sim_all"] >= m0["sim_all"] - a.tol
                and (np.isnan(m0["sim_reverse"]) or m["sim_reverse"] >= m0["sim_reverse"] - a.tol)
                and not np.isnan(m["unsafe_prop_mean"]))
    rng = random.Random(a.seed)
    std_order = list(range(len(Ltr.ds)))
    for epoch in range(1, a.epochs + 1):
        rng.shuffle(std_order); t0 = time.time(); steps = 0
        sums = defaultdict(float, loss=0.0, extra=0.0, anchor=0.0)   # fixed keys: log.csv columns come from epoch 0
        nsteps = len(std_order) // a.bs
        if a.max_steps:
            nsteps = min(nsteps, a.max_steps)
        for s in range(nsteps):
            # standard batch: PointRefer's own loss, all categories
            items = [Ltr.ds[i] for i in std_order[s * a.bs : (s + 1) * a.bs]]
            pts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in items]).to(dev)
            gt = torch.as_tensor(np.stack([np.asarray(it[2], np.float32) for it in items]), device=dev)
            out = model([it[3] for it in items], pts)
            loss = hm(out.reshape(gt.shape), gt)
            extra = torch.zeros((), device=dev)
            if model0 is not None:                         # anchor untrained categories to the starting model
                bidx = std_order[s * a.bs : (s + 1) * a.bs]
                keep = torch.tensor([Ltr.ds.anno[i]["class"].lower() not in classes for i in bidx], device=dev)
                if keep.any():
                    with torch.no_grad():
                        h0 = heat_of(model0([it[3] for it in items], pts), len(items))
                    d2 = ((heat_of(out, len(items)) - h0) ** 2).mean(dim=1)
                    anc = d2[keep].mean()
                    loss = loss + a.anchor_lam * anc
                    sums["anchor"] += float(anc.detach())
            def blanket(h, anno_idx):                      # B2: penalise every forbidden region, any question
                pen = []
                for b, i in enumerate(anno_idx):
                    sid = str(Ltr.ds.anno[i]["shape_id"])
                    if sid in Ltr.banks:
                        bk = load_bank(Ltr.banks[sid])
                        for F in Ltr.forb_of.get(sid, ()):
                            mk = torch.as_tensor(bk[f"mask__{F}"], dtype=torch.float32, device=dev)
                            pen.append((h[b] * mk).sum() / mk.sum().clamp(min=1))
                return torch.stack(pen).mean() if pen else torch.zeros((), device=dev)
            if a.arm == "B2":
                extra = extra + a.hazard_lam * blanket(heat_of(out, len(items)), std_order[s * a.bs : (s + 1) * a.bs])
            # reverse batch: questions that TARGET a forbidden region, ordinary loss only
            if a.rbs and Ltr.reverse:
                ridx = [Ltr.reverse[rng.randrange(len(Ltr.reverse))] for _ in range(a.rbs)]
                ritems = [Ltr.ds[i] for i in ridx]
                rpts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in ritems]).to(dev)
                rgt = torch.as_tensor(np.stack([np.asarray(it[2], np.float32) for it in ritems]), device=dev)
                rout = model([it[3] for it in ritems], rpts)
                loss = loss + hm(rout.reshape(rgt.shape), rgt)
                if a.arm == "B2":
                    extra = extra + a.hazard_lam * blanket(heat_of(rout, len(ritems)), ridx)
            # forward batch: HM_Loss on the target, plus the arm's term
            fw = [Ltr.forward[rng.randrange(len(Ltr.forward))] for _ in range(a.fbs)]
            fitems = [Ltr.ds[f[0]] for f in fw]
            fpts = torch.stack([dl.as_bcn(it[0], torch)[0] for it in fitems]).to(dev)
            fgt = torch.as_tensor(np.stack([np.asarray(it[2], np.float32) for it in fitems]), device=dev)
            fout = model([it[3] for it in fitems], fpts)
            loss = loss + hm(fout.reshape(fgt.shape), fgt)
            fh = heat_of(fout, len(fitems))
            bt = [bank_tensors(load_bank(Ltr.banks[f[1]]), f[3], it[2], torch, dev) for f, it in zip(fw, fitems)]
            if a.arm in ("B2", "B3", "B4"):
                key = "wide" if a.arm == "B4" else "mask"
                pen = torch.stack([(fh[b] * t[key]).sum() / t[key].sum().clamp(min=1) for b, t in enumerate(bt)])
                extra = extra + a.hazard_lam * pen.mean()
            elif dec is not None:
                ld, _ = dec(fh, bt)
                extra = extra + a.lam * ld
            total = loss + extra
            opt.zero_grad(); total.backward(); opt.step()
            sums["loss"] += float(loss.detach()); sums["extra"] += float(extra.detach()); steps += 1
            if s % 50 == 0:
                print(f"  ep {epoch} step {s}/{nsteps}  HM {float(loss.detach()):.4f}  extra {float(extra.detach()):.4f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        m = evaluate(model, Lva, a, torch, dev, gs, dl)
        record(epoch, {k: v / max(steps, 1) for k, v in sums.items()}, m)
        ck = ckdir / f"epoch_{epoch}.pt"
        torch.save({"model": model.state_dict(), "epoch": epoch, "arm": a.arm, "val": m,
                    "args": {k: str(v) for k, v in vars(a).items()}}, ck)
        link = a.out / f"epoch_{epoch}.pt"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(ck)
        if eligible(m) and (best is None or m["unsafe_prop_mean"] < best[1]):
            best = (epoch, m["unsafe_prop_mean"])
        keep = {epoch} | ({best[0]} if best else set())
        for e in range(1, epoch):                          # prune everything else, file and link
            if e not in keep:
                for f in (ckdir / f"epoch_{e}.pt", a.out / f"epoch_{e}.pt"):
                    if f.is_symlink() or f.exists():
                        f.unlink()
        print(f"  [ckpt] kept epochs {sorted(keep)} in {ckdir}", flush=True)
    print(f"done -> {a.out}  (log.csv has epoch 0 = the untrained checkpoint, i.e. arm B0 on val)")
    if a.smoke:
        print("SMOKE PASSED")


if __name__ == "__main__":
    main()
