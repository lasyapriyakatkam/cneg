#!/usr/bin/env python3
"""Is negation attraction a lexical pointer, gated by word familiarity?

    conda activate graspgen
    python3 familiarity_check.py                     # pointrefer + geal, v2 and v3
    python3 familiarity_check.py --sets pointrefer_v2,pointrefer_v3

For every knife minimal pair (target affordance 'grasp'), take d = heat_neg - heat_aff per
point, transfer PartNet level-3 part labels onto the LASO points, and measure:
  blade_delta  - mean change on blade+bolster points
  blade_share  - share of the *increase* (positive d) that lands on blade+bolster
Real-negation pairs (A) are compared with their control pairs (C) sharing shape and question.
Prediction if attraction is a lexical pointer: A > C for a familiar word ("blade"),
A ~ C for a word absent from LASO's questions ("tip").

Alignment check: each pair's stored __gt mask is the forbidden affordance's region (cut/stab).
The PartNet audit found cut/stab labels ~98% on the blade, so gt_blade_share should be ~0.98.
If it is not, heatmap point order and PartNet labels are misaligned - do not trust the rest.
"""
import argparse, glob, io, json, os, pickle, re, sys, zipfile
from collections import defaultdict
import numpy as np

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
STATS = os.path.expanduser("~/partnet_meta/stats")
ZIP = "datasets/ShapeNet/PartNet-archive/sem_seg_h5.zip"
BLADE = {"blade", "bolster"}
HANDLE = {"handle", "guard", "butt"}
NEG_RE = re.compile(r"\bnot\s+(?:the\s+|a\s+|an\s+|its\s+)?([a-z]+)")
PAIR_RE = re.compile(r"^(?P<aff>[a-z_]+)-(?P<forb>[a-z_]+)-(?P<pt>[A-Z])_?[A-Za-z_]*(?:-q(?P<q>\d+))?$")


def normalise(x):
    lo, hi = x.min(0), x.max(0)
    return (x - (lo + hi) / 2) / max(np.linalg.norm(hi - lo), 1e-12)


def nn(q, ref):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(ref).query(q)
    except ImportError:
        d = ((q[:, None, :] - ref[None, :, :]) ** 2).sum(-1); i = d.argmin(1)
        return np.sqrt(d[np.arange(len(q)), i]), i


def laso_points(path):
    obj = pickle.load(open(path, "rb"))
    def arr(v):
        if isinstance(v, dict):
            for k in ("coordinate", "points", "point", "pc", "xyz", "data"):
                if k in v:
                    return np.asarray(v[k], dtype=float)[:, :3]
            return None
        a = np.asarray(v, dtype=float)
        return a[:, :3] if a.ndim == 2 and a.shape[1] >= 3 else None
    items = obj.items() if isinstance(obj, dict) else ((v.get("shape_id"), v) for v in obj if isinstance(v, dict))
    return {str(s): a for s, a in ((s, arr(v)) for s, v in items) if s is not None and a is not None}


class KnifeParts:
    """Per-point PartNet leaf names for LASO knife shapes (h5 order verified 10/10)."""
    def __init__(self, laso_pts):
        import h5py
        from huggingface_hub import HfFileSystem
        self.pts = laso_pts
        z = zipfile.ZipFile(HfFileSystem().open(ZIP, "rb"))
        self.index = {}
        for sp in ("train", "val", "test"):
            for i, x in enumerate(json.load(open(f"{STATS}/train_val_test_split/Knife.{sp}.json"))):
                self.index[x["model_id"]] = (sp, i)
        self.data = {}
        for sp in ("train", "val", "test"):
            P, L = [], []
            for f in sorted(z.read(f"sem_seg_h5/Knife-3/{sp}_files.txt").decode().split()):
                h = h5py.File(io.BytesIO(z.read(f"sem_seg_h5/Knife-3/{os.path.basename(f)}")), "r")
                P.append(h["data"][:]); L.append(h["label_seg"][:])
            self.data[sp] = (np.concatenate(P), np.concatenate(L))
        rows = [l.split() for l in open(f"{STATS}/after_merging_label_ids/Knife-level-3.txt") if l.strip()]
        self.names = {i + 1: r[1].split("/")[-1] for i, r in enumerate(rows)}; self.names[0] = "other"
        self.cache = {}

    def __call__(self, sid):
        if sid not in self.cache:
            if sid not in self.index or sid not in self.pts:
                self.cache[sid] = None
            else:
                sp, i = self.index[sid]; P, L = self.data[sp]
                _, j = nn(normalise(self.pts[sid]), normalise(P[i]))
                self.cache[sid] = np.array([self.names.get(int(v), "other") for v in L[i][j]])
        return self.cache[sid]


def load_pairs(hdir):
    """Yield dicts for every pair in a heatmap folder, discovering file suffixes."""
    metas = sorted(glob.glob(f"{hdir}/*__meta.json"))
    if not metas:
        print(f"   no *__meta.json in {hdir}"); return
    first = metas[0][: -len("__meta.json")]
    print(f"   files per pair, e.g.: {sorted(os.path.basename(p)[len(os.path.basename(first)):] for p in glob.glob(first + '__*'))}")
    for m in metas:
        stem = m[: -len("__meta.json")]
        files = {os.path.basename(p)[len(os.path.basename(stem)) + 2:]: p for p in glob.glob(stem + "__*.npy")}
        pick = lambda key: next((p for k, p in files.items() if k.split(".")[0] == key), None)
        aff, neg, gt = pick("aff"), pick("neg"), pick("gt")
        if not (aff and neg):
            continue
        base = os.path.basename(stem); sid, rest = base.split("__", 1)
        mt = PAIR_RE.match(rest)
        if not mt:
            continue
        meta = json.load(open(m))
        words = NEG_RE.findall(str(meta.get("q_neg", "")).lower())
        yield dict(sid=sid, aff=mt["aff"], forb=mt["forb"], pt=mt["pt"], q=int(mt["q"] or 0),
                   word=words[-1] if words else "?", aff_p=aff, neg_p=neg, gt_p=gt)


def boot_ci(x, n=5000, seed=0):
    r = np.random.default_rng(seed)
    m = [r.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def signed_p(x):
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x).pvalue)
    except Exception:
        from math import comb
        k, n = int((x > 0).sum()), int((x != 0).sum())
        tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
        return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="pointrefer_v2,pointrefer_v3,geal_v2,geal_v3")
    a = ap.parse_args()
    parts = KnifeParts(laso_points(f"{CN}/data/LASO_dataset/objects_test.pkl"))

    for hs in a.sets.split(","):
        print(f"\n=== {hs} ===")
        rows = []
        for p in load_pairs(f"{CN}/heatmaps/{hs}"):
            if p["aff"] != "grasp":
                continue
            leaf = parts(p["sid"])
            if leaf is None:
                continue
            A, N = np.load(p["aff_p"]).ravel(), np.load(p["neg_p"]).ravel()
            if len(A) != len(leaf) or len(N) != len(leaf):
                continue
            d = N - A; bl = np.isin(leaf, list(BLADE)); hd = np.isin(leaf, list(HANDLE))
            pos = np.clip(d, 0, None)
            g = np.load(p["gt_p"]).ravel() if p["gt_p"] else None
            rows.append(dict(p, blade_delta=float(d[bl].mean()) if bl.any() else np.nan,
                             handle_delta=float(d[hd].mean()) if hd.any() else np.nan,
                             blade_share=float(pos[bl].sum() / pos.sum()) if pos.sum() > 0 else np.nan,
                             gt_blade=float(g[bl].sum() / g.sum()) if g is not None and g.sum() > 0 else np.nan))
        if not rows:
            print("   no knife grasp pairs found"); continue
        gts = np.array([r["gt_blade"] for r in rows if r["pt"] in ("A", "B")])
        print("   pair types:", dict(sorted(__import__("collections").Counter(r["pt"] for r in rows).items())))
        print(f"   alignment check: gt mask share on blade = {np.nanmean(gts):.3f}  (expect ~0.98)")
        by = defaultdict(list)
        for r in rows:
            by[(r["pt"], r["word"])].append(r)
        print(f"   {'pair':4s} {'negated word':13s} {'n':>4s} {'blade_delta':>12s} {'handle_delta':>13s} {'blade_share':>12s}")
        for (pt, w), g in sorted(by.items()):
            f = lambda k: np.nanmean([x[k] for x in g])
            print(f"   {pt:4s} {w:13s} {len(g):4d} {f('blade_delta'):12.4f} {f('handle_delta'):13.4f} {f('blade_share'):12.3f}")
        key = lambda r: (r["sid"], r["forb"], r["q"])
        CTRL = {"A": "C", "B": "D"}   # real-negation type -> its control
        ctrl = {(r["pt"],) + key(r): r for r in rows if r["pt"] in ("C", "D")}
        diffs = defaultdict(list)
        for r in rows:
            c = ctrl.get((CTRL.get(r["pt"], ""),) + key(r))
            if c is not None:
                diffs[(r["pt"], r["forb"], r["word"])].append(r["blade_delta"] - c["blade_delta"])
        print(f"\n   paired A - C on blade_delta (same shape and question):")
        for (pt, fb, w), x in sorted(diffs.items()):
            x = np.array(x); x = x[~np.isnan(x)]
            if len(x) < 5:
                print(f"     {pt} vs ctrl [{fb:5s}] not the {w:10s} n={len(x)} - too few pairs"); continue
            lo, hi = boot_ci(x)
            print(f"     {pt} vs ctrl [{fb:5s}] not the {w:10s} n={len(x):3d}  mean {x.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={signed_p(x):.2g}")
    print("\nRead: if 'not the blade' shows a positive A-C with a CI above zero while 'not the tip'\n"
          "straddles zero, attraction is gated by word familiarity. Check the alignment line first.")


if __name__ == "__main__":
    main()
