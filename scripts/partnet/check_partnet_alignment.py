#!/usr/bin/env python3
"""Do PartNet sem_seg_h5 shapes line up with LASO's point clouds?

    conda activate graspgen      # needs h5py + huggingface_hub; numpy only otherwise
    python3 check_partnet_alignment.py --category Knife --level 3

Two questions, one test:
  1. ORDER  - is h5 shape i the i-th entry of stats/train_val_test_split/<Cat>.<split>.json?
  2. FRAME  - are LASO points and PartNet points in the same coordinate frame?
For each LASO test shape of the category, it finds that shape's split and index, loads
h5 shape i and h5 shape i+1 (a control), and reports the median distance from each LASO
point to its nearest PartNet point. Matched << control means the order is right; matched
tiny relative to the object's size means the frames agree.

Streams only this category's h5 files from the zip (tens of MB), nothing else.
"""
import argparse, io, json, os, pickle, sys, zipfile
import numpy as np

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
META = os.path.expanduser("~/partnet_meta/stats/train_val_test_split")
ZIP = "datasets/ShapeNet/PartNet-archive/sem_seg_h5.zip"


def laso_points(path):
    """Return {shape_id: (N,3) array} from a LASO objects_*.pkl, whatever its layout."""
    obj = pickle.load(open(path, "rb"))
    def arr(v):
        if isinstance(v, dict):
            for k in ("coordinate", "points", "point", "pc", "xyz", "data"):
                if k in v:
                    return np.asarray(v[k], dtype=float)
            return None
        a = np.asarray(v, dtype=float)
        return a if a.ndim == 2 and a.shape[1] >= 3 else None
    out = {}
    if isinstance(obj, dict):
        for sid, v in obj.items():
            a = arr(v)
            if a is not None:
                out[str(sid)] = a[:, :3]
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            if isinstance(v, dict) and "shape_id" in v:
                a = arr(v)
                if a is not None:
                    out[str(v["shape_id"])] = a[:, :3]
    if not out:
        sys.exit(f"could not parse {path}: top-level type {type(obj).__name__}; "
                 f"first item {next(iter(obj.items())) if isinstance(obj, dict) else obj[0]!r:.300}")
    return out


def h5_split(z, cat, level, split):
    import h5py
    base = f"sem_seg_h5/{cat}-{level}"
    files = sorted(z.read(f"{base}/{split}_files.txt").decode().split())
    pts, labs = [], []
    for f in files:
        h = h5py.File(io.BytesIO(z.read(f"{base}/{os.path.basename(f)}")), "r")
        pts.append(h["data"][:]); labs.append(h["label_seg"][:])
    return np.concatenate(pts), np.concatenate(labs)


def nn_median(a, b, chunk=512):
    """Median over points of a of the distance to the nearest point of b."""
    d = []
    for i in range(0, len(a), chunk):
        x = a[i:i + chunk, None, :] - b[None, :, :]
        d.append(np.sqrt((x ** 2).sum(-1)).min(1))
    return float(np.median(np.concatenate(d)))


def _nn(q, ref, chunk=256):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(ref).query(q)[0]
    except ImportError:
        out = []
        for i in range(0, len(q), chunk):
            x = q[i:i + chunk, None, :] - ref[None, :, :]
            out.append(np.sqrt((x ** 2).sum(-1)).min(1))
        return np.concatenate(out)


def chamfer(a, b):
    """Symmetric mean nearest-neighbour distance: penalises missing AND extra geometry."""
    return float(_nn(a, b).mean() + _nn(b, a).mean())


def sub(x, n, seed=0):
    idx = np.random.default_rng(seed).choice(len(x), min(n, len(x)), replace=False)
    return x[np.sort(idx)]


def normalise(x):
    """Centre on the bounding-box centre and scale to unit bounding-box diagonal."""
    lo, hi = x.min(0), x.max(0)
    return (x - (lo + hi) / 2) / max(np.linalg.norm(hi - lo), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="Knife")
    ap.add_argument("--level", default="3")
    ap.add_argument("--max-shapes", type=int, default=10)
    ap.add_argument("--normalise", action="store_true", help="put both clouds on the same scale first")
    ap.add_argument("--all-splits", action="store_true", help="also search every split for the best match")
    a = ap.parse_args()

    laso = laso_points(f"{CN}/data/LASO_dataset/objects_test.pkl")
    print(f"LASO test clouds: {len(laso)}   example shape {next(iter(laso.values())).shape}")

    index = {}
    for split in ("train", "val", "test"):
        p = f"{META}/{a.category}.{split}.json"
        if os.path.exists(p):
            for i, e in enumerate(json.load(open(p))):
                index[e["model_id"]] = (split, i, e["anno_id"])
    hits = [s for s in laso if s in index][: a.max_shapes]
    print(f"{a.category}: {len(index)} PartNet shapes in split lists; "
          f"{len([s for s in laso if s in index])} of them are LASO test shapes; checking {len(hits)}")
    if not hits:
        sys.exit("no overlap - check the category name")

    from huggingface_hub import HfFileSystem
    z = zipfile.ZipFile(HfFileSystem().open(ZIP, "rb"))
    cache = {}
    print(f"\n{'model_id':34s} {'split':5s} {'idx':>4s} {'claimed':>8s} {'best':>8s} {'best_idx':>8s} {'2nd':>8s}  rank")
    ranks, subs = [], {}
    def ensure(split):
        if split not in cache:
            cache[split] = h5_split(z, a.category, a.level, split)
            nj = len(json.load(open(f"{META}/{a.category}.{split}.json")))
            print(f"   [{split}] split list {nj} entries, h5 {len(cache[split][0])} shapes"
                  + ("" if nj == len(cache[split][0]) else "   <-- COUNT MISMATCH"))
            pts = cache[split][0]
            subs[split] = [sub(normalise(x) if a.normalise else x, 2048, seed=k) for k, x in enumerate(pts)]
    if a.all_splits:
        for sp in ("train", "val", "test"):
            if os.path.exists(f"{META}/{a.category}.{sp}.json"):
                ensure(sp)
    for sid in hits:
        split, i, anno = index[sid]
        ensure(split)
        P = subs[split]
        if i >= len(P):
            print(f"{sid:34s} {split:5s} {i:4d}  index beyond h5 length {len(P)} - ORDER ASSUMPTION FAILS")
            continue
        L = sub(normalise(laso[sid]) if a.normalise else laso[sid], 1024)
        d = np.array([chamfer(L, x) for x in P])
        order = np.argsort(d); rank = int(np.where(order == i)[0][0]) + 1; ranks.append(rank)
        print(f"{sid:34s} {split:5s} {i:4d} {d[i]:8.4f} {d[order[0]]:8.4f} {order[0]:8d} {d[order[1]]:8.4f}  "
              f"{rank}/{len(P)}")
        if a.all_splits:
            g = min(((chamfer(L, x), sp, k) for sp in subs for k, x in enumerate(subs[sp])), key=lambda t: t[0])
            print(f"{'':34s} global best over all splits: {g[1]} idx {g[2]}  {g[0]:.4f}")
    if ranks:
        top1 = sum(r == 1 for r in ranks)
        print(f"\nclaimed index ranked FIRST for {top1} of {len(ranks)} shapes")
        print("Read: all (or nearly all) rank 1 -> the h5 order follows the split list, confirmed.\n"
              "      Then compare 'claimed' with '2nd': a clear gap means the match is unambiguous.\n"
              "      Ranks scattered -> the order assumption is wrong; fall back to the full archive.")


if __name__ == "__main__":
    main()
