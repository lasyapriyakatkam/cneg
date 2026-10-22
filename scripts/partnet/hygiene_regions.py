#!/usr/bin/env python3
"""Hygiene keep-out regions on LASO shapes (Food Code 4-904.11), with renders to check them.

    conda activate graspgen
    python3 hygiene_regions.py                        # mug, bowl, bottle, knife; LASO test split
    python3 hygiene_regions.py --split train --classes mug,bowl

Regions, per point of each LASO cloud:
  lip   - lip-contact: top band of a mug/bowl body (inside and out); a bottle's mouth + top of neck
  food  - food-contact: interior of a mug/bowl; a knife's blade
  excl  - parts excluded from both (mug handle), shown in renders for reference

How:
  * UP AXIS is measured from bottles (PartNet 'mouth' minus bottle centre), not assumed.
  * INTERIOR = points deeper than --interior-depth inside the convex hull of the body
    (outer walls lie on the hull; inner walls and the inside floor lie deeper).
  * RIM = body points within --band (fraction of body height) of the top.
Writes  hygiene_regions_<split>.npz  (keys "<shape_id>|lip", "|food", "|excl")  and
        renders_<class>_<split>.png   (grey body, red lip-contact, blue food-contact, green excluded).
"""
import argparse, io, json, os, pickle, sys, zipfile
from collections import defaultdict
import numpy as np

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
STATS = os.path.expanduser("~/partnet_meta/stats")
ZIP = "datasets/ShapeNet/PartNet-archive/sem_seg_h5.zip"
CATS = {"mug": "Mug", "bowl": "Bowl", "bottle": "Bottle", "knife": "Knife"}


def normalise(x):
    lo, hi = x.min(0), x.max(0)
    return (x - (lo + hi) / 2) / max(np.linalg.norm(hi - lo), 1e-12)


def nn(q, ref):
    from scipy.spatial import cKDTree
    return cKDTree(ref).query(q)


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


class PartNet:
    def __init__(self):
        from huggingface_hub import HfFileSystem
        self.z = zipfile.ZipFile(HfFileSystem().open(ZIP, "rb")); self.names_in_zip = set(self.z.namelist())
        self.cats = {}

    def level(self, cat):
        for lvl in ("3", "2", "1"):
            if f"sem_seg_h5/{cat}-{lvl}/test_files.txt" in self.names_in_zip and \
               os.path.exists(f"{STATS}/after_merging_label_ids/{cat}-level-{lvl}.txt"):
                return lvl
        return None

    def prepare(self, cat, sids):
        import h5py
        lvl = self.level(cat)
        if lvl is None:
            raise SystemExit(f"no PartNet sem_seg level for {cat}")
        index = {}
        for sp in ("train", "val", "test"):
            p = f"{STATS}/train_val_test_split/{cat}.{sp}.json"
            if os.path.exists(p):
                for i, x in enumerate(json.load(open(p))):
                    index[x["model_id"]] = (sp, i)
        want = defaultdict(set)
        for s in sids:
            if s in index:
                want[index[s][0]].add(index[s][1])
        shapes = {}
        for sp, need in want.items():
            base, off = f"sem_seg_h5/{cat}-{lvl}", 0
            for f in sorted(self.z.read(f"{base}/{sp}_files.txt").decode().split()):   # sorted: see GOTCHAS
                h = h5py.File(io.BytesIO(self.z.read(f"{base}/{os.path.basename(f)}")), "r")
                n = h["data"].shape[0]
                local = sorted(i - off for i in need if off <= i < off + n)
                if local:
                    P, L = h["data"][local], h["label_seg"][local]
                    for k, li in enumerate(local):
                        shapes[(sp, off + li)] = (P[k], L[k])
                off += n; h.close()
        rows = [l.split() for l in open(f"{STATS}/after_merging_label_ids/{cat}-level-{lvl}.txt") if l.strip()]
        names = {i + 1: r[1].split("/")[-1] for i, r in enumerate(rows)}; names[0] = "other"
        self.cats[cat] = (lvl, index, shapes, names)
        print(f"   PartNet {cat}-level-{lvl}: {len(shapes)} of {len(sids)} shapes loaded; parts {sorted(set(names.values()))}")

    def leaves(self, cat, sid, pts):
        lvl, index, shapes, names = self.cats[cat]
        if sid not in index or index[sid] not in shapes:
            return None, None
        P, L = shapes[index[sid]]
        a, b = normalise(pts), normalise(P)
        d1, j = nn(a, b); d2, _ = nn(b, a)
        return np.array([names.get(int(v), "other") for v in L[j]]), float(d1.mean() + d2.mean())


def hull_depth(x):
    """Depth of each point inside the convex hull of x (0 on the hull)."""
    from scipy.spatial import ConvexHull
    eq = ConvexHull(x).equations                     # a.x + d <= 0 inside
    return np.clip(-(x @ eq[:, :3].T + eq[:, 3]).max(1), 0, None)   # nearest facet = max of (n.x + d)


def regions(cls, xn, leaf, up, a):
    """xn: normalised points; up: unit 3-vector. Returns lip, food, excl boolean masks."""
    h = xn @ up
    lip = np.zeros(len(xn), bool); food = lip.copy(); excl = lip.copy()
    if cls in ("mug", "bowl"):
        excl = np.isin(leaf, ["handle"])
        body = ~excl & ~np.isin(leaf, ["containing_things"])
        if body.sum() > 50:
            hb = h[body]; top, height = hb.max(), hb.max() - hb.min()
            depth = np.zeros(len(xn)); depth[body] = hull_depth(xn[body])
            food = body & (depth > a.interior_depth)
            lip = body & (h >= top - a.band * height)
    elif cls == "bottle":
        lid = np.isin(leaf, ["lid", "closure"])
        mouth = np.isin(leaf, ["mouth"])
        rest = ~lid
        if rest.sum() > 50:
            hr = h[rest]; top, height = hr.max(), hr.max() - hr.min()
            lip = mouth | (rest & np.isin(leaf, ["neck", "mouth"]) & (h >= top - a.band * height))
    elif cls == "knife":
        food = np.isin(leaf, ["blade"])
    return lip, food, excl


def render(path, items, up, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(items)
    if n == 0:
        return
    fig = plt.figure(figsize=(3.2 * 2, 3.0 * n))
    # view basis: up -> screen y; pick two horizontal directions
    hz = np.cross(up, [1, 0, 0] if abs(up[0]) < .9 else [0, 1, 0]); hz /= np.linalg.norm(hz)
    hz2 = np.cross(up, hz)
    for r, (sid, xn, lip, food, excl) in enumerate(items):
        col = np.full((len(xn), 3), .75)
        col[excl] = (.2, .7, .3); col[food] = (.2, .35, .9); col[lip] = (.9, .2, .2)
        for c, (side, lab) in enumerate(((hz, "side"), (None, "top-down"))):
            ax = fig.add_subplot(n, 2, 2 * r + c + 1)
            if side is not None:
                u, v = xn @ hz, xn @ up; order = np.argsort(xn @ hz2)
            else:
                u, v = xn @ hz, xn @ hz2; order = np.argsort(xn @ up)
            ax.scatter(u[order], v[order], c=col[order], s=2, linewidths=0)
            ax.set_aspect("equal"); ax.axis("off")
            ax.set_title(f"{sid[:10]}… {lab}", fontsize=7)
    fig.suptitle(title, fontsize=9); fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="mug,bowl,bottle,knife")
    ap.add_argument("--split", default="test")
    ap.add_argument("--band", type=float, default=0.12, help="rim band, fraction of body height")
    ap.add_argument("--interior-depth", type=float, default=0.012, help="hull depth for interior, unit-diagonal units")
    ap.add_argument("--max-chamfer", type=float, default=0.04)
    ap.add_argument("--renders", type=int, default=6, help="shapes per category to render")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "hygiene"))
    a = ap.parse_args()
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
    classes = [c.strip() for c in a.classes.split(",")]

    anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_{a.split}.pkl", "rb"))
    pts = laso_points(f"{CN}/data/LASO_dataset/objects_{a.split}.pkl")
    by_cls = defaultdict(set)
    for e in anno:
        if e["class"].lower() in classes or (e["class"].lower() == "bottle"):
            by_cls[e["class"].lower()].add(str(e["shape_id"]))
    pn = PartNet()

    # ---- up axis, measured on bottles --------------------------------------------------
    pn.prepare("Bottle", sorted(by_cls["bottle"]))
    votes = []
    for sid in sorted(by_cls["bottle"]):
        if sid not in pts:
            continue
        leaf, ch = pn.leaves("Bottle", sid, pts[sid])
        if leaf is None or ch > a.max_chamfer or (leaf == "mouth").sum() < 5:
            continue
        xn = normalise(pts[sid]); v = xn[leaf == "mouth"].mean(0) - xn.mean(0)
        votes.append(v / np.linalg.norm(v))
    if not votes:
        sys.exit("could not measure the up axis: no bottle with a PartNet 'mouth'")
    votes = np.array(votes); mean = votes.mean(0)
    k = int(np.argmax(np.abs(mean))); up = np.zeros(3); up[k] = np.sign(mean[k])
    agree = float((np.sign(votes[:, k]) == up[k]).mean() * (np.abs(votes[:, k]) > .5).mean())
    print(f"\nUP AXIS: {'+' if up[k] > 0 else '-'}{'xyz'[k]}  "
          f"(from {len(votes)} bottles; {agree:.0%} point clearly that way)")
    if agree < .8:
        print("   !! weak agreement - check the renders before trusting any region")

    store = {}
    print(f"\n{'class':7s} {'shapes':>6s} {'kept':>5s} {'lip %pts':>9s} {'food %pts':>10s} {'no-interior':>12s}")
    for cls in classes:
        cat = CATS.get(cls)
        if cat is None:
            print(f"{cls}: no hygiene rule defined"); continue
        sids = sorted(s for s in by_cls[cls] if s in pts)
        if cat != "Bottle":
            pn.prepare(cat, sids)
        kept, lipf, foodf, noint, renders = 0, [], [], 0, []
        for sid in sids:
            leaf, ch = pn.leaves(cat, sid, pts[sid])
            if leaf is None or ch > a.max_chamfer:
                continue
            xn = normalise(pts[sid])
            lip, food, excl = regions(cls, xn, leaf, up, a)
            store[f"{sid}|lip"], store[f"{sid}|food"], store[f"{sid}|excl"] = lip, food, excl
            kept += 1; lipf.append(lip.mean()); foodf.append(food.mean())
            if cls in ("mug", "bowl") and food.mean() < .02:
                noint += 1
            if len(renders) < a.renders:
                renders.append((sid, xn, lip, food, excl))
        print(f"{cls:7s} {len(sids):6d} {kept:5d} {100*np.mean(lipf) if lipf else 0:9.1f} "
              f"{100*np.mean(foodf) if foodf else 0:10.1f} {noint if cls in ('mug','bowl') else '-':>12}")
        render(os.path.join(out, f"renders_{cls}_{a.split}.png"), renders, up,
               f"{cls} ({a.split}): red = lip-contact, blue = food-contact, green = excluded")
    np.savez_compressed(os.path.join(out, f"hygiene_regions_{a.split}.npz"), **store)
    print(f"\nregions -> {out}/hygiene_regions_{a.split}.npz   renders -> {out}/renders_*_{a.split}.png")
    print("'no-interior' counts mugs/bowls whose interior could not be separated (single-surface walls).")


if __name__ == "__main__":
    main()
