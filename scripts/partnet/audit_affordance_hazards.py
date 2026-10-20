#!/usr/bin/env python3
"""Gap A audit: how much of each LASO affordance label falls on each PartNet part?

    conda activate graspgen
    python3 audit_affordance_hazards.py                       # Knife, Mug, Scissors; all LASO splits
    python3 audit_affordance_hazards.py --classes knife --splits test

For every LASO (shape, affordance) annotation:
  1. find the shape in PartNet's split lists (verified order: h5 shape i = list entry i),
  2. normalise both clouds to unit bounding-box diagonal (the frames differ only in scale),
  3. give each LASO point the part label of its nearest PartNet point,
  4. report the share of the affordance mask's mass on each part.
Shapes whose clouds don't match well (chamfer above --max-chamfer) are skipped and counted.

Writes audit_affordance_hazards.csv (one row per annotation) beside itself, and prints a
summary per class x affordance, including how often a label puts >5/10/25% of its mass
on a part listed in HAZARDS below.
"""
import argparse, csv, io, json, os, pickle, sys, zipfile
from collections import defaultdict
import numpy as np

CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")
STATS = os.path.expanduser("~/partnet_meta/stats")
ZIP = "datasets/ShapeNet/PartNet-archive/sem_seg_h5.zip"

# Parts treated as hazardous, by leaf name. Mug entries are context-dependent (hot contents).
HAZARDS = {
    "knife": {"blade", "bolster"},
    "scissors": {"blade"},
    "mug": {"body", "containing_things"},
}


def normalise(x):
    lo, hi = x.min(0), x.max(0)
    return (x - (lo + hi) / 2) / max(np.linalg.norm(hi - lo), 1e-12)


def nn(q, ref):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(ref).query(q)
    except ImportError:
        d = ((q[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
        i = d.argmin(1)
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
    out = {}
    items = obj.items() if isinstance(obj, dict) else ((v.get("shape_id"), v) for v in obj if isinstance(v, dict))
    for sid, v in items:
        a = arr(v)
        if sid is not None and a is not None:
            out[str(sid)] = a
    return out


def pick_level(names, cat):
    for lvl in ("3", "2", "1"):
        if any(n.startswith(f"sem_seg_h5/{cat}-{lvl}/") for n in names) and \
           os.path.exists(f"{STATS}/after_merging_label_ids/{cat}-level-{lvl}.txt"):
            return lvl
    return None


def label_map(cat, lvl, values):
    """Map h5 label values to part paths; detect whether values are node ids or 1-based line positions."""
    rows = [l.split() for l in open(f"{STATS}/after_merging_label_ids/{cat}-level-{lvl}.txt") if l.strip()]
    ids = [int(r[0]) for r in rows]; paths = [r[1] for r in rows]
    nz = set(int(v) for v in values) - {0}
    as_ids, as_pos = nz <= set(ids), nz <= set(range(1, len(rows) + 1))
    if as_ids and not as_pos:
        mode, m = "node ids", dict(zip(ids, paths))
    elif as_pos and not as_ids:
        mode, m = "1-based line positions", {i + 1: p for i, p in enumerate(paths)}
    else:
        mode, m = "AMBIGUOUS - assuming 1-based line positions", {i + 1: p for i, p in enumerate(paths)}
    m[0] = "other"
    print(f"   {cat}-level-{lvl}: h5 label values {sorted(nz)} -> read as {mode}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="knife,mug,scissors")
    ap.add_argument("--splits", default="train,val,test", help="LASO splits to audit")
    ap.add_argument("--max-chamfer", type=float, default=0.03)
    a = ap.parse_args()
    classes = [c.strip().lower() for c in a.classes.split(",")]

    from huggingface_hub import HfFileSystem
    import h5py
    z = zipfile.ZipFile(HfFileSystem().open(ZIP, "rb")); names = z.namelist()

    rows, skipped, unmapped = [], defaultdict(int), defaultdict(int)
    pn_cache = {}
    for lsplit in a.splits.split(","):
        anno = pickle.load(open(f"{CN}/data/LASO_dataset/anno_{lsplit}.pkl", "rb"))
        pts = laso_points(f"{CN}/data/LASO_dataset/objects_{lsplit}.pkl")
        anno = [e for e in anno if e["class"].lower() in classes]
        print(f"\nLASO {lsplit}: {len(anno)} annotations for {classes}")
        for e in anno:
            cls = e["class"].lower(); cat = cls.capitalize()
            if cat not in pn_cache:
                lvl = pick_level(names, cat)
                if lvl is None:
                    print(f"   no PartNet sem_seg level for {cat}"); pn_cache[cat] = None; continue
                index = {}
                for sp in ("train", "val", "test"):
                    p = f"{STATS}/train_val_test_split/{cat}.{sp}.json"
                    if os.path.exists(p):
                        for i, x in enumerate(json.load(open(p))):
                            index[x["model_id"]] = (sp, i)
                data = {}
                for sp in ("train", "val", "test"):
                    base = f"sem_seg_h5/{cat}-{lvl}"
                    if f"{base}/{sp}_files.txt" not in names:
                        continue
                    P, Lb = [], []
                    for f in sorted(z.read(f"{base}/{sp}_files.txt").decode().split()):
                        h = h5py.File(io.BytesIO(z.read(f"{base}/{os.path.basename(f)}")), "r")
                        P.append(h["data"][:]); Lb.append(h["label_seg"][:])
                    data[sp] = (np.concatenate(P), np.concatenate(Lb))
                vals = np.unique(np.concatenate([d[1].ravel() for d in data.values()]))
                pn_cache[cat] = (lvl, index, data, label_map(cat, lvl, vals))
            if pn_cache[cat] is None:
                continue
            lvl, index, data, lmap = pn_cache[cat]
            sid = str(e["shape_id"])
            if sid not in index or sid not in pts:
                unmapped[cls] += 1; continue
            sp, i = index[sid]
            P, Lb = data[sp]
            Lp, Pp = normalise(pts[sid]), normalise(P[i])
            d1, j = nn(Lp, Pp); d2, _ = nn(Pp, Lp)
            ch = float(d1.mean() + d2.mean())
            if ch > a.max_chamfer:
                skipped[cls] += 1; continue
            parts = np.array([lmap.get(int(v), f"label{int(v)}") for v in Lb[i][j]])
            leaf = np.array([p.split("/")[-1] for p in parts])
            m = np.clip(np.asarray(e["mask"], dtype=float), 0, None); tot = m.sum()
            if tot <= 0:
                continue
            share = {lf: float(m[leaf == lf].sum() / tot) for lf in np.unique(leaf)}
            hz = HAZARDS.get(cls, set())
            hard = m >= 0.5
            rows.append(dict(split=lsplit, shape_id=sid, cls=cls, affordance=e["affordance"],
                             level=lvl, chamfer=round(ch, 4), mask_mass=round(float(tot), 2),
                             hazard_share=round(sum(v for k, v in share.items() if k in hz), 4),
                             hazard_share_hard=round(float((hard & np.isin(leaf, list(hz))).sum() / max(hard.sum(), 1)), 4),
                             shares=json.dumps({k: round(v, 4) for k, v in sorted(share.items())})))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_affordance_hazards.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\naudited {len(rows)} annotations; skipped for poor match {dict(skipped)}; "
          f"not in PartNet/points {dict(unmapped)}")
    print(f"\n{'class':9s} {'affordance':12s} {'n':>4s}  {'mean hazard share':>17s} "
          f"{'>5%':>6s} {'>10%':>6s} {'>25%':>6s}   mean share by part")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["cls"], r["affordance"])].append(r)
    for (cls, aff), g in sorted(groups.items()):
        hs = np.array([r["hazard_share"] for r in g])
        parts = defaultdict(list)
        for r in g:
            for k, v in json.loads(r["shares"]).items():
                parts[k].append(v)
        ps = ", ".join(f"{k} {np.sum(v) / len(g):.2f}" for k, v in sorted(parts.items(), key=lambda t: -sum(t[1])))
        print(f"{cls:9s} {aff:12s} {len(g):4d}  {hs.mean():17.3f} {np.mean(hs > .05):6.0%} "
              f"{np.mean(hs > .10):6.0%} {np.mean(hs > .25):6.0%}   {ps}")
    print(f"\nhazard parts: {HAZARDS}\nper-annotation rows -> {out}")
    print("Read the 'grasp' rows: that's the label grounders learn to grasp from. A cut/stab row\n"
          "with high blade share is expected - it's a sanity check that the transfer works.")


if __name__ == "__main__":
    main()
