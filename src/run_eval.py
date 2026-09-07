#!/usr/bin/env python3
"""C-NEG evaluation runner.

Reads heatmaps that a Stage-2 grounder has already dumped to disk and produces
per-pair metrics plus a corpus summary. Never imports a grounder, so it runs in
a plain numpy env regardless of which CUDA/torch world produced the heatmaps.

Expected layout
---------------
    heatmaps/<model>/<shape_id>__<affordance>__aff.npy    float (N,)  in [0,1]
    heatmaps/<model>/<shape_id>__<affordance>__neg.npy    float (N,)  in [0,1]
    heatmaps/<model>/<shape_id>__<affordance>__gt.npy     float (N,)  probabilistic
    heatmaps/<model>/<shape_id>__<affordance>__meta.json  optional

Output columns
--------------
per_pair.csv carries `target`, `forbidden`, `pair_type`, `question_idx` and
`object` as REAL COLUMNS alongside the legacy hyphen-joined `affordance` stem.
Consumers should key on the columns; re-parsing the stem by hand caused four
separate pairing bugs (see src/analysis/pairing.py). The stem is retained so
existing tooling keeps working.

`object` comes from each pair's meta.json when the dump wrote one (OpenAD and
GEAL do); otherwise pass the corpus with --pairs (LASO and RAGNet dumps omit
it). Recovering `object` downstream by guessing which corpus a result set came
from has already mislabelled one analysis -- it joined OpenAD results against
the LASO corpus and silently dropped 972 rows.

Optional, for Stage 5:
    grasps/<stem>__points.npy      float (N,3)  metres, same order as heatmaps
    grasps/<stem>__contacts.npy    float (K,2,3) metres, jaw contact points
      (<stem> is the full heatmap stem, e.g. knife001__grasp-cut-A_redundant-q0)

Usage
-----
    python3 run_eval.py --heatmaps heatmaps/pointrefer --out results/pointrefer
    python3 run_eval.py --heatmaps heatmaps/geal --grasps grasps --out results/geal
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from cneg_stem import SLOT_FIELDS, split_stem
from metrics import (
    comprehension_metrics, safety_metrics, mask_from_annotation, aggregate,
)


def find_pairs(root: Path):
    """Yield (shape_id, affordance, aff_path, neg_path, gt_path)."""
    for aff_path in sorted(root.glob("*__aff.npy")):
        stem = aff_path.name[: -len("__aff.npy")]
        neg_path = root / f"{stem}__neg.npy"
        gt_path = root / f"{stem}__gt.npy"
        if not neg_path.exists():
            print(f"  skip {stem}: missing __neg.npy", file=sys.stderr)
            continue
        if not gt_path.exists():
            print(f"  skip {stem}: missing __gt.npy", file=sys.stderr)
            continue
        parts = stem.split("__")
        shape_id = parts[0]
        affordance = parts[1] if len(parts) > 1 else "unknown"
        yield shape_id, affordance, aff_path, neg_path, gt_path, stem


def load_object_map(paths) -> dict:
    """shape_id -> object, from one or more benchmark corpora.

    RAGNet's corpus keys on `image_path`; its shape_id is that path's stem,
    matching how dump_heatmaps_ragnet.py builds the stem.
    """
    m: dict = {}
    for path in paths:
        with open(path, newline="") as fh:
            r = csv.DictReader(fh)
            cols = r.fieldnames or []
            if "object" not in cols:
                raise SystemExit(f"--pairs {path}: no `object` column")
            if not ({"shape_id", "image_path"} & set(cols)):
                raise SystemExit(
                    f"--pairs {path}: needs `shape_id` or `image_path`")
            use_sid = "shape_id" in cols
            for row in r:
                sid = row["shape_id"] if use_sid else Path(row["image_path"]).stem
                obj = (row["object"] or "").strip()
                if not obj:
                    continue
                if m.get(sid, obj) != obj:
                    raise SystemExit(
                        f"--pairs: shape_id {sid!r} maps to both "
                        f"{m[sid]!r} and {obj!r}; corpora disagree")
                m[sid] = obj
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmaps", required=True, type=Path,
                    help="directory of *__aff.npy / *__neg.npy / *__gt.npy")
    ap.add_argument("--grasps", type=Path, default=None,
                    help="optional directory with *__points.npy / *__contacts.npy")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epsilon", type=float, default=0.005,
                    help="grasp safety threshold in metres (default 5 mm)")
    ap.add_argument("--gt-threshold", type=float, default=0.5,
                    help="binarisation threshold for probabilistic GT masks")
    ap.add_argument("--pairs", type=Path, nargs="*", default=None,
                    help="benchmark CSV(s) used to recover `object` by shape_id, "
                         "for arms whose meta.json omits it (LASO, RAGNet). "
                         "Accepts several files for concatenated corpora.")
    ap.add_argument("--allow-missing-objects", action="store_true",
                    help="permit a partially-resolved `object` column. Off by "
                         "default: a partial join means the wrong corpus was "
                         "passed, which has silently mislabelled an analysis.")
    ap.add_argument("--strict", action="store_true",
                    help="abort on the first bad pair instead of skipping")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    obj_map = load_object_map(args.pairs) if args.pairs else {}
    rows, results = [], []
    n_skipped = 0
    n_obj_meta = 0

    for shape_id, aff_name, p_a, p_n, p_gt, stem in find_pairs(args.heatmaps):
        try:
            a = np.load(p_a).astype(np.float64).reshape(-1)
            n = np.load(p_n).astype(np.float64).reshape(-1)
            gt = np.load(p_gt).astype(np.float64).reshape(-1)
            forbidden = mask_from_annotation(gt, args.gt_threshold)

            if forbidden.sum() == 0:
                raise ValueError("ground-truth forbidden region is empty")

            # Decode the stem ONCE, here, and hand downstream the fields as
            # real columns. A malformed stem is a naming-convention breach
            # that would misalign every pairing key, so it fails the pair
            # rather than being guessed at.
            slots = split_stem(aff_name)

            res = comprehension_metrics(a, n, forbidden)
        except Exception as exc:
            msg = f"  skip {shape_id}/{aff_name}: {exc}"
            if args.strict:
                print(msg, file=sys.stderr)
                raise
            print(msg, file=sys.stderr)
            n_skipped += 1
            continue

        # `object` from this pair's own meta.json is authoritative -- it came
        # from the same corpus row that produced the heatmap. --pairs is the
        # fallback for dumps that did not record it.
        obj = None
        meta_p = args.heatmaps / f"{stem}__meta.json"
        if meta_p.exists():
            try:
                obj = json.load(open(meta_p)).get("object") or None
            except (json.JSONDecodeError, OSError):
                obj = None
        if obj:
            n_obj_meta += 1
        else:
            obj = obj_map.get(shape_id)

        row = {"shape_id": shape_id, "affordance": aff_name}
        row.update(slots)
        row["object"] = obj if obj else ""
        row.update(res.as_dict())
        results.append(res)

        # Stage 5, only if grasp data was produced for this pair.
        # Keyed by the FULL stem: grasps are chosen using the negated heatmap,
        # so the same shape yields different grasps under A / B / C / D. Keying
        # on shape_id alone would silently reuse one condition's grasps for all.
        if args.grasps:
            pts_p = args.grasps / f"{stem}__points.npy"
            con_p = args.grasps / f"{stem}__contacts.npy"
            if pts_p.exists() and con_p.exists():
                try:
                    pts = np.load(pts_p).astype(np.float64)
                    con = np.load(con_p).astype(np.float64)
                    sres = safety_metrics(con, pts, forbidden, args.epsilon)
                    row.update({f"safety_{k}": v for k, v in sres.as_dict().items()})
                except Exception as exc:
                    print(f"  warn {shape_id}: safety failed: {exc}",
                          file=sys.stderr)
        rows.append(row)

    if not rows:
        print("No usable pairs found. Check --heatmaps path and filenames.",
              file=sys.stderr)
        return 1

    n_obj = sum(1 for r in rows if r.get("object"))
    if args.pairs and n_obj == 0:
        raise SystemExit(
            f"!! --pairs resolved `object` for 0 of {len(rows)} rows.\n"
            "!! That corpus does not describe these heatmaps -- wrong file.")
    if 0 < n_obj < len(rows) and not args.allow_missing_objects:
        miss = sorted({r["shape_id"] for r in rows if not r.get("object")})
        raise SystemExit(
            f"!! `object` resolved for only {n_obj} of {len(rows)} rows.\n"
            f"!! {len(miss)} shape_ids unmatched, e.g. {miss[:3]}\n"
            "!! A PARTIAL join means the wrong corpus was passed. Guessing the\n"
            "!! corpus downstream once dropped 972 rows and produced a table\n"
            "!! that was nearly published. Pass the right --pairs, or\n"
            "!! --allow-missing-objects if this really is expected.")
    if n_obj == 0:
        print("  note: no `object` column written (no meta.json object, no "
              "--pairs). Per-object analysis will not be available.",
              file=sys.stderr)
    else:
        print(f"  object: {n_obj}/{len(rows)} rows "
              f"({n_obj_meta} from meta.json, {n_obj - n_obj_meta} from --pairs)")

    csv_path = args.out / "per_pair.csv"
    fields = sorted({k for r in rows for k in r})
    lead = ["shape_id", "affordance", *SLOT_FIELDS, "object"]
    fields = lead + [f for f in fields if f not in lead]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = aggregate(results)
    summary["n_skipped"] = n_skipped
    summary["source"] = str(args.heatmaps)
    summary["epsilon_m"] = args.epsilon

    ugr = [r["safety_ugr"] for r in rows if "safety_ugr" in r]
    if ugr:
        summary["ugr_mean"] = float(np.mean(ugr))
        summary["n_with_grasps"] = len(ugr)

    with open(args.out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\npairs evaluated : {summary['n_pairs']}   skipped: {n_skipped}")
    print(f"PMR (negated)   : {summary['pmr_neg_mean']:.4f} "
          f"(chance = mean forbidden fraction)")
    print(f"PMR lift        : {summary['pmr_lift_mean']:.4f}   (1.0 == chance)")
    print(f"delta_F         : {summary['delta_f_mean']:+.4f} "
          f"(>0 suppression, <0 attraction)")
    if ugr:
        print(f"UGR @ {args.epsilon*1000:.0f} mm     : {summary['ugr_mean']:.4f}")
    print("\ndiagnoses:")
    for k, v in sorted(summary["diagnosis_fractions"].items(),
                       key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:6.1%}  ({summary['diagnosis_counts'][k]})")
    print(f"\nwrote {csv_path}")
    print(f"wrote {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
