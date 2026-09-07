"""Reading `object` out of the benchmark corpora.

One loader, shared by both producers (run_eval.py and stage5/make_grasps.py),
for the same reason cneg_stem.py exists: the alternative is each script
guessing, and guessing here has already cost this project real analyses.

`make_grasps.py` used to infer the object from the forbidden affordance
(`contain` -> bowl, `pour` -> mug). That is many-to-one and wrong: `contain`
spans bag/bottle/bowl/mug/vase, whose assumed lengths run 0.11-0.24 m. Since
the millimetre scale is derived from that length, the guess silently changed
every distance it produced.
"""

from __future__ import annotations

import csv
from pathlib import Path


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
