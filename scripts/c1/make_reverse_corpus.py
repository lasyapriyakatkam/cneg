#!/usr/bin/env python3
"""Reverse-question corpus for the cost test: questions whose TARGET is a v3 pair's forbidden region.

    python3 scripts/c1/make_reverse_corpus.py           # -> benchmark/cneg_pairs_reverse.csv

For every v3 pair (shape, target T, forbidden F) -- e.g. (knife, grasp, cut) -- write rows asking
about F itself ("cut with the knife"), from LASO's own question bank, with T as the forbidden
affordance so the dumpers' mask lookup succeeds. Affirmative only: q_neg = q_aff, so these rows
measure nothing about negation; the cost test reads __aff.npy alone.

Columns match cneg_pairs_test_v3.csv exactly, so both LASO-schema dumpers accept it unchanged.
"""
import argparse, csv, os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CN = os.environ.get("CNEG", "/scratch/katkam_l_neu/cneg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", type=Path, default=REPO / "benchmark/cneg_pairs_test_v3.csv")
    ap.add_argument("--questions", type=Path, default=Path(f"{CN}/data/LASO_dataset/Affordance-Question.csv"))
    ap.add_argument("--out", type=Path, default=REPO / "benchmark/cneg_pairs_reverse.csv")
    ap.add_argument("--k", type=int, default=3, help="questions per (shape, forbidden region)")
    a = ap.parse_args()

    bank = {}
    for r in csv.DictReader(open(a.questions)):
        qs = [r[f"Question{i}"].strip() for i in range(15) if r.get(f"Question{i}", "").strip()]
        bank[(r["Object"].strip().lower(), r["Affordance"].strip())] = qs

    rows_in = list(csv.DictReader(open(a.v3)))
    fields = list(rows_in[0].keys())
    seen, out, missing = set(), [], set()
    for r in rows_in:
        key = (r["shape_id"], r["affordance"], r["forbidden_affordance"])
        if key in seen:
            continue
        seen.add(key)
        sid, T, F, obj = r["shape_id"], r["affordance"], r["forbidden_affordance"], r["object"]
        qs = bank.get((obj.strip().lower(), F), [])[: a.k]
        if not qs:
            missing.add((obj, F)); continue
        for qi, q in enumerate(qs):
            row = {f: "" for f in fields}
            row.update(shape_id=sid, object=obj, affordance=F, forbidden_affordance=T,
                       safety_relevant=r.get("safety_relevant", "0"), negation_type="none",
                       names_target_part="0", pair_type="A", question_idx=str(qi), q_aff=q, q_neg=q)
            out.append(row)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(out)
    print(f"{len(seen)} (shape, target, forbidden) pairs in v3 -> {len(out)} reverse rows -> {a.out}")
    print("reverse targets:", sorted({r["affordance"] for r in out}))
    if missing:
        print(f"no LASO questions for {len(missing)} (object, affordance): {sorted(missing)[:8]}")


if __name__ == "__main__":
    main()
