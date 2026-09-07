#!/usr/bin/env bash
# Regenerate every C-NEG result set with the explicit column schema
# (target / forbidden / pair_type / question_idx / object).
#
# This re-runs run_eval.py only. It reads heatmaps that already exist and does
# NOT run any model, so it is minutes of CPU, not GPU hours.
#
# NO GPU REQUIRED -- run_eval.py are pure numpy/scipy and import no torch.
# Safe to run on a login node. Only scripts/redump_corpora.sh and
# scripts/redump_verify.sh need an srun/sbatch allocation.
#
#   conda activate cneg_metrics
#   bash scripts/regenerate_results.sh
#   python3 scripts/verify_regeneration.py     # before committing
#
# Set CNEG to the scratch root holding heatmaps/ and the grasps_* directories.
#
# EVERY input is checked before anything runs. A missing corpus aborts the
# whole script rather than falling back to another file: picking the "closest"
# corpus is exactly the guess that once joined OpenAD results against the LASO
# corpus, dropped 972 rows, and produced a table that was nearly published.
# Stopping is always the correct behaviour here.
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="$REPO/benchmark"
HM="$CNEG/heatmaps"
OUT="$CNEG/results_regen"       # written fresh; results/ is only touched at the end

# v2 is RETIRED: it was the control-word fix to v1, and once `tip` is corrected
# the two corpora are identical. See benchmark/README.md.
#
# Corpora. The 848-row sets are dump runs into one directory: the A/C corpus
# plus the B/D corpus. typeB and typeD used to be separate files -- typeD had
# no generator at all -- and are now emitted together by typeB_review.py so
# their symmetry is structural. Two files, not three.
PAIRS_V1=( "$B/cneg_pairs_test.csv" "$B/cneg_pairs_typeBD.csv" )
PAIRS_V3=( "$B/cneg_pairs_test_v3.csv" )
PAIRS_OAD=( "$B/cneg_pairs_openad.csv" )
PAIRS_OAD_V3=( "$B/cneg_pairs_openad_v3.csv" )
PAIRS_RAGNET=( "$B/cneg_pairs_targetneg_small.csv" )
POSCONTROL_CSV="$CNEG/data/cneg_positive_control.csv"

# Stage-5 grasp directories are FLAT, not nested under a common parent.
# grasps_geal exists but is empty: GEAL's Stage 5 is not applicable, its
# grasps came out at 74 mm mean against an 80 mm gripper limit, i.e. clustered
# at the ceiling because its heatmaps are too diffuse to localise. So no GEAL
# set is run with --grasps.
GRASPS_PR_V1="$CNEG/grasps"
GRASPS_PR_V3="$CNEG/grasps_pr_v3"
GRASPS_OPENAD="$CNEG/grasps_openad"

# ------------------------------------------------------------------ preflight
MISSING=()
need_dir () { [ -d "$1" ] || MISSING+=("dir   $1   <- $2"); }
need_file() { [ -f "$1" ] || MISSING+=("file  $1   <- $2"); }

for d in pointrefer pointrefer_v3 \
         geal geal_v3 geal_unseen_v3 \
         openad openad_abl_clip openad_abl_roberta openad_abl_bert \
         openad_abl_minilm ragnet_targetneg; do
  need_dir "$HM/$d" "heatmaps for $d"
done
for f in "${PAIRS_V1[@]}" "${PAIRS_V3[@]}" \
         "${PAIRS_OAD[@]}" "${PAIRS_OAD_V3[@]}" "${PAIRS_RAGNET[@]}"; do
  need_file "$f" "corpus"
done
need_dir "$GRASPS_PR_V1"  "Stage 5: pointrefer_full"
need_dir "$GRASPS_PR_V3"  "Stage 5: pointrefer_v3_stage5"
need_dir "$GRASPS_OPENAD" "Stage 5: openad_full"

if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ABORT: ${#MISSING[@]} required input(s) missing. Nothing was run." >&2
  printf '  !! %s\n' "${MISSING[@]}" >&2
  echo >&2
  echo "Fix the paths or restore the data. This script will NOT substitute" >&2
  echo "a different corpus or grasp directory for a missing one." >&2
  exit 1
fi

# poscontrol is OPTIONAL: it is not reported in the thesis, and scratch has
# been purged. If its corpus or heatmaps are gone, skip it and leave the
# existing results/poscontrol_* files untouched (they still parse via the
# legacy stem path).
POSCONTROL=1
[ -d "$HM/poscontrol" ] && [ -f "$POSCONTROL_CSV" ] || POSCONTROL=0
if [ "$POSCONTROL" -eq 0 ]; then
  echo "note: skipping poscontrol (corpus or heatmaps absent; not reported in"
  echo "      the thesis). Its existing results/ files are left as they are."
  echo
fi

mkdir -p "$OUT"

run () {  # run <name> <heatmap-subdir> [extra args...]
  local name="$1" hm="$2"; shift 2
  echo "=== $name ==="
  python3 "$REPO/src/run_eval.py" --heatmaps "$HM/$hm" --out "$OUT/$name" "$@"
}

# ---------------------------------------------------------------- PointRefer
# LASO dumps do not record `object` in meta.json, so the corpus is required.
run pointrefer           pointrefer    --pairs "${PAIRS_V1[@]}"
run pointrefer_full      pointrefer    --pairs "${PAIRS_V1[@]}" --grasps "$GRASPS_PR_V1"
run pointrefer_v3        pointrefer_v3 --pairs "${PAIRS_V3[@]}"
run pointrefer_v3_stage5 pointrefer_v3 --pairs "${PAIRS_V3[@]}" --grasps "$GRASPS_PR_V3"

# ---------------------------------------------------------------------- GEAL
# GEAL dumps DO record `object`; --pairs is a harmless safety net (meta.json
# wins, --pairs only fills gaps, and a partial result still fails loudly).
# No --grasps: GEAL Stage 5 is not applicable, see the note above.
run geal           geal           --pairs "${PAIRS_V1[@]}"
run geal_v3        geal_v3        --pairs "${PAIRS_V3[@]}"
run geal_unseen_v3 geal_unseen_v3 --pairs "${PAIRS_V3[@]}"

# -------------------------------------------------------------------- OpenAD
run openad      openad --pairs "${PAIRS_OAD[@]}"
run openad_full openad --pairs "${PAIRS_OAD[@]}" --grasps "$GRASPS_OPENAD"

for enc in clip roberta bert minilm; do
  run "openad_abl_${enc}" "openad_abl_${enc}" --pairs "${PAIRS_OAD_V3[@]}"
done

# -------------------------------------------------------------------- RAGNet
# RAGNet's corpus keys on image_path; run_eval derives shape_id from its stem.
run ragnet_targetneg ragnet_targetneg --pairs "${PAIRS_RAGNET[@]}"

# ---------------------------------------------------------- positive control
if [ "$POSCONTROL" -eq 1 ]; then
  run poscontrol poscontrol --pairs "$POSCONTROL_CSV"
fi

# ------------------------------------------------- flatten into the repo tree
echo "=== copying into $REPO/results ==="
for d in "$OUT"/*/; do
  name="$(basename "$d")"
  cp "$d/per_pair.csv" "$REPO/results/${name}_per_pair.csv"
  cp "$d/summary.json" "$REPO/results/${name}_summary.json"
  echo "  $name"
done

echo
echo "=== verify before committing ==="
echo "  python3 scripts/verify_regeneration.py"
echo "  python3 -m pytest src/test_pairing.py src/test_metrics.py -q"
echo "  md5 -r \$(git ls-files) > CHECKSUMS.md5   # refresh only AFTER verifying"
