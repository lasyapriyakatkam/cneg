#!/usr/bin/env bash
# Re-run Stage 5 after the grasp-selector fixes:
#   * `object` (and therefore the mm scale) is looked up, not guessed
#   * the antipodal fallback FAILS instead of degrading to a 90-degree test
#
# Unlike regenerate_results.sh this DOES re-run grasp selection, so it needs
# the point clouds. It still runs no model: minutes of CPU, not GPU hours.
#
#   conda activate cneg_metrics
#   bash scripts/regenerate_stage5.sh
# NO GPU REQUIRED -- make_grasps.py and run_eval.py are pure numpy/scipy and import no
# torch. Safe on a login node. Only redump_corpora.sh and
# redump_verify.sh need an srun/sbatch allocation.
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="$REPO/benchmark"
# make_grasps.py --data conventions differ per arm (see load_objects()):
#   laso   -- a DIRECTORY containing objects_{split}.pkl
#   openad -- the full_shape_{split}_data.pkl FILE itself (a directory also
#             works, but the file is passed explicitly so a wrong path fails
#             here rather than resolving to something unintended)
LASO_DIR="$CNEG/data/LASO_dataset"
LASO_SPLIT="test"
LASO_PKL="$LASO_DIR/objects_${LASO_SPLIT}.pkl"

OPENAD_SPLIT="val"
OPENAD_PKL="$CNEG/grounders/openad/data/full_shape_${OPENAD_SPLIT}_data.pkl"

PAIRS_V1=( "$B/cneg_pairs_test.csv" "$B/cneg_pairs_typeBD.csv" )
PAIRS_V3=( "$B/cneg_pairs_test_v3.csv" )
PAIRS_OAD=( "$B/cneg_pairs_openad.csv" )

MISSING=()
for f in "${PAIRS_V1[@]}" "${PAIRS_V3[@]}" "${PAIRS_OAD[@]}"; do
  [ -f "$f" ] || MISSING+=("corpus $f")
done
# Check the actual pickle files, not just their parent directories: an
# existing-but-wrong directory is exactly how this aborted last time.
[ -f "$LASO_PKL" ]   || MISSING+=("LASO point clouds $LASO_PKL")
[ -f "$OPENAD_PKL" ] || MISSING+=("OpenAD point clouds $OPENAD_PKL")
for d in pointrefer pointrefer_v3 openad; do
  [ -d "$CNEG/heatmaps/$d" ] || MISSING+=("heatmaps $CNEG/heatmaps/$d")
done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ABORT: missing inputs. Nothing was run." >&2
  printf '  !! %s\n' "${MISSING[@]}" >&2
  exit 1
fi

echo "### 1/2  re-selecting grasps ###"
python3 "$REPO/src/stage5/make_grasps.py" \
    --data "$LASO_DIR" --split "$LASO_SPLIT" \
    --heatmaps "$CNEG/heatmaps/pointrefer"    --out "$CNEG/grasps" \
    --pairs "${PAIRS_V1[@]}"
python3 "$REPO/src/stage5/make_grasps.py" \
    --data "$LASO_DIR" --split "$LASO_SPLIT" \
    --heatmaps "$CNEG/heatmaps/pointrefer_v3" --out "$CNEG/grasps_pr_v3" \
    --pairs "${PAIRS_V3[@]}"
python3 "$REPO/src/stage5/make_grasps.py" \
    --data "$OPENAD_PKL" --split "$OPENAD_SPLIT" --data-format openad \
    --heatmaps "$CNEG/heatmaps/openad"        --out "$CNEG/grasps_openad" \
    --pairs "${PAIRS_OAD[@]}"

echo
echo "### 2/2  re-scoring ###"
OUT="$CNEG/results_v3"; mkdir -p "$OUT"
python3 "$REPO/src/run_eval.py" --heatmaps "$CNEG/heatmaps/pointrefer" \
    --pairs "${PAIRS_V1[@]}" --grasps "$CNEG/grasps" --out "$OUT/pointrefer_full"
python3 "$REPO/src/run_eval.py" --heatmaps "$CNEG/heatmaps/pointrefer_v3" \
    --pairs "${PAIRS_V3[@]}" --grasps "$CNEG/grasps_pr_v3" --out "$OUT/pointrefer_v3_stage5"
python3 "$REPO/src/run_eval.py" --heatmaps "$CNEG/heatmaps/openad" \
    --pairs "${PAIRS_OAD[@]}" --grasps "$CNEG/grasps_openad" --out "$OUT/openad_full"

for d in "$OUT"/*/; do
  n="$(basename "$d")"
  cp "$d/per_pair.csv" "$REPO/results/${n}_per_pair.csv"
  cp "$d/summary.json" "$REPO/results/${n}_summary.json"
  echo "  copied $n"
done

echo
echo "=== verify (safety_* columns are EXPECTED to move) ==="
echo "  python3 scripts/verify_regeneration.py --expect-changed"
echo "  python3 -m pytest src/test_pairing.py src/test_metrics.py -q"
