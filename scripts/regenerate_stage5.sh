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
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="$REPO/benchmark"
LASO="$CNEG/data/LASO_dataset"
OPENAD_PKL="$CNEG/data/full_shape_val_data.pkl"

PAIRS_V1=( "$B/cneg_pairs_test.csv" "$B/cneg_pairs_typeB.csv" "$B/cneg_pairs_typeD.csv" )
PAIRS_V3=( "$B/cneg_pairs_test_v3.csv" )
PAIRS_OAD=( "$B/cneg_pairs_openad.csv" )

MISSING=()
for f in "${PAIRS_V1[@]}" "${PAIRS_V3[@]}" "${PAIRS_OAD[@]}"; do
  [ -f "$f" ] || MISSING+=("corpus $f")
done
[ -d "$LASO" ]      || MISSING+=("LASO dataset $LASO")
[ -f "$OPENAD_PKL" ]|| MISSING+=("OpenAD pkl $OPENAD_PKL")
for d in pointrefer pointrefer_v3 openad; do
  [ -d "$CNEG/heatmaps/$d" ] || MISSING+=("heatmaps $CNEG/heatmaps/$d")
done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ABORT: missing inputs. Nothing was run." >&2
  printf '  !! %s\n' "${MISSING[@]}" >&2
  exit 1
fi

echo "### 1/2  re-selecting grasps ###"
python3 "$REPO/src/stage5/make_grasps.py" --data "$LASO" --split test \
    --heatmaps "$CNEG/heatmaps/pointrefer"    --out "$CNEG/grasps" \
    --pairs "${PAIRS_V1[@]}"
python3 "$REPO/src/stage5/make_grasps.py" --data "$LASO" --split test \
    --heatmaps "$CNEG/heatmaps/pointrefer_v3" --out "$CNEG/grasps_pr_v3" \
    --pairs "${PAIRS_V3[@]}"
python3 "$REPO/src/stage5/make_grasps.py" --data "$OPENAD_PKL" --split val \
    --data-format openad \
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
