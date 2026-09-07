#!/usr/bin/env bash
# Two gates that must BOTH pass before the fresh heatmaps replace the live ones.
#
# *** GATE B NEEDS A GPU (it re-dumps the positive control). Run this under
# *** the same srun/sbatch allocation as scripts/redump_corpora.sh.
#
#   srun --gres=gpu:1 --time=0:30:00 --pty bash
#   bash scripts/redump_verify.sh
#
# Gate A -- drift. Re-dumping rewrites __aff.npy and __gt.npy even though only
#   q_neg changed. If those moved, inference is not bit-reproducible across runs
#   and delta_f would shift on rows whose question never changed.
#
# Gate B -- determinism. The positive control sets q_aff == q_neg, so delta_f
#   must be EXACTLY 0.0. The existing corpus satisfies this on all 436 rows; if
#   a fresh dump does not, nothing downstream is trustworthy.
#
# Neither gate modifies anything. Merging is a separate, explicit step printed
# at the end.
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLD="$CNEG/heatmaps"; NEW="$CNEG/heatmaps_new"
# shellcheck source=scripts/_gpu_guard.sh
source "$(dirname "${BASH_SOURCE[0]}")/_gpu_guard.sh"
require_gpu "gate B (re-dumping the positive control)"

CONDA_BASE="$(conda info --base)"; source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate cneg_metrics

echo "############ GATE A: heatmap drift ############"
# PointRefer is bit-reproducible, so it is held to bit-identity.
#
# GEAL is NOT, by construction: its PointNet++ backbone draws the
# farthest-point-sampling start index with torch.randint
# (pointnet2_utils.py:75), so every forward pass downsamples a different
# subset. Two clean runs differ on 100% of rows. Bit-identity is the wrong
# test there and would fail a correct run, so those arms are checked on the
# derived statistics instead -- which is what the thesis actually reports.
# Ground truth must still be bit-identical in BOTH modes; it is read from the
# annotation file and never produced by the model.
fail=0
for n in pointrefer pointrefer_v3; do
  echo "--- $n (bit-identity) ---"
  python3 "$REPO/scripts/diff_heatmaps.py" "$OLD/$n" "$NEW/$n" || fail=1
done
for n in geal geal_v3 geal_unseen_v3; do
  echo "--- $n (statistics; per-point output is stochastic) ---"
  python3 "$REPO/scripts/diff_heatmaps.py" "$OLD/$n" "$NEW/$n" --stochastic || fail=1
done
[ $fail -eq 0 ] || { echo; echo "GATE A FAILED -- do not merge."; exit 1; }

echo
echo "############ GATE B: positive-control determinism ############"
PC_CSV="$CNEG/data/cneg_positive_control.csv"
python3 "$REPO/src/make_positive_control.py" --out "$PC_CSV"
conda deactivate; conda activate cneg_laso
require_torch_cuda cneg_laso
python3 "$REPO/src/dump/dump_heatmaps_laso.py" \
    --repo "$CNEG/grounders/LASO" \
    --ckpt "${LASO_CKPT:-$HOME/cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt}" \
    --data "$CNEG/data/LASO_dataset" --split test --n-groups 40 \
    --pairs "$PC_CSV" --out "$NEW/poscontrol"
conda deactivate; conda activate cneg_metrics
python3 "$REPO/src/run_eval.py" --heatmaps "$NEW/poscontrol" \
    --pairs "$PC_CSV" --out "$CNEG/results_pc"

python3 - "$CNEG/results_pc/per_pair.csv" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
bad = int((d.delta_f != 0.0).sum())
print(f"  delta_f == 0.0 exactly : {len(d)-bad}/{len(d)} rows")
print(f"  max |delta_f|          : {d.delta_f.abs().max():.3e}")
if bad:
    print("\n  !! q_aff == q_neg did NOT give delta_f == 0. Inference is")
    print("  !! nondeterministic; every measured delta_f includes that noise.")
    sys.exit(1)
PY

cat <<'MSG'

############ BOTH GATES PASSED ############
Merge, then re-score:

  mv $CNEG/heatmaps $CNEG/heatmaps_prefix
  mv $CNEG/heatmaps_new $CNEG/heatmaps
  bash scripts/regenerate_stage5.sh
  bash scripts/regenerate_results.sh
  python3 scripts/verify_regeneration.py --expect-changed
  python3 scripts/corpus_fix_tables.py > docs/snapshots/corpus_fix_AFTER.md
  diff docs/snapshots/corpus_fix_{BEFORE,AFTER}.md
MSG
