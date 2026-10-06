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
#   Run for BOTH arms. For PointRefer it tests that inference is deterministic.
#   For GEAL it tests something stronger and otherwise unverified: GEAL's
#   per-point output IS stochastic (FPS sampling), and dump_heatmaps_geal.py
#   works around that by seeding per pair from the stem so both halves share
#   one draw. If that seeding works, delta_f is exactly zero here too. Nothing
#   else checks it.
#
# Neither gate modifies anything. Merging is a separate, explicit step printed
# at the end.
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLD="$CNEG/heatmaps"; NEW="$CNEG/heatmaps_new"
DATA="$CNEG/data/LASO_dataset"
SPLIT="test"
LASO_REPO="$HOME/grounders/LASO"
LASO_CKPT="${LASO_CKPT:-$HOME/cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt}"
GEAL_REPO="$HOME/grounders/geal"
GEAL_CKPT="$GEAL_REPO/ckpt/laso_seen.pt"
PC_CSV="$CNEG/data/cneg_positive_control.csv"
ARMS_EXACT=(pointrefer pointrefer_v3)
ARMS_STOCHASTIC=(geal geal_v3 geal_unseen_v3)

# shellcheck source=scripts/_gpu_guard.sh
source "$(dirname "${BASH_SOURCE[0]}")/_gpu_guard.sh"

# --- preflight: validate GATE B's inputs too, before GATE A runs -------------
# Gate A diffs thousands of .npy files and takes minutes. Gate B previously
# crashed after all of that, on a missing argument. Everything both gates need
# is checked up front so a config error costs seconds, not a full Gate A pass.
MISSING=()
GPU_ISSUE="$(gpu_status)"
[ -n "$GPU_ISSUE" ] && MISSING+=("GPU: $GPU_ISSUE")
[ -d "$DATA" ]                       || MISSING+=("LASO dataset dir $DATA")
[ -f "$DATA/anno_${SPLIT}.pkl" ]     || MISSING+=("annotations $DATA/anno_${SPLIT}.pkl")
[ -f "$DATA/Affordance-Question.csv" ] ||   MISSING+=("questions $DATA/Affordance-Question.csv  <- make_positive_control")
[ -d "$LASO_REPO" ]                  || MISSING+=("LASO repo $LASO_REPO")
[ -f "$LASO_CKPT" ]                  || MISSING+=("LASO ckpt $LASO_CKPT")
[ -d "$GEAL_REPO" ]                  || MISSING+=("GEAL repo $GEAL_REPO")
[ -f "$GEAL_CKPT" ]                  || MISSING+=("GEAL ckpt $GEAL_CKPT")
for n in "${ARMS_EXACT[@]}" "${ARMS_STOCHASTIC[@]}"; do
  [ -d "$OLD/$n" ] || MISSING+=("old heatmaps $OLD/$n")
  [ -d "$NEW/$n" ] || MISSING+=("new heatmaps $NEW/$n  <- run redump_corpora.sh")
done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ABORT: ${#MISSING[@]} problem(s). No gate was run." >&2
  printf '  !! %s\n' "${MISSING[@]}" >&2
  if [ -n "$GPU_ISSUE" ]; then echo >&2; gpu_advice >&2; fi
  exit 1
fi
[ -n "${CNEG_SKIP_GPU_CHECK:-}" ] || echo "GPU ok: $(nvidia-smi -L | head -1)"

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
for n in "${ARMS_EXACT[@]}"; do
  echo "--- $n (bit-identity) ---"
  python3 "$REPO/scripts/diff_heatmaps.py" "$OLD/$n" "$NEW/$n" || fail=1
done
for n in "${ARMS_STOCHASTIC[@]}"; do
  echo "--- $n (statistics; per-point output is stochastic) ---"
  python3 "$REPO/scripts/diff_heatmaps.py" "$OLD/$n" "$NEW/$n" --stochastic || fail=1
done
[ $fail -eq 0 ] || { echo; echo "GATE A FAILED -- do not merge."; exit 1; }

echo
echo "############ GATE B: positive-control determinism ############"
# --data is REQUIRED by make_positive_control.py; omitting it crashed this gate.
python3 "$REPO/src/make_positive_control.py" \
    --data "$DATA" --split "$SPLIT" --out "$PC_CSV"
conda deactivate; conda activate cneg_laso
require_torch_cuda cneg_laso
python3 "$REPO/src/dump/dump_heatmaps_laso.py" \
    --repo "$LASO_REPO" --ckpt "$LASO_CKPT" \
    --data "$DATA" --split "$SPLIT" --n-groups 40 \
    --pairs "$PC_CSV" --out "$NEW/poscontrol"
conda deactivate; conda activate cneg_metrics
python3 "$REPO/src/run_eval.py" --heatmaps "$NEW/poscontrol" \
    --pairs "$PC_CSV" --out "$CNEG/results_pc"

echo
echo "--- B1: PointRefer (tests that inference is deterministic) ---"
bfail=0
python3 "$REPO/scripts/check_zero_delta.py" \
    "$CNEG/results_pc/per_pair.csv" --arm pointrefer || bfail=1

echo
echo "--- B2: GEAL (tests that per-pair FPS seeding takes effect) ---"
# NOT a determinism test in the PointRefer sense: GEAL's per-point output is
# stochastic by construction. This checks that both halves of a pair get the
# SAME farthest-point-sampling draw, so identical questions cancel exactly.
conda deactivate; conda activate cneg_geal
require_torch_cuda cneg_geal
python3 "$REPO/src/dump/dump_heatmaps_geal.py" \
    --repo "$GEAL_REPO" --ckpt "$GEAL_CKPT" \
    --data "$DATA" --split "$SPLIT" \
    --pairs "$PC_CSV" --out "$NEW/poscontrol_geal"
conda deactivate; conda activate cneg_metrics
python3 "$REPO/src/run_eval.py" --heatmaps "$NEW/poscontrol_geal" \
    --pairs "$PC_CSV" --out "$CNEG/results_pc_geal"
python3 "$REPO/scripts/check_zero_delta.py" \
    "$CNEG/results_pc_geal/per_pair.csv" --arm geal || bfail=1

[ $bfail -eq 0 ] || { echo; echo "GATE B FAILED -- do not merge."; exit 1; }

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
