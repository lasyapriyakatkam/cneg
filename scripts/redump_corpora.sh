#!/usr/bin/env bash
# Re-dump every LASO-schema heatmap set after the corpus fixes:
#   * negate() preserves the sentence register (342 v3 rows had "., but not X?")
#   * `tip` -> `blade` for stab, `screen` -> `hinge` for mug's control
#
# Both change q_neg, so the negated heatmaps must be recomputed.
#
# *** THIS STEP NEEDS A GPU. It must run under srun or sbatch. ***
# On a login node the dumper does not error -- it hangs. A preflight now
# aborts instead, but request the allocation first:
#
#   srun --gres=gpu:1 --time=1:30:00 --pty bash
#   bash scripts/redump_corpora.sh
#
# or:
#
#   sbatch --gres=gpu:1 --time=1:30:00 scripts/redump_corpora.sh
#
# Budget ~30-45 min for all five arms.
#
# Dumps into a FRESH tree ($CNEG/heatmaps_new) and does NOT touch the live one.
# Merging happens only after scripts/diff_heatmaps.py and the positive-control
# gate both pass -- see scripts/redump_verify.sh. Re-dumping rewrites __aff.npy
# and __gt.npy even though only q_neg changed; if inference is not
# bit-reproducible across runs the affirmative drifts and delta_f moves on rows
# whose question never changed, which would look exactly like a real effect.
#
# EACH ARM NEEDS ITS OWN CONDA ENV. GEAL pins transformers<4.50 (v5 removed
# batch_encode_plus); PointRefer/LASO does not. A single-env loop cannot work,
# so the env is activated per arm below.
set -euo pipefail

CNEG="${CNEG:-/scratch/katkam_l_neu/cneg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
B="$REPO/benchmark"
OUT="$CNEG/heatmaps_new"
DATA="$CNEG/data/LASO_dataset"

# --- repos, checkpoints, envs -------------------------------------------------
LASO_REPO="$CNEG/grounders/LASO"
LASO_CKPT="${LASO_CKPT:-$HOME/cneg_ckpts/best_model-cneg_seen_ng40_at_8.24_3.6.37.pt}"
LASO_ENV="cneg_laso"

GEAL_REPO="$CNEG/grounders/geal"
GEAL_CKPT_SEEN="$GEAL_REPO/ckpt/laso_seen.pt"
GEAL_CKPT_UNSEEN="$GEAL_REPO/ckpt/laso_unseen.pt"
GEAL_ENV="cneg_geal"

# --- corpora ------------------------------------------------------------------
# v2 is RETIRED. It was the control-word fix to v1; once `tip` is corrected the
# two are byte-identical, so carrying both is a duplicate with no benefit.
PAIRS_V1=( "$B/cneg_pairs_test.csv" "$B/cneg_pairs_typeBD.csv" )
PAIRS_V3=( "$B/cneg_pairs_test_v3.csv" )

# --- preflight ----------------------------------------------------------------
# shellcheck source=scripts/_gpu_guard.sh
source "$(dirname "${BASH_SOURCE[0]}")/_gpu_guard.sh"

MISSING=()
GPU_ISSUE="$(gpu_status)"
[ -n "$GPU_ISSUE" ] && MISSING+=("GPU: $GPU_ISSUE")
[ -d "$DATA" ]        || MISSING+=("LASO dataset $DATA")
[ -d "$LASO_REPO" ]   || MISSING+=("LASO repo $LASO_REPO")
[ -f "$LASO_CKPT" ]   || MISSING+=("LASO ckpt $LASO_CKPT")
[ -d "$GEAL_REPO" ]   || MISSING+=("GEAL repo $GEAL_REPO")
[ -f "$GEAL_CKPT_SEEN" ]   || MISSING+=("GEAL seen ckpt $GEAL_CKPT_SEEN")
[ -f "$GEAL_CKPT_UNSEEN" ] || MISSING+=("GEAL unseen ckpt $GEAL_CKPT_UNSEEN")
for f in "${PAIRS_V1[@]}" "${PAIRS_V3[@]}"; do
  [ -f "$f" ] || MISSING+=("corpus $f  (run step 1: rebuild the corpora)")
done
if [ ${#MISSING[@]} -gt 0 ]; then
  echo "ABORT: ${#MISSING[@]} problem(s). Nothing was run." >&2
  printf '  !! %s\n' "${MISSING[@]}" >&2
  if [ -n "$GPU_ISSUE" ]; then echo >&2; gpu_advice >&2; fi
  exit 1
fi
[ -n "${CNEG_SKIP_GPU_CHECK:-}" ] || echo "GPU ok: $(nvidia-smi -L | head -1)"

# conda is not on PATH in a non-interactive shell until this is sourced.
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

mkdir -p "$OUT"
t0=$SECONDS

# --pairs takes ONE file in both dumpers, so a corpus split across several
# files is dumped with one run per file into the SAME output directory. That is
# how the 848-row set was originally built (A/C from cneg_pairs_test.csv, B/D
# from the no-hint corpus) and it is safe here because:
#   * the stem is {shape_id}__{target}-{forbidden}-{pair_type}-q{idx}, and
#     pair_type differs between the files, so no stem can collide -- verified
#     against the existing corpus, 848 stems, zero duplicates;
#   * both dumpers do out.mkdir(parents=True, exist_ok=True) and never clear
#     the directory, so a later run adds to an earlier one.
# The conda env is activated once per ARM, not once per file.

dump_laso () {  # dump_laso <name> <pairs...>
  local name="$1"; shift
  conda activate "$LASO_ENV"
  require_torch_cuda "$LASO_ENV"
  for pairs in "$@"; do
    echo "=== [$LASO_ENV] $name <- $(basename "$pairs") ==="
    python3 "$REPO/src/dump/dump_heatmaps_laso.py" \
        --repo "$LASO_REPO" --ckpt "$LASO_CKPT" --data "$DATA" \
        --split test --n-groups 40 --pairs "$pairs" --out "$OUT/$name"
  done
  conda deactivate
}

dump_geal () {  # dump_geal <name> <ckpt> <pairs...>
  local name="$1" ckpt="$2"; shift 2
  conda activate "$GEAL_ENV"
  require_torch_cuda "$GEAL_ENV"
  for pairs in "$@"; do
    echo "=== [$GEAL_ENV] $name <- $(basename "$pairs") ==="
    python3 "$REPO/src/dump/dump_heatmaps_geal.py" \
        --repo "$GEAL_REPO" --ckpt "$ckpt" --data "$DATA" \
        --split test --pairs "$pairs" --out "$OUT/$name"
  done
  conda deactivate
}

dump_laso pointrefer     "${PAIRS_V1[@]}"
dump_laso pointrefer_v3  "${PAIRS_V3[@]}"

dump_geal geal           "$GEAL_CKPT_SEEN"   "${PAIRS_V1[@]}"
dump_geal geal_v3        "$GEAL_CKPT_SEEN"   "${PAIRS_V3[@]}"
dump_geal geal_unseen_v3 "$GEAL_CKPT_UNSEEN" "${PAIRS_V3[@]}"

echo
echo "dumped 5 arms into $OUT in $(( (SECONDS - t0) / 60 )) min"
echo "NOTHING has been merged. Next:"
echo "  bash scripts/redump_verify.sh"
