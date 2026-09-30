#!/bin/bash
#SBATCH --job-name=selsens_geal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/selsens_geal_%j.out
# Runs independently of your SSH session. Uses the env's python by absolute
# path, so no conda activation is needed inside the batch job.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg
PY=$HOME/.conda/envs/cneg_metrics/bin/python3
PAIRS=$(find "$HOME/cneg-release" "$CNEG" -name cneg_pairs_test_v3.csv 2>/dev/null | head -1)
[ -n "$PAIRS" ] || { echo "cneg_pairs_test_v3.csv not found"; exit 1; }
echo "node $(hostname)  pairs $PAIRS  start $(date)"
"$PY" "$HOME/cneg-release/src/stage5/selector_sensitivity_run.py" \
    --data "$CNEG/data/LASO_dataset" --split test \
    --heatmaps "$CNEG/heatmaps/geal_v3" \
    --pairs "$PAIRS" --out "$CNEG/results/selector_sensitivity_geal"
echo "done $(date)"
