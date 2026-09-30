#!/bin/bash
#SBATCH --job-name=gg_propose
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/gg_propose_%j.out
# rtx-batch only: the build targets sm_120 (RTX PRO 6000); B200 is sm_100.
# Resumable -- shapes whose proposals already exist are skipped.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg
G=$HOME/.conda/envs/graspgen
export PATH=$G/bin:$PATH
PAIRS=$(find "$HOME/cneg-release" "$CNEG" -name cneg_pairs_test_v3.csv 2>/dev/null | head -1)
[ -n "$PAIRS" ] || { echo "cneg_pairs_test_v3.csv not found"; exit 1; }
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  start $(date)"
"$G/bin/python" "$HOME/cneg-release/src/stage5/graspgen_propose.py" \
    --data "$CNEG/data/LASO_dataset" --split test \
    --heatmaps "$CNEG/heatmaps/pointrefer_v3" --pairs "$PAIRS" \
    --gripper-config "$CNEG/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml" \
    --out "$CNEG/grasps_graspgen"
echo "done $(date)"
