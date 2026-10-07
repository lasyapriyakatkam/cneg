#!/bin/bash
#SBATCH --job-name=gg_geal_aff
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/gg_geal_aff_%j.out
# F6 confirmation: rescore GEAL knife pairs on the affirmative heatmaps (__aff.npy).
# CPU-only work; rtx-batch rejects jobs without a GPU request.
module purge; module load miniforge3 cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_metrics
export CNEG=/scratch/katkam_l_neu/cneg
OUT=$CNEG/results/graspgen_geal_aff/$(date +%F)
mkdir -p "$OUT"
python "$HOME/cneg-release/src/stage5/graspgen_score.py" \
    --proposals "$CNEG/grasps_graspgen" --heatmaps "$CNEG/heatmaps/geal_v3" \
    --heat-kind aff --out "$OUT"
rc=$?
echo "done rc=$rc $(date)"
exit $rc
