#!/bin/bash
#SBATCH --job-name=cmp_geal_aff
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/cmp_geal_aff_%j.out
# F6 confirmation, step 2: compare the aff-heatmap rescore against the published GEAL
# GraspGen scores (same stems; counts rows whose selection-rule scores differ).
# Writes a text report only; no interpretation.
module purge; module load miniforge3 cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_metrics
export CNEG=/scratch/katkam_l_neu/cneg
OUT=$CNEG/results/graspgen_geal_aff/$(date +%F)
mkdir -p "$OUT"
python "$HOME/cneg_agent/cmp_aff.py" | tee "$OUT/compare_vs_graspgen_geal.txt"
rc=${PIPESTATUS[0]}
echo "done rc=$rc $(date)"
exit $rc
