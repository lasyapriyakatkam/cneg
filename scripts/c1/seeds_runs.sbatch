#!/bin/bash
#SBATCH --job-name=c1_seeds
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --exclude=a0016
#SBATCH --array=0-24
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%A_%a.out
# Trade-off study, seeds (design doc section 16): seeds 1-2 at every setting, plus lambda 15 at seeds 0-2.
# v3 recipe, identical to frontier_runs.sbatch apart from --seed.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
NAMES=(B1_s1 B1_s2 B4_h0.3_s1 B4_h0.3_s2 B4_h1_s1 B4_h1_s2 B4_h3_s1 B4_h3_s2 B4_h10_s1 B4_h10_s2 B4_h30_s1 B4_h30_s2 D1_lam1_s1 D1_lam1_s2 D1_lam2_s1 D1_lam2_s2 D1_lam5_s1 D1_lam5_s2 D1_lam10_s1 D1_lam10_s2 D1_lam20_s1 D1_lam20_s2 D1_lam15 D1_lam15_s1 D1_lam15_s2)
ARMS=(B1 B1 B4 B4 B4 B4 B4 B4 B4 B4 B4 B4 D1 D1 D1 D1 D1 D1 D1 D1 D1 D1 D1 D1 D1)
LAMS=(1 1 1 1 1 1 1 1 1 1 1 1 1 1 2 2 5 5 10 10 20 20 15 15 15)
HAZ=(1 1 0.3 0.3 1 1 3 3 10 10 30 30 1 1 1 1 1 1 1 1 1 1 1 1 1)
SEEDS=(1 2 1 2 1 2 1 2 1 2 1 2 1 2 1 2 1 2 1 2 1 2 0 1 2)
i=$SLURM_ARRAY_TASK_ID
nvidia-smi -L | head -1
python3 $HOME/cneg-main/src/c1/train_c1.py --arm ${ARMS[$i]} --lam ${LAMS[$i]} --hazard-lam ${HAZ[$i]} --rbs 16 \
  --anchor-lam 20 --freeze-text --classes knife,mug,bottle --epochs 6 --seed ${SEEDS[$i]} \
  --out $HOME/c1_runs/frontier/${NAMES[$i]}
