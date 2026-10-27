#!/bin/bash
#SBATCH --job-name=c1_qual
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
# Heatmaps + grasps for the qualitative thesis figures. Seed-0 models behind the main result:
# B1; B4 weight 10 and D1 lambda 5 = each method's safest setting within the 0.01 quality budget.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg HF_HOME=/scratch/katkam_l_neu/.cache/huggingface
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate cneg_laso
python3 $HOME/cneg-main/src/c1/qual_dump.py --classes knife,mug,bottle \
  --run B1=$HOME/c1_runs/frontier/B1/epoch_6.pt \
  --run B4=$HOME/c1_runs/frontier/B4_h10/epoch_6.pt \
  --run D1=$HOME/c1_runs/frontier/D1_lam5/epoch_6.pt
