#!/bin/bash
#SBATCH --job-name=laso_train
#SBATCH --partition=rtx-batch
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
#SBATCH --error=/scratch/katkam_l_neu/cneg/logs/%x_%j.err
# Recovered from chat (PointRefer from-scratch run -> cneg_seen_ng40 checkpoint).

module purge
module load miniforge3 cuda
source "$(conda info --base)/etc/profile.d/conda.sh"   # ADDED: GOTCHAS, conda in batch jobs
conda activate cneg_laso
export HF_HOME="/scratch/katkam_l_neu/.cache/huggingface"

cd /scratch/katkam_l_neu/cneg/grounders/LASO

python3 -u train.py \
  -v cneg_seen_ng40 \
  --yaml config/config_seen.yaml \
  -gpu 0 \
  -n_groups 40 \
  -bs 32 \
  -epoch 50 \
  --name PointRefer \
  --save_dir runs/train/
rc=$?                                                   # ADDED: GOTCHAS, exit $rc

mkdir -p ~/cneg_ckpts
cp runs/train/PointRefer/*.pt ~/cneg_ckpts/ 2>/dev/null
ls -la ~/cneg_ckpts/
exit $rc                                                # ADDED
