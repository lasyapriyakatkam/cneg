#!/bin/bash
#SBATCH --job-name=c1_prop
#SBATCH --partition=rtx-batch,rtx-devel
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=a0016
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
# GraspGen proposals for Candidate 1 training (train) and tuning (val) shapes. Resumable.
set -euo pipefail
export CNEG=/scratch/katkam_l_neu/cneg
G=$HOME/.conda/envs/graspgen; export PATH=$G/bin:$PATH
CLASSES=bag,bottle,bowl,earphone,faucet,hat,knife,mug,scissors,vase
echo "node $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)  start $(date)"
for SPLIT in val train; do
  "$G/bin/python" $HOME/cneg-main/src/stage5/graspgen_propose.py --repo $HOME/cneg-main \
    --data $CNEG/data/LASO_dataset --split $SPLIT --from-anno $CLASSES \
    --gripper-config $CNEG/models/GraspGenModels/checkpoints/graspgen_franka_panda.yml \
    --out $HOME/cneg_grasps/$SPLIT
  echo "$SPLIT done $(date): $(ls $HOME/cneg_grasps/$SPLIT/*__grasps.npy | wc -l) shapes"
done
