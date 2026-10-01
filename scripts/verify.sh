#!/bin/bash
#SBATCH --job-name=cneg_verify
#SBATCH --partition=rtx-devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
export CNEG=/scratch/katkam_l_neu/cneg
cd $HOME/cneg-release
bash scripts/redump_verify.sh
exit $?
