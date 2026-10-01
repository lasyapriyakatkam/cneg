#!/bin/bash
#SBATCH --job-name=oa_roberta
#SBATCH --partition=rtx-batch
#SBATCH --gpus=1
#SBATCH --exclude=a0016
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/katkam_l_neu/cneg/logs/%x_%j.out
module purge && module load miniforge3 cuda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cneg_openad
export HF_HOME="/scratch/katkam_l_neu/.cache/huggingface"
cd /scratch/katkam_l_neu/cneg/grounders/openad
python3 -u train.py --config config/openad_pn2/abl_roberta.py \
  --work_dir /scratch/katkam_l_neu/cneg/runs/openad_abl_roberta --gpu 0
exit $?
