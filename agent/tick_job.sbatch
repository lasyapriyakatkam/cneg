#!/bin/bash -l
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/home/katkam_l_neu/cneg_agent/tickjob_%x_%j.out
exec /home/katkam_l_neu/cneg-release/agent/tick.sh
