#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --job-name=smart_meter_imputation
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

# --- project and environment (adjust the paths) ---
cd ~/CS_433_Project_2
module purge
module load gcc python                        
source $HOME/venvs/smart_meters/bin/activate

# --- where the data and the results live (read by config.py) ---
export PRO_DIR=/scratch/$USER/data/processed
export RUNS_DIR=/scratch/$USER/runs
export PYTHONUNBUFFERED=1

nvidia-smi
python train.py "$@"