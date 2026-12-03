#!/bin/bash
#SBATCH --job-name=gru-gnn
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

# --- project and environment (adjust the paths) ---
cd ~/CS_433_Project_2
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smart_meters_test

# --- where the data and the results live (read by config.py) ---
export PRO_DIR=/scratch/$USER/<your folder>/processed
export RUNS_DIR=/scratch/$USER/<your folder>/runs

nvidia-smi
python train.py --batch_size 16 --epochs 40 --name gru-gnn-l40s "$@"