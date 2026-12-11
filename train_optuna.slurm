#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --job-name=smart_meter_tuning
#SBATCH --partition=l40s
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

# --- project and environment ---
cd ~/CS_433_Project_2
module purge
module load gcc python
source $HOME/venvs/smart_meters/bin/activate

# --- where the data and the results live (read by config.py) ---
export PRO_DIR=/scratch/$USER/data/processed
export RUNS_DIR=/scratch/$USER/runs
export PYTHONUNBUFFERED=1                                # log lines appear immediately
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less GPU memory fragmentation

echo "arguments: $@"
nvidia-smi
# the Optuna study database lives on scratch, next to the runs, so it survives between jobs
python train_optuna.py --storage "sqlite:///$RUNS_DIR/optuna.db" "$@"
