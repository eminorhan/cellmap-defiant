#!/bin/bash

#SBATCH --account=stf218
#SBATCH --partition=batch-gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=64
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --time=24:00:00
#SBATCH --job-name=train_2D
#SBATCH --output=train_2D_%A_%a.out
#SBATCH --array=0

# activate venv
source /lustre/polis/stf218/scratch/emin/defiantvenv/bin/activate

# set misc env vars
export HF_HOME="/lustre/polis/stf218/scratch/emin/huggingface"
export HF_DATASETS_CACHE="/lustre/polis/stf218/scratch/emin/huggingface"
export TRITON_CACHE_DIR="/lustre/polis/stf218/scratch/emin/triton"
export PYTORCH_KERNEL_CACHE_PATH="/lustre/polis/stf218/scratch/emin/pytorch_kernel_cache"
export HF_HUB_OFFLINE=1
export GPUS_PER_NODE=8

# set network
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=3442

srun python -u train_2D.py

echo "Done"