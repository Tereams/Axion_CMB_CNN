#!/bin/bash

# --- SLURM JOB OPTIONS ---
#SBATCH --job-name=cmbz_pipeline
#SBATCH --output=slurm_output/cmbz_job_%j.out
#SBATCH --error=slurm_output/cmbz_job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --time=00:40:00
#SBATCH --partition=commons
#SBATCH --gres=gpu:1

# --- JOB SCRIPT ---
echo "Job started on $(hostname) at $(date)"
mkdir -p slurm_output

module load foss/2023b
module load CUDA/12.4.0
module load Miniforge3/24.11.3-0

source $(conda info --base)/etc/profile.d/conda.sh
conda activate cmbcnn_env

python main_train_Z.py