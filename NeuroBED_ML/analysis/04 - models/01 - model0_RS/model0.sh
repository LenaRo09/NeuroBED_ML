#!/bin/bash
#SBATCH --job-name=model1_singleMod
#SBATCH --output=logs/ml_model_%A_%a.out
#SBATCH --error=logs/ml_model_%A_%a.err
#SBATCH --ntasks=1
##SBATCH --array=0-9##2303
#SBATCH --cpus-per-task=4         # Request only 1 CPU core
#SBATCH --mem=16G                  # Minimal memory for basic testing
#SBATCH --time=10:00:00           # Just 10 minutes runtime
#SBATCH --partition=cpu          # Keep using standard CPU partition

# Load Anaconda and activate your environment
module load devel/miniforge
source activate NBenv

# Create log directory if it does not exists
mkdir ./logs

REAL_ID=$((SLURM_ARRAY_TASK_ID + 0))
# Set fixed seed so all array jobs use same random states
export GLOBAL_RANDOM_SEED=100

# Run Python script
python model0.py --job_id $REAL_ID
