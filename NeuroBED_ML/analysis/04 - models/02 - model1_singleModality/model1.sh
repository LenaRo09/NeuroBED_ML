#!/bin/bash
#SBATCH --job-name=model1_singleMod
#SBATCH --output=logs/ml_model_%A_%a.out
#SBATCH --error=logs/ml_model_%A_%a.err
#SBATCH --ntasks=1
##SBATCH --array=0-9##2303
#SBATCH --cpus-per-task=2         # Request only 1 CPU core
#SBATCH --mem=4G                  # Minimal memory for basic testing
#SBATCH --time=12:00:00           # runtime
#SBATCH --partition=cpu          # Keep using standard CPU partition

# Load Anaconda and activate your environment
module load devel/miniforge
source activate NBenv

REAL_ID=$((SLURM_ARRAY_TASK_ID + 223))
# Set fixed seed so all array jobs use same random states
export GLOBAL_RANDOM_SEED=100

# Run Python script
python model1_noHPT.py --job_id $REAL_ID

#if [ "$REAL_ID" -eq 18 ]; then
    #python model1.py --job_id $REAL_ID
#fi




