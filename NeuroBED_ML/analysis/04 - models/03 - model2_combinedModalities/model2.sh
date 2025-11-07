#!/bin/bash
#SBATCH --job-name=model1_singleMod
#SBATCH --output=logs/ml_model_%A_%a.out
#SBATCH --error=logs/ml_model_%A_%a.err
#SBATCH --ntasks=1
##SBATCH --array=0-9##2303
#SBATCH --cpus-per-task=2         # Request only 1 CPU core
#SBATCH --mem=4G                  # Minimal memory for basic testing
#SBATCH --time=10:00:00           # 50 hours runtime to be sure
#SBATCH --partition=cpu         # Keep using standard CPU partition

# Load Anaconda and activate your environment
#module load devel/miniforge
#source activate NBenv

#REAL_ID=$((SLURM_ARRAY_TASK_ID + 2001))
# Set fixed seed so all array jobs use same random states
#export GLOBAL_RANDOM_SEED=100

# Run Python script
#python model2_noHPT.py --job_id $REAL_ID



# --- env ---
module load devel/miniforge
source activate NBenv

# IDs extracted from the first column of model1_configs.xlsx
# where modality in {MRI, task_fMRI_spec, task_fMRI_neu}
ids2run=(312 )


REAL_ID=$((SLURM_ARRAY_TASK_ID + 312))
export GLOBAL_RANDOM_SEED=100

# Only run if REAL_ID is in ids2run; otherwise exit quickly
if [[ " ${ids2run[*]} " =~ " ${REAL_ID} " ]]; then
  echo "[${REAL_ID}] Running model2_noHPT.py"
  python model2_noHPT.py --job_id "$REAL_ID"
else
  echo "[${REAL_ID}] Skipping (modality not selected)"
  exit 0
fi
