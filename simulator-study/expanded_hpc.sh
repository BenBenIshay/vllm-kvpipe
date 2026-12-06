#!/bin/bash
#SBATCH --partition=amd
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

runtime=${SIM_RUNTIME:-"$HOME/heterokv-simulator"}
study=${SLURM_SUBMIT_DIR:-"$(pwd)"}
apptainer exec --cleanenv --bind "$HOME" --env "SLURM_JOB_ID=$SLURM_JOB_ID" \
    "$runtime/astra-micro2024.sif" "$runtime/pyenv/bin/python" \
    "$study/expanded_matrix.py" --upstream "$runtime/LLMServingSim" \
    --work "$runtime/replays/$SLURM_JOB_ID" --results "$study/results" --workers "$SLURM_CPUS_PER_TASK"
