#!/bin/bash
#SBATCH --partition=amd
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

family=${1:?pass a100, a100_memory, or gh200}
runtime=${SIM_RUNTIME:-"$HOME/heterokv-simulator"}
study=${SLURM_SUBMIT_DIR:-"$(pwd)"}
work="$runtime/replays/$SLURM_JOB_ID"
mkdir -p "$work"
apptainer exec --cleanenv --bind "$HOME" --env "SLURM_JOB_ID=$SLURM_JOB_ID" \
    "$runtime/astra-micro2024.sif" "$runtime/pyenv/bin/python" \
    "$study/run_study.py" "$family" --upstream "$runtime/LLMServingSim" \
    --work "$work" --results "$study/results" --workers "$SLURM_CPUS_PER_TASK"
