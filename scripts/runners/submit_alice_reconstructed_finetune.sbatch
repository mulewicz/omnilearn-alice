#!/bin/bash
#SBATCH --job-name=alice-pet-ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_alice_pet_ft_%j.out
#SBATCH --error=logs/slurm_alice_pet_ft_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:?Set REPO_ROOT to the cluster copy of omnilearn-alice}"
CONDA_ENV="${CONDA_ENV:?Set CONDA_ENV to the TensorFlow/Keras environment name or path}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

export OMNILEARN_ROOT="$REPO_ROOT"
export TRAIN_DIR="$REPO_ROOT/data/qgml_reconstructed_577_balanced/train"
export VALIDATION_DIR="$REPO_ROOT/data/qgml_reconstructed_577/validation"
export PRETRAINED="$REPO_ROOT/checkpoints/PET_jetclass_8_local_layer_scale_token_baseline_all.weights.h5"
export LOG_DIR="$REPO_ROOT/logs"
export NORMALIZATION_FILE="$REPO_ROOT/data/qgml_reconstructed_577_balanced/alice_normalization.npz"
export BATCH="${BATCH:-256}"

cd "$REPO_ROOT"
bash scripts/runners/run_training_alice_reconstructed_balanced.sh
