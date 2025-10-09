#!/bin/bash

export PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

export PYTHON_BIN="${PYTHON_BIN:-python}"

# ---- Training configuration -------------------------------------------------
# Root directory containing training images and CSV splits.
export DATA_DIR="${DATA_DIR:-/abs/path/to/training/data}"

# CSV files describing the training/validation splits.
export TRAIN_CSV="${TRAIN_CSV:-${DATA_DIR}/training.csv}"
export VAL_CSV="${VAL_CSV:-${DATA_DIR}/validation.csv}"

# Model / experiment metadata.
export CLASS_NAME="${CLASS_NAME:-Distortion}"
export MODEL_NAME="${MODEL_NAME:-axis_densenet264}"
export BACKBONE="${BACKBONE:-DenseNet264}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/results/${CLASS_NAME}}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export N_EPOCH="${N_EPOCH:-100}"
export ROTATE="${ROTATE:-0}"
export RANDOM_SEED="${RANDOM_SEED:-0}"
export BATCH_STRATEGY="${BATCH_STRATEGY:-standard}" # or "rotating"

# Optional switches: set to 1 to enable.
export USE_AUGMENTED_DATA="${USE_AUGMENTED_DATA:-0}"
export USE_WANDB="${USE_WANDB:-0}"

# ---- Testing configuration --------------------------------------------------
export TEST_DATA_DIR="${TEST_DATA_DIR:-/abs/path/to/testing/data}"
export WEIGHT_DIR="${WEIGHT_DIR:-${OUTPUT_DIR}}"
export TEST_OUTPUT_DIR="${TEST_OUTPUT_DIR:-${WEIGHT_DIR}}"
