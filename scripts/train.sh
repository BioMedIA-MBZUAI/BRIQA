#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

DATA_DIR="${DATA_DIR:-/path/to/data}"
TRAIN_CSV="${TRAIN_CSV:-${DATA_DIR}/training.csv}"
VAL_CSV="${VAL_CSV:-/path/to/validation.csv}"
CLASS_NAME="${CLASS_NAME:-Distortion}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/results/${CLASS_NAME}}"
MODEL_NAME="${MODEL_NAME:-axis_densenet264}"
BACKBONE="${BACKBONE:-DenseNet264}"
BATCH_SIZE="${BATCH_SIZE:-4}"
N_EPOCH="${N_EPOCH:-100}"
ROTATE="${ROTATE:-0}"
RANDOM_SEED="${RANDOM_SEED:-0}"
BATCH_STRATEGY="${BATCH_STRATEGY:-standard}"

EXTRA_ARGS=()
if [[ "${USE_AUGMENTED_DATA:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--use_augmented_data)
fi
if [[ "${USE_WANDB:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--use_wandb)
fi

mkdir -p "${OUTPUT_DIR}"

exec "${PYTHON_BIN}" -m qc_pipeline.training \
  --data_dir "${DATA_DIR}" \
  --train_csv "${TRAIN_CSV}" \
  --val_csv "${VAL_CSV}" \
  --class_name "${CLASS_NAME}" \
  --rotate "${ROTATE}" \
  --n_epoch "${N_EPOCH}" \
  --batch_size "${BATCH_SIZE}" \
  --model_name "${MODEL_NAME}" \
  --output_dir "${OUTPUT_DIR}" \
  --backbone "${BACKBONE}" \
  --batch_strategy "${BATCH_STRATEGY}" \
  --random_seed "${RANDOM_SEED}" \
  "${EXTRA_ARGS[@]}"
