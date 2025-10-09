#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

DATA_DIR="${TEST_DATA_DIR:-/path/to/test/data}"
CLASS_NAME="${CLASS_NAME:-Distortion}"
MODEL_NAME="${MODEL_NAME:-axis_densenet264}"
BACKBONE="${BACKBONE:-DenseNet264}"
WEIGHT_DIR="${WEIGHT_DIR:-${PROJECT_DIR}/results/${CLASS_NAME}}"
OUTPUT_DIR="${TEST_OUTPUT_DIR:-${WEIGHT_DIR}}"
RANDOM_SEED="${RANDOM_SEED:-0}"

mkdir -p "${OUTPUT_DIR}"

exec "${PYTHON_BIN}" -m qc_pipeline.testing \
  --data_dir "${DATA_DIR}" \
  --class_name "${CLASS_NAME}" \
  --model_name "${MODEL_NAME}" \
  --backbone "${BACKBONE}" \
  --weight_dir "${WEIGHT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --random_seed "${RANDOM_SEED}"
