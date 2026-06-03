#!/usr/bin/env bash
set -euo pipefail

CLIENT_NAME="${1:?Usage: $0 CLIENT_NAME CLIENT_ROOT WORK_ROOT [MAX_TRAIN_STEPS]}"
CLIENT_ROOT="${2:?Usage: $0 CLIENT_NAME CLIENT_ROOT WORK_ROOT [MAX_TRAIN_STEPS]}"
WORK_ROOT="${3:?Usage: $0 CLIENT_NAME CLIENT_ROOT WORK_ROOT [MAX_TRAIN_STEPS]}"
MAX_TRAIN_STEPS="${4:-10000}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BASE_MODEL="${PROJECT_ROOT}/models/models_sd/stable-diffusion-v1-5"
INIT_CONTROLNET="${PROJECT_ROOT}/models/models_sd/controlnet-seg"
DATASET_DIR="${WORK_ROOT}/client_${CLIENT_NAME}_dataset"
OUTPUT_DIR="${WORK_ROOT}/client_${CLIENT_NAME}_controlnet"

PROMPT="histopathology nuclei segmentation image, hematoxylin and eosin stain"

python "${SCRIPT_DIR}/prepare_controlnet_dataset.py" \
  --client-root "${CLIENT_ROOT}" \
  --output-dir "${DATASET_DIR}" \
  --prompt "${PROMPT}" \
  --resolution 512

accelerate launch "${SCRIPT_DIR}/train_controlnet.py" \
  --pretrained_model_name_or_path "${BASE_MODEL}" \
  --controlnet_model_name_or_path "${INIT_CONTROLNET}" \
  --variant fp16 \
  --output_dir "${OUTPUT_DIR}" \
  --train_data_dir "${DATASET_DIR}" \
  --image_column image \
  --conditioning_image_column conditioning_image \
  --caption_column text \
  --resolution 512 \
  --learning_rate 1e-5 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --gradient_checkpointing \
  --mixed_precision fp16 \
  --max_train_steps "${MAX_TRAIN_STEPS}" \
  --checkpointing_steps 1000 \
  --checkpoints_total_limit 2 \
  --report_to tensorboard \
  --seed 1337

echo "Trained ControlNet adapter: ${OUTPUT_DIR}"
