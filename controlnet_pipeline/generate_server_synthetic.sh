#!/usr/bin/env bash
set -euo pipefail

UPLOAD_ROOT="${1:?Usage: $0 UPLOAD_ROOT MASK_ROOT OUTPUT_ROOT CLIENT...}"
MASK_ROOT="${2:?Usage: $0 UPLOAD_ROOT MASK_ROOT OUTPUT_ROOT CLIENT...}"
OUTPUT_ROOT="${3:?Usage: $0 UPLOAD_ROOT MASK_ROOT OUTPUT_ROOT CLIENT...}"
shift 3

if [ "$#" -eq 0 ]; then
  echo "At least one client name is required." >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_MODEL="${PROJECT_ROOT}/models/models_sd/stable-diffusion-v1-5"

python "${SCRIPT_DIR}/server_generate_synthetic.py" \
  --base-model "${BASE_MODEL}" \
  --upload-root "${UPLOAD_ROOT}" \
  --mask-root "${MASK_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --clients "$@" \
  --prompt "histopathology nuclei segmentation image, hematoxylin and eosin stain" \
  --negative-prompt "blur, low contrast, artifacts, text, watermark" \
  --samples-per-client 1000 \
  --resolution 512 \
  --save-resolution 1024 \
  --seed 1337 \
  --save-png
