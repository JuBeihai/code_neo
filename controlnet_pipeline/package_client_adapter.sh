#!/usr/bin/env bash
set -euo pipefail

CLIENT_NAME="${1:?Usage: $0 CLIENT_NAME CONTROLNET_DIR UPLOAD_ROOT}"
CONTROLNET_DIR="${2:?Usage: $0 CLIENT_NAME CONTROLNET_DIR UPLOAD_ROOT}"
UPLOAD_ROOT="${3:?Usage: $0 CLIENT_NAME CONTROLNET_DIR UPLOAD_ROOT}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "${SCRIPT_DIR}/package_client_controlnet.py" \
  --client-name "${CLIENT_NAME}" \
  --controlnet-dir "${CONTROLNET_DIR}" \
  --upload-root "${UPLOAD_ROOT}"
