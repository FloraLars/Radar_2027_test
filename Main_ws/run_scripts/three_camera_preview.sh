#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
exec python ../Tools_ws/src/three_camera_preview/three_camera_preview.py \
  --config "${1:-config/params.yaml}" \
  --device_config "${2:-config/device.yaml}"
