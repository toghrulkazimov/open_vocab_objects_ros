#!/usr/bin/env bash
# Fetch the model weights into a cache folder and record their checksums.
# Usage: download_models.sh [FOLDER]    default: $OV_MODELS or ~/.cache/ov_objects
set -euo pipefail
DIR="${1:-${OV_MODELS:-$HOME/.cache/ov_objects}}"
URL=https://github.com/ultralytics/assets/releases/download/v8.4.0
mkdir -p "$DIR"; cd "$DIR"
for f in yoloe-26l-seg.pt yoloe-26x-seg.pt mobileclip2_b.ts; do
  [ -s "$f" ] || { curl -fL --retry 3 -sS -o "$f.part" "$URL/$f" && mv "$f.part" "$f"; }
done
python3 - "$DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("google/siglip2-base-patch16-224", local_dir=f"{sys.argv[1]}/siglip2-base-patch16-224",
                  allow_patterns=["*.json", "*.safetensors", "*.model"])
PY
sha256sum *.pt *.ts siglip2-base-patch16-224/*.safetensors | tee SHA256SUMS
