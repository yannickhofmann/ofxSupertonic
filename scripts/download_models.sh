#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADDON_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="${1:-$ADDON_ROOT/example_tts/bin/data/models}"
BASE_URL="https://huggingface.co/Supertone/supertonic-3/resolve/main"

download_file() {
  local relative_path="$1"
  local dest_root="$2"
  local dest_path="$dest_root/$relative_path"

  mkdir -p "$(dirname "$dest_path")"
  echo "Downloading $relative_path"
  curl -L --fail -o "$dest_path" "$BASE_URL/$relative_path?download=true"
}

echo "Preparing Supertonic models in $TARGET_DIR"
mkdir -p "$TARGET_DIR"

ONNX_DIR="$TARGET_DIR/onnx"
VOICE_DIR="$TARGET_DIR/voice_styles"

mkdir -p "$ONNX_DIR" "$VOICE_DIR"

download_file "onnx/tts.json" "$TARGET_DIR"
download_file "onnx/unicode_indexer.json" "$TARGET_DIR"
download_file "onnx/duration_predictor.onnx" "$TARGET_DIR"
download_file "onnx/text_encoder.onnx" "$TARGET_DIR"
download_file "onnx/vector_estimator.onnx" "$TARGET_DIR"
download_file "onnx/vocoder.onnx" "$TARGET_DIR"

# Minimal voice preset set for the example app, with one default male voice and a few alternatives.
download_file "voice_styles/M1.json" "$TARGET_DIR"
download_file "voice_styles/F1.json" "$TARGET_DIR"
download_file "voice_styles/M2.json" "$TARGET_DIR"
download_file "voice_styles/F2.json" "$TARGET_DIR"

echo "Models ready in $TARGET_DIR"
