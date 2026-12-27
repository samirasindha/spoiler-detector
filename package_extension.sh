#!/bin/bash
# Builds the zip to upload to the Chrome Web Store. Run after setup_extension.sh.
set -e
cd "$(dirname "$0")"
for f in extension/lib/transformers.min.js extension/lib/ort-wasm-simd-threaded.asyncify.wasm \
         extension/models/spoiler-minilm/onnx/model_quantized.onnx extension/spoiler_config.json extension/icons/icon128.png; do
  [ -f "$f" ] || { echo "Missing $f (run ./setup_extension.sh first)"; exit 1; }
done
VERSION=$(python3 -c "import json;print(json.load(open('extension/manifest.json'))['version'])")
OUT="spoiler-detector-$VERSION.zip"
rm -f "$OUT"
(cd extension && zip -qr "../$OUT" . -x "models/spoiler-minilm/onnx/model.onnx" -x "*.DS_Store")
echo "Built $OUT ($(du -h "$OUT" | cut -f1)). Upload this file in the Chrome Web Store developer dashboard."
unzip -l "$OUT" | tail -1
