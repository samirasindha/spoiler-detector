#!/bin/bash
# Builds the Chrome extension's model and libraries, then checks the browser code
# gives the same tokens and scores as Python. Run from the project folder.
set -e
cd "$(dirname "$0")"

echo "== 1/4 Export the model (ONNX + int8) and the slider table from dev"
python export_onnx.py

echo "== 2/4 Get transformers.js 4.3.2 and its WebAssembly runtime"
mkdir -p .jstools extension/lib
cd .jstools
[ -f package.json ] || echo '{"name":"jstools","private":true,"type":"module"}' > package.json
npm install --silent @huggingface/transformers@4.3.2
cp node_modules/@huggingface/transformers/dist/transformers.min.js ../extension/lib/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs ../extension/lib/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm ../extension/lib/
cd ..

echo "== 3/4 Python reference on 15 dev reviews"
PYTHONPATH=. python tools/make_reference.py extension/models/spoiler-minilm tools/reference.json

echo "== 4/4 Same reviews through the extension's JavaScript"
cp tools/parity_test.mjs extension/spoiler_core.js .jstools/
(cd .jstools && node parity_test.mjs ../extension/models/spoiler-minilm ../tools/reference.json ../extension/spoiler_config.json)
echo "Done. Load the 'extension' folder in Chrome (chrome://extensions, Developer mode, Load unpacked)."
