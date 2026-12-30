#!/bin/bash
# Fetch llama.cpp at the commit the patch was made against, add the hunch architecture,
# and build the tools. Run from the repository root:  bash llama.cpp/build.sh
set -euo pipefail
COMMIT=1c95548
DIR=third_party/llama.cpp
if [ ! -d "$DIR" ]; then
  git clone https://github.com/ggml-org/llama.cpp.git "$DIR"
  git -C "$DIR" checkout -q "$COMMIT"
fi
if git -C "$DIR" apply --check ../../llama.cpp/hunch.patch 2>/dev/null; then
  git -C "$DIR" apply ../../llama.cpp/hunch.patch
  echo "applied hunch.patch"
else
  echo "hunch.patch already applied (or does not apply cleanly)"
fi
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$DIR/build" -j --target llama-cli llama-simple llama-tokenize llama-quantize llama-bench
echo "tools in $DIR/build/bin"
