#!/bin/sh
# One-time setup of the local model: build llama.cpp's llama-server and download Gemma 4 26B-A4B (17 GB).
# Needs git, a C++ compiler (Xcode Command Line Tools) and cmake (pip install cmake works).
set -e
cd "$(dirname "$0")"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
# GGML_METAL=OFF keeps everything on the CPU. On an Intel Mac with an AMD GPU, try ON and compare speed.
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_METAL=${METAL:-OFF} \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build llama.cpp/build --target llama-server -j
mkdir -p models
MODEL=gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
[ -f models/$MODEL ] || curl -L -C - -o models/$MODEL "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/$MODEL"
echo "done. start the server with servers/local_llm/start.sh"
