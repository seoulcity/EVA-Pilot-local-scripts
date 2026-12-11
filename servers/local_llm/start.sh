#!/bin/sh
# llama-server on 127.0.0.1:8092 (thinking off). MODEL, THREADS and GPU_LAYERS can be overridden.
cd "$(dirname "$0")"
exec ./llama.cpp/build/bin/llama-server -m "${MODEL:-models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf}" \
  --host 127.0.0.1 --port 8092 -c 8192 -t "${THREADS:-6}" -ngl "${GPU_LAYERS:-0}" -np 1 --jinja --reasoning-budget 0
