#!/bin/zsh
# Download the local LLMs to the model folder (MODELS_DIR) without hogging the network or the Mac:
#  - one plain HTTPS connection per file (curl), capped at LIMIT (default 10 MB/s)
#  - resumes where it stopped (-C -), so a dropped connection never restarts a file
#  - runs at low CPU priority (nice); not taskpolicy -b, which throttled the network ~7x here
#  - keeps the Mac awake while it runs
#
#   servers/download_models.sh                 # default 10 MB/s cap
#   LIMIT=5M servers/download_models.sh        # gentler
cd "$(dirname "$0")/.."; . run/env.sh
M=$MODELS_DIR
LIMIT=${LIMIT:-10M}
cd $M || exit 1
caffeinate -i -s -w $$ &

get() {  # repo file dir
  local url="https://huggingface.co/$1/resolve/main/$2" out="$3/$2"
  mkdir -p "$3"
  if [ -f "$out" ]; then echo "$(date '+%H:%M') have $out"; return 0; fi
  for i in $(seq 1 200); do
    echo "$(date '+%H:%M') get $2 (try $i)"
    nice -n 10 curl -fL --retry 5 --retry-delay 10 -C - --limit-rate $LIMIT \
      -o "$out.part" "$url" && { mv "$out.part" "$out"; echo "$(date '+%H:%M') OK $2"; return 0; }
    sleep 30
  done
  echo "FAILED $2"; return 1
}

get ggml-org/gemma-4-26B-A4B-it-GGUF      gemma-4-26B-A4B-it-Q4_0.gguf             gemma-4-26B-A4B-it
get ggml-org/gemma-4-26B-A4B-it-GGUF      mmproj-gemma-4-26B-A4B-it-Q8_0.gguf      gemma-4-26B-A4B-it
get Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF   mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf qwen3-vl-30b-a3b-instruct
get Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF   Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf     qwen3-vl-30b-a3b-instruct
get ggml-org/gpt-oss-120b-GGUF            gpt-oss-120b-MXFP4.gguf                  gpt-oss-120b
echo "$(date '+%H:%M') ALL_DONE"
