#!/bin/zsh
# Load local LLMs from the model folder (MODELS_DIR) fully into RAM (--load-mode none) and serve them
# with llama.cpp's OpenAI-compatible server (CPU only; this iMac is Intel + AMD GPU).
#
#   servers/serve_models.sh            # start all three
#   servers/serve_models.sh gemma      # start one: gemma | qwen | gptoss
#   servers/serve_models.sh stop       # stop all
#   servers/serve_models.sh mem        # show available RAM / model RAM / swap
#   servers/serve_models.sh watch      # start each model once downloaded; log RAM every 5 min
# A model is only started if (its size + RESERVE_GB) of RAM is available.
#
# Endpoints (OpenAI API):  http://127.0.0.1:<port>/v1/chat/completions
#   gemma  -> 8081  Gemma 4 26B-A4B-it Q4_0 + vision   (~16 GB RAM)
#   qwen   -> 8082  Qwen3-VL-30B-A3B-Instruct Q4_K_M + vision (~20 GB RAM)
#   gptoss -> 8083  gpt-oss-120b MXFP4, text only      (~64 GB RAM)

cd "$(dirname "$0")/.."; . run/env.sh
M=$MODELS_DIR
SERVER=$LLAMA_SERVER
LOGS=$M/logs
mkdir -p $LOGS
COMMON=(--host 127.0.0.1 --load-mode none -ngl 0 -t 6 -c 8192 --jinja)

RESERVE_GB=${RESERVE_GB:-16}   # always leave this much RAM for macOS and other apps

avail_gb() {  # free + inactive + speculative pages, in GB
  vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/1073741824}'
}

mem() {  # one-line memory summary
  local used=0 p
  for p in $(pgrep llama-server); do used=$((used + $(ps -o rss= -p $p))); done
  echo "RAM: available $(avail_gb) GB, llama-server total $((used/1048576)) GB, swap $(sysctl -n vm.swapusage | awk '{print $6}')"
}

start() {  # name port need_gb args...
  local name=$1 port=$2 need=$3; shift 3
  if lsof -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then echo "$name already on :$port"; return; fi
  local have=$(avail_gb)
  if (( have < need + RESERVE_GB )); then
    echo "NOT starting $name: needs ${need} GB + ${RESERVE_GB} GB reserve, only ${have} GB available"; return 1
  fi
  nohup $SERVER $COMMON --port $port --alias $name "$@" > $LOGS/$name.log 2>&1 &
  echo "$name starting on :$port (pid $!, log $LOGS/$name.log)"
}

gemma()  { start gemma  8081 17 -m $M/gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-Q4_0.gguf \
                             --mmproj $M/gemma-4-26B-A4B-it/mmproj-gemma-4-26B-A4B-it-Q8_0.gguf; }
qwen()   { start qwen   8082 21 -m $M/qwen3-vl-30b-a3b-instruct/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf \
                             --mmproj $M/qwen3-vl-30b-a3b-instruct/mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf; }
gptoss() { start gptoss 8083 66 -m $M/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf; }

case ${1:-all} in
  all)  gemma; qwen; gptoss ;;
  gemma|qwen|gptoss) $1 ;;
  stop) pkill -f "llama-server.*--alias (gemma|qwen|gptoss)" && echo stopped ;;
  mem)  mem ;;
  watch)  # start each model as soon as its file has finished downloading; log RAM every 5 min
    typeset -A port=(gemma 8081 qwen 8082 gptoss 8083)
    typeset -A file=(gemma $M/gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-Q4_0.gguf
                     qwen  $M/qwen3-vl-30b-a3b-instruct/Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf
                     gptoss $M/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf)
    n=0
    while true; do
      for name in gemma qwen gptoss; do
        if [ -f ${file[$name]} ] && ! lsof -iTCP:${port[$name]} -sTCP:LISTEN >/dev/null 2>&1 \
           && ! pgrep -f "alias $name" >/dev/null; then
          echo "$(date +%H:%M) $($name)"
        fi
      done
      (( n++ % 5 == 0 )) && echo "$(date +%H:%M) $(mem)"
      sleep 60
    done ;;
  *) echo "usage: $0 [all|gemma|qwen|gptoss|stop|mem|watch]"; exit 1 ;;
esac
