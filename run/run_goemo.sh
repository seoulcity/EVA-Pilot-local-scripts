#!/bin/zsh
# GoEmotions-example condition on all 111 clips: gpt-oss-120b (port 8083) first, then Gemma 4 26B (port 8092, thinking off).
cd "$(dirname "$0")/.."
. run/env.sh
mkdir -p output/goemo_oss output/goemo_gemma
TAG=goemo_oss ${=PY} -u tests/goemo_fewshot_test.py 2>&1 | tee output/goemo_oss/run.log
TAG=goemo_gemma URL=$GEMMA_URL MODEL=$GEMMA_MODEL MAX_TOKENS=700 \
  ${=PY} -u tests/goemo_fewshot_test.py 2>&1 | tee output/goemo_gemma/run.log
