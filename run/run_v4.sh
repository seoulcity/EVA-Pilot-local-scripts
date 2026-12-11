#!/bin/zsh
# Improved prompt (v4) on all 111 clips: gpt-oss-120b (port 8083) first, then Gemma 4 26B (port 8092, thinking off).
cd "$(dirname "$0")/.."
. run/env.sh
mkdir -p output/oss_v4 output/gemma_v4
EE_PROMPT=v4 TAG=oss_v4 ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee output/oss_v4/run.log
EE_PROMPT=v4 TAG=gemma_v4 URL=$GEMMA_URL MODEL=$GEMMA_MODEL MAX_TOKENS=700 \
  ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee output/gemma_v4/run.log
