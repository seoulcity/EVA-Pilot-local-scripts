#!/bin/zsh
# Random-example comparison (EE_EXAMPLES=random): the same clips, prompt and settings as the baseline,
# but the six examples are one random coded clip per label (five emotions and NULL) instead of the
# TF-IDF nearest clips. gpt-oss-120b (port 8083, always on) first, then Gemma 4 26B (port 8092,
# thinking off; started here and stopped at the end). Answers are cached per clip, so rerunning resumes.
cd "$(dirname "$0")/.."
. run/env.sh
mkdir -p output/oss_random output/gemma_random
EE_EXAMPLES=random EE_SEED=1 TAG=oss_random ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee -a output/oss_random/run.log

avail() { vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/1073741824}'; }
until (( $(avail) >= 33 )); do echo "$(date +%H:%M) waiting for RAM: $(avail) GB available, need 33" | tee -a output/gemma_random/run.log; sleep 300; done
STARTED=0
if ! curl -s -m 5 $GEMMA_HEALTH | grep -q ok; then
  servers/local_llm/start.sh > output/gemma_random/server.log 2>&1 &
  STARTED=$!
  for k in {1..60}; do curl -s -m 5 $GEMMA_HEALTH | grep -q ok && break; sleep 10; done
fi
EE_EXAMPLES=random EE_SEED=1 TAG=gemma_random URL=$GEMMA_URL MODEL=$GEMMA_MODEL MAX_TOKENS=700 \
  ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee -a output/gemma_random/run.log
(( STARTED )) && kill $STARTED && echo "gemma server stopped" | tee -a output/gemma_random/run.log
echo "ALL_DONE $(date '+%Y-%m-%d %H:%M')" | tee -a output/gemma_random/run.log
