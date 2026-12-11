#!/bin/zsh
# One repeat of one example condition, for both models:  run/run_condition.sh tfidf 2   or   run/run_condition.sh random 3
#   tfidf N  -> TF-IDF examples (as the baseline), repeat N:      output/oss_tfidf_rN/, output/gemma_tfidf_rN/
#   random N -> one random coded clip per label, EE_SEED=N:       output/oss_random_sN/, output/gemma_random_sN/
# Repeat 1 already exists: output/oss_emotion_test, results/gemma_rerun_all111.json (tfidf);
# output/oss_random, output/gemma_random (random, seed 1). gpt-oss-120b (port 8083, always on) first, then Gemma 4 26B
# (port 8092, started here if needed and stopped at the end). Answers are cached per clip, so rerunning resumes.
# Prints ALL_DONE on success; exits non-zero otherwise.
cd "$(dirname "$0")/.."
MODE=$1; N=$2
case $MODE in
  tfidf)  O=oss_tfidf_r$N;  G=gemma_tfidf_r$N;  ENV=(EE_EXAMPLES=tfidf) ;;
  random) O=oss_random_s$N; G=gemma_random_s$N; ENV=(EE_EXAMPLES=random EE_SEED=$N) ;;
  *) echo "usage: $0 tfidf|random N"; exit 2 ;;
esac
. run/env.sh
mkdir -p output/$O output/$G
avail() { vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/1073741824}'; }
done111() { [[ -f output/$1/all111.json ]] && python3 -c "import json,sys;r=json.load(open(sys.argv[1]))['rows'];sys.exit(0 if len(r)==111 and all(x['pred_type']!='ERROR' for x in r) else 1)" output/$1/all111.json; }

for k in {1..30}; do curl -s -m 5 $OSS_HEALTH | grep -q ok && break; sleep 60; done
env $ENV TAG=$O ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee -a output/$O/run.log
done111 $O || { echo "gpt-oss run incomplete: $O"; exit 1; }

until (( $(avail) >= 33 )); do echo "$(date +%H:%M) waiting for RAM: $(avail) GB available, need 33" | tee -a output/$G/run.log; sleep 300; done
STARTED=0
if ! curl -s -m 5 $GEMMA_HEALTH | grep -q ok; then
  servers/local_llm/start.sh > output/$G/server.log 2>&1 &
  STARTED=$!
  for k in {1..60}; do curl -s -m 5 $GEMMA_HEALTH | grep -q ok && break; sleep 10; done
fi
env $ENV TAG=$G URL=$GEMMA_URL MODEL=$GEMMA_MODEL MAX_TOKENS=700 \
  ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee -a output/$G/run.log
(( STARTED )) && kill $STARTED && echo "gemma server stopped" | tee -a output/$G/run.log
done111 $G || { echo "Gemma run incomplete: $G"; exit 1; }
echo "ALL_DONE $MODE $N $(date '+%Y-%m-%d %H:%M')"
