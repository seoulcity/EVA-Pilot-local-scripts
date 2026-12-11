#!/bin/zsh
# Same as run_one_emotion.sh, but with Muse Glimmer on Joseph's MacBook Pro (through the SSH tunnel on localhost:1235):
# high reasoning, examples written into one user message (FLAT=1), about 5 hours per emotion. Cached; run again to continue.
#   run/run_one_emotion_glimmer.sh                 all five      run/run_one_emotion_glimmer.sh Confusion     only this one
cd "$(dirname "$0")/.."
. run/env.sh
(( $# )) || set -- Curiosity Confusion Surprise Anxiety Enjoyment
for E in "$@"; do
  TAG=one_${E:l}_alldefs_glimmer; mkdir -p output/$TAG
  env TARGET=$E DEFS=all TAG=$TAG URL=$GLIMMER_URL MODEL=$GLIMMER_MODEL REASONING=high \
      MAX_TOKENS=12000 FLAT=1 ${=PY} -u tests/curiosity_test.py 2>&1 | tee -a output/$TAG/run.log
done
