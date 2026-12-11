#!/bin/zsh
# One emotion at a time, yes/no, with the six definitions of the baseline prompt in the instructions (gpt-oss on this iMac).
# Runs the five emotions one after another (about 2.5 hours each); answers are cached, so running it again continues.
# While it runs it holds output/nightly/lock, so the 01:00 nightly repeat run skips that night instead of sharing gpt-oss.
#   run/run_one_emotion.sh                 all five      run/run_one_emotion.sh Confusion Surprise     only these
cd "$(dirname "$0")/.."
. run/env.sh
mkdir -p output/nightly
mkdir output/nightly/lock 2>/dev/null || { echo "nightly run is going (output/nightly/lock exists); not started"; exit 1; }
trap 'rmdir output/nightly/lock' EXIT
(( $# )) || set -- Curiosity Confusion Surprise Anxiety Enjoyment
for E in "$@"; do
  TAG=one_${E:l}_alldefs_oss; mkdir -p output/$TAG
  TARGET=$E DEFS=all TAG=$TAG ${=PY} -u tests/curiosity_test.py 2>&1 | tee -a output/$TAG/run.log
done
