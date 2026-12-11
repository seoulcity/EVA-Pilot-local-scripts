#!/bin/zsh
# Design-choice checks for the baseline, gpt-oss-120b on this iMac, the 91 clips with WER <= 30% (added 2026-12-11).
# Each condition changes one thing in the baseline (first prompt + 6 TF-IDF examples); answers are cached, so rerunning resumes.
#   manual_tfidf   the whole coding manual as instructions, 6 TF-IDF examples       output/abl_manual_tfidf/
#   summary_tfidf  a summary of the manual as instructions, 6 TF-IDF examples       output/abl_summary_tfidf/
#   manual_none    the whole coding manual, no examples                             output/abl_manual_none/
#   summary_none   the summary of the manual, no examples                           output/abl_summary_none/
#   none           first prompt, no examples                                        output/abl_none/
#   fixed          first prompt, the same 11 examples for every clip                output/abl_fixed/
#   v2             earlier instructions (v2), 6 TF-IDF examples                     output/abl_v2/
# The manual is about 10,000 tokens, more than the server's usual 8,192-token context. While this script runs it stops
# the always-on service (com.elevate.gptoss) and serves the same model on the same port with a 20,480-token context;
# it starts the service again at the end, also when it is interrupted.
#   run/run_ablation.sh                      manual_none summary_none none fixed v2 (the two *_tfidf conditions only when named)
#   run/run_ablation.sh none fixed           only these
cd "$(dirname "$0")/.."
. run/env.sh
PL=$HOME/Library/LaunchAgents/com.elevate.gptoss.plist
SRV=$LLAMA_SERVER
waitok() { for k in {1..120}; do curl -s -m 5 127.0.0.1:8083/health | grep -q '"ok"' && return 0; sleep 10; done; echo "server not ready"; return 1; }
run() {  # tag, then env settings
  local tag=$1; shift; mkdir -p output/$tag
  echo "$(date '+%F %T') START $tag"
  env EE_SET=low TAG=$tag "$@" ${=PY} -u tests/oss_emotion_test.py 2>&1 | tee -a output/$tag/run.log
}
BIG=0
restore() {
  [[ $BIG != 0 ]] && kill $BIG 2>/dev/null && sleep 8
  BIG=0
  launchctl print gui/$(id -u)/com.elevate.gptoss >/dev/null 2>&1 || launchctl bootstrap gui/$(id -u) $PL
}
trap restore EXIT
trap 'restore; exit 130' INT TERM HUP
(( $# )) || set -- manual_none summary_none none fixed v2
BIG=$(pgrep -f "llama-server.*--port 8083.*-c 20480" | head -1)   # reuse a large-context server left by an earlier call
if [[ -z $BIG ]]; then
  echo "$(date '+%F %T') switching gpt-oss to a 20,480-token context"
  launchctl bootout gui/$(id -u)/com.elevate.gptoss 2>/dev/null; sleep 8
  $SRV --host 127.0.0.1 --port 8083 --alias gptoss --load-mode none -ngl 0 -t 6 -c 20480 --jinja \
       -m $MODELS_DIR/gpt-oss-120b/gpt-oss-120b-MXFP4.gguf > output/abl_bigctx_server.log 2>&1 &
  BIG=$!
fi
waitok || exit 1
echo "$(date '+%F %T') server ready"
for c in "$@"; do
  case $c in
    manual_tfidf)  run abl_manual_tfidf  EE_PROMPT=manual ;;
    summary_tfidf) run abl_summary_tfidf EE_PROMPT=summary ;;
    manual_none)   run abl_manual_none   EE_PROMPT=manual EE_EXAMPLES=none ;;
    summary_none)  run abl_summary_none  EE_PROMPT=summary EE_EXAMPLES=none ;;
    none)          run abl_none          EE_EXAMPLES=none ;;
    fixed)         run abl_fixed         EE_EXAMPLES=fixed ;;
    v2)            run abl_v2            EE_PROMPT=v2 ;;
  esac
done
echo "$(date '+%F %T') back to the usual server"
restore; waitok
echo "ABLATION_DONE $(date '+%F %T')"
