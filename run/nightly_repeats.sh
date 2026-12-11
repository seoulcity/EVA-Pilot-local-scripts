#!/bin/zsh
# Started by launchd (~/Library/LaunchAgents/com.elevate.nightly-repeats.plist) every day at 01:00.
# Takes the next line of output/nightly/queue.txt ("random 2", "tfidf 2", ...) and runs it with run_condition.sh
# (about 4 hours for both models). Saturday and Sunday mornings take two lines (about 8 hours).
# A finished line moves to done.txt; an unfinished one stays and resumes from its cache the next night.
cd "$(dirname "$0")/.."
. run/env.sh
D=output/nightly; mkdir -p $D; LOG=$D/nightly.log
mkdir $D/lock 2>/dev/null || { echo "$(date '+%F %H:%M') previous run still going; skipped" >> $LOG; exit 0; }
trap 'rmdir $D/lock' EXIT
(( $(date +%u) >= 6 )) && TODO=2 || TODO=1
for i in $(seq $TODO); do
  ITEM=$(grep -m1 . $D/queue.txt 2>/dev/null)
  [[ -z $ITEM ]] && { echo "$(date '+%F %H:%M') queue empty" >> $LOG; break; }
  echo "$(date '+%F %H:%M') start $ITEM" >> $LOG
  if run/run_condition.sh ${=ITEM} >> $D/run_$(echo $ITEM | tr ' ' _).log 2>&1; then
    echo "$ITEM" >> $D/done.txt; sed -i '' "1{/^$ITEM\$/d;}" $D/queue.txt
    echo "$(date '+%F %H:%M') done  $ITEM" >> $LOG
  else
    echo "$(date '+%F %H:%M') FAILED $ITEM (stays in queue; resumes next night)" >> $LOG; break
  fi
done
