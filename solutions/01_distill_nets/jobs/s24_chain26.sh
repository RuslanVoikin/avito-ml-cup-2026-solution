#!/bin/bash
# Chain on the box (2026-11-16 ~10:00 MSK): after s25 ends
# (marker "CHAIN25 DONE") run the f5 teacher family jobs/s26_f5teacher.sh in the foreground:
#   MODE=teacher F5=1 STOP=1 NBRX=0 T_ALT=runs/teacherT15 -> nn-271 t16 s2101, nn-272 teacherT15 s2101, nn-273 t16 s2102,
#   nn-274 teacherT15 s2102 (all = the nn-254 recipe: f5 inputs xfeat_f5r + stop-aux 0.3; 12 epochs, d192 4+3).
# Why: f5 students inside the network work (#79 against #80); only two exist (nn-252 / 254).
# The name keeps the prefix s24_ so the local scripts/night_finalize.sh (prefix s24_) sees the box busy in the gap. Markers "CHAIN26".
#   setsid nohup bash jobs/s24_chain26.sh > runs/s24_chain26.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
log() { echo "CHAIN26 $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "2026-11-16 12:30 UTC" +%s)
log "armed (pid $$); waiting for CHAIN25 DONE"
until grep -q "^CHAIN25 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: s25 not over by WAIT_UNTIL -> no s26"; exit 1; }
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
[ "$(md5sum jobs/s26_f5teacher.sh | cut -c1-8)" = "6c81691e" ] || { log "STOP: jobs/s26_f5teacher.sh md5 mismatch"; exit 1; }
[ "$(ls runs/teacherT15/*_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/teacherT15 incomplete"; exit 1; }
log "launching s26: MODE=teacher F5=1 STOP=1 NBRX=0 T_ALT=runs/teacherT15 (nn-271..274, seeds 2101 / 2102); free disk $(df -h /workspace | tail -1 | awk '{print $4}')"
MODE=teacher F5=1 STOP=1 NBRX=0 T_ALT=runs/teacherT15 bash jobs/s26_f5teacher.sh > runs/s26_family.out 2>&1
rc=$?
log "s26 ended (exit $rc); last S26 markers: $(grep '^S26' runs/s19_markers.log | tail -3 | tr '\n' '|')"
log DONE
