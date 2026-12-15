#!/bin/bash
# Chain on the box (2026-11-16 ~18:40 MSK; replaces jobs/s24_chain27.sh): after s26 ends
# (CHAIN26 DONE) swap in the staged s27 code (nn.py 9082d838 / train_nn.py 51951fb1 from /workspace/stage_s27: cold adapter + age
# mask, needed by the fallback arm) and run jobs/s27h_f5x.sh (mixed plan: plain f5 students at once, f5-head pair when its patch is
# READY in /workspace/stage_s27h, else the adapter pair). Ends with "CHAIN27 DONE" so jobs/s24_chain28.sh (valmask) follows.
cd /workspace/avito || exit 1
log() { echo "CHAIN27 $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "2026-11-16 19:00 UTC" +%s)
log "armed v2 mixed plan (pid $$); waiting for CHAIN26 DONE"
until grep -q "^CHAIN26 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: s26 not over by WAIT_UNTIL -> no s27"; exit 1; }
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
(cd /workspace/stage_s27 && md5sum -c --quiet MD5SUMS) || { log "STOP: staged s27 code fails its md5"; exit 1; }
for f in src/avito/nn.py scripts/train_nn.py; do cp "/workspace/stage_s27/$f" "$f.new" && mv "$f.new" "$f"; done
[ "$(md5sum jobs/s27h_f5x.sh | cut -c1-8)" = "f8c97f70" ] || { log "STOP: jobs/s27h_f5x.sh md5 mismatch"; exit 1; }
log "code in place: $(md5sum src/avito/nn.py scripts/train_nn.py jobs/s27h_f5x.sh | awk '{print $1}' | cut -c1-8 | tr '\n' ' '); free disk $(df -h /workspace | tail -1 | awk '{print $4}')"
bash jobs/s27h_f5x.sh > runs/s27h_f5x.out 2>&1
rc=$?
log "s27 ended (exit $rc); last S27 markers: $(grep '^S27' runs/s19_markers.log | tail -3 | tr '\n' '|')"
log DONE
