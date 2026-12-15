#!/bin/bash
# Chain on the box (2026-11-16): after s26 ends (marker "CHAIN26 DONE")
# swap in the staged code (nn.py 9082d838 / train_nn.py 51951fb1: --cold-adapter; option off is bit-identical) and run
# jobs/s27_f5x.sh in the foreground (2 x 2 teacher16 / teacher15 x cold adapter + age mask on the f5 + stop base, nn-291..294).
# Prefix s24_ keeps the local finalizer (prefix s24_) from stopping the box in the gap. Markers "CHAIN27".
#   setsid nohup bash jobs/s24_chain27.sh > runs/s24_chain27.out 2>&1 < /dev/null &
cd /workspace/avito || exit 1
log() { echo "CHAIN27 $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "2026-11-16 19:00 UTC" +%s)
STAGE=/workspace/stage_s27
FILES="src/avito/nn.py scripts/train_nn.py jobs/s27_f5x.sh"
log "armed (pid $$); waiting for CHAIN26 DONE"
until grep -q "^CHAIN26 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: s26 not over by WAIT_UNTIL -> no s27"; exit 1; }
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for f in $FILES; do [ -f "$STAGE/$f" ] || { log "STOP: staged $f missing"; exit 1; }; done
(cd "$STAGE" && md5sum -c --quiet MD5SUMS) || { log "STOP: staged files fail their md5"; exit 1; }
for f in $FILES; do mkdir -p "$(dirname "$f")"; cp "$STAGE/$f" "$f.new" && mv "$f.new" "$f"; done
log "code in place: $(md5sum $FILES | awk '{print $1}' | cut -c1-8 | tr '\n' ' '); free disk $(df -h /workspace | tail -1 | awk '{print $4}')"
bash jobs/s27_f5x.sh > runs/s27_f5x.out 2>&1
rc=$?
log "s27 ended (exit $rc); last S27 markers: $(grep '^S27' runs/s19_markers.log | tail -3 | tr '\n' '|')"
log DONE
