#!/bin/bash
# Chain after the night family (2026-11-14 ~12:00 UTC):
# waits for the v4 family (jobs/s20_expaud_family.sh) to end, collects the v4 factors that were supported, and starts the
# second exposure family (jobs/s21_expfam2.sh, 2 students, one per GPU), which itself runs only when the exposure pair is
# "supported" with a pooled NDCG gain >= +0.0005. Not started after 2026-11-15 10:00 UTC (the credit left after the night,
# ~$11, must cover ~5.5 h at $1.2 / h above the credit guard's $2). Markers "CHAIN ...".
cd /workspace/avito || exit 1
log() { echo "CHAIN $*" >> runs/s19_markers.log; }
log "armed (waits for the night family; second exposure family only if the pair gain is real)"
until grep -q -E "^EXPFAM (DONE|STOP|FAILED|not run)" runs/s19_markers.log; do sleep 60; done
LATEST=$(date -d "2026-11-15 10:00 UTC" +%s)
[ "$(date +%s)" -le "$LATEST" ] || { log "not started: past 10:00 UTC (credit budget)"; exit 0; }
EXTRA=""
grep -q "^verdict: supported" runs/stop_aux_readout.txt 2>/dev/null && EXTRA="$EXTRA --stop-aux 0.3"
grep -q "^verdict: supported" runs/domain_flag_readout.txt 2>/dev/null && EXTRA="$EXTRA --xfeat-dir runs/randp"
log "night family over; v4 factors carried: ${EXTRA:-none}"
EXTRA="$EXTRA" N=2 bash jobs/s21_expfam2.sh
log DONE
