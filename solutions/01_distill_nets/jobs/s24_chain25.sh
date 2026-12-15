#!/bin/bash
# Chain on the box (2026-11-15 ~11:15 UTC): after the night family
# (jobs/s24_night.sh MODE=f5stop) and its dense re-score (jobs/s24_dense.sh) end, pick the s25 base by the PRE-REGISTERED rules,
# swap in the staged 16/17 code and run jobs/s25_family.sh MODE=amhc MASKS=hist (history mask × hcos) in the
# foreground. The name keeps the prefix s24_ so the local scripts/night_finalize.sh (prefix s24_) sees the box busy between the
# night and s25 and does not stop it. Markers "CHAIN25 ...".
#   setsid nohup bash jobs/s24_chain25.sh > runs/s24_chain25.out 2>&1 < /dev/null &
# Rules (fixed before any night val exists):
#   NBRX = the night's own choice (marker "NIGHT start (mode f5stop; nbrx on" -> 1), i.e. the COLD3 nbrx verdict;
#   F5   = 1 iff the PRIMARY contrast of runs/proposals/night_f5_readout.py (f5 student without the rule vs base student with the
#          rule, r25 pooled over 2 pairs) says "verdict: supported" (log-rank t >= 2 and NDCG >= 0);
#   STOP = 1 iff the box stop-aux read-out (runs/night_stopaux_readout.txt, r25 raw pairs 251 -> 253, 252 -> 254) says supported;
#   T18 = 0 (teacher16, as the night students).
cd /workspace/avito || exit 1
log() { echo "CHAIN25 $*" >> runs/s19_markers.log; }
WAIT_UNTIL=$(date -d "2026-11-16 05:00 UTC" +%s)
STAGE=/workspace/stage_s25
FILES="src/avito/nn.py scripts/train_nn.py scripts/rescore_nn.py jobs/s25_family.sh"
log "armed (pid $$); waiting for NIGHT DONE and the dense re-score"
until grep -qE "^NIGHT (DONE|STOP|FAILED)" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: the night is not over by WAIT_UNTIL -> no s25"; exit 1; }
  sleep 120
done
grep -q "^NIGHT DONE" runs/s19_markers.log || { log "STOP: the night did not finish normally (no NIGHT DONE) -> no s25"; exit 1; }
until grep -qE "^NIGHT-DENSE (DONE|STOP|night did not finish)" runs/s19_markers.log || ! pgrep -f "[j]obs/s24_dense.sh" > /dev/null; do
  [ "$(date +%s)" -ge "$WAIT_UNTIL" ] && { log "STOP: the dense re-score is not over by WAIT_UNTIL -> no s25"; exit 1; }
  sleep 60
done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
NBRX=0; grep -q "^NIGHT start (mode f5stop; nbrx on" runs/s19_markers.log && NBRX=1
mkdir -p /dev/shm/night_ro
timeout 3600 .venv/bin/python -I runs/proposals/night_f5_readout.py --runs runs --out /dev/shm/night_ro > runs/night_f5_primary_readout.txt 2>&1 \
  || log "night_f5_readout.py FAILED (runs/night_f5_primary_readout.txt) -> F5 = 0"
F5=0; grep -A3 "^== f5 PRIMARY" runs/night_f5_primary_readout.txt 2>/dev/null | grep -q "^verdict: supported" && F5=1
STOP=0; grep -q "^verdict: supported" runs/night_stopaux_readout.txt 2>/dev/null && STOP=1
log "f5 PRIMARY: $(grep -A3 '^== f5 PRIMARY' runs/night_f5_primary_readout.txt 2>/dev/null | grep '^verdict:' | head -1) -> F5=$F5"
log "stop-aux: $(grep '^verdict:' runs/night_stopaux_readout.txt 2>/dev/null | head -1) -> STOP=$STOP; nbrx (night) -> NBRX=$NBRX"
for f in $FILES; do [ -f "$STAGE/$f" ] || { log "STOP: staged $f missing"; exit 1; }; done
(cd "$STAGE" && md5sum -c --quiet MD5SUMS) || { log "STOP: staged files fail their md5"; exit 1; }
for f in $FILES; do cp "$STAGE/$f" "$f.new" && mv "$f.new" "$f"; done
log "16/17 code in place: $(md5sum $FILES | awk '{print $1}' | cut -c1-8 | tr '\n' ' ')"
log "launching s25: MODE=amhc MASKS=hist F5=$F5 STOP=$STOP NBRX=$NBRX T18=0"
MODE=amhc MASKS=hist F5=$F5 STOP=$STOP NBRX=$NBRX T18=0 bash jobs/s25_family.sh > runs/s25_family.out 2>&1
rc=$?
log "s25 ended (exit $rc); last S25 markers: $(grep '^S25' runs/s19_markers.log | tail -3 | tr '\n' '|')"
log DONE
