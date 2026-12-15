#!/bin/bash
# T15-OOF REAL run (2026-11-17): the f5 residual stage cross-fitted over the OOF base of the s29 held-out students
# nn-311..314 (their runs/nn-31X-ho/<chunk>_ho_scores.npy + runs/nn-31X/val_scores_snap.npy). CPU only (8 threads, nice 19);
# measured on the stand-in dry run: R=1 ~32 min, R=2 ~56 min (2 repeated cross-fits, the pre-registered setting when time allows),
# peak RSS ~4.6 GB, writes ~150 MB into $OUT (+ log).
# Pre-registered rules: t15oof.py RULES / verdicts() (fixed before any real score existed); the verdict line ends the log.
#
# Keep-alive: the night finalizer (scripts/night_finalize.sh, prefix s24_) STOPS the box ~5 min after the last process matching
# "scripts/train_nn.py|jobs/s24_" ends. Launched from the box as jobs/s24_t15oof.sh (a copy of this file) it counts as busy, so the
# box stays up until the run ends (the finalizer deadline 12:30 UTC still applies). WAIT=1 (default) first waits for "^CHAIN29 DONE".
#   cp /workspace/agents/t15oof1117/run_real.sh jobs/s24_t15oof.sh
#   setsid nohup bash jobs/s24_t15oof.sh > /workspace/agents/t15oof1117/run_real.out 2>&1 < /dev/null &
# Env: WAIT=0 (start now), OUT=<dir>, COPY_TO=<dir under runs/> (copy report / log / val+test terms there so the finalizer's backup
# brings them home; empty = no copy), B1 N1 B2 N2 (run names; default nn-311 nn-312 nn-313 nn-314),
# REPEATS (auto: 2 if >= 85 min are left before DEADLINE, 1 if >= 45, else stop), DEADLINE (default the night finalizer's
# "2026-11-17 12:30 UTC"; "none" = no time check, REPEATS auto -> 2).
cd "${ROOT:-/workspace/avito}" || exit 1
A=${A:-/workspace/agents/t15oof1117}; P=${P:-/workspace/agents/ho_ruler_1116/pack}; OUT=${OUT:-$A/run_real}; COPY_TO=${COPY_TO:-}
PY=${PY:-.venv/bin/python}; read -r -a EXTRA <<< "${EXTRA:-}"   # EXTRA: more t15oof.py args (smoke test on a mini root)
B1=${B1:-nn-311}; N1=${N1:-nn-312}; B2=${B2:-nn-313}; N2=${N2:-nn-314}
say() { echo "$(date -u +%T) T15OOF $*"; }
if [ "${WAIT:-1}" = 1 ]; then
  say "waiting for ^CHAIN29 DONE in runs/s19_markers.log"
  until grep -q "^CHAIN29 DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done
fi
ok() { r=$1; [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = "${NCHUNK:-8}" ] && [ "$(ls runs/$r-ho/train_*_ho_rows.npy 2>/dev/null | wc -l)" = "${NCHUNK:-8}" ] \
         && [ -f runs/$r/val_scores_snap.npy ] && [ -f runs/$r/run.json ]; }
F5=(); F5N=()
for r in $B1 $B2; do if ok $r; then F5+=("$r"); else say "WARN: $r incomplete (runs/$r-ho 8 x 2 files, runs/$r/val_scores_snap.npy, run.json)"; fi; done
for r in $N1 $N2; do if ok $r; then F5N+=("$r"); else say "WARN: $r incomplete (runs/$r-ho 8 x 2 files, runs/$r/val_scores_snap.npy, run.json)"; fi; done
ALL=("${F5[@]}" "${F5N[@]}")
[ "${#ALL[@]}" -ge 2 ] || { say "STOP: fewer than 2 complete held-out students (${ALL[*]})"; exit 1; }
[ -e "$OUT" ] && { say "STOP: $OUT exists"; exit 1; }
DEADLINE=${DEADLINE:-"2026-11-17 12:30 UTC"}; REPEATS=${REPEATS:-auto}
if [ "$DEADLINE" = none ]; then left=100000; else left=$(( ($(date -d "$DEADLINE" +%s) - $(date +%s)) / 60 )); fi
if [ "$REPEATS" = auto ]; then
  if [ "$left" -ge 85 ]; then REPEATS=2; elif [ "$left" -ge 45 ]; then REPEATS=1
  else say "STOP: only $left min before $DEADLINE (finalizer stop); rerun later with WAIT=0 DEADLINE=none"; exit 1; fi
fi
say "$left min before the deadline -> --repeats $REPEATS"
free=$(df -BM --output=avail "$A" | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 1000 ] || { say "STOP: only ${free} MB free"; exit 1; }
ho() { local IFS=,; echo "$*" | sed -E 's#(^|,)#\1runs/#g; s#(,|$)#-ho\1#g'; }
va() { local IFS=,; echo "$*" | sed -E 's#(^|,)#\1runs/#g; s#(,|$)#/val_scores_snap.npy\1#g'; }
ARGS=(--out "$OUT" --base "all=$(ho "${ALL[@]}")" --val "all=$(va "${ALL[@]}")")
[ "${#F5[@]}" -ge 1 ] && ARGS+=(--base "f5=$(ho "${F5[@]}")" --val "f5=$(va "${F5[@]}")")
[ "${#F5N[@]}" -ge 1 ] && ARGS+=(--base "f5n=$(ho "${F5N[@]}")" --val "f5n=$(va "${F5N[@]}")")
ARGS+=(--diag-base "t16=$P/teacher16" --require-clean --save-oof T15s,T15n --repeats "$REPEATS" --threads 8 "${EXTRA[@]}")
say "start: ${ARGS[*]}"
nice -n 19 env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 "$PY" -I -B "$A/t15oof.py" "${ARGS[@]}" > "$OUT.log" 2>&1; rc=$?
say "t15oof.py exit $rc -> $OUT.log, $OUT/report.json"
grep -E "VERDICTS|done:|Traceback|Error" "$OUT.log" | tail -4
if [ "$rc" = 0 ] && [ -n "$COPY_TO" ]; then
  mkdir -p "$COPY_TO" && cp "$OUT.log" "$OUT/report.json" "$COPY_TO/" && cp "$OUT"/all/val_*.npy "$OUT"/all/test_*.npy "$COPY_TO/" && say "copied to $COPY_TO"
fi
say "DONE"
