# Session 19, phase 3a = jobs/s19_prep13.sh (option A - keep the box until the gen-13 decision on
# the morning of 11-12): rescore the gen-12 students on train, pick the gen-13 config by the pre-registered rules, build
# teacher-13 (+ test scores for --kd-extra), then WAIT for runs/GO13 (created only after a separate decision) until 2026-11-12
# 09:00 UTC. With GO13: bash jobs/s19_gen13s.sh (read at that moment, so it can still be edited); without: GEN13_SKIPPED.
# (Rules and the student plan below are the ones of the former jobs/s19_gen13.sh.)
# Starts after MCDROP_DONE (end of phase 2 ≈ 02:00-04:00 UTC 11-12). PRE-REGISTERED rules (honest snap_val):
#   vectors: the best of nn-169 (gen-12 base vectors) / nn-171 (GPSD-v2) / nn-172 (audience); a challenger replaces the base
#            only if it beats nn-169 by >= 0.0003
#   PEP gates: on if nn-170 (nn-169 + --pep-gates) beats nn-169 by >= 0.0003
#   teacher-13 = z-avg of every honest member on the box with snap_val >= 0.3930 among nn-159 / 162 / 163 / 165-172,
#                reduced to the gen-12 members alone if that is not worse on val (newest-generation rule, added 11-11)
#   students (d192 4+3 SSL, KD w 2 from teacher-13, 12 ep, snap 6 + long 12):
#     GPU 1: nn-173 best config seed 601 | nn-174 best config seed 602
#     GPU 0: nn-175 best config + --drop-path 0.1 seed 601 (pair: nn-173, stochastic depth / Noisy Student)
#            nn-176 best config + --kd-extra test x4 seed 601 (pair: nn-173, KD on unlabeled test feeds with teacher-13's
#                   test predictions = z-mean of the members' test snapshots)
set -x
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^MCDROP_DONE" runs/s19_markers.log 2>/dev/null; do sleep 60; done; sleep 60
SPLITS=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
lane() { gpu=$1; shift; for r in "$@"; do [ -f runs/$r-tr/run.json ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --skip-test $SPLITS --out runs/$r-tr > runs/$r-tr.log 2>&1; echo "RESCORED $r"; done; }
lane 0 nn-169 nn-171 &
lane 1 nn-170 nn-172 &
wait
CFG=$(.venv/bin/python - <<'PY'
import json
snap = {}
for r in ("nn-159", "nn-162", "nn-163", "nn-165", "nn-166", "nn-167", "nn-168", "nn-169", "nn-170", "nn-171", "nn-172"):
    try:
        snap[r] = json.load(open(f"runs/{r}/run.json"))["snap_val"]
    except Exception:
        pass
cfg169 = json.load(open("runs/nn-169/run.json"))
vec, best = cfg169.get("i2v_dir") or "runs/gpsd_tables_full", snap.get("nn-169", 0)
for r, tables in (("nn-171", "runs/gpsd2_tables_full"), ("nn-172", "runs/aud_tables")):
    if snap.get(r, 0) >= snap.get("nn-169", 0) + 0.0003 and snap.get(r, 0) > best:
        vec, best = tables, snap[r]
pep = snap.get("nn-170", 0) >= snap.get("nn-169", 0) + 0.0003
members = [r for r, v in snap.items() if v >= 0.3930]
print(vec, "1" if pep else "0", ",".join(members))
PY
)
VEC=$(echo $CFG | cut -d' ' -f1); PEP=$(echo $CFG | cut -d' ' -f2); MEMBERS=$(echo $CFG | cut -d' ' -f3)
# newest-generation rule (added 2026-11-11, as for teacher-12): gen-12 members alone if their val snapshot z-mean is not
# worse than the full set's (jobs/s19_teacher_rule.py)
NEW=$(echo $MEMBERS | tr ',' '\n' | grep -E '^nn-(169|170|171|172)$' | paste -sd, -)
OLD=$(echo $MEMBERS | tr ',' '\n' | grep -vE '^nn-(169|170|171|172)$' | paste -sd, -)
if [ -n "$NEW" ] && [ -n "$OLD" ]; then
  T13=$(.venv/bin/python -I jobs/s19_teacher_rule.py --new "$NEW" --old "$OLD" 2> runs/teacher13_rule.log)
  [ -n "$T13" ] && MEMBERS=$(echo $T13 | tr ' ' ',')
fi
echo "GEN13_CONFIG vectors=$VEC pep=$PEP members=$MEMBERS" >> runs/s19_markers.log
printf "VEC=%s\nPEP=%s\nMEMBERS=%s\n" "$VEC" "$PEP" "$MEMBERS" > runs/gen13.env
PEPFLAG=""; [ "$PEP" = 1 ] && PEPFLAG="--pep-gates"
CHUNKS=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
RUNS=$(for r in ${MEMBERS//,/ }; do printf -- "--run runs/%s-tr " "$r"; done)
.venv/bin/python -I scripts/make_teacher.py $CHUNKS $RUNS --out runs/teacher13 > runs/teacher13.log 2>&1
# teacher-13 on the unlabeled test feeds (for --kd-extra): z-mean of the members' test snapshots
.venv/bin/python - <<PY
import numpy as np
off = np.load("data/compact/test/cand_off.npy"); cnt = np.diff(off); feed = np.repeat(np.arange(len(cnt)), cnt)
def z(x):
    m = np.bincount(feed, x) / cnt; c = x - m[feed]; return c / (np.sqrt(np.bincount(feed, c ** 2) / cnt)[feed] + 1e-6)
members = "$MEMBERS".split(",")
import os
have = [r for r in members if os.path.exists(f"runs/{r}/test_scores_snap.npy")]  # gen-10 test snapshots are not on the box
acc = sum(z(np.load(f"runs/{r}/test_scores_snap.npy").astype(np.float64)) for r in have) / len(have)
np.save("runs/teacher13/test_scores.npy", acc.astype(np.float32)); print("teacher13 test scores from", have, "of", members)
PY
echo TEACHER13_DONE >> runs/s19_markers.log
GO_LIMIT=$(date -d "2026-11-12 09:00 UTC" +%s)
until [ -f runs/GO13 ] || [ "$(date +%s)" -ge "$GO_LIMIT" ]; do sleep 60; done
if [ -f runs/GO13 ]; then
  echo GEN13_GO >> runs/s19_markers.log
  bash jobs/s19_gen13s.sh
else
  echo "GEN13_SKIPPED (no GO13 by 09:00 UTC)" >> runs/s19_markers.log
fi
