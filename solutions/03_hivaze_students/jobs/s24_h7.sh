#!/bin/bash
# h7 (28.11 ~08:50 MSK): after H6, two parts.
#   A (conditional) = 2 more MODEL-4 students in the popularity-light f5n view (hz_pv961 / hz_pv962, teacher hz_vote, AVITO_ARCH=votes),
#     only if the H6 model-4 student pair passes on val: pool >= the GitHub f5n student pair (hz_s961f / hz_s962f) − 0.0032 AND within-feed
#     corr with that pair <= 0.96 (hz_pool_gate.py). H6 teachers: pool −0.0031 vs theirs, corr 0.9435 (independent line).
#   B = GitHub-code students on NEW INPUT SETS, f5n columns kept in all (research_1123 «Дополнение 21», item 1: in that family pairs of
#     different input sets gave +0.0012…+0.0026 vs +0.0005 from doubling seeds). Teacher hz_f5n (as the current group), width 192.
#     Views = model_full_noenc_f5n minus one or two input groups:
#       nond   = without the 10 feed-neighbour inputs ctx_nd_*                      -> hz_s961d / hz_s962d
#       nohn   = without the 10 history-competition inputs ctx_hn_* / ctx_hs_*      -> hz_s961h / hz_s962h
#       noseqnd = without co-visitation seq_cv_* (3) and ctx_nd_* (10)              -> hz_s961q / hz_s962q
#     A 0.01-epoch smoke of each view first (a view that does not load is skipped, not fatal).
# Outputs runs/hz_h7/*.parquet -> local puller n146; markers "H7". Cost ≈ A 2.1 h + B 6.3 h ≈ $10.
cd /workspace/hivaze || exit 1
W=H7; w=h7
log() { echo "$W $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "$W DONE" >> /workspace/avito/runs/s19_markers.log; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs; R=artifacts/runs; RC=configs/recipes; M4=/workspace/agents/main/model4
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
AFTER=${AFTER:-H6}; END=$(( $(date +%s) + 16 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): A = 2 model-4 popularity-light students if the H6 pair passes; B = 6 GitHub students on new input sets; after $AFTER"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^$AFTER [0-9]{2}:[0-9]{2} (export: |free ).*ready for pull|^$AFTER DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: $AFTER never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[0]4_train_member.py|[0]5_build_teacher.py|[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)" -ge 8 ] || { log "STOP: < 8 GB free"; fin; exit 1; }
taken() { [ -e $R/checkpoints/$1.pt ] || [ -e $R/predictions/nn_$1_trainonly_val.npy ] || [ -e $R/predictions/nn_$1_trainonly_test.npy ]; }
train_member() {  # GPU recipe seed member arch(votes|set) [extra] -> log runs/h7_<member without hz_>.log
  env AVITO_ARCH=$5 PYTHONPATH=$M4 AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py \
    configs/recipes/$2.toml --seed $3 --member $4 --device cuda:0 $6 > $L/${w}_${4#hz_}.log 2>&1; }
pair() {  # recipe arch memberA seedA memberB seedB: GPU 0 + GPU 1 in parallel
  train_member 0 $1 $4 $3 $2 & local p=$!; sleep 120; train_member 1 $1 $6 $5 $2; wait $p
  for m in $3 $5; do log "$m: $(grep -i -E 'val|ndcg' $L/${w}_${m#hz_}.log | tail -n 1 | cut -c1-150) | $(ls $R/predictions/nn_${m}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"; done; }
DONE_M=""
# ---- A: conditional model-4 popularity-light students
A_OK=0
if [ -s $R/predictions/nn_hz_sv961_trainonly_val.npy ] && [ -s $R/predictions/nn_hz_sv962_trainonly_val.npy ] && [ -s artifacts/teachers/teacher_hz_vote.npy ]; then
  $PY -I $M4/hz_pool_gate.py hz_sv961,hz_sv962 hz_s961f,hz_s962f > $L/h7_gateA.log 2>&1
  corr=$(grep -E '^GATE' $L/h7_gateA.log | grep -o -E 'corr [0-9.]+' | tr -dc '0-9.')
  log "A check: $(grep -E '^pool' $L/h7_gateA.log | cut -c1-200) | corr ${corr:-?}"
  if grep -q '^GATE GO' $L/h7_gateA.log && [ -n "$corr" ] && python3 -c "import sys; sys.exit(0 if float('$corr') <= 0.96 else 1)"; then A_OK=1; fi
else log "A check: H6 model-4 students or teacher hz_vote missing"; fi
if [ $A_OK = 1 ]; then
  sed -e 's/^teacher = "hz_f5n"/teacher = "hz_vote"/' $RC/student_popularity_light_noenc_f5n_hzf5n.toml > $RC/student_popularity_light_noenc_f5n_hzvote.toml
  grep -q '^teacher = "hz_vote"' $RC/student_popularity_light_noenc_f5n_hzvote.toml || { log "A: recipe edit failed -> skip A"; A_OK=0; }
fi
if [ $A_OK = 1 ] && ! taken hz_pv961 && ! taken hz_pv962; then
  log "A: PASS -> model-4 popularity-light students hz_pv961 / hz_pv962"
  pair student_popularity_light_noenc_f5n_hzvote votes hz_pv961 961 hz_pv962 962; DONE_M="$DONE_M hz_pv961 hz_pv962"
else log "A: not run (check failed or members exist)"; fi
# ---- B: new input sets for GitHub-code students (architecture of the package, AVITO_ARCH unset)
$PY -I - <<'PYEOF' > $L/h7_views.log 2>&1
import re
from pathlib import Path
RC = Path("/workspace/hivaze/configs/recipes")
src = (RC / "model_full_noenc_f5n.toml").read_text()
drops = {"nond": [r"ctx_nd_"], "nohn": [r"ctx_hn_", r"ctx_hs_"], "noseqnd": [r"seq_cv_", r"ctx_nd_"]}
stud = (RC / "student_wide_noenc_f5n_hzf5n.toml").read_text()
for name, pats in drops.items():
    lines = src.splitlines(keepends=True); kept, dropped = [], 0
    for line in lines:
        if re.search(r'file = "(' + "|".join(pats) + ')', line):
            dropped += 1; continue
        kept.append(line)
    (RC / f"model_full_noenc_f5n_{name}.toml").write_text(f"# PATCH (our box, 28.11): model_full_noenc_f5n without {', '.join(pats)} ({dropped} inputs).\n" + "".join(kept))
    new = re.sub(r'^model = "full_noenc_f5n"', f'model = "full_noenc_f5n_{name}"', stud, count=1, flags=re.M)
    assert f'model = "full_noenc_f5n_{name}"' in new, name
    (RC / f"student_wide_noenc_f5n_{name}_hzf5n.toml").write_text(f"# PATCH (our box, 28.11): student_wide_noenc_f5n_hzf5n on view {name}.\n" + new)
    print(name, "dropped", dropped, "inputs")
PYEOF
log "B views: $(tr '\n' ';' < $L/h7_views.log | cut -c1-150)"
declare -A SFX=([nond]=d [nohn]=h [noseqnd]=q)
VIEWS=""
smoke_view() {  # GPU view -> 0 if a 0.01-epoch run writes val predictions
  rm -rf $M4/smoke_$2
  timeout 1200 env AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 $PY scripts/04_train_member.py configs/recipes/student_wide_noenc_f5n_$2_hzf5n.toml \
    --seed 961 --member hz_smoke_$2 --device cuda:0 --epochs 0.01 --out-dir $M4/smoke_$2 > $L/h7_smoke_$2.log 2>&1
  [ -s $M4/smoke_$2/predictions/nn_hz_smoke_$2_trainonly_val.npy ]; }
smoke_view 0 nond & P0=$!; sleep 60; smoke_view 1 nohn; r1=$?; wait $P0; r0=$?
[ $r0 = 0 ] && VIEWS="$VIEWS nond" || log "B smoke nond FAILED: $(grep -m1 -E 'Error|error' $L/h7_smoke_nond.log | cut -c1-140)"
[ $r1 = 0 ] && VIEWS="$VIEWS nohn" || log "B smoke nohn FAILED: $(grep -m1 -E 'Error|error' $L/h7_smoke_nohn.log | cut -c1-140)"
smoke_view 0 noseqnd && VIEWS="$VIEWS noseqnd" || log "B smoke noseqnd FAILED: $(grep -m1 -E 'Error|error' $L/h7_smoke_noseqnd.log | cut -c1-140)"
rm -rf $M4/smoke_nond $M4/smoke_nohn $M4/smoke_noseqnd
log "B: views passing the smoke:${VIEWS:- none}"
for v in $VIEWS; do s=${SFX[$v]}
  if taken hz_s961$s || taken hz_s962$s; then log "B: $v members exist -> skipped"; continue; fi
  log "B: view $v -> hz_s961$s (GPU 0) / hz_s962$s (GPU 1)"
  pair student_wide_noenc_f5n_${v}_hzf5n set hz_s961$s 961 hz_s962$s 962; DONE_M="$DONE_M hz_s961$s hz_s962$s"
done
# ---- export
MEMBERS="$DONE_M" OUT="/workspace/avito/runs/hz_$w" $PY -I - <<'PYEOF' > $L/${w}_export.log 2>&1
import os, sys
sys.path.insert(0, "/workspace/hivaze")
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path(os.environ["OUT"]); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for m in os.environ["MEMBERS"].split():
        f = Path(f"/workspace/hivaze/artifacts/runs/predictions/nn_{m}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"{m}_{split}.parquet")
            print(split, m, "written")
PYEOF
mkdir -p $L/hz_$w
for m in $DONE_M; do [ -f $L/${w}_${m#hz_}.log ] && cp $L/${w}_${m#hz_}.log $L/hz_$w/; done
cp $L/h7_gateA.log $L/h7_views.log $L/hz_$w/ 2>/dev/null
log "export: $(grep -c written $L/${w}_export.log) parquet files ($(tail -n 1 $L/${w}_export.log | cut -c1-100)); ready for pull (hz_$w)"
t0=$(date +%s); until [ -f $L/${W}_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no ${W}_PULLED within 60 min"; break; }; sleep 30; done
fin
