#!/bin/bash
# s70 (24.11 ~17:45 MSK; research_1123 «Дополнение 9», runs/agents/research_1123/patches/lm/README.md): arm LM + the LM ruler.
# Runs on the box as jobs/s24_s70.sh. GPU work ONLY with runs/S70_GPU_OK, only if w70f's flag gate passed (LM cell gap <= 0.03),
# and only after s69's GPU work (never next to training). Without the OK it exits at once when s69 is done -> the box stops as planned.
#  1) LM ruler = held-out feeds with vectors hidden by the LM flags (runs/lm_mask), SINGLE STATE (model.pt) for every member because
#     P4 / T4 have no snap_states.pt left: P4 671-674, T4 771-774, O4 411-414, H 951-954, A 961-964, V 971-974, s67 921-924, 931-934
#     (+ LM 981-984 after step 3) -> runs/<m>-holm -> /workspace/agents/main/ruler_cache_lm/runs/<m>-ho
#  2) like-for-like calibration of the dose check: P4 / T4 single state on the plain and on the T-masked ruler -> members nn-6xxs1 / nn-7xxs1
#  3) arm LM nn-981..984: 2-epoch polish of the bench 411..414 from their LAST snapshot state (s69 recipe: teacher16, lr 1e-4, seeds
#     3101-3104) with --i2v-keep-rows runs/lm_mask (hv v4, /workspace/agents/main/hv4) instead of T's two masks; then as s69's arms:
#     plain + T-masked ruler (--snap-states 6, export), lagged val (model.pt, hybrid table), LM ruler (single state, export)
#  4) (added 24.11 ~18:25) LMr ruler = LM flags with the denominator fitted on the ruler rows (w70r, runs/lm_mask_ruler/OK), same members
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S70 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S70 DONE" >> runs/s19_markers.log; }
freem() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=.venv/bin/python; T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
LM=/workspace/agents/main/lm; HV=/workspace/agents/main/hv4
END=$(( $(date +%s) + 30 * 3600 ))
log "armed (pid $$): LM ruler (single state) + calibration + arm LM 981-984; after s69's GPU work, needs runs/S70_GPU_OK and the w70f gate"
until grep -Eq "^S69 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S69 DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s69 never finished"; fin; exit 1; }; sleep 60; done
[ -f runs/S70_GPU_OK ] || { log "no runs/S70_GPU_OK -> no GPU work"; fin; exit 0; }
grep -Eq "^W70F [0-9]{2}:[0-9]{2} LM flags done .*gate LM <= 0.03: PASS" runs/s19_markers.log || { log "STOP: LM flag gate not passed (runs/lm_mask.log)"; fin; exit 1; }
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_hv.py|[s]core_rulermask|[h]v_run.py" > /dev/null; do sleep 30; done
log "GPUs free"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] || { log "STOP: unexpected code md5"; fin; exit 1; }
[ "$(md5sum < $HV/nn_hv.py | cut -c1-8)" = 4783404d ] && [ "$(md5sum < $HV/train_nn_hv.py | cut -c1-8)" = b7fecee0 ] && [ "$(md5sum < $HV/hv_run.py | cut -c1-8)" = 8ff9abce ] \
  || { log "STOP: hv4 md5"; fin; exit 1; }
[ "$(md5sum < $LM/score_rulermask_lm.py | cut -c1-8)" = 0f440c0a ] && [ -f $LM/export_ruler_cache_lm.py ] || { log "STOP: LM ruler tools"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
for r in nn-981 nn-982 nn-983 nn-984; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
free=$(freem); [ "${free:-0}" -ge 3000 ] || { log "STOP: only ${free} MB free"; fin; exit 1; }
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
# rescoring helpers: original code first; if it cannot load a model, the hv4 copy (defaults are bit-identical, research smoke (a))
rs() { local gpu=$1 logf=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $PY -I "$@" > $logf 2>&1 && return 0
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched "$@" > $logf.hv 2>&1; }
s_lm() { rs $1 runs/$2-holm.log $LM/score_rulermask_lm.py --flags runs/lm_mask -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holm; }
s_lmr() { rs $1 runs/$2-holmr.log $LM/score_rulermask_lm.py --flags runs/lm_mask_ruler -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-holmr; }
s_plain1() { rs $1 runs/$2s1-ho.log scripts/rescore_nn.py --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2s1-ho; }
s_mask1() { rs $1 runs/$2s1-hom.log $T/score_rulermask.py -- --run runs/$2 --skip-test --heldout-randp runs/randp $SPL --out runs/$2s1-hom; }
s_plain() { rs $1 runs/$2-ho.log scripts/rescore_nn.py --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-ho; }
s_mask() { rs $1 runs/$2-hom.log $T/score_rulermask.py -- --run runs/$2 --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$2-hom; }
s_lag() { [ -f runs/lagval/HYBRID_OK ] && [ -d runs/lagval/tables ] || return 0
  rs $1 runs/$2-vlag.log scripts/rescore_nn.py --run runs/$2 --skip-test --i2v-dir runs/lagval/tables --out runs/$2-vlag; }
two() { local fn=$1; shift; while [ $# -gt 0 ]; do $fn 0 $1 & [ $# -gt 1 ] && $fn 1 $2 & wait; shift; [ $# -gt 0 ] && shift; done; }
export_lm() { local ok="" w; for w in "$@"; do [ -f runs/$w-holm/run.json ] && ok="$ok $w"; done; [ -n "$ok" ] || { log "LM ruler: nothing to export"; return 0; }
  nice -n 19 env OMP_NUM_THREADS=2 $PY -I $LM/export_ruler_cache_lm.py $ok > runs/s70_export_lm_$1.log 2>&1 \
    && { log "LM ruler export ($1):$ok; $(grep -o 'coverage .*' runs/s70_export_lm_$1.log | head -1 | cut -c1-120)"; for w in $ok; do rm -rf runs/$w-holm; done; } \
    || log "LM ruler export ($1) FAILED ($(tail -1 runs/s70_export_lm_$1.log | cut -c1-150))"; }
# ---- 1) LM ruler for the existing bench families (single state)
M=(); for i in 671 672 673 674 771 772 773 774 411 412 413 414 951 952 953 954 961 962 963 964 971 972 973 974 921 922 923 924 931 932 933 934; do
  [ -f runs/nn-$i/model.pt ] && [ -f runs/nn-$i/run.json ] && M+=(nn-$i); done
log "LM ruler: ${#M[@]} bench members (single state)"
two s_lm "${M[@]}"
export_lm bench "${M[@]}"
# ---- 2) calibration: P4 / T4 single state on the plain and the T-masked ruler
C=(nn-671 nn-672 nn-673 nn-674 nn-771 nn-772 nn-773 nn-774)
two s_plain1 "${C[@]}"; two s_mask1 "${C[@]}"
p1=""; m1=""; for w in "${C[@]}"; do [ -f runs/${w}s1-ho/run.json ] && p1="$p1 ${w}s1"; [ -f runs/${w}s1-hom/run.json ] && m1="$m1 ${w}s1"; done
[ -n "$p1" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $p1 > runs/s70_export_s1.log 2>&1 && { log "single-state plain export:$p1"; for w in $p1; do rm -rf runs/$w-ho; done; } \
  || log "single-state plain export FAILED ($(tail -1 runs/s70_export_s1.log | cut -c1-150))"; }
[ -n "$m1" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $m1 > runs/s70_export_s1m.log 2>&1 && { log "single-state masked export:$m1"; for w in $m1; do rm -rf runs/$w-hom; done; } \
  || log "single-state masked export FAILED ($(tail -1 runs/s70_export_s1m.log | cut -c1-150))"; }
log "LM ruler + calibration done, free $(freem) MB"
# ---- 3) arm LM
for b in nn-411 nn-412 nn-413 nn-414; do
  [ -f runs/$b/snap_states.pt ] || { log "STOP: runs/$b/snap_states.pt missing"; fin; exit 1; }
  mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json
  $PY -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt'); print(len(s))" \
    > runs/$b-last/extract.log 2>&1 || { log "STOP: could not extract the last state of $b"; fin; exit 1; }
done
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
BASE="--amp fp16 --ema 0.999 --eval-every 8000 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states --epochs 2 --lr 1e-4"
KD16="--distill runs/teacher16 --distill-form softmax --distill-weight 2.0"
COMMON="--fp32-head --mask-separate --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --mask-aux 1.0 --hist-mask 0.15"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
declare -A SEED=([nn-411]=3101 [nn-412]=3102 [nn-413]=3103 [nn-414]=3104)
ft() { local gpu=$1 out=$2 base=$3
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $HV/hv_run.py patched $HV/train_nn_hv.py $ALL $BASE $VN $HD $HO $COMMON $KD16 --polish --i2v-keep-rows runs/lm_mask \
    --init runs/$base-last --seed "${SEED[$base]}" --out "runs/$out" > "runs/$out.log" 2>&1; }
log "arm LM (--i2v-keep-rows runs/lm_mask): nn-981 nn-982 nn-983 nn-984"
ft 0 nn-981 nn-411 & sleep 60; ft 0 nn-982 nn-412 & sleep 60; ft 1 nn-983 nn-413 & sleep 60; ft 1 nn-984 nn-414 & wait
LMR=""; for w in nn-981 nn-982 nn-983 nn-984; do
  if [ -f runs/$w/val_scores_snap.npy ] && [ -f runs/$w/test_scores_snap.npy ]; then LMR="$LMR $w"
    log "$w: $($PY -I -c "import json; j = json.load(open('runs/$w/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'polish', j.get('polish'), 'keep_rows', j.get('i2v_keep_rows'), 'age_mask', j.get('i2v_age_mask'), 'init', j.get('init'), 'seed', j.get('seed'))" 2>/dev/null); $(grep -m1 -o '"keep_rows_cand": [0-9.]*, "keep_rows_hist": [0-9.]*' runs/$w.log)"
  else log "WARN: $w did not finish ($(tail -1 runs/$w.log | cut -c1-120))"; fi; done
if [ -n "$LMR" ]; then
  two s_plain $LMR; ho=""; for w in $LMR; do [ -f runs/$w-ho/run.json ] && ho="$ho $w"; done
  [ -n "$ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ho > runs/s70_export_LM.log 2>&1 && { log "LM: plain export done ($ho )"; for w in $ho; do rm -rf runs/$w-ho; done; } \
    || log "LM: plain export FAILED ($(tail -1 runs/s70_export_LM.log | cut -c1-150))"; }
  two s_mask $LMR; hom=""; for w in $LMR; do [ -f runs/$w-hom/run.json ] && hom="$hom $w"; done
  [ -n "$hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $hom > runs/s70_export_masked_LM.log 2>&1 && { log "LM: masked export done ($hom )"; for w in $hom; do rm -rf runs/$w-hom; done; } \
    || log "LM: masked export FAILED ($(tail -1 runs/s70_export_masked_LM.log | cut -c1-150))"; }
  two s_lag $LMR
  two s_lm $LMR; export_lm arm $LMR
  for w in $LMR; do rm -f runs/$w/snap_states.pt; done
fi
rm -rf runs/nn-411-last runs/nn-412-last runs/nn-413-last runs/nn-414-last
# ---- 4) LMr ruler (24.11 ~18:25): research's flags hide too much on the randomized ruler feeds (per-feed coverage 0.320 vs
#      the test's 0.357, below 0.3: 0.428 vs 0.305) -> flags with the denominator fitted on the ruler rows (w70r); same members, single state
LMRR=""
if [ -f runs/lm_mask_ruler/OK ] && [ -f /workspace/agents/main/ruler_cache_lmr/meta.json ]; then
  MR=("${M[@]}" $LMR)
  log "LMr ruler: ${#MR[@]} members (single state)"
  two s_lmr "${MR[@]}"
  ok=""; for w in "${MR[@]}"; do [ -f runs/$w-holmr/run.json ] && ok="$ok $w"; done
  [ -n "$ok" ] && { LM_FLAGS=/workspace/avito/runs/lm_mask_ruler LM_OUT=/workspace/agents/main/ruler_cache_lmr LM_SUFFIX=-holmr nice -n 19 env OMP_NUM_THREADS=2 \
      $PY -I $LM/export_ruler_cache_lm.py $ok > runs/s70_export_lmr.log 2>&1 && { LMRR="$ok"; log "LMr ruler export:$ok"; for w in $ok; do rm -rf runs/$w-holmr; done; } \
    || log "LMr ruler export FAILED ($(tail -1 runs/s70_export_lmr.log | cut -c1-150))"; }
else log "LMr ruler skipped (no runs/lm_mask_ruler/OK or no LMr cache base)"; fi
log "free $(freem) MB; ready for pull (LM:$LMR; LM ruler: ruler_cache_lm; LMr ruler:${LMRR:- none})"
t0=$(date +%s)
until [ -f runs/S70_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S70_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
