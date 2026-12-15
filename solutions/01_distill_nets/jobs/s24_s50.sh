#!/bin/bash
# s50 (2026-11-22): LINEAGE B = a second model family with its
# OWN cross-fitted teacher chain (never sees teacher16 / T15 logits). Plan + best practices: runs/agents/main/session_1122/LINEAGE_B_PLAN.md.
# Every student: S31 inputs (multi_clean_tables, i2v-cos 64:192, xfeat_f5n, f5 head 64 static, stop-aux 0.3, depth 4+3, d192, item-MLP),
# SSL OFF (--hist-mask 0, no mask-aux / mask-separate), ruler feeds held out everywhere (--holdout-randp runs/randp 0.5) so the stage-C ruler
# read is clean. B1 = that recipe; B2 = B1 + ApproxNDCG (--ndcg-weight 1 --ndcg-alpha 1). Half A = train chunks 000-255, half B = 256-511.
#   A  founders, LABEL-ONLY: nn-601 B1/A 2701, nn-602 B2/A 2702, nn-603 B1/B 2703, nn-604 B2/B 2704 (half data, two per GPU)
#      GATE A (val): ens(A) >= g124 - 0.013 AND s_ens(A, g124) >= 0.010, else STOP (box released)
#      (v2 22.11 ~14:15 MSK, before any S50 result: A / B run on HALF the data, C on all of it (≈ +0.003…0.004 from data alone), so the
#       strength gates were loosened from -0.010 / -0.005 to -0.013 / -0.007; calibration on val: same-lineage groups s_ens 0.002, f5-blind
#       families 0.016-0.017, old label-only models 0.067)
#      OOF: 601/602 score half B, 603/604 score half A (--snap-states 6) -> runs/teacherB0 (scripts/make_teacher.py per half)
#   B  nn-611 B1/A 2711, nn-612 B2/A 2712, nn-613 B1/B 2713, nn-614 B2/B 2714, KD teacherB0 (softmax, weight 2), half data
#      GATE B (val): ens(B) >= ens(A) + 0.0015 AND s_ens(B, g124) >= 0.008 AND ens(B) >= g124 - 0.007, else STOP
#      OOF -> runs/teacherB1; then plain held-out rescoring of 611-614 and export (they are hold-out too -> readable on the ruler; the
#      final B group may be C + B, read as a secondary variant)
#   C  nn-621 B1 2721, nn-622 B2 2722, nn-623 B1 2723, nn-624 B2 2724: all chunks, KD teacherB1; then plain + masked held-out rescoring
#      (-ho / -hom) and export to both ruler caches; "S50 HH:MM ... ready for pull (...)", handshake runs/S50_PULLED, "S50 DONE".
#      Read locally with the rule fixed in runs/agents/main/session_1122/s50_read.py (weight from the unique-error model on val,
#      verdict on the plain + masked ruler at that weight, val >= 0 on both days); C + B (8 members) is a secondary variant.
# g124 = 124's NN group (292/294 .1 each, 331-334 .1 each, 311/313 .1 each, 312/314/401-404 .2/6) on val, no GBDT slot. corr = mean product of
# within-feed z over val rows; s_ens = (1 - corr(ens, g124)) - floor, floor = 0.5 * sum over both groups of (1 - mean pairwise corr) / members
# (runs/proposals/r13_lineage_read.py). Disk: frees runs/teacherT15_cf (F5Rf teacher of s44, rejected; rebuild in 5 min with
# /workspace/d15t/build_teacher_t15_cf.py); OOF dirs are deleted right after each teacher half; the snapshot states of A / B students after
# their OOF rescoring; teacherB0 after stage B; each step checks free disk. Cost ≈ A 4.7 h + B 5.2 h + C 9.5 h of the box ≈ $23.
#   install as jobs/s24_s50.sh on the box (the s24_ prefix keeps the finalizer from treating the box as idle);
#   start: cd /workspace/avito && setsid -f nohup bash jobs/s24_s50.sh > runs/s24_s50.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S50 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S50 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): lineage B (A founders -> B -> C); waits for the end of s49b's GPU work"
END=$(date -d "2026-11-23 06:00 UTC" +%s)
until grep -Eq "^S49B [0-9]{2}:[0-9]{2} .*ready for pull|^S49B DONE" runs/s19_markers.log; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s49b never finished its GPU work"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|score_(vmask|rulermask).py" > /dev/null; do sleep 30; done
log "start: s49b GPU work over"
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  && [ "$(md5sum < scripts/rescore_nn.py | cut -c1-8)" = 2faf5bc6 ] && [ "$(md5sum < scripts/make_teacher.py | cut -c1-8)" = 706101e6 ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
for r in nn-601 nn-602 nn-603 nn-604 nn-611 nn-612 nn-613 nn-614 nn-621 nn-622 nn-623 nn-624 teacherB0 teacherB1; do
  [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
for r in nn-292 nn-294 nn-331 nn-332 nn-333 nn-334 nn-311 nn-313 nn-312 nn-314 nn-401 nn-402 nn-403 nn-404; do
  [ -f runs/$r/val_scores_snap.npy ] || { log "STOP: runs/$r/val_scores_snap.npy missing (gates)"; fin; exit 1; }; done
if [ -d runs/teacherT15_cf ] && ! ps -eo args | grep -q "[t]eacherT15_cf"; then
  rm -rf runs/teacherT15_cf && log "freed runs/teacherT15_cf (F5Rf teacher, rejected; rebuild: /workspace/d15t/build_teacher_t15_cf.py)"; fi
freeg() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
need() { f=$(freeg); [ "${f:-0}" -ge "$1" ] || { log "STOP: only ${f} MB free (need $1) before $2"; fin; exit 1; }; }
HA=(data/compact/train_000_063 data/compact/train_064_127 data/compact/train_128_191 data/compact/train_192_255)
HB=(data/compact/train_256_319 data/compact/train_320_383 data/compact/train_384_447 data/compact/train_448_511)
ALL=("${HA[@]}" "${HB[@]}")
trn() { for d in "$@"; do printf -- "--train %s " "$d"; done; }
spl() { for d in "$@"; do printf -- "--score-split %s " "$d"; done; }
tsp() { for d in "$@"; do printf -- "--split %s " "$d"; done; }
RUNO="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
B1="--fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --hist-mask 0 --cross-layers 4 --hist-layers 3 --d 192"
B2="$B1 --ndcg-weight 1.0 --ndcg-alpha 1.0"
VN="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host --stop-aux 0.3"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
KD() { echo "--distill runs/$1 --distill-form softmax --distill-weight 2.0"; }
cfg() { [ "$1" = B2 ] && echo "$B2" || echo "$B1"; }
train() { gpu=$1; out=$2; seed=$3; c=$4; half=$5; t=$6
  case $half in A) TR=$(trn "${HA[@]}");; B) TR=$(trn "${HB[@]}");; *) TR=$(trn "${ALL[@]}");; esac
  K=""; [ -n "$t" ] && K=$(KD "$t")
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $TR $RUNO $K $VN $HD $HO $(cfg "$c") --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
checkruns() { for r in "$@"; do
  [ -f runs/$r/val_scores_snap.npy ] && [ -f runs/$r/test_scores_snap.npy ] || { log "STOP: $r did not finish (runs/$r.log: $(tail -1 runs/$r.log | cut -c1-120))"; fin; exit 1; }
  log "$r: $($PY -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'distill', j.get('distill'), 'ndcg_w', j.get('ndcg_weight'), 'holdout', j.get('holdout_feeds'), 'seed', j.get('seed'))" 2>/dev/null)"
done; }
gate() { stage=$1; shift; $PY -I - "$stage" "$@" <<'PY'
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from avito.io import Split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402

stage, runs = sys.argv[1], sys.argv[2:]
v = Split("data/compact/val"); off = np.asarray(v.cand_off).astype(np.int64); y = np.asarray(v.cand_target).astype(np.float64)
n = len(off) - 1; cnt = np.diff(off); feed = np.repeat(np.arange(n), cnt)
def wz(x):
    x = np.asarray(x, np.float64); c = x - (np.bincount(feed, x, n) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / cnt)[feed] + 1e-9)
def ld(r): return wz(np.load(f"runs/{r}/val_scores_snap.npy"))
def nd(s): return float(ndcg_per_feed(off, y, s).mean())
W = {"nn-292": .1, "nn-294": .1, "nn-331": .1, "nn-332": .1, "nn-333": .1, "nn-334": .1, "nn-311": .1, "nn-313": .1}
for r in ("nn-312", "nn-314", "nn-401", "nn-402", "nn-403", "nn-404"):
    W[r] = 0.2 / 6
Z124 = {r: ld(r) for r in W}; g = wz(sum(w * Z124[r] for r, w in W.items()))
Zb = {r: ld(r) for r in runs}; e = wz(np.mean(list(Zb.values()), 0))
def corr(a, b): return float(np.mean(a * b))
pc_b = float(np.mean([corr(Zb[a], Zb[b]) for a, b in itertools.combinations(runs, 2)]))
pc_g = float(np.mean([corr(Z124[a], Z124[b]) for a, b in itertools.combinations(W, 2)]))
floor = 0.5 * ((1 - pc_b) / len(runs) + (1 - pc_g) / len(W))
c = corr(e, g)
res = {"stage": stage, "runs": {r: nd(Zb[r]) for r in runs}, "ens": nd(e), "g124": nd(g), "corr": c, "pair_corr_B": pc_b,
       "pair_corr_124": pc_g, "floor": floor, "s_ens": (1 - c) - floor}
for w in (0.25, 1 / 3, 0.5):
    res[f"blend_{w:.2f}"] = nd(wz((1 - w) * g + w * e)) - res["g124"]
json.dump(res, open(f"runs/s50_gate_{stage}.json", "w"), indent=1)
print(f"ens {res['ens']:.5f} g124 {res['g124']:.5f} gap {res['ens'] - res['g124']:+.5f} corr {c:.4f} s_ens {res['s_ens']:.4f} | NN-only blends "
      + " ".join(f"{k[6:]}:{val:+.5f}" for k, val in res.items() if k.startswith("blend_")) + " | " + " ".join(f"{r}:{val:.5f}" for r, val in res["runs"].items()))
PY
}
oof() { gpu=$1; r=$2; shift 2; CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test $(spl "$@") --out runs/$r-oof > runs/$r-oof.log 2>&1; }
build_teacher() { out=$1; a1=$2; a2=$3; b1=$4; b2=$5
  need 1800 "OOF $out half B"
  oof 0 $a1 "${HB[@]}" & oof 1 $a2 "${HB[@]}" & wait
  for r in $a1 $a2; do for d in "${HB[@]}"; do [ -s runs/$r-oof/$(basename $d)_scores.npy ] || { log "STOP: OOF $r misses $(basename $d) (runs/$r-oof.log)"; fin; exit 1; }; done; done
  $PY -I scripts/make_teacher.py $(tsp "${HB[@]}") --run runs/$a1-oof --run runs/$a2-oof --out runs/$out >> runs/$out.log 2>&1 || { log "STOP: make_teacher $out half B failed"; fin; exit 1; }
  rm -rf runs/$a1-oof runs/$a2-oof
  need 1800 "OOF $out half A"
  oof 0 $b1 "${HA[@]}" & oof 1 $b2 "${HA[@]}" & wait
  for r in $b1 $b2; do for d in "${HA[@]}"; do [ -s runs/$r-oof/$(basename $d)_scores.npy ] || { log "STOP: OOF $r misses $(basename $d) (runs/$r-oof.log)"; fin; exit 1; }; done; done
  $PY -I scripts/make_teacher.py $(tsp "${HA[@]}") --run runs/$b1-oof --run runs/$b2-oof --out runs/$out >> runs/$out.log 2>&1 || { log "STOP: make_teacher $out half A failed"; fin; exit 1; }
  rm -rf runs/$b1-oof runs/$b2-oof
  $PY -I - $out <<'PY' || { log "STOP: $out check failed (runs/$out.log)"; fin; exit 1; }
import sys

import numpy as np

sys.path.insert(0, "src")
from avito.io import Split  # noqa: E402

out = sys.argv[1]
for a in range(0, 512, 64):
    ch = f"train_{a:03d}_{a + 63:03d}"; t = np.load(f"runs/{out}/{ch}_scores.npy", mmap_mode="r")
    assert len(t) == int(np.asarray(Split(f"data/compact/{ch}").cand_off)[-1]) and np.isfinite(np.asarray(t[:200000])).all(), ch
print("teacher check ok")
PY
  log "$out built (OOF: half B rows from $a1 / $a2, half A rows from $b1 / $b2)"; }
# ---- CUDA smoke: label-only B1 / B2 on GPU 0, KD (teacher16 as a stand-in) B1 / B2 on GPU 1, 3 min each, peak memory per GPU
need 3000 "smoke"
K16S="--amp fp16 --ema 0.999 --eval-every 300 --epochs 12 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
rm -rf runs/smoke-s50-*
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/smoke-s50.mem ) & MON=$!
sm() { gpu=$1; i=$2; c=$3; t=$4; K=""; [ -n "$t" ] && K=$(KD "$t")
  CUDA_VISIBLE_DEVICES=$gpu timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 $K16S $K $VN $HD $HO $(cfg "$c") \
    --max-minutes 3 --seed 1 --out runs/smoke-s50-$i > runs/smoke-s50-$i.log 2>&1; }
sm 0 0 B1 "" & sm 0 1 B2 "" & sm 1 2 B1 teacher16 & sm 1 3 B2 teacher16 &
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for i in 0 1 2 3; do $PY -I - $i <<'PY' >> runs/smoke-s50-$i.log 2>&1 || { log "STOP: smoke $i failed (runs/smoke-s50-$i.log)"; fin; exit 1; }
import json
import sys

i = int(sys.argv[1]); j = json.load(open(f"runs/smoke-s50-{i}/run.json"))
assert float(j.get("hist_mask", 1)) == 0.0 and not j.get("mask_aux") and j.get("f5_head") == 64 and j.get("holdout_randp"), j
assert (j.get("distill") is None) == (i < 2), ("distill", j.get("distill"))
assert (float(j.get("ndcg_weight") or 0) == 1.0) == (i % 2 == 1), ("ndcg", j.get("ndcg_weight"))
print("smoke", i, "ok, params", j.get("parameters"))
PY
done
p0=$(awk -F', ' '$1 == 0 {print $2}' runs/smoke-s50.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/smoke-s50.mem | sort -n | tail -1)
[ "${p0:-99999}" -le 23800 ] && [ "${p1:-99999}" -le 23800 ] || { log "STOP: smoke peak memory GPU0 ${p0} / GPU1 ${p1} MiB > 23800"; fin; exit 1; }
log "smoke OK (peak GPU0 ${p0} MiB, GPU1 ${p1} MiB)"; rm -rf runs/smoke-s50-*
# ---- stage A: label-only founders on halves
need 2000 "stage A"
log "stage A: founders nn-601 (B1/A) nn-602 (B2/A) nn-603 (B1/B) nn-604 (B2/B), label-only, half data"
train 0 nn-601 2701 B1 A "" & sleep 60; train 0 nn-602 2702 B2 A "" & sleep 60; train 1 nn-603 2703 B1 B "" & sleep 60; train 1 nn-604 2704 B2 B "" & wait
checkruns nn-601 nn-602 nn-603 nn-604
GA=$(gate A nn-601 nn-602 nn-603 nn-604) || { log "STOP: gate A computation failed"; fin; exit 1; }
log "gate A: $GA"
$PY -I -c "import json, sys; r = json.load(open('runs/s50_gate_A.json')); sys.exit(0 if r['ens'] >= r['g124'] - 0.013 and r['s_ens'] >= 0.010 else 1)" \
  || { log "GATE A FAILED (pre-registered: ens >= g124 - 0.013 and s_ens >= 0.010) -> stop, box released"; fin; exit 0; }
log "GATE A passed"
build_teacher teacherB0 nn-601 nn-602 nn-603 nn-604
for r in nn-601 nn-602 nn-603 nn-604; do rm -f runs/$r/snap_states.pt; done
# ---- stage B: students of teacherB0 on halves (OOF for teacherB1)
need 2000 "stage B"
log "stage B: nn-611 (B1/A) nn-612 (B2/A) nn-613 (B1/B) nn-614 (B2/B), KD teacherB0, half data"
train 0 nn-611 2711 B1 A teacherB0 & sleep 60; train 0 nn-612 2712 B2 A teacherB0 & sleep 60; train 1 nn-613 2713 B1 B teacherB0 & sleep 60; train 1 nn-614 2714 B2 B teacherB0 & wait
checkruns nn-611 nn-612 nn-613 nn-614
GB=$(gate B nn-611 nn-612 nn-613 nn-614) || { log "STOP: gate B computation failed"; fin; exit 1; }
log "gate B: $GB"
$PY -I -c "import json, sys; a = json.load(open('runs/s50_gate_A.json')); r = json.load(open('runs/s50_gate_B.json')); sys.exit(0 if r['ens'] >= a['ens'] + 0.0015 and r['s_ens'] >= 0.008 and r['ens'] >= r['g124'] - 0.007 else 1)" \
  || { log "GATE B FAILED (pre-registered: ens >= ens(A) + 0.0015, s_ens >= 0.008, ens >= g124 - 0.007) -> stop, box released"; fin; exit 0; }
log "GATE B passed"
rm -rf runs/teacherB0
build_teacher teacherB1 nn-611 nn-612 nn-613 nn-614
SPL=$(spl "${ALL[@]}")
hob() { gpu=$1; r=$2; CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
need 800 "ruler rescoring of stage B"
hob 0 nn-611 & hob 1 nn-612 & wait; hob 0 nn-613 & hob 1 nn-614 & wait
okb=""; for r in nn-611 nn-612 nn-613 nn-614; do [ -f runs/$r-ho/run.json ] && okb="$okb $r"; done
[ -n "$okb" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $okb > runs/s50_export_B.log 2>&1 \
  && { log "stage B plain ruler export done:$okb"; for r in $okb; do rm -rf runs/$r-ho; done; } \
  || log "stage B plain export FAILED ($(tail -1 runs/s50_export_B.log | cut -c1-150))"; }
for r in nn-611 nn-612 nn-613 nn-614; do rm -f runs/$r/snap_states.pt; done
# ---- stage C: final hold-out students of teacherB1 on all chunks, ruler rescoring and export
need 2300 "stage C"
log "stage C: nn-621 (B1) nn-622 (B2) nn-623 (B1) nn-624 (B2), KD teacherB1, all chunks, hold-out"
train 0 nn-621 2721 B1 ALL teacherB1 & sleep 60; train 0 nn-622 2722 B2 ALL teacherB1 & sleep 60; train 1 nn-623 2723 B1 ALL teacherB1 & sleep 60; train 1 nn-624 2724 B2 ALL teacherB1 & wait
checkruns nn-621 nn-622 nn-623 nn-624
GC=$(gate C nn-621 nn-622 nn-623 nn-624) || log "WARN: gate C summary failed"
log "stage C val (NN-only): $GC"
SPL=$(spl "${ALL[@]}")
score() { gpu=$1; r=$2
  [ -f runs/$r/snap_states.pt ] || { log "$r: no snap_states.pt -> no ruler read"; return; }
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $T/score_rulermask.py -- --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-hom > runs/$r-hom.log 2>&1; }
score 0 nn-621 & score 1 nn-622 & wait; score 0 nn-623 & score 1 nn-624 & wait
ok_ho=""; ok_hom=""; for r in nn-621 nn-622 nn-623 nn-624; do [ -f runs/$r-ho/run.json ] && ok_ho="$ok_ho $r"; [ -f runs/$r-hom/run.json ] && ok_hom="$ok_hom $r"; done
log "rescoring done: plain${ok_ho:- none}; masked${ok_hom:- none}"
[ -n "$ok_ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ok_ho > runs/s50_export.log 2>&1 \
  && { log "plain export done"; for r in $ok_ho; do rm -rf runs/$r-ho; done; } || log "plain export FAILED ($(tail -1 runs/s50_export.log | cut -c1-150))"; }
[ -n "$ok_hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $ok_hom > runs/s50_export_masked.log 2>&1 \
  && { log "masked export done"; for r in $ok_hom; do rm -rf runs/$r-hom; done; } || log "masked export FAILED ($(tail -1 runs/s50_export_masked.log | cut -c1-150))"; }
log "free $(freeg) MB; ready for pull (nn-621 nn-622 nn-623 nn-624)"
t0=$(date +%s)
until [ -f runs/S50_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S50_PULLED within 90 min -> release the box"; break; }; sleep 30; done
fin
