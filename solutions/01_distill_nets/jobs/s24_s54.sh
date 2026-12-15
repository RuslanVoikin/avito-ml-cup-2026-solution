#!/bin/bash
# s54 DRAFT (2026-11-22 ~20:00 MSK; NOT ARMED): lineage-B FOUNDERS v2, the decisive test of
# the lineage-B premise with the stall fixed.
# Why: pilot s53 showed the s50 founders stalled because SSL was off for the big architecture with the new inputs; the same recipe with SSL
#   climbs (nn-6p3: 0.3795 at 24K steps vs nn-601 0.3712). The s50 founders were coherent (pairwise corr 0.971) but far from 124 (corr 0.81)
#   and too weak (gap -0.027). For teacher-free groups so far g + c ~ 0 (OLDLABEL g -0.014 / c 0.014; s50 founders -0.027 / 0.026) — two
#   points only. A WORKING f5-aware teacher-free group with g ~ -0.01 and c ~ 0.015-0.02 would add +0.0005-0.001 to 124 DIRECTLY (no KD stages).
# Design: 4 label-only founders on ALL chunks (full data: stronger than halves, usable directly as a family), 6 epochs, hold-out randp
#   (readable on the ruler), the pilot's climbing recipe (B1 + SSL, no stop-aux):
#     nn-651 B1+SSL seed 2751 (GPU0), nn-652 B2 (+ApproxNDCG) +SSL 2752 (GPU0), nn-653 B1+SSL 2753 (GPU1), nn-654 B2+SSL 2754 (GPU1);
#   then plain + masked ruler rescoring and export (as s50 stage C).
# Read (local runs/agents/main/session_1122/s54_puller.sh -> s50_read.py with S50_B=nn-651..654 -> s54_report.txt), the s50 rule unchanged:
#   BLEND CANDIDATE: plain ruler (hold-out main group + founders at the rule weight, or 1/4) >= +0.0003 with log-rank t >= 2, contiguous >= 0,
#   masked >= 0, AND val 124 + founders >= 0 on both days -> blends 192 / X1 + founders, 2 public probes.
#   NO GAIN: plain ruler <= 0 -> lineage B closed for good. Otherwise NO EVIDENCE.
# Box housekeeping (obsolete files): runs/nn-60[1-4]/snap_states.pt (s50 founders, gate A failed) and runs/nn-6p[1-4] (pilot) are deleted.
# Cost: smoke ~5 min + 6 epochs on full data with SSL (~600 steps/min per run at two per GPU -> 145K steps ~ 4.0 h) + ruler ~0.4 h
#   ~ 4.6 h x $1.196/h ~ $5.5.
# ARMING (only): start the instance; scp this file avito:/workspace/avito/jobs/s24_s54.sh; on the box
#   cd /workspace/avito && setsid -f nohup bash jobs/s24_s54.sh > runs/s24_s54.out 2>&1 < /dev/null; locally restart scripts/night_finalize.sh
#   (prefix s24_) and start runs/agents/main/session_1122/s54_puller.sh.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S54 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S54 DONE" >> runs/s19_markers.log; }
PY=.venv/bin/python
T=/workspace/agents/research_1119/maskruler; EXP=/workspace/agents/main/export_ruler_cache.py
log "armed (pid $$): founders v2 (label-only, SSL, full data, hold-out) nn-651..654, ruler read"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
[ "$(md5sum < src/avito/nn.py | cut -c1-8)" = 3dca47ad ] && [ "$(md5sum < scripts/train_nn.py | cut -c1-8)" = 85b890df ] \
  || { log "STOP: unexpected code md5"; fin; exit 1; }
for f in $T/score_rulermask.py $T/export_ruler_cache_masked.py $EXP; do [ -f $f ] || { log "STOP: $f missing"; fin; exit 1; }; done
[ "$(ls runs/randp/train_*_randp.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/randp incomplete"; fin; exit 1; }
[ "$(ls /workspace/avito/xfeat_f5n/*_x.npy 2>/dev/null | wc -l)" = 10 ] || { log "STOP: xfeat_f5n incomplete"; fin; exit 1; }
[ -d runs/multi_clean_tables ] || { log "STOP: tables missing"; fin; exit 1; }
for r in nn-651 nn-652 nn-653 nn-654; do [ -e runs/$r ] && { log "STOP: runs/$r exists"; fin; exit 1; }; done
rm -f runs/nn-601/snap_states.pt runs/nn-602/snap_states.pt runs/nn-603/snap_states.pt runs/nn-604/snap_states.pt
rm -rf runs/nn-6p1 runs/nn-6p2 runs/nn-6p3 runs/nn-6p4
freeg() { df -BM --output=avail /workspace | tail -1 | tr -dc 0-9; }
need() { f=$(freeg); [ "${f:-0}" -ge "$1" ] || { log "STOP: only ${f} MB free (need $1) before $2"; fin; exit 1; }; }
need 2500 "start"
ALL=$(for d in data/compact/train_*_*; do printf -- "--train %s " "$d"; done)
SPL=$(for d in data/compact/train_*_*; do printf -- "--score-split %s " "$d"; done)
RUNO="--amp fp16 --ema 0.999 --eval-every 8000 --epochs 6 --fast --end-bias --snap-evals 6 --snap-evals-long 12 --save-snap-states"
ARCH="--fp32-head --item-mlp --item-hidden 4 --item-layers 3 --cross-head 2 --cross-layers 4 --hist-layers 3 --d 192"
SSL="--hist-mask 0.15 --mask-aux 1.0 --mask-separate"
VEC="--i2v-dir runs/multi_clean_tables --i2v-cos 64:192 --xfeat-dir /workspace/avito/xfeat_f5n --xfeat-host"
HD="--f5-head 64 --f5-head-in static"
HO="--holdout-randp runs/randp --holdout-thr 0.5"
B2X="--ndcg-weight 1.0 --ndcg-alpha 1.0"
# ---- CUDA smoke: the four arms, 3 min each, two per GPU as in the real run; peak memory per GPU
rm -rf runs/smoke-s54-*
( nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > runs/smoke-s54.mem ) & MON=$!
sm() { gpu=$1; i=$2; extra=$3
  CUDA_VISIBLE_DEVICES=$gpu timeout 1800 $PY -I scripts/train_nn.py --train data/compact/train_000_063 ${RUNO/--eval-every 8000/--eval-every 300} \
    $ARCH $SSL $VEC $HD $HO $extra --max-minutes 3 --seed 1 --out runs/smoke-s54-$i > runs/smoke-s54-$i.log 2>&1; }
sm 0 0 "" & sm 0 1 "$B2X" & sm 1 2 "" & sm 1 3 "$B2X" &
for p in $(jobs -p); do [ "$p" = "$MON" ] || wait "$p"; done; kill $MON 2>/dev/null
for i in 0 1 2 3; do $PY -I - $i <<'PY' >> runs/smoke-s54-$i.log 2>&1 || { log "STOP: smoke $i failed (runs/smoke-s54-$i.log)"; fin; exit 1; }
import json
import sys

i = int(sys.argv[1]); j = json.load(open(f"runs/smoke-s54-{i}/run.json"))
assert float(j.get("hist_mask", 0)) == 0.15 and j.get("mask_aux") and float(j.get("mask_aux_weight", 0)) == 1.0 and j.get("mask_separate"), j
assert j.get("distill") is None and j.get("f5_head") == 64 and j.get("holdout_randp") and not j.get("stop_aux"), j
assert (float(j.get("ndcg_weight") or 0) == 1.0) == (i % 2 == 1), ("ndcg", j.get("ndcg_weight"))
print("smoke", i, "ok, params", j.get("parameters"))
PY
done
p0=$(awk -F', ' '$1 == 0 {print $2}' runs/smoke-s54.mem | sort -n | tail -1); p1=$(awk -F', ' '$1 == 1 {print $2}' runs/smoke-s54.mem | sort -n | tail -1)
[ "${p0:-99999}" -le 23800 ] && [ "${p1:-99999}" -le 23800 ] || { log "STOP: smoke peak memory GPU0 ${p0} / GPU1 ${p1} MiB > 23800"; fin; exit 1; }
log "smoke OK (peak GPU0 ${p0} MiB, GPU1 ${p1} MiB)"; rm -rf runs/smoke-s54-*
# ---- founders v2
train() { gpu=$1; out=$2; seed=$3; extra=$4
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/train_nn.py $ALL $RUNO $ARCH $SSL $VEC $HD $HO $extra --seed "$seed" --out "runs/$out" > "runs/$out.log" 2>&1; }
log "founders v2: nn-651 (B1) nn-652 (B2) on GPU0, nn-653 (B1) nn-654 (B2) on GPU1; 6 epochs, all chunks, label-only + SSL"
train 0 nn-651 2751 "" & sleep 60; train 0 nn-652 2752 "$B2X" & sleep 60; train 1 nn-653 2753 "" & sleep 60; train 1 nn-654 2754 "$B2X" & wait
for r in nn-651 nn-652 nn-653 nn-654; do
  [ -f runs/$r/val_scores_snap.npy ] && [ -f runs/$r/test_scores_snap.npy ] || { log "STOP: $r did not finish (runs/$r.log: $(tail -1 runs/$r.log | cut -c1-120))"; fin; exit 1; }
  log "$r: $($PY -I -c "import json; j = json.load(open('runs/$r/run.json')); print('snap_val', round(j.get('snap_val', 0), 5), 'ndcg_w', j.get('ndcg_weight'), 'seed', j.get('seed'))" 2>/dev/null)"
done
# ---- val summary vs 124's NN group (information only; the verdict is the local s54 read)
$PY -I - nn-651 nn-652 nn-653 nn-654 <<'PY' > runs/s54_val.txt 2>&1 && log "val: $(tail -1 runs/s54_val.txt | cut -c1-300)"
import itertools
import sys

import numpy as np

sys.path.insert(0, "src")
from avito.io import Split  # noqa: E402
from avito.metric import ndcg_per_feed  # noqa: E402

runs = sys.argv[1:]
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
g = wz(sum(w * ld(r) for r, w in W.items())); Z = {r: ld(r) for r in runs}; e = wz(np.mean(list(Z.values()), 0))
pc = float(np.mean([np.mean(Z[a] * Z[b]) for a, b in itertools.combinations(runs, 2)]))
print("members " + " ".join(f"{r}:{nd(Z[r]):.5f}" for r in runs))
print(f"ens {nd(e):.5f} g124 {nd(g):.5f} gap {nd(e) - nd(g):+.5f} corr {float(np.mean(e * g)):.4f} pairwise {pc:.4f} | NN blends "
      + " ".join(f"{w}:{nd(wz((1 - w) * g + w * e)) - nd(g):+.5f}" for w in (0.1, 0.2, 0.25, 1 / 3)))
PY
# ---- plain + masked ruler rescoring and export (as s50 stage C)
need 1500 "ruler rescoring"
score() { gpu=$1; r=$2
  [ -f runs/$r/snap_states.pt ] || { log "$r: no snap_states.pt -> no ruler read"; return; }
  CUDA_VISIBLE_DEVICES=$gpu $PY -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1
  CUDA_VISIBLE_DEVICES=$gpu $PY -I $T/score_rulermask.py -- --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-hom > runs/$r-hom.log 2>&1; }
score 0 nn-651 & score 1 nn-652 & wait; score 0 nn-653 & score 1 nn-654 & wait
ok_ho=""; ok_hom=""; for r in nn-651 nn-652 nn-653 nn-654; do [ -f runs/$r-ho/run.json ] && ok_ho="$ok_ho $r"; [ -f runs/$r-hom/run.json ] && ok_hom="$ok_hom $r"; done
log "rescoring done: plain${ok_ho:- none}; masked${ok_hom:- none}"
[ -n "$ok_ho" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $EXP $ok_ho > runs/s54_export.log 2>&1 \
  && { log "plain export done"; for r in $ok_ho; do rm -rf runs/$r-ho; done; } || log "plain export FAILED ($(tail -1 runs/s54_export.log | cut -c1-150))"; }
[ -n "$ok_hom" ] && { nice -n 19 env OMP_NUM_THREADS=2 $PY -I $T/export_ruler_cache_masked.py $ok_hom > runs/s54_export_masked.log 2>&1 \
  && { log "masked export done"; for r in $ok_hom; do rm -rf runs/$r-hom; done; } || log "masked export FAILED ($(tail -1 runs/s54_export_masked.log | cut -c1-150))"; }
for r in nn-651 nn-652 nn-653 nn-654; do rm -f runs/$r/snap_states.pt; done
log "free $(freeg) MB; ready for pull (nn-651 nn-652 nn-653 nn-654)"
t0=$(date +%s)
until [ -f runs/S54_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 5400 ] && { log "no S54_PULLED within 90 min -> release the box"; break; }; sleep 30; done
fin
