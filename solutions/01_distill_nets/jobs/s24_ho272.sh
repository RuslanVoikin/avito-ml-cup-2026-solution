#!/bin/bash
# Ruler extension, STEP 1: held-out rescoring of the FULL-DATA twins nn-272 / nn-274 (s26; same
# recipe and seeds 2101 / 2102 as the hold-out students nn-311 / nn-313 of s29) on the 66,475 held-out randomized train feeds,
# next to the running s32 wave (≈ 12 GB free per GPU; s32 waits only on its own children between waves).
# Question: how inflated is a student that TRAINED on the ruler's feeds? I = pooled RAW NDCG (full-data minus hold-out twin).
# PRE-REGISTERED (written before any number): STEP 2 (rescore every final-candidate member, ≈ 3 h of 2 GPUs, separate decision) is
# justified iff I <= +1e-4 AND pooled log-rank t < 2 ("no evidence" / "rejected" with B = full-data); if log-rank t >= 2 with I > 0
# the full-data members are inflated on the ruler -> no full-composition ruler.
# Prefix s24_ keeps the finalizer alive while it runs. Markers "HO272 ..."; ends with "HO272 DONE".
#   setsid -f nohup bash jobs/s24_ho272.sh > runs/s24_ho272.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=4
log() { echo "HO272 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
PACK=/workspace/agents/ho_ruler_1116/pack; T15HO=/workspace/agents/ho_ruler_1116/t15_ho; AG=runs/agents/ho_ruler_1116
for r in nn-272 nn-274; do [ -f runs/$r/snap_states.pt ] || { log "STOP: runs/$r/snap_states.pt missing"; echo "HO272 DONE" >> runs/s19_markers.log; exit 1; }; done
[ -d runs/nn-311-ho ] && [ -d runs/nn-313-ho ] || { log "STOP: twin -ho dirs missing"; echo "HO272 DONE" >> runs/s19_markers.log; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
log "start (pid $$): held-out rescoring of nn-272 (GPU 0) and nn-274 (GPU 1)"
score() { gpu=$1; r=$2
  [ -e runs/$r-ho ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I scripts/rescore_nn.py --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-ho > runs/$r-ho.log 2>&1; }
score 0 nn-272 & score 1 nn-274 & wait
for r in nn-272 nn-274; do [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || log "WARN: runs/$r-ho incomplete ($(tail -1 runs/$r-ho.log | cut -c1-120))"; done
RO="nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $AG/ho_readout.py --pack $PACK --pair runs/nn-311-ho,runs/nn-272-ho --pair runs/nn-313-ho,runs/nn-274-ho"
$RO --name inflation-raw --json runs/ho272_raw.json > runs/ho272_raw.txt 2>&1
$RO --name inflation-fair-T15n --term T15n --terms $T15HO --beta-ref $PACK/teacher16 > runs/ho272_fair.txt 2>&1
log "RAW: $(grep -E '^verdict|pooled' -A1 runs/ho272_raw.txt | tr '\n' ' ' | cut -c1-260)"
echo "HO272 DONE" >> runs/s19_markers.log
