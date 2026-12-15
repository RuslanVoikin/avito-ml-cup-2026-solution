#!/bin/bash
# Third check (02.12): rebuild what was DELETED — the clean audience model and the
# multi_clean tables (val / test / train_448_511), the small-audience model + tables, teacher16 (rescoring nn-184 / 192 / 194 + make_teacher),
# the GitHub feature cache for val / test, our f5n columns in it — and compare with every stored copy. Outputs only under /workspace/zz_repro3.
set -u
Z=/workspace/zz_repro3; mkdir -p $Z
log() { echo "Z3 $(date -u +%H:%M:%S) $*" >> $Z/log.txt; }
freeg() { df -BG --output=avail /workspace | tail -1 | tr -dc 0-9; }
cd /workspace/avito
PY=".venv/bin/python -I"
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' ')
SPLITS="$TRAIN data/compact/val data/compact/test"
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
log "start; free $(freeg) GB; code md5: $(md5sum scripts/build_audience.py scripts/build_i2v_tables.py scripts/build_multi_tables.py scripts/make_teacher.py scripts/rescore_nn.py | cut -c1-8 | tr '\n' ' ')"
log "snap_states of the 5 reference members: $(for m in nn-184 nn-192 nn-194 nn-231 nn-233; do [ -f runs/$m/snap_states.pt ] && echo -n "$m yes " || echo -n "$m no "; done)"
cat > $Z/cmp_npz.py <<'PYC'
import sys, numpy as np
new, old = np.load(sys.argv[1]), np.load(sys.argv[2])
kn, ko = sorted(new.files), sorted(old.files)
bad = [k for k in ko if k not in kn or not np.array_equal(new[k], old[k])]
print(f"keys new {len(kn)} stored {len(ko)}; arrays differing: {bad if bad else 'none'}")
PYC
# ---- A: clean audience model -> multi_clean tables (val, test, train_448_511) vs the stored tables
( nice -n 10 $PY scripts/build_audience.py $ARGS --out $Z/aud5_clean_model --drop-shown > $Z/aud5.log 2>&1; log "A aud5_clean_model rc $?"
  for d in data/compact/val data/compact/test data/compact/train_448_511; do
    nice -n 10 $PY scripts/build_multi_tables.py $Z/multi_clean_tables runs/i2v_model,$Z/aud5_clean_model $d > $Z/mct_$(basename $d).log 2>&1 &
  done; wait
  for s in val test train_448_511; do log "A multi_clean_tables/${s}_i2v.npz: $($PY $Z/cmp_npz.py $Z/multi_clean_tables/${s}_i2v.npz runs/multi_clean_tables/${s}_i2v.npz 2>&1 | tail -1)"; done ) &
# ---- B: small-audience model -> tables for the 8 train chunks (candidate rows only), needed to re-score nn-194
( nice -n 10 $PY scripts/build_audience.py $ARGS --out $Z/aud_small_model --min-count 1 --max-count 4 --count-col --drop-shown --cand-vocab > $Z/audsmall.log 2>&1
  log "B aud_small_model rc $?"
  for d in $SPLITS; do CAND_ONLY=1 nice -n 10 $PY scripts/build_i2v_tables.py $Z/aud_small_model $Z/aud_small_tables $d > $Z/ast_$(basename $d).log 2>&1 & done; wait
  log "B aud_small_tables: $(ls $Z/aud_small_tables | wc -l) files, $(du -sh $Z/aud_small_tables | cut -f1); free $(freeg) GB" ) &
BPID=$!
# ---- C (GPU): teacher16 = make_teacher over the train re-scores of nn-184 / nn-192 (clean tables) and nn-194 (clean + small audience)
SCORE=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
$PY scripts/rescore_nn.py --run runs/nn-184 --skip-test $SCORE --i2v-dir runs/multi_clean_tables --out $Z/nn-184-trc > $Z/trc184.log 2>&1; log "C nn-184 rescored rc $?"
$PY scripts/rescore_nn.py --run runs/nn-192 --skip-test $SCORE --i2v-dir runs/multi_clean_tables --out $Z/nn-192-trc > $Z/trc192.log 2>&1; log "C nn-192 rescored rc $?"
wait $BPID
$PY scripts/rescore_nn.py --run runs/nn-194 --skip-test $SCORE --i2v-dir runs/multi_clean_tables,$Z/aud_small_tables --out $Z/nn-194-trc > $Z/trc194.log 2>&1; log "C nn-194 rescored rc $?"
CH=$(for d in $TRAIN; do printf -- "--split %s " "$d"; done)
$PY scripts/make_teacher.py $CH --run $Z/nn-184-trc --run $Z/nn-192-trc --run $Z/nn-194-trc --out $Z/teacher16 > $Z/teacher16.log 2>&1; log "C make_teacher rc $?"
$PY - >> $Z/log.txt 2>&1 <<'PYT'
import numpy as np, glob, os
for f in sorted(glob.glob("/workspace/avito/runs/teacher16/train_*_scores.npy")):
    n = "/workspace/zz_repro3/teacher16/" + os.path.basename(f)
    if not os.path.exists(n): print("Z3 C teacher16", os.path.basename(f), "NOT REBUILT"); continue
    a, b = np.load(n).astype(np.float64), np.load(f).astype(np.float64); d = np.abs(a - b)
    print(f"Z3 C teacher16 {os.path.basename(f)} identical {np.array_equal(a, b)} corr {np.corrcoef(a, b)[0, 1]:.8f} max|diff| {d.max():.3g} mean|diff| {d.mean():.3g}")
PYT
wait
# ---- D: GitHub feature cache (val / test) and our f5n columns in it
cd /workspace/hivaze
nice -n 10 .venv/bin/python scripts/02_build_features.py counts covisitation context exposure exploration --splits val test --out-dir $Z/hzfeat > $Z/hzfeat.log 2>&1; log "D hivaze features rc $?"
mkdir -p $Z/hzf5n_fc $Z/hzf5n_rc && cp configs/recipes/model_full_noenc.toml configs/recipes/teacher_hard_label_noenc.toml $Z/hzf5n_rc/
nice -n 10 .venv/bin/python -I $Z/code3/hz_f5n_features.py > $Z/hzf5n.log 2>&1; log "D f5n columns rc $?"
for s in val test; do
  n=0; d=0; for f in $(cd $Z/hzfeat/$s 2>/dev/null && ls); do [ -f artifacts/feature_cache/$s/$f ] || continue; n=$((n+1)); cmp -s $Z/hzfeat/$s/$f artifacts/feature_cache/$s/$f || { d=$((d+1)); echo "hzfeat $s/$f" >> $Z/diff.txt; }; done
  log "D hivaze feature arrays $s: $n compared, $d differ (rebuilt $(ls $Z/hzfeat/$s 2>/dev/null | wc -l))"
  n=0; d=0; for f in $(cd $Z/hzf5n_fc/$s 2>/dev/null && ls); do n=$((n+1)); cmp -s $Z/hzf5n_fc/$s/$f artifacts/feature_cache/$s/$f || { d=$((d+1)); echo "f5n $s/$f" >> $Z/diff.txt; }; done
  log "D f5n columns $s: $n compared, $d differ"
done
for t in model_full_noenc_f5n.toml teacher_hard_label_noenc_f5n.toml; do cmp -s $Z/hzf5n_rc/$t configs/recipes/$t && log "D recipe $t identical" || log "D recipe $t DIFFERS"; done
log "ALL PARTS FINISHED; free $(freeg) GB"
echo "Z3 DONE" >> $Z/log.txt
