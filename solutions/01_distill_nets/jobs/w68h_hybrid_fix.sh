#!/bin/bash
# w68h (24.11 ~15:45 MSK): research_1123 «ИСПРАВЛЕНИЕ» (runs/agents/research_1123/patches/lag/README.md, REPORT «Дополнение 8»).
# The lagged item2vec of s68 phase A was trained again -> other coordinates (cos 0.44 with runs/i2v_model); students read raw coordinates,
# so the raw lagged table would measure the rotation, not the lag. HYBRID table = presence from the lagged vocabulary, values of the
# production model bit for bit. The raw table is moved OFF the read path FIRST (s68 phase B and s69 s_lag read runs/lagval/tables), so
# nothing can read it even if the fix fails; on success runs/lagval/HYBRID_OK holds the table's md5 (checked by the re-armed s68).
# Then (CPU) the NLf vocabularies: self-check of the count against the s68 model, pseudo-test cuts (runs/lagvocab_check, runs/lagvocab).
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export OMP_NUM_THREADS=4
log() { echo "W68H $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
PY=.venv/bin/python; LAG=/workspace/agents/main/lag; FIX=$LAG/make_lag_i2v_fix.py; VOC=$LAG/build_lag_vocab.py
[ "$(md5sum < $FIX | cut -c1-8)" = bf08014a ] && [ "$(md5sum < $VOC | cut -c1-8)" = 7452ad8e ] || { log "STOP: fix / vocab md5"; exit 1; }
[ -f runs/lagval/tables/val_i2v.npz ] && [ ! -e runs/lagval/tables_raw_BROKEN ] && [ ! -e runs/lagval/i2v_hybrid ] && [ ! -e runs/lagval/tables_h ] \
  || { log "STOP: unexpected runs/lagval state"; exit 1; }
mv runs/lagval/tables runs/lagval/tables_raw_BROKEN || { log "STOP: could not move the raw table away"; exit 1; }
log "raw lagged table moved to runs/lagval/tables_raw_BROKEN; building the hybrid"
nice -n 10 $PY -I $FIX --full runs/i2v_model --lag runs/lagval/i2v_model --split data/compact/val \
    --out-hybrid runs/lagval/i2v_hybrid --check-table runs/multi_clean_tables/val_i2v.npz > runs/lagval/fix.log 2>&1 \
  || { log "STOP: hybrid fix failed ($(tail -1 runs/lagval/fix.log | cut -c1-150)); no table on the read path"; exit 1; }
grep -q "max |difference| 0.00e+00" runs/lagval/fix.log || { log "STOP: --check-table not bit-exact; no table on the read path"; exit 1; }
nice -n 10 $PY -I scripts/build_multi_tables.py runs/lagval/tables_h runs/lagval/i2v_hybrid,runs/lagval/aud_model data/compact/val > runs/lagval/tables_h.log 2>&1 \
  || { log "STOP: hybrid tables failed ($(tail -1 runs/lagval/tables_h.log | cut -c1-150)); no table on the read path"; exit 1; }
[ -f runs/lagval/tables_h/val_i2v.npz ] && mv runs/lagval/tables_h runs/lagval/tables || { log "STOP: swap failed"; exit 1; }
md5=$(md5sum < runs/lagval/tables/val_i2v.npz | cut -c1-8); echo "$md5" > runs/lagval/HYBRID_OK
log "hybrid table in place (md5 $md5): $(grep -o 'raw cosine.*map [+0-9.]*' runs/lagval/fix.log); $(grep -o 'candidates with a vector.*events [0-9.]*' runs/lagval/tables_h.log)"
ALL=$(for d in data/compact/train_*_* data/compact/val data/compact/test; do printf -- "--split %s " "$d"; done)
TRAIN=$(for d in data/compact/train_*_*; do printf -- "--split %s " "$d"; done)
nice -n 10 $PY -I $VOC $ALL --cut 1789506000 --check-against runs/lagval/i2v_model/items.npy --out runs/lagvocab_check > runs/lagvocab_check.log 2>&1 \
  || { log "vocab self-check failed ($(tail -1 runs/lagvocab_check.log | cut -c1-150))"; exit 1; }
log "vocab self-check: $(grep -o 'identical to the trained.*\|DIFFERENT.*' runs/lagvocab_check.log | head -1)"
nice -n 10 $PY -I $VOC $TRAIN --late-from 2026-09-17 --cut 2026-09-10 --cut 2026-09-11 --cut 2026-09-12 --cut 2026-09-13 --cut 2026-09-16 \
    --out runs/lagvocab > runs/lagvocab.log 2>&1 || { log "NLf vocab failed ($(tail -1 runs/lagvocab.log | cut -c1-150))"; exit 1; }
log "NLf vocab done: $(grep -o 'closest: cut[0-9]*' runs/lagvocab.log)"
