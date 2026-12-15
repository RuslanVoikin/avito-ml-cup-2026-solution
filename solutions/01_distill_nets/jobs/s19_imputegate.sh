#!/bin/bash
# Round-20 gate for content -> vector imputation (2026-11-13 night, GPU 1 is idle between nn-192 / nn-193 and the family):
# replace every val item's real item2vec vector by an out-of-fold ridge prediction from its content embedding
# (runs/proposals/r20_impute_vectors.py --mode replace), re-score nn-183's honest snapshot (6 states) on val with the real
# and with the imputed table, and read both against the content-only nn-178 on the contacts that have a vector
# (runs/proposals/r19_view_gain_by_coverage.py). If most of the vector gain on covered contacts survives imputation, filling
# vectors for cold items (--mode fill) is worth a twin student. Results: runs/imputegate_*.txt and markers.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
LIMIT=$(date -d "2026-11-14 02:00 UTC" +%s)
done_run() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
gpu_free() { [ "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
log() { echo "IMPUTEGATE $*" >> runs/s19_markers.log; }
log "armed (waits for nn-192 / nn-193 and a free GPU 1)"
until { done_run nn-192 && done_run nn-193 && gpu_free 1; } || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
if ! { done_run nn-192 && done_run nn-193 && gpu_free 1; }; then log "not run: GPU 1 not free by the limit"; exit 0; fi
nice -n 10 .venv/bin/python -I runs/proposals/r20_impute_vectors.py runs/i2v_model runs/i2v_imputed_replace --mode replace --target data/compact/val --write-model > runs/imputegate_impute.txt 2>&1 \
  && nice -n 10 .venv/bin/python -I scripts/build_i2v_tables.py runs/i2v_imputed_replace runs/i2v_imputed_tables data/compact/val > runs/imputegate_tables.txt 2>&1
if [ ! -f runs/i2v_imputed_tables/val_i2v.npz ]; then log "FAILED: imputation or table (runs/imputegate_impute.txt)"; exit 1; fi
log "imputed: $(grep -i -m1 'fidelity\|cosine' runs/imputegate_impute.txt | cut -c1-120)"
for v in real imp; do
  over=""; [ "$v" = imp ] && over="--i2v-dir runs/i2v_imputed_tables"
  rm -rf runs/nn-183-$v
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -I scripts/rescore_nn.py --run runs/nn-183 --skip-test --snap-states 6 $over --out runs/nn-183-$v > runs/imputegate_rescore_$v.txt 2>&1 || log "FAILED rescore $v"
done
R=".venv/bin/python -I runs/proposals/r19_view_gain_by_coverage.py data/compact/val"
$R runs/nn-178/val_scores_snap.npy runs/nn-183-real/val_scores.npy --cover runs/i2v_model > runs/imputegate_real_vs_content.txt 2>&1
$R runs/nn-178/val_scores_snap.npy runs/nn-183-imp/val_scores.npy --cover runs/i2v_model > runs/imputegate_imp_vs_content.txt 2>&1
$R runs/nn-183-real/val_scores.npy runs/nn-183-imp/val_scores.npy --cover runs/i2v_model > runs/imputegate_imp_vs_real.txt 2>&1
for f in real_vs_content imp_vs_content imp_vs_real; do
  log "$f: $(grep -E '^A |covered contacts +n|covered - other' runs/imputegate_$f.txt | tr -s ' ' | tr '\n' ' ' | cut -c1-330)"
done
log DONE
