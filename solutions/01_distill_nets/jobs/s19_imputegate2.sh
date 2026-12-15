#!/bin/bash
# Re-run of the round-20 imputation gate's scoring after the rescore_nn.py --snap-states fix (the device-tensor cand_off);
# the imputed val table runs/i2v_imputed_tables was built by jobs/s19_imputegate.sh.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "IMPUTEGATE2 $*" >> runs/s19_markers.log; }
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
  log "$f: $(grep -E '^A |covered contacts +n|other contacts +n' runs/imputegate_$f.txt | tr -s ' ' | tr '\n' ' ' | cut -c1-330)"
done
log DONE
