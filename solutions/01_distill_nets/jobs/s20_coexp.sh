#!/bin/bash
# Research round 23 (2026-11-14): co-exposure item views from the feeds' candidate lists, built
# on the box CPU next to the teacher-16 family (nice 19, after the family's table builds), with the builder's own val check.
# Pre-registered rule (round 23), per view: GO (a student pair after the family) if the residual over B on rows without an
# item2vec vector is >= 0.52 and >= 2.5 se above 0.5, or the within-feed AUC on all scored rows is >= 0.55; DROP if that
# residual is <= 0.51 and the AUC <= 0.53; otherwise GREY. Markers "COEXP ..." in runs/s19_markers.log.
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "COEXP $*" >> runs/s19_markers.log; }
log "armed (waits for the family's table builds)"
until grep -q -E "T16 (memory-mapped table check|STOP|FAILED)" runs/s19_markers.log 2>/dev/null; do sleep 60; done
ARGS=$(for d in $(ls -d data/compact/train_*_*) data/compact/val data/compact/test; do printf -- "--split %s " "$d"; done)
log "building (nice 19)"
nice -n 19 .venv/bin/python -I runs/proposals/r23_build_coexposure.py $ARGS --out runs/coexp_model --method both \
  --check data/compact/val --i2v runs/i2v_model/val_i2v.parquet --ref runs/blend-45-b-multi-hyb20-x/val_scores.npy \
  > runs/coexp_model.log 2>&1 || { log "FAILED (runs/coexp_model.log): $(tail -1 runs/coexp_model.log | cut -c1-200)"; exit 1; }
.venv/bin/python -I - <<'PY' >> runs/s19_markers.log
import re
for line in open("runs/coexp_model.log"):
    if "exposures): rows with the score" not in line:
        continue
    view = line.split(" ", 1)[0]
    auc = float(re.search(r"within-feed AUC ([0-9.]+)", line).group(1))
    cold = re.search(r"rows without item2vec ([0-9.]+) \+- ([0-9.]+)", line)
    allr = re.search(r"residual over --ref: all rows ([0-9.]+) \+- ([0-9.]+)", line)
    est, se = (float(cold.group(1)), float(cold.group(2))) if cold else (float("nan"), float("nan"))
    go = (est >= 0.52 and est - 0.5 >= 2.5 * se) or auc >= 0.55
    drop = est <= 0.51 and auc <= 0.53
    verdict = "GO" if go else ("DROP" if drop else "GREY")
    print(f"COEXP {view}: AUC all {auc:.4f}; residual over B all {allr.group(1) if allr else '?'} +- {allr.group(2) if allr else '?'}, "
          f"cold {est:.4f} +- {se:.4f} -> {verdict}")
PY
log "DONE ($(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9') GB free)"
