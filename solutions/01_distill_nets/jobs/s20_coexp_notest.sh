#!/bin/bash
# Time-asymmetry control for the round-23 co-exposure check (2026-11-14): the full build uses the candidate
# lists of ALL splits, so a val row's co-exposure context holds the whole test week AHEAD of it, while private test rows
# (the last days) have almost no future. Round 24 found that "shown >= 3 days after our feed" is a strong prior for cold
# items (+16-21 % contacts) with 0 % of private rows. This build drops the test lists (train + val only: a val row keeps
# <= 3 days of future, like a private row) and repeats the same val check. Reading: the round-23 GO counts only if the cold-row
# residual over B also holds here. Starts after the full build (COEXP DONE / FAILED); nice 19; markers "COEXP-NOTEST ...".
cd /workspace/avito || exit 1
source scripts/remote_env.sh
log() { echo "COEXP-NOTEST $*" >> runs/s19_markers.log; }
log "armed (waits for the full co-exposure build)"
until grep -q -E "^COEXP (DONE|FAILED)" runs/s19_markers.log 2>/dev/null; do sleep 60; done
ARGS=$(for d in $(ls -d data/compact/train_*_*) data/compact/val; do printf -- "--split %s " "$d"; done)
log "building without the test lists (nice 19)"
nice -n 19 .venv/bin/python -I runs/proposals/r23_build_coexposure.py $ARGS --out runs/coexp_notest --method spectral \
  --check data/compact/val --i2v runs/i2v_model/val_i2v.parquet --ref runs/blend-45-b-multi-hyb20-x/val_scores.npy \
  > runs/coexp_notest.log 2>&1 || { log "FAILED (runs/coexp_notest.log): $(tail -1 runs/coexp_notest.log | cut -c1-200)"; exit 1; }
.venv/bin/python -I - <<'PY' >> runs/s19_markers.log
import re
for line in open("runs/coexp_notest.log"):
    if "exposures): rows with the score" not in line:
        continue
    view = line.split(" ", 1)[0]
    share = float(re.search(r"rows with the score ([0-9.]+)", line).group(1))
    auc = float(re.search(r"within-feed AUC ([0-9.]+)", line).group(1))
    cold = re.search(r"rows without item2vec ([0-9.]+) \+- ([0-9.]+)", line)
    allr = re.search(r"residual over --ref: all rows ([0-9.]+) \+- ([0-9.]+)", line)
    est, se = (float(cold.group(1)), float(cold.group(2))) if cold else (float("nan"), float("nan"))
    go = (est >= 0.52 and est - 0.5 >= 2.5 * se) or auc >= 0.55
    drop = est <= 0.51 and auc <= 0.53
    print(f"COEXP-NOTEST {view}: rows with a vector {share:.3f}, AUC all {auc:.4f}; residual over B all "
          f"{allr.group(1) if allr else '?'} +- {allr.group(2) if allr else '?'}, cold {est:.4f} +- {se:.4f} -> "
          f"{'GO' if go else ('DROP' if drop else 'GREY')}")
PY
log "DONE ($(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9') GB free)"
