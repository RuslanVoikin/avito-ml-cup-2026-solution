#!/bin/bash
# h0 (26.11): STAGE 0 of the
# public solution (github hivaze/avito-personal-ranking-2026, MIT, /workspace/hivaze, patched by /workspace/agents/main/hivaze/
# patch_hivaze.py: host-inputs loader for 24 GB cards, recipes without the trajectory-encoder inputs).
# CPU now (s78 owns the GPUs): wait for the direct download of competition.zip -> extract -> 01_flatten -> 02_build_features
# (counts covisitation context exposure exploration --refit-proxy; ≈ 33 min, 43 GB RAM). GPU after s78's pull point: bit-identity check
# of the host-inputs loader on val, then two click-label teachers (teacher_hard_label_noenc: full view without encoder, width 128,
# 10 epochs, 30K exploration-like hold-out feeds), seeds 951 / 952, one per GPU (AVITO_HOST_INPUTS=1). Outputs: artifacts/runs/
# predictions/nn_hz_t95x_trainonly_{val,test}.npy -> parquet (feed_id, item_id, score) for our mix read-out. Puller: local n135.
cd /workspace/hivaze || exit 1
log() { echo "H0 $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
fin() { echo "H0 DONE" >> /workspace/avito/runs/s19_markers.log; }
freeg() { df -BG --output=avail /workspace | tail -1 | tr -dc 0-9; }
PY=/workspace/hivaze/.venv/bin/python; L=/workspace/avito/runs
export OMP_NUM_THREADS=12 NUMBA_NUM_THREADS=12 POLARS_MAX_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
END=$(( $(date +%s) + 24 * 3600 )); MARK0=$(wc -l < $L/s19_markers.log)
log "armed (pid $$): hivaze stage 0 — data, flatten, features on the CPU now; two noenc teachers after s78's GPU work"
RAW=artifacts/data/raw
until [ -f $RAW/dl.status ]; do [ "$(date +%s)" -ge "$END" ] && { log "STOP: no download"; fin; exit 1; }; sleep 30; done
grep -q DL_OK $RAW/dl.status || { log "STOP: download failed: $(tail -n 2 $RAW/dl.log | tr '\n' ' ' | cut -c1-120)"; fin; exit 1; }
log "zip $(du -h $RAW/competition.zip | cut -f1); extracting"
cp /workspace/avito/sample_submission.parquet $RAW/sample_submission.parquet
$PY -I -c "import zipfile; zipfile.ZipFile('$RAW/competition.zip').extractall('artifacts/data')" > $L/h0_unzip.log 2>&1 || { log "STOP: extract failed"; fin; exit 1; }
for s in train val test; do [ -d artifacts/data/competition/$s/impressions ] || { log "STOP: unexpected layout: $(ls artifacts/data | tr '\n' ' ')"; fin; exit 1; }; done
rm -f $RAW/competition.zip
log "extracted $(du -sh artifacts/data/competition | cut -f1); free $(freeg) GB"
nice -n 5 $PY scripts/01_flatten.py > $L/h0_flatten.log 2>&1 || { log "STOP: flatten failed: $(tail -n 1 $L/h0_flatten.log | cut -c1-140)"; fin; exit 1; }
log "flatten done ($(du -sh artifacts/data/flat | cut -f1)); free $(freeg) GB"
[ "$(freeg)" -ge 60 ] || { log "STOP: only $(freeg) GB free before the features"; fin; exit 1; }
nice -n 5 $PY scripts/02_build_features.py counts covisitation context exposure exploration --refit-proxy > $L/h0_features.log 2>&1 \
  || { log "STOP: features failed: $(tail -n 1 $L/h0_features.log | cut -c1-140)"; fin; exit 1; }
log "features done ($(du -sh artifacts/feature_cache 2>/dev/null | cut -f1)); free $(freeg) GB; waiting for s78's GPU work"
until tail -n +$((MARK0 + 1)) $L/s19_markers.log | grep -Eq "^S78 [0-9]{2}:[0-9]{2} free .*ready for pull \(|^S78 DONE"; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s78 never finished"; fin; exit 1; }; sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|[t]rain_nn_[a-z]*.py|[s]core_rulermask|[a-z]*_run.py" > /dev/null; do sleep 30; done
log "GPUs free; host-inputs check on val"
CUDA_VISIBLE_DEVICES=0 $PY /workspace/agents/main/hivaze/hv_hostcheck.py val > $L/h0_hostcheck.log 2>&1
grep -q "PASS" $L/h0_hostcheck.log || { log "STOP: host-inputs check: $(tail -n 2 $L/h0_hostcheck.log | tr '\n' ' ' | cut -c1-160)"; fin; exit 1; }
log "host-inputs check PASS; training hz_t951 (GPU 0) and hz_t952 (GPU 1)"
tr() { AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=$1 nice -n 0 $PY scripts/04_train_member.py configs/recipes/teacher_hard_label_noenc.toml \
    --seed $2 --member hz_t$2 --device cuda:0 > $L/h0_t$2.log 2>&1; }
tr 0 951 & sleep 120; tr 1 952 & wait
for s in 951 952; do log "hz_t$s: $(grep -i -E "holdout|best|val" $L/h0_t$s.log | tail -n 1 | cut -c1-150) | $(ls artifacts/runs/predictions/nn_hz_t${s}_trainonly_*.npy 2>/dev/null | wc -l) prediction files"; done
$PY -I - <<'PYEOF' > $L/h0_export.log 2>&1
import numpy as np, polars as pl
from pathlib import Path
from avito_ranker.data.flatten import read_feeds, read_flat
out = Path("/workspace/avito/runs/hz_stage0"); out.mkdir(exist_ok=True)
for split in ("val", "test"):
    feeds = read_feeds(split); sizes = feeds["M"].to_numpy()
    fid = np.repeat(feeds["feed_id"].to_numpy(), sizes); item = read_flat(split, "cand_item_id", mmap=False)
    for s in (951, 952):
        f = Path(f"artifacts/runs/predictions/nn_hz_t{s}_trainonly_{split}.npy")
        if f.exists():
            pl.DataFrame({"feed_id": fid.astype(np.int32), "item_id": np.asarray(item).astype(np.int32), "score": np.load(f).astype(np.float32)}).write_parquet(out / f"hz_t{s}_{split}.parquet")
            print(split, s, "written")
PYEOF
log "export: $(grep -c written $L/h0_export.log) parquet files ($(tail -n 1 $L/h0_export.log | cut -c1-100)); ready for pull (hz_stage0)"
t0=$(date +%s); until [ -f $L/H0_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no H0_PULLED within 60 min"; break; }; sleep 30; done
fin
