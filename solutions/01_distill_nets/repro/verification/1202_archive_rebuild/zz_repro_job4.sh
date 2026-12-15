#!/bin/bash
# Fourth check (02.12): the 5 reference members behind the two blend constants (s_beta 0.0274 from val betas, w_n 0.488955
# from test) re-scored from their snapshot weights; nn-184 / 192 / 194 need the deleted runs/multi_tables -> rebuilt (aud_model + i2v_model).
set -u
Z=/workspace/zz_repro4; Z3=/workspace/zz_repro3; mkdir -p $Z
log() { echo "Z4 $(date -u +%H:%M:%S) $*" >> $Z/log.txt; }
until grep -q "Z3 DONE" $Z3/log.txt 2>/dev/null; do sleep 30; done
cd /workspace/avito
PY=".venv/bin/python -I"
SPLITS="$(ls -d data/compact/train_*_* | tr '\n' ' ') data/compact/val data/compact/test"
ARGS=$(for d in $SPLITS; do printf -- "--split %s " "$d"; done)
log "start; free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
nice -n 10 $PY scripts/build_audience.py $ARGS --out $Z/aud_model > $Z/aud_model.log 2>&1; log "aud_model rc $?"
for d in data/compact/val data/compact/test; do nice -n 10 $PY scripts/build_multi_tables.py $Z/multi_tables runs/i2v_model,$Z/aud_model $d > $Z/mt_$(basename $d).log 2>&1 & done; wait
log "multi_tables: $(ls $Z/multi_tables | tr '\n' ' ')"
$PY scripts/rescore_nn.py --run runs/nn-231 --snap-states 6 --out $Z/nn-231 > $Z/nn-231.log 2>&1; log "nn-231 rc $?"
$PY scripts/rescore_nn.py --run runs/nn-233 --snap-states 6 --out $Z/nn-233 > $Z/nn-233.log 2>&1; log "nn-233 rc $?"
$PY scripts/rescore_nn.py --run runs/nn-184 --snap-states 6 --i2v-dir $Z/multi_tables --out $Z/nn-184 > $Z/nn-184.log 2>&1; log "nn-184 rc $?"
$PY scripts/rescore_nn.py --run runs/nn-192 --snap-states 6 --i2v-dir $Z/multi_tables --out $Z/nn-192 > $Z/nn-192.log 2>&1; log "nn-192 rc $?"
$PY scripts/rescore_nn.py --run runs/nn-194 --snap-states 6 --i2v-dir $Z/multi_tables,$Z3/aud_small_tables --out $Z/nn-194 > $Z/nn-194.log 2>&1; log "nn-194 rc $?"
$PY - >> $Z/log.txt 2>&1 <<'PYT'
import sys; sys.path.insert(0, "src")
import numpy as np
from avito.metric import ndcg_per_feed
def ld(split):
    off = np.load(f"data/compact/{split}/cand_off.npy").astype(np.int64); return off, np.repeat(np.arange(len(off) - 1), np.diff(off))
y = np.load("data/compact/val/cand_target.npy").astype(np.float64)
def z(x, off, feed):
    x = x.astype(np.float64); n = len(off) - 1; cnt = np.diff(off); c = x - (np.bincount(feed, x, n) / cnt)[feed]
    return c / (np.sqrt(np.bincount(feed, c * c, n) / cnt)[feed] + 1e-9)
for m in ("nn-231", "nn-233", "nn-184", "nn-192", "nn-194"):
    for split in ("val", "test"):
        try:
            a = np.load(f"/workspace/zz_repro4/{m}/{split}_scores.npy"); b = np.load(f"runs/{m}/{split}_scores_snap.npy")
        except Exception as e:
            print(f"Z4 CMP {m} {split}: missing ({e})"); continue
        off, feed = ld(split); za, zb = z(a, off, feed), z(b, off, feed); n = len(off) - 1
        corr = float(np.mean(np.bincount(feed, za * zb, n) / np.diff(off)))
        top = lambda s: np.lexsort((-s, feed))[off[:-1]]
        extra = f" NDCG {ndcg_per_feed(off, y, a).mean():.5f} vs {ndcg_per_feed(off, y, b).mean():.5f}" if split == "val" else ""
        print(f"Z4 CMP {m} {split}: within-feed corr {corr:.6f} top-1 changed {np.mean(top(za) != top(zb)) * 100:.2f} %{extra}")
PYT
log "ALL PARTS FINISHED"
echo "Z4 DONE" >> $Z/log.txt
