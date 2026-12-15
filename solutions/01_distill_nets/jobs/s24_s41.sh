#!/bin/bash
# s41 ARMED 2026-11-19 ~23:40 MSK
# (round 27 pass 7, runs/agents/research_1119/maskruler/s41_masked_ruler_draft.sh, md5 b5758876). Main-session change: the start gate
# waits for the END of s40 (S40 "ready for pull" / STOP / DONE marker) and only then for free GPUs; the draft's GPU-only wait would
# have started in the gap between s39 and s40 and then shared the GPUs with s40's training. Deadline for the start: 09:30 UTC.
# MASKED RULER: re-score the hold-out students on the held-out randomized train feeds with their behavioural vectors hidden as on
# test (avito.nn age mask 0.009 / 0.025 / 0.50 / 0.88 by listing age + history mask), export a second ruler cache. Inference only.
# Why: the ruler's vector coverage is 0.57 (test 0.36; 30 % of the test feeds are below 0.3, the ruler has 1,767 such feeds), so at
# the test's coverage it cannot resolve the family shares (S31 0.6 -> 0.4: +0.0002 +- 0.0005; "F5N only": +0.0015 +- 0.0006), val
# resolves +-0.0003. The masked ruler gives ~44K labelled contiguous feeds at the test's coverage:
# pair se ~0.0002. It decides the share of the head group in the finals and reads s39 / any later recipe at test-like coverage.
# Cost: ~4 min of val scoring + 8 chunks x 6 snapshots per member; s37x needed ~15 min per member -> 16 members on 2 GPUs ~ 2 h, ~$2.5.
# GPU co-location rule: starts only when no train / rescore process runs (chain it after "S40 DONE", or run it on an idle box).
# Files: copy runs/agents/research_1119/maskruler/ to /workspace/agents/research_1119/maskruler/ first.
#   copy as jobs/s24_s41.sh on the box;  setsid -f nohup bash jobs/s24_s41.sh > runs/s24_s41.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
source scripts/remote_env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "S41 $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S41 DONE" >> runs/s19_markers.log; }
T=/workspace/agents/research_1119/maskruler
M=(nn-401 nn-411 nn-402 nn-412 nn-403 nn-413 nn-404 nn-414 nn-312 nn-311 nn-314 nn-313 nn-441 nn-442 nn-443 nn-444)
log "armed (pid $$): masked ruler for ${#M[@]} hold-out students (age mask 0.009,0.025,0.50,0.88 + history mask); starts after the end of S40"
GO_END=$(date -d "2026-11-20 09:30 UTC" +%s)
until grep -qE "^S40 .*(ready for pull|STOP)|^S40 DONE" runs/s19_markers.log 2>/dev/null; do
  [ "$(date +%s)" -ge "$GO_END" ] && { log "STOP: no end of S40 by 09:30 UTC"; fin; exit 0; }
  sleep 60
done
log "end of S40 seen ($(grep -E '^S40 ' runs/s19_markers.log | tail -1 | cut -c1-120)); waiting for free GPUs"
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py|score_(vmask|rulermask).py" > /dev/null; do
  [ "$(date +%s)" -ge "$GO_END" ] && { log "STOP: GPUs still busy at 09:30 UTC"; fin; exit 0; }
  sleep 60
done
for f in score_rulermask.py export_ruler_cache_masked.py; do [ -f $T/$f ] || { log "STOP: $T/$f missing"; fin; exit 1; }; done
[ -d runs/randp ] && [ -d runs/multi_clean_tables ] && [ -f /workspace/agents/main/ruler_cache/meta.json ] || { log "STOP: randp / tables / base ruler cache missing"; fin; exit 1; }
free=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
[ "${free:-0}" -ge 3 ] || { log "STOP: only ${free} GB free (needs ~1.3 GB)"; fin; exit 1; }
TRAIN=$(ls -d data/compact/train_*_* | tr '\n' ' '); SPL=$(for d in $TRAIN; do printf -- "--score-split %s " "$d"; done)
# smoke (final checkpoint, one chunk): masked vs plain scores of the same weights on the held-out feeds of train_000_063
rm -rf runs/smoke-s41m runs/smoke-s41p
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I $T/score_rulermask.py -- --run runs/${M[0]} --skip-test --heldout-randp runs/randp \
  --score-split data/compact/train_000_063 --out runs/smoke-s41m > runs/smoke-s41m.log 2>&1 || { log "STOP: masked smoke failed (runs/smoke-s41m.log)"; fin; exit 1; }
CUDA_VISIBLE_DEVICES=0 timeout 1800 .venv/bin/python -I scripts/rescore_nn.py --run runs/${M[0]} --skip-test --heldout-randp runs/randp \
  --score-split data/compact/train_000_063 --out runs/smoke-s41p > runs/smoke-s41p.log 2>&1 || { log "STOP: plain smoke failed (runs/smoke-s41p.log)"; fin; exit 1; }
grep -q "^\[rulermask\] train_000_063: candidate vectors kept 0\.[3-7]" runs/smoke-s41m.log || { log "STOP: the mask line is missing or the kept share is off ($(grep rulermask runs/smoke-s41m.log | head -1 | cut -c1-140))"; fin; exit 1; }
.venv/bin/python -I - > runs/smoke-s41.txt 2>&1 <<'PY' || { log "STOP: smoke check failed ($(tail -1 runs/smoke-s41.txt | cut -c1-160))"; fin; exit 1; }
import sys
import numpy as np
sys.path.insert(0, "/workspace/avito/src")
from avito.metric import ndcg_per_feed
P = "/workspace/agents/ho_ruler_1116/pack"; c = "train_000_063"
off = np.load(f"{P}/{c}_off.npy").astype(np.int64); y = np.load(f"{P}/{c}_target.npy").astype(np.float64); rows = np.load(f"{P}/{c}_rows.npy")
m = np.load(f"runs/smoke-s41m/{c}_ho_scores.npy").astype(np.float64); p = np.load(f"runs/smoke-s41p/{c}_ho_scores.npy").astype(np.float64)
assert np.array_equal(np.load(f"runs/smoke-s41m/{c}_ho_rows.npy"), rows) and np.array_equal(np.load(f"runs/smoke-s41p/{c}_ho_rows.npy"), rows), "rows differ from the pack"
assert len(m) == len(p) == len(y) and np.isfinite(m).all() and np.isfinite(p).all(), "bad scores"
sizes = np.diff(off); feed = np.repeat(np.arange(len(sizes)), sizes)
z = lambda s: (s - (np.bincount(feed, s) / sizes)[feed]) / (np.sqrt(np.bincount(feed, (s - (np.bincount(feed, s) / sizes)[feed]) ** 2) / sizes)[feed] + 1e-9)
corr = float(np.mean(z(m) * z(p))); nm, npl = ndcg_per_feed(off, y, m).mean(), ndcg_per_feed(off, y, p).mean()
assert 0.5 < corr < 0.998, f"within-feed correlation masked ~ plain {corr:.4f}: the mask did nothing or broke the scores"
print(f"smoke: {len(sizes)} feeds, within-feed corr masked ~ plain {corr:.4f}, NDCG plain {npl:.5f} -> masked {nm:.5f} ({nm - npl:+.5f})")
PY
log "smoke OK ($(tail -1 runs/smoke-s41.txt | cut -c1-150))"
rm -rf runs/smoke-s41m runs/smoke-s41p
score() { gpu=$1; r=$2
  [ -f runs/$r/snap_states.pt ] || { log "$r: no snap_states.pt -> skipped (snapshot means only, so that members stay comparable)"; return; }
  [ -e runs/$r-hom ] || CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -I $T/score_rulermask.py -- --run runs/$r --snap-states 6 --skip-test --heldout-randp runs/randp $SPL --out runs/$r-hom > runs/$r-hom.log 2>&1; }
for ((i = 0; i < ${#M[@]}; i += 2)); do score 0 ${M[$i]} & score 1 ${M[$((i + 1))]} & wait; done
done_list=""; for r in "${M[@]}"; do [ -f runs/$r-hom/run.json ] && done_list="$done_list $r" || log "masked rescoring of $r missing ($(tail -1 runs/$r-hom.log 2>/dev/null | cut -c1-120))"; done
log "rescoring done:$done_list; free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB"
nice -n 19 env OMP_NUM_THREADS=2 .venv/bin/python -I $T/export_ruler_cache_masked.py $done_list > runs/s41_export.log 2>&1 \
  && log "export done ($(grep '^base written' runs/s41_export.log | cut -c1-200))" || log "export FAILED ($(tail -2 runs/s41_export.log | tr '\n' ' ' | cut -c1-200))"
log "ready for pull (/workspace/agents/main/ruler_cache_masked -> local runs/ruler_cache_masked)"
t0=$(date +%s)
until [ -f runs/S41_PULLED ]; do [ $(( $(date +%s) - t0 )) -ge 3600 ] && { log "no S41_PULLED within 60 min -> release the box"; break; }; sleep 30; done
fin
