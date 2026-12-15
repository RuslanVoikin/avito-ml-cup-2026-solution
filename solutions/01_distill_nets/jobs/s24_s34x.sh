#!/bin/bash
# s34x v3 (2026-11-18 ~08:50 MSK; v2 ~08:58 adds the cross-fitted kind weights, ho_weights.py; v3 ~11:38 adds the
# public-like / weekday objectives; v4 ~11:58 adds the richness-gated switch, ho_gate.py): CPU-only ruler reads that need the s34 hold-out members; runs after "S34 DONE" and keeps the
# box alive for ≈ 15–20 min (prefix s24_ keeps the finalizer waiting), so that nothing has to be run by hand before the STOP.
# No GPU use (ho_compose.py is numpy), nothing next to training (it starts only after S34 DONE and no train / rescore process).
#   setsid -f nohup bash jobs/s24_s34x.sh > runs/s24_s34x.out 2>&1 < /dev/null
cd /workspace/avito || exit 1
log() { echo "S34X $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
fin() { echo "S34X DONE" >> runs/s19_markers.log; }
HC=/workspace/agents/main/ho_compose.py; P=/workspace/agents/ho_ruler_1116/pack
log "armed (pid $$); waiting for S34 DONE"
until grep -q "^S34 DONE" runs/s19_markers.log; do sleep 60; done
until ! pgrep -f "[s]cripts/(train|rescore)_nn.py" > /dev/null; do sleep 60; done
for r in nn-311 nn-312 nn-313 nn-314 nn-381 nn-382 nn-383 nn-384 nn-391 nn-392 nn-393 nn-394; do
  [ "$(ls runs/$r-ho/train_*_ho_scores.npy 2>/dev/null | wc -l)" = 8 ] || { log "STOP: runs/$r-ho incomplete"; fin; exit 1; }
done
grep -q "private-mix" $HC && grep -q '"~"' $HC && grep -q -- "--objective" /workspace/agents/main/ho_weights.py && [ -f /workspace/agents/main/ho_gate.py ] || { log "STOP: ho_compose.py is not v4 / no ho_weights.py"; fin; exit 1; }
F4="nn-311,nn-312,nn-313,nn-314"; S33="nn-381,nn-382,nn-383,nn-384"; T15H="nn-393,nn-394"; C2="nn-391,nn-392"
F8="$F4,$S33"; F10="$F8,$T15H"
RUN="nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I $HC"
# (a) members / kinds (ref = the clean f5-blind twins, as B3 is the ref in production)
$RUN --ref $C2 --blend "F8:0=$F8" --blend "F4:0=$F4" --blend "S33only:0=$S33" --blend "F10:0=$F10" \
  --blend "F8swapT15:0=$F4,nn-381,nn-382,$T15H" --blend "T15Honly:0=$T15H" --blend "C2only:0=$C2" \
  --json runs/s34x_kinds.json > runs/s34x_kinds.txt 2>&1
# (b) anti-share probes: negative f5-blind share (share_gap_1118.py)
$RUN --ref $C2 --blend "F10:0=$F10" --blend "A05:0=$F10,$F10,$F10,$F10,~nn-391,~nn-392" --blend "A11:0=$F10,$F10,~nn-391,~nn-392" \
  --blend "A25:0=$F10,~nn-391,~nn-392" --blend "C9:0=$F10,$F10,$C2" --json runs/s34x_anti.json > runs/s34x_anti.txt 2>&1
# (c) term weights on the larger hold-out set (s fixed 0 vs the beta-rule; w_n x0 / x2)
$RUN --ref $C2 --blend "F10:0=$F10" --blend "F10s0:0@1@0=$F10" --blend "F10wn0:0@0=$F10" --blend "F10wn2:0@2=$F10" \
  --json runs/s34x_terms.json > runs/s34x_terms.txt 2>&1
# (d) cross-fitted kind weights for the private mix (ho_weights.py; clean twins may go negative = anti-share)
nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I /workspace/agents/main/ho_weights.py --kind f5n=nn-312,nn-314 --kind f5r=nn-311,nn-313 \
  --kind hT15n=$S33 --kind hT15=$T15H --kind clean=$C2 --neg-ok clean --ref $C2 --json runs/s34x_weights.json > runs/s34x_weights.txt 2>&1
# v3: the same tuning for public-like block hours and for Mon-Fri, so that a time-conditional recipe (different kind weights for the
# test's public vs private feeds) can be judged: it only pays if the optima differ
for ob in publike weekday; do
  nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I /workspace/agents/main/ho_weights.py --objective $ob --kind f5n=nn-312,nn-314 --kind f5r=nn-311,nn-313 \
    --kind hT15n=$S33 --kind hT15=$T15H --kind clean=$C2 --neg-ok clean --ref $C2 --json runs/s34x_weights_$ob.json > runs/s34x_weights_$ob.txt 2>&1
done
# v4 (e): richness-gated switch F10 -> F10 + clean twins only in f5-poor feeds (ho_gate.py): serves public (f5-rich) and private at once if E1
for B in "C17:0=$F10,$C2" "C29:0=$F10,$C2,$C2"; do
  nice -n 19 env OMP_NUM_THREADS=4 .venv/bin/python -I /workspace/agents/main/ho_gate.py --ref $C2 --a "F10:0=$F10" --b "$B" > runs/s34x_gate_${B%%:*}.txt 2>&1
done
log "weights: $(grep -E 'CROSS-FITTED|full-data optimum' runs/s34x_weights.txt | cut -c1-200 | tr '\n' ';')"
log "kinds: $(grep -E '^  (F4|S33only|F10|F8swapT15) - F8' runs/s34x_kinds.txt | sed 's/: all \([^|]*\)|.*private-mix \([^|]*\)/ all \1 pmix \2/' | tr '\n' ';' | cut -c1-300)"
log "anti: $(grep -E '^  (A05|A11|A25|C9) - F10' runs/s34x_anti.txt | sed 's/: all \([^|]*\)|.*private-mix \([^|]*\)/ all \1 pmix \2/' | tr '\n' ';' | cut -c1-300)"
fin
