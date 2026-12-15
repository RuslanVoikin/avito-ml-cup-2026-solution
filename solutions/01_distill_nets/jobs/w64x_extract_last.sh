#!/bin/bash
# w64x (24.11): CPU-only helper next to s64. s64 deletes runs/nn-86x/snap_states.pt after its masked rescoring; s67 phase 1
# polishes the order-aux twins from their LAST snapshot state (as P4 did from 411..414). Waits for the 4 anchored "^S64 HH:MM nn-86x: snap_val"
# lines (logged right after training, ≥ 20 min before the deletion), then writes runs/nn-86x-last/{model.pt,run.json}.
cd /workspace/avito || exit 1
log() { echo "W64X $(date -u +%H:%M) $*" >> runs/s19_markers.log; }
END=$(( $(date +%s) + 14 * 3600 ))
log "armed (pid $$): extracts the last snapshot states of nn-861..864 for s67"
until [ "$(grep -cE '^S64 [0-9]{2}:[0-9]{2} nn-86[1-4]: snap_val' runs/s19_markers.log)" -ge 4 ]; do
  [ "$(date +%s)" -ge "$END" ] && { log "STOP: s64 never logged its 4 runs"; exit 1; }
  grep -q "^S64 DONE" runs/s19_markers.log && { log "STOP: s64 finished before extraction"; exit 1; }; sleep 30; done
for b in nn-861 nn-862 nn-863 nn-864; do
  if [ -f runs/$b/snap_states.pt ]; then mkdir -p runs/$b-last && cp runs/$b/run.json runs/$b-last/run.json \
    && nice -n 10 .venv/bin/python -I -c "import torch; s = torch.load('runs/$b/snap_states.pt', map_location='cpu', weights_only=True); torch.save(s[-1], 'runs/$b-last/model.pt'); print(len(s))" > runs/$b-last/extract.log 2>&1 \
    && log "$b: last state extracted ($(cat runs/$b-last/extract.log) states)" || { log "WARN: $b extraction failed"; rm -rf runs/$b-last; }
  else log "WARN: runs/$b/snap_states.pt missing"; fi
done
