#!/bin/bash
# Coverage read-outs of tonight's pairs (research round 19 script runs/proposals/r19_view_gain_by_coverage.py; rule for
# nn-194 fixed before its result: newly covered contacts up >= 2.5 se, other contacts within 2 se of zero, overall NDCG
# not worse than -0.0005). Runs on the box as soon as each pair is done; results in runs/r19_readout_*.txt + markers.
cd /workspace/avito || exit 1
LIMIT=$(date -d "2026-11-14 03:00 UTC" +%s)
done_run() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs/$1/run.json')).get('snap_val') else 1)" 2>/dev/null; }
R="nice -n 10 .venv/bin/python -I runs/proposals/r19_view_gain_by_coverage.py data/compact/val"
echo "READOUT armed" >> runs/s19_markers.log
until { done_run nn-192 && done_run nn-193; } || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
if done_run nn-192 && done_run nn-193; then
  $R runs/nn-193/val_scores_snap.npy runs/nn-192/val_scores_snap.npy --cover runs/aud_model > runs/r19_readout_192_193.txt 2>&1
  echo "READOUT nn-193 -> nn-192 (audience coverage): $(grep -E '^A |covered - other' runs/r19_readout_192_193.txt | tr '\n' ' ')" >> runs/s19_markers.log
fi
until done_run nn-194 || [ "$(date +%s)" -ge "$LIMIT" ]; do sleep 120; done
if done_run nn-194; then
  $R runs/nn-184/val_scores_snap.npy runs/nn-194/val_scores_snap.npy --cover runs/aud_small_items.npy --minus runs/aud_model,runs/i2v_model > runs/r19_readout_184_194.txt 2>&1
  echo "READOUT nn-184 -> nn-194 (newly covered by small audiences): $(grep -E '^A |covered - other' runs/r19_readout_184_194.txt | tr '\n' ' ')" >> runs/s19_markers.log
fi
echo READOUT_DONE >> runs/s19_markers.log
