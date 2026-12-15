#!/bin/bash
# s89 (07.12): LEVEL 2 of the reproducibility check = saved WEIGHTS -> the predictions the finals were built from.
# Runs on the storage box (one RTX 5060 Ti).  Based on research_1123's s89_twins_from_weights_check.sh (07.12), plus:
#   0. hard code check (nn.py 3dca47ad, rescore_nn.py 2faf5bc6 = the code of the 02.12 check) and md5 of the 36 snap_states.pt
#      against the s86 manifest ($Z/s86_snap_states_md5.txt = local runs/repro_1206/s86_snap_states_md5.txt);
#   A. the 36 re-polished twins: scripts/rescore_nn.py --run runs/s86_twins/<twin> --snap-states 6 (fp32, val + test; the call of the
#      02.12 check zz_repro_job4.sh), then twins_check_compare.py against <twin>/{val,test}_scores_snap.npy stored by training;
#      an incomplete output of an earlier attempt is MOVED to $Z/partial/ (rescore_nn.py refuses an existing --out);
#   B. the 8 polished GitHub students: md5 of their checkpoints against $Z/gh_checkpoints_md5.txt (= runs/hz_hlight/checkpoints_md5.txt),
#      hivaze scripts/06_predict.py from each checkpoint (the 02.12 command), re-predicted vs the stored predictions
#      artifacts/runs/predictions/nn_<m>_trainonly_{val,test}.npy (the source of runs/hz_hlight / hz_hstale parquet files);
#   C. (not gating) inventory of the weight files of our part: path, bytes, md5 -> $Z/weights_inventory.tsv.
# Read-only for everything except $Z (default /workspace/zz_twins_check).  Markers "T89 ..." in $Z/log.txt; last line
# "T89 DONE PASS" or "T89 DONE FAIL".  Resumable (finished twins / students are skipped).
#   setsid nohup bash /workspace/agents/main/s89_weights_check.sh > /workspace/zz_twins_check.out 2>&1 < /dev/null &
set -u
ROOT=${AVITO_ROOT:-/workspace/avito}; Z=${S89_OUT:-/workspace/zz_twins_check}; TW=${S89_TWINS:-runs/s86_twins}
CMP=${S89_CMP:-/workspace/agents/main/twins_check_compare.py}; GPU=${S89_GPU:-0}
HZ=/workspace/hivaze; HZPY=$HZ/.venv/bin/python
GH="hz_s961_pol hz_s961f_pol hz_s962_pol hz_s962f_pol hz_p961_pol hz_p961f_pol hz_p962_pol hz_p962f_pol"
mkdir -p "$Z"; log() { echo "T89 $(date -u +%H:%M:%S) $*" >> "$Z/log.txt"; }
finish() { echo "T89 DONE $1" >> "$Z/log.txt"; exit 0; }
cd "$ROOT" || { log "FAILED no $ROOT"; finish FAIL; }
PY=".venv/bin/python -I"
[ -x .venv/bin/python ] || { log "FAILED no python in .venv"; finish FAIL; }
[ -x $HZPY ] || { log "FAILED no python in $HZ/.venv"; finish FAIL; }
[ -f "$CMP" ] || { log "FAILED no compare tool $CMP"; finish FAIL; }
if pgrep -f "[s]cripts/(train|rescore)_nn.py|[h]z_.*polish_member.py|[0]4_train_member.py|[0]6_predict.py" > /dev/null; then
  log "FAILED a GPU job already runs on this box"; finish FAIL; fi
free=$(df -BM --output=avail "$Z" | tail -1 | tr -dc 0-9); [ "${free:-0}" -ge 2000 ] || { log "FAILED free disk ${free} MB < 2000"; finish FAIL; }
c_nn=$(md5sum < src/avito/nn.py | cut -c1-8); c_rs=$(md5sum < scripts/rescore_nn.py | cut -c1-8)
log "start (pid $$); free ${free} MB; GPU $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1); code md5: nn $c_nn rescore_nn $c_rs"
[ "$c_nn" = 3dca47ad ] && [ "$c_rs" = 2faf5bc6 ] || { log "FAILED code md5 is not nn 3dca47ad / rescore_nn 2faf5bc6"; finish FAIL; }

# ---- 0. the weights are the ones of the s86 manifest
sumok=0
if [ -f "$Z/s86_snap_states_md5.txt" ]; then
  if (cd "$TW" && md5sum -c --quiet "$Z/s86_snap_states_md5.txt") >> "$Z/md5_check.txt" 2>&1; then sumok=1; fi
  log "snap_states md5 vs the s86 manifest: $( [ $sumok = 1 ] && echo "all $(grep -c . "$Z/s86_snap_states_md5.txt") equal" || echo "MISMATCH (see md5_check.txt)")"
else log "no s86 manifest in $Z"; fi

# ---- A. the 36 twins from their saved snapshot states
TWINS=$(for i in 671 672 673 674 $(seq 701 718) 771 772 773 774 $(seq 901 910); do echo "nn-3$i"; done)
n=0; bad=0
for t in $TWINS; do
  n=$((n + 1))
  if [ ! -f "$TW/$t/snap_states.pt" ] || [ ! -f "$TW/$t/run.json" ]; then log "MISSING weights or run.json: $TW/$t"; bad=$((bad + 1)); continue; fi
  if [ -f "$Z/$t-snap/val_scores.npy" ] && [ -f "$Z/$t-snap/test_scores.npy" ]; then log "$t already re-scored ($n/36)"; continue; fi
  if [ -e "$Z/$t-snap" ]; then mkdir -p "$Z/partial"; mv "$Z/$t-snap" "$Z/partial/$t-snap.$(date -u +%H%M%S)"; log "$t: incomplete output moved to $Z/partial"; fi
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/rescore_nn.py --run "$TW/$t" --snap-states 6 --out "$Z/$t-snap" > "$Z/$t.log" 2>&1
  rc=$?; [ $rc -eq 0 ] || bad=$((bad + 1))
  rm -f "$Z/$t-snap/submission.parquet"
  log "$t re-scored rc $rc ($n/36): $(grep -m1 'val fp32' "$Z/$t.log" | cut -c1-110)"
done
$PY "$CMP" --rescored "$Z" --stored "$TW" --root "$ROOT" >> "$Z/log.txt" 2>&1; crc=$?
log "A: compare rc $crc; rescore failures $bad"

# ---- B. the 8 polished GitHub students from their saved checkpoints
gbad=0; gsum=0
if [ -f "$Z/gh_checkpoints_md5.txt" ] && (cd $HZ/artifacts/runs/checkpoints && md5sum -c --quiet "$Z/gh_checkpoints_md5.txt") >> "$Z/md5_check.txt" 2>&1; then gsum=1; fi
log "B: GitHub checkpoints md5 vs the hz_hlight list: $( [ $gsum = 1 ] && echo "all $(grep -c . "$Z/gh_checkpoints_md5.txt") equal" || echo "MISMATCH or no list (see md5_check.txt)")"
mkdir -p "$Z/hz/predictions"
for m in $GH; do
  a="$Z/hz/predictions/nn_${m}_trainonly_val.npy"; b="$Z/hz/predictions/nn_${m}_trainonly_test.npy"
  if [ -f "$a" ] && [ -f "$b" ]; then log "GH $m already predicted"; continue; fi
  for f in "$a" "$b"; do [ -e "$f" ] && { mkdir -p "$Z/partial"; mv "$f" "$Z/partial/"; }; done
  if [ ! -f "$HZ/artifacts/runs/checkpoints/$m.pt" ]; then log "GH $m: checkpoint MISSING"; gbad=$((gbad + 1)); continue; fi
  (cd $HZ && CUDA_VISIBLE_DEVICES=$GPU AVITO_HOST_INPUTS=1 $HZPY scripts/06_predict.py --checkpoint artifacts/runs/checkpoints/$m.pt \
     --member $m --out-dir "$Z/hz" > "$Z/hz_$m.log" 2>&1); rc=$?
  [ $rc -eq 0 ] || gbad=$((gbad + 1))
  log "GH $m predicted rc $rc: $(grep -m1 'val NDCG' "$Z/hz_$m.log")"
done
$PY - "$Z/hz/predictions" "$HZ/artifacts/runs/predictions" $GH >> "$Z/log.txt" 2>&1 <<'EOF'
import os
import sys

import numpy as np

new, old, members = sys.argv[1], sys.argv[2], sys.argv[3:]
bad = 0
for m in members:
    for split in ("val", "test"):
        name = f"nn_{m}_trainonly_{split}.npy"
        fa, fb = os.path.join(new, name), os.path.join(old, name)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            print(f"GHCMP {m} {split}: MISSING ({'re-predicted' if not os.path.exists(fa) else 'stored'})"); bad += 1; continue
        x, s = np.load(fa), np.load(fb)
        if x.shape != s.shape:
            print(f"GHCMP {m} {split}: SHAPE {x.shape} vs {s.shape}"); bad += 1; continue
        d = np.abs(x.astype(np.float64) - s.astype(np.float64)); c = float(np.corrcoef(x.astype(np.float64), s.astype(np.float64))[0, 1])
        ok = c >= 0.99999
        print(f"GHCMP {m} {split}: identical {bool(np.array_equal(x, s))}, max|diff| {d.max():.3g}, mean|diff| {d.mean():.3g}, "
              f"corr {c:.8f}{'' if ok else '  <-- OUT OF TOLERANCE'}", flush=True)
        bad += 0 if ok else 1
print("GH CHECK PASS" if bad == 0 else f"GH CHECK FAIL: {bad} problem(s)")
sys.exit(1 if bad else 0)
EOF
grc=$?
log "B: compare rc $grc; predict failures $gbad"

# ---- C. inventory of the weight files of our part (not gating)
{
  printf "path\tbytes\tmd5\n"
  for f in $(ls -d runs/nn-{292,294,311,312,313,314,331,332,333,334,401,402,403,404,411,412,413,414,451,452,453,454}/{snap_states.pt,model.pt,run.json} 2>/dev/null) \
           $(find runs/s86_twins -maxdepth 2 -type f \( -name snap_states.pt -o -name model.pt -o -name run.json \) 2>/dev/null | sort) \
           $(find $HZ/artifacts/runs/checkpoints -maxdepth 1 -type f -name '*.pt' 2>/dev/null | sort) \
           $(find runs/i2v_model -type f 2>/dev/null | sort); do
    printf "%s\t%s\t%s\n" "$f" "$(stat -c %s "$f")" "$(nice -n 10 md5sum < "$f" | cut -d' ' -f1)"
  done
} > "$Z/weights_inventory.tsv" 2>> "$Z/md5_check.txt"
log "C: weights inventory: $(( $(wc -l < "$Z/weights_inventory.tsv") - 1 )) files, $(awk -F'\t' 'NR > 1 {s += $2} END {printf "%.2f GB", s / 1e9}' "$Z/weights_inventory.tsv")"
log "scores kept in $Z ($(du -sm "$Z" | cut -f1) MB)"
if [ $sumok = 1 ] && [ $bad -eq 0 ] && [ $crc -eq 0 ] && [ $gsum = 1 ] && [ $gbad -eq 0 ] && [ $grc -eq 0 ]; then finish PASS; else finish FAIL; fi
