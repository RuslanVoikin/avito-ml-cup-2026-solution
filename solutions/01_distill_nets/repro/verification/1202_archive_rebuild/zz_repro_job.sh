#!/bin/bash
# Full reproducibility check on the Denmark archive (02.12).
# Read-only on production files; every output goes under /workspace/zz_repro (data/features is created for the GBDT check and removed).
set -u
Z=/workspace/zz_repro; mkdir -p $Z/members $Z/hz $Z/cmp
log() { echo "ZZ $(date -u +%H:%M:%S) $*" >> $Z/log.txt; }
cd /workspace/avito
PY=".venv/bin/python -I"
log "start; free $(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9) GB; xfeat_f5r_denseval $( [ -d xfeat_f5r_denseval ] && echo present || echo MISSING ); runs/xfeat_exposure $( [ -d runs/xfeat_exposure ] && echo present || echo missing )"
log "box d15t scripts: $(md5sum /workspace/d15t/build_d15t.py /workspace/d15t/build_d15t_v3.py /workspace/d15t/build_d15t_v8.py 2>&1 | cut -c1-8 | tr '\n' ' ')"

# ---------------- CPU part C: exposure features ----------------
( nice -n 10 $PY scripts/build_exposure.py $Z/expo data/compact/train_000_063 data/compact/train_064_127 data/compact/train_128_191 data/compact/train_192_255 \
    data/compact/train_256_319 data/compact/train_320_383 data/compact/train_384_447 data/compact/train_448_511 data/compact/val data/compact/test > $Z/expo.log 2>&1
  log "EXPO rc $? md5 val $(md5sum < $Z/expo/val_x.npy | cut -c1-8) (local a066f12f) test $(md5sum < $Z/expo/test_x.npy | cut -c1-8) (local 20e48e11)" ) &

# ---------------- CPU part D: GBDT slot (features against ALL train chunks) ----------------
( mkdir -p data/features
  nice -n 10 env AVITO_THREADS=6 POLARS_MAX_THREADS=6 NUMBA_NUM_THREADS=6 $PY -c "
from avito.features import features_file
for s in ('val', 'test'):
    print(features_file(f'data/compact/{s}'), flush=True)" > $Z/gbdt_v2.log 2>&1
  nice -n 10 $PY scripts/build_collab.py --compact data/compact --out data/features > $Z/gbdt_c1.log 2>&1
  log "GBDT caches rc $?: $(ls data/features | tr '\n' ' ')"
  for spec in "lgb-c0123-c1n lgb-c0123-c1n --zero leak_later" "r1-c0-c1 r1-c0-c1" "r1-c0-c1leak0 r1-c0-c1leak --zero leak_later"; do
    set -- $spec; name=$1; model=$2; shift 2
    nice -n 10 $PY $Z/code/predict_lgb.py --run $Z/gbdt_models/$model --split data/compact/val --split data/compact/test --extra c1 --threads 6 "$@" --out $Z/gbdt/$name > $Z/gbdt_$name.log 2>&1
    log "GBDT $name rc $?"
  done ) &

# ---------------- CPU part E: T15 term (copies with OUT redirected) ----------------
( mkdir -p $Z/d15t_out; cd /workspace/avito
  for s in build_d15t build_d15t_v3 build_d15t_v8; do
    nice -n 10 env OMP_NUM_THREADS=6 $PY $Z/d15t_code/$s.py > $Z/d15t_$s.log 2>&1; log "D15T $s rc $?"; done
  for f in T15s_val T15s_test T15n_val T15n_test; do
    log "D15T $f new $(md5sum < $Z/d15t_out/$f.npy 2>/dev/null | cut -c1-8) stored $(md5sum < /workspace/d15t/$f.npy | cut -c1-8)"; done ) &

# ---------------- network + CPU part F: raw data -> compact (val, test, train 0-63) ----------------
( mkdir -p $Z/raw; cd $Z/raw
  t0=$(date +%s)
  if timeout 5400 curl -s -o competition.zip https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip; then
    log "RAW download $(stat -c %s competition.zip) bytes in $(( $(date +%s) - t0 )) s"
    /workspace/avito/.venv/bin/python -I - <<'PYX' >> $Z/raw_extract.log 2>&1
import zipfile
z = zipfile.ZipFile("/workspace/zz_repro/raw/competition.zip")
names = z.namelist()
parts = sorted(n for n in names if n.startswith("competition/train/impressions/part-"))[:64]
want = [n for n in names if n.startswith(("competition/val/", "competition/test/", "competition/train/item_embeddings/"))] + parts
for n in want:
    z.extract(n, "/workspace/zz_repro/raw")
print("extracted", len(want), "files; train parts", parts[0], "...", parts[-1])
PYX
    rm -f competition.zip
    cd /workspace/avito && nice -n 10 $PY scripts/prepare.py --data $Z/raw/competition --out $Z/compact --split val --split test --split train:0-63 > $Z/raw_prepare.log 2>&1
    log "RAW prepare rc $?"
    for sp in val test train_000_063; do
      n=0; d=0; for f in $Z/compact/$sp/*; do b=$(basename $f); n=$((n+1)); cmp -s $f data/compact/$sp/$b || { d=$((d+1)); echo "differs: $sp/$b" >> $Z/raw_diff.txt; }; done
      log "RAW $sp: $n files, $d differ (old has $(ls data/compact/$sp | wc -l) files)"; done
    rm -rf $Z/raw
  else log "RAW download FAILED or timed out after $(( $(date +%s) - t0 )) s"; fi ) &

# ---------------- GPU part A: our 58 members ----------------
for n in 292 294 311 312 313 314 331 332 333 334 401 402 403 404 411 412 413 414 451 452 453 454; do
  $PY scripts/rescore_nn.py --run runs/nn-$n --snap-states 6 --out $Z/members/nn-$n > $Z/members/nn-$n.log 2>&1 || log "MEMBER nn-$n FAILED"; done
for n in 671 672 673 674 $(seq 701 718) 771 772 773 774 $(seq 901 910); do
  $PY scripts/rescore_nn.py --run runs/nn-$n --out $Z/members/nn-$n > $Z/members/nn-$n.log 2>&1 || log "MEMBER nn-$n FAILED"; done
log "MEMBERS rescored: $(ls $Z/members | grep -c -v log)"

# ---------------- GPU part B: GitHub students ----------------
cd /workspace/hivaze
for m in hz_s961 hz_s961f hz_s962 hz_s962f hz_p961 hz_p961f hz_p962 hz_p962f; do
  AVITO_HOST_INPUTS=1 .venv/bin/python scripts/06_predict.py --checkpoint artifacts/runs/checkpoints/$m.pt --member $m --out-dir $Z/hz > $Z/hz_$m.log 2>&1 || log "HZ $m FAILED"; done
log "HZ predicted: $(ls $Z/hz/predictions 2>/dev/null | wc -l) files"
cd /workspace/avito
wait
log "ALL PARTS FINISHED"
echo "ZZ DONE" >> $Z/log.txt
