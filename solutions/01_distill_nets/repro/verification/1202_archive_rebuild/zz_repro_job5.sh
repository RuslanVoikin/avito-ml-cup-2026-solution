#!/bin/bash
# Fifth check (02.12): the GitHub pipeline's raw inputs = the organizers' zip (CRC32 from the zip's central directory),
# and its flatten step (01_flatten.py val / test) against the stored flat arrays. Outputs only under /workspace/zz_repro5.
set -u
Z=/workspace/zz_repro5; mkdir -p $Z
log() { echo "Z5 $(date -u +%H:%M:%S) $*" >> $Z/log.txt; }
log "start"
python3 $Z/zip_crc_check.py https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip /workspace/hivaze/artifacts/data > $Z/zipcrc.log 2>&1
log "ZIP CRC (hivaze extracted data): $(tail -1 $Z/zipcrc.log)"
cd /workspace/hivaze
nice -n 10 .venv/bin/python scripts/01_flatten.py --splits val test --out-dir $Z/flat > $Z/flatten.log 2>&1; log "flatten rc $?"
for s in val test; do
  n=0; d=0; for f in $(cd $Z/flat/$s && find . -type f | sort); do n=$((n+1)); cmp -s $Z/flat/$s/$f artifacts/data/flat/$s/$f || { d=$((d+1)); echo "flat $s/$f" >> $Z/diff.txt; }; done
  log "flat $s: $n files compared, $d differ (stored has $(cd artifacts/data/flat/$s && find . -type f | wc -l))"
done
echo "Z5 DONE" >> $Z/log.txt
