#!/bin/bash
# What this machine has and what the solutions need. Changes nothing.   make doctor AVITO_DATA=/data/competition
# BLEND=1: only what the blend of the stored predictions needs (no data, no video card).   make doctor-blend
bad=0
ok() { echo "  ok       $*"; }
no() { echo "  MISSING  $*"; bad=1; }
low() { echo "  LOW      $*"; }
echo "programs"
progs="uv git make nvidia-smi"; [ "${BLEND:-0}" = 1 ] && progs="uv git make"
for p in $progs; do
  if command -v "$p" >/dev/null 2>&1; then ok "$p"; else
    case $p in uv) no "uv (installs Python and the packages: https://docs.astral.sh/uv/)";; nvidia-smi) no "nvidia-smi (the driver of the NVIDIA card)";; *) no "$p";; esac; fi; done
command -v unzip >/dev/null 2>&1 && ok "unzip" || low "no unzip: extract the archive with  python3 -m zipfile -e FILE.zip FOLDER"
if [ "${BLEND:-0}" = 1 ]; then
  ram=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo); disk=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  echo "machine: free RAM $ram GB, free disk $disk GB at this folder"
  [ "$ram" -ge 2 ] || low "the blend needs 2 GB of RAM"; [ "$disk" -ge 5 ] || low "the blend needs about 5 GB of disk with the extracted archive"
  [ $bad = 0 ] && echo "nothing is missing for make blend" || echo "something is missing, see above"
  exit $bad
fi
if ldconfig -p 2>/dev/null | grep -q libgomp.so.1; then ok "libgomp1"; else no "libgomp1 (needed by LightGBM; Ubuntu: apt install libgomp1)"; fi
echo "data: ${AVITO_DATA:-AVITO_DATA is not set}"
if [ -z "${AVITO_DATA:-}" ]; then no "set AVITO_DATA to the folder with train/, val/, test/ and sample_submission.parquet"; else
  for s in train val test; do for d in impressions item_embeddings; do
    n=$(find -L "$AVITO_DATA/$s/$d" -type f 2>/dev/null | wc -l); if [ "$n" -gt 0 ]; then ok "$s/$d: $n files"; else no "$AVITO_DATA/$s/$d"; fi; done; done
  if [ -f "$AVITO_DATA/sample_submission.parquet" ]; then ok "sample_submission.parquet"; else no "$AVITO_DATA/sample_submission.parquet"; fi
fi
ram=$(awk '/MemTotal/ {printf "%d", $2 / 1048576 + 0.5}' /proc/meminfo); card=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9); card=${card:-0}
disk=$(df -BG --output=avail "${AVITO_WORK:-.}" 2>/dev/null | tail -1 | tr -dc 0-9); [ -n "$disk" ] || disk=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
echo "machine: RAM $ram GB, card $(( (card + 512) / 1024 )) GB, free disk $disk GB at ${AVITO_WORK:-this folder}"
need() {   # need NAME RAM_GB CARD_MB DISK_GB
  local w=""; [ "$ram" -ge "$2" ] || w+=" RAM $2 GB;"; [ "$card" -ge "$3" ] || w+=" card $(( ($3 + 500) / 1000 )) GB;"; [ "$disk" -ge "$4" ] || w+=" disk $4 GB;"
  if [ -z "$w" ]; then ok "$1"; else low "$1 needs$w"; fi; }
need "solution 1, trial-scratch" 30 12000 35
need "solution 1, all-scratch" 60 15500 450
need "solution 2" 48 15500 45
need "solution 3" 46 15500 80
need "solution 4" 118 15500 250
[ $bad = 0 ] && echo "nothing is missing" || echo "something is missing, see above"
exit $bad
