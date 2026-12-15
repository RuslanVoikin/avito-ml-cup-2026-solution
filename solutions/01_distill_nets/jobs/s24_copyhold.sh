#!/bin/bash
# copyhold (26.11; box: jobs/s24_copyhold.sh): keeps the new box up
# (the finalizer counts jobs/s24_*) until the box-to-box import from the old box settles (import_runs / import_agents /
# import_jobs + xfeat_f5r* / d15t / stage_s27h: no rsync temp files and no growth for 4 checks of 2 min), then MERGES the import dirs into
# the live tree WITHOUT overwriting anything: only files that do not exist yet are moved (same filesystem -> instant), runs/s19_markers.log
# is never touched, files written by tonight's jobs stay. Logs counts, removes the import dirs. Gives up after 4 h (merges what arrived).
cd /workspace || exit 1
log() { echo "COPY $(date -u +%H:%M) $*" >> /workspace/avito/runs/s19_markers.log; }
END=$(( $(date +%s) + 4 * 3600 ))
log "armed (pid $$): waits for the import from the old box, then merges only missing files"
prev=""; stable=0
while true; do
  tmp=$(find /workspace -type f -name '.*.*' -newer /workspace/onstart.sh 2>/dev/null | grep -v -E '/\.venv/' | wc -l)
  size=$(du -sm /workspace/import_runs /workspace/import_agents /workspace/import_jobs /workspace/avito/xfeat_f5r /workspace/avito/xfeat_f5r_s1 \
         /workspace/avito/xfeat_f5r_denseval /workspace/d15t /workspace/stage_s27h 2>/dev/null | awk '{s += $1} END {print s + 0}')
  if [ "$tmp" = 0 ] && [ "$size" = "$prev" ] && [ "${size:-0}" -gt 0 ]; then stable=$((stable + 1)); else stable=0; fi
  [ $stable -ge 4 ] && break
  [ "$(date +%s)" -ge "$END" ] && { log "timeout after 4 h: merging what arrived (size ${size} MB, temp ${tmp})"; break; }
  prev=$size; sleep 120
done
log "import settled at ${size} MB; merging"
merge() { local src=$1 dst=$2 moved=0 kept=0 f rel
  [ -d "$src" ] || return 0
  while IFS= read -r -d '' f; do rel=${f#"$src"/}
    [ "$rel" = "s19_markers.log" ] && continue
    if [ -e "$dst/$rel" ]; then kept=$((kept + 1)); else mkdir -p "$(dirname "$dst/$rel")" && mv "$f" "$dst/$rel" && moved=$((moved + 1)); fi
  done < <(find "$src" -type f -print0)
  log "merge $src -> $dst: moved $moved new files, $kept already there"; }
merge /workspace/import_runs /workspace/avito/runs
merge /workspace/import_agents /workspace/agents
merge /workspace/import_jobs /workspace/avito/jobs
rm -rf /workspace/import_runs /workspace/import_agents /workspace/import_jobs
log "free $(df -BM --output=avail /workspace | tail -1 | tr -dc 0-9) MB; runs $(du -sh /workspace/avito/runs | cut -f1), agents $(du -sh /workspace/agents | cut -f1)"
echo "COPY DONE" >> /workspace/avito/runs/s19_markers.log
