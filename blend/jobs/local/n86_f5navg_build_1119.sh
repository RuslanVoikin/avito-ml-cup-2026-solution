#!/usr/bin/env bash
# n86 (2026-11-19 ~00:55 MSK): after n85 has pulled the s36 snapshots and built 121 ("blends done" in runs/n85_report.txt),
# build 124 = 113's family composition with the F5N slots spread over six s29-recipe seeds: every non-F5N member of 93 listed x3, the six
# F5N students (312, 314, 401..404) x1 -> shares HEADS 0.2 / F5N 0.2 / S31 0.4 / F5R 0.2 exactly as in 93 -> c89n -> halfpop.
# Verifies and stages runs/submit/upload_1119/morning/submission_23.parquet (NOT sent). Report runs/n86_report.txt, ends with "n86 DONE".
#   setsid -f nohup bash jobs/local/n86_f5navg_build_1119.sh > runs/n86_report.txt 2>&1 < /dev/null
cd /work/avito_ml_cup || exit 1
END=$(date -d "2026-11-19 08:30 UTC" +%s)
until grep -q "blends done" runs/n85_report.txt 2>/dev/null; do
  grep -q "FAILED\|deadline\|STOP" runs/n85_report.txt 2>/dev/null && { echo "n85 failed -> no 124"; exit 1; }
  [ "$(date +%s)" -ge "$END" ] && { echo "$(date -u +%H:%M) deadline"; exit 1; }
  sleep 120
done
for r in nn-401 nn-402 nn-403 nn-404; do [ -f runs/remote/$r-snap/test_scores.npy ] || { echo "missing $r-snap"; exit 1; }; done
export CAND_DIR=runs/submit/candidates_1119 S_FLOOR=0
X3=""; for r in nn-292 nn-294 nn-331 nn-332 nn-333 nn-334 nn-311 nn-313; do X3="$X3 $r-snap $r-snap $r-snap"; done
F5N="nn-312-snap nn-314-snap nn-401-snap nn-402-snap nn-403-snap nn-404-snap"
echo "$(date -u +%H:%M) members: $(echo $X3 $F5N | wc -w) entries"
bash runs/proposals/build_c89n_blend.sh blend-123-93-f5navg $X3 $F5N
nice -n 10 .venv/bin/python -I -W ignore runs/agents/main/halfpop_1118.py runs/blend-123-93-f5navg-c89n runs/blend-124-123-halfpop 2>&1 | grep -v "Warning\|ret = " | tail -3
python3 -I -c "
import json
for d in ('runs/blend-113-93-halfpop', 'runs/blend-121-120-halfpop', 'runs/blend-124-123-halfpop'):
    try: print(d, 'val', round(json.load(open(d + '/run.json'))['val'], 5))
    except Exception as e: print(d, 'n/a', e)"
mkdir -p runs/submit/upload_1119/morning
nice -n 10 .venv/bin/python -I runs/proposals/verify_batch.py runs/blend-124-123-halfpop/submission.parquet --ref runs/submit/submission_95.parquet 2>&1 | tail -1 | cut -c1-200
cp runs/blend-124-123-halfpop/submission.parquet runs/submit/upload_1119/morning/submission_23.parquet && md5sum runs/submit/upload_1119/morning/submission_23.parquet | cut -c1-8
echo "$(date -u +%H:%M) n86 DONE"
