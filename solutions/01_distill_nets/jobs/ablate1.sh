# Shortcut-candidate ablations on 393K feeds (vs r3-c0-c1nopop 0.3712), three in parallel; after GBDT5.
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=10 POLARS_MAX_THREADS=10
while ! grep -q "^GBDT5_DONE" runs/gbdt5-job.log 2>/dev/null; do sleep 30; done
T=".venv/bin/python -I scripts/train_lgb.py --train data/compact/train_000_063 --extra c1 --drop leak_later --drop pop_users --drop pop_hist"
$T --drop it_age_first_h --drop it_age_last_h --out runs/r4-noage > runs/r4-noage.log 2>&1 &
$T --drop hs_max_et1 --out runs/r4-noet1 > runs/r4-noet1.log 2>&1 &
$T --drop f5_dm --drop f5_rk --out runs/r4-nof5rel > runs/r4-nof5rel.log 2>&1 &
wait
echo ABLATE1_DONE
