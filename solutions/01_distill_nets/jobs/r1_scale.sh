# Remote batch 1: collaborative features, learning curve over train size, E3-E7 variants at 4x scale.
# Run from /workspace/avito: tmux new -d -s r1 "bash jobs/r1_scale.sh > runs/r1.log 2>&1"
set -x
mkdir -p runs
source scripts/remote_env.sh
export AVITO_THREADS=30
PY=".venv/bin/python -I"
T="$PY scripts/train_lgb.py"
C0=data/compact/train_000_063
C1=data/compact/train_064_127
$PY scripts/build_collab.py > runs/build_collab.log 2>&1
$T --train $C0 --train-frac 0.25 --out runs/r1-c0q-v2 > runs/r1-c0q-v2.log 2>&1        # ~= local train16 (e2)
$T --train $C0 --out runs/r1-c0-v2 > runs/r1-c0-v2.log 2>&1                             # 393K feeds
$T --train $C0 --extra c1 --drop leak_later --out runs/r1-c0-c1 > runs/r1-c0-c1.log 2>&1
$T --train $C0 --extra c1 --out runs/r1-c0-c1leak > runs/r1-c0-c1leak.log 2>&1
$T --train $C0 --train $C1 --extra c1 --drop leak_later --out runs/r1-c01-c1 > runs/r1-c01-c1.log 2>&1
$T --train $C0 --extra c1 --drop leak_later --pos --out runs/r1-c0-c1-pos > runs/r1-c0-c1-pos.log 2>&1
$T --train $C0 --extra c1 --drop leak_later --objective binary --out runs/r1-c0-c1-binary > runs/r1-c0-c1-binary.log 2>&1
$T --train $C0 --extra c1 --drop leak_later --drop cat --out runs/r1-c0-c1-nocat > runs/r1-c0-c1-nocat.log 2>&1
echo R1_DONE
