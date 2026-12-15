# Session 4: fp32 val+test scores of the old checkpoints that are blend candidates but were rescored
# locally on val only (runs/nn-*-fp32 from runs/remote). Takes ~2 min each on the GPU.
set -x
mkdir -p runs
source scripts/remote_env.sh
for run in nn-09 nn-13; do
    .venv/bin/python -I scripts/rescore_nn.py --run runs/$run --out runs/$run-f32 > runs/$run-f32.log 2>&1
done
echo RESCORE_DONE
