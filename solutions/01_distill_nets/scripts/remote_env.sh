# Thread limits for the vast.ai container: it sees all host CPUs but has a CPU quota (cgroup cpu.max).
# Usage: source scripts/remote_env.sh
THREADS=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null)
[ "${THREADS:-0}" -ge 1 ] 2>/dev/null || THREADS=31
export AVITO_THREADS=$THREADS
export OMP_NUM_THREADS=$THREADS
export POLARS_MAX_THREADS=$THREADS
export NUMBA_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=1
export PATH="$HOME/.local/bin:$PATH"
