# Общие настройки этапов: подключается через `source`. Корень пакета определяется по расположению этого файла.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYBIN="${PYTHON:-$ROOT/.venv/bin/python}"      # интерпретатор; другой — через переменную PYTHON
export PYTHON="$PYBIN"                         # его же берёт pipeline/run_all.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# run КОМАНДА…        — показать и выполнить; с DRY_RUN=1 — только показать
run() { echo "+ $*"; [ -n "${DRY_RUN:-}" ] || "$@"; }
# job ЛОГ КОМАНДА…    — то же, вывод команды — в файл ЛОГ
job() { local log=$1; shift; echo "+ $*  > $log"; [ -n "${DRY_RUN:-}" ] && return 0; mkdir -p "$(dirname "$log")"; "$@" > "$log" 2>&1; }
