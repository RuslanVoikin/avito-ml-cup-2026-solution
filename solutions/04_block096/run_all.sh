#!/bin/bash
# Полный прогон: от сырых данных соревнования до файла блока 096. Порядок, требования и время — в RUN.md.
#   bash run_all.sh            # все этапы 0 1 2 3
#   bash run_all.sh 2 3        # только названные этапы
#   DRY_RUN=1 bash run_all.sh  # показать команды этапов, ничего не запуская; окружение, данные и GPU для этого не нужны
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/repro_096/env.sh"

fail() { echo "ОШИБКА: $*" >&2; exit 1; }
if [ -z "${DRY_RUN:-}" ]; then
[ -x "$PYBIN" ] || fail "нет интерпретатора $PYBIN (создайте .venv в корне пакета или задайте PYTHON=/путь/к/python)"
for d in train val test; do
  [ -d "data/competition/$d/impressions" ] && [ -d "data/competition/$d/item_embeddings" ] || fail "нет данных data/competition/$d (нужны папки impressions и item_embeddings)"
done
[ -f data/raw/sample_submission.parquet ] || fail "нет шаблона сабмита data/raw/sample_submission.parquet"
"$PYBIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || fail "PyTorch не видит GPU"
mkdir -p logs runs submissions
fi

OUT=runs/block_096
stage() {
  case $1 in
    0) bash repro_096/0_caches.sh ;;
    1) bash repro_096/1_pkg046.sh ;;
    2) bash repro_096/2_trank_runs.sh ;;
    3) run "$PYBIN" -I repro_096/3_assemble.py "$OUT" ;;
    *) fail "нет этапа $1 (есть 0 1 2 3)" ;;
  esac
}
for s in ${@:-0 1 2 3}; do
  if [ -n "${DRY_RUN:-}" ]; then echo "######## этап $s"; stage "$s"; continue; fi
  t0=$(date +%s)
  echo "######## этап $s: начало $(date '+%F %H:%M')"
  stage "$s" 2>&1 | tee -a "logs/stage_$s.log"
  echo "######## этап $s: готов за $(( ($(date +%s) - t0) / 60 )) мин"
done
if [ -n "${DRY_RUN:-}" ]; then echo "Команды напечатаны, ничего не запускалось"; else echo "Готово: $OUT/block_096_test.parquet"; fi
