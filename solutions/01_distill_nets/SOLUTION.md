# Решение 1: сети с дистилляцией (цепочка учителей, f5-входы, LightGBM)

## Запуск с нуля

Одной командой, от данных соревнования до файлов для смеси: [from_scratch/README.md](from_scratch/README.md). Команды выполняются в папке `from_scratch`: `make all-scratch` обучает всё, `make all` берёт оценки учителя 15 и модель item2vec из архива `avito_archive_teacher15_item2vec.zip`.

## Откуда код

Код решения 1 из полного архива с весами `part1_distill_and_mix` с теми же относительными путями. Веса и данные (~26 ГБ, 9 томов) в git не входят. Для сборки финальных файлов и обучения с нуля этот архив не нужен. Для пересчёта из весов скрипты запускаются из корня распакованного архива (команды — `README_FIRST.md` и `README.md`, раздел 7); код в архиве тот же, что здесь (отличаются только комментарии). Отчёт `REPORT.md`, журналы `repro/verification/` и опись `manifests/package_files.tsv` тоже только в архиве.

## Где в репозитории то, что README решения 1 называет путями пакета

`README.md` и `README_FIRST.md` этой папки — документы авторов, пути в них даны от корня их архива. В репозитории код разнесён так:

| путь в документах | где в репозитории |
|---|---|
| `repro/level1_finals.sh`, `repro/build_finals.py`, `repro/build_github_group.py`, `repro/compare_*.py` | [blend/repro/](../../blend/repro/) |
| `scripts/blend_fixed.py`, `scripts/apply_item_dynamics.py`, `scripts/apply_exposure.py`, `jobs/local/`, `runs/proposals/make_c9t15.py`, `swap_t15n.py`, `build_*_blend.sh`, `runs/agents/`, `history/blend/`, `manifests/level1_inputs.tsv` | [blend/](../../blend/) (те же относительные пути) |
| `third_party/hivaze_changes/`, `third_party/hivaze_polish/`, `jobs/box/hivaze/`, `jobs/s24_h0*.sh` … `s24_hwave.sh` (кроме `s24_ho272.sh` — пересчёт отложенной части сетями решения 1 — и `s24_hold.sh` — удержание машины; они в этой папке), `env/freeze_archive_hivaze_venv.txt` | [solutions/03_hivaze_students/](../03_hivaze_students/) |
| всё остальное (`src/`, `scripts/`, `jobs/`, `runs/proposals/`, `manifests/`, `env/`, `repro/verification/`) | эта папка |

Код этой папки используют ещё две: `blend/src` — ссылка на `src/`, а `solutions/03_hivaze_students/scripts/` ставит пакет `avito` и вызывает отсюда подготовку данных и f5-колонок (`scripts/prepare.py`, `scripts/build_f5dyn.py`, код из `runs/proposals/`). Поэтому решение 3 запускается из полной копии репозитория. Обученные модели решения 1 ему не нужны.

## С чего читать
- `README.md`, раздел 7: порядок шагов от данных до весов; `REPORT.md` в полном архиве: алгоритмы.
- `manifests/members.tsv`: все 63 сети (роль в смеси, учитель, входы, сид, эпохи); `manifests/run_json/`: параметры каждого запуска.
- Код: `src/avito/` (библиотека), `scripts/train_nn.py` (сеть), `scripts/prepare.py` (данные), `scripts/make_teacher.py`, `scripts/rescore_nn.py`, `scripts/train_lgb.py`, `scripts/predict_lgb.py`, `scripts/build_*.py` (признаки, item2vec, таблицы векторов, f5).
- Учитель с f5-слоем: `runs/proposals/d15t/build_*.py`; f5-входы: `scripts/build_f5dyn.py`, `runs/proposals/build_xfeat_next.py`; случайные ленты в train: `runs/proposals/r15_randomized_feeds.py`.

## Задания обучения (`jobs/`)
| сети | задание |
|---|---|
| цепочка поколений учителя 15 | `jobs/s7_*` … `jobs/s19_*` |
| `nn-184`, `nn-192`, `nn-194` | `jobs/s19_gen15.sh`, `jobs/s19_night2.sh`, `jobs/s19_multirep.sh` |
| `nn-231`, `nn-233` | `jobs/s22_cos_usercond.sh` |
| `nn-292`, `nn-294` | `jobs/s27h_f5x.sh` |
| `nn-311` … `nn-314` | `jobs/s29_ho_family.sh` |
| `nn-331` … `nn-334`, `nn-401` … `nn-404`, `nn-411` … `nn-414`, `nn-451` … `nn-454` | `jobs/s24_s31.sh`, `s24_s36.sh`, `s24_s37.sh`, `s24_s40.sh` |
| полировка 36 сетей | `jobs/s24_s55.sh`, `s24_s58.sh`, `s24_s60.sh`, `s24_s66.sh`; с сохранением весов `jobs/s86_repolish_twins.sh` (флаги: `jobs/box/replay_polish_flags.py`) |
| модели на деревьях | `jobs/gbdt_final1.sh`, `jobs/r1_scale.sh` |

`jobs/s24_s63.sh`, `s24_s64.sh`, `s24_s65.sh` — наши сети с идеями из открытого решения; обучение самого открытого решения — в [solutions/03_hivaze_students](../03_hivaze_students/).

## Большие данные (в полном архиве с весами, не в git)
- веса: `runs/nn-*/` (27 сетей), `runs/s86_twins/nn-3NNN/` (36 полированных);
- `runs/teacher15/` (оценки учителя на train), `runs/i2v_model/` (item2vec), `runs/multi_clean_tables/`;
- `runs/lgb-c0123-c1n/`, `runs/r1-c0-c1/`, `runs/r1-c0-c1leak/` (деревья);
- `data/compact/`, `data/features*/`, `xfeat_f5n/`, `xfeat_f5r/` (входы).
