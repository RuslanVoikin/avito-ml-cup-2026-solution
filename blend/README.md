# Общий блендинг: четыре решения → финальные файлы

Код взят из решения 1 с теми же относительными путями; вычисления не изменены. Добавлены [link_inputs.sh](link_inputs.sh), который подключает входные данные, и [repro/check_f5_rule.py](repro/check_f5_rule.py). Последний проверяет на данных самого запуска, что шаг 5 вычитает то же f5-правило, которое добавил шаг 3. Раньше для этого нужны были две старые смеси из архива. `src/` — ссылка на пакет `avito` решения 1.

## Четыре блока

| блок | решение | как входит | доля |
|---|---|---|---|
| сети с дистилляцией (смесь 237) | [01_distill_nets](../solutions/01_distill_nets/) | `stage1`, вес 0.42 | 0.42·0.7·0.6 ≈ 0.18 |
| сети на метках, `honestfit-plus-folds.parquet` | [02_label_nets](../solutions/02_label_nets/) | `stage1`, вес 0.58 | 0.58·0.7·0.6 ≈ 0.24 |
| ученики открытого решения hivaze | [03_hivaze_students](../solutions/03_hivaze_students/) | `base`, вес 0.3 | 0.3·0.6 = 0.18 |
| блок 096, `submission_096.parquet` | [04_block096](../solutions/04_block096/) | `mix`, вес 0.40 | 0.40 |

```
stage1 = float32( 0.42 · z(смесь 237) + 0.58 · z(сети на метках) )
base   = z( 0.7 · z(stage1) + 0.3 · GH(d) )          GH(d) = z(G0 + d·(G1 − G0)): группа учеников hivaze, d = 2.6 (B2) или 2.6/0.6 (B2h)
mix    = z( 0.6 · base + 0.4 · z(блок 096) )
итог   = z( mix + 1.5 · polish + 1.0 · T )            polish и T — сдвиги сетей с дистилляцией
```

| финальный файл | md5 |
|---|---|
| B2 `cand_m096v_B2_wr58_w40_twin.parquet` | `4e999113977ae454144ac946e5fcc620` |
| B2h `cand_m096_S2h_w40_hz433_twin.parquet` | `9e0d1270b36104ffe332bac92fbf0d38` |

## Запуск

```bash
make env-blend                                        # из корня репозитория: .venv-blend (Python 3.12, версии из решения 1)
bash blend/link_inputs.sh /data/avito_archive         # ссылки на сохранённые предсказания и признаки, файлы блоков
PY=$PWD/.venv-blend/bin/python bash blend/repro/level1_finals.sh   # ~2 мин на CPU -> blend/repro_out/level1/finals/
```

Скрипт сам сверяет md5 обоих финальных файлов с отправленными. Шаги внутри: [repro/level1_finals.sh](repro/level1_finals.sh) (шаги 0–8: смесь 124 — 14 сетей решения 1 и группа LightGBM с пост-термами; шаг 9: группа hivaze; шаг 10: [repro/build_finals.py](repro/build_finals.py) — смесь четырёх блоков).

Повторный запуск — после `rm -rf blend/repro_out/level1`.

### Без архива, из четырёх пересобранных решений

```bash
make blend-scratch AVITO_DATA=/data/competition DISTILL_RUNS=/data/avito-distill/for_blend HIVAZE_RUNS=/data/avito-hivaze/predictions
```

| вход | откуда |
|---|---|
| `DISTILL_RUNS` | решение 1, `$AVITO_WORK/for_blend` |
| `HIVAZE_RUNS` | решение 3, `$AVITO_WORK/predictions` |
| `LABEL_NETS_FILE` | решение 2, по умолчанию `solutions/02_label_nets/submission/honestfit-plus-folds.rebuilt.parquet` |
| `BLOCK096_FILE` | решение 4, по умолчанию `solutions/04_block096/runs/block_096/block_096_test.parquet` |
| `AVITO_DATA` | данные соревнования, нужен `sample_submission.parquet` |

Результат — `blend/repro_out/scratch/finals/`. Если какого-то входа нет, запуск останавливается и называет его.

### Часть блоков из архива

`bash blend/link_inputs.sh PART1_DIR [файл решения 2] [файл решения 4]`, затем `make blend`. `PART1_DIR` — распакованный `avito_archive_predictions.zip`, например `/data/avito_archive`. Без второго и третьего аргументов (или с `""`) берутся отправленные файлы из `team_inputs/` архива: `honestfit-plus-folds.parquet` (md5 `7547e244…`) и `submission_096.parquet` (md5 `e0f23adc…`). Без переменных `DISTILL_RUNS` и `HIVAZE_RUNS` берутся сохранённые предсказания решений 1 и 3.

### Чего ждать от md5

Из сохранённых предсказаний B2 (`_twin`) и B2h получаются бит в бит. Пересобранные модели близки к исходным, но не совпадают побитово, поэтому md5 будут другими; сравнение — `repro/compare_submissions.py`.

Проверено 15.12.2026 в свежей копии репозитория:
- исходные предсказания, поданные через `make blend-scratch`, дают оба файла с md5 отправленных;
- на файлах пробных запусков решений 1 и 3 смесь собирается, ссылок на архив в `blend/` нет. Файлами решений 2 и 4 в этой проверке были отправленные.

## После блендинга: этап 4 решения 4

[solutions/04_block096/repro_096/4_late_blend.py](../solutions/04_block096/repro_096/4_late_blend.py) строит `blend_B2_late28_m10.parquet`: ленты до 28.09 — из B2 бит в бит, на 28–29.09 `S = z(B2) − 0.1·(z(096) − z(WR))`. Входы — B2, WR (та же смесь без блока 096) и блок 096.

`make blend` и `make blend-scratch` выполняют этот этап последним шагом ([repro/late_final.sh](repro/late_final.sh)), результат — в той же папке `finals/`:
- если все блоки взяты из архива, входы — прошлые сабмиты `cand_m096v_B2_wr58_w40.parquet` и `cand_r4_mix_hzpol26_top_p15_t10_wr58.parquet` из `team_inputs/`;
- если хоть один блок пересобран, входы — только что построенные B2 и WR (`build_finals.py --wr-out`, вес блока 096 равен 0).

Проверка 15.12.2026: на сохранённых предсказаниях второй путь даёт почти тот же файл: корреляция внутри ленты 0,9999996, то же первое место в 99,83 % лент.

## Где что в коде

- Наш блок: аргумент `--labels-nets` ([build_finals.py:53](repro/build_finals.py#L53)), смешивание в функции `finals()` (около строки 230), константы `CANDS` (строка 88: `wr = 0.58`, `w = 0.40`, доза hivaze `d`).
- Блок 096: аргумент `--block096` ([build_finals.py:54](repro/build_finals.py#L54)).
- Группа hivaze: [repro/build_github_group.py](repro/build_github_group.py) (G0) и полированные ученики `runs/hz_hstale`, `runs/hz_hlight` (G1).
- Шаги смеси решения 1: `scripts/blend_fixed.py`, `jobs/local/post16.py`, `scripts/apply_item_dynamics.py`, `scripts/apply_exposure.py`, `runs/proposals/make_c9t15.py`, `runs/proposals/swap_t15n.py`, `runs/agents/main/halfpop_1118.py`.

## История подбора весов

- `history/blend/rebuild_finals_from_twins.py` (06.12) и `rebuild_finals_twins_1207.py` (07.12): та же цепочка с подбором на валидации по val-файлам блоков (`honest-plain-h4-val.parquet` — сети на метках вне фолда, `block096_val.parquet`).
- Кандидаты `w45`, `w50` — пробы веса блока 096. На Public сравнивались веса 0.30, 0.40 и 0.50; в финал вошёл 0.40.
- Кандидат `B2r` (07.12) — B2 с новым файлом сетей на метках `honestfit-plus-folds5-fvrate`. В финалы не вошёл.
- Доля сетей на метках внутри `stage1` выросла с 0.42 до 0.58. Ранняя версия долей — `solutions/03_hivaze_students/third_party/hivaze_polish/hz_polish_compose.py`, `RECORD_W`.
