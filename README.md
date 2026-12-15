# Avito ML Cup 2026: код решения команды

Финальный файл — смесь четырёх решений. Каждое решение обучается в своей папке и даёт предсказания для теста, а [blend/](blend/) сводит их в финальные файлы.

## Что можно проверить

| проверка | что нужно | время | результат |
|---|---|---|---|
| [1. Собрать финальные файлы из сохранённых предсказаний](#1-финальные-файлы-из-сохранённых-предсказаний) | архив `avito_archive_predictions.zip`, видеокарта не нужна | несколько минут | те же файлы бит в бит |
| [2. Убедиться, что обучение запускается](#2-пробный-запуск-обучения) | данные соревнования, видеокарта 16 ГБ | 1–1,5 часа на решение 1 и столько же на решение 3 | все шаги проходят, модели не обучены |
| [3. Обучить всё с нуля](#3-полное-обучение-с-нуля) | данные соревнования, машины из таблицы ниже | 13–15 суток, если решения идут параллельно | близкие файлы, но не бит в бит |

```
solutions/
  01_distill_nets/      сети с дистилляцией: цепочка учителей, 63 сети, f5-входы, LightGBM
  02_label_nets/        сети на метках: учитель, 9 учеников, 5 моделей фолдов, смесь
  03_hivaze_students/   ученики открытого решения hivaze с нашими входами и полировкой
  04_block096/          блок 096: пакет 046, ранкер (широкие, узкие, остаточные сети)
blend/                  общий блендинг четырёх решений -> B2, B2h
```

## Подготовка

Нужны Linux, `git`, `make`, `unzip`, [`uv`](https://docs.astral.sh/uv/) и интернет; для обучения — ещё драйвер NVIDIA и библиотека `libgomp1`. Python и пакеты `uv` ставит сам, у каждого решения своё окружение. Все команды ниже — из корня репозитория.

Данные соревнования должны лежать так, как их выдали: `train/`, `val/`, `test/` (в каждой есть `impressions/` и `item_embeddings/`) и `sample_submission.parquet`.

```bash
make doctor-blend                            # для раздела 1: данные и видеокарта не нужны
make doctor AVITO_DATA=/data/competition     # для разделов 2 и 3: программы, данные, видеокарта, память и диск
make help                                    # все команды
```

## 1. Финальные файлы из сохранённых предсказаний

Нужны около 2 ГБ памяти и архив `avito_archive_predictions.zip` (1.45 ГБ, md5 `39df670d57f1dddbc0834c93d8abf0fb`). Он передаётся отдельно; в нём сохранённые предсказания и признаки решений 1 и 3, отправленные файлы решений 2 и 4 и два прошлых сабмита — входы файла `blend_B2_late28_m10.parquet`.

```bash
unzip -q avito_archive_predictions.zip -d /data            # -> /data/avito_archive; без unzip: python3 -m zipfile -e avito_archive_predictions.zip /data
make env-blend                                             # окружение блендинга .venv-blend
bash blend/link_inputs.sh /data/avito_archive              # ссылки на входы
make blend                                                 # -> blend/repro_out/level1/finals/
```

`make blend` должен закончиться так:

```
FINAL B2  …/cand_m096v_B2_wr58_w40_twin.parquet: 2904806 rows, md5 4e999113977ae454144ac946e5fcc620 -> IDENTICAL to the submitted file
FINAL B2h …/cand_m096_S2h_w40_hz433_twin.parquet: 2904806 rows, md5 9e0d1270b36104ffe332bac92fbf0d38 -> IDENTICAL to the submitted file
FINAL late28 …/blend_B2_late28_m10.parquet: from the submitted B2 and WR, md5 0a0d3fc772e2516803db3cd8014429e6 -> the expected file
```

Перед повторным запуском удалите `blend/repro_out/level1`: готовые результаты не перезаписываются.

## 2. Пробный запуск обучения

Пробы решений 1 и 3 выполняют все шаги на части данных с очень коротким обучением. Они пишут в отдельные папки `…-trial*`, которые потом можно удалить.

```bash
export AVITO_DATA=/data/competition
make distill-trial-scratch AVITO_WORK=/data/avito-distill     # решение 1, в конце SOLUTION1_DONE
make hivaze-trial          AVITO_WORK=/data/avito-hivaze      # решение 3, в конце SOLUTION3_DONE
```

У решений 2 и 4 проб нет. Их команды можно напечатать без запуска: `make -C solutions/02_label_nets dry-run` и `make block096-dry-run`. План полного обучения решения 1 печатает `make -C solutions/01_distill_nets/from_scratch dry-run-scratch`.

Файлы проб не предназначены для смеси. В `distill-trial-scratch` модели почти не обучены, поэтому термы `T15s` и `T15n` получаются одинаковыми, и `make blend-scratch` на её файлах останавливается. При нашей проверке сборки эти два терма были взяты из другой пробы, `make distill-trial` (ей нужен архив `avito_archive_teacher15_item2vec.zip`).

## 3. Полное обучение с нуля

| решение | время | видеокарта | память | диск |
|---|---|---|---|---|
| 1 | 13–15 суток на одной RTX 4090 | 24 ГБ; на 16 ГБ — по одной сети, дольше | от 64 ГБ (оценка) | ~450 ГБ |
| 2 | ~3 суток | 16 ГБ | 50 ГБ | ~65 ГБ вместе с данными |
| 3 | больше суток | 24 ГБ; на 16 ГБ должно хватить, дольше | 48 ГБ | ~80 ГБ |
| 4 | ~2,6 суток | 16 ГБ | 121 ГБ | ~250 ГБ |

Результаты одного решения не нужны другому: их можно обучать на разных машинах или одно за другим в любом порядке. Прерванный запуск продолжается той же командой, готовые модели не обучаются заново. Исключение — кэши решения 4 (~2,5 часа): они строятся заново, поэтому после готового этапа 0 продолжайте так: `cd solutions/04_block096 && bash run_all.sh 1 2 3`.

```bash
export AVITO_DATA=/data/competition

# решение 1 -> /data/avito-distill/for_blend
make distill-all-scratch AVITO_WORK=/data/avito-distill NETS_PER_GPU=2          # 2 — для карты 24 ГБ, на 16 ГБ уберите

# решение 2 -> solutions/02_label_nets/submission/honestfit-plus-folds.rebuilt.parquet
make label-nets-env
make label-nets-all AVITO_CACHE=/data/avito-cache AVITO_VALIDATION=/data/avito-validation

# решение 3 -> /data/avito-hivaze/predictions
make hivaze-all AVITO_WORK=/data/avito-hivaze

# решение 4 -> solutions/04_block096/runs/block_096/block_096_test.parquet
make block096-env
make block096-all

# смесь -> blend/repro_out/scratch/finals
make env-blend
make blend-scratch DISTILL_RUNS=/data/avito-distill/for_blend HIVAZE_RUNS=/data/avito-hivaze/predictions
```

`AVITO_WORK` у решений 1 и 3 должны быть разными. Если решения обучались на разных машинах, путь к файлам решений 2 и 4 задают `LABEL_NETS_FILE=` и `BLOCK096_FILE=` команды `make blend-scratch`.

**Короче.** `make distill-all` вместо `distill-all-scratch` занимает 5–7 суток: учитель 15 и модель item2vec берутся готовыми из архива `avito_archive_teacher15_item2vec.zip` (4.4 ГБ, md5 `24b4c275357f4c9c218c1a0cb7232b9a`). Его распаковывают туда же, в `/data`, и к команде добавляют `PART1_DIR=/data/avito_archive`. Любое решение можно не пересобирать и взять его предсказания из архива — [blend/README.md](blend/README.md), «Часть блоков из архива».

**Что получится.** Файлы близки к отправленным, но не бит в бит: обучение на видеокарте недетерминировано. Сравнить два файла: `cd blend && ../.venv-blend/bin/python -I repro/compare_submissions.py A.parquet B.parquet`.

**Что проверено.**
- Решение 4: автор обучил его заново дважды — один раз целиком от сырых данных, второй раз этапы 1–3 на готовых кэшах; val NDCG 0.40486 и 0.40524 против 0.40506 у отправленного блока.
- Решение 2: все признаки построены на полных данных, одна сеть из 14 обучена заново (val NDCG 0.40320 против 0.40328), остальные этапы обучения запускались на несколько минут.
- Решения 1 и 3: все шаги проходят в пробе; полное обучение заново не запускалось.
- Блендинг: из сохранённых предсказаний даёт отправленные файлы бит в бит.

## Решения и их вклад

| решение и его инструкция | что даёт блендингу | доля в смеси |
|---|---|---|
| [01_distill_nets](solutions/01_distill_nets/SOLUTION.md) | предсказания 63 сетей и 3 моделей на деревьях, признаки пост-термов | 0.18 (+ сдвиги polish и T) |
| [02_label_nets](solutions/02_label_nets/README.md) | `honestfit-plus-folds.parquet`, md5 `7547e244…` | 0.24 |
| [03_hivaze_students](solutions/03_hivaze_students/README.md) | предсказания 8 учеников и 8 полированных | 0.18 |
| [04_block096](solutions/04_block096/README.md) | `submission_096.parquet`, md5 `e0f23adc…` | 0.40 |

Формула смеси и место каждого блока в коде — [blend/README.md](blend/README.md).

## Финальные файлы

| файл | md5 |
|---|---|
| B2 `cand_m096v_B2_wr58_w40_twin.parquet` | `4e999113977ae454144ac946e5fcc620` |
| B2h `cand_m096_S2h_w40_hz433_twin.parquet` | `9e0d1270b36104ffe332bac92fbf0d38` |
| late28 `blend_B2_late28_m10.parquet` | `0a0d3fc772e2516803db3cd8014429e6` (при сборке в окружении блендинга) |

`blend_B2_late28_m10` — это B2, в котором на лентах 28–29.09 доля блока 096 снижена. Он строится из исходного B2 `cand_m096v_B2_wr58_w40.parquet` (есть в архиве). Сам этот B2 собран до того, как сети полировки были пересчитаны с сохранением весов, поэтому из предсказаний собирается его близкая версия `_twin`: первое место совпадает в 99,8 % лент, корреляция внутри ленты 1,000000.

## Сторонний код

Используются только данные соревнования. Решение 3 построено на открытом решении github.com/hivaze/avito-personal-ranking-2026 (коммит `aeb69b7`), лицензия MIT ([текст](solutions/03_hivaze_students/third_party/hivaze_changes/LICENSE)); изменения команды — в `solutions/03_hivaze_students/third_party/hivaze_changes/`.
