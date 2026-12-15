# Часть 1 из 3: сети с дистилляцией, ученики открытого решения и итоговая смесь

В этом архиве всё, что относится к этой части решения:

- код и документация (`README.md` — подробная инструкция, `REPORT.md` — описание алгоритмов);
- веса всех моделей;
- входы для пересчёта предсказаний из весов;
- готовые предсказания, из которых собираются оба финальных файла.

Ниже — что где лежит и команды, проверенные на распакованной копии этого архива. Команды из `README.md`, раздел 6, написаны для рабочей копии. Для распакованного архива берите команды отсюда.

## Как связаны три части

Части 2 и 3 — блоки двух других участников команды. У каждой свой архив и своя инструкция. Каждая строит один файл предсказаний для теста. Эта часть смешивает оба файла со своими блоками и получает финальные файлы.

| файл | какая часть его строит | md5 |
|---|---|---|
| `team_inputs/honestfit-plus-folds.parquet` | часть 2, сети на метках | `7547e2446a6d4bbeef190fbf115a802d` |
| `team_inputs/submission_096.parquet` | часть 3, блок 096 | `e0f23adc570e99703eb4e8722ff71f9a` |

Копии обоих файлов лежат в этом архиве, поэтому уровень 1 работает сразу после распаковки. Чтобы проверить решение целиком:

1. Части 2 и 3 строят свои файлы.
2. md5 этих файлов сравниваются с md5 из таблицы.
3. Уровень 1 этой части собирает из них финальные файлы.

## Что внутри

| что | где | файлов | объём |
|---|---|---|---|
| Код, документация, описи, протоколы проверок | `README.md`, `REPORT.md`, `src/`, `scripts/`, `jobs/`, `repro/`, `manifests/`, `env/`, `history/`, `runs/proposals/*.py`, `third_party/hivaze_changes/`, `third_party/hivaze_polish/` | 581 | 2.8 МБ |
| Входы уровня 1: готовые предсказания моделей, признаки пост-термов, файлы частей 2 и 3 | по списку `manifests/level1_inputs.tsv`: `runs/remote/`, `runs/hz_*/`, `runs/proposals/d15t/out/`, `data/features*/`, `team_inputs/`, … | 154 | 1.65 ГБ |
| Веса сетей с дистилляцией: 22 базовые, 5 опорных, 36 полированных | `runs/nn-*/`, `runs/s86_twins/nn-3NNN/` | 189 | 14.02 ГБ |
| Модели на деревьях | `runs/lgb-c0123-c1n/`, `runs/r1-c0-c1/`, `runs/r1-c0-c1leak/` | 6 | 8.2 МБ |
| Ученики открытого решения: 38 чекпойнтов, входы валидации и теста с таблицами эмбеддингов товаров | `third_party/hivaze_artifacts/` | 203 | 2.55 ГБ |
| Входы для пересчёта из весов (валидация и тест) | `data/compact/val`, `data/compact/test`, `runs/multi_clean_tables/`, `xfeat_f5n/`, `xfeat_f5r/`, `data/features_gbdt/` | 32 | 3.88 ГБ |
| Модель item2vec | `runs/i2v_model/` | 4 | 3.98 ГБ |
| Оценки учителя 15 на train | `runs/teacher15/` | 9 | 1.00 ГБ |
| **всего** | | 1179 | 27.09 ГБ |

Каждый файл архива с размером и md5 перечислен в `manifests/package_files.tsv`.

## Окружение

Linux, Python 3.12. Все команды запускаются из корня распакованного архива.

```bash
python3.12 -m venv .venv                  # на Ubuntu нужен пакет python3.12-venv; без него: uv venv --seed --python 3.12 .venv
.venv/bin/pip install click -e .          # пакет avito из src/ с библиотеками из pyproject.toml: уровень 1 и модели на деревьях
.venv/bin/pip install torch==2.15.0       # сети уровня 2: одна видеокарта от 16 ГБ
.venv/bin/pip install gensim==4.4.0       # только уровень 3 (item2vec)
```

Версии, на которых всё проверено, перечислены в `env/`. У открытого решения своё окружение, см. ниже.

## Уровень 1: предсказания → финальные файлы (CPU, около 2 минут)

```bash
bash repro/level1_finals.sh
```

Должно получиться:

```
FINAL B2  …/cand_m096v_B2_wr58_w40_twin.parquet: 2904806 rows, md5 4e999113977ae454144ac946e5fcc620 -> IDENTICAL to the submitted file
FINAL B2h …/cand_m096_S2h_w40_hz433_twin.parquet: 2904806 rows, md5 9e0d1270b36104ffe332bac92fbf0d38 -> IDENTICAL to the submitted file
```

При других версиях `polars` или `pyarrow` байты parquet могут отличаться при тех же оценках. Сравнение в этом случае описано в `README.md`, раздел 5.

## Уровень 2: веса → предсказания

### Сети с дистилляцией

- **Где веса:**
  - `runs/nn-*/` — 22 базовые и 5 опорных сетей;
  - `runs/s86_twins/nn-3NNN/` — 36 полированных сетей.
- **Что в каждой папке:** `run.json`, `snap_states.pt` и `model.pt`. В `snap_states.pt` 12 снапшотов, в смеси используются последние 6. Файл `model.pt` скрипт загружает первым, поэтому он тоже нужен.
- **f5-входы.** В `run.json` путь к ним записан абсолютным путём машины обучения: `/workspace/avito/xfeat_f5n` или `/workspace/avito/xfeat_f5r`. В архиве эти папки лежат в корне, путь передаётся ключом `--xfeat-dir`:

```bash
run=runs/s86_twins/nn-3707                # любая папка из runs/s86_twins или runs/nn-*
name=$(basename $run)
x=$(.venv/bin/python -I -c 'import json, os, sys; print(os.path.basename(json.load(open(sys.argv[1])).get("xfeat_dir") or ""))' $run/run.json)
.venv/bin/python -I scripts/rescore_nn.py --run $run --snap-states 6 ${x:+--xfeat-dir $x} --out repro_out/level2/$name-snap
.venv/bin/python -I repro/compare_scores.py repro_out/level2/$name-snap/test_scores.npy runs/remote/$name/test_scores_snap.npy --split test
```

Для базовых и опорных сетей сравнивать с `runs/remote/<сеть>-snap/test_scores.npy`, у них есть и `val_scores.npy`. Это предсказания, которые читает уровень 1.

- **Ожидаемый результат:** корреляция внутри ленты 1.000000, первое место меняется в 0.1–0.3 % лент. Причина: при обучении оценки считались в смешанной точности, а здесь пересчитываются во float32.
- **Время:** около 2 минут на сеть на RTX 5060 Ti.
- **Три опорные сети `nn-184`, `nn-192`, `nn-194`** читают таблицы векторов `runs/multi_tables` и `runs/aud_small_tables`. Этих таблиц в архиве нет. Их строят команды `repro/verification/1202_archive_rebuild/zz_repro_job4.sh` из модели item2vec (уровень 3). Эти сети участвуют только в двух константах смеси, а константы записаны в коде.

### Модели на деревьях

Для них признаки построены по всем кускам train и лежат в `data/features_gbdt/`. Скрипт читает признаки из `data/features` текущей папки, где лежит вариант для уровня 1. Поэтому запуск идёт из отдельной папки:

```bash
mkdir -p repro_out/gbdt/data
ln -s ../../../data/features_gbdt repro_out/gbdt/data/features
ln -s ../../../data/compact repro_out/gbdt/data/compact
cd repro_out/gbdt
../../.venv/bin/python -I ../../scripts/predict_lgb.py --run ../../runs/lgb-c0123-c1n --split data/compact/val --split data/compact/test --extra c1 --zero leak_later --out lgb-c0123-c1n
../../.venv/bin/python -I ../../scripts/predict_lgb.py --run ../../runs/r1-c0-c1 --split data/compact/val --split data/compact/test --extra c1 --out r1-c0-c1
../../.venv/bin/python -I ../../scripts/predict_lgb.py --run ../../runs/r1-c0-c1leak --split data/compact/val --split data/compact/test --extra c1 --zero leak_later --out r1-c0-c1leak0
cd ../..
.venv/bin/python -I repro/compare_scores.py repro_out/gbdt/lgb-c0123-c1n/test_scores.npy runs/remote/lgb-c0123-c1n/test_scores.npy --split test
```

Ожидаемо: корреляция 0.99999…1.000000, первое место меняется не более чем в 0.1 % лент.

### Ученики открытого решения

- **Код:** github.com/hivaze/avito-personal-ranking-2026, коммит `aeb69b7`, плюс наши изменения из `third_party/hivaze_changes/`: 3 файла кода, `configs/paths.toml` и рецепты.
- **Чекпойнты:** 38 моделей в `third_party/hivaze_artifacts/runs/checkpoints/`. В финалах участвуют 16: 8 базовых и 8 с суффиксом `_pol`.
- **Входы валидации и теста** лежат в `third_party/hivaze_artifacts/`: плоские массивы, признаки (с f5-колонками) и таблицы эмбеддингов товаров. Данные соревнования для пересчёта не нужны.
- **Окружение** у открытого решения своё: его строит `uv sync` по инструкции открытого решения (torch 2.11.0, CUDA 13.0). Версии, на которых проверено, — `env/freeze_archive_hivaze_venv.txt`.

```bash
git clone https://github.com/hivaze/avito-personal-ranking-2026 repro_out/hivaze
git -C repro_out/hivaze checkout aeb69b7
cp -r third_party/hivaze_changes/avito_ranker third_party/hivaze_changes/configs repro_out/hivaze/
cp -r third_party/hivaze_artifacts/. repro_out/hivaze/artifacts/
cd repro_out/hivaze && uv sync
AVITO_HOST_INPUTS=1 .venv/bin/python scripts/06_predict.py --checkpoint artifacts/runs/checkpoints/hz_s961_pol.pt --member hz_s961_pol --out-dir ../hz
cd ../..
.venv/bin/python -I repro/compare_scores.py repro_out/hz/predictions/nn_hz_s961_pol_trainonly_test.npy runs/hz_hstale/hz_s961_pol_test.parquet
```

Файлы, которые читает уровень 1:

- `runs/hz_hstale/<модель>_pol_test.parquet` — для `hz_s961`, `hz_s961f`, `hz_s962`, `hz_s962f`;
- `runs/hz_hlight/<модель>_pol_test.parquet` — для `hz_p961`, `hz_p961f`, `hz_p962`, `hz_p962f`;
- базовые модели — `runs/hz_stage1`, `runs/hz_h3`, `runs/hz_stage1b`, `runs/hz_h4` (список в `manifests/level1_inputs.tsv`).

На той же видеокарте (RTX 5060 Ti) предсказания совпадают с сохранёнными побайтно. На другой видеокарте возможны расхождения в последних знаках.

## Как проверен этот архив

07.12 архив распакован в пустую папку на машине с RTX 5060 Ti. Рабочие папки проекта на время проверки были убраны. Дальше выполнены команды этого файла:

| шаг | результат |
|---|---|
| `unzip -t` | ошибок нет; md5 распакованных файлов совпадают с `manifests/package_files.tsv` |
| окружение | `uv venv --seed` (на машине не было `python3.12-venv`), затем `pip install click -e .` и `pip install torch==2.15.0` с PyPI |
| уровень 1 | оба финальных файла побайтно равны отправленным |
| сети `nn-3707`, `nn-312`, `nn-231` | корреляция внутри ленты 1.000000; первое место меняется в 0.14–0.24 % лент |
| три модели на деревьях | корреляция 0.999998; первое место меняется в 0.03–0.06 % лент |
| ученик открытого решения `hz_s961_pol` | побайтно равен файлу из `runs/hz_hstale/` |

## Уровень 3: от данных соревнования

Порядок описан в `README.md`, раздел 7. Две вещи заново побитово не получить, поэтому они хранятся готовыми:

- модель item2vec: `runs/i2v_model/`;
- оценки учителя 15 на train: `runs/teacher15/`.
