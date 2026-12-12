# Grid Maker

CPU-модуль построения сетки товарной таблицы на фотографии чека. Находит область
чека/стола, строит строки и столбцы таблицы и возвращает координаты ячеек в системе
координат исходной фотографии.

Рабочий рантайм изолирован в `App/grid/` и не импортирует код из `scripts/`.

## Структура

- `App/grid/` — рабочий модуль и его зависимости:
  - `long_receipt_grid.py` — главная точка входа (CLI);
  - `receipt_grid_pipeline.py` — общий маршрут PicoDet → UNet и сборка сетки;
  - `printed_rule_grid.py`, `printed_fold_repair.py`, `printed_total.py` — печатные
    линии, правка сгибов, итоговая строка;
  - `receipt_roi_validator.py` — PicoDet-детектор таблицы;
  - `compare_saved_successful_grids.py` — чтение изображений/сравнение.
- `scripts/` — эксперименты, бенчмарки, загрузчики моделей и пакетный запуск.
- `models/` — веса моделей (не коммитятся, см. `.gitignore`).
- `data/` — входные фото и манифесты (не коммитятся).
- `reports/` — сгенерированные отчёты (не коммитятся).

## Окружение (Python 3.14)

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install --ignore-requires-python -r requirements-experiment-lock.txt
.venv\Scripts\python.exe -m pip install torch segmentation_models_pytorch
```

`--ignore-requires-python` нужен из-за пакета `wired-table-rec` (в метаданных заявлен
`<3.13`); на 3.14 он работает. `torch` и `segmentation_models_pytorch` не входят в
lock-файл и нужны для FairScan.

## Модели

Веса кладутся в `models/` (не в git). Загрузчики:

```bat
.venv\Scripts\python.exe scripts\download_models.py
.venv\Scripts\python.exe scripts\download_picodet_conversions.py
```

Требуемые файлы:
- `models/unet.onnx` — сегментация печатных линий (UNet);
- `models/picodet_layout_1x_table.onnx` — детектор таблицы;
- `models/receipt_detectors/fairscan.pt` — FairScan (DeepLabV3Plus + MobileNetV2),
  берётся из публичного релиза
  <https://github.com/pynicolas/fairscan-segmentation-model/releases> (GPL-3.0)
  и сохраняется под именем `models/receipt_detectors/fairscan.pt`.

## Запуск

Главный модуль:

```bat
.venv\Scripts\python.exe App\grid\long_receipt_grid.py путь_к_фотографии
```

Результат — JSON в stdout: `state`, `route`, `roi`, `cells` (полигоны ячеек),
`rules` (линии), `row_count`, `columns`, `reasons`, `timings_ms`. Флаг
`--refine-folds` включает экспериментальную правку сгибов.

Маршрут: PicoDet ищет таблицу; если таблица не найдена, FairScan измеряет бумагу и при
отношении длины к ширине от 3 запускается сборка сетки из перекрывающихся масок UNet.

Пакетная обработка каталога (модели грузятся один раз, дедупликация по SHA-256):

```bat
.venv\Scripts\python.exe scripts\batch_receipt_grid.py "C:\путь\к\data\output"
```

Пишет автономный отчёт `reports\пакет_чеков_сетка.html` (встроенные изображения и
легенда) и данные `reports\пакет_чеков_сетка_данные.json`. `--limit N` ограничивает
число фото.

## Статус

Это рабочий исследовательский прототип, а не подтверждённый бенчмарк точности.
Состояния `candidate_supported`, `visible_part_only`, `not_confident` отражают
внутренние проверки, а не гарантию правильной сетки. Проблемные кадры и метаданные
сложены в `data/input/` (см. `проблемные_случаи.json`).
