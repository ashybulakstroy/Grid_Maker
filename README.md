# Grid Maker

CPU-модуль построения сетки товарной таблицы на фотографии чека. Находит область
чека/стола, строит строки и столбцы таблицы и возвращает координаты ячеек в системе
координат исходной фотографии.

Рабочий рантайм изолирован в `App/grid/` и не импортирует код из `scripts/`.

## Быстрый маршрут

В одиночном и пакетном режимах FastestDet на CPU первым ищет границы
четырёхколоночной таблицы. Геометрия проверяет пять вертикалей, края
таблицы и блок итога. При необходимости выполняется восстановление линий.
При отказе используется прежний маршрут PicoDet с резервным U-Net
(4 потока, включая повторную попытку на 768). Режимы коррекции складок
обходят FastestDet.

При переносе установки скопируйте вместе с остальными моделями локальный
файл `models/fastest_grid.onnx`. Каталог моделей исключён из Git.
Отсутствие или ошибка модели включает прежний маршрут и записывается
в `routing.fastest_error`. Успешный быстрый путь отмечен
`routing.decision=fastest_grid`. Значение `routing.fastest_decision`
показывает вариант геометрии или причину перехода на PicoDet.

На длинных чеках с разорванными строками FastestDet сначала пробует прямую
сборку сетки по маскам U-Net (вход 384–576 в зависимости от пропорций).
Принимается только сетка из четырёх столбцов, которая совпадает с краями
рамки FastestDet и содержит найденную область итога; она отмечена
`routing.fastest_decision=direct_unet` и `route=direct`.

Если прямая сборка не подошла, выполняется восстановление линий. При бэкенде
DirectML детектор PicoDet в это время считается в фоновом потоке; готовый
результат берётся без дополнительного ожидания при отказе восстановления.
Совмещение отмечено `routing.picodet_overlapped=true`. При CPU-бэкенде PicoDet
стартует только после отказа, чтобы не делить потоки.

Если на горизонтальном кадре (ширина больше 1,3 высоты) FastestDet не нашёл
таблицу, выполняется повторный проход по фото, повёрнутому на 90° в одну и
другую сторону. Принятая сетка, линии и область итога отображаются обратно в
координаты исходной фотографии: `routing.fastest_decision=sideways_geometry`,
поле `rotation_ccw` хранит угол поворота.

- `--no-fastest` отключает только FastestDet.
- `--early-exit` экспериментально пропускает повторную сегментацию при
  слабых вертикалях. Возможен пропуск восстанавливаемой таблицы.
  По умолчанию обе попытки сохранены. Пропуск отмечается в `retry_skipped`.

## Структура

- `App/grid/` — рабочий модуль и его зависимости:
  - `long_receipt_grid.py` — главная точка входа (CLI);
  - `receipt_grid_pipeline.py` — общий маршрут PicoDet → UNet и сборка сетки;
  - `printed_rule_grid.py`, `printed_fold_repair.py`, `printed_total.py` — печатные
    линии, правка сгибов, итоговая строка;
  - `partial_grid.py` — реконструкция частично видимой таблицы для проверки;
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

FastestDet можно переобучить на своих фото. Модуль создаёт псевдоразметку
таблиц установленным PicoDet, записывает рамки и статусы фото в CSV,
обучает FastestDet и сохраняет ONNX:

```bat
.venv\Scripts\python.exe scripts\train_fastest_grid.py data\input
```

По умолчанию модель сохраняется в `models/fastest_grid.onnx`, а CSV и кэш
исходного FastestDet — в `reports/fastest_training/`. Фото с нулём или
несколькими рамками PicoDet пропускаются. Нужно не менее 8 фото с одной
рамкой. Пути и параметры можно настроить:

```bat
.venv\Scripts\python.exe scripts\train_fastest_grid.py data\input --output models\fastest_grid.onnx --work-dir reports\fastest_training --epochs 120 --batch-size 8 --threads 3
```

Для обучения установите PyTorch, OpenCV, NumPy и ONNX Runtime. При первом
запуске скрипт загружает исходный FastestDet с GitHub. Проверяйте созданные
рамки в `pseudolabels.csv`, поскольку это автоматическая разметка PicoDet.
Скрипт перезаписывает указанный файл модели при успешном обучении.

Требуемые файлы:
- `models/unet.onnx` — сегментация печатных линий (UNet);
- `models/picodet_layout_1x_table.onnx` — детектор таблицы;
- `models/receipt_detectors/fairscan.pt` — FairScan (DeepLabV3Plus + MobileNetV2),
  берётся из публичного релиза
  <https://github.com/pynicolas/fairscan-segmentation-model/releases> (GPL-3.0)
  и сохраняется под именем `models/receipt_detectors/fairscan.pt`.

## Гибридный режим (Windows)

Для установки после загрузки моделей запустите из корня проекта:

```bat
.venv\Scripts\python.exe scripts\setup_directml.py
```

Скрипт кладёт сборку DirectML 1.24.4 в `.venv/grid-directml` вне
`site-packages` и создаёт две части PicoDet в `models/directml`.
При изменении исходных весов требуется заново проверить точки разделения.
Оба штатных запуска (CLI и пакетный) по умолчанию используют быстрый режим
и пытаются подключить гибрид. Один фоновый процесс на пакет выполняет
вычисление признаков PicoDet на GPU и декодирование рамок на CPU.
В основном процессе остаются U-Net на CPU, геометрия и FairScan.
В отсутствие DirectML, при ошибке процесса или вырожденных рамках
детектор переключается на CPU и обрабатывает тот же кадр.

- `picodet_backend` в JSON — `directml_features_cpu_boxes` либо `cpu`.
- `picodet_fallback` — причина аварийного возврата на CPU (если был).
- `--cpu` — быстрый алгоритм без запуска DirectML.
- `--single-runtime` — одна сборка ONNX Runtime DirectML 1.24.4 для CPU и GPU,
  без фонового процесса. Доступно для одного фото и для пакета после
  `scripts/setup_directml.py`. U-Net выполняется на CPU этой же сборки.
  В JSON `onnxruntime_version` показывает версию основного процесса,
  `picodet_worker` — используется ли отдельный процесс для детектора.
- `--no-fast-grid` — исходный CPU-маршрут без предварительного отбора.

## Быстрый режим

`.venv\Scripts\python.exe App\grid\long_receipt_grid.py --fast-grid "путь к фото"`

Для одной таблицы без обрезанных краёв режим проверяет пять вертикальных
границ, их длину и разрывы горизонтальных линий. Если профиль подходит,
сетка строится по печатным линиям. При отказе проверок сетки или области
итога используется обычный маршрут. При `--refine-folds` геометрия пропускается.
В JSON поле `routing.decision` содержит причину выбора, `routing.screen_ms` —
время отбора после детектора, `routing.attempt_ms` включает и сам отбор.
Отбор и построение правил используют один проход поиска контуров штрихов, а
готовое полутоновое изображение передаётся в уточнение без повторного
пересчёта, поэтому быстрый путь не сканирует маски заново.

Контрольный бенчмарк из корня проекта (основная подборка требует
`C:\Work\Prj_36_OCR2\data\output`):

```bat
.venv\Scripts\python.exe scripts\benchmark_cpu_routes.py gate 5 tuned screen
.venv\Scripts\python.exe scripts\benchmark_cpu_routes.py fullgate 3 tuned screen
.venv\Scripts\python.exe scripts\report_fast_grid.py
```

Сырые результаты находятся в TEMP, автономный отчёт — в `reports/fast_grid.html`.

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

Если U-Net не строит профиль строк, для частично видимой четырёхколоночной
таблицы выполняется реконструкция по сохранившимся линиям. Результат лежит в
поле `partial_grid` со статусом `review_required`, достроенные ячейки отмечены
в `estimated_cell_indices`, а повторная сегментация пропускается
(`retry_skipped=partial_grid`). На длинных многотайловых кадрах расширенная
область пробуется раньше исходной; если FairScan уже покрывает бумагу,
лишнее расширение пропускается (`retry_skipped=weak_full_paper_expansion`).

Для умеренно вытянутых вертикальных чеков (отношение высоты к ширине примерно
до 3,5) сначала пробуется дешёвая повторная сборка из двух перекрывающихся окон
U-Net на 640 или 512; для маршрута FairScan к кадру применяется CLAHE. Принятая
сетка отмечена в `retry_method=two_tiles_clahe` или `two_tiles`, иначе
выполняются прежние попытки на 768.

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
