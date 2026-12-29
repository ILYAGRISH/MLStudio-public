# JUPYTER-ROLL: локальный запуск L01–L15

**Материалы курса.** Рядом с папкой `MLStudio` нужна папка `..\MSU` с 15 проверенными ноутбуками
курса — только файлами с исходными именами вида `L01_….ipynb` … `L15_….ipynb` из списка
установщика, не произвольными `.ipynb`. Выберите **один** источник — из корня проекта в PowerShell:

1. **Colab (по умолчанию):** `.\install-course.bat` или `.\install-course.bat --source colab` —
   15 опубликованных ноутбуков с сохранёнными выводами по прямым Google Drive/Colab-ссылкам со
   страниц MSU.AI; работающий сайт не нужен, если доступны прямые файлы.
2. **GitHub:** `.\install-course.bat --source github` — закреплённые ветки
   `msu-ai-course/msu-ai-lectures` (dev-2.3 для L01–L08, dev-2.4 для L09–L15). Оригиналы
   сохраняются в `..\MSU\github-originals`, а в `..\MSU` — совместимые копии с точечными
   поправками до порядка и исходников комплекта 2025 года без готовых выводов. Авторство не
   подменяется; пояснения в приложении могут ссылаться на примеры выводов из учебного комплекта.
3. **Офлайн из своей копии:** `.\install-course.bat --from-folder "D:\Backup\MSU"` — проверенная
   папка (например, резервная копия).

Установщик проверяет SHA-256, размер и структуру файлов, **не запускает код** и **не заменяет
существующие файлы** — только дополняет недостающие (возможна смесь источников). Чтобы заменить
комплект целиком, вручную переместите прежнюю папку `..\MSU` в безопасное место, установите нужный
источник и перезапустите приложение.

**Проверка и резервная копия.** Без сети и записи: `.\install-course.bat --check`. Копия только 15
проверенных ноутбуков установленного курса с исходными именами (со встроенными выводами при
наличии) в отдельную пустую папку: `.\install-course.bat --backup "D:\Backup\MSU"`; PDF, внешние
изображения, наборы, модели и `github-originals` в неё не входят. Для офлайн-команд, `--check` и
`--backup` нужен доступный Python 3.12 (`.venv` или `uv`). После установки перезапустите приложение.

PDF-лекции и внешние медиа установщик не скачивает: свои исходные PDF (`Lxx ... .pdf`) и папка
`GIF` с нужными GIF добавляются в `MSU` отдельно, часть иллюстраций может потребовать подготовки;
сами материалы в репозиторий не входят. Без курса работают лаборатории и практикум, читать лекции
можно без Jupyter.

Курс открывается в ML Studio через `start.bat`; отдельный Jupyter Lab/Notebook не нужен. Live-ячейки
L01–L15 выполняются в общем окружении `.venv-live` (Windows, Python 3.12), которое готовит
`install-live-roll.bat`. Базовые пакеты для всех лекций ставит `install-live-roll.bat`, а группы
L04–L15 и установщики `install-live.bat`/`install-live-l03.bat` для L02/L03 подключаются по
необходимости. Установщик `install-live-roll.bat` не меняет ноутбуки, `.venv` и `storage`: он
ставит только Python-пакеты из `requirements-live-roll*.txt` (нужны `uv` в `PATH` и доступ к
индексу пакетов или заполненный кэш `uv`), не запускает ноутбуки, `!pip`-ячейки, `git+...` и
внешние скрипты, а наборы данных и веса моделей не подготавливает.

При открытии лекции без готового ядра появляется предупреждение; читать лекцию и редактировать код можно и дальше, без запуска. Указанные установщики — базовая установка `.venv-live` для L01 и других лекций `install-live-roll.bat` (при необходимости с дополнительной группой), а для L02/L03 `install-live.bat` и `install-live-l03.bat` с подготовкой данных этих лекций — выполняйте из той же папки, откуда запускали `start.bat`: у каждой копии ML Studio своя `.venv-live`, соседней папки `..\MSU` недостаточно. После установки нажмите **F5**.

## 1. Быстрый старт и первая проверка

Из корня репозитория в PowerShell:

```powershell
.\install-course.bat
.\install-course.bat --check
.\install-live-roll.bat
.\start.bat
```

Установка и сборка самого приложения — это `install.bat` (создаёт `.venv` и `.venv-ml`, ставит
зависимости, готовит примеры/фото и собирает `frontend`); `start.bat` вызывает его автоматически,
только если нет `frontend\dist\index.html`. `install-course.bat` только скачивает `.ipynb` курса
(после него перезапустите приложение); `install-live-roll.bat` создаёт только окружение
`.venv-live` для учебных ячеек. Не путайте эти установщики.

Откройте `http://127.0.0.1:18765`, раздел **«Курс МГУ»** → **L01** → раздел «Данные» и выполните
первую пробу: ячейки **№122** (`load_wine`), **№124** (`y.unique()`) и **№126** (гистограмма).
Запуск — кнопкой **«Запустить»** или **Ctrl+Enter** в редакторе. Базовой установки
`install-live-roll.bat` достаточно для Jupyter (`ipykernel` и `kernelspec` в `.venv-live`) и
первых ячеек L01: данные `load_wine` входят в scikit-learn. `start.bat` сам запускает приложение
(и при необходимости `install.bat`). Установщики `install-live.bat` и `install-live-l03.bat`
являются дополнительными для L02/L03 — они готовят данные этих лекций (и пакеты L03), см.
раздел 3. Список групп установщика: `.\install-live-roll.bat help`.

Диагностика без запуска ячеек и установки пакетов:

```powershell
.\.venv-live\Scripts\python.exe -X utf8 -m tools.live_roll_setup
```

Она проверяет установленные пакеты по `requirements-live-roll*.txt`, наличие `kernelspec`
`python3/kernel.json` для базы, состояние `torch`/CUDA (если `torch` установлен) и печатает
готовые команды PowerShell для групп. Отдельную группу можно проверить через `--group l10`,
обязательные — через `--require base` (можно несколько); `--require` возвращает код ошибки, если
базы, `kernelspec` или требуемой группы нет. Проверка читает метаданные пакетов, не устанавливает
пакеты и не запускает ячейки курса.

Дополнительные группы ставятся одной командой с базой; повторный запуск не меняет ноутбуки,
`.venv` и `storage`:

```powershell
.\install-live-roll.bat torch
.\install-live-roll.bat l04
.\install-live-roll.bat vision
.\install-live-roll.bat l09
.\install-live-roll.bat l10
.\install-live-roll.bat l11
.\install-live-roll.bat l13
.\install-live-roll.bat l14
.\install-live-roll.bat l15
```

| Группа | Что добавляет |
|---|---|
| база (`install-live-roll.bat`) | `ipykernel`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `pillow`, `tqdm`, `networkx`; `requests` сюда не входит |
| `torch` | `torch==2.16.0` из обычного индекса PyPI (без отдельного CUDA-индекса); уже установленный `torch==2.16.0` сохраняется |
| `l04` | `torch`, `catboost`, `imbalanced-learn`, `mlxtend`, `phik`, `boruta`, `umap-learn` |
| `vision` (синонимы `l05`–`l08`, `l12`) | `torchvision==0.29.2`, `timm`, `torchsummary`, `lightning`, `tbparse`, `torchmetrics`, `torchviz`, `lion-pytorch`, `torch-geometric`, `librosa`, `nibabel`, `scikit-image`, `openai-clip`, `huggingface-hub==0.36.0`; `torchaudio` не входит |
| `l09` | `torch`, `lightning`, `tbparse`, `torchmetrics`, `torcheval`, `nltk`, `statsmodels`, `statsforecast` |
| `l10` | `torch`, `transformers==4.57.3`, `datasets==5.0.1`, `evaluate`, `sentencepiece`, `sentence-transformers`, `accelerate`, `peft` (PyPI), `huggingface-hub==0.36.0`, `safetensors`, `tokenizers`, `bert-score`, `timm`, `torchvision`, `torchmetrics`, `torcheval`, `lightning`, `tbparse` |
| `l11` | `torch`, `torchvision`, `timm`, `lightning`, `torchmetrics`, `transformers`, `huggingface-hub`, `safetensors`, `tokenizers`, `pycocotools`, `albumentations`, `scikit-image`, `segmentation-models-pytorch`, `ultralytics`, `segment-anything` (PyPI), `requests` |
| `l13` | `torch`, `diffusers==0.36.0`, `transformers`, `accelerate`, `peft`, `huggingface-hub`, `safetensors`, `tokenizers`, `lightning`, `tbparse`, `torchmetrics[image]`, `torchvision` |
| `l14` | `torch`, `shap`, `lime`, `captum`, `grad-cam`, `saliency`, `scikit-image`, `transformers`, `huggingface-hub`, `safetensors`, `tokenizers`, `sentencepiece`, `torchvision`, `timm`, `torchsummary` |
| `l15` | `torch`, `gymnasium[classic-control]` (приносит `pygame-ce`, модуль `pygame`), `moviepy==2.2.1`, `pillow==11.3.0` |

Все дополнительные группы подключают `torch` через `-r requirements-live-roll-torch.txt`.
`!pip`-ячейки ноутбуков пакеты не ставят (в live-режиме они проверяют модули и подсказывают
установку); `diffusers[training]` отдельно не включён; `peft`, `segment-anything` и `openai-clip`
берутся из PyPI, а не из `git+...`.

## 2. Live-адаптации и материалы

- `!pip` в live-режиме не устанавливает пакеты, а проверяет модули и подсказывает установку.
  Пути `/content/...` переписаны относительно рабочей папки `storage/live/Lxx`.
- Вместо `!wget` файл должен быть подготовлен заранее; при нехватке ресурса ошибка возникает
  только в соответствующей ячейке, запуск ядра и остальных ячеек не блокируется. В интерфейсе
  оригинал кода лекции из ноутбука и сохранённый в нём авторский результат (при наличии; в
  GitHub-копиях выводов нет) показываются отдельно от локальной версии и ваших запусков;
  **«Восстановить»** возвращает локальную (адаптированную) версию ячейки до ваших правок, а не
  текст оригинального ноутбука. Кнопки ИИ по авторскому выводу доступны только при его наличии.
- При наличии проверенных локальных копий в `storage/datasets` (совпали `source.json` и sha256)
  автоматически готовятся: **L04** — `titanic.csv`, `customer_segmentation.csv`,
  `wine_quality_data.csv`; **L09** — `airline-passengers.csv`; **L10** — `bbc.zip`; **L11** —
  аннотации `annotations/instances_val2017.json` и три изображения COCO
  (`000000448263.jpg`, `000000060855.jpg`, `000000435206.jpg`). Если проверенной копии нет,
  соответствующий файл нужно подготовить вручную или через `tools.live_assets`.
- **MNIST и Fashion-MNIST** при вызове конкретной ячейки подставляются из проверенных локальных
  файлов `storage/datasets/mnist/raw` и `storage/datasets/fashion/raw` (нужны `source.json` и
  совпадающие sha256/размеры). В torchvision-ячейках `download=True` отключён: для MNIST и
  Fashion-MNIST он заменён на локальную подготовку, а для остальных наборов — на `download=False`;
  через этот код наборы не скачиваются.
- Для Hugging Face в вызовы `from_pretrained(...)` (кроме `nn.Embedding.from_pretrained`) добавлен
  `local_files_only=True`: такая модель загрузится только из заранее подготовленного локального
  кэша. При этом некоторые вызовы torchvision, timm и других библиотек (предобученные веса,
  `torch.hub`, `load_dataset` и т.п.) могут обращаться в сеть сами — адаптер это не блокирует;
  если нужна работа без сети, такие ресурсы готовятся заранее.
- `setup_colab.sh`, `git clone` и внешние скрипты не запускаются; для L15 старый `gym` заменён на
  `gymnasium`, а импорт видео — на `from moviepy import ImageSequenceClip`. `torch.hub` для GAN и
  каталоги из `git clone` ищутся только локально и при отсутствии дают ошибку с подсказкой.

Отдельные ресурсы можно явно перечислить и подготовить по одному (`.venv` — окружение приложения):

```powershell
.\.venv\Scripts\python.exe -m tools.live_assets L05
.\.venv\Scripts\python.exe -m tools.live_assets L05 --fetch lc_mnist_weights.txt
```

Первая команда только показывает перечень и статусы без скачивания; вторая подготавливает один
выбранный ресурс в `storage/live/L05`: уже существующий файл не перезаписывает, повторно
использует проверенную копию из `storage/datasets` или скачивает файл по HTTPS с `edunet.kea.su`. `.py`, `.sh`, `git`-каталоги, HTML и динамические
URL не скачиваются — их готовят вручную. `install-live-roll.bat` `tools.live_assets` не вызывает.

## 3. Что учесть по лекциям

`install-live-roll.bat torch` (и группы, включающие `torch`) ставит `torch==2.16.0` из обычного
индекса PyPI, без CUDA-индекса и без отдельной настройки GPU; установленный `torch==2.16.0`
сохраняется. Код в ячейках сам выбирает устройство: CUDA используется, только если
`torch.cuda.is_available()`, иначе вычисления идут на CPU, поэтому скорость и доступность GPU
зависят от установленного `torch`, драйверов и ресурсов конкретной машины.

Адаптер не скачивает наборы данных и веса сам: вместо `!wget` он требует заранее подготовленный
файл, а перечисленные выше локальные копии и MNIST/Fashion-MNIST подставляет из `storage/datasets`.
Часть библиотечных вызовов (torchvision, timm, YOLO, CLIP, `torch.hub`, `load_dataset` и др.) может
скачивать предобученные веса или данные — это адаптером не блокируется, и для работы без сети
такие ресурсы нужно заранее положить в локальный кэш.

| Лекция | Группа | Особенности |
|---|---|---|
| L01 | база (`install-live-roll.bat`) | встроенные данные; первая проба — ячейки №122, №124, №126 |
| L02 | база + при необходимости `install-live.bat` | `student_scores.csv` и `interactive_visualization.py` лежат в `backend` и копируются в рабочую папку; для `anscombe.csv` нужна копия в `storage/datasets/anscombe/raw` (отсутствующий файл подготавливает `tools.live_data` из `install-live.bat`, если есть сеть) |
| L03 | база + при необходимости `install-live-l03.bat` | `install-live-l03.bat` добавляет пакеты L03 (`xgboost`, `lightgbm`, `catboost`, `optuna`, `pytorch-tabnet`) и готовит данные Heart Disease и California Housing |
| L04 | `l04` | Titanic/Customers/Wine — из проверенных локальных копий `storage/datasets`; `random_features.csv`, `scRNAseq_CITEseq.txt`, `rnaseq_data.tab.txt` — через `live_assets`/вручную; `tSNE.html` — вручную; `torch` входит в группу |
| L05 | `vision` | `lc_mnist_weights.txt`, `lc_cifar10_weights.txt`, `universal_approximation.mp4` — через `live_assets`; `focal_loss.py` — вручную; MNIST — из проверенной локальной копии raw по ячейке; для `torchviz` нужен системный Graphviz `dot` |
| L06 | `vision` | `2layer.pt`, изображения, `someones_epi.nii.gz`, `data.zip` — через `live_assets`/вручную; `test.jpg` — динамический URL, вручную; CIFAR-10 и YESNO через `download=False` не скачиваются; `torchaudio` не установлен, аудио-ячейка не покрыта |
| L07 | `vision` | `model_soup_log.zip` — через `live_assets`; MNIST — локально по ячейке, CIFAR-10 — только из локально подготовленных данных (`download=False`); обучение может быть медленным |
| L08 | `vision` | `imagen.zip`, `imagenet_class_index.json` — через `live_assets`/вручную; предобученные torchvision/timm-веса могут скачиваться при вызове |
| L09 | `l09` | `airline-passengers.csv` — из проверенной локальной копии; NLTK-корпуса, GloVe, `s2s.py`, словари и веса — через `live_assets`/вручную (NLTK-данные — в локальный `nltk_data`); `/content` переписан |
| L10 | `l10` | `bbc.zip` — из проверенной локальной копии; остальные ресурсы (`s2s.py`, `logs.zip`, изображения и др.) — через `live_assets`/вручную; HF-модели требуют локального кэша из-за `local_files_only=True`; `datasets==5.0.1` ставит `fsspec 2026.6.0` |
| L11 | `l11` | COCO-аннотации и 3 фото — из проверенных локальных копий; остальные ресурсы — через `live_assets`/вручную; `requests` входит в группу; предобученные веса могут требовать кэш/загрузку; `opencv-python` и `opencv-python-headless` ставятся вместе |
| L12 | `vision` | `small_face_dataset.zip` — через `live_assets`; изображение для `test.jpg` (URL `capybara_image.jpg` в ячейке 110) — вручную; MNIST — из проверенной локальной копии raw по ячейке; веса CLIP и других моделей могут скачиваться при вызове; `openai-clip` из PyPI |
| L13 | `l13` | `ddpm_fmnist_28.zip` — через `live_assets`; Fashion-MNIST — локально из raw по ячейке; CIFAR-10 через `download=False` не скачивается; HF-модели требуют локального кэша; `torch.hub`/`git clone` — только локально/вручную |
| L14 | `l14` | `boston_dataset.csv` — вручную; `cat_and_dog1.jpg`, `imagenet_class_index.json` — через `live_assets`/вручную; `fetch_20newsgroups` работает с `download_if_missing=False` (нужен локальный кэш); HF-модель требует кэша; веса ResNet18 и др. могут скачиваться; `grad-cam` тянет `opencv-python-headless` |
| L15 | `l15` | `gymnasium[classic-control]` с `pygame-ce` (рендер) и `moviepy==2.2.1` (`from moviepy import ImageSequenceClip`), `pillow==11.3.0`; `mdp.py`, `checkpoint.pth`, `rl_control_system.mp4` — через `live_assets`/вручную; `setup_colab.sh` не запускается; два отдельных видео сохраняются в `storage/live/L15/video`; для записи видео нужен ffmpeg |

**L15: контрольные точки и видео.** Ячейки №103/104 при коротком обучении CEM создают
`checkpoint-cem.pth`; №108/109 показывают результат этого обучения. Ячейка №111 только проверяет
наличие авторских весов `checkpoint.pth` — их нужно заранее подготовить командой
`.\.venv\Scripts\python.exe -m tools.live_assets L15 --fetch checkpoint.pth`; №112/113 показывают
результат с этими авторскими весами. Видео от двух сценариев сохраняются раздельно в
`storage/live/L15/video`.
