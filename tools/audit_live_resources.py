"""Офлайн-инвентаризация и опциональная сетевая проверка ресурсов live-лекций L01-L15.

Без --check-online скрипт ничего не скачивает и ничего не изменяет: он только
читает каталог tools.live_assets, известные ресурсы адаптеров L02/L03,
course-reserve/examples, backend/ и (при наличии) storage/ и печатает отчёт.

С --check-online выполняется только HEAD (при необходимости bounded GET Range
0-1023) по явному белому списку официальных публичных источников: URL из
CATALOG, фиксированные URL загрузчиков и официальные источники резерва.
Содержимое не сохраняется, TLS проверяется, авторизация не используется,
редиректы на другой хост, HTTP, localhost и пользовательские URL запрещены.
При массовых тайм-аутах хост отключается, а оставшиеся его ресурсы получают
статус «не проверено отдельно, не ответил хост», а не «удалён».
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import socket
import ssl
import stat
import sys
from pathlib import Path
from urllib import error, request
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import live_assets  # noqa: E402  (stdlib-only каталог проекта)

LECTURES = tuple(f"L{i:02d}" for i in range(1, 16))
HOST_UNVERIFIED_DETAIL = "не проверено отдельно, не ответил хост"
MAX_RANGE_BYTES = 1024
DEFAULT_TIMEOUT = 8.0
DEFAULT_HOST_FAIL_LIMIT = 2
USER_AGENT = "MLStudio-audit-live-resources/1.0"

ALLOWED_HOSTS = frozenset({
    "edunet.kea.su",
    "raw.githubusercontent.com",
    "archive.ics.uci.edu",
    "www.kaggle.com",
    "s3.amazonaws.com",
    "download.pytorch.org",
    "ossci-datasets.s3.amazonaws.com",
    "www.cs.toronto.edu",
    "cave.cs.toronto.edu",
    "ndownloader.figshare.com",
})

LECTURE_GROUPS = {
    "L01": ["base"],
    "L02": ["base"],
    "L03": ["base"],
    "L04": ["l04"],
    "L05": ["vision"],
    "L06": ["l06-start", "vision"],
    "L07": ["vision"],
    "L08": ["vision"],
    "L09": ["l09"],
    "L10": ["l10"],
    "L11": ["l11"],
    "L12": ["vision"],
    "L13": ["l13"],
    "L14": ["l14"],
    "L15": ["l15"],
}

GROUP_REQUIREMENTS = {
    "base": "requirements-live-roll.txt",
    "torch": "requirements-live-roll-torch.txt",
    "l06-start": "requirements-live-roll-l06-start.txt",
    "l04": "requirements-live-roll-l04.txt",
    "vision": "requirements-live-roll-vision.txt",
    "l09": "requirements-live-roll-l09.txt",
    "l10": "requirements-live-roll-l10.txt",
    "l11": "requirements-live-roll-l11.txt",
    "l13": "requirements-live-roll-l13.txt",
    "l14": "requirements-live-roll-l14.txt",
    "l15": "requirements-live-roll-l15.txt",
}

LECTURE_META = {
    "L01": {
        "cells_focus": [122, 124, 126],
        "risks": ["Внешние файлы и веса не требуются: используются встроенные данные scikit-learn."],
        "network": "не требуется для базовых примеров",
        "cache": "не требуется",
    },
    "L02": {
        "cells_focus": [36, 69, 71, 162],
        "risks": [
            "anscombe.csv в дистрибутив не входит: нужен storage/datasets/anscombe/raw/anscombe.csv (tools.live_data, сеть).",
            "student_scores.csv и interactive_visualization.py уже лежат в backend/ и копируются адаптером.",
        ],
        "network": "только для отсутствующего anscombe.csv (tools.live_data)",
        "cache": "storage/datasets/anscombe/raw/anscombe.csv",
        "extra": ["install-live.bat"],
    },
    "L03": {
        "cells_focus": [127, 157, 203, 256, 310, 416, 326, 342, 348, 415],
        "risks": [
            "Heart Disease (heart.csv) и California Housing лежат в storage/datasets и требуют подготовки/сети.",
            "Пакеты L03 (xgboost, lightgbm, catboost, optuna, pytorch-tabnet) ставятся отдельным install-live-l03.bat; ячейки 326/342/348/415 проверяют модули.",
        ],
        "network": "да: heart.csv, California Housing и пакеты L03",
        "cache": "storage/datasets/heart/raw/heart.csv; storage/datasets/california_housing/raw/cal_housing_py3.pkz",
        "extra": ["install-live-l03.bat", "requirements-live-l03.txt"],
    },
    "L04": {
        "cells_focus": [78, 194, 237, 263, 299, 303, 423, 459, 507, 510],
        "risks": [
            "Titanic/Customers/Wine берутся из storage/datasets; Wine при отсутствии raw использует резерв course-reserve/examples/L04/wine_quality.zip (CC BY 4.0).",
            "random_features.csv, scRNAseq_CITEseq.txt, rnaseq_data.tab.txt и tSNE.html готовятся отдельно; rnaseq_data.tab.txt большой (~310 МБ).",
            "Группа l04 включает torch, catboost, phik, boruta, umap-learn и другие пакеты.",
        ],
        "network": "да: отсутствующие наборы и пакеты l04",
        "cache": "storage/datasets/{titanic,customers,wine_quality,random_features,citeseq,rnaseq}/raw",
    },
    "L05": {
        "cells_focus": [15, 16, 19, 59, 214],
        "risks": [
            "L05, ячейки №15 → №16 → №19 (первые шаблоны): в окне подготовки (кнопка «Установить») явно выберите «Авторские веса» (edunet, live_assets: lc_mnist_weights.txt / lc_cifar10_weights.txt) или «Использовать резерв ML Studio» — оба локальных файла course-reserve/examples/L05/mlstudio_alt_l05_mnist_linear_weights.txt и mlstudio_alt_l05_cifar10_linear_weights.txt без сети (собственные линейные модели ML Studio на CPU, не авторские; 92.34% MNIST и 38.32% CIFAR-10 на тестах по 10000).",
            "Выбор резерва L05 не ставит библиотеки и не загружает датасеты; №15 → №16 → №19 пользователь запускает отдельно, ручные правки сохраняются и важнее, исходная лекция не меняется, рисунок различается. Это отдельный выбор L05, не варианты весов L06.",
            "Поддержаны три GitHub-файла: L05 №59 universal_approximation.mp4, L11 №100 cat.png (semantic_segmentation_1.png) и L15 №111 checkpoint.pth — в «Источниках файлов» доступны edunet/первоисточник или GitHub EPC-MSU/EduNet-content @61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db, только явное действие, без автоперехода; L09 GitHub-веса не предлагаются.",
            "focal_loss.py — вручную; MNIST подготавливается из storage/datasets/mnist/raw; для torchviz нужен системный Graphviz dot.",
            "Группа vision; torchaudio в неё не входит.",
        ],
        "network": "да: авторские live_assets (включая lc_*_weights.txt), MNIST raw и пакеты vision; резерв линейных весов L05 — офлайн",
        "cache": "storage/datasets/mnist/raw; course-reserve/examples/L05 (резерв)",
    },
    "L06": {
        "cells_focus": [8, 10, 12, 14, 19, 73, 221, 268, 313, 346],
        "risks": [
            "Первый пример (ячейки 8, 10, 12, 14) требует l06-start (base + CPU torch + torchvision). Ячейка 8 определяет FCNet и работает без весов; для №10, №12 и №14 доступны три явных варианта выбора весов (любой можно выбрать сразу, не дожидаясь таймаута и не скачивая оригинал):",
            "1) оригинал 2layer.pt — авторские веса с edunet через tools.live_assets L06 --fetch 2layer.pt или кнопку «Скачать авторские веса»; в дистрибутив и резерв не входит, загрузка может прерваться, оригинал не подменяется.",
            "2) проверенный резерв 2layer-mlstudio.pt + 2layer-mlstudio.json — собственные веса ML Studio (не авторские), офлайн из course-reserve/examples/L06; SHA-256 1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f, 791859 байт; измеренная точность 54.26% (5426 из 10000).",
            "3) собственное обучение — 2layer-trained-<12hex>.pt через «Обучить самостоятельно» (подтверждение, CPU, torch; CIFAR-10 из кэша или загрузка ~162 МиБ; результат в отдельный файл, затем «Использовать обученные»); веса и метрика отличаются от авторских и резерва.",
            "Активные ручные правки ячеек имеют приоритет: в изменённых ячейках имя весов не подставляется; «Восстановить» возвращает локальную версию. После выбора весов повторите №8 → №10 → №12 → №14; результаты и график отличаются.",
            "digit.png, cat.jpg, fox.jpg, someones_epi.nii.gz, data.zip — через live_assets; test.jpg — динамический URL, вручную.",
            "CIFAR-10 и YESNO через download=False не скачиваются; torchaudio не входит, аудио-ячейка не покрыта.",
        ],
        "network": "оригинал 2layer.pt и файлы live_assets — да (edunet); резерв 2layer-mlstudio.pt — офлайн из дистрибутива; обучение — CIFAR-10 из кэша или загрузка ~162 МиБ; пакеты l06-start/vision",
        "cache": "storage/live/L06/2layer.pt (оригинал); storage/live/L06/2layer-mlstudio.pt (копия резерва); storage/live/L06/2layer-trained-*.pt; storage/datasets/cifar10/raw (для обучения)",
    },
    "L07": {
        "cells_focus": [430],
        "risks": [
            "model_soup_log.zip — через live_assets; MNIST — локально из raw; CIFAR-10 только из подготовленных данных (download=False).",
            "Обучение может быть медленным; группа vision.",
        ],
        "network": "да: model_soup_log.zip, MNIST raw и пакеты vision",
        "cache": "storage/datasets/mnist/raw; storage/datasets/cifar10/raw",
    },
    "L08": {
        "cells_focus": [10, 12, 13],
        "risks": [
            "imagen.zip и imagenet_class_index.json — через live_assets/вручную.",
            "timm/torchvision pretrained=True могут скачивать веса при вызове — нужен локальный кэш.",
        ],
        "network": "да: файлы и предобученные веса",
        "cache": "кэш torch/timm",
    },
    "L09": {
        "cells_focus": [27, 68, 104, 267, 320, 369, 371, 385],
        "risks": [
            "airline-passengers.csv — из storage/datasets/airline/raw; GloVe, eng_sentences.txt, s2s.py, eng_rus_vocab.txt, encoder/decoder_weights — live_assets/вручную.",
            "NLTK-корпуса отключены от скачивания и ищутся в локальном nltk_data.",
            "Группа l09: torch, lightning, nltk, statsmodels, statsforecast и другие.",
        ],
        "network": "да: файлы, NLTK-данные и пакеты l09",
        "cache": "storage/datasets/airline/raw/airline-passengers.csv; nltk_data",
    },
    "L10": {
        "cells_focus": [19, 21, 44, 219, 385, 388, 403],
        "risks": [
            "bbc.zip — из storage/datasets/bbc/raw/bbc-fulltext.zip; s2s.py, eng_rus_vocab.txt, logs.zip, imagenet_class_index.json, capybara.jpg — live_assets/вручную.",
            "Hugging Face from_pretrained получает local_files_only=True: нужен локальный кэш моделей; load_dataset может обращаться к кэшу/сети.",
            "Группа l10; datasets==5.0.1 ставит fsspec 2026.6.0.",
        ],
        "network": "да: файлы, HF-кэш и пакеты l10",
        "cache": "storage/datasets/bbc/raw/bbc-fulltext.zip; кэш Hugging Face",
    },
    "L11": {
        "cells_focus": [11, 59, 100, 287, 369, 416, 453, 489, 513, 517],
        "risks": [
            "COCO-аннотации и 3 фото — из storage/datasets/coco11/raw; при отсутствии готовятся через live_assets.",
            "cat.png (semantic_segmentation_1.png) — явный выбор источника edunet/первоисточник или GitHub EPC-MSU/EduNet-content, без автоперехода; barcode.jpg, barcode_mask.png, sam_vit_h_4b8939.pth (~3 ГБ) и annotations_trainval2017.zip — live_assets/вручную.",
            "Предобученные HF/timm/YOLO веса могут требовать кэш/сеть; группа l11 (requests, pycocotools, ultralytics, segment-anything).",
        ],
        "network": "да: COCO, SAM, прочие файлы и веса",
        "cache": "storage/datasets/coco11/raw; кэш моделей",
    },
    "L12": {
        "cells_focus": [71, 110],
        "risks": [
            "small_face_dataset.zip — через live_assets; test.jpg (capybara_image.jpg, ячейка 110) — динамический URL, вручную.",
            "MNIST — из storage/datasets/mnist/raw; веса openai-clip/timm могут скачиваться или требуют кэш; группа vision.",
        ],
        "network": "да: файлы, MNIST raw, веса и пакеты vision",
        "cache": "storage/datasets/mnist/raw; кэш CLIP/timm",
    },
    "L13": {
        "cells_focus": [183, 185, 332],
        "risks": [
            "gan-vae-pretrained-pytorch — git clone/локально; ddpm_fmnist_28.zip — через live_assets.",
            "Fashion-MNIST — из storage/datasets/fashion/raw; CIFAR-10 через download=False; HF diffusers/transformers требуют локального кэша; torch.hub/git — только локально/вручную.",
            "Группа l13; diffusers[training] намеренно не включён.",
        ],
        "network": "да: ddpm zip, HF-кэш и пакеты l13",
        "cache": "storage/datasets/fashion/raw; кэш Hugging Face; локальный клон gan-vae",
    },
    "L14": {
        "cells_focus": [21, 56, 108, 162, 203],
        "risks": [
            "boston_dataset.csv заменён на локальную проверку require_prepared (готовится вручную); cat_and_dog1.jpg и imagenet_class_index.json — live_assets/вручную.",
            "fetch_20newsgroups работает с download_if_missing=False — нужен локальный кэш; HF-модель требует кэша.",
            "Веса ResNet18 и других моделей могут скачиваться; grad-cam тянет opencv-python-headless; группа l14.",
        ],
        "network": "да: файлы, кэш 20newsgroups/HF/ResNet и пакеты l14",
        "cache": "кэш 20newsgroups/HF/torch; storage/live/L14",
    },
    "L15": {
        "cells_focus": [20, 103, 107, 111, 149],
        "risks": [
            "mdp.py, rl_control_system.mp4 — live_assets/вручную; checkpoint.pth (№111) — явный выбор источника edunet/первоисточник или GitHub EPC-MSU/EduNet-content, без автоперехода; setup_colab.sh не запускается.",
            "Авторский checkpoint.pth (ячейка 111) нужен для 112/113; короткое обучение CEM пишет отдельный checkpoint-cem.pth.",
            "Нужны gymnasium[classic-control], moviepy==2.2.1, pillow==11.3.0 и системный ffmpeg для записи видео; группа l15.",
        ],
        "network": "да: файлы и пакеты l15",
        "cache": "storage/live/L15; системный ffmpeg",
    },
}

ANSCOMBE_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/anscombe.csv"
TITANIC_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
WINE_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
CUSTOMERS_URL = "https://www.kaggle.com/api/v1/datasets/download/abisheksudarshan/customer-segmentation"
AIRLINE_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
HEART_URL = (
    "https://raw.githubusercontent.com/Ankit152/Heart-Disease-Prediction/"
    "033656afbe508c7436b4a86e046e7115ffc9bae6/heart.csv"
)
CALIFORNIA_URL = "https://ndownloader.figshare.com/files/5976036"
COCO_ANNOTATIONS_URL = (
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_PHOTO_BASE = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
EDUNET_DATASETS = "https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/"
EDUNET_RAW = "https://raw.githubusercontent.com/EPC-MSU/EduNet-content/61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db"

EXTRA_RESOURCES = {
    "L02": [
        {"name": "student_scores.csv", "kind": "local", "cells": [36, 69],
         "local_path": "backend/student_scores.csv",
         "note": "Учебная таблица из backend/; копируется адаптером live_l02."},
        {"name": "interactive_visualization.py", "kind": "local", "cells": [71],
         "local_path": "backend/interactive_visualization.py",
         "note": "Локальная замена виджетов Colab; копируется адаптером live_l02."},
        {"name": "anscombe.csv", "kind": "data", "cells": [162], "url": ANSCOMBE_URL,
         "cache_path": "storage/datasets/anscombe/raw/anscombe.csv",
         "source": "tools/live_data.py",
         "note": "Загружается tools.live_data при наличии сети; в дистрибутив не входит."},
    ],
    "L03": [
        {"name": "heart.csv", "kind": "data", "cells": [127, 157], "url": HEART_URL,
         "cache_path": "storage/datasets/heart/raw/heart.csv",
         "source": "tools/download_live_l03.py",
         "note": "Копируется адаптером live_l03 из storage/datasets/heart/raw."},
        {"name": "california_housing", "kind": "data", "cells": [203, 256, 310, 416],
         "url": CALIFORNIA_URL, "cache_path": "storage/datasets/california_housing/raw/cal_housing_py3.pkz",
         "source": "tools/download_live_l03.py (sklearn ARCHIVE)",
         "note": "fetch_california_housing(..., download_if_missing=False) читает локальный кэш."},
    ],
    "L04": [
        {"name": "titanic.csv", "kind": "data", "cells": [78, 299], "url": TITANIC_URL,
         "cache_path": "storage/datasets/titanic/raw/titanic.csv",
         "source": "tools/download_l04.py; backend/live_course.py"},
        {"name": "customer_segmentation.csv", "kind": "data", "cells": [237, 263], "url": CUSTOMERS_URL,
         "cache_path": "storage/datasets/customers/raw/customers.zip",
         "source": "tools/download_l04.py; backend/live_course.py"},
        {"name": "wine_quality_data.csv", "kind": "data", "cells": [194], "url": WINE_URL,
         "cache_path": "storage/datasets/wine_quality/raw/wine_quality.zip",
         "distribution_path": "course-reserve/examples/L04/wine_quality.zip",
         "source": "tools/download_l04.py; backend/live_course.py"},
        {"name": "random_features.csv", "kind": "data", "cells": [303],
         "url": EDUNET_DATASETS + "random_features.csv",
         "cache_path": "storage/datasets/random_features/raw/random_features.csv",
         "source": "tools/download_l04.py; backend/live_course.py"},
        {"name": "scRNAseq_CITEseq.txt", "kind": "data", "cells": [423, 510],
         "url": EDUNET_DATASETS + "scRNAseq_CITEseq.txt",
         "cache_path": "storage/datasets/citeseq/raw/scRNAseq_CITEseq.txt",
         "source": "tools/download_l04.py; backend/live_course.py"},
        {"name": "rnaseq_data.tab.txt", "kind": "data", "cells": [459],
         "url": EDUNET_DATASETS + "rnaseq_data.tab.txt",
         "cache_path": "storage/datasets/rnaseq/raw/rnaseq_data.tab.txt",
         "source": "tools/download_l04.py; backend/live_course.py",
         "note": "Большой файл (~310 МБ), в дистрибутив не входит."},
    ],
    "L09": [
        {"name": "airline-passengers.csv", "kind": "data", "cells": [27, 68, 104],
         "url": AIRLINE_URL,
         "cache_path": "storage/datasets/airline/raw/airline-passengers.csv",
         "source": "backend/live_course.py",
         "note": "Копируется адаптером live_course из storage/datasets/airline/raw."},
    ],
    "L11": [
        {"name": "instances_val2017.json", "kind": "data", "cells": [11, 59, 416],
         "url": COCO_ANNOTATIONS_URL,
         "cache_path": "storage/datasets/coco11/raw/instances_val2017.json",
         "source": "backend/live_course.py",
         "note": "Готовится из проверенной копии storage/datasets/coco11/raw."},
        {"name": "000000060855.jpg", "kind": "data", "cells": [],
         "url": COCO_PHOTO_BASE + "000000060855.jpg",
         "cache_path": "storage/datasets/coco11/raw/000000060855.jpg",
         "source": "backend/live_course.py",
         "note": "Изображение COCO val2017 из локальной копии storage/datasets/coco11/raw."},
        {"name": "000000435206.jpg", "kind": "data", "cells": [],
         "url": COCO_PHOTO_BASE + "000000435206.jpg",
         "cache_path": "storage/datasets/coco11/raw/000000435206.jpg",
         "source": "backend/live_course.py",
         "note": "Изображение COCO val2017 из локальной копии storage/datasets/coco11/raw."},
    ],
    "L14": [
        {"name": "boston_dataset.csv", "kind": "data", "cells": [21, 56, 162],
         "url": EDUNET_DATASETS + "boston_dataset.csv",
         "source": "backend/live_course.py (REQUIRED_URLS)",
         "note": "Адаптер требует подготовленный boston_dataset.csv в рабочем каталоге."},
    ],
}

FIXED_SOURCES = [
    {"lectures": ["L05", "L07", "L12"], "name": "MNIST train-images-idx3-ubyte.gz",
     "kind": "dataset", "url": "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz"},
    {"lectures": ["L05", "L07", "L12"], "name": "MNIST train-labels-idx1-ubyte.gz",
     "kind": "dataset", "url": "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz"},
    {"lectures": ["L05", "L07", "L12"], "name": "MNIST t10k-images-idx3-ubyte.gz",
     "kind": "dataset", "url": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz"},
    {"lectures": ["L05", "L07", "L12"], "name": "MNIST t10k-labels-idx1-ubyte.gz",
     "kind": "dataset", "url": "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz"},
    {"lectures": ["L07", "L13"], "name": "Fashion-MNIST train-images-idx3-ubyte.gz",
     "kind": "dataset", "url": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz"},
    {"lectures": ["L07", "L13"], "name": "Fashion-MNIST train-labels-idx1-ubyte.gz",
     "kind": "dataset", "url": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz"},
    {"lectures": ["L07", "L13"], "name": "Fashion-MNIST t10k-images-idx3-ubyte.gz",
     "kind": "dataset", "url": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz"},
    {"lectures": ["L07", "L13"], "name": "Fashion-MNIST t10k-labels-idx1-ubyte.gz",
     "kind": "dataset", "url": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz"},
    {"lectures": ["L06", "L07", "L08", "L10", "L13"], "name": "CIFAR-10 binary archive",
     "kind": "dataset", "url": "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"},
    {"lectures": ["L11", "L14"], "name": "COCO annotations_trainval2017.zip",
     "kind": "dataset", "url": "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"},
    {"lectures": ["L11", "L14"], "name": "COCO val2017 000000448263.jpg",
     "kind": "dataset", "url": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000448263.jpg"},
    {"lectures": ["L11", "L14"], "name": "COCO val2017 000000060855.jpg",
     "kind": "dataset", "url": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000060855.jpg"},
    {"lectures": ["L11", "L14"], "name": "COCO val2017 000000435206.jpg",
     "kind": "dataset", "url": "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000435206.jpg"},
    {"lectures": ["L14"], "name": "ResNet-18 ImageNet weights",
     "kind": "weights", "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth"},
    {"lectures": ["L11"], "name": "Mask R-CNN COCO weights",
     "kind": "weights", "url": "https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"},
    {"lectures": ["L02"], "name": "learning_rate_optimal_value.png (источник резерва)",
     "kind": "illustration", "url": EDUNET_RAW + "/L02/out/learning_rate_optimal_value.png",
     "distribution_path": "course-reserve/examples/L02/learning_rate_optimal_value.png"},
    {"lectures": ["L06"], "name": "lenet_architecture.png (источник резерва)",
     "kind": "illustration", "url": EDUNET_RAW + "/L06/out/lenet_architecture.png",
     "distribution_path": "course-reserve/examples/L06/lenet_architecture.png"},
    {"lectures": ["L11"], "name": "semantic_mask2.png (источник резерва)",
     "kind": "illustration", "url": EDUNET_RAW + "/L11/out/semantic_mask2.png",
     "distribution_path": "course-reserve/examples/L11/semantic_mask2.png"},
]


class UrlError(ValueError):
    """URL не входит в разрешённый HTTPS-белый список."""


class BlockedRedirect(Exception):
    """Редирект отклонён политикой проверки."""


def validate_public_url(url: object) -> str:
    """Пропустить только HTTPS на известный публичный хост без учётных данных."""
    if not isinstance(url, str) or not url or not url.isascii():
        raise UrlError("недопустимый URL")
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise UrlError("URL содержит пробелы или управляющие символы")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError as exc:
        raise UrlError(f"некорректный порт: {url}") from exc
    if parts.scheme != "https":
        raise UrlError("разрешён только HTTPS")
    if parts.username is not None or parts.password is not None:
        raise UrlError("учётные данные в URL запрещены")
    if port not in (None, 443):
        raise UrlError("разрешён только стандартный HTTPS-порт 443")
    host = (parts.hostname or "").lower()
    if not host or host == "localhost" or host.endswith(".localhost"):
        raise UrlError("localhost запрещён")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise UrlError("приватные и служебные IP-адреса запрещены")
        raise UrlError("IP-адреса не входят в белый список хостов")
    if host not in ALLOWED_HOSTS:
        raise UrlError(f"хост вне белого списка: {host}")
    if parts.fragment:
        raise UrlError("фрагмент в URL не допускается")
    return url


def validate_redirect(source_url: str, target_url: str) -> str:
    """Разрешить только HTTPS-редирект на тот же белый хост."""
    target = urljoin(source_url, target_url)
    validate_public_url(target)
    if (urlsplit(target).hostname or "").lower() != (urlsplit(source_url).hostname or "").lower():
        raise UrlError("редирект на другой хост запрещён")
    return target


class SafeRedirectHandler(request.HTTPRedirectHandler):
    max_redirections = 3
    max_repeats = 1

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            target = validate_redirect(req.full_url, newurl)
        except UrlError as exc:
            raise BlockedRedirect(str(exc)) from exc
        return super().redirect_request(req, fp, code, msg, headers, target)


def _default_opener():
    context = ssl.create_default_context()
    return request.build_opener(
        request.HTTPSHandler(context=context),
        SafeRedirectHandler(),
    )


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return True
    if isinstance(exc, error.URLError) and isinstance(exc.reason, (socket.timeout, TimeoutError)):
        return True
    return False


def _head_request(opener, url: str, timeout: float):
    req = request.Request(url, method="HEAD", headers={
        "User-Agent": USER_AGENT, "Accept": "*/*",
    })
    try:
        with opener.open(req, timeout=timeout) as response:
            code = getattr(response, "status", None) or response.getcode()
            return int(code), None
    except error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
        return code, None
    except BlockedRedirect as exc:
        return None, ("blocked_redirect", str(exc))
    except Exception as exc:  # noqa: BLE001 - классифицируем транспортные ошибки
        if _is_timeout(exc):
            return None, ("timeout", "тайм-аут HEAD-запроса")
        if isinstance(exc, ssl.SSLError):
            return None, ("tls_error", str(exc))
        if isinstance(exc, error.URLError):
            if isinstance(exc.reason, ssl.SSLError):
                return None, ("tls_error", str(exc.reason))
            return None, ("network_error", str(exc.reason))
        return None, ("network_error", f"{type(exc).__name__}: {exc}")


def _bounded_get(opener, url: str, timeout: float) -> dict:
    req = request.Request(url, method="GET", headers={
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Range": f"bytes=0-{MAX_RANGE_BYTES - 1}",
    })
    try:
        with opener.open(req, timeout=timeout) as response:
            code = int(getattr(response, "status", None) or response.getcode())
            if code not in (200, 206):
                return {"status": "http_error", "method": "GET", "http_status": code,
                        "bytes_read": 0, "detail": f"HTTP {code}"}
            data = response.read(MAX_RANGE_BYTES)
            if not isinstance(data, (bytes, bytearray)):
                return {"status": "error", "method": "GET", "http_status": code,
                        "bytes_read": 0, "detail": "ответ не является двоичными данными"}
            size = len(data)
            result = {"status": "ok", "method": "GET", "http_status": code, "bytes_read": size}
            if code == 200:
                result["detail"] = "сервер не применил Range; прочитано не более 1024 байт"
            return result
    except error.HTTPError as exc:
        code = int(exc.code)
        exc.close()
        if code in (404, 410):
            return {"status": "not_found", "method": "GET", "http_status": code,
                    "bytes_read": 0, "detail": f"HTTP {code}"}
        return {"status": "http_error", "method": "GET", "http_status": code,
                "bytes_read": 0, "detail": f"HTTP {code}"}
    except BlockedRedirect as exc:
        return {"status": "blocked_redirect", "method": "GET", "bytes_read": 0, "detail": str(exc)}
    except Exception as exc:  # noqa: BLE001
        if _is_timeout(exc):
            return {"status": "timeout", "method": "GET", "bytes_read": 0, "detail": "тайм-аут GET-запроса"}
        if isinstance(exc, ssl.SSLError) or (
                isinstance(exc, error.URLError) and isinstance(exc.reason, ssl.SSLError)):
            return {"status": "tls_error", "method": "GET", "bytes_read": 0, "detail": str(exc)}
        if isinstance(exc, error.URLError):
            return {"status": "network_error", "method": "GET", "bytes_read": 0, "detail": str(exc.reason)}
        return {"status": "network_error", "method": "GET", "bytes_read": 0,
                "detail": f"{type(exc).__name__}: {exc}"}


def probe_url(url: str, timeout: float = DEFAULT_TIMEOUT, *, opener=None) -> dict:
    """Проверить URL методом HEAD; при 403/405/406/501 — bounded GET Range <= 1 КБ."""
    try:
        validate_public_url(url)
    except UrlError as exc:
        return {"status": "rejected", "detail": str(exc), "bytes_read": 0}
    if timeout <= 0:
        return {"status": "error", "detail": "тайм-аут должен быть положительным", "bytes_read": 0}
    active = opener or _default_opener()
    code, failure = _head_request(active, url, timeout)
    if failure is not None:
        status, detail = failure
        return {"status": status, "method": "HEAD", "bytes_read": 0, "detail": detail}
    if 200 <= code < 300:
        return {"status": "ok", "method": "HEAD", "http_status": code, "bytes_read": 0}
    if code in (404, 410):
        if url == CUSTOMERS_URL:
            # Известный случай: Kaggle отвечает 404 на HEAD, но GET с Range отдаёт
            # редирект на storage; strict-политика не расширяется, редирект будет blocked_redirect.
            return _bounded_get(active, url, timeout)
        return {"status": "not_found", "method": "HEAD", "http_status": code,
                "bytes_read": 0, "detail": f"HTTP {code}"}
    if code in (403, 405, 406, 501):
        return _bounded_get(active, url, timeout)
    return {"status": "http_error", "method": "HEAD", "http_status": code,
            "bytes_read": 0, "detail": f"HTTP {code}"}


def run_online(targets: list[dict], *, timeout: float = DEFAULT_TIMEOUT,
               host_fail_limit: int = DEFAULT_HOST_FAIL_LIMIT,
               probe=None) -> tuple[list[dict], dict]:
    """Проверить цели с кэшем URL и предохранителем на неответивший хост."""
    if probe is None:
        probe = probe_url
    if host_fail_limit < 1:
        raise ValueError("host_fail_limit должен быть >= 1")
    url_cache: dict[str, dict] = {}
    hosts: dict[str, dict] = {}
    results: list[dict] = []
    measured_requests = 0
    unique_urls = set()

    def host_state(url: str) -> dict:
        host = (urlsplit(url).hostname or "").lower()
        return hosts.setdefault(host, {
            "attempts": 0, "by_status": {}, "consecutive_failures": 0,
            "circuit_open": False,
        })

    for target in targets:
        item = dict(target)
        url = item.get("url")
        try:
            validate_public_url(url)
        except UrlError as exc:
            item.update(online_status="rejected", online_checked=False,
                        online_detail=str(exc), online_bytes_read=0)
            results.append(item)
            continue
        unique_urls.add(url)
        if url in url_cache:
            item.update(url_cache[url])
            item["online_cached"] = True
            results.append(item)
            continue
        state = host_state(url)
        if state["circuit_open"]:
            record = {
                "online_status": "unverified_host",
                "online_checked": False,
                "online_detail": HOST_UNVERIFIED_DETAIL,
                "online_reason": "host_unresponsive",
                "online_bytes_read": 0,
                "online_cached": False,
            }
            url_cache[url] = record
            item.update(record)
            results.append(item)
            continue
        measured_requests += 1
        state["attempts"] += 1
        try:
            probed = probe(url, timeout=timeout)
            if not isinstance(probed, dict):
                probed = {"status": "error", "detail": "некорректный ответ проверки"}
        except Exception as exc:  # noqa: BLE001
            probed = {"status": "network_error", "detail": f"{type(exc).__name__}: {exc}"}
        status = str(probed.get("status") or "error")
        record = {
            "online_status": status,
            "online_checked": status != "rejected",
            "online_cached": False,
        }
        for key in ("http_status", "method", "bytes_read", "detail", "reason"):
            if probed.get(key) is not None:
                record[f"online_{key}"] = probed[key]
        record.setdefault("online_bytes_read", 0)
        state["by_status"][status] = state["by_status"].get(status, 0) + 1
        if status in ("timeout", "network_error"):
            state["consecutive_failures"] += 1
            if state["consecutive_failures"] >= host_fail_limit:
                state["circuit_open"] = True
        else:
            state["consecutive_failures"] = 0
        url_cache[url] = record
        item.update(record)
        results.append(item)

    by_status: dict[str, int] = {}
    for item in results:
        status = item["online_status"]
        by_status[status] = by_status.get(status, 0) + 1
    host_summary = {
        host: {
            "attempts": state["attempts"],
            "by_status": state["by_status"],
            "circuit_open": state["circuit_open"],
        }
        for host, state in sorted(hosts.items())
    }
    summary = {
        "mode": "online",
        "targets_total": len(targets),
        "unique_urls": len(unique_urls),
        "measured_requests": measured_requests,
        "entries_checked": sum(bool(item.get("online_checked")) for item in results),
        "entries_cached": sum(bool(item.get("online_cached")) for item in results),
        "entries_unverified_host": sum(
            item["online_status"] == "unverified_host" for item in results
        ),
        "by_status": dict(sorted(by_status.items())),
        "hosts": host_summary,
        "not_responded_hosts": sorted(
            host for host, state in hosts.items() if state["circuit_open"]
        ),
        "note": (
            f"{HOST_UNVERIFIED_DETAIL}; статус не означает отсутствие файла."
        ),
    }
    return results, summary


def _read_packages(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    packages = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-", ".")):
            continue
        packages.append(line)
    return packages


def _requirements_info(root: Path, groups: list[str], extra_files: list[str]) -> dict:
    files: list[str] = []
    for group in groups:
        name = GROUP_REQUIREMENTS.get(group)
        if name and name not in files:
            files.append(name)
    for name in extra_files:
        if name.startswith("requirements-") and name not in files:
            files.append(name)
    packages: dict[str, list[str]] = {}
    for name in files:
        packages[name] = _read_packages(root / name)
    return {"groups": list(groups), "files": files, "packages": packages}


def _file_state(root: Path, relative: str) -> str:
    try:
        path = root / relative
        if path.is_file():
            return "present"
    except OSError:
        pass
    return "missing"


L06_RESERVE_DIR = "course-reserve/examples/L06"
L06_RESERVE_PT = "2layer-mlstudio.pt"
L06_RESERVE_JSON = "2layer-mlstudio.json"
L06_RESERVE_SHA256 = "1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f"
L06_RESERVE_BYTES = 791859
L06_RESERVE_JSON_LF_SHA256 = "68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93"
L06_RESERVE_JSON_LF_BYTES = 3886
L06_RESERVE_JSON_CRLF_SHA256 = "27f49453d778b307bb241f091c854dc87ea2f46f722f2f5ca50fd63d817275a9"
L06_RESERVE_JSON_CRLF_BYTES = 4060
L06_RESERVE_ACCURACY = 0.5426
L06_RESERVE_CORRECT = 5426
L06_RESERVE_TOTAL = 10000
L06_TRAINED_RE = re.compile(r"^2layer-trained-[0-9a-f]{12}\.pt$")

L05_RESERVE_DIR = "course-reserve/examples/L05"
L05_TEMPLATE_SPECS = {
    "mnist": {
        "file": "mlstudio_alt_l05_mnist_linear_weights.txt",
        "lf": (94589, "869be824c4141088df0f47379b157ac4e246267e2238cb82dd970abd9431248f"),
        "crlf": (95374, "39085bf3039fbc9ea8ed6bebf05c25e64df90ead3456f75cf4354a026e65d603"),
    },
    "cifar10": {
        "file": "mlstudio_alt_l05_cifar10_linear_weights.txt",
        "lf": (421766, "3c0d2c6909144548669acfa9a875453d51ff1c6b9c98cf847db79a64c4c025cd"),
        "crlf": (424839, "ee687b0e5bab82149977930649788ee8c66ef1eb3c0ed87ce9c97f42423a124d"),
    },
}


def _safe_regular_path(root: Path, parts: tuple[str, ...]):
    current = root
    try:
        for index, part in enumerate(parts):
            current = current / part
            st = os.lstat(current)
            attrs = getattr(st, "st_file_attributes", 0)
            if stat.S_ISLNK(st.st_mode) or (
                    attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                return None, None
            if index < len(parts) - 1:
                if not stat.S_ISDIR(st.st_mode):
                    return None, None
            elif not stat.S_ISREG(st.st_mode):
                return None, None
        return current, None
    except OSError as exc:
        return None, exc


def _read_regular(root: Path, parts: tuple[str, ...]):
    path, _ = _safe_regular_path(root, parts)
    if path is None:
        return False, None
    try:
        return True, path.read_bytes()
    except OSError:
        return True, None


def _l05_templates_info(root: Path) -> dict:
    """Диагностика обоих собственных текстовых файлов резерва L05 (не авторские, не L06)."""
    files = {}
    for key, spec in L05_TEMPLATE_SPECS.items():
        rel = f"{L05_RESERVE_DIR}/{spec['file']}"
        exists, data = _read_regular(root, tuple(rel.split("/")))
        item = {
            "path": rel,
            "present": bool(exists),
            "verified": False,
            "status": "missing" if not exists else "invalid",
            "bytes": None,
            "sha256": None,
            "line_endings": None,
            "author_file": False,
            "expected": {
                variant: {"bytes": spec[variant][0], "sha256": spec[variant][1]}
                for variant in ("lf", "crlf")
            },
        }
        if data is not None:
            digest = hashlib.sha256(data).hexdigest()
            item["bytes"] = len(data)
            item["sha256"] = digest
            for variant in ("lf", "crlf"):
                size, expected_sha = spec[variant]
                if len(data) == size and digest == expected_sha:
                    item.update(verified=True, status="verified", line_endings=variant)
                    break
            if not item["verified"]:
                item["error"] = "размер/SHA-256 не совпадает ни с LF, ни с CRLF из course-reserve/examples/L05/README.md"
        elif exists:
            item["error"] = "файл не читается"
        files[key] = item
    any_present = any(item["present"] for item in files.values())
    both = all(item["verified"] for item in files.values())
    result = {
        "status": "verified" if both else ("invalid" if any_present else "missing"),
        "verified": both,
        "files": files,
        "not_author_files": True,
        "manifest_included": False,
        "links_followed": False,
        "note": (
            "Оба собственных резервных .txt L05 проверяются по размеру и SHA-256 "
            "(LF/CRLF из course-reserve/examples/L05/README.md), без перехода по ссылкам; это не авторские "
            "lc_*_weights.txt и не варианты L06; manifest.json (6 материалов) не изменяется."
        ),
    }
    if not both:
        result["error"] = "; ".join(
            f"{key}: {item.get('error') or item['status']}"
            for key, item in files.items() if not item["verified"]
        )
    return result


def _l06_reserve_info(root: Path) -> dict:
    """Проверить наличие, SHA-256 и метрику резерва L06 (LF и CRLF JSON допустимы)."""
    pt_parts = tuple(f"{L06_RESERVE_DIR}/{L06_RESERVE_PT}".split("/"))
    json_parts = tuple(f"{L06_RESERVE_DIR}/{L06_RESERVE_JSON}".split("/"))
    pt_rel = f"{L06_RESERVE_DIR}/{L06_RESERVE_PT}"
    json_rel = f"{L06_RESERVE_DIR}/{L06_RESERVE_JSON}"
    pt_exists, pt_data = _read_regular(root, pt_parts)
    json_exists, json_data = _read_regular(root, json_parts)
    info = {
        "name": L06_RESERVE_PT,
        "metadata": L06_RESERVE_JSON,
        "path": pt_rel,
        "metadata_path": json_rel,
        "present": pt_exists,
        "metadata_present": json_exists,
        "verified": False,
        "status": "missing" if not pt_exists and not json_exists else "invalid",
        "sha256": None,
        "bytes": None,
        "metadata_sha256": None,
        "metadata_bytes": None,
        "metadata_line_endings": None,
        "accuracy": None,
        "accuracy_percent": None,
        "accuracy_display": None,
        "correct": None,
        "total": None,
        "expected": {
            "sha256": L06_RESERVE_SHA256,
            "bytes": L06_RESERVE_BYTES,
            "metadata_lf": {
                "sha256": L06_RESERVE_JSON_LF_SHA256,
                "bytes": L06_RESERVE_JSON_LF_BYTES,
            },
            "metadata_crlf": {
                "sha256": L06_RESERVE_JSON_CRLF_SHA256,
                "bytes": L06_RESERVE_JSON_CRLF_BYTES,
            },
            "accuracy": L06_RESERVE_ACCURACY,
            "accuracy_percent": 54.26,
            "correct": L06_RESERVE_CORRECT,
            "total": L06_RESERVE_TOTAL,
        },
        "origin": "собственные веса ML Studio (не авторский 2layer.pt)",
        "not_author_weights": True,
        "error": None,
    }
    if pt_data is not None:
        info["bytes"] = len(pt_data)
        info["sha256"] = hashlib.sha256(pt_data).hexdigest()
    if json_data is not None:
        info["metadata_bytes"] = len(json_data)
        info["metadata_sha256"] = hashlib.sha256(json_data).hexdigest()
        normalized = json_data.replace(b"\r\n", b"\n")
        lf_ok = (len(json_data) == L06_RESERVE_JSON_LF_BYTES
                 and info["metadata_sha256"] == L06_RESERVE_JSON_LF_SHA256)
        crlf_ok = (len(json_data) == L06_RESERVE_JSON_CRLF_BYTES
                   and info["metadata_sha256"] == L06_RESERVE_JSON_CRLF_SHA256
                   and hashlib.sha256(normalized).hexdigest() == L06_RESERVE_JSON_LF_SHA256)
        if lf_ok:
            info["metadata_line_endings"] = "lf"
        elif crlf_ok:
            info["metadata_line_endings"] = "crlf"
    if not pt_exists and not json_exists:
        return info
    errors = []
    if not pt_exists or pt_data is None:
        errors.append("отсутствует или не читается 2layer-mlstudio.pt")
    if not json_exists or json_data is None:
        errors.append("отсутствует или не читается 2layer-mlstudio.json")
    if pt_data is not None:
        if len(pt_data) != L06_RESERVE_BYTES:
            errors.append(f"размер весов {len(pt_data)} != {L06_RESERVE_BYTES}")
        if info["sha256"] != L06_RESERVE_SHA256:
            errors.append("SHA-256 весов не совпадает с проверенным резервом")
    if json_data is not None and info["metadata_line_endings"] is None:
        errors.append("SHA-256/размер 2layer-mlstudio.json не совпадает ни с LF (git), ни с CRLF (Windows)")
    if json_data is not None:
        try:
            meta = json.loads(json_data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"2layer-mlstudio.json не является корректным JSON: {exc}")
            meta = None
        if not isinstance(meta, dict):
            errors.append("2layer-mlstudio.json должен быть JSON-объектом")
            meta = None
        if meta is not None:
            if str(meta.get("sha256", "")).lower() != L06_RESERVE_SHA256:
                errors.append("sha256 в JSON не совпадает с проверенным SHA-256 весов")
            accuracy = meta.get("test_accuracy")
            correct = meta.get("correct")
            total = meta.get("total")
            if isinstance(accuracy, bool) or not isinstance(accuracy, (int, float)):
                errors.append("test_accuracy в JSON не является числом")
            elif abs(float(accuracy) - L06_RESERVE_ACCURACY) > 1e-12:
                errors.append("test_accuracy в JSON не равна 0.5426")
            if isinstance(correct, bool) or not isinstance(correct, int) or correct != L06_RESERVE_CORRECT:
                errors.append("correct в JSON не равен 5426")
            if isinstance(total, bool) or not isinstance(total, int) or total != L06_RESERVE_TOTAL:
                errors.append("total в JSON не равен 10000")
            if (not isinstance(accuracy, bool) and isinstance(accuracy, (int, float))
                    and isinstance(correct, int) and not isinstance(correct, bool)
                    and isinstance(total, int) and not isinstance(total, bool) and total):
                if abs(float(correct) / total - float(accuracy)) > 1e-12:
                    errors.append("correct/total не согласуется с test_accuracy")
            for key in ("bytes", "size"):
                if key in meta and meta[key] != L06_RESERVE_BYTES:
                    errors.append(f"{key} в JSON не совпадает с размером весов")
    if errors:
        info["error"] = "; ".join(errors)
        return info
    info["verified"] = True
    info["status"] = "verified"
    info["accuracy"] = L06_RESERVE_ACCURACY
    info["accuracy_percent"] = 54.26
    info["accuracy_display"] = "54.26% (54,26%; 5426/10000)"
    info["correct"] = L06_RESERVE_CORRECT
    info["total"] = L06_RESERVE_TOTAL
    return info


_L06_reserve_info = _l06_reserve_info


def _l06_trained_state(root: Path) -> dict:
    names: list[str] = []
    directory = root / "storage" / "live" / "L06"
    try:
        if directory.is_dir() and not directory.is_symlink():
            names = sorted(
                entry.name for entry in os.scandir(directory)
                if entry.is_file() and L06_TRAINED_RE.fullmatch(entry.name)
            )
    except OSError:
        names = []
    return {
        "available": bool(names),
        "files": names,
        "pattern": "2layer-trained-<12hex>.pt",
        "directory": "storage/live/L06",
    }


def _distribution(root: Path) -> dict:
    bundled_rel = "course-reserve/notebooks/msu-ai-course-bundled.zip"
    bundled_path = root / bundled_rel
    bundled = {
        "path": bundled_rel,
        "present": bundled_path.is_file(),
        "bytes": bundled_path.stat().st_size if bundled_path.is_file() else 0,
    }
    reserve_rel = "course-reserve/examples/manifest.json"
    reserve_manifest = root / reserve_rel
    reserved: list[dict] = []
    if reserve_manifest.is_file():
        try:
            data = json.loads(reserve_manifest.read_text(encoding="utf-8"))
            for entry in data.get("files", []):
                if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                    continue
                path = root / entry["path"]
                reserved.append({
                    "name": entry.get("name"),
                    "lecture": entry.get("lecture"),
                    "path": entry["path"],
                    "present": path.is_file(),
                    "license": entry.get("license"),
                })
        except (OSError, ValueError, TypeError):
            pass
    backend = []
    for name in ("student_scores.csv", "interactive_visualization.py"):
        rel = f"backend/{name}"
        backend.append({"name": name, "path": rel, "present": (root / rel).is_file()})
    return {
        "bundled_notebooks": bundled,
        "reserve_examples": reserved,
        "backend_local": backend,
    }


def _lecture_distribution_assets(lecture: str, distribution: dict) -> list[dict]:
    assets = []
    for entry in distribution["reserve_examples"]:
        if entry.get("lecture") == lecture:
            assets.append(entry)
    if lecture == "L02":
        for entry in distribution["backend_local"]:
            assets.append(entry)
    return assets


def _extra_resource(root: Path, lecture: str, spec: dict, distribution: dict) -> dict:
    name = spec["name"]
    row = {
        "lecture": lecture, "name": name, "kind": spec.get("kind", "data"),
        "cells": list(spec.get("cells", [])), "url": spec.get("url"),
        "source": spec.get("source"),
    }
    if spec.get("note"):
        row["note"] = spec["note"]
    if spec.get("local_path"):
        row["path"] = spec["local_path"]
        row["status"] = _file_state(root, spec["local_path"])
    elif spec.get("cache_path"):
        row["cache_path"] = spec["cache_path"]
        cache_state = _file_state(root, spec["cache_path"])
        dist_path = spec.get("distribution_path")
        dist_state = _file_state(root, dist_path) if dist_path else "missing"
        if dist_path:
            row["distribution_path"] = dist_path
        if cache_state == "present":
            row["status"] = "present"
        elif dist_state == "present":
            row["status"] = "reserve"
        else:
            row["status"] = "missing"
    else:
        row["status"] = "missing"
    if spec.get("distribution_path"):
        matches = [e for e in distribution["reserve_examples"]
                   if e.get("path") == spec["distribution_path"]]
        row["distribution_present"] = bool(matches and matches[0].get("present"))
    return row


def collect_offline(root: Path | str | None = None, lectures: list[str] | None = None) -> dict:
    """Собрать только офлайн-инвентаризацию; не пишет файлы и не ходит в сеть."""
    root = Path(ROOT if root is None else root)
    selected = [lecture for lecture in (lectures or LECTURES) if lecture in LECTURES]
    distribution = _distribution(root)
    distribution["l05_templates"] = _l05_templates_info(root)
    distribution["l06_reserve"] = _l06_reserve_info(root)
    lecture_rows = []
    for lecture in selected:
        meta = LECTURE_META[lecture]
        groups = list(LECTURE_GROUPS[lecture])
        req = _requirements_info(root, groups, meta.get("extra", []))
        resources: list[dict] = []
        if lecture in live_assets.CATALOG:
            try:
                rows = live_assets.inventory(lecture, root=root)
            except Exception as exc:  # noqa: BLE001 - отчёт не должен падать целиком
                rows = []
                inventory_error = f"{type(exc).__name__}: {exc}"
            else:
                inventory_error = None
            for row in rows:
                item = {
                    "lecture": row["lecture"], "name": row["name"],
                    "kind": row.get("kind", "data"), "cells": list(row.get("cells", [])),
                    "url": row.get("url"), "destination": row.get("destination"),
                    "status": row.get("status"),
                }
                for key in ("manual", "hint", "bytes", "sha256", "reuse", "error"):
                    if row.get(key) not in (None, ""):
                        item[key] = row[key]
                resources.append(item)
            if inventory_error:
                resources.append({"lecture": lecture, "name": "inventory", "kind": "meta",
                                  "cells": [], "url": None, "status": "error",
                                  "error": inventory_error})
        for spec in EXTRA_RESOURCES.get(lecture, []):
            resources.append(_extra_resource(root, lecture, spec, distribution))
        for res in resources:
            res["online_status"] = "not_checked"
            res["online_checked"] = False
        lecture_rows.append({
            "lecture": lecture,
            "adapter": "backend.live_l02" if lecture == "L02" else
                       "backend.live_l03" if lecture == "L03" else
                       "backend.live_course" if lecture != "L01" else "backend.live",
            "groups": groups,
            "requirements": req,
            "cells_focus": list(meta.get("cells_focus", [])),
            "network": meta["network"],
            "cache": meta["cache"],
            "risks": list(meta["risks"]),
            "distribution_assets": _lecture_distribution_assets(lecture, distribution),
            "resources": resources,
        })
    return {
        "schema": "mlstudio.audit-live-resources.v1",
        "root": str(root.name),
        "mode": "offline",
        "lectures": lecture_rows,
        "distribution": distribution,
        "fixed_sources": [dict(spec, online_status="not_checked", online_checked=False)
                          for spec in FIXED_SOURCES],
    }


def build_online_targets(offline: dict) -> list[dict]:
    """Сформировать белый список целей только из известных ресурсов и FIXED_SOURCES."""
    targets: list[dict] = []
    selected: set[str] = set()
    for lecture in offline["lectures"]:
        selected.add(lecture["lecture"])
        for res in lecture["resources"]:
            url = res.get("url")
            if not url:
                continue
            targets.append({
                "ref": "resource", "lecture": lecture["lecture"],
                "name": res["name"], "url": url, "kind": res.get("kind"),
            })
    for index, spec in enumerate(FIXED_SOURCES):
        if not (set(spec["lectures"]) & selected):
            continue
        targets.append({
            "ref": "fixed", "index": index, "lectures": list(spec["lectures"]),
            "name": spec["name"], "url": spec["url"], "kind": spec.get("kind"),
        })
    return targets


def _merge_online(offline: dict, results: list[dict]) -> None:
    by_resource: dict[tuple[str, str, str], dict] = {}
    fixed_by_index: dict[int, dict] = {}
    for result in results:
        if result.get("ref") == "resource":
            key = (result["lecture"], result["name"], result["url"])
            by_resource[key] = result
        elif result.get("ref") == "fixed" and isinstance(result.get("index"), int):
            fixed_by_index[result["index"]] = result
    for lecture in offline["lectures"]:
        for res in lecture["resources"]:
            if res.get("url"):
                found = by_resource.get((lecture["lecture"], res["name"], res["url"]))
                if found:
                    for key, value in found.items():
                        if key.startswith("online_"):
                            res[key] = value
    merged_fixed = []
    for index, spec in enumerate(FIXED_SOURCES):
        item = dict(spec, online_status="not_checked", online_checked=False)
        found = fixed_by_index.get(index)
        if found:
            for key, value in found.items():
                if key.startswith("online_"):
                    item[key] = value
        merged_fixed.append(item)
    offline["fixed_sources"] = merged_fixed


def _summary(offline: dict, online_summary: dict | None) -> dict:
    lecture_summaries = []
    offline_by_status: dict[str, int] = {}
    total_resources = 0
    for lecture in offline["lectures"]:
        counts: dict[str, int] = {}
        online_counts: dict[str, int] = {}
        for res in lecture["resources"]:
            total_resources += 1
            status = res.get("status") or "unknown"
            counts[status] = counts.get(status, 0) + 1
            offline_by_status[status] = offline_by_status.get(status, 0) + 1
            if online_summary is not None:
                online_status = res.get("online_status", "not_checked")
                online_counts[online_status] = online_counts.get(online_status, 0) + 1
        entry = {
            "lecture": lecture["lecture"], "resources_total": len(lecture["resources"]),
            "offline_by_status": dict(sorted(counts.items())),
            "online_by_status": dict(sorted(online_counts.items())) if online_summary else None,
            "groups": lecture["groups"],
            "cells_focus": lecture["cells_focus"],
        }
        lecture_summaries.append(entry)
    l06 = next((x for x in lecture_summaries if x["lecture"] == "L06"), None)
    return {
        "lectures_total": len(offline["lectures"]),
        "resources_total": total_resources,
        "offline_by_status": dict(sorted(offline_by_status.items())),
        "online": online_summary,
        "measured_online_requests": online_summary["measured_requests"] if online_summary else 0,
        "by_lecture": lecture_summaries,
        "l06": l06,
    }


def _l06_focus(offline: dict, root: Path | str | None = None) -> dict | None:
    row = next((lec for lec in offline["lectures"] if lec["lecture"] == "L06"), None)
    if row is None:
        return None
    res = next((r for r in row["resources"] if r["name"] == "2layer.pt"), None)
    if res is None:
        return None
    root_path = Path(ROOT if root is None else root)
    reserve = _l06_reserve_info(root_path)
    trained = _l06_trained_state(root_path)
    focus = {
        "lecture": "L06",
        "resource": "2layer.pt",
        "url": res.get("url"),
        "destination": res.get("destination"),
        "offline_status": res.get("status"),
        "online_status": res.get("online_status", "not_checked"),
        "cells": [10, 12, 14],
        "catalog_cells": list(res.get("cells", [])),
        "first_example_cells": [8, 10, 12, 14],
        "first_example_group": "l06-start (base + CPU torch + torchvision)",
        "full_group": "vision (l06)",
        "varies_by_host": True,
        "no_weights_cell": 8,
        "repeat_cells": [8, 10, 12, 14],
        "manual_edits_priority": True,
        "reserve": reserve,
        "trained": trained,
        "choices": [
            {
                "id": "author",
                "button": "Скачать авторские веса",
                "name": "2layer.pt",
                "kind": "author",
                "in_distribution": False,
                "available_immediately": True,
                "description": "Оригинальные авторские веса с edunet; в git и резерв не входят, загрузка может прерваться по таймауту.",
            },
            {
                "id": "reserve",
                "button": "Использовать резервные веса ML Studio",
                "name": "2layer-mlstudio.pt",
                "metadata": "2layer-mlstudio.json",
                "kind": "reserve",
                "in_distribution": True,
                "available_immediately": True,
                "available": reserve["verified"],
                "status": reserve["status"],
                "sha256": reserve["sha256"],
                "bytes": reserve["bytes"],
                "accuracy": reserve["accuracy"],
                "accuracy_percent": reserve["accuracy_percent"],
                "correct": reserve["correct"],
                "total": reserve["total"],
                "description": "Собственные проверенные веса ML Studio (не авторские), офлайн из дистрибутива; не требуют таймаута или скачивания оригинала.",
            },
            {
                "id": "trained",
                "button": "Обучить самостоятельно",
                "name": "2layer-trained-<12hex>.pt",
                "kind": "trained",
                "in_distribution": False,
                "available_immediately": True,
                "available": trained["available"],
                "files": trained["files"],
                "description": "Собственное обучение на CPU после подтверждения: CIFAR-10 из кэша или загрузка ~162 МиБ, отдельный файл, затем «Использовать обученные»; результаты отличаются.",
            },
        ],
    }
    for key, value in res.items():
        if key.startswith("online_"):
            focus[key] = value
    return focus


def audit(*, root: Path | str | None = None, lectures: list[str] | None = None,
          check_online: bool = False, timeout: float = DEFAULT_TIMEOUT,
          host_fail_limit: int = DEFAULT_HOST_FAIL_LIMIT,
          probe=None) -> dict:
    """Вернуть объединённый отчёт; сеть используется только при check_online=True."""
    if probe is None:
        probe = probe_url
    offline = collect_offline(root, lectures)
    online_summary = None
    if check_online:
        targets = build_online_targets(offline)
        results, online_summary = run_online(
            targets, timeout=timeout, host_fail_limit=host_fail_limit, probe=probe
        )
        _merge_online(offline, results)
        offline["mode"] = "online"
    offline["l06"] = _l06_focus(offline, root)
    offline["summary"] = _summary(offline, online_summary)
    return offline


def format_text(report: dict) -> str:
    lines = [
        f"Ревизия ресурсов live-лекций: {report['summary']['lectures_total']} лекций, "
        f"{report['summary']['resources_total']} ресурсов; режим={report['mode']}.",
        f"Офлайн-статусы: " + ", ".join(
            f"{key}={value}" for key, value in report["summary"]["offline_by_status"].items()
        ),
    ]
    if report["summary"]["online"]:
        online = report["summary"]["online"]
        lines.append(
            f"Сетевых проверок выполнено: {online['measured_requests']} (уникальных URL "
            f"{online['unique_urls']}, целей {online['targets_total']}); статусы: "
            + ", ".join(f"{key}={value}" for key, value in online["by_status"].items())
        )
        if online["not_responded_hosts"]:
            lines.append(
                "Хосты с предохранителем (не проверено отдельно, не ответил хост): "
                + ", ".join(online["not_responded_hosts"])
            )
    else:
        lines.append("Сетевая проверка не выполнялась (офлайн-инвентаризация).")
    for entry in report["summary"]["by_lecture"]:
        statuses = ", ".join(f"{k}={v}" for k, v in entry["offline_by_status"].items())
        line = (
            f"{entry['lecture']}: ресурсов {entry['resources_total']} [{statuses}]; "
            f"группы={','.join(entry['groups'])}; ячейки={','.join(map(str, entry['cells_focus']))}"
        )
        if entry["online_by_status"]:
            line += "; онлайн=" + ", ".join(
                f"{k}={v}" for k, v in entry["online_by_status"].items()
            )
        lines.append(line)
    l06 = report.get("l06")
    if l06:
        reserve = l06.get("reserve") or {}
        lines.append(
            f"L06 отдельно: 2layer.pt offline={l06['offline_status']} "
            f"online={l06['online_status']} cells={','.join(map(str, l06['cells']))}; "
            f"ячейка 8 работает без весов; №8 → №10 → №12 → №14"
        )
        metric = ""
        if reserve.get("verified"):
            metric = (
                f", sha256={reserve.get('sha256')}, bytes={reserve.get('bytes')}, "
                f"точность {reserve.get('accuracy_percent')}% ({reserve.get('correct')}/{reserve.get('total')})"
            )
        lines.append(
            "L06 варианты весов (доступны сразу, оригинал не подменяется): "
            "1) оригинал 2layer.pt («Скачать авторские веса», edunet, вне дистрибутива); "
            f"2) проверенный резерв 2layer-mlstudio.pt («Использовать резервные веса ML Studio», "
            f"status={reserve.get('status')}{metric}; собственные веса ML Studio, офлайн из "
            "course-reserve/examples/L06, не авторские); "
            "3) собственное обучение 2layer-trained-<12hex>.pt («Обучить самостоятельно», CPU, "
            "CIFAR-10 из кэша или ~162 МиБ, результат отличается)"
        )
    l05 = (report.get("distribution") or {}).get("l05_templates") or {}
    if l05:
        files = l05.get("files") or {}
        parts = ", ".join(f"{key}={item.get('status')}" for key, item in files.items())
        lines.append(
            "L05 резерв линейных весов (не авторские, вне manifest 6): "
            f"status={l05.get('status')} ({parts}); №15 → №16 → №19; "
            "выбор «Использовать резерв ML Studio» не ставит библиотеки и не загружает датасеты"
        )
        lines.append(
            "Выбор источника файлов (явно, без автоперехода): edunet/первоисточник или GitHub "
            "EPC-MSU/EduNet-content @61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db — только L05 №59 "
            "universal_approximation.mp4, L11 №100 cat.png, L15 №111 checkpoint.pth; L09 GitHub-веса не предлагаются"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.audit_live_resources",
        description="Офлайн-инвентаризация и опциональная сетевая проверка ресурсов live-лекций L01-L15.",
    )
    parser.add_argument("--lecture", action="append", choices=LECTURES,
                        help="ограничить одной или несколькими лекциями (по умолчанию L01-L15)")
    parser.add_argument("--check-online", action="store_true",
                        help="выполнить HEAD/bounded GET Range только по белому списку публичных источников")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                        help="тайм-аут одного запроса, секунд (по умолчанию 8)")
    parser.add_argument("--host-fail-limit", type=int, default=DEFAULT_HOST_FAIL_LIMIT,
                        help="сколько подряд транспортных сбоев отключает хост (по умолчанию 2)")
    parser.add_argument("--json", action="store_true", help="вывести отчёт в JSON")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 60:
        parser.error("--timeout должен быть в диапазоне (0, 60]")
    if args.host_fail_limit < 1:
        parser.error("--host-fail-limit должен быть >= 1")
    lectures = list(dict.fromkeys(args.lecture)) if args.lecture else None
    report = audit(
        root=ROOT, lectures=lectures, check_online=args.check_online,
        timeout=args.timeout, host_fail_limit=args.host_fail_limit,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
