# Резерв примеров курса

Небольшой набор материалов с подтверждёнными правами для показа и запуска примеров при недоступности внешних источников. Каталог содержит только файлы резерва, этот `README.md` и машиночитаемый `manifest.json`; `manifest.json` описывает шесть исходных материалов и не изменён. Отдельный резерв L05 (два текстовых файла весов) лежит в `L05/` и описан в [L05/README.md](L05/README.md).

## Состав

| Лекция | Файл | Путь | Байт | SHA-256 | Лицензия |
|---|---|---|---:|---|---|
| L04 | `wine_quality.zip` | `course-reserve/examples/L04/wine_quality.zip` | 91353 | `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4` | CC BY 4.0 |
| L02 | `learning_rate_optimal_value.png` | `course-reserve/examples/L02/learning_rate_optimal_value.png` | 52844 | `567162cf19dd3d87e4e4f7b96a5d2556e03d8fd3b4daddac41acfd9244fd93ac` | CC0 1.0 |
| L06 | `lenet_architecture.png` | `course-reserve/examples/L06/lenet_architecture.png` | 53297 | `85b1ce60ee98039a22bef6e21ce7b07c461305ebff5c9602ad3761d4f08437f8` | CC0 1.0 |
| L06 | `2layer-mlstudio.pt` | `course-reserve/examples/L06/2layer-mlstudio.pt` | 791859 | `1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f` | собственные веса ML Studio (не авторский файл курса) |
| L06 | `2layer-mlstudio.json` | `course-reserve/examples/L06/2layer-mlstudio.json` | 3886 | `68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93` | собственные метаданные ML Studio |
| L11 | `semantic_mask2.png` | `course-reserve/examples/L11/semantic_mask2.png` | 52240 | `61306ccc6c04a37209a5584343cdfc4d03800fe269e3efa97bf11d2f79d03b59` | CC0 1.0 |

`manifest.json` по-прежнему содержит ровно эти шесть материалов; линейные веса L05 в него не входят и описаны отдельно ниже и в [L05/README.md](L05/README.md).

## Лицензии и первоисточники

### Wine Quality (L04)

- Файл: оригинальный архив UCI `wine+quality.zip` без изменений (`winequality-red.csv`, `winequality-white.csv`, `winequality.names`).
- Первоисточник: UCI Machine Learning Repository, датасет 186 — <https://archive.ics.uci.edu/dataset/186/wine+quality>, архив <https://archive.ics.uci.edu/static/public/186/wine+quality.zip>.
- Лицензия: **Creative Commons Attribution 4.0 International (CC BY 4.0)** — <https://creativecommons.org/licenses/by/4.0/legalcode>; страница UCI явно указывает эту лицензию.
- Атрибуция: Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C56S3T>.
- Применение: этот же архив по тому же URL загружает `tools/download_l04.py`; распаковка и подготовка данных выполняются штатным кодом проекта.

### Авторские иллюстрации (L02, L06, L11)

- Первоисточник: официальный репозиторий курса EPC-MSU/EduNet-content, коммит `61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db` — <https://github.com/EPC-MSU/EduNet-content/tree/61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db>.
- Лицензия: **CC0 1.0 Universal (Public Domain Dedication)** — <https://creativecommons.org/publicdomain/zero/1.0/>. В корне репозитория размещён полный текст `LICENSE` (CC0 1.0), а `README.md` передаёт разработанный курс, включая изображения, в общественное достояние под CC0.
- Атрибуция (не обязательна по CC0, указана добровольно): MSU.AI / EPC-MSU, EduNet-content.
- `learning_rate_optimal_value.png` — L02, исходник `L02/src/learning_rate_optimal_value.eps`.
- `lenet_architecture.png` — L06, исходник `L06/src/lenet_architecture.eps`.
- `semantic_mask2.png` — L11, исходник `L11/src/semantic_mask2.eps`.
- Применение: три оригинальные схемы показываются в лекциях L02, L06 и L11 при отсутствии локальных копий.

### Собственные веса FCNet для L06 (не авторский файл)

- Файлы: `2layer-mlstudio.pt` (state_dict, загружается с `weights_only=True` на CPU; 791859 байт, SHA-256 `1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f`) и сопроводительные метаданные `2layer-mlstudio.json` (SHA-256 весов, структура, предобработка, измеренная точность).
- Две допустимые формы `2layer-mlstudio.json` (те же метаданные, различаются только переносами строк): **основная — LF, как в git blob/git archive: 3886 байт, SHA-256 `68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93`**; допустимая **Windows CRLF** (рабочая копия при `core.autocrlf=true`): 4060 байт, SHA-256 `27f49453d778b307bb241f091c854dc87ea2f46f722f2f5ca50fd63d817275a9`. Это относится только к JSON; `2layer-mlstudio.pt` и его SHA-256 не зависят от переносов строк JSON.
- Происхождение: **собственные веса проекта ML Studio**, обученные воспроизводимым скриптом `tools/train_l06.py` (seed 42, 20 эпох, CPU float32) на CIFAR-10 binary (50 000 train / 10 000 test). Это **не авторский файл курса** и не `2layer.pt` из материалов авторов.
- Источник данных и атрибуция: CIFAR-10, University of Toronto — <https://www.cs.toronto.edu/~kriz/cifar.html>; датасет создан Alex Krizhevsky, Vinod Nair и Geoffrey Hinton; цитируется работа Alex Krizhevsky «Learning Multiple Layers of Features from Tiny Images» (2009). Контрольная сумма архива сверена с эталоном TFDS: <https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/cifar10.txt>.
- Структура модели: FCNet `3072 -> 64 -> 10` с ReLU; `layers_stack` = `Linear(3072, 64) -> ReLU -> Linear(64, 10)`, 197 322 параметра; ровно 4 тензора state_dict: `layers_stack.0.weight` `[64, 3072]`, `layers_stack.0.bias` `[64]`, `layers_stack.2.weight` `[10, 64]`, `layers_stack.2.bias` `[10]`.
- Предобработка: `uint8` CHW -> `/255` -> вычитание среднего по каналам обучения -> деление на стандартное отклонение по каналам обучения -> преобразование в 3072 признака; для теста без аугментаций. Средние: `[0.49139967861519607, 0.48215840839460783, 0.44653091444546567]`, стандартные отклонения: `[0.24703223246328207, 0.2434851280000556, 0.26158784172796445]`. Для обучения использовался случайный горизонтальный флип 0.5.
- Измеренная точность на тесте CIFAR-10: **54.26% (5426 из 10 000)**; независимая проверка отдельной реализацией FCNet по всем 10 000 тестовым изображениям подтвердила точность, SHA-256 и 4 конечных тензора.
- Применение: резервная ветка подготовки L06 через `backend/l06_weights.py` (`weights:reserve`); лицензия/статус — собственные веса ML Studio, не сторонний авторский материал курса.

### Собственные линейные веса L05 (не авторские, вне manifest.json)

- Файлы: `L05/mlstudio_alt_l05_mnist_linear_weights.txt` (95374 байта CRLF / 94589 LF) и `L05/mlstudio_alt_l05_cifar10_linear_weights.txt` (424839 CRLF / 421766 LF); контрольные суммы обеих форм, формат `np.loadtxt` и проверка — в [L05/README.md](L05/README.md).
- Происхождение: собственное обучение ML Studio на CPU; альтернативные линейные модели, **не** авторские `lc_mnist_weights.txt` и `lc_cifar10_weights.txt`.
- Точность на официальных тестах по 10 000: MNIST — **92,34% (9234 из 10 000)**, CIFAR-10 — **38,32% (3832 из 10 000)**; это не показатели авторской модели.
- Применение: в окне подготовки (кнопка «Установить») L05 для первых шаблонов выбор **«Использовать резерв ML Studio»** берёт оба локальных файла без сети вместо авторских весов edunet. Выбор не ставит библиотеки и не загружает датасеты; ячейки №15 → №16 → №19 запускаются отдельно, ручные правки сохраняются и важнее, исходная лекция не меняется, рисунок различается.

### Учебный аналог DDPM Fashion-MNIST для L13 (не оригинал, вне manifest.json)

- Файлы: `L13/ddpm-fmnist-28-analog/samples/0009.png` (89 074 Б, SHA-256 `423c06666290ef3b46cfa39a413ecab065821dfb11867fef359e2db918c80e27`) и `L13/ddpm-fmnist-28-analog/metrics.json` (196 037 Б, SHA-256 `09e12624fba1c711f44faa22436590db42b327e83d5193da36b61b5ec5d7568d`).
- Происхождение: **самостоятельное обучение ML Studio**, не оригинальный `ddpm_fmnist_28.zip` и не авторские веса. DDPM на официальном Fashion-MNIST (MIT, Zalando Research), 10 эпох / 4690 шагов, seed 42; 100 настоящих сгенерированных изображений и реальные пошаговые loss/lr.
- Применение: в L13 №332–335 явный выбор источника «Авторский архив» / «Учебный аналог ML Studio (офлайн)», просмотр PNG и интерактивных графиков loss/lr без запуска; в окне подготовки (кнопка «Установить») — явная локальная подготовка `l13:reserve` в изолированный путь `storage/live/L13/mlstudio_ddpm_analog/ddpm-fmnist-28/`. Архив, веса, чекпоинты и tfevents в комплект не входят; подробности — [L13/README.md](L13/README.md).

## Проверка

Из корня проекта:

```powershell
$m = Get-Content course-reserve/examples/manifest.json -Raw -Encoding utf8 | ConvertFrom-Json
foreach ($e in $m.files) {
  $h = (Get-FileHash -Algorithm SHA256 $e.path).Hash.ToLower()
  $len = (Get-Item $e.path).Length
  $allowed = @([pscustomobject]@{ sha256 = $e.sha256; bytes = [int64]$e.bytes })
  if ($e.alternate_line_endings) {
    foreach ($alt in $e.alternate_line_endings) {
      $allowed += [pscustomobject]@{ sha256 = $alt.sha256; bytes = [int64]$alt.bytes }
    }
  }
  $ok = $false
  foreach ($a in $allowed) {
    if ($h -eq $a.sha256.ToLower() -and $len -eq $a.bytes) { $ok = $true }
  }
  [pscustomobject]@{ name = $e.name; ok = $ok; sha256 = $h; bytes = $len }
}
```

`manifest.json` содержит для каждого файла поля `name`, `lecture`, `path`, `url`, `sha256`, `bytes`, `license`, `attribution`, `rights_evidence`, `changes`, а также `format` и `notes`. Для `2layer-mlstudio.json` основная метрика `sha256`/`bytes` — LF-форма из git blob/git archive (3886 байт), а CRLF-форма рабочей копии Windows (4060 байт) перечислена в `alternate_line_endings`; проверка ниже принимает обе формы именно для JSON. Оригинальные материалы сохранены без изменений относительно источников; собственные веса L06 и их метаданные добавлены с происхождением, структурой модели, предобработкой и измеренной точностью. Линейные веса L05 в `manifest.json` не входят; их формы CRLF/LF проверяются по таблице в [L05/README.md](L05/README.md).

## Что не входит

- `anscombe.csv` (L02) и `airline-passengers.csv` (L09) — у зеркал `mwaskom/seaborn-data` и `jbrownlee/Datasets` нет явной лицензии на распространение.
- Heart Disease (L03), включая `heart.csv` и официальный архив UCI, — не включён: сторонний `heart.csv` не подтверждён по лицензии и происхождению, а официальный архив UCI не совпадает с используемой в лекции таблицей.
- L11 `cat.png` (`semantic_segmentation_1.png`) — содержит стороннюю фотографию кошки, а не оригинальную иллюстрацию курса.
- L06 `digit.png`, `cat.jpg`, `fox.jpg`, `test.jpg`, `data.zip`, авторский `2layer.pt`, `someones_epi.nii.gz`, L11 `barcode.jpg`, `barcode_mask.png`, сторонние веса моделей, видео и крупные архивы — права не подтверждены либо материалы не относятся к небольшим примерам с явной лицензией. Собственные веса ML Studio `2layer-mlstudio.pt` и `2layer-mlstudio.json`, а также отдельные линейные веса L05 включены отдельно.
