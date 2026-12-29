# Резерв примеров курса

Небольшой набор материалов с подтверждёнными правами для показа и запуска примеров при недоступности внешних источников. Каталог содержит только файлы резерва, этот `README.md` и машиночитаемый `manifest.json`.

## Состав

| Лекция | Файл | Путь | Байт | SHA-256 | Лицензия |
|---|---|---|---:|---|---|
| L04 | `wine_quality.zip` | `course-reserve/examples/L04/wine_quality.zip` | 91353 | `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4` | CC BY 4.0 |
| L02 | `learning_rate_optimal_value.png` | `course-reserve/examples/L02/learning_rate_optimal_value.png` | 52844 | `567162cf19dd3d87e4e4f7b96a5d2556e03d8fd3b4daddac41acfd9244fd93ac` | CC0 1.0 |
| L06 | `lenet_architecture.png` | `course-reserve/examples/L06/lenet_architecture.png` | 53297 | `85b1ce60ee98039a22bef6e21ce7b07c461305ebff5c9602ad3761d4f08437f8` | CC0 1.0 |
| L11 | `semantic_mask2.png` | `course-reserve/examples/L11/semantic_mask2.png` | 52240 | `61306ccc6c04a37209a5584343cdfc4d03800fe269e3efa97bf11d2f79d03b59` | CC0 1.0 |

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

## Проверка

Из корня проекта:

```powershell
$m = Get-Content course-reserve/examples/manifest.json -Raw -Encoding utf8 | ConvertFrom-Json
foreach ($e in $m.files) {
  $h = (Get-FileHash -Algorithm SHA256 $e.path).Hash.ToLower()
  $len = (Get-Item $e.path).Length
  [pscustomobject]@{ name = $e.name; ok = ($h -eq $e.sha256 -and $len -eq $e.bytes); sha256 = $h; bytes = $len }
}
```

`manifest.json` содержит для каждого файла поля `name`, `lecture`, `path`, `url`, `sha256`, `bytes`, `license`, `attribution`, `rights_evidence`, `changes`, а также `format` и `notes`. Все четыре файла сохранены без изменений относительно источников.

## Что не входит

- `anscombe.csv` (L02) и `airline-passengers.csv` (L09) — у зеркал `mwaskom/seaborn-data` и `jbrownlee/Datasets` нет явной лицензии на распространение.
- Heart Disease (L03), включая `heart.csv` и официальный архив UCI, — не включён: сторонний `heart.csv` не подтверждён по лицензии и происхождению, а официальный архив UCI не совпадает с используемой в лекции таблицей.
- L11 `cat.png` (`semantic_segmentation_1.png`) — содержит стороннюю фотографию кошки, а не оригинальную иллюстрацию курса.
- L06 `digit.png`, `cat.jpg`, `fox.jpg`, `test.jpg`, `data.zip`, `2layer.pt`, `someones_epi.nii.gz`, L11 `barcode.jpg`, `barcode_mask.png`, веса моделей, видео и крупные архивы — права не подтверждены либо материалы не относятся к небольшим примерам с явной лицензией.
