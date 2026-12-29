# Источники и происхождение материалов ML Studio

ML Studio — независимый проект, не являющийся официальным продуктом или сайтом MSU.AI. Упоминание MSU.AI, лекторов и материалов курса носит информационный характер и не означает одобрения проекта MSU.AI или лекторами. Собственный код ML Studio распространяется по лицензии [MIT](LICENSE) (Copyright (c) 2026 Гришутин Илья). Она относится только к собственному коду ML Studio и не распространяется на чужие материалы, тексты и код курса MSU.AI, фотографии, логотипы, данные, веса моделей, библиотеки, чужие изображения и видео и иные сторонние материалы; их происхождение и условия использования указаны ниже и определяются первоисточниками.

ML Studio разработана на основе материалов курса MSU.AI v.2.3, 2025 г.

## Курс MSU.AI

- [Программа курса](https://msu.ai/programme); страницы лекций и видеолекции открываются на MSU.AI. Страница команды — [MSU.AI](https://msu.ai/team). Видео также публикуются на [YouTube-канале MSU.AI](https://youtube.com/@msu_ai) и [Rutube — резервной площадке](https://rutube.ru/channel/41484206/); доступность и состав видео могут меняться.
- Учебный комплект 2025 года не является побайтовой копией одной ветки: в нём встречаются материалы dev-2.3 и dev-2.4 и сохранённые результаты; в особенности L07 и L14 требуют исходной нумерации. Ссылки MSU.AI на Colab дают нужный порядок для всех 15 лекций, включая L07/L14: 12 из 15 совпадают по исходникам и сохранённым результатам; у L09 и L10 исходники совпадают, а выводы различаются (20 и 32 ячейки), в L15 отличаются 14 ячеек исходников (оформление и `clear_output`, без сдвига нумерации). Подписи версий различаются: [лекция №1](https://msu.ai/introduction_to_ml) помечена «Программа обучения 2.0», в заголовке её [HTML-блокнота](https://msu.ai/introduction_to_ml_notebook_new) — «Блокнот 1 "Введение в машинное обучение" 2.3», а ветка GitHub — [dev-2.4](https://github.com/msu-ai-course/msu-ai-lectures/tree/dev-2.4); точная версия всех лекций по этим подписям не устанавливается.
- Отдельное сравнение публичных ноутбуков Colab со страниц MSU.AI с GitHub-репозиторием строго по `(тип, исходник)` и порядку: 4/15 совпадают с dev-2.3, 3/15 — с dev-2.4, 7/15 — хотя бы с одной из ветвей; L07 и L14 отличаются существенно. В Colab-версиях 1108 ячеек с outputs, в GitHub `out/` — 0; эти цифры не относятся к локальной папке `..\MSU`. Готовые outputs из GitHub `out/` восстановить нельзя: авторских результатов там нет, и не все ячейки совпадают. Пояснения в приложении могут ссылаться на примеры выводов из учебного комплекта 2025 года.
- `.\install-course.bat` ставит в `..\MSU` только 15 проверенных файлов с исходными именами (не произвольные `.ipynb`), проверяя SHA-256, размер и структуру; код не запускается, существующие файлы не заменяются — дополняются только недостающие (возможна смесь источников). Выберите **один** источник:
  - `.\install-course.bat` (или `.\install-course.bat --source colab`) — прямые проверенные Google Drive/Colab-ссылки со страниц MSU.AI с выводами (работающий сайт при доступных файлах не нужен);
  - `.\install-course.bat --source github` — закреплённые ветки `msu-ai-course/msu-ai-lectures`: dev-2.3 на коммите `0cbec3f64bf0fbeb9729a09273f472142fdab8b8` для L01–L08 и dev-2.4 на коммите `b6ae9f653ac49600d18a2a86de96f897103ddc6f` для L09–L15; оригиналы сохраняются в `..\MSU\github-originals`, а в `..\MSU` — совместимые копии с точечными поправками до порядка и исходников комплекта 2025 без готовых результатов (авторство не подменяется);
  - `.\install-course.bat --from-folder "D:\Backup\MSU"` — офлайн из проверенной папки.
- **Проверка и резервная копия:** `.\install-course.bat --check` — проверка без сети и записи; `.\install-course.bat --backup "D:\Backup\MSU"` — только 15 проверенных ноутбуков установленного курса с исходными именами (со встроенными выводами при наличии) в отдельную пустую папку, без PDF, внешних изображений, наборов, моделей и `github-originals`. Офлайн-команды и `--check` требуют доступного Python 3.12 (`.venv` или `uv`). После установки перезапустите приложение; для смены комплекта целиком вручную переместите прежнюю папку `..\MSU` в безопасное место, установите нужный источник и перезапустите. PDF и внешние медиа не скачиваются: свои исходные PDF и GIF можно добавить отдельно, часть иллюстраций может потребовать подготовки.
- Условия использования собственных текстов и кода MSU.AI: подтверждены [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) и README обеих ветвей — [dev-2.3](https://github.com/EPC-MSU/EduNet-lectures/tree/0cbec3f64bf0fbeb9729a09273f472142fdab8b8) и [dev-2.4](https://github.com/EPC-MSU/EduNet-lectures/tree/b6ae9f653ac49600d18a2a86de96f897103ddc6f).
- Отдельно указан репозиторий [msu-ai-course/msu-ai-lectures](https://github.com/msu-ai-course/msu-ai-lectures): по его README он представляет MSU.AI, основная ветка — `dev-2.4`, есть каталог [out/](https://github.com/msu-ai-course/msu-ai-lectures/tree/dev-2.4/out) и лицензия CC0-1.0. Обе ветки найденного репозитория совпадают с EPC-MSU по двум коммитам; это отдельный источник, не отождествляемый с локальным учебным комплектом (совпадение с комплектом, форк или правопреемство не заявляются). В GitHub `out/` нет авторских результатов и не все ячейки совпадают. На фотопортреты и сторонние материалы это не распространяется.
- Собственные иллюстрации MSU.AI: [EduNet-content](https://github.com/EPC-MSU/EduNet-content).
- CC0 1.0 и README относятся к собственным текстам и коду MSU.AI. Сторонние изображения, данные, веса моделей, PDF как сборки, фотопортреты и бренды не следует автоматически считать CC0: у них могут быть отдельные условия, которые нужно проверять по первоисточникам.

## Лекторы и портреты

По данным `backend/course_credits.py`, курс читают семь лекторов:

- Немченко Виктор Андреевич
- Антюфриева Любовь Александровна
- Васильев Артём Викторович
- Беляков Никита Викторович
- Ивченко Александр Владимирович
- Студеникина Ксения Андреевна
- Колпинский Сергей Викторович

ФИО и фотографии оставлены без изменений. Источник портретов — [команда MSU.AI](https://msu.ai/team). Портреты используются для представления лекторов, не в рекламе. Отдельная лицензия на распространение фотографий не подтверждена.

## Учебные примеры, данные и веса

Материалы, хранимые в git, и загружаемые отдельно источники различаются:

- В git поставляется `backend/student_scores.csv` — 25 строк данных (26 строк с заголовком) для L02 (ячейки №36/69). Приложение читает локальную таблицу; в `backend/worker.py` используется её зеркало, а в комментарии указана ссылка на [AdiPersonalWorks/Random](https://github.com/AdiPersonalWorks/Random). Лицензия на зеркало отдельно не подтверждалась.
- `frontend/src/Momentum.tsx` содержит интерактивный пример по статье Gabriel Goh [«Why Momentum Really Works»](https://distill.pub/2017/momentum/) (Distill, 2017).
- `tools/animate_gan.py` — локальная учебная адаптация [Colab из курса L13](https://colab.research.google.com/drive/1nFYebZOhK4hLlG95-0PBwlfbJbi-3965); ссылка на Colab указана в `tools/restore_animations.py`.
- При первичной установке `install.bat` вызывает `tools.download_coco11 --photos-only` (три фото COCO val2017) и `tools.download_l04 --examples-only` (учебные таблицы). Остальные установщики тематически догружают данные и веса; в git они не входят. Это внешние материалы, они не объявляются CC0; проверяйте условия первоисточников.
- Подтверждённые ссылки из загрузчиков и кода:
  - [COCO](https://cocodataset.org/#home), [условия COCO](https://cocodataset.org/#termsofuse); [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/); [AirPassengers](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv); [BBC Full Text](http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip); [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
  - Учебные таблицы L04: [Titanic](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv), [Wine Quality](https://archive.ics.uci.edu/static/public/186/wine+quality.zip), [Customer Segmentation](https://www.kaggle.com/api/v1/datasets/download/abisheksudarshan/customer-segmentation); [зеркало курса](https://edunet.kea.su/repo/EduNet-web_dependencies/datasets/).
  - Веса: [ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth), [Mask R-CNN](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth), [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). Для ResNet-18 в загрузчике также указана [лицензия библиотеки torchvision](https://github.com/pytorch/vision/blob/main/LICENSE); это лицензия библиотеки, а не отдельная лицензия весов, условия весов нужно проверять по первоисточнику.
  - [Heart Disease (L03)](https://raw.githubusercontent.com/Ankit152/Heart-Disease-Prediction/033656afbe508c7436b4a86e046e7115ffc9bae6/heart.csv); California housing загружается штатным механизмом scikit-learn.
