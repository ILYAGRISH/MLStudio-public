export type LectureSetupStep = {
  title: string
  detail: string
  command?: string
  action?: string
  packages?: string[]
  files?: string[]
  later?: boolean
}

const ROLL = String.raw`.\install-live-roll.bat`
const PY = String.raw`.\.venv\Scripts\python.exe`
const fetch = (lecture: string, file: string) =>
  `${PY} -m tools.live_assets ${lecture} --fetch ${file}`

const STEPS: LectureSetupStep[][] = [
  // L01
  [
    {
      title: 'Ядро и библиотеки',
      detail: 'Первый пример — №122, №124, №126: Wine, классы, гистограмма. Нужны scikit-learn, pandas, matplotlib.',
      command: ROLL,
      action: 'install:base',
      packages: ['scikit-learn', 'pandas', 'matplotlib'],
    },
  ],
  // L02
  [
    {
      title: 'Ядро и библиотеки',
      detail: 'Первый пример — №9: точки линейной регрессии. Нужны numpy и matplotlib.',
      command: ROLL,
      action: 'install:base',
      packages: ['numpy', 'matplotlib'],
    },
    {
      title: 'Anscombe для №162',
      detail: 'anscombe.csv в storage\\datasets\\anscombe\\raw (или локальный резерв). Файлы для №36, №69, №71, №73 копируются из backend.',
      command: `${PY} -m tools.live_data`,
      action: 'data:anscombe',
      files: ['anscombe.csv'],
      later: true,
    },
  ],
  // L03
  [
    {
      title: 'Ядро и библиотеки',
      detail: 'Первый пример — дерево решений на Iris: №51 → №53 → №55. Нужны pandas, scikit-learn, matplotlib.',
      command: ROLL,
      action: 'install:base',
      packages: ['pandas', 'scikit-learn', 'matplotlib'],
    },
    {
      title: 'Пакеты L03',
      detail: 'XGBoost, LightGBM, CatBoost, Optuna и TabNet для №312, №326, №342, №348, №415.',
      command: String.raw`.\install-live-l03.bat`,
      action: 'install:l03',
      packages: ['xgboost', 'lightgbm', 'catboost', 'optuna', 'pytorch-tabnet'],
      later: true,
    },
    {
      title: 'Наборы L03',
      detail: 'Heart Disease для №127, №157 и California Housing для №203, №256, №310, №416.',
      command: String.raw`.\install-live-l03.bat`,
      action: 'data:l03',
      files: ['heart.csv', 'cal_housing_py3.pkz'],
      later: true,
    },
  ],
  // L04
  [
    {
      title: 'PyTorch и imbalanced-learn',
      detail: 'Первый пример — дисбаланс классов: №10 (torch, matplotlib, scikit-learn), №12 и №19 (imbalanced-learn).',
      command: `${ROLL} l04`,
      action: 'install:l04',
      packages: ['torch', 'matplotlib', 'scikit-learn', 'imbalanced-learn'],
    },
    {
      title: 'Дополнения L04',
      detail: 'Phik для №208 и №309, CatBoost для №334, Boruta для №365, UMAP для №528.',
      command: `${ROLL} l04`,
      action: 'install:l04',
      packages: ['catboost', 'mlxtend', 'phik', 'boruta', 'umap-learn'],
      later: true,
    },
    {
      title: 'tSNE.html для №507',
      detail: 'Положите tSNE.html вручную в storage\\live\\L04\\tSNE.html. Titanic, Wine Quality и Customers — из storage\\datasets; остальные данные подготовьте отдельно.',
      files: ['tSNE.html'],
      later: true,
    },
  ],
  // L05
  [
    {
      title: 'Ядро и библиотеки',
      detail: 'Первый пример — шаблоны линейного классификатора: №15–16 и №19. Нужны numpy и matplotlib.',
      command: ROLL,
      action: 'install:base',
      packages: ['numpy', 'matplotlib'],
    },
    {
      title: 'Файл весов MNIST',
      detail: 'Веса для №15–16: шаблоны цифр MNIST.',
      command: fetch('L05', 'lc_mnist_weights.txt'),
      action: 'asset:lc_mnist_weights.txt',
      files: ['lc_mnist_weights.txt'],
    },
    {
      title: 'Файл весов CIFAR-10',
      detail: 'Веса для №19: шаблоны классов CIFAR-10.',
      command: fetch('L05', 'lc_cifar10_weights.txt'),
      action: 'asset:lc_cifar10_weights.txt',
      files: ['lc_cifar10_weights.txt'],
    },
    {
      title: 'Библиотеки для следующих примеров',
      detail: 'Torch, torchvision и torchviz для №110, №137–138, №314. Для torchviz нужен системный Graphviz dot.',
      command: `${ROLL} vision`,
      action: 'install:l05',
      packages: ['torch', 'torchvision', 'torchviz'],
      later: true,
    },
    {
      title: 'MNIST для №314',
      detail: 'Локальная копия MNIST в storage\\datasets\\mnist\\raw.',
      command: `${PY} -X utf8 -m tools.download_mnist`,
      action: 'data:mnist',
      files: ['MNIST'],
      later: true,
    },
    {
      title: 'focal_loss.py для №214',
      detail: 'Положите focal_loss.py вручную в storage\\live\\L05\\focal_loss.py.',
      files: ['focal_loss.py'],
      later: true,
    },
  ],
  // L06
  [
    {
      title: 'PyTorch и torchvision',
      detail: 'Первый пример — №8 → №10 → №12 → №14; предыдущие лекции не нужны. №8 объявляет FCNet без вывода — это нормально; torchvision нужна в №14.',
      command: `${ROLL} l06-start`,
      action: 'install:l06-start',
      packages: ['torch', 'torchvision', 'matplotlib'],
    },
    {
      title: 'Веса FCNet для №10–14',
      detail: '№10 проверяет файл, №12 загружает (успех — «All keys matched successfully»), №14 строит график. Резерв и обучение — та же FCNet с другими весами: график и точность отличаются от авторских. №8 работает и без файла весов; авторский 2layer.pt можно положить вручную в storage\\live\\L06\\2layer.pt.',
      command: fetch('L06', '2layer.pt'),
      action: 'asset:2layer.pt',
      files: ['2layer.pt'],
    },
    {
      title: 'Библиотеки l06 (vision)',
      detail: 'Scikit-image для №37, torch-geometric для №370, librosa и nibabel для других примеров. Файлы — в списке ресурсов; torchaudio не входит, №191 не поддерживается.',
      command: `${ROLL} l06`,
      action: 'install:l06',
      packages: ['scikit-image', 'torch-geometric', 'librosa', 'nibabel'],
      later: true,
    },
    {
      title: 'digit.png для №19–20',
      detail: 'Картинка цифры для №19–20.',
      command: fetch('L06', 'digit.png'),
      action: 'asset:digit.png',
      files: ['digit.png'],
      later: true,
    },
    {
      title: 'test.jpg для №313',
      detail: 'Динамический URL: скачайте test.jpg вручную в storage\\live\\L06\\test.jpg. CIFAR-10 Python готовится отдельным блоком ниже, YESNO не скачивается.',
      files: ['test.jpg'],
      later: true,
    },
  ],
  // L07
  [
    {
      title: 'Ядро, PyTorch и Lightning',
      detail: 'Первый пример — обучение сети на MNIST: №5–17. Нужны torch, torchvision, lightning, tbparse; обучение может идти медленно.',
      command: `${ROLL} vision`,
      action: 'install:l07',
      packages: ['numpy', 'matplotlib', 'torch', 'torchvision', 'lightning', 'tbparse'],
    },
    {
      title: 'MNIST для №10',
      detail: 'Локальная копия MNIST в storage\\datasets\\mnist\\raw для первого и следующих примеров.',
      command: `${PY} -X utf8 -m tools.download_mnist`,
      action: 'data:mnist',
      files: ['MNIST'],
    },
    {
      title: 'model_soup_log.zip для №430',
      detail: 'Журнал обучения для №430. CIFAR-10 Python готовится отдельным блоком ниже; в №417 используется локальная копия (download=False).',
      command: fetch('L07', 'model_soup_log.zip'),
      action: 'asset:model_soup_log.zip',
      files: ['model_soup_log.zip'],
      later: true,
    },
    {
      title: 'Дополнения L07',
      detail: 'Lion-pytorch для №360, torchmetrics и другие библиотеки vision для следующих примеров.',
      command: `${ROLL} vision`,
      action: 'install:l07',
      packages: ['timm', 'torchsummary', 'torchmetrics', 'torchviz', 'lion-pytorch', 'torch-geometric', 'librosa', 'nibabel', 'scikit-image', 'openai-clip', 'huggingface-hub'],
      later: true,
    },
  ],
  // L08
  [
    {
      title: 'Библиотеки первого примера',
      detail: 'Первый пример — категории и картинки ImageNet: №9–15. Нужны torch, numpy, pillow, matplotlib; файлы из №10 — следующими шагами.',
      command: `${ROLL} vision`,
      action: 'install:l08',
      packages: ['torch', 'numpy', 'pillow', 'matplotlib'],
    },
    {
      title: 'imagenet_class_index.json',
      detail: 'Названия классов ImageNet для №10–13.',
      command: fetch('L08', 'imagenet_class_index.json'),
      action: 'asset:imagenet_class_index.json',
      files: ['imagenet_class_index.json'],
    },
    {
      title: 'imagen.zip',
      detail: 'Архив картинок ImageNet для №13–15; распакуется при запуске №10.',
      command: fetch('L08', 'imagen.zip'),
      action: 'asset:imagen.zip',
      files: ['imagen.zip'],
    },
    {
      title: 'Библиотеки для следующих примеров',
      detail: 'Torchvision, timm, torchsummary, lightning и другие библиотеки vision для №29–30 и далее; предобученные веса могут скачиваться. CIFAR-10 Python готовится отдельным блоком ниже.',
      command: `${ROLL} vision`,
      action: 'install:l08',
      packages: ['torchvision', 'timm', 'torchsummary', 'lightning', 'tbparse', 'torchmetrics', 'torchviz', 'lion-pytorch', 'torch-geometric', 'librosa', 'nibabel', 'scikit-image', 'openai-clip', 'huggingface-hub'],
      later: true,
    },
  ],
  // L09
  [
    {
      title: 'Ядро и statsmodels',
      detail: 'Первый пример — ряд AirPassengers: №27–34. Нужны pandas, matplotlib, numpy, statsmodels.',
      command: `${ROLL} l09`,
      action: 'install:l09',
      packages: ['pandas', 'matplotlib', 'numpy', 'statsmodels'],
    },
    {
      title: 'AirPassengers для №27–34',
      detail: 'Проверенная копия или локальный резерв в storage\\datasets\\airline\\raw\\airline-passengers.csv.',
      command: `${PY} -X utf8 -m tools.download_airline`,
      action: 'data:airline',
      files: ['airline-passengers.csv'],
    },
    {
      title: 'Дополнения L09',
      detail: 'Statsforecast для №66–71, Lightning и метрики для №92, №148, №404, NLTK для №267+.',
      command: `${ROLL} l09`,
      action: 'install:l09',
      packages: ['torch', 'lightning', 'tbparse', 'torchmetrics', 'torcheval', 'nltk', 'statsforecast'],
      later: true,
    },
    {
      title: 's2s.py для №369',
      detail: 'Положите s2s.py вручную в storage\\live\\L09\\s2s.py. GloVe и веса — в списке ресурсов; корпуса NLTK нужны в локальном nltk_data.',
      files: ['s2s.py'],
      later: true,
    },
  ],
  // L10
  [
    {
      title: 'Ядро, Transformers и Lightning',
      detail: 'Первый пример — seq2seq-перевод: №18–24. Нужны transformers, accelerate, peft, sentencepiece, sentence-transformers, datasets, huggingface-hub, lightning, tbparse и torch.',
      command: `${ROLL} l10`,
      action: 'install:l10',
      packages: ['torch', 'transformers', 'accelerate', 'peft', 'sentencepiece', 'sentence-transformers', 'datasets', 'huggingface-hub', 'lightning', 'tbparse'],
    },
    {
      title: 's2s.py для №19',
      detail: 'Положите s2s.py вручную в storage\\live\\L10\\s2s.py.',
      files: ['s2s.py'],
    },
    {
      title: 'eng_rus_vocab.txt',
      detail: 'Словарь для подготовки данных в №21–24.',
      command: fetch('L10', 'eng_rus_vocab.txt'),
      action: 'asset:eng_rus_vocab.txt',
      files: ['eng_rus_vocab.txt'],
    },
    {
      title: 'Дополнения L10',
      detail: 'Torchvision, timm, evaluate и метрики для №57, №115, №385 и далее. CIFAR-10 Python готовится отдельным блоком ниже. bbc.zip — из storage\\datasets\\bbc; HF-модели требуют локального кэша.',
      command: `${ROLL} l10`,
      action: 'install:l10',
      packages: ['torchvision', 'timm', 'torchmetrics', 'torcheval', 'evaluate', 'safetensors', 'tokenizers', 'bert-score'],
      later: true,
    },
  ],
  // L11
  [
    {
      title: 'Ядро, pycocotools и requests',
      detail: 'Первый пример — разбор COCO: №9–21. Нужны lightning, pycocotools, requests, pillow, matplotlib.',
      command: `${ROLL} l11`,
      action: 'install:l11',
      packages: ['lightning', 'pycocotools', 'requests', 'pillow', 'matplotlib'],
    },
    {
      title: 'Аннотации COCO',
      detail: 'Архив annotations_trainval2017.zip для №11–13; подойдёт и готовый annotations/instances_val2017.json — проверка учтёт его отдельно.',
      command: fetch('L11', 'annotations_trainval2017.zip'),
      action: 'asset:annotations_trainval2017.zip',
      files: ['annotations_trainval2017.zip'],
    },
    {
      title: 'Фото 000000435206.jpg для №21',
      detail: 'Берётся из storage\\datasets\\coco11\\raw\\000000435206.jpg; если копии нет, положите файл вручную в storage\\live\\L11\\000000435206.jpg.',
      files: ['000000435206.jpg'],
    },
    {
      title: 'Дополнения L11',
      detail: 'Torch, torchvision, transformers, segmentation-models-pytorch, ultralytics, segment-anything и другие библиотеки для №220–513; веса могут требовать кэша.',
      command: `${ROLL} l11`,
      action: 'install:l11',
      packages: ['torch', 'torchvision', 'timm', 'torchmetrics', 'transformers', 'huggingface-hub', 'safetensors', 'tokenizers', 'albumentations', 'scikit-image', 'segmentation-models-pytorch', 'ultralytics', 'segment-anything'],
      later: true,
    },
  ],
  // L12
  [
    {
      title: 'Ядро, torch и torchvision',
      detail: 'Первый пример — эмбеддинги AlexNet: №46–47. Нужны torch, torchvision, lightning; AlexNet загружает предобученные веса — нужна сеть или локальный кэш.',
      command: `${ROLL} vision`,
      action: 'install:l12',
      packages: ['torch', 'torchvision', 'lightning'],
    },
    {
      title: 'Дополнения L12',
      detail: 'Timm для №84–85, CLIP для №109–110, torchsummary и другие библиотеки vision для второй половины.',
      command: `${ROLL} vision`,
      action: 'install:l12',
      packages: ['timm', 'torchsummary', 'tbparse', 'torchmetrics', 'torchviz', 'lion-pytorch', 'torch-geometric', 'librosa', 'nibabel', 'scikit-image', 'openai-clip', 'huggingface-hub'],
      later: true,
    },
    {
      title: 'small_face_dataset.zip для №71',
      detail: 'Набор лиц для №71 и далее.',
      command: fetch('L12', 'small_face_dataset.zip'),
      action: 'asset:small_face_dataset.zip',
      files: ['small_face_dataset.zip'],
      later: true,
    },
    {
      title: 'test.jpg для №110',
      detail: 'Картинка capybara_image.jpg из оригинала: положите вручную в storage\\live\\L12\\test.jpg. Веса CLIP могут скачиваться.',
      files: ['test.jpg'],
      later: true,
    },
    {
      title: 'MNIST для №166',
      detail: 'Локальная копия MNIST в storage\\datasets\\mnist\\raw.',
      command: `${PY} -X utf8 -m tools.download_mnist`,
      action: 'data:mnist',
      files: ['MNIST'],
      later: true,
    },
  ],
  // L13
  [
    {
      title: 'Ядро, torch и Lightning',
      detail: 'Первый пример — случайные числа и график: №12–15. Нужны torch, Lightning, torchmetrics, pandas, seaborn, matplotlib.',
      command: `${ROLL} l13`,
      action: 'install:l13',
      packages: ['torch', 'lightning', 'tbparse', 'torchmetrics', 'pandas', 'seaborn', 'matplotlib'],
    },
    {
      title: 'Дополнения L13',
      detail: 'Torchvision, diffusers, transformers, accelerate, peft и токенизаторы для №226, №264, №291, №364.',
      command: `${ROLL} l13`,
      action: 'install:l13',
      packages: ['torchvision', 'diffusers', 'transformers', 'accelerate', 'peft', 'huggingface-hub', 'safetensors', 'tokenizers'],
      later: true,
    },
    {
      title: 'ddpm_fmnist_28.zip для №332',
      detail: 'Веса DDPM для №332. Fashion-MNIST — из storage\\datasets\\fashion\\raw; CIFAR-10 Python готовится отдельным блоком ниже.',
      command: fetch('L13', 'ddpm_fmnist_28.zip'),
      action: 'asset:ddpm_fmnist_28.zip',
      files: ['ddpm_fmnist_28.zip'],
      later: true,
    },
    {
      title: 'Репозиторий и кэш моделей',
      detail: 'gan-vae-pretrained-pytorch для №183 положите вручную в storage\\live\\L13\\gan-vae-pretrained-pytorch; HF-модели требуют локального кэша.',
      later: true,
    },
  ],
  // L14
  [
    {
      title: 'Ядро и библиотеки',
      detail: 'Первый пример — важность признаков линейной модели Boston: №21, №26, №29, №40. Нужны pandas, scikit-learn, matplotlib, seaborn, numpy.',
      command: ROLL,
      action: 'install:base',
      packages: ['pandas', 'scikit-learn', 'matplotlib', 'seaborn', 'numpy'],
    },
    {
      title: 'boston_dataset.csv вручную',
      detail: 'CSV Boston для №21, №56 и №162 положите вручную в storage\\live\\L14\\boston_dataset.csv.',
      files: ['boston_dataset.csv'],
    },
    {
      title: 'Библиотеки L14',
      detail: 'Shap, lime, captum, grad-cam, saliency, torch и torchvision для №159, №182, №235, №251, №284 и далее. Для №81 нужен кэш 20 newsgroups, для №182+ — кэш HF-моделей.',
      command: `${ROLL} l14`,
      action: 'install:l14',
      packages: ['torch', 'torchvision', 'timm', 'torchsummary', 'transformers', 'huggingface-hub', 'safetensors', 'tokenizers', 'sentencepiece', 'scikit-image', 'shap', 'lime', 'captum', 'grad-cam', 'saliency'],
      later: true,
    },
  ],
  // L15
  [
    {
      title: 'Ядро и gymnasium',
      detail: '№46–47 — среда MountainCar; нужен gymnasium. Видео №20 ниже необязательно для MountainCar.',
      command: `${ROLL} l15`,
      action: 'install:l15',
      packages: ['gymnasium'],
    },
    {
      title: 'Видео для №20',
      detail: 'Видео-демонстрация к вступлению; для MountainCar №46–47 необязательно — они работают независимо.',
      command: fetch('L15', 'rl_control_system.mp4'),
      action: 'asset:rl_control_system.mp4',
      files: ['rl_control_system.mp4'],
    },
    {
      title: 'Дополнения L15',
      detail: 'Torch для DQN №96+, MoviePy и Pillow для видео №279.',
      command: `${ROLL} l15`,
      action: 'install:l15',
      packages: ['torch', 'moviepy', 'pillow'],
      later: true,
    },
    {
      title: 'checkpoint.pth для №111–113',
      detail: 'Авторские веса для №111–113. checkpoint-cem.pth из №103–104 создаётся обучением.',
      command: fetch('L15', 'checkpoint.pth'),
      action: 'asset:checkpoint.pth',
      files: ['checkpoint.pth'],
      later: true,
    },
    {
      title: 'mdp.py, видео и ffmpeg',
      detail: 'mdp.py для №149 положите вручную в storage\\live\\L15\\mdp.py; setup_colab.sh не запускается. Для видео №279 нужен ffmpeg.',
      files: ['mdp.py'],
      later: true,
    },
  ],
]

export function lectureSetup(index: number): LectureSetupStep[] {
  return STEPS[index] ?? []
}
