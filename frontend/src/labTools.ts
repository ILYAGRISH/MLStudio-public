export type TopicId =
  | 'all'
  | 'classic'
  | 'data'
  | 'neural'
  | 'vision'
  | 'generative'
  | 'explain'
  | 'reinforcement'

export type GroupId =
  | 'classic'
  | 'data'
  | 'neural'
  | 'sequence'
  | 'vision'
  | 'representations'
  | 'generative'
  | 'explain'
  | 'reinforcement'

export type DiagramKind = 'knn' | 'tree' | 'linear' | 'gd'

export type ClassicCard = {
  id: string
  href: string
  title: string
  en: string
  lecture: string
  kind: string
  question: string
  diagram: DiagramKind
  keywords: string[]
}

export type LabTool = {
  id: string
  href: string
  title: string
  en?: string
  lecture: string
  hint: string
  keywords: string[]
}

export type LabGroup = {
  id: Exclude<GroupId, 'classic'>
  title: string
  lectures: string
  note: string
  keywords: string[]
  tools: LabTool[]
}

export type CatalogTopic = {
  id: TopicId
  label: string
  groups: GroupId[]
}

export type CatalogResult = {
  total: number
  classic: ClassicCard[]
  groups: { group: LabGroup; tools: LabTool[] }[]
}

export const classicGroup = {
  id: 'classic' as const,
  title: 'Классические методы',
  lectures: 'L01–L03',
}

export const classicCards: ClassicCard[] = [
  {
    id: 'knn',
    href: '#lab/knn',
    title: 'k-ближайших соседей',
    en: 'k-NN',
    lecture: 'L01',
    kind: 'Классификация',
    question: 'Почему ответ модели зависит от числа соседей k?',
    diagram: 'knn',
    keywords: [
      'knn',
      'k-nn',
      'k nearest neighbors',
      'nearest neighbors',
      'k ближайших соседей',
      'ближайшие соседи',
      'соседи',
      'классификация',
      'расстояние',
      'голосование',
      'neighbors',
    ],
  },
  {
    id: 'linear',
    href: '#lab/linear',
    title: 'Линейная регрессия',
    en: 'Linear Regression',
    lecture: 'L02',
    kind: 'Регрессия',
    question: 'Почему прямая не проходит точно через все точки?',
    diagram: 'linear',
    keywords: [
      'linear regression',
      'ols',
      'мнк',
      'метод наименьших квадратов',
      'прямая',
      'регрессия',
      'остатки',
    ],
  },
  {
    id: 'gd',
    href: '#lab/gd',
    title: 'Градиентный спуск',
    en: 'Gradient Descent',
    lecture: 'L02',
    kind: 'Регрессия',
    question: 'Почему важен размер шага обучения?',
    diagram: 'gd',
    keywords: [
      'gradient descent',
      'gd',
      'градиент',
      'шаг',
      'скорость обучения',
      'learning rate',
      'парабола',
      'минимум',
    ],
  },
  {
    id: 'tree',
    href: '#lab/tree',
    title: 'Дерево решений',
    en: 'Decision Tree',
    lecture: 'L03',
    kind: 'Классификация',
    question: 'Как глубина дерева меняет границу решения?',
    diagram: 'tree',
    keywords: [
      'tree',
      'decision tree',
      'дерево',
      'деревья решений',
      'глубина',
      'листья',
      'правила',
      'переобучение',
    ],
  },
]

export const labGroups: LabGroup[] = [
  {
    id: 'data',
    title: 'Анализ данных',
    lectures: 'L04',
    note: 'Кластеры, аномалии, дисбаланс классов, отбор признаков и проекции.',
    keywords: ['данные', 'анализ данных', 'табличные данные', 'таблицы', 'разведочный анализ'],
    tools: [
      {
        id: 'l04-kmeans',
        href: '#lab/l04/kmeans',
        title: 'K-Means',
        lecture: 'L04',
        hint: 'Кластеры и центроиды на плоскости',
        keywords: ['k-means', 'kmeans', 'кластеризация', 'кластеры', 'центроиды', 'k средних'],
      },
      {
        id: 'l04-dbscan',
        href: '#lab/l04/dbscan',
        title: 'DBSCAN',
        lecture: 'L04',
        hint: 'Плотность, радиус ε и шум',
        keywords: ['dbscan', 'плотность', 'кластеры', 'шум', 'eps', 'выбросы'],
      },
      {
        id: 'l04-isolation',
        href: '#lab/l04/isolation',
        title: 'Аномалии',
        en: 'Isolation Forest',
        lecture: 'L04',
        hint: 'Выбросы и доля аномалий',
        keywords: ['аномалии', 'выбросы', 'isolation forest', 'outliers', 'поиск аномалий'],
      },
      {
        id: 'l04-balance',
        href: '#lab/l04/balance',
        title: 'Баланс классов',
        en: 'Class Balance',
        lecture: 'L04',
        hint: 'Взвешивание и полнота редкого класса',
        keywords: ['дисбаланс', 'баланс классов', 'веса классов', 'class weight', 'imbalance', 'f1'],
      },
      {
        id: 'l04-selection',
        href: '#lab/l04/selection',
        title: 'Признаки',
        en: 'Feature Selection',
        lecture: 'L04',
        hint: 'F-оценка, корреляции и отбор',
        keywords: ['отбор признаков', 'признаки', 'feature selection', 'f-оценка', 'корреляции'],
      },
      {
        id: 'l04-pca',
        href: '#lab/l04/pca',
        title: 'PCA',
        lecture: 'L04',
        hint: 'Главные компоненты и дисперсия',
        keywords: [
          'pca',
          'главные компоненты',
          'principal components',
          'метод главных компонент',
          'дисперсия',
        ],
      },
      {
        id: 'l04-tsne',
        href: '#lab/l04/tsne',
        title: 't-SNE',
        lecture: 'L04',
        hint: 'Локальные соседства и перплексия',
        keywords: ['t-sne', 'tsne', 'снижение размерности', 'перплексия', 'визуализация'],
      },
      {
        id: 'l04-umap',
        href: '#lab/l04/umap',
        title: 'UMAP',
        lecture: 'L04',
        hint: 'Соседи, min_dist и структура',
        keywords: ['umap', 'снижение размерности', 'min_dist', 'соседи', 'визуализация'],
      },
    ],
  },
  {
    id: 'neural',
    title: 'Основы нейросетей и обучение',
    lectures: 'L05–L08',
    note: 'Перцептрон, свёртки, оптимизаторы и архитектуры CNN.',
    keywords: [
      'нейросети',
      'нейросеть',
      'нейронные сети',
      'нейронная сеть',
      'глубокое обучение',
      'deep learning',
    ],
    tools: [
      {
        id: 'l05-mlp',
        href: '#lab/l05',
        title: 'Нейронная сеть',
        en: 'MLP',
        lecture: 'L05',
        hint: 'Распознавание цифр MNIST',
        keywords: ['mlp', 'перцептрон', 'mnist', 'полносвязная сеть', 'цифры', 'классификация'],
      },
      {
        id: 'l06-conv',
        href: '#lab/l06',
        title: 'Свёртка по шагам',
        en: 'Convolution',
        lecture: 'L06',
        hint: 'Фильтр 3×3 и карты признаков',
        keywords: [
          'свертка',
          'сверточные сети',
          'convolution',
          'фильтр',
          'карты признаков',
          'cnn',
          'свёрточный слой',
        ],
      },
      {
        id: 'l06-cnn',
        href: '#lab/l06/cnn',
        title: 'Свёрточная сеть',
        en: 'CNN',
        lecture: 'L06',
        hint: 'Обучение LeNet на MNIST',
        keywords: [
          'cnn',
          'свертка',
          'сверточные сети',
          'свёрточная сеть',
          'lenet',
          'mnist',
          'обучение cnn',
          'convnet',
        ],
      },
      {
        id: 'l07-optimizers',
        href: '#lab/l07',
        title: 'Сравнение оптимизаторов',
        en: 'Optimizers',
        lecture: 'L07',
        hint: 'SGD, Momentum, Adam и другие',
        keywords: [
          'оптимизаторы',
          'optimizers',
          'sgd',
          'adam',
          'momentum',
          'rmsprop',
          'adagrad',
          'сравнение оптимизаторов',
        ],
      },
      {
        id: 'l07-training',
        href: '#lab/l07/training',
        title: 'Режимы обучения',
        en: 'Training',
        lecture: 'L07',
        hint: 'BatchNorm, Dropout и ранняя остановка',
        keywords: [
          'режимы обучения',
          'batch norm',
          'batchnorm',
          'dropout',
          'early stopping',
          'ранняя остановка',
          'learning rate',
          'расписание',
        ],
      },
      {
        id: 'l08-architectures',
        href: '#lab/l08',
        title: 'Архитектуры CNN',
        en: 'VGG · ResNet · Inception',
        lecture: 'L08',
        hint: 'Четыре сети: параметры и вычисления',
        keywords: [
          'архитектуры cnn',
          'vgg',
          'resnet',
          'resnext',
          'inception',
          'параметры',
          'вычисления',
          'свертка',
          'сверточные сети',
        ],
      },
      {
        id: 'l08-training',
        href: '#lab/l08/training/resnet/16',
        title: 'Обучение CNN-архитектур',
        en: 'Vision Training',
        lecture: 'L08',
        hint: 'VGG, Inception, ResNet и ResNeXt на MNIST',
        keywords: [
          'обучение cnn',
          'vgg',
          'resnet',
          'resnext',
          'inception',
          'vision',
          'архитектуры',
          'свертка',
          'сверточные сети',
        ],
      },
    ],
  },
  {
    id: 'sequence',
    title: 'Последовательности и текст',
    lectures: 'L09–L10',
    note: 'Память RNN, прогноз ряда, внимание и трансформеры.',
    keywords: [
      'последовательности',
      'текст',
      'рекуррентные сети',
      'трансформеры',
      'nlp',
      'обработка текста',
    ],
    tools: [
      {
        id: 'l09-rnn',
        href: '#lab/l09',
        title: 'Память RNN, LSTM и GRU',
        lecture: 'L09',
        hint: 'Как сеть сохраняет предыдущие шаги',
        keywords: ['rnn', 'lstm', 'gru', 'память', 'рекуррентные сети', 'ячейки rnn'],
      },
      {
        id: 'l09-forecast',
        href: '#lab/l09/forecast',
        title: 'Прогноз пассажиропотока',
        en: 'AirPassengers',
        lecture: 'L09',
        hint: 'RNN, GRU и LSTM на временном ряду',
        keywords: [
          'прогноз',
          'временной ряд',
          'airpassengers',
          'пассажиропоток',
          'forecast',
          'ряд',
        ],
      },
      {
        id: 'l09-text',
        href: '#lab/l09/text',
        title: 'Посимвольная генерация',
        en: 'Char-RNN',
        lecture: 'L09',
        hint: 'GRU продолжает ваш текст',
        keywords: ['генерация текста', 'char-rnn', 'посимвольная', 'gru', 'текст', 'символы'],
      },
      {
        id: 'l10-attention',
        href: '#lab/l10',
        title: 'Внимание трансформера',
        en: 'Self-Attention',
        lecture: 'L10',
        hint: 'Матрица внимания между словами',
        keywords: [
          'внимание',
          'attention',
          'self-attention',
          'трансформер',
          'transformer',
          'матрица внимания',
        ],
      },
      {
        id: 'l10-news',
        href: '#lab/l10/news',
        title: 'Классификация новостей',
        en: 'BBC News',
        lecture: 'L10',
        hint: 'Трансформер против TF-IDF',
        keywords: ['новости', 'bbc', 'классификация текста', 'tf-idf', 'transformer', 'трансформер'],
      },
      {
        id: 'l10-generation',
        href: '#lab/l10/generation',
        title: 'Стратегии генерации текста',
        en: 'Decoding',
        lecture: 'L10',
        hint: 'Жадный и лучевой поиск, выборка',
        keywords: [
          'генерация текста',
          'декодирование',
          'decoding',
          'beam search',
          'лучевой поиск',
          'жадный поиск',
          'выборка',
        ],
      },
      {
        id: 'l10-vit',
        href: '#lab/l10/vit',
        title: 'Vision Transformer',
        en: 'ViT',
        lecture: 'L10',
        hint: 'Патчи, токены и внимание',
        keywords: ['vit', 'vision transformer', 'патчи', 'токены', 'внимание', 'изображения'],
      },
    ],
  },
  {
    id: 'vision',
    title: 'Компьютерное зрение',
    lectures: 'L11',
    note: 'Маски, рамки, увеличение карт признаков и разбор фотографий.',
    keywords: ['зрение', 'компьютерное зрение', 'изображения', 'computer vision', 'cv'],
    tools: [
      {
        id: 'l11-segmentation',
        href: '#lab/l11',
        title: 'Сегментация: маски и метрики',
        en: 'Segmentation',
        lecture: 'L11',
        hint: 'IoU, Dice и ручные маски',
        keywords: ['сегментация', 'маски', 'iou', 'dice', 'u-net', 'unet', 'метрики'],
      },
      {
        id: 'l11-detection',
        href: '#lab/l11/detection',
        title: 'Детекция: IoU, NMS и AP',
        en: 'Detection',
        lecture: 'L11',
        hint: 'Рамки, NMS и PR-кривая',
        keywords: [
          'детекция',
          'детектирование',
          'рамки',
          'nms',
          'ap',
          'object detection',
          'pr-кривая',
        ],
      },
      {
        id: 'l11-upsampling',
        href: '#lab/l11/upsampling',
        title: 'Upsampling',
        lecture: 'L11',
        hint: 'Nearest, bilinear, MaxUnpool и ConvTranspose',
        keywords: [
          'upsampling',
          'апсемплинг',
          'увеличение карт',
          'fpn',
          'maxunpool',
          'bilinear',
          'convtranspose',
          'nearest',
        ],
      },
      {
        id: 'l11-photo',
        href: '#lab/l11/photo',
        title: 'Mask R-CNN: маски объектов',
        lecture: 'L11',
        hint: 'Разбор фото COCO или своего снимка',
        keywords: [
          'mask r-cnn',
          'маски',
          'фото',
          'coco',
          'детекция',
          'сегментация',
          'своё фото',
        ],
      },
    ],
  },
  {
    id: 'representations',
    title: 'Обучение представлений',
    lectures: 'L12',
    note: 'Поиск по сходству, CLIP и автоэнкодеры.',
    keywords: [
      'представления',
      'обучение представлений',
      'эмбеддинги',
      'поиск по сходству',
      'representation learning',
      'embeddings',
    ],
    tools: [
      {
        id: 'l12-metric',
        href: '#lab/l12',
        title: 'Metric learning',
        lecture: 'L12',
        hint: 'Поиск по сходству и триплеты',
        keywords: [
          'metric learning',
          'поиск по сходству',
          'триплеты',
          'triplet loss',
          'эмбеддинги',
          'сходство',
        ],
      },
      {
        id: 'l12-clip',
        href: '#lab/l12/clip',
        title: 'CLIP: фото и текст',
        lecture: 'L12',
        hint: 'Сопоставление изображений и подписей',
        keywords: ['clip', 'фото и текст', 'zero-shot', 'подписи', 'изображения и текст'],
      },
      {
        id: 'l12-ae',
        href: '#lab/l12/ae',
        title: 'Автоэнкодер',
        en: 'Autoencoder',
        lecture: 'L12',
        hint: 'Сжатие и восстановление цифр MNIST',
        keywords: [
          'автоэнкодер',
          'автоэнкодеры',
          'autoencoder',
          'ae',
          'сжатие',
          'восстановление',
          'mnist',
          'латентный код',
        ],
      },
      {
        id: 'l12-vae',
        href: '#lab/l12/vae',
        title: 'Вариационный автоэнкодер',
        en: 'VAE',
        lecture: 'L12',
        hint: 'Распределение в латентном пространстве',
        keywords: [
          'vae',
          'вариационный автоэнкодер',
          'автоэнкодеры',
          'латентное пространство',
          'kl',
          'реконструкция',
        ],
      },
      {
        id: 'l12-cvae',
        href: '#lab/l12/cvae',
        title: 'Условный автоэнкодер',
        en: 'CVAE',
        lecture: 'L12',
        hint: 'Генерация цифры по метке класса',
        keywords: [
          'cvae',
          'условный автоэнкодер',
          'автоэнкодеры',
          'условие',
          'метка класса',
          'латент',
        ],
      },
    ],
  },
  {
    id: 'generative',
    title: 'Генеративные модели',
    lectures: 'L13–L13.1',
    note: 'GAN, метрики качества, диффузия и работа со своими изображениями.',
    keywords: ['генерация', 'генеративные модели', 'generative models', 'generative'],
    tools: [
      {
        id: 'l13-gan-parabola',
        href: '#lab/l13',
        title: 'GAN на параболе',
        lecture: 'L13',
        hint: 'Генератор учится повторять точки параболы',
        keywords: ['gan', 'парабола', 'состязательная сеть', 'генератор', 'дискриминатор'],
      },
      {
        id: 'l13-gan-fashion',
        href: '#lab/l13/gan',
        title: 'Генерация одежды с GAN',
        en: 'DCGAN · cGAN',
        lecture: 'L13',
        hint: 'Fashion-MNIST: обычный и условный GAN',
        keywords: ['gan', 'dcgan', 'cgan', 'одежда', 'fashion-mnist', 'генерация одежды'],
      },
      {
        id: 'l13-metrics',
        href: '#lab/l13/metrics',
        title: 'IS и FID',
        lecture: 'L13',
        hint: 'Как измерить качество генерации',
        keywords: ['is', 'fid', 'inception score', 'метрики', 'качество генерации', 'оценка'],
      },
      {
        id: 'l13-diffusion',
        href: '#lab/l13/diffusion',
        title: 'Диффузия',
        en: 'Diffusion',
        lecture: 'L13',
        hint: 'Как шум превращается в изображение',
        keywords: ['диффузия', 'diffusion', 'шум', 'ddpm', 'шаги зашумления'],
      },
      {
        id: 'l13-ddpm',
        href: '#lab/l13/ddpm',
        title: 'Обучить DDPM',
        lecture: 'L13',
        hint: 'Диффузионная модель на Fashion-MNIST',
        keywords: ['ddpm', 'диффузия', 'fashion-mnist', 'обучение', 'unet', 'шум'],
      },
      {
        id: 'l13-images',
        href: '#lab/l13/images',
        title: 'Свои изображения',
        en: 'LoRA · DDPM',
        lecture: 'L13.1',
        hint: 'Обучение на своём наборе изображений',
        keywords: [
          'l13.1',
          'свои изображения',
          'lora',
          'stable diffusion',
          'dcgan',
          'vae',
          'ddpm',
          'свой датасет',
          'custom images',
          'дообучение',
        ],
      },
      {
        id: 'l13-prompt',
        href: '#lab/l13/prompt',
        title: 'Текст → PNG',
        en: 'Stable Diffusion',
        lecture: 'L13.1',
        hint: 'Генерация изображения по описанию',
        keywords: [
          'l13.1',
          'текст в изображение',
          'text-to-image',
          'txt2img',
          'stable diffusion',
          'png',
          'промпт',
          'prompt',
        ],
      },
    ],
  },
  {
    id: 'explain',
    title: 'Объяснимость моделей',
    lectures: 'L14',
    note: 'Важность признаков, SHAP, LIME и градиентные карты.',
    keywords: ['объяснимость', 'объяснение', 'интерпретация', 'explainability', 'xai'],
    tools: [
      {
        id: 'l14-shap',
        href: '#lab/l14',
        title: 'Важность признаков и SHAP',
        en: 'Explainability',
        lecture: 'L14',
        hint: 'Коэффициенты, перестановки и вклад признаков',
        keywords: [
          'shap',
          'важность признаков',
          'feature importance',
          'перестановки',
          'коэффициенты',
          'табличные модели',
          'объяснимость',
        ],
      },
      {
        id: 'l14-lime',
        href: '#lab/l14/perturbation',
        title: 'LIME · локальный суррогат',
        en: 'Perturbation',
        lecture: 'L14',
        hint: 'Перестановки признаков вокруг одного объекта',
        keywords: [
          'lime',
          'перестановки',
          'perturbation',
          'локальные объяснения',
          'суррогат',
          'ice',
        ],
      },
      {
        id: 'l14-gradients',
        href: '#lab/l14/gradients',
        title: 'Градиентные методы',
        en: 'Saliency · Grad-CAM',
        lecture: 'L14',
        hint: 'Saliency, Grad-CAM и Integrated Gradients',
        keywords: [
          'градиентные методы',
          'saliency',
          'smoothgrad',
          'integrated gradients',
          'grad-cam',
          'карты атрибуции',
          'resnet',
        ],
      },
    ],
  },
  {
    id: 'reinforcement',
    title: 'Обучение с подкреплением',
    lectures: 'L15',
    note: 'Многорукие бандиты, MDP-лабиринт и обучение CartPole.',
    keywords: ['подкрепление', 'обучение с подкреплением', 'reinforcement learning', 'rl'],
    tools: [
      {
        id: 'l15-bandits',
        href: '#lab/l15',
        title: 'Многорукие бандиты',
        en: 'Bandits',
        lecture: 'L15',
        hint: 'Исследование, использование и сожаление',
        keywords: [
          'бандиты',
          'многорукие бандиты',
          'bandit',
          'multi-armed bandit',
          'исследование',
          'сожаление',
          'softmax',
          'epsilon',
        ],
      },
      {
        id: 'l15-mdp',
        href: '#lab/l15/mdp',
        title: 'MDP-лабиринт',
        en: 'Q-learning',
        lecture: 'L15',
        hint: 'Ценности состояний, политика и уравнение Беллмана',
        keywords: [
          'mdp',
          'лабиринт',
          'q-learning',
          'value iteration',
          'policy iteration',
          'беллман',
          'bellman',
          'политика',
        ],
      },
      {
        id: 'l15-cartpole',
        href: '#lab/l15/cartpole',
        title: 'CartPole',
        en: 'DQN · CEM',
        lecture: 'L15',
        hint: 'Балансировка маятника на тележке',
        keywords: ['cartpole', 'маятник', 'тележка', 'dqn', 'cem', 'управление', 'усиление'],
      },
    ],
  },
]

export const topics: CatalogTopic[] = [
  {
    id: 'all',
    label: 'Все темы',
    groups: [
      'classic',
      'data',
      'neural',
      'sequence',
      'vision',
      'representations',
      'generative',
      'explain',
      'reinforcement',
    ],
  },
  { id: 'classic', label: 'Классика', groups: ['classic'] },
  { id: 'data', label: 'Анализ данных', groups: ['data'] },
  { id: 'neural', label: 'Нейросети', groups: ['neural', 'sequence'] },
  { id: 'vision', label: 'Зрение', groups: ['vision', 'representations'] },
  { id: 'generative', label: 'Генерация', groups: ['generative'] },
  { id: 'explain', label: 'Объяснимость', groups: ['explain'] },
  { id: 'reinforcement', label: 'Подкрепление', groups: ['reinforcement'] },
]

const CLASSIC_WORDS = 'классические методы классика машинное обучение основы ml'

function normalize(value: string): string {
  return value.toLowerCase().replace(/ё/g, 'е')
}

function tokenize(query: string): string[] {
  return normalize(query)
    .split(/[\s,;]+/)
    .map((raw) => {
      const token = raw.replace(/^[«»"'().:!?]+|[«»"'().:!?]+$/g, '')
      if (!token) return ''
      if (/^л\d/.test(token)) {
        return token.replace(/^л/, 'l').replace(/^l(\d)(\.\d+)?$/, 'l0$1$2')
      }
      return token.replace(/^l(\d)(\.\d+)?$/, 'l0$1$2')
    })
    .filter(Boolean)
}

function haystack(parts: (string | undefined)[]): string {
  return normalize(parts.filter(Boolean).join(' '))
}

function matches(text: string, tokens: string[]): boolean {
  return tokens.every((token) => text.includes(token))
}

function classicText(card: ClassicCard): string {
  return haystack([
    CLASSIC_WORDS,
    card.title,
    card.en,
    card.lecture,
    card.kind,
    card.question,
    ...card.keywords,
  ])
}

function toolText(group: LabGroup, tool: LabTool): string {
  return haystack([
    group.title,
    ...group.keywords,
    tool.title,
    tool.en,
    tool.lecture,
    tool.hint,
    ...tool.keywords,
  ])
}

export function filterCatalog(query: string, topic: TopicId): CatalogResult {
  const activeTopic = topics.find((item) => item.id === topic) ?? topics[0]
  const visible = new Set<GroupId>(activeTopic.groups)
  const tokens = tokenize(query)

  const classic = visible.has('classic')
    ? classicCards.filter((card) => matches(classicText(card), tokens))
    : []

  const groups: CatalogResult['groups'] = []
  for (const group of labGroups) {
    if (!visible.has(group.id)) continue
    const tools = group.tools.filter((tool) => matches(toolText(group, tool), tokens))
    if (tools.length) groups.push({ group, tools })
  }

  return {
    total: classic.length + groups.reduce((sum, item) => sum + item.tools.length, 0),
    classic,
    groups,
  }
}

export function topicCount(topic: TopicId): number {
  const activeTopic = topics.find((item) => item.id === topic) ?? topics[0]
  const visible = new Set<GroupId>(activeTopic.groups)
  let count = visible.has('classic') ? classicCards.length : 0
  for (const group of labGroups) {
    if (visible.has(group.id)) count += group.tools.length
  }
  return count
}

export const catalogSize = topicCount('all')

export type LabNavTool = {
  id: string
  path: string
  href: string
  title: string
  navTitle: string
  modeTitle: string
  lecture: string
  group: GroupId
  groupTitle: string
  topic: TopicId
  theory: string
  exercises: string
  history: boolean
  historyTool?: string
  modeGroup: string
  hint: string
  en?: string
  keywords: string[]
}

type NavMeta = {
  theory: string
  exercises: string
  history?: boolean
  historyTool?: string
  modeGroup: string
  navTitle?: string
  modeTitle?: string
}

const NAV_META: Record<string, NavMeta> = {
  'lab/knn': {
    theory: 'course/0/7',
    exercises: 'course/exercises/l01',
    history: true,
    modeGroup: 'classic',
    navTitle: 'Метод k-ближайших соседей',
    modeTitle: 'k-NN',
  },
  'lab/linear': {
    theory: 'course/1/1',
    exercises: 'course/exercises/prediction',
    history: true,
    modeGroup: 'classic',
    navTitle: 'Линейная регрессия',
    modeTitle: 'Линейная',
  },
  'lab/gd': {
    theory: 'course/1/2',
    exercises: 'course/exercises/descent',
    history: true,
    modeGroup: 'classic',
    navTitle: 'Градиентный спуск',
    modeTitle: 'GD',
  },
  'lab/tree': {
    theory: 'course/2/1',
    exercises: 'course/exercises/l03',
    history: true,
    modeGroup: 'classic',
    navTitle: 'Дерево решений',
    modeTitle: 'Дерево',
  },
  'lab/l04/kmeans': {
    theory: 'course/3/1',
    exercises: 'course/exercises/moons',
    modeGroup: 'l04',
    modeTitle: 'K-Means',
  },
  'lab/l04/dbscan': {
    theory: 'course/3/1',
    exercises: 'course/exercises/moons',
    modeGroup: 'l04',
    modeTitle: 'DBSCAN',
  },
  'lab/l04/isolation': {
    theory: 'course/3/0',
    exercises: 'course/exercises/outliers',
    modeGroup: 'l04',
    modeTitle: 'Аномалии',
  },
  'lab/l04/balance': {
    theory: 'course/3/0',
    exercises: 'course/exercises/balance',
    modeGroup: 'l04',
    modeTitle: 'Баланс',
  },
  'lab/l04/selection': {
    theory: 'course/3/5',
    exercises: 'course/exercises/l04',
    modeGroup: 'l04',
    modeTitle: 'Признаки',
  },
  'lab/l04/pca': {
    theory: 'course/3/6',
    exercises: 'course/exercises/pca',
    modeGroup: 'l04',
    modeTitle: 'PCA',
  },
  'lab/l04/tsne': {
    theory: 'course/3/6',
    exercises: 'course/exercises/pca',
    modeGroup: 'l04',
    modeTitle: 't-SNE',
  },
  'lab/l04/umap': {
    theory: 'course/3/6',
    exercises: 'course/exercises/pca',
    modeGroup: 'l04',
    modeTitle: 'UMAP',
  },
  'lab/l05': {
    theory: 'course/4/3',
    exercises: 'course/exercises/l05',
    history: true,
    modeGroup: 'l05',
    modeTitle: 'MLP',
  },
  'lab/l06': {
    theory: 'course/5/1',
    exercises: 'course/exercises/l06',
    modeGroup: 'l06',
    modeTitle: 'Свёртка',
  },
  'lab/l06/cnn': {
    theory: 'course/5/2',
    exercises: 'course/exercises/l06',
    history: true,
    modeGroup: 'l06',
    modeTitle: 'CNN',
  },
  'lab/l07': {
    theory: 'course/6/7',
    exercises: 'course/exercises/l07',
    modeGroup: 'l07',
    modeTitle: 'Оптимизаторы',
  },
  'lab/l07/training': {
    theory: 'course/6/8',
    exercises: 'course/exercises/l07',
    history: true,
    modeGroup: 'l07',
    modeTitle: 'Режимы обучения',
  },
  'lab/l08': {
    theory: 'course/7/8',
    exercises: 'course/exercises/l08',
    history: true,
    historyTool: 'lab/l08',
    modeGroup: 'l08',
    modeTitle: 'Архитектуры',
  },
  'lab/l08/training': {
    theory: 'course/7/8',
    exercises: 'course/exercises/l08',
    history: true,
    historyTool: 'lab/l08',
    modeGroup: 'l08',
    modeTitle: 'Обучение CNN',
  },
  'lab/l09': {
    theory: 'course/8/2',
    exercises: 'course/exercises/l09',
    modeGroup: 'l09',
    modeTitle: 'RNN',
  },
  'lab/l09/forecast': {
    theory: 'course/8/2',
    exercises: 'course/exercises/l09',
    history: true,
    modeGroup: 'l09',
    modeTitle: 'Прогноз',
  },
  'lab/l09/text': {
    theory: 'course/8/4',
    exercises: 'course/exercises/l09',
    history: true,
    modeGroup: 'l09',
    modeTitle: 'Текст',
  },
  'lab/l10': {
    theory: 'course/9/2',
    exercises: 'course/exercises/l10',
    modeGroup: 'l10',
    modeTitle: 'Внимание',
  },
  'lab/l10/news': {
    theory: 'course/9/3',
    exercises: 'course/exercises/l10',
    history: true,
    modeGroup: 'l10',
    modeTitle: 'Новости',
  },
  'lab/l10/generation': {
    theory: 'course/9/4',
    exercises: 'course/exercises/l10',
    modeGroup: 'l10',
    modeTitle: 'Генерация',
  },
  'lab/l10/vit': {
    theory: 'course/9/5',
    exercises: 'course/exercises/l10',
    modeGroup: 'l10',
    modeTitle: 'ViT',
  },
  'lab/l11': {
    theory: 'course/10/1',
    exercises: 'course/exercises/l11',
    modeGroup: 'l11',
    modeTitle: 'Сегментация',
  },
  'lab/l11/detection': {
    theory: 'course/10/2',
    exercises: 'course/exercises/l11',
    modeGroup: 'l11',
    modeTitle: 'Детекция',
  },
  'lab/l11/upsampling': {
    theory: 'course/10/1',
    exercises: 'course/exercises/l11',
    modeGroup: 'l11',
    modeTitle: 'Upsampling',
  },
  'lab/l11/photo': {
    theory: 'course/10/3',
    exercises: 'course/exercises/l11',
    modeGroup: 'l11',
    modeTitle: 'Mask R-CNN',
  },
  'lab/l12': {
    theory: 'course/11/1',
    exercises: 'course/exercises/l12',
    modeGroup: 'l12',
    modeTitle: 'Metric learning',
  },
  'lab/l12/clip': {
    theory: 'course/11/1',
    exercises: 'course/exercises/l12',
    modeGroup: 'l12',
    modeTitle: 'CLIP',
  },
  'lab/l12/ae': {
    theory: 'course/11/2',
    exercises: 'course/exercises/l12',
    history: true,
    modeGroup: 'l12',
    modeTitle: 'AE',
  },
  'lab/l12/vae': {
    theory: 'course/11/3',
    exercises: 'course/exercises/l12',
    history: true,
    modeGroup: 'l12',
    modeTitle: 'VAE',
  },
  'lab/l12/cvae': {
    theory: 'course/11/4',
    exercises: 'course/exercises/l12',
    history: true,
    modeGroup: 'l12',
    modeTitle: 'CVAE',
  },
  'lab/l13': {
    theory: 'course/12/2',
    exercises: 'course/exercises/l13',
    modeGroup: 'l13',
    modeTitle: 'GAN',
  },
  'lab/l13/gan': {
    theory: 'course/12/2',
    exercises: 'course/exercises/l13',
    history: true,
    modeGroup: 'l13',
    modeTitle: 'DCGAN · cGAN',
  },
  'lab/l13/metrics': {
    theory: 'course/12/2',
    exercises: 'course/exercises/l13',
    modeGroup: 'l13',
    modeTitle: 'IS и FID',
  },
  'lab/l13/diffusion': {
    theory: 'course/12/3',
    exercises: 'course/exercises/l13',
    modeGroup: 'l13',
    modeTitle: 'Диффузия',
  },
  'lab/l13/ddpm': {
    theory: 'course/12/3',
    exercises: 'course/exercises/l13',
    history: true,
    modeGroup: 'l13',
    modeTitle: 'DDPM',
  },
  'lab/l13/images': {
    theory: 'course/12/3',
    exercises: 'course/exercises/l13',
    history: true,
    modeGroup: 'l13',
    modeTitle: 'Свои изображения',
  },
  'lab/l13/prompt': {
    theory: 'course/12/3',
    exercises: 'course/exercises/l13',
    history: true,
    historyTool: 'lab/l13/images',
    modeGroup: 'l13',
    modeTitle: 'Текст → PNG',
  },
  'lab/l14': {
    theory: 'course/13/0',
    exercises: 'course/exercises/l14',
    modeGroup: 'l14',
    modeTitle: 'SHAP',
  },
  'lab/l14/perturbation': {
    theory: 'course/13/0',
    exercises: 'course/exercises/l14',
    modeGroup: 'l14',
    modeTitle: 'LIME',
  },
  'lab/l14/gradients': {
    theory: 'course/13/0',
    exercises: 'course/exercises/l14',
    modeGroup: 'l14',
    modeTitle: 'Градиенты',
  },
  'lab/l15': {
    theory: 'course/14/0',
    exercises: 'course/exercises/l15',
    modeGroup: 'l15',
    modeTitle: 'Бандиты',
  },
  'lab/l15/mdp': {
    theory: 'course/14/0',
    exercises: 'course/exercises/l15',
    modeGroup: 'l15',
    modeTitle: 'MDP',
  },
  'lab/l15/cartpole': {
    theory: 'course/14/0',
    exercises: 'course/exercises/l15',
    history: true,
    modeGroup: 'l15',
    modeTitle: 'CartPole',
  },
}

const TOPIC_BY_GROUP: Record<GroupId, TopicId> = {
  classic: 'classic',
  data: 'data',
  neural: 'neural',
  sequence: 'neural',
  vision: 'vision',
  representations: 'vision',
  generative: 'generative',
  explain: 'explain',
  reinforcement: 'reinforcement',
}

export function toolPathFromHref(href: string): string {
  return href.replace(/^#/, '').split('?')[0].replace(/\/+$/, '')
}

function navTool(
  entry: ClassicCard | LabTool,
  group: GroupId,
  groupTitle: string,
): LabNavTool | undefined {
  const rawPath = toolPathFromHref(entry.href)
  const path = rawPath.startsWith('lab/l08/training/') ? 'lab/l08/training' : rawPath
  const meta = NAV_META[path]
  if (!meta) return undefined
  const hint = 'hint' in entry ? entry.hint : entry.question
  return {
    id: entry.id,
    path,
    href: '#' + path,
    title: entry.title,
    navTitle: meta.navTitle ?? entry.title,
    modeTitle: meta.modeTitle ?? entry.title,
    lecture: entry.lecture,
    group,
    groupTitle,
    topic: TOPIC_BY_GROUP[group],
    theory: meta.theory,
    exercises: meta.exercises,
    history: Boolean(meta.history),
    historyTool: meta.historyTool,
    modeGroup: meta.modeGroup,
    hint,
    en: entry.en,
    keywords: entry.keywords,
  }
}

export const labNavTools: LabNavTool[] = [
  ...classicCards
    .map((card) => navTool(card, 'classic', classicGroup.title))
    .filter((tool): tool is LabNavTool => Boolean(tool)),
  ...labGroups.flatMap((group) =>
    group.tools
      .map((tool) => navTool(tool, group.id, group.title))
      .filter((tool): tool is LabNavTool => Boolean(tool)),
  ),
]

const LAB_NAV_BY_PATH = new Map(labNavTools.map((tool) => [tool.path, tool]))
const LAB_NAV_BY_ID = new Map(labNavTools.map((tool) => [tool.id, tool]))
const LAB_NAV_BY_MODE = new Map<string, LabNavTool[]>()
for (const tool of labNavTools) {
  const group = LAB_NAV_BY_MODE.get(tool.modeGroup) ?? []
  group.push(tool)
  LAB_NAV_BY_MODE.set(tool.modeGroup, group)
}
const LONGEST_FIRST = [...labNavTools].sort((a, b) => b.path.length - a.path.length)

export function labNavById(id: string): LabNavTool | undefined {
  return LAB_NAV_BY_ID.get(id)
}

export function findLabTool(path: string): LabNavTool | undefined {
  const clean = path.replace(/^#/, '').split('?')[0].replace(/\/+$/, '')
  if (!clean || clean === 'lab') return undefined
  if (clean === 'lab/l04') return LAB_NAV_BY_PATH.get('lab/l04/dbscan')
  if (clean === 'lab/l15/bandit' || clean === 'lab/l15/bandits') {
    return LAB_NAV_BY_PATH.get('lab/l15')
  }
  const exact = LAB_NAV_BY_PATH.get(clean)
  if (exact) return exact
  return LONGEST_FIRST.find((tool) => {
    if (!clean.startsWith(tool.path + '/')) return false
    return tool.path.startsWith('lab/l04/') || tool.path === 'lab/l08/training'
  })
}

export function labModesFor(tool: LabNavTool): LabNavTool[] {
  return LAB_NAV_BY_MODE.get(tool.modeGroup) ?? [tool]
}

export function labModePath(tool: LabNavTool, currentPath: string, currentRoute = ''): string {
  if (tool.path.startsWith('lab/l04/') && currentPath.startsWith('lab/l04/')) {
    const rest = currentPath.split('/')
    if (rest.length > 3) return tool.path + '/' + rest.slice(3).join('/')
  }
  if (tool.path === 'lab/l08/training' && currentPath.startsWith('lab/l08/training/')) {
    return tool.path + currentPath.slice('lab/l08/training'.length)
  }
  if (tool.modeGroup === 'classic') {
    const index = currentRoute.indexOf('?')
    if (index >= 0) {
      const dataset = new URLSearchParams(currentRoute.slice(index + 1)).get('dataset')
      if (dataset) return tool.path + '?dataset=' + encodeURIComponent(dataset)
    }
  }
  return tool.path
}

export function topicLabelOf(tool: LabNavTool): string {
  if (tool.group === 'classic') return classicGroup.title
  return labGroups.find((group) => group.id === tool.group)?.title ?? tool.groupTitle
}
