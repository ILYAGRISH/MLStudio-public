export type HardwareTier = {
  cpu: number
  ram: number
  vram: number
  disk: number
}

export type LectureHardware = {
  id: string
  minimal: HardwareTier
  recommended: HardwareTier
  gpuMode: 'none' | 'optional' | 'recommended'
  firstCpu: string
  heavy: string
  note?: string
}

export const READ_ONLY_HARDWARE = {
  minimal: { cpu: 2, ram: 4, vram: 0, disk: 2 },
  recommended: { cpu: 4, ram: 8, vram: 0, disk: 4 },
} as const

export const LECTURE_HARDWARE: Record<string, LectureHardware> = {
  L01: {
    id: 'L01',
    minimal: { cpu: 2, ram: 4, vram: 0, disk: 4 },
    recommended: { cpu: 4, ram: 8, vram: 0, disk: 6 },
    gpuMode: 'none',
    firstCpu: 'load_wine и kNN (№122, 149); небольшие переборы k и поиск (№154, 213, 228)',
    heavy: 'тяжёлых тренировок нет; самые заметные — RandomizedSearchCV на 1000 объектах (№228)',
  },
  L02: {
    id: 'L02',
    minimal: { cpu: 2, ram: 4, vram: 0, disk: 4 },
    recommended: { cpu: 4, ram: 8, vram: 0, disk: 6 },
    gpuMode: 'none',
    firstCpu: 'линейная регрессия на student_scores (№45)',
    heavy: 'тяжёлых тренировок нет; логистическая регрессия, SVC и полиномиальные модели (№231, 304, 399, 401)',
  },
  L03: {
    id: 'L03',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 0, disk: 12 },
    gpuMode: 'none',
    firstCpu: 'деревья на iris и GridSearchCV на heart (№51–53, 129)',
    heavy: 'CPU-ансамбли XGBoost/LightGBM/CatBoost (№316–359), Optuna (№349) и TabNet 68 эпох (№419–421); GPU не обязателен',
  },
  L04: {
    id: 'L04',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 0, disk: 14 },
    gpuMode: 'none',
    firstCpu: 'sklearn-демо, OneClassSVM и RandomForest на небольших таблицах (№10, 45, 81)',
    heavy: 'PCA/t-SNE/UMAP на scRNAseq (№423, 453–454, 510, 529); при больших матрицах RAM может понадобиться больше 8 ГБ',
    note: 'Число строк scRNAseq зависит от исходной матрицы; 8 ГБ RAM — нижняя оценка.',
  },
  L05: {
    id: 'L05',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 6 },
    recommended: { cpu: 8, ram: 16, vram: 0, disk: 10 },
    gpuMode: 'none',
    firstCpu: 'тензоры, autograd и учебный цикл на 4 точках (№110, 140, 160)',
    heavy: 'MNIST-MLP 10 эпох, batch 64 (№314–422); комфортно на CPU',
  },
  L06: {
    id: 'L06',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 4, disk: 12 },
    gpuMode: 'optional',
    firstCpu: 'загрузка 2layer.pt и свёртки на маленьких изображениях (№12–14, 65–67)',
    heavy: 'AlexNet-эмбеддинги CIFAR-10 (№287–297) и GCN Cora (№473–475); в №289 AlexNet по умолчанию считается на CPU, CIFAR-10 для torchvision готовится отдельно',
    note: 'Наличие GPU само по себе не ускоряет №289: нужны совместимая установка PyTorch и перенос модели и данных в код.',
  },
  L07: {
    id: 'L07',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 6, disk: 12 },
    gpuMode: 'optional',
    firstCpu: 'загрузка MNIST и первый MLP на 5 эпох (№10, 17)',
    heavy: 'серия коротких MNIST-обучений (№21–389) и оценка CIFAR model soup (№417–450); обучение в №428 в исходнике закомментировано',
  },
  L08: {
    id: 'L08',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 6, disk: 12 },
    gpuMode: 'optional',
    firstCpu: 'AlexNet summary на CPU и небольшие свёртки (№29–30, 52)',
    heavy: 'AlexNet на 512 картинках CIFAR-10, 5+3 эпохи (№228–237), и бенчмарк свёрток (№137); CIFAR-10 для torchvision готовится отдельно',
  },
  L09: {
    id: 'L09',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 4, disk: 12 },
    gpuMode: 'optional',
    firstCpu: 'учебные RNN на маленьких тензорах (№93, 99)',
    heavy: 'GloVe 347 МБ (№267–291) расходует RAM; char-RNN 800 эпох (№320–344); seq2seq в №383 — инференс, обучение закомментировано',
  },
  L10: {
    id: 'L10',
    minimal: { cpu: 4, ram: 16, vram: 0, disk: 15 },
    recommended: { cpu: 8, ram: 32, vram: 12, disk: 25 },
    gpuMode: 'recommended',
    firstCpu: 'лёгкие HF-pipeline и rubert-tiny2 (№172, 200)',
    heavy: 'rugpt3large (№282), BERT/MRPC 1 эпоха (№163), rugpt3small 200 эпох (№316), DeiT-384 1 эпоха (№414); обучение seq2seq (№42) и IMDB (№262) закомментировано',
    note: 'Для крупных моделей и DeiT-384 мощный GPU рекомендован; минимум подходит не для всех ячеек.',
  },
  L11: {
    id: 'L11',
    minimal: { cpu: 8, ram: 16, vram: 0, disk: 11 },
    recommended: { cpu: 8, ram: 32, vram: 12, disk: 16 },
    gpuMode: 'recommended',
    firstCpu: 'COCO-аннотации и FCN-ResNet50 на одном изображении (№13, 138–144)',
    heavy: 'SAM ViT-H 2,56 ГБ весов (№515–527), OWLv2 (№487–500), Mask R-CNN (№456–458); для SAM мощный GPU рекомендован, CPU-путь есть',
  },
  L12: {
    id: 'L12',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 6 },
    recommended: { cpu: 8, ram: 16, vram: 6, disk: 11 },
    gpuMode: 'optional',
    firstCpu: 'AlexNet/triplet loss на тензорах (№47, 65–67)',
    heavy: 'Siamese ResNet18 20 эпох (№78–91), CLIP ViT-B/32 на CPU (№116), шесть MNIST AE/VAE/CVAE (№170–324)',
    note: 'CLIP в №116 явно закреплён на CPU (device="cpu").',
  },
  L13: {
    id: 'L13',
    minimal: { cpu: 8, ram: 16, vram: 0, disk: 12 },
    recommended: { cpu: 8, ram: 32, vram: 12, disk: 20 },
    gpuMode: 'recommended',
    firstCpu: '2D-распределения и наивный генератор (№19–57)',
    heavy: 'DDPM-cat-256 (№264, 291) и Stable Diffusion 1.5 (№364, 367): мощный GPU рекомендован; обучение DDPM в №330 в исходнике закомментировано',
    note: 'В №186 ngpu=1 — особая настройка DCGAN, не доказательство обязательности GPU для всей лекции. Для DDPM 256×256 и Stable Diffusion наличие мощного GPU рекомендовано; CPU-путь формально есть, но медленный.',
  },
  L14: {
    id: 'L14',
    minimal: { cpu: 4, ram: 8, vram: 0, disk: 7 },
    recommended: { cpu: 8, ram: 16, vram: 6, disk: 12 },
    gpuMode: 'optional',
    firstCpu: 'линейная регрессия и RandomForest на Boston-аналоге (№26, 40)',
    heavy: 'LIME на 1000 изображений (№121), SHAP для opus-mt-en-ru (№184–193), IntegratedGradients 200 шагов (№253); GPU опционален',
  },
  L15: {
    id: 'L15',
    minimal: { cpu: 2, ram: 4, vram: 0, disk: 5 },
    recommended: { cpu: 4, ram: 8, vram: 0, disk: 8 },
    gpuMode: 'none',
    firstCpu: 'MountainCar и bandit-агенты (№47–88)',
    heavy: 'DQN на CartPole 500 эпизодов (№271–275) и рендер видео (№279); GPU не нужен',
  },
}

export function hardwareForLecture(index: number): LectureHardware | undefined {
  return LECTURE_HARDWARE[`L${String(index + 1).padStart(2, '0')}`]
}
