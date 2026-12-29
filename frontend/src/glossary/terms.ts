import basics from './basics.json' with { type: 'json' }
import data from './data.json' with { type: 'json' }
import neural from './neural.json' with { type: 'json' }

export type Term = (typeof basics)[number]
export const terms: Term[] = [...basics, ...data, ...neural]
export const termPath = '#course/glossary/'
export const lectureLabel = (n: number) => `L${String(n).padStart(2, '0')}`

const experiments: Record<string, string> = {
  feature: 'practice',
  target: 'practice',
  classification: 'lab/knn',
  regression: 'lab/linear',
  'train-test': 'practice',
  'cross-validation': 'practice/compare/titanic',
  overfitting: 'lab/tree',
  knn: 'lab/knn',
  'confusion-matrix': 'lab/knn',
  accuracy: 'lab/knn',
  precision: 'lab/knn',
  recall: 'lab/l04/balance',
  f1: 'lab/l04/balance',
  mae: 'lab/linear',
  mse: 'lab/gd',
  rmse: 'lab/linear',
  r2: 'lab/linear',
  linear: 'lab/linear',
  gd: 'lab/gd',
  logistic: 'practice',
  tree: 'lab/tree',
  forest: 'practice/compare/titanic',
  boosting: 'practice/compare/titanic',
  imbalance: 'lab/l04/balance',
  oversampling: 'lab/l04/balance',
  undersampling: 'lab/l04/balance',
  anomaly: 'lab/l04/isolation',
  isolation: 'lab/l04/isolation',
  clustering: 'lab/l04/dbscan',
  kmeans: 'lab/l04/kmeans',
  dbscan: 'lab/l04/dbscan',
  silhouette: 'lab/l04/kmeans',
  'one-hot': 'practice',
  imputation: 'practice',
  scaling: 'lab/knn',
  eda: 'datasets',
  engineering: 'lab/l04/selection/wine_quality',
  selection: 'lab/l04/selection',
  permutation: 'practice/compare/titanic',
  pca: 'lab/l04/pca',
  tsne: 'lab/l04/tsne',
  umap: 'lab/l04/umap',
  neuron: 'lab/l05',
  activation: 'lab/l05',
  backprop: 'lab/l05',
  convolution: 'lab/l06',
  padding: 'lab/l06',
  stride: 'lab/l06',
  pooling: 'lab/l06',
  'feature-map': 'lab/l06/cnn',
  momentum: 'lab/l07',
  sgd: 'lab/l07',
  adam: 'lab/l07',
  rmsprop: 'lab/l07',
  dropout: 'lab/l07/training',
  batchnorm: 'lab/l07/training',
  'lr-schedule': 'lab/l07/training',
  'early-stopping': 'lab/l07/training',
  vgg: 'lab/l08',
  inception: 'lab/l08',
  gap: 'lab/l08',
  resnet: 'lab/l08',
  'grouped-conv': 'lab/l08',
  mac: 'lab/l08',
  rnn: 'lab/l09',
  lstm: 'lab/l09',
  gru: 'lab/l09',
  'time-series': 'lab/l09/forecast',
  'sliding-window': 'lab/l09/forecast',
  embedding: 'lab/l09/text',
  tokenization: 'lab/l09/text',
  temperature: 'lab/l09/text',
  transformer: 'lab/l10/news',
  attention: 'lab/l10',
  'self-attention': 'lab/l10',
  'cross-attention': 'lab/l10',
  'multi-head-attention': 'lab/l10',
  'positional-encoding': 'lab/l10/news',
  bert: 'lab/l10/news',
  'tf-idf': 'lab/l10/news',
  'causal-mask': 'lab/l10',
  gpt: 'lab/l10/generation',
  'beam-search': 'lab/l10/generation',
  'top-p': 'lab/l10/generation',
  vit: 'lab/l10/vit',
  coco: 'lab/l11/detection',
  segmentation: 'lab/l11',
  iou: 'lab/l11',
  dice: 'lab/l11',
  unet: 'lab/l11',
  upsampling: 'lab/l11/upsampling',
  'transposed-conv': 'lab/l11/upsampling',
  detection: 'lab/l11/detection',
  nms: 'lab/l11/detection',
  'ap-map': 'lab/l11/detection',
  'instance-segmentation': 'lab/l11/photo',
  'mask-rcnn': 'lab/l11/photo',
  'panoptic-segmentation': 'lab/l11',
  sam: 'lab/l11',
  'representation-learning': 'lab/l12',
  'manifold-hypothesis': 'lab/l12/ae',
  'metric-learning': 'lab/l12',
  'siamese-network': 'lab/l12',
  'triplet-loss': 'lab/l12',
  'cosine-similarity': 'lab/l12',
  clip: 'lab/l12/clip',
  autoencoder: 'lab/l12/ae',
  'latent-space': 'lab/l12/ae',
  'reconstruction-loss': 'lab/l12/ae',
  vae: 'lab/l12/vae',
  'kl-divergence': 'lab/l12/vae',
  reparameterization: 'lab/l12/vae',
  cvae: 'lab/l12/cvae',
  gan: 'lab/l13',
  'box-muller': 'lab/l13',
  generator: 'lab/l13',
  discriminator: 'lab/l13',
  'mode-collapse': 'lab/l13',
  dcgan: 'lab/l13/gan',
  cgan: 'lab/l13/gan',
  'spectral-norm': 'lab/l13/gan',
  'inception-score': 'lab/l13/metrics',
  fid: 'lab/l13/metrics',
  diffusion: 'lab/l13/diffusion',
  'noise-schedule': 'lab/l13/diffusion',
  ddpm: 'lab/l13/ddpm',
  ddim: 'lab/l13/ddpm',
  shap: 'lab/l14',
  explainability: 'lab/l14',
  'ice-curve': 'lab/l14/perturbation',
  lime: 'lab/l14/perturbation',
  'vanilla-gradient': 'lab/l14/gradients',
  smoothgrad: 'lab/l14/gradients',
  'integrated-gradients': 'lab/l14/gradients',
  gradcam: 'lab/l14/gradients',
  reinforcement: 'lab/l15',
  reward: 'lab/l15',
  bandit: 'lab/l15',
  'epsilon-greedy': 'lab/l15',
  cem: 'lab/l15/cartpole',
  mdp: 'lab/l15/mdp',
  bellman: 'lab/l15/mdp',
  'q-learning': 'lab/l15/mdp',
  'experience-replay': 'lab/l15/cartpole',
  'target-network': 'lab/l15/cartpole',
}
const tasks: Record<string, string> = {
  classification: 'errors',
  'confusion-matrix': 'errors',
  accuracy: 'errors',
  precision: 'recall',
  knn: 'neighbors',
  linear: 'prediction',
  regression: 'residual',
  mae: 'residual',
  gd: 'descent',
  mse: 'descent',
  tree: 'branch',
  overfitting: 'depth',
  clustering: 'moons',
  kmeans: 'moons',
  dbscan: 'radius',
  silhouette: 'radius',
  anomaly: 'outliers',
  isolation: 'outliers',
  imbalance: 'balance',
  oversampling: 'balance',
  recall: 'recall',
  f1: 'balance',
  pca: 'pca',
  neuron: 'parameters',
  activation: 'digit',
  'train-test': 'validation',
  convolution: 'convsum',
  padding: 'stride',
  stride: 'stride',
  pooling: 'pooling',
  'feature-map': 'convsum',
  momentum: 'inertia',
  'lr-schedule': 'decay',
  'early-stopping': 'stopping',
  inception: 'concat',
  resnet: 'residual-block',
  'grouped-conv': 'groups',
  'time-series': 'windows',
  'sliding-window': 'windows',
  rnn: 'memory',
  lstm: 'memory',
  gru: 'memory',
  tokenization: 'next-char',
  temperature: 'next-char',
  attention: 'attention-weights',
  'self-attention': 'attention-weights',
  'cross-attention': 'attention-weights',
  'multi-head-attention': 'attention-weights',
  'positional-encoding': 'padding-mask',
  bert: 'padding-mask',
  'tf-idf': 'padding-mask',
  'causal-mask': 'nucleus',
  gpt: 'nucleus',
  'beam-search': 'nucleus',
  'top-p': 'nucleus',
  vit: 'patches',
  segmentation: 'mask-iou',
  iou: 'mask-iou',
  dice: 'dice',
  detection: 'detection-recall',
  nms: 'nms',
  'ap-map': 'detection-recall',
  'metric-learning': 'cosine-search',
  'siamese-network': 'cosine-search',
  'triplet-loss': 'triplet-loss',
  'cosine-similarity': 'cosine-search',
  clip: 'cosine-search',
  autoencoder: 'reconstruction',
  'latent-space': 'reconstruction',
  'reconstruction-loss': 'reconstruction',
  vae: 'reparameterization',
  'kl-divergence': 'reparameterization',
  reparameterization: 'reparameterization',
  cvae: 'reconstruction',
  gan: 'gan-loss',
  generator: 'gan-loss',
  discriminator: 'gan-loss',
  'mode-collapse': 'mode-coverage',
  'inception-score': 'mode-coverage',
  fid: 'frechet',
  diffusion: 'forward-noise',
  'noise-schedule': 'forward-noise',
  ddpm: 'forward-noise',
  bandit: 'l15-epsilon-greedy',
  'epsilon-greedy': 'l15-epsilon-greedy',
  reward: 'l15-return',
  mdp: 'l15-bellman',
  bellman: 'l15-bellman',
  'q-learning': 'l15-q-learning',
}
export function actions(id: string) {
  const link = experiments[id]
  const title = link?.startsWith('practice')
    ? 'В практикум'
    : link === 'datasets'
      ? 'К датасетам'
      : 'К эксперименту'
  return { experiment: link && '#' + link, title, exercise: tasks[id] && '#course/exercises/' + tasks[id] }
}

const groups = [
  'feature target engineering selection permutation',
  'classification regression logistic linear svm',
  'train-test cross-validation overfitting bootstrap',
  'knn scaling classification tree',
  'confusion-matrix accuracy precision recall f1 imbalance',
  'mae mse rmse r2 regression',
  'linear gd mse',
  'tree forest boosting bootstrap',
  'imbalance oversampling undersampling recall',
  'anomaly isolation dbscan',
  'clustering kmeans dbscan silhouette',
  'eda imputation scaling one-hot feature',
  'pca tsne umap embedding',
  'neuron activation backprop gd',
  'convolution augmentation resnet transfer',
  'convolution padding stride pooling feature-map',
  'dropout overfitting batchnorm momentum gd',
  'momentum sgd adam rmsprop lr-schedule',
  'overfitting early-stopping dropout batchnorm lr-schedule',
  'vgg inception gap resnet grouped-conv mac',
  'rnn embedding',
  'rnn lstm gru time-series sliding-window',
  'embedding tokenization rnn',
  'transformer attention self-attention cross-attention multi-head-attention',
  'transformer positional-encoding bert tf-idf vit',
  'embedding tokenization bert tf-idf',
  'temperature causal-mask gpt beam-search top-p',
  'segmentation unet iou dice',
  'upsampling transposed-conv unet',
  'upsampling convolution padding stride transposed-conv',
  'dice f1',
  'iou detection nms ap-map',
  'detection nms ap-map precision recall',
  'segmentation instance-segmentation panoptic-segmentation',
  'instance-segmentation mask-rcnn panoptic-segmentation detection',
  'mask-rcnn resnet',
  'coco detection nms ap-map',
  'coco segmentation panoptic-segmentation',
  'sam transformer attention vit',
  'sam segmentation',
  'sam mask-rcnn',
  'autoencoder vae gan diffusion',
  'representation-learning embedding metric-learning manifold-hypothesis',
  'manifold-hypothesis pca autoencoder latent-space',
  'metric-learning siamese-network triplet-loss cosine-similarity embedding clip',
  'siamese-network triplet-loss metric-learning cosine-similarity',
  'triplet-loss siamese-network metric-learning cosine-similarity',
  'cosine-similarity triplet-loss clip metric-learning embedding',
  'clip cosine-similarity embedding metric-learning siamese-network',
  'autoencoder latent-space reconstruction-loss vae',
  'latent-space autoencoder vae reconstruction-loss',
  'reconstruction-loss autoencoder latent-space vae',
  'vae kl-divergence reparameterization autoencoder latent-space',
  'kl-divergence vae reparameterization',
  'reparameterization vae kl-divergence latent-space',
  'cvae vae reparameterization kl-divergence latent-space',
  'gan generator discriminator mode-collapse dcgan cgan',
  'dcgan cgan discriminator spectral-norm transposed-conv',
  'inception-score fid mode-collapse kl-divergence',
  'box-muller noise-schedule diffusion ddpm ddim unet',
  'shap explainability permutation',
  'reinforcement reward bandit epsilon-greedy cem mdp bellman q-learning experience-replay target-network',
].map((line) => line.split(' '))

export function related(term: Term) {
  const ids = new Set(groups.filter((g) => g.includes(term.id)).flat())
  return terms.filter((t) => t !== term && ids.has(t.id)).slice(0, 5)
}

function normalize(value: string) {
  return value
    .normalize('NFKC')
    .toLowerCase()
    .replaceAll('ё', 'е')
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
}
const index = terms.map((term) => {
  const titles = [term.title, term.id, ...term.alias.split(/[·,]/)].map(normalize)
  const names = titles.join(' ')
  return {
    term,
    names,
    aliases: titles.map((title) => title.replaceAll(' ', '')),
    text: normalize(term.definition + ' ' + term.example),
  }
})

export function searchTerms(query: string, lecture: number) {
  const phrase = normalize(query)
  const words = phrase.split(' ')
  const compact = words.join('')
  return index
    .filter(({ term }) => !lecture || term.lecture === lecture)
    .map(({ term, names, aliases, text }) => {
      const rank = !phrase
        ? 0
        : aliases.includes(compact)
          ? 0
          : names.startsWith(phrase)
            ? 1
            : aliases.some((name) => name.includes(compact)) || words.every((w) => names.includes(w))
              ? 2
              : phrase.length >= 3 && words.every((w) => names.includes(w) || text.includes(w))
                ? 3
                : 4
      return { term, rank }
    })
    .filter((row) => row.rank < 4)
    .sort((a, b) => a.rank - b.rank)
    .map((row) => row.term)
}

const STOP_WORDS = new Set([
  'это', 'этот', 'эта', 'эти', 'этой', 'этого', 'как', 'что', 'чтобы', 'для', 'или', 'при', 'про',
  'так', 'там', 'тут', 'вот', 'мне', 'меня', 'мой', 'мою', 'моя', 'тебе', 'тебя', 'вас', 'вам',
  'его', 'её', 'ее', 'они', 'она', 'оно', 'быть', 'есть', 'был', 'была', 'были', 'будет', 'можно',
  'нужно', 'надо', 'очень', 'просто', 'более', 'менее', 'также', 'тоже', 'только', 'все', 'всё',
  'весь', 'вся', 'когда', 'где', 'куда', 'почему', 'зачем', 'какой', 'какая', 'какие', 'каких',
  'каком', 'чем', 'кто', 'него', 'нее', 'неё', 'них', 'ним', 'ними', 'без', 'над', 'под', 'через',
  'между', 'после', 'перед', 'около', 'вокруг', 'этом', 'этим', 'этих', 'эту', 'этия', 'тут',
  'объясни', 'объясните', 'разбери', 'разберите', 'покажи', 'покажите', 'расскажи', 'скажи',
  'ответь', 'ответьте', 'помоги', 'подскажи', 'сделай', 'дай', 'дайте', 'приведи', 'приведите',
  'этом', 'фрагменте', 'фрагмент', 'формуле', 'формулу', 'тексте', 'текст', 'ячейке', 'ячейку',
  'строке', 'строку', 'коде', 'код', 'вывод', 'выводе', 'ошибке', 'ошибку', 'traceback',
  'the', 'and', 'for', 'that', 'this', 'with', 'from', 'into', 'are', 'was', 'were', 'have',
  'has', 'had', 'not', 'but', 'you', 'your', 'can', 'will', 'would', 'should', 'could', 'about',
  'what', 'which', 'when', 'where', 'why', 'how', 'explain', 'please', 'show', 'give', 'make',
  'more', 'less', 'very', 'just', 'only', 'also', 'than', 'then', 'them', 'their', 'there',
])

// Bounded deterministic glossary lookup for AI-05: reuses the existing
// glossary data and searchTerms(), never searches course cells or files.
export function relevantTerms(texts: string[], currentLecture: number, limit = 3) {
  const combined = texts.join('\n')
  const words = normalize(combined)
    .split(' ')
    .filter((word) => word.length >= 3 && !STOP_WORDS.has(word))
  const unique: string[] = []
  const seen = new Set<string>()
  for (const word of words) {
    if (seen.has(word)) continue
    seen.add(word)
    unique.push(word)
    if (unique.length >= 32) break
  }
  const scores = new Map<string, { term: Term; score: number }>()
  for (const word of unique) {
    const hits = searchTerms(word, 0)
    if (!hits.length) continue
    const bounds = Math.min(hits.length, 12)
    for (let i = 0; i < bounds; i++) {
      const term = hits[i]
      const existing = scores.get(term.id)
      const score = (bounds - i) * 4 + (term.lecture === currentLecture ? 1 : 0)
      if (existing) existing.score += score
      else scores.set(term.id, { term, score })
    }
  }
  return [...scores.values()]
    .sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score
      const sameA = a.term.lecture === currentLecture ? 0 : 1
      const sameB = b.term.lecture === currentLecture ? 0 : 1
      if (sameA !== sameB) return sameA - sameB
      if (a.term.lecture !== b.term.lecture) return a.term.lecture - b.term.lecture
      return a.term.id < b.term.id ? -1 : a.term.id > b.term.id ? 1 : 0
    })
    .slice(0, limit)
    .map((entry) => entry.term)
}
