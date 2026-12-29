export type Dataset = {
  id: string
  name: string
  rows: number
  columns: string[]
  numeric: string[]
  targets: string[]
  target: string
  axes: string[]
  counts: number[]
  missing: number[]
  preview: unknown[][]
  created_at?: string
  size_bytes?: number
  available?: boolean
}
export const algorithms = {
  knn: { title: 'Метод k-ближайших соседей', short: 'k-NN', theory: '0/7', hint: 'Классификация по соседям' },
  linear: { title: 'Линейная регрессия', short: 'МНК', theory: '1/1', hint: 'Метод наименьших квадратов' },
  gd: { title: 'Градиентный спуск', short: 'GD', theory: '1/2', hint: 'Обучение прямой по шагам' },
  tree: { title: 'Дерево решений', short: 'Tree', theory: '2/1', hint: 'Классификация по правилам' },
}
export type Algorithm = keyof typeof algorithms
export const isLine = (a: Algorithm) => a === 'linear' || a === 'gd'
export type Config = {
  algorithm: Algorithm
  dataset: string
  x: string
  y: string
  target: string
  k: number
  metric: string
  scale: boolean
  test: number
  depth: number
  leaf: number
  criterion: string
  rate: number
  steps: number
}
type ClassificationScores = {
  accuracy: number
  f1: number
  correct: number
  total: number
  train_accuracy: number
}
type RegressionScores = { r2: number | null; mae: number; rmse: number; total: number }
export type Scores = ClassificationScores | RegressionScores
export type Estimator = 'baseline' | 'linear' | 'tree' | 'forest' | 'boost'
export const metricNames = { f1: 'F1 macro', accuracy: 'Accuracy', mae: 'MAE', rmse: 'RMSE' }
export type ComparisonSettings = { metric: keyof typeof metricNames; folds: number }
export type Tuning = ComparisonSettings & {
  method: 'grid' | 'random' | 'optuna'
  trials: number
  timeout: number
}
export type TableConfig = {
  version: 2
  algorithm: 'table'
  task: 'classification' | 'regression'
  dataset: string
  target: string
  features: string[]
  categorical: string[]
  impute: 'median' | 'mean' | 'most_frequent'
  category_impute: 'most_frequent' | 'constant'
  scale: boolean
  interactions?: boolean
  top_k?: number
  estimator: Estimator
  comparison?: ComparisonSettings | null
  tuning?: Tuning | null
  depth: number
  test: number
  seed: number
}
export const tableName = (c: TableConfig) =>
  ({
    tree: 'Дерево решений',
    forest: 'Случайный лес',
    boost: 'Градиентный бустинг',
    baseline: c.task === 'classification' ? 'Частый класс' : 'Среднее значение',
    linear: c.task === 'classification' ? 'Логистическая регрессия' : 'Линейная регрессия',
  })[c.estimator]
export type Model = {
  id: string
  date: string
  config: Config | TableConfig
  scores: Scores
  has_report?: boolean
  available?: boolean
  task_id?: string
  run_id?: string
  job_id?: string
  name?: string
}
export type Studio = { datasets: Dataset[]; saved: Model[]; python: string }
export type Pair = [number, number]
export type Node = { axis: number; cut: number; left: number; right: number; count: number; winner: number }
type BaseResult = { points: number[][]; used: number; code: string; run_id?: string }
export type Regression = BaseResult & {
  kind: 'regression'
  scores: RegressionScores
  slope: number
  bias: number
  history: [number, number, number][]
}
export type Classification = BaseResult & {
  kind: 'classification'
  nodes: Node[]
  scores: ClassificationScores
  matrix: number[][]
  labels: string[]
  bounds: [Pair, Pair]
  grid: string
  width: number
}
export type Result = Regression | Classification
export const number = (v: number | null) =>
  v === null ? '—' : v.toLocaleString('ru', { maximumSignificantDigits: 4 })
export function defaults(d: Dataset, algorithm: Algorithm = d.target ? 'knn' : 'linear'): Config {
  const numeric = d.numeric.filter((c) => c !== d.target)
  const line = isLine(algorithm)
  return {
    dataset: d.id,
    algorithm,
    x: line ? numeric[0] : d.axes[0],
    y: line ? '' : d.axes[1],
    target: line ? numeric.at(-1)! : d.target,
    k: 5,
    metric: 'euclidean',
    scale: true,
    test: 20,
    depth: 3,
    leaf: 1,
    criterion: 'gini',
    rate: 0.1,
    steps: 25,
  }
}
export async function request(url: string, body?: unknown) {
  const response = await fetch(
    '/api/' + url,
    body === undefined
      ? {}
      : body instanceof FormData
        ? { method: 'POST', body }
        : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
  )
  if (!response.ok) {
    const info = await response.json().catch(() => null)
    throw new Error(
      typeof info?.detail === 'string' ? info.detail : 'Не удалось выполнить запрос. Проверьте параметры.',
    )
  }
  return response
}
export async function api<T>(url: string, body?: unknown): Promise<T> {
  return (await request(url, body)).json()
}
export function download(blob: Blob, filename: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}
export const percent = (n: number) => (100 * n).toFixed(1).replace('.', ',') + '%'
export const metrics: Record<string, string> = {
  euclidean: 'Евклидово',
  manhattan: 'Манхэттенское',
  chebyshev: 'Чебышёва',
}
export const names: Record<string, string> = {
  Hours: 'Часы подготовки',
  Scores: 'Баллы',
  flavanoids: 'Флавоноиды',
  color_intensity: 'Интенсивность цвета',
  alcohol: 'Алкоголь',
  proline: 'Пролин',
  malic_acid: 'Яблочная кислота',
  ash: 'Зола',
  alcalinity_of_ash: 'Щёлочность золы',
  magnesium: 'Магний',
  total_phenols: 'Фенолы',
  nonflavanoid_phenols: 'Нефлавоноидные фенолы',
  proanthocyanins: 'Проантоцианы',
  hue: 'Оттенок',
  'petal length (cm)': 'Длина лепестка, см',
  'petal width (cm)': 'Ширина лепестка, см',
  'sepal length (cm)': 'Длина чашелистика, см',
  'sepal width (cm)': 'Ширина чашелистика, см',
}
export const feature = (ds: string, col: string) =>
  ['wine', 'iris', 'students'].includes(ds) ? (names[col] ?? col) : col
export const className = (ds: string, label: string) =>
  ds === 'iris'
    ? ['Setosa', 'Versicolor', 'Virginica'][+label]
    : ['wine', 'moons'].includes(ds)
      ? `Класс ${label}`
      : label
