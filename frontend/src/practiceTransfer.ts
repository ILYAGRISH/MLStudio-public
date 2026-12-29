import { metrics, type Config, type Dataset, type TableConfig } from './api'

const TRANSFER_KEY = 'ml-studio:practice-transfer'

export type TreeTransfer = { source: Config; createdAt: number }
export type PracticeTransfer = TreeTransfer

export type TransferMapping =
  | { ok: true; config: TableConfig; summary: string[]; differences: string[] }
  | { ok: false; error: string }

export const TREE_TRANSFER_HASH = 'practice/new?from=tree'
export const CLASSIC_TRANSFER_HASH = 'practice/new?from=classic'

function storeTransfer(cfg: Config) {
  try {
    const transfer: PracticeTransfer = { source: { ...cfg }, createdAt: Date.now() }
    sessionStorage.setItem(TRANSFER_KEY, JSON.stringify(transfer))
  } catch {
    // storage may be unavailable; navigation still opens the practice chooser
  }
}

export function openTreeInPractice(cfg: Config): void {
  storeTransfer(cfg)
  location.hash = TREE_TRANSFER_HASH
}

/**
 * NAV-05: transfer laboratory settings into practice.
 * Tree keeps its dedicated mapping; k-NN, GD and linear regression transfer the
 * compatible data/parameters and explain why the learning method differs.
 */
export function openClassicInPractice(cfg: Config): void {
  if (cfg.algorithm === 'tree') {
    openTreeInPractice(cfg)
    return
  }
  if (cfg.algorithm === 'knn' || cfg.algorithm === 'gd' || cfg.algorithm === 'linear') {
    storeTransfer(cfg)
    location.hash = CLASSIC_TRANSFER_HASH
    return
  }
  // Unknown classic algorithm: fall back to the regular tree/new transfer path.
  storeTransfer(cfg)
  location.hash = TREE_TRANSFER_HASH
}

function validSource(value: unknown): value is Config {
  if (!value || typeof value !== 'object') return false
  const cfg = value as Record<string, unknown>
  if (!['knn', 'tree', 'linear', 'gd'].includes(cfg.algorithm as string)) return false
  return typeof cfg.dataset === 'string' && typeof cfg.target === 'string'
}

export function readPracticeTransfer(): PracticeTransfer | undefined {
  try {
    const raw = sessionStorage.getItem(TRANSFER_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Partial<PracticeTransfer>
    if (!validSource(parsed.source)) return undefined
    return {
      source: parsed.source,
      createdAt: typeof parsed.createdAt === 'number' ? parsed.createdAt : 0,
    }
  } catch {
    return undefined
  }
}

export function readTreeTransfer(): TreeTransfer | undefined {
  const transfer = readPracticeTransfer()
  return transfer?.source.algorithm === 'tree' ? transfer : undefined
}

export function readClassicTransfer(): PracticeTransfer | undefined {
  const transfer = readPracticeTransfer()
  return transfer && transfer.source.algorithm !== 'tree' ? transfer : undefined
}

export function clearTreeTransfer() {
  try {
    sessionStorage.removeItem(TRANSFER_KEY)
  } catch {
    // ignore unavailable storage
  }
}

export const clearPracticeTransfer = clearTreeTransfer

export const treeLabHref = (dataset: string) => '#lab/tree?dataset=' + encodeURIComponent(dataset)

export function sourceLabHref(cfg: Config) {
  if (cfg.algorithm === 'tree') return treeLabHref(cfg.dataset)
  return `#lab/${cfg.algorithm}?dataset=${encodeURIComponent(cfg.dataset)}`
}

export function treeTransferConfig(source: Config, ds: Dataset): TransferMapping {
  if (source.algorithm !== 'tree') return { ok: false, error: 'Перенос поддерживается только для дерева решений.' }
  if (source.dataset !== ds.id)
    return { ok: false, error: `Настройки относятся к другому датасету: ${source.dataset}.` }
  if (!source.x || !source.y || source.x === source.y)
    return { ok: false, error: 'В дереве не выбраны два различных признака x и y.' }
  if (!source.target || source.target === source.x || source.target === source.y)
    return { ok: false, error: 'Цель дерева не должна совпадать с признаками x и y.' }
  const features = [source.x, source.y]
  const absent = [...features, source.target].filter((column) => !ds.columns.includes(column))
  if (absent.length)
    return {
      ok: false,
      error: `В датасете «${ds.name}» нет столбцов: ${absent.join(', ')}. Перенос не выполнен.`,
    }
  const categorical = features.filter((column) => !ds.numeric.includes(column))
  const config: TableConfig = {
    version: 2,
    algorithm: 'table',
    task: 'classification',
    dataset: ds.id,
    target: source.target,
    features,
    categorical,
    impute: 'median',
    category_impute: 'most_frequent',
    scale: true,
    estimator: 'tree',
    depth: source.depth,
    test: source.test,
    seed: 42,
  }
  const criterion =
    ({ gini: 'Gini', entropy: 'Энтропия' } as Record<string, string>)[source.criterion] ?? source.criterion
  const leaf = source.leaf ?? 1
  const summary = [
    'Дерево решений · классификация',
    `Датасет: ${ds.name}`,
    `Цель: ${source.target}`,
    `Признаки: ${source.x}, ${source.y}`,
    `Глубина: ${source.depth}`,
    `Тестовая выборка: ${source.test}%`,
  ]
  const differences = [
    'Подготовка не переносится: в практикуме пропуски заполняются медианой для чисел и модой для категорий, числовые признаки стандартизуются; в лаборатории строки с пропущенными x, y или целью отбрасываются.',
    `Критерий и лист не переносятся: в практикуме дерево использует Gini и min_samples_leaf = 1, а в лаборатории были критерий ${criterion ?? '—'}${source.criterion ? ` (${source.criterion})` : ''} и минимум строк в листе ${leaf}.`,
    `Разбиение: доля теста ${source.test}% и seed 42 сохранены, но из-за подготовки и заполнения пропусков состав обучающей и тестовой выборок может отличаться от лабораторного.`,
  ]
  return { ok: true, config, summary, differences }
}

export function classicTransferConfig(source: Config, ds: Dataset): TransferMapping {
  if (source.algorithm === 'tree') return treeTransferConfig(source, ds)
  if (source.algorithm !== 'knn' && source.algorithm !== 'linear' && source.algorithm !== 'gd')
    return { ok: false, error: 'Перенос поддерживается для дерева, k-NN, линейной регрессии и градиентного спуска.' }
  if (source.dataset !== ds.id)
    return { ok: false, error: `Настройки относятся к другому датасету: ${source.dataset}.` }
  const numeric = ds.numeric
  if (source.algorithm === 'knn') {
    if (!source.x || !source.y || source.x === source.y)
      return { ok: false, error: 'В k-NN не выбраны два различных признака x и y.' }
    if (!source.target || source.target === source.x || source.target === source.y)
      return { ok: false, error: 'Цель k-NN не должна совпадать с признаками x и y.' }
    const features = [source.x, source.y]
    const absent = [...features, source.target].filter((column) => !ds.columns.includes(column))
    if (absent.length)
      return {
        ok: false,
        error: `В датасете «${ds.name}» нет столбцов: ${absent.join(', ')}. Перенос не выполнен.`,
      }
    const notNumeric = features.filter((column) => !numeric.includes(column))
    if (notNumeric.length)
      return {
        ok: false,
        error: `Для k-NN в лаборатории нужны числовые признаки, а в таблице нечисловые: ${notNumeric.join(', ')}.`,
      }
    const config: TableConfig = {
      version: 2,
      algorithm: 'table',
      task: 'classification',
      dataset: ds.id,
      target: source.target,
      features,
      categorical: [],
      impute: 'median',
      category_impute: 'most_frequent',
      scale: source.scale,
      estimator: 'tree',
      depth: 5,
      test: source.test,
      seed: 42,
    }
    const summary = [
      'k-NN → табличная классификация',
      `Датасет: ${ds.name}`,
      `Цель: ${source.target}`,
      `Признаки: ${source.x}, ${source.y}`,
      `Стандартизация: ${source.scale ? 'да' : 'нет'}`,
      `Тестовая выборка: ${source.test}%`,
    ]
    const differences = [
      `Метод k-NN с k = ${source.k} и метрикой расстояния «${metrics[source.metric] ?? source.metric}» не переносится: в практикуме нет k-NN. Перенесены только данные, цель, признаки x и y, стандартизация и доля теста; выберите метод обучения (дерево, лес, бустинг, логистическая регрессия или baseline) в форме.`,
      'Подготовка отличается: в практикуме пропуски заполняются медианой для чисел, а в лаборатории строки с пропущенными x, y или целью отбрасываются. Поэтому состав строк и итоговые метрики будут отличаться.',
      `Разбиение: доля теста ${source.test}% и seed 42 сохранены, но стратификация и подготовка могут изменить состав тестовой выборки по сравнению с лабораторной.`,
    ]
    return { ok: true, config, summary, differences }
  }
  // linear / gd — one numeric feature and numeric target
  if (!source.x || !source.target || source.x === source.target)
    return { ok: false, error: 'В линейной модели не выбраны различные признак x и цель.' }
  const absent = [source.x, source.target].filter((column) => !ds.columns.includes(column))
  if (absent.length)
    return {
      ok: false,
      error: `В датасете «${ds.name}» нет столбцов: ${absent.join(', ')}. Перенос не выполнен.`,
    }
  if (!numeric.includes(source.x))
    return { ok: false, error: `Признак «${source.x}» должен быть числовым для регрессии.` }
  if (!numeric.includes(source.target))
    return { ok: false, error: `Цель «${source.target}» должна быть числовой для регрессии.` }
  const config: TableConfig = {
    version: 2,
    algorithm: 'table',
    task: 'regression',
    dataset: ds.id,
    target: source.target,
    features: [source.x],
    categorical: [],
    impute: 'median',
    category_impute: 'most_frequent',
    scale: false,
    estimator: 'linear',
    depth: 5,
    test: source.test,
    seed: 42,
  }
  const title = source.algorithm === 'gd' ? 'Градиентный спуск → линейная регрессия' : 'Линейная регрессия'
  const summary = [
    `${title} · регрессия`,
    `Датасет: ${ds.name}`,
    `Цель: ${source.target}`,
    `Признак: ${source.x}`,
    `Тестовая выборка: ${source.test}%`,
  ]
  const differences =
    source.algorithm === 'gd'
      ? [
          `Пошаговый градиентный спуск не переносится: в практикуме линейная регрессия обучается методом наименьших квадратов (LinearRegression), а не шагами с α = ${source.rate ?? 0.1} и лимитом ${source.steps ?? 25}. Данные, признак, цель и доля теста перенесены; коэффициенты и метрики будут отличаться от лабораторных.`,
          'Подготовка отличается: в практикуме пропуски в числах заполняются медианой, а стандартизация выключена, чтобы не менять постановку одного признака; в лаборатории строки с пропущенными значениями отбрасываются, а градиентный спуск сам масштабирует X внутри обучения.',
          `Разбиение: доля теста ${source.test}% и seed 42 сохранены.`,
        ]
      : [
          'Линейная регрессия в практикуме обучается через sklearn LinearRegression на одном числовом признаке. В лаборатории модель та же, но подготовка отличается: здесь пропуски заполняются медианой, а там строки с пропущенными x или целью отбрасываются. Состав строк и метрики могут немного отличаться.',
          'Стандартизация не применяется: для одного признака и линейной регрессии это не меняет предсказания, но в таблице её можно включить в шаге «Подготовка».',
          `Разбиение: доля теста ${source.test}% и seed 42 сохранены.`,
        ]
  return { ok: true, config, summary, differences }
}

export function practiceTransferConfig(source: Config, ds: Dataset): TransferMapping {
  return source.algorithm === 'tree' ? treeTransferConfig(source, ds) : classicTransferConfig(source, ds)
}
