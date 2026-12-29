import type {
  ComparisonSettings,
  Dataset,
  Estimator,
  TableConfig,
  Tuning,
} from './api'
import type { DraftModes } from './practiceDraft'

export type FormMode = 'plain' | 'compare' | 'tune'

export const comparisonDefaults = (task: TableConfig['task']): ComparisonSettings => ({
  folds: 5,
  metric: task === 'classification' ? 'f1' : 'mae',
})

export const tuningDefaults = (task: TableConfig['task']): Tuning => ({
  ...comparisonDefaults(task),
  method: 'optuna',
  trials: 10,
  timeout: 120,
})

export const metricFor = (task: TableConfig['task'], metric: ComparisonSettings['metric']) =>
  task === 'classification'
    ? metric === 'f1' || metric === 'accuracy'
    : metric === 'mae' || metric === 'rmse'

export function cleanComparison(
  settings: ComparisonSettings | null | undefined,
  task: TableConfig['task'],
): ComparisonSettings | null {
  if (!settings) return null
  const metric = metricFor(task, settings.metric) ? settings.metric : comparisonDefaults(task).metric
  const folds =
    Number.isInteger(settings.folds) && settings.folds >= 2 && settings.folds <= 10
      ? settings.folds
      : comparisonDefaults(task).folds
  return { ...settings, metric, folds }
}

export function cleanTuning(
  settings: Tuning | null | undefined,
  task: TableConfig['task'],
): Tuning | null {
  if (!settings) return null
  const clean = cleanComparison(settings, task)!
  return { ...settings, ...clean }
}

export const modeOf = (cfg: TableConfig): FormMode =>
  cfg.tuning ? 'tune' : cfg.comparison ? 'compare' : 'plain'

export const modeLabel = (mode: FormMode) =>
  mode === 'compare' ? 'Сравнение моделей' : mode === 'tune' ? 'Подбор' : 'Одна модель'

export const configModeLabel = (cfg: TableConfig) => modeLabel(modeOf(cfg))

export const plainMode = (mode: string | undefined): FormMode | undefined => {
  if (mode === 'compare') return 'compare'
  if (mode === 'tune') return 'tune'
  if (!mode) return undefined
  if (mode === 'job' || mode === 'new' || mode === 'saved' || mode === 'jobs') return undefined
  if (mode === 'tasks' || mode === 'task' || mode === 'copy') return undefined
  return 'plain'
}

export const modeHash = (dataset: string, mode: FormMode) => {
  const id = encodeURIComponent(dataset)
  return mode === 'compare'
    ? `practice/compare/${id}`
    : mode === 'tune'
      ? `practice/tune/${id}`
      : `practice/${id}`
}

export const taskHash = (id: string, mode: FormMode) =>
  `practice/task/${encodeURIComponent(id)}?mode=${mode}`

export function cloneTableConfig(cfg: TableConfig): TableConfig {
  return {
    ...cfg,
    features: [...cfg.features],
    categorical: [...cfg.categorical],
    comparison: cfg.comparison ? { ...cfg.comparison } : cfg.comparison,
    tuning: cfg.tuning ? { ...cfg.tuning } : cfg.tuning,
  }
}

export function configSignature(cfg: TableConfig) {
  return JSON.stringify({
    dataset: cfg.dataset,
    task: cfg.task,
    target: cfg.target,
    features: cfg.features,
    categorical: cfg.categorical,
    impute: cfg.impute,
    category_impute: cfg.category_impute,
    scale: cfg.scale,
    interactions: !!cfg.interactions,
    top_k: cfg.top_k ?? 0,
    estimator: cfg.estimator,
    depth: cfg.depth,
    test: cfg.test,
    seed: cfg.seed,
    comparison: cfg.comparison
      ? { metric: cfg.comparison.metric, folds: cfg.comparison.folds }
      : null,
    tuning: cfg.tuning
      ? {
          metric: cfg.tuning.metric,
          folds: cfg.tuning.folds,
          method: cfg.tuning.method,
          trials: cfg.tuning.trials,
          timeout: cfg.tuning.timeout,
        }
      : null,
  })
}

export function cleanModes(modes: DraftModes, task: TableConfig['task']): DraftModes {
  const result: DraftModes = {}
  const comparison = cleanComparison(modes.comparison, task)
  const tuning = cleanTuning(modes.tuning, task)
  if (comparison) result.comparison = comparison
  if (tuning) result.tuning = tuning
  return result
}

export function modesSignature(name: string, cfg: TableConfig, modes: DraftModes) {
  const clean = cleanModes(modes, cfg.task)
  return JSON.stringify({
    name,
    config: configSignature(cfg),
    modes: {
      comparison: clean.comparison
        ? { metric: clean.comparison.metric, folds: clean.comparison.folds }
        : null,
      tuning: clean.tuning
        ? {
            metric: clean.tuning.metric,
            folds: clean.tuning.folds,
            method: clean.tuning.method,
            trials: clean.tuning.trials,
            timeout: clean.tuning.timeout,
          }
        : null,
    },
  })
}

export function withMode(cfg: TableConfig, mode: FormMode, modes: DraftModes): TableConfig {
  const next: TableConfig = { ...cfg, comparison: null, tuning: null }
  if (mode === 'compare') {
    next.comparison =
      cleanComparison(modes.comparison ?? cfg.comparison, next.task) ??
      comparisonDefaults(next.task)
  } else if (mode === 'tune') {
    next.tuning =
      cleanTuning(modes.tuning ?? cfg.tuning, next.task) ?? tuningDefaults(next.task)
    if (next.estimator === 'baseline' || (next.estimator === 'linear' && next.task === 'regression'))
      next.estimator = 'tree'
  }
  return next
}

export function normalizeTable(next: TableConfig, previous: TableConfig): TableConfig {
  const result = { ...next }
  if (result.features.length - result.categorical.length < 2) result.interactions = false
  if (result.tuning) {
    if (result.estimator === 'baseline' || (result.estimator === 'linear' && result.task === 'regression'))
      result.estimator = 'tree'
    if (result.task !== previous.task)
      result.tuning = { ...result.tuning, metric: comparisonDefaults(result.task).metric }
  }
  if (result.comparison && result.task !== previous.task)
    result.comparison = { ...result.comparison, metric: comparisonDefaults(result.task).metric }
  return result
}

export function preset(d: Dataset, target?: string): TableConfig {
  const goal =
    target ??
    d.columns.find((c) => /^(target|label|class|survived|цель|класс)$/i.test(c)) ??
    d.columns.at(-1)!
  const task =
    d.numeric.includes(goal) &&
    d.counts[d.columns.indexOf(goal)] > 8 &&
    !(d.id === 'digits' && goal === 'target')
      ? 'regression'
      : 'classification'
  const features = d.columns.filter(
    (c, i) =>
      c !== goal &&
      d.counts[i] > 1 &&
      !/^(id|passengerid|индекс|номер)$/i.test(c) &&
      (d.numeric.includes(c) || d.counts[i] <= Math.min(128, d.rows * 0.8)),
  )
  const categorical = features.filter(
    (c) => !d.numeric.includes(c) || (d.id === 'titanic' && c === 'Pclass'),
  )
  return {
    version: 2,
    algorithm: 'table',
    dataset: d.id,
    task,
    target: goal,
    features,
    categorical,
    impute: 'median',
    category_impute: 'most_frequent',
    scale: true,
    estimator: 'linear' as Estimator,
    depth: 5,
    test: 20,
    seed: 42,
  }
}
