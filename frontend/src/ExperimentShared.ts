import {
  algorithms,
  feature,
  metricNames,
  number,
  percent,
  tableName,
  type Config,
  type Model,
  type TableConfig,
} from './api'

export type ExperimentSource = 'classic' | 'single' | 'comparison' | 'job' | 'neural' | 'tuning'
export type ExperimentStatus =
  | 'running'
  | 'queued'
  | 'choice'
  | 'complete'
  | 'cancelled'
  | 'error'
  | 'stopped'
  | 'unknown'
export type ExperimentMetric = { label: string; value: number; sample: string }
export type ExperimentEntry = {
  source: ExperimentSource
  id: string
  date: string
  status: ExperimentStatus
  title: string
  tool: string
  href: string
  dataset?: string
  method?: string
  target?: string
  metric?: ExperimentMetric
  progress?: string
  task_id?: string
  model_ids: string[]
  available: boolean
  error?: string
}
export type ExperimentDetail = ExperimentEntry & { config?: unknown }
export type ExperimentsResponse = { items: ExperimentEntry[]; warnings: string[] }

export const SOURCE_LABELS: Record<ExperimentSource, string> = {
  classic: 'Классика',
  single: 'Одна модель',
  comparison: 'Сравнение',
  job: 'Задание подбора',
  neural: 'Нейросеть',
  tuning: 'Подбор',
}

export const SOURCE_SEARCH: Record<ExperimentSource, string> = {
  classic: 'классика лаборатория',
  single: 'одна модель практикум',
  comparison: 'сравнение моделей',
  job: 'подбор гиперпараметров задание попытки история',
  neural: 'нейросеть обучение',
  tuning: 'подбор гиперпараметров',
}

export const STATUS_LABELS: Record<ExperimentStatus, string> = {
  running: 'Выполняется',
  queued: 'В очереди',
  choice: 'Требует выбора',
  complete: 'Завершено',
  cancelled: 'Отменено',
  error: 'Ошибка',
  stopped: 'Остановлено',
  unknown: 'Статус неизвестен',
}

export const STATUS_SEARCH: Record<ExperimentStatus, string> = {
  running: 'выполняется running активно',
  queued: 'в очереди queued ожидает',
  choice: 'требует выбора choice попытки',
  complete: 'завершено complete готово',
  cancelled: 'отменено cancelled',
  error: 'ошибка error сбой',
  stopped: 'остановлено stopped прервано',
  unknown: 'неизвестно unknown',
}

export const SOURCES: ExperimentSource[] = [
  'classic',
  'single',
  'comparison',
  'job',
  'neural',
  'tuning',
]
export const STATUSES: ExperimentStatus[] = [
  'running',
  'queued',
  'choice',
  'complete',
  'cancelled',
  'error',
  'stopped',
  'unknown',
]

export type SourceFilter = 'all' | ExperimentSource
export type StatusFilter =
  | 'all'
  | 'active'
  | 'choice'
  | 'complete'
  | 'cancelled'
  | 'error'
  | 'stopped'
  | 'unknown'
  | 'running'
  | 'queued'
export type PeriodFilter = 'all' | 'today' | '7d' | '30d'

export type JournalFilters = {
  query: string
  source: SourceFilter
  dataset: string
  tool: string
  task: string
  status: StatusFilter
  method: string
  period: PeriodFilter
}

export const DEFAULT_FILTERS: JournalFilters = {
  query: '',
  source: 'all',
  dataset: 'all',
  tool: '',
  task: '',
  status: 'all',
  method: 'all',
  period: 'all',
}

export const FILTERS_STORAGE_KEY = 'mlstudio:saved-models:filters'
export const LIST_ROUTE_KEY = 'mlstudio:saved-models:list-route'
export const POSITION_KEY = 'mlstudio:saved-models:position'
export const RETURN_ROUTE_KEY = 'mlstudio:saved-models:return-route'

export type FilterView = 'all' | 'saved'

export const SOURCE_FILTER_OPTIONS: { value: SourceFilter; label: string }[] = [
  { value: 'all', label: 'Все источники' },
  ...SOURCES.map((value) => ({ value, label: SOURCE_LABELS[value] })),
]

const SAVED_SOURCE_SET = new Set<string>(['classic', 'single', 'comparison', 'tuning'])

export function sourceAllowedForView(value: SourceFilter, view: FilterView): SourceFilter {
  if (view === 'saved' && value !== 'all' && !SAVED_SOURCE_SET.has(value)) return 'all'
  return value
}

export function sourceFilterOptions(view: FilterView) {
  if (view === 'all') return SOURCE_FILTER_OPTIONS
  return SOURCE_FILTER_OPTIONS.filter(
    (option) => option.value === 'all' || isModelSource(option.value),
  )
}

export const STATUS_FILTER_OPTIONS: { value: StatusFilter; label: string }[] = [
  { value: 'all', label: 'Все статусы' },
  { value: 'active', label: 'Выполняются' },
  { value: 'choice', label: 'Требуют выбора' },
  { value: 'complete', label: 'Завершены' },
  { value: 'running', label: 'Выполняется' },
  { value: 'queued', label: 'В очереди' },
  { value: 'stopped', label: 'Остановлены' },
  { value: 'cancelled', label: 'Отменены' },
  { value: 'error', label: 'С ошибкой' },
  { value: 'unknown', label: 'Неизвестный статус' },
]

const SOURCE_SET = new Set<string>(SOURCES)
const STATUS_SET = new Set<string>(STATUSES)
const STATUS_FILTERS = new Set<string>(STATUS_FILTER_OPTIONS.map((option) => option.value))

export function sourceFilterOf(value: unknown): SourceFilter {
  return typeof value === 'string' && (value === 'all' || SOURCE_SET.has(value))
    ? (value as SourceFilter)
    : 'all'
}

export function statusFilterOf(value: unknown): StatusFilter {
  return typeof value === 'string' && STATUS_FILTERS.has(value) ? (value as StatusFilter) : 'all'
}

export function periodFilterOf(value: unknown): PeriodFilter {
  return value === 'today' || value === '7d' || value === '30d' ? value : 'all'
}

export function normalizeText(value: string) {
  return value.toLocaleLowerCase('ru').replace(/ё/g, 'е').replace(/\s+/g, ' ').trim()
}

export function shortId(value: string, size: number) {
  return value.length > size ? value.slice(0, size) + '…' : value
}

/** Short IDs that stay distinguishable when several records share a prefix. */
export function distinctShortIdLabels(ids: string[], size = 8) {
  const unique = [...new Set(ids)]
  const prefixCount = new Map<string, number>()
  for (const id of unique) {
    const prefix = id.slice(0, size)
    prefixCount.set(prefix, (prefixCount.get(prefix) ?? 0) + 1)
  }
  const labels = new Map<string, string>()
  const groups = new Map<string, string[]>()
  for (const id of unique) {
    const prefix = id.slice(0, size)
    if ((prefixCount.get(prefix) ?? 0) === 1) {
      labels.set(id, shortId(id, size))
    } else {
      const group = groups.get(prefix) ?? []
      group.push(id)
      groups.set(prefix, group)
    }
  }
  const used = new Set(labels.values())
  for (const group of groups.values()) {
    let suffix = 4
    let resolved = false
    while (!resolved && suffix <= 32) {
      const candidate = new Map<string, string>()
      for (const id of group) {
        const prefixLength = Math.min(4, Math.max(0, id.length - suffix))
        candidate.set(
          id,
          id.length > prefixLength + suffix
            ? `${id.slice(0, prefixLength)}…${id.slice(-suffix)}`
            : id,
        )
      }
      const values = [...candidate.values()]
      if (new Set(values).size === values.length && values.every((value) => !used.has(value))) {
        for (const [id, value] of candidate) {
          labels.set(id, value)
          used.add(value)
        }
        resolved = true
      } else {
        suffix += 2
      }
    }
    if (!resolved) {
      for (const id of group) labels.set(id, id)
    }
  }
  return labels
}

const IMAGE_DATASET_ID = /^images-([0-9a-f]{32})$/i
const IMAGE_DATASET_IN_TEXT = /images-([0-9a-f]{32})/gi

function shortImageDataset(hex: string) {
  return `Свои изображения · ${hex.slice(0, 4).toLowerCase()}…${hex.slice(-4).toLowerCase()}`
}

/** Human-readable dataset label; service IDs such as images-<32hex> stay compact. */
export function formatDatasetLabel(id?: string, name?: string) {
  const rawId = (id ?? '').trim()
  const rawName = (name ?? '').trim()
  const fromId = IMAGE_DATASET_ID.exec(rawId)
  if (fromId) return shortImageDataset(fromId[1])
  const fromName = IMAGE_DATASET_ID.exec(rawName)
  if (fromName) return shortImageDataset(fromName[1])
  return rawName || rawId
}

export function shortenDatasetText(text: string) {
  if (!text) return text
  return text.replace(IMAGE_DATASET_IN_TEXT, (_match, hex: string) => shortImageDataset(hex))
}

const ESTIMATOR_LABELS: Record<string, string> = {
  baseline: 'Базовая модель',
  tree: 'Дерево решений',
  forest: 'Случайный лес',
  boost: 'Градиентный бустинг',
}

export function modelMethodLabel(model: Model) {
  const cfg = model.config
  if (cfg.algorithm === 'table') {
    if (cfg.estimator === 'linear')
      return cfg.task === 'classification' ? 'Логистическая регрессия' : 'Линейная регрессия'
    return ESTIMATOR_LABELS[cfg.estimator] ?? 'Табличная модель'
  }
  return algorithms[cfg.algorithm]?.title ?? String(cfg.algorithm)
}

const KNOWN_METHOD_LABELS = [
  'Метод k-ближайших соседей',
  'Дерево решений',
  'Линейная регрессия',
  'Градиентный спуск',
  'Логистическая регрессия',
  'Базовая модель',
  'Случайный лес',
  'Градиентный бустинг',
  'Табличная модель',
]

/** Maps legacy technical method strings and API labels to one canonical Russian label. */
export function canonicalMethod(raw: string | undefined | null, model?: Model) {
  if (model) return modelMethodLabel(model)
  const value = (raw ?? '').trim()
  if (!value) return ''
  if (value === 'all') return 'all'
  const lower = normalizeText(value)
  for (const label of KNOWN_METHOD_LABELS) {
    if (lower.includes(normalizeText(label))) return label
  }
  if (lower.includes('boost')) return 'Градиентный бустинг'
  if (lower.includes('forest')) return 'Случайный лес'
  if (lower.includes('baseline')) return 'Базовая модель'
  if (lower.includes('linear') || lower.includes('logistic'))
    return lower.includes('classification') || lower.includes('logistic')
      ? 'Логистическая регрессия'
      : 'Линейная регрессия'
  if (lower.includes('tree')) return 'Дерево решений'
  if (lower.includes('knn') || lower.includes('k-nn') || lower.includes('k ближайш'))
    return 'Метод k-ближайших соседей'
  if (lower === 'gd' || lower.includes('градиентн')) return 'Градиентный спуск'
  return value
}

export function sourceOfModel(model: Model): ExperimentSource {
  const cfg = model.config
  if (cfg.algorithm !== 'table') return 'classic'
  if (cfg.tuning || (model.job_id && !cfg.comparison)) return 'tuning'
  if (cfg.comparison) return 'comparison'
  return 'single'
}

export function isModelSource(source: string): source is 'classic' | 'single' | 'comparison' | 'tuning' {
  return source === 'classic' || source === 'single' || source === 'comparison' || source === 'tuning'
}

function metricName(key: keyof typeof metricNames) {
  return metricNames[key] ?? key
}

function featuresText(count: number) {
  const mod10 = count % 10
  const mod100 = count % 100
  const word =
    mod10 === 1 && mod100 !== 11
      ? 'признак'
      : mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)
        ? 'признака'
        : 'признаков'
  return `${count} ${word}`
}

export function dateInfo(raw: string) {
  const date = new Date(raw)
  if (Number.isNaN(date.getTime())) {
    const text = raw.trim() || 'Дата не указана'
    return { text, search: text, date: undefined as Date | undefined, iso: raw }
  }
  const pad = (value: number) => String(value).padStart(2, '0')
  const iso = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
  const long = date.toLocaleDateString('ru', { day: 'numeric', month: 'long', year: 'numeric' })
  const month = date.toLocaleDateString('ru', { month: 'long' })
  const text = date.toLocaleString('ru')
  return { text, search: [raw, text, iso, long, month].join(' '), date, iso }
}

export function scoreInfo(scores: Model['scores']) {
  if ('accuracy' in scores) {
    if (Number.isFinite(scores.f1)) {
      return {
        task: 'Классификация',
        label: 'F1 macro',
        sample: 'тест',
        metricLabel: 'F1 macro · тест',
        value: scores.f1,
        text: scores.f1.toFixed(3).replace('.', ','),
      }
    }
    return {
      task: 'Классификация',
      label: 'Accuracy',
      sample: 'тест',
      metricLabel: 'Accuracy · тест',
      value: scores.accuracy,
      text: Number.isFinite(scores.accuracy) ? percent(scores.accuracy) : '—',
    }
  }
  if (typeof scores.r2 === 'number' && Number.isFinite(scores.r2)) {
    return {
      task: 'Регрессия',
      label: 'R²',
      sample: 'тест',
      metricLabel: 'R² · тест',
      value: scores.r2,
      text: number(scores.r2),
    }
  }
  if (Number.isFinite(scores.mae)) {
    return {
      task: 'Регрессия',
      label: 'MAE',
      sample: 'тест',
      metricLabel: 'MAE · тест',
      value: scores.mae,
      text: number(scores.mae),
    }
  }
  return {
    task: 'Регрессия',
    label: 'R²',
    sample: 'тест',
    metricLabel: 'R² · тест',
    value: Number.NaN,
    text: '—',
  }
}

export type ModelInfo = {
  source: ExperimentSource
  datasetId: string
  algorithmTitle: string
  title: string
  task: string
  summary: string
  features: string[]
  target: string
  dateText: string
  idText: string
  metricLabel: string
  metricValue: string
  metric?: ExperimentMetric
  search: string
  cv: string
}

export function describeModel(model: Model, datasetName: string): ModelInfo {
  const cfg = model.config
  const table = cfg.algorithm === 'table'
  const source = sourceOfModel(model)
  const algorithmInfo = cfg.algorithm === 'table' ? undefined : algorithms[cfg.algorithm]
  const algorithmTitle = table
    ? tableName(cfg)
    : (algorithmInfo?.title ?? String(cfg.algorithm ?? 'Модель'))
  let params = ''
  if (cfg.algorithm === 'knn') {
    if (typeof cfg.k === 'number') params = `, k = ${cfg.k}`
  } else if (cfg.algorithm === 'tree') {
    if (typeof cfg.depth === 'number') params = `, глубина ${cfg.depth}`
  } else if (cfg.algorithm === 'gd') {
    const gd = [
      typeof cfg.rate === 'number' ? `α = ${cfg.rate}` : '',
      typeof cfg.steps === 'number' ? `шагов: ${cfg.steps}` : '',
    ].filter(Boolean)
    if (gd.length) params = `, ${gd.join(', ')}`
  }
  const features = table
    ? Array.isArray(cfg.features)
      ? cfg.features
      : []
    : [cfg.x, cfg.y].filter(Boolean)
  const target = cfg.target || ''
  const title = `${datasetName} · ${algorithmTitle}${params}`
  const date = dateInfo(model.date)
  const score = scoreInfo(model.scores)
  const cv = table
    ? cfg.tuning
      ? `Выбор по ${metricName(cfg.tuning.metric)} · CV ${cfg.tuning.folds}`
      : cfg.comparison
        ? `Выбор по ${metricName(cfg.comparison.metric)} · CV ${cfg.comparison.folds}`
        : ''
    : ''
  const summary = `Цель: ${target || '—'} · ${featuresText(features.length)}${cv ? ` · ${cv}` : ''}`
  const methodKey = table ? cfg.estimator : cfg.algorithm
  const algorithmAlias = table
    ? `${cfg.estimator} ${tableName(cfg)}`
    : `${algorithmInfo?.short ?? cfg.algorithm ?? ''} ${algorithmInfo?.hint ?? ''}`.trim()
  const search = normalizeText(
    [
      title,
      model.name ?? '',
      datasetName,
      cfg.dataset,
      algorithmTitle,
      methodKey,
      algorithmAlias,
      params,
      source,
      SOURCE_LABELS[source],
      SOURCE_SEARCH[source],
      score.task,
      table ? cfg.task : '',
      score.metricLabel,
      score.text,
      target,
      summary,
      ...features,
      ...features.map((name) => feature(cfg.dataset, name)),
      date.search,
      model.id,
      shortId(model.id, 12),
      model.run_id ?? '',
      model.job_id ?? '',
      model.task_id ?? '',
    ].join(' '),
  )
  const metric =
    Number.isFinite(score.value) && score.label !== 'R²' && score.value !== null
      ? { label: score.label, value: score.value, sample: score.sample }
      : undefined
  return {
    source,
    datasetId: cfg.dataset,
    algorithmTitle,
    title,
    task: score.task,
    summary,
    features,
    target,
    dateText: date.text,
    idText: shortId(model.id, 8),
    metricLabel: score.metricLabel,
    metricValue: score.text,
    metric,
    search,
    cv,
  }
}

export function modelEntry(
  model: Model,
  datasetName: string,
  info = describeModel(model, datasetName),
): ExperimentEntry {
  const cfg = model.config
  const tool = cfg.algorithm === 'table' ? 'practice' : `lab/${cfg.algorithm}`
  const method = modelMethodLabel(model)
  return {
    source: info.source,
    id: model.id,
    date: model.date,
    status: model.available === false ? 'unknown' : 'complete',
    title: info.title,
    tool,
    href: `#practice/saved/${encodeURIComponent(model.id)}`,
    dataset: cfg.dataset,
    method,
    target: info.target || undefined,
    metric: info.metric,
    task_id: model.task_id,
    model_ids: [model.id],
    available: model.available !== false,
  }
}

export function modelSearchText(
  model: Model,
  info: ModelInfo,
  datasetName: string,
  extra: string[] = [],
) {
  return normalizeText(
    [
      info.search,
      model.name ?? '',
      datasetName,
      model.config.dataset,
      ...extra,
    ].join(' '),
  )
}

function asFinite(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

export function normalizeMetric(raw: unknown): ExperimentMetric | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined
  const item = raw as Record<string, unknown>
  const value = asFinite(item.value)
  if (typeof item.label !== 'string' || value === undefined) return undefined
  const sample = typeof item.sample === 'string' ? item.sample : ''
  return { label: item.label, value, sample }
}

export function normalizeEntry(raw: unknown): ExperimentEntry | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const r = raw as Record<string, unknown>
  if (typeof r.id !== 'string' || !r.id) return null
  if (typeof r.source !== 'string' || !SOURCE_SET.has(r.source)) return null
  const modelIds = Array.isArray(r.model_ids)
    ? r.model_ids.filter((value): value is string => typeof value === 'string' && value.length > 0)
    : []
  const status =
    typeof r.status === 'string' && STATUS_SET.has(r.status)
      ? (r.status as ExperimentStatus)
      : 'unknown'
  return {
    source: r.source as ExperimentSource,
    id: r.id,
    date: typeof r.date === 'string' ? r.date : '',
    status,
    title: typeof r.title === 'string' && r.title.trim() ? r.title : r.id,
    tool: typeof r.tool === 'string' ? r.tool : '',
    href: typeof r.href === 'string' ? r.href : '',
    dataset: typeof r.dataset === 'string' && r.dataset ? r.dataset : undefined,
    method: typeof r.method === 'string' && r.method ? r.method : undefined,
    target: typeof r.target === 'string' && r.target ? r.target : undefined,
    metric: normalizeMetric(r.metric),
    progress: typeof r.progress === 'string' && r.progress ? r.progress : undefined,
    task_id: typeof r.task_id === 'string' && r.task_id ? r.task_id : undefined,
    model_ids: modelIds,
    available: r.available !== false,
    error: typeof r.error === 'string' && r.error ? r.error : undefined,
  }
}

export function normalizeExperiments(raw: unknown): { items: ExperimentEntry[]; warnings: string[] } {
  if (!raw || typeof raw !== 'object') return { items: [], warnings: [] }
  const data = raw as Record<string, unknown>
  const items = Array.isArray(data.items)
    ? data.items
        .map(normalizeEntry)
        .filter((entry): entry is ExperimentEntry => entry !== null)
    : []
  const warnings = Array.isArray(data.warnings)
    ? data.warnings.filter((value): value is string => typeof value === 'string')
    : []
  return { items, warnings }
}

export function normalizeDetail(raw: unknown): ExperimentDetail | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const data = raw as Record<string, unknown>
  const source = data.item && typeof data.item === 'object' ? data.item : data
  const entry = normalizeEntry(source)
  if (!entry) return null
  return { ...entry, config: (source as Record<string, unknown>).config }
}

export function normalizeWarningMessage(error: unknown) {
  return error instanceof Error && error.message ? error.message : 'Не удалось выполнить запрос.'
}

export function statusTone(status: ExperimentStatus) {
  if (status === 'complete') return 'success'
  if (status === 'error') return 'danger'
  if (status === 'choice') return 'attention'
  if (status === 'running' || status === 'queued') return 'active'
  return 'muted'
}

export function isActiveStatus(status: ExperimentStatus) {
  return status === 'running' || status === 'queued'
}

export function statusMatches(filter: StatusFilter, status: ExperimentStatus) {
  if (filter === 'all') return true
  if (filter === 'active') return status === 'running' || status === 'queued'
  return status === filter
}

const TOOL_NAMES: Record<string, string> = {
  practice: 'Практикум',
  'lab/l05': 'L05 · Нейросети',
  'lab/l06': 'L06 · Свёртки',
  'lab/l06/cnn': 'L06 · CNN',
  'lab/l07': 'L07 · Оптимизация',
  'lab/l07/training': 'L07 · Обучение',
  'lab/l08': 'L08 · Архитектуры',
  'lab/l08/training': 'L08 · Архитектуры CNN',
  'lab/l09': 'L09 · RNN',
  'lab/l09/forecast': 'L09 · Прогноз',
  'lab/l09/text': 'L09 · Текст',
  'lab/l10': 'L10 · Трансформеры',
  'lab/l10/news': 'L10 · Новости',
  'lab/l10/generation': 'L10 · Генерация',
  'lab/l10/vit': 'L10 · ViT',
  'lab/l11': 'L11 · Сегментация',
  'lab/l11/detection': 'L11 · Детекция',
  'lab/l11/upsampling': 'L11 · Апскейлинг',
  'lab/l11/photo': 'L11 · Фото',
  'lab/l12': 'L12 · Представления',
  'lab/l12/ae': 'L12 · Автоэнкодеры',
  'lab/l12/clip': 'L12 · CLIP',
  'lab/l13': 'L13 · Генерация',
  'lab/l13/gan': 'L13 · GAN',
  'lab/l13/ddpm': 'L13 · DDPM',
  'lab/l13/images': 'L13.1 · Изображения',
  'lab/l14': 'L14 · Объяснимость',
  'lab/l15': 'L15 · RL',
  'lab/l15/cartpole': 'L15 · CartPole',
  'lab/l04': 'L04 · Анализ данных',
}

export function toolLabel(tool: string) {
  if (!tool) return 'Инструмент не указан'
  if (TOOL_NAMES[tool]) return TOOL_NAMES[tool]
  if (tool.startsWith('lab/knn')) return 'Лаборатория · k-NN'
  if (tool.startsWith('lab/tree')) return 'Лаборатория · Дерево решений'
  if (tool.startsWith('lab/linear')) return 'Лаборатория · Линейная регрессия'
  if (tool.startsWith('lab/gd')) return 'Лаборатория · Градиентный спуск'
  return tool
}

export function metricValueText(metric: ExperimentMetric) {
  if (/accuracy|доля|верн/i.test(metric.label) && metric.value >= 0 && metric.value <= 1)
    return percent(metric.value)
  if (Math.abs(metric.value) <= 1) return metric.value.toFixed(3).replace('.', ',')
  return number(metric.value)
}

export function formatEntryDate(raw: string) {
  return dateInfo(raw).text
}

export function dayLabel(raw: string) {
  const date = new Date(raw)
  if (Number.isNaN(date.getTime())) return 'Дата не указана'
  const now = new Date()
  const startOf = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
  const diff = Math.round((startOf(now) - startOf(date)) / 86400000)
  if (diff === 0) return 'Сегодня'
  if (diff === 1) return 'Вчера'
  return date.toLocaleDateString('ru', { day: 'numeric', month: 'long', year: 'numeric' })
}

export type ModelsListRoute = {
  kind: 'list'
  view: 'all' | 'saved'
  params: URLSearchParams
  path: string
  query: string
}
export type ModelsDetailRoute = { kind: 'detail'; source: string; id: string; path: string }
export type ModelsRoute = ModelsListRoute | ModelsDetailRoute

function safeDecode(value: string) {
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}

export function parseModelsRoute(route: string): ModelsRoute {
  const queryStart = route.indexOf('?')
  const pathPart = (queryStart === -1 ? route : route.slice(0, queryStart)).replace(/\/+$/, '')
  const query = queryStart === -1 ? '' : route.slice(queryStart + 1)
  const params = new URLSearchParams(query)
  const segments = pathPart.split('/').filter((segment, index) => index === 0 || segment.length > 0)
  if (segments[0] === 'models' && segments.length >= 2) {
    if (segments.length === 2) {
      return { kind: 'detail', source: '', id: safeDecode(segments[1]), path: pathPart }
    }
    return {
      kind: 'detail',
      source: safeDecode(segments[1]),
      id: safeDecode(segments.slice(2).join('/')),
      path: pathPart,
    }
  }
  return {
    kind: 'list',
    view: params.get('view') === 'saved' ? 'saved' : 'all',
    params,
    path: pathPart || 'models',
    query,
  }
}

const FILTER_PARAM_KEYS = ['q', 'query', 'source', 'dataset', 'tool', 'task', 'status', 'method', 'period']

export function hasUrlFilterParams(params: URLSearchParams) {
  return FILTER_PARAM_KEYS.some((key) => params.has(key))
}

export function filtersFromParams(params: URLSearchParams, view: FilterView = 'all'): JournalFilters {
  const query = params.get('q') ?? params.get('query') ?? ''
  return {
    query,
    source: sourceAllowedForView(sourceFilterOf(params.get('source')), view),
    dataset: params.get('dataset') || 'all',
    tool: params.get('tool') || '',
    task: params.get('task') || '',
    status: statusFilterOf(params.get('status')),
    method: canonicalMethod(params.get('method')) || 'all',
    period: periodFilterOf(params.get('period')),
  }
}

function filterStorageKey(view: FilterView) {
  return `${FILTERS_STORAGE_KEY}:${view}`
}

export function readStoredFilters(view: FilterView = 'all'): JournalFilters {
  try {
    let raw = window.sessionStorage.getItem(filterStorageKey(view))
    if (!raw && view === 'all') raw = window.sessionStorage.getItem(FILTERS_STORAGE_KEY)
    if (!raw) return { ...DEFAULT_FILTERS }
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return { ...DEFAULT_FILTERS }
    const stored = parsed as Record<string, unknown>
    return {
      query: typeof stored.query === 'string' ? stored.query : '',
      source: sourceAllowedForView(sourceFilterOf(stored.source), view),
      dataset:
        typeof stored.dataset === 'string' && stored.dataset.length > 0 ? stored.dataset : 'all',
      tool: typeof stored.tool === 'string' ? stored.tool : '',
      task: typeof stored.task === 'string' ? stored.task : '',
      status: statusFilterOf(stored.status),
      method:
        typeof stored.method === 'string' && stored.method.length > 0
          ? canonicalMethod(stored.method) || 'all'
          : 'all',
      period: periodFilterOf(stored.period),
    }
  } catch {
    return { ...DEFAULT_FILTERS }
  }
}

export function writeStoredFilters(filters: JournalFilters, view: FilterView = 'all') {
  try {
    window.sessionStorage.setItem(filterStorageKey(view), JSON.stringify(filters))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function rememberReturnRoute(route: string) {
  try {
    window.sessionStorage.setItem(RETURN_ROUTE_KEY, route)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function readReturnRoute() {
  try {
    const value = window.sessionStorage.getItem(RETURN_ROUTE_KEY)
    return value && value.startsWith('models') ? value : undefined
  } catch {
    return undefined
  }
}

export function clearReturnRoute() {
  try {
    window.sessionStorage.removeItem(RETURN_ROUTE_KEY)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function filtersToParams(filters: Partial<JournalFilters>) {
  const params = new URLSearchParams()
  const merged = { ...DEFAULT_FILTERS, ...filters }
  if (merged.query) params.set('q', merged.query)
  if (merged.source !== 'all') params.set('source', merged.source)
  if (merged.dataset !== 'all') params.set('dataset', merged.dataset)
  if (merged.tool) params.set('tool', merged.tool)
  if (merged.task) params.set('task', merged.task)
  if (merged.status !== 'all') params.set('status', merged.status)
  if (merged.method !== 'all') params.set('method', merged.method)
  if (merged.period !== 'all') params.set('period', merged.period)
  return params
}

export function rememberListRoute(route: string) {
  try {
    window.sessionStorage.setItem(LIST_ROUTE_KEY, route)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function readListRoute() {
  try {
    const value = window.sessionStorage.getItem(LIST_ROUTE_KEY)
    return value && value.startsWith('models') ? value : undefined
  } catch {
    return undefined
  }
}

/** Link back to the list the user came from; plain #models is the general journal. */
export function modelsBackHref() {
  const stored = readListRoute()
  return stored ? `#${stored}` : '#models'
}

export type JournalPosition = { route: string; scrollY: number; focusKey: string; at: number }

export function readJournalPosition(): JournalPosition | undefined {
  try {
    const raw = window.sessionStorage.getItem(POSITION_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Partial<JournalPosition>
    if (
      typeof parsed.route !== 'string' ||
      typeof parsed.scrollY !== 'number' ||
      !Number.isFinite(parsed.scrollY)
    )
      return undefined
    return {
      route: parsed.route,
      scrollY: Math.max(0, parsed.scrollY),
      focusKey: typeof parsed.focusKey === 'string' ? parsed.focusKey : '',
      at: typeof parsed.at === 'number' ? parsed.at : 0,
    }
  } catch {
    return undefined
  }
}

export function writeJournalPosition(position: JournalPosition) {
  try {
    window.sessionStorage.setItem(POSITION_KEY, JSON.stringify(position))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function modelConfigLabel(cfg: Config | TableConfig | undefined) {
  if (!cfg) return 'Конфигурация не сохранена'
  if (cfg.algorithm === 'table') return tableName(cfg)
  return algorithms[cfg.algorithm]?.title ?? cfg.algorithm
}
