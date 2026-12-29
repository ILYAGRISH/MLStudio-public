import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import {
  Activity,
  ArrowLeft,
  Bookmark,
  CalendarDays,
  ChevronDown,
  Clock,
  Database,
  Download,
  ExternalLink,
  FlaskConical,
  History,
  Info,
  LoaderCircle,
  RefreshCw,
  Search,
  SearchX,
  SlidersHorizontal,
  X,
} from 'lucide-react'
import { api, type Model, type Studio } from './api'
import ResultActions from './ResultActions'
import { taskDisplayName, taskHref, useTaskNames, type TaskNameMap } from './ExperimentTasks'
import {
  DEFAULT_FILTERS,
  STATUS_FILTER_OPTIONS,
  STATUS_LABELS,
  STATUS_SEARCH,
  SOURCE_FILTER_OPTIONS,
  SOURCE_LABELS,
  SOURCE_SEARCH,
  canonicalMethod,
  describeModel,
  dayLabel,
  distinctShortIdLabels,
  filtersFromParams,
  formatDatasetLabel,
  formatEntryDate,
  hasUrlFilterParams,
  isActiveStatus,
  isModelSource,
  metricValueText,
  modelEntry,
  modelMethodLabel,
  modelSearchText,
  normalizeEntry,
  normalizeExperiments,
  normalizeText,
  normalizeWarningMessage,
  readJournalPosition,
  readListRoute,
  readStoredFilters,
  rememberListRoute,
  shortenDatasetText,
  shortId,
  sourceFilterOptions,
  sourceOfModel,
  statusFilterOf,
  statusMatches,
  statusTone,
  toolLabel,
  writeJournalPosition,
  writeStoredFilters,
  type ExperimentEntry,
  type ExperimentsResponse,
  type JournalFilters,
  type ModelInfo,
  type PeriodFilter,
  type SourceFilter,
  type StatusFilter,
} from './ExperimentShared'
import './savedModels.css'

export type ExperimentJournalProps = {
  studio: Studio
  predict: (model: Model) => void
  route: string
  view: 'all' | 'saved'
  params: URLSearchParams
}

type ModelCardData = {
  model: Model
  info: ModelInfo
  entry: ExperimentEntry
  datasetName: string
  datasetId: string
  search: string
}

type JournalItem = {
  key: string
  kind: 'model' | 'entry'
  entry: ExperimentEntry
  card?: ModelCardData
  linked: ModelCardData[]
  search: string
  datasetId: string
  taskIds: string[]
  method: string
}

const QUICK_STATUSES: { value: StatusFilter; label: string }[] = [
  { value: 'all', label: 'Все' },
  { value: 'active', label: 'Выполняются' },
  { value: 'choice', label: 'Требуют выбора' },
  { value: 'complete', label: 'Завершены' },
  { value: 'error', label: 'Ошибки' },
]

const PERIOD_OPTIONS: { value: PeriodFilter; label: string }[] = [
  { value: 'all', label: 'За всё время' },
  { value: 'today', label: 'Сегодня' },
  { value: '7d', label: '7 дней' },
  { value: '30d', label: '30 дней' },
]

const LAB_LINKS = [
  ['#lab/l05', 'L05 · MLP'],
  ['#lab/l06/cnn', 'L06 · CNN'],
  ['#lab/l07/training', 'L07 · Обучение'],
  ['#lab/l08/training', 'L08 · Архитектуры'],
  ['#lab/l09/forecast', 'L09 · Прогноз'],
  ['#lab/l09/text', 'L09 · Текст'],
  ['#lab/l10/news', 'L10 · Новости BBC'],
  ['#lab/l12/ae', 'L12 · Автоэнкодеры'],
  ['#lab/l13/gan', 'L13 · GAN'],
  ['#lab/l13/ddpm', 'L13 · DDPM'],
  ['#lab/l13/images', 'L13.1 · Свои изображения'],
  ['#lab/l15/cartpole', 'L15 · CartPole'],
] as const

function focusKeyOf(element: Element | null): string {
  if (!(element instanceof HTMLElement)) return ''
  const marked = element.closest('[data-journal-focus]')
  if (marked instanceof HTMLElement && marked.dataset.journalFocus) return marked.dataset.journalFocus
  return element.id ? `id:${element.id}` : ''
}

function findFocusTarget(key: string): HTMLElement | null {
  if (!key) return null
  if (key.startsWith('id:')) return document.getElementById(key.slice(3))
  const nodes = document.querySelectorAll<HTMLElement>('[data-journal-focus]')
  for (const node of nodes) {
    if (node.dataset.journalFocus === key) return node
  }
  return null
}

function dateMs(raw: string) {
  const value = new Date(raw).getTime()
  return Number.isNaN(value) ? 0 : value
}

function entrySearchText(
  entry: ExperimentEntry,
  datasetName: string,
  linked: ModelCardData[],
  datasetId: string,
  method: string,
) {
  return normalizeText(
    [
      entry.title,
      shortenDatasetText(entry.title),
      entry.source,
      SOURCE_LABELS[entry.source],
      SOURCE_SEARCH[entry.source],
      entry.status,
      STATUS_LABELS[entry.status],
      STATUS_SEARCH[entry.status],
      entry.tool,
      toolLabel(entry.tool),
      entry.dataset ?? '',
      datasetId,
      datasetName,
      formatDatasetLabel(entry.dataset, datasetName),
      entry.method ?? '',
      method,
      entry.target ?? '',
      entry.metric ? `${entry.metric.label} ${entry.metric.value} ${entry.metric.sample}` : '',
      entry.progress ?? '',
      entry.error ?? '',
      entry.task_id ?? '',
      entry.id,
      shortId(entry.id, 12),
      entry.href,
      ...linked.map((card) => `${card.search} ${card.model.name ?? ''}`),
    ].join(' '),
  )
}

function periodStart(period: PeriodFilter) {
  if (period === 'all') return undefined
  const now = new Date()
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  if (period === 'today') return start
  if (period === '7d') return start - 6 * 86400000
  return start - 29 * 86400000
}

function MetricBlock({ entry }: { entry: ExperimentEntry }) {
  if (!entry.metric) return null
  const { metric } = entry
  return (
    <div
      className="saved-models__metric"
      title={`${metric.label}${metric.sample ? ` · ${metric.sample}` : ''}`}
    >
      <span className="saved-models__metric-label">
        {metric.label}
        {metric.sample ? ` · ${metric.sample}` : ''}
      </span>
      <strong className="saved-models__metric-value">{metricValueText(metric)}</strong>
    </div>
  )
}

function ModelCard({
  card,
  studio,
  predict,
  capturePosition,
  idLabel,
  taskNames,
}: {
  card: ModelCardData
  studio: Studio
  predict: (model: Model) => void
  capturePosition: (focusKey?: string) => void
  idLabel?: string
  taskNames: TaskNameMap
}) {
  const { model, info } = card
  const titleId = `model-title-${model.id}`
  const detailHref = `#models/${encodeURIComponent(info.source)}/${encodeURIComponent(model.id)}`
  const openHref = `#practice/saved/${encodeURIComponent(model.id)}`
  const unavailable = model.available === false
  const taskId = model.task_id
  return (
    <article
      className="saved-models__card"
      aria-labelledby={titleId}
      data-source={info.source}
      data-status="complete"
    >
      <div className="saved-models__main">
        <div className="saved-models__card-head">
          <h2 id={titleId} className="saved-models__title">
            <a
              href={detailHref}
              data-journal-focus={`detail:${info.source}:${model.id}`}
              onClick={() => capturePosition(`detail:${info.source}:${model.id}`)}
              title="Сведения о записи"
            >
              {model.name?.trim() ? model.name.trim() : info.title}
            </a>
          </h2>
          <span className={`saved-models__badge saved-models__badge--${info.source}`}>
            {SOURCE_LABELS[info.source]}
          </span>
          <span className="saved-models__badge saved-models__badge--task">{info.task}</span>
          {unavailable && (
            <span className="saved-models__badge saved-models__badge--danger">
              Файл модели недоступен
            </span>
          )}
        </div>
        {model.name?.trim() && <p className="saved-models__card-subtitle">{info.title}</p>}
        <p className="saved-models__meta">
          <span className="saved-models__meta-item">
            <CalendarDays size={14} aria-hidden="true" />
            <time dateTime={model.date}>{info.dateText}</time>
          </span>
          <span className="saved-models__meta-item">
            <Database size={14} aria-hidden="true" />
            {card.datasetName}
          </span>
          {taskId && (
            <span className="saved-models__meta-item saved-models__meta-task" title={`Задача ${taskId}`}>
              Задача:{' '}
              {taskNames[taskId] ? (
                <a className="saved-models__meta-link" href={taskHref(taskId)}>
                  {taskNames[taskId]}
                </a>
              ) : (
                taskDisplayName(taskId, taskNames)
              )}
            </span>
          )}
          <span className="saved-models__id" title={`ID модели: ${model.id}`}>
            ID {idLabel ?? info.idText}
          </span>
        </p>
        <details className="saved-models__more">
          <summary>{info.summary}</summary>
          <p className="saved-models__features">
            {info.features.length
              ? `Признаки: ${info.features.join(', ')}`
              : 'Признаки не указаны'}
          </p>
        </details>
      </div>
      <div className="saved-models__side">
        <div className="saved-models__metric">
          <span className="saved-models__metric-label">{info.metricLabel}</span>
          <strong className="saved-models__metric-value">{info.metricValue}</strong>
        </div>
        <div className="saved-models__actions">
          <a
            className="saved-models__btn saved-models__btn--primary"
            href={openHref}
            data-journal-focus={`open:${model.id}`}
            onClick={() => capturePosition(`open:${model.id}`)}
          >
            <ExternalLink size={16} aria-hidden="true" />
            Открыть
          </a>
          <button
            type="button"
            className="saved-models__btn saved-models__btn--secondary"
            onClick={() => predict(model)}
            disabled={unavailable}
            title={
              unavailable
                ? 'Файл модели недоступен на диске'
                : 'Применить сохранённую модель к новой таблице и скачать XLSX'
            }
          >
            <Download size={16} aria-hidden="true" />
            Прогноз XLSX
          </button>
          <ResultActions model={model} studio={studio} />
        </div>
      </div>
    </article>
  )
}

function EntryCard({
  item,
  studio,
  predict,
  capturePosition,
  idLabel,
  taskNames,
}: {
  item: JournalItem
  studio: Studio
  predict: (model: Model) => void
  capturePosition: (focusKey?: string) => void
  idLabel?: string
  taskNames: TaskNameMap
}) {
  const { entry } = item
  const taskId = entry.task_id
  const linked = entry.source === 'job' ? item.linked : []
  const detailHref = `#models/${encodeURIComponent(entry.source)}/${encodeURIComponent(entry.id)}`
  const openHref = entry.href || detailHref
  const datasetName = entry.dataset ? formatDatasetLabel(entry.dataset, studio.datasets.find((dataset) => dataset.id === entry.dataset)?.name) : ''
  const method = item.method || canonicalMethod(entry.method)
  const focusKey = `entry-open:${entry.source}:${entry.id}`
  return (
    <article
      className="saved-models__card saved-models__card--entry"
      data-source={entry.source}
      data-status={entry.status}
    >
      <div className="saved-models__main">
        <div className="saved-models__card-head">
          <h2 className="saved-models__title">
            <a
              href={detailHref}
              data-journal-focus={`entry-detail:${entry.source}:${entry.id}`}
              onClick={() => capturePosition(`entry-detail:${entry.source}:${entry.id}`)}
              title="Сведения о запуске"
            >
              {shortenDatasetText(entry.title)}
            </a>
          </h2>
          <span className={`saved-models__badge saved-models__badge--${entry.source}`}>
            {SOURCE_LABELS[entry.source]}
          </span>
          <span
            className={`saved-models__badge saved-models__status saved-models__status--${statusTone(entry.status)}`}
          >
            {entry.status === 'running' && (
              <LoaderCircle size={13} className="saved-models__spin" aria-hidden="true" />
            )}
            {STATUS_LABELS[entry.status]}
          </span>
          {!entry.available && (
            <span className="saved-models__badge saved-models__badge--danger">Недоступно</span>
          )}
        </div>
        <p className="saved-models__meta">
          <span className="saved-models__meta-item">
            <CalendarDays size={14} aria-hidden="true" />
            <time dateTime={entry.date}>{formatEntryDate(entry.date)}</time>
          </span>
          {entry.tool && (
            <span className="saved-models__meta-item" title={entry.tool}>
              <FlaskConical size={14} aria-hidden="true" />
              {toolLabel(entry.tool)}
            </span>
          )}
          {datasetName && (
            <span className="saved-models__meta-item">
              <Database size={14} aria-hidden="true" />
              {datasetName}
            </span>
          )}
          {method && (
            <span className="saved-models__meta-item">
              <Activity size={14} aria-hidden="true" />
              {method}
            </span>
          )}
          {entry.target && <span className="saved-models__meta-item">Цель: {entry.target}</span>}
          {taskId && (
            <span className="saved-models__meta-item saved-models__meta-task" title={`Задача ${taskId}`}>
              Задача:{' '}
              {taskNames[taskId] ? (
                <a className="saved-models__meta-link" href={taskHref(taskId)}>
                  {taskNames[taskId]}
                </a>
              ) : (
                taskDisplayName(taskId, taskNames)
              )}
            </span>
          )}
          <span className="saved-models__id" title={`ID запуска: ${entry.id}`}>
            ID {idLabel ?? shortId(entry.id, 8)}
          </span>
        </p>
        {entry.progress && (
          <p className="saved-models__progress" role="status">
            <Clock size={14} aria-hidden="true" />
            {entry.progress}
          </p>
        )}
        {entry.error && (
          <p className="saved-models__error" role="alert">
            {entry.error}
          </p>
        )}
        {!entry.available && (
          <p className="saved-models__unavailable">
            Запуск или его файлы сейчас недоступны. Запись остаётся в журнале для справки.
          </p>
        )}
        {entry.source === 'job' && linked.length > 0 && (
          <div className="saved-models__linked" aria-label="Связанные модели">
            <span className="saved-models__linked-label">Модели задания:</span>
            <ul className="saved-models__linked-list">
              {linked.map((card) => {
                const model = card.model
                const modelSource = sourceOfModel(model)
                const modelDetail = `#models/${modelSource}/${encodeURIComponent(model.id)}`
                return (
                  <li key={model.id} className="saved-models__linked-item">
                    <a
                      className="saved-models__linked-link"
                      href={modelDetail}
                      data-journal-focus={`linked:${model.id}`}
                      onClick={() => capturePosition(`linked:${model.id}`)}
                      title={`Модель ${model.id}`}
                    >
                      {model.name || card.info.title}
                    </a>
                    {model.available !== false && (
                      <button
                        type="button"
                        className="saved-models__link-btn"
                        onClick={() => predict(model)}
                        title="Прогноз XLSX по этой модели"
                      >
                        <Download size={14} aria-hidden="true" />
                        Прогноз XLSX
                      </button>
                    )}
                    <ResultActions model={model} studio={studio} />
                  </li>
                )
              })}
            </ul>
          </div>
        )}
      </div>
      <div className="saved-models__side">
        <MetricBlock entry={entry} />
        <div className="saved-models__actions">
          <a
            className="saved-models__btn saved-models__btn--primary"
            href={openHref}
            data-journal-focus={focusKey}
            onClick={() => capturePosition(focusKey)}
            title={entry.available ? entry.href || 'Открыть запись' : 'Запись может быть недоступна'}
          >
            <ExternalLink size={16} aria-hidden="true" />
            Открыть
          </a>
        </div>
      </div>
    </article>
  )
}
function savedCardFor(model: Model, datasetNames: Map<string, string>): ModelCardData {
  const rawDatasetName = datasetNames.get(model.config.dataset) ?? model.config.dataset
  const datasetName = formatDatasetLabel(model.config.dataset, rawDatasetName)
  const info = describeModel(model, datasetName)
  const entry = modelEntry(model, datasetName, info)
  const search = modelSearchText(model, info, datasetName, [
    rawDatasetName,
    shortenDatasetText(info.title),
    entry.title,
    entry.source,
    entry.status,
    entry.tool,
    toolLabel(entry.tool),
    entry.method ?? '',
    entry.target ?? '',
    entry.error ?? '',
    modelMethodLabel(model),
  ])
  return {
    model,
    info,
    entry,
    datasetName,
    datasetId: model.config.dataset,
    search,
  }
}

export default function ExperimentJournal({
  studio,
  predict,
  route,
  view,
  params,
}: ExperimentJournalProps) {
  const savedOnly = view === 'saved'
  const uid = useId()
  const [filters, setFilters] = useState<JournalFilters>(() => {
    const storedRoute = readListRoute()
    return hasUrlFilterParams(params) && storedRoute !== route
      ? filtersFromParams(params, view)
      : readStoredFilters(view)
  })
  const [filtersOpen, setFiltersOpen] = useState(false)
  const searchRef = useRef<HTMLInputElement>(null)
  const [remote, setRemote] = useState<ExperimentEntry[] | undefined>(undefined)
  const [warnings, setWarnings] = useState<string[]>([])
  const [apiError, setApiError] = useState('')
  const [loading, setLoading] = useState(!savedOnly)
  const inFlight = useRef(false)
  const restored = useRef(false)

  useEffect(() => {
    writeStoredFilters(filters, view)
  }, [filters, view])

  useEffect(() => {
    rememberListRoute(route)
  }, [route])

  const datasetNames = useMemo(
    () => new Map(studio.datasets.map((dataset) => [dataset.id, dataset.name])),
    [studio.datasets],
  )

  const allCards = useMemo(
    () => studio.saved.map((model) => savedCardFor(model, datasetNames)),
    [studio.saved, datasetNames],
  )
  const cardById = useMemo(() => new Map(allCards.map((card) => [card.model.id, card])), [allCards])

  const refresh = useCallback(async (silent = false) => {
    if (inFlight.current) return
    inFlight.current = true
    if (!silent) setLoading(true)
    try {
      const data = await api<ExperimentsResponse>('experiments')
      const normalized = normalizeExperiments(data)
      setRemote(normalized.items)
      setWarnings(normalized.warnings)
      setApiError('')
    } catch (error) {
      const message = normalizeWarningMessage(error)
      setApiError(message)
      if (!silent) {
        setRemote([])
        setWarnings([])
      }
    } finally {
      inFlight.current = false
      if (!silent) setLoading(false)
    }
  }, [])

  const savedSignature = useMemo(
    () => studio.saved.map((model) => `${model.id}:${model.available ?? ''}:${model.has_report ?? ''}`).join('|'),
    [studio.saved],
  )

  useEffect(() => {
    if (savedOnly) return
    void refresh(false)
  }, [savedOnly, savedSignature, refresh])

  const hasActiveRemote = useMemo(
    () => Boolean(remote?.some((entry) => isActiveStatus(entry.status))),
    [remote],
  )

  useEffect(() => {
    if (savedOnly || !hasActiveRemote) return
    const timer = window.setInterval(() => {
      void refresh(true)
    }, 2000)
    return () => window.clearInterval(timer)
  }, [savedOnly, hasActiveRemote, refresh])

  useEffect(() => {
    if (!hasActiveRemote) return
    const onOnline = () => {
      void refresh(true)
    }
    window.addEventListener('online', onOnline)
    return () => window.removeEventListener('online', onOnline)
  }, [hasActiveRemote, refresh])

  const items = useMemo<JournalItem[]>(() => {
    const modelItem = (
      card: ModelCardData,
      extraTaskId?: string,
      extraSearch?: string,
    ): JournalItem => {
      const taskIds = new Set<string>()
      if (card.model.task_id) taskIds.add(card.model.task_id)
      if (extraTaskId) taskIds.add(extraTaskId)
      return {
        key: `model:${card.model.id}`,
        kind: 'model',
        entry: card.entry,
        card,
        linked: [],
        search: extraSearch ? normalizeText(`${card.search} ${extraSearch}`) : card.search,
        datasetId: card.datasetId,
        taskIds: [...taskIds],
        method: card.entry.method ?? modelMethodLabel(card.model),
      }
    }
    if (savedOnly) return allCards.map((card) => modelItem(card))
    const remoteItems: JournalItem[] = []
    const seen = new Set<string>()
    for (const raw of remote ?? []) {
      const entry = normalizeEntry(raw)
      if (!entry) continue
      const savedCard = isModelSource(entry.source) ? cardById.get(entry.id) : undefined
      if (savedCard) {
        const key = `model:${savedCard.model.id}`
        if (seen.has(key)) continue
        seen.add(key)
        const extraSearch = [
          entry.title,
          shortenDatasetText(entry.title),
          entry.status,
          STATUS_LABELS[entry.status],
          entry.progress ?? '',
          entry.error ?? '',
          entry.metric ? `${entry.metric.label} ${entry.metric.value} ${entry.metric.sample}` : '',
          entry.task_id ?? '',
        ].join(' ')
        remoteItems.push(modelItem(savedCard, entry.task_id, extraSearch))
        continue
      }
      const key = `entry:${entry.source}:${entry.id}`
      if (seen.has(key)) continue
      seen.add(key)
      const linked: ModelCardData[] = []
      if (entry.source === 'job' && entry.model_ids.length > 0) {
        const linkedSeen = new Set<string>()
        for (const id of entry.model_ids) {
          const card = cardById.get(id)
          if (!card || linkedSeen.has(card.model.id)) continue
          linkedSeen.add(card.model.id)
          linked.push(card)
        }
      }
      const datasetId = entry.dataset ?? linked[0]?.datasetId ?? ''
      const datasetName = datasetId
        ? formatDatasetLabel(datasetId, datasetNames.get(datasetId) ?? datasetId)
        : ''
      const method = canonicalMethod(entry.method)
      const search = entrySearchText(entry, datasetName, linked, datasetId, method)
      const taskIds = new Set<string>()
      if (entry.task_id) taskIds.add(entry.task_id)
      for (const card of linked) if (card.model.task_id) taskIds.add(card.model.task_id)
      remoteItems.push({
        key,
        kind: 'entry',
        entry,
        linked,
        search,
        datasetId,
        taskIds: [...taskIds],
        method,
      })
    }
    const jobModelIds = new Set<string>()
    for (const item of remoteItems) {
      if (item.kind === 'entry' && item.entry.source === 'job')
        for (const id of item.entry.model_ids) jobModelIds.add(id)
    }
    const uniqueRemote = remoteItems.filter(
      (item) => !(item.kind === 'model' && jobModelIds.has(item.entry.id)),
    )
    const represented = new Set<string>()
    for (const item of uniqueRemote) {
      for (const id of item.entry.model_ids) if (cardById.has(id)) represented.add(id)
    }
    const fallbackModels: JournalItem[] = allCards
      .filter((card) => !represented.has(card.model.id))
      .map((card) => modelItem(card))
    return [...uniqueRemote, ...fallbackModels].sort(
      (a, b) => dateMs(b.entry.date) - dateMs(a.entry.date),
    )
  }, [savedOnly, allCards, cardById, remote, datasetNames])

  const idLabels = useMemo(
    () => distinctShortIdLabels(items.map((item) => item.entry.id)),
    [items],
  )

  const taskIds = useMemo(() => {
    const ids = new Set<string>()
    if (filters.task) ids.add(filters.task)
    for (const item of items) {
      for (const id of item.taskIds) ids.add(id)
      if (item.entry.task_id) ids.add(item.entry.task_id)
      if (item.card?.model.task_id) ids.add(item.card.model.task_id)
    }
    return [...ids]
  }, [items, filters.task])
  const taskNames = useTaskNames(taskIds)

  const datasetOptions = useMemo(() => {
    const map = new Map<string, string>()
    for (const item of items) {
      if (!item.datasetId) continue
      if (!map.has(item.datasetId))
        map.set(item.datasetId, formatDatasetLabel(item.datasetId, datasetNames.get(item.datasetId)))
    }
    if (filters.dataset !== 'all' && !map.has(filters.dataset))
      map.set(
        filters.dataset,
        `${formatDatasetLabel(filters.dataset, datasetNames.get(filters.dataset))} (нет в журнале)`,
      )
    return [...map.entries()]
      .map(([id, label]) => ({ id, label }))
      .sort((a, b) => a.label.localeCompare(b.label, 'ru', { numeric: true }))
  }, [items, datasetNames, filters.dataset])

  const methodOptions = useMemo(() => {
    const methods = new Set<string>()
    for (const item of items) if (item.method) methods.add(item.method)
    if (filters.method !== 'all') methods.add(canonicalMethod(filters.method) || filters.method)
    return [...methods].sort((a, b) => a.localeCompare(b, 'ru', { numeric: true }))
  }, [items, filters.method])

  const tokens = useMemo(
    () => normalizeText(filters.query).split(' ').filter(Boolean),
    [filters.query],
  )
  const startMs = useMemo(() => periodStart(filters.period), [filters.period])

  const visible = useMemo(() => {
    return items.filter((item) => {
      const entry = item.entry
      if (filters.source !== 'all' && entry.source !== filters.source) return false
      if (filters.dataset !== 'all' && item.datasetId !== filters.dataset) return false
      if (filters.status !== 'all' && !statusMatches(filters.status, entry.status)) return false
      if (filters.method !== 'all' && item.method !== filters.method) return false
      if (filters.tool) {
        const tool = filters.tool
        const matchesTool =
          entry.tool === tool ||
          (tool.startsWith('lab/') && entry.tool.startsWith(tool.replace(/\/+$/, '') + '/'))
        if (!matchesTool) return false
      }
      if (filters.task && !item.taskIds.includes(filters.task)) return false
      if (startMs !== undefined) {
        const stamp = dateMs(entry.date)
        if (!stamp || stamp < startMs) return false
      }
      if (tokens.length > 0) {
        const taskTerms = item.taskIds
          .map((id) => taskNames[id] ?? '')
          .filter(Boolean)
          .join(' ')
        const haystack = taskTerms ? normalizeText(`${item.search} ${taskTerms}`) : item.search
        if (!tokens.every((token) => haystack.includes(token))) return false
      }
      return true
    })
  }, [items, filters, tokens, startMs, taskNames])

  const hasActiveFilters =
    filters.query !== '' ||
    filters.source !== 'all' ||
    filters.dataset !== 'all' ||
    filters.tool !== '' ||
    filters.task !== '' ||
    filters.status !== 'all' ||
    filters.method !== 'all' ||
    filters.period !== 'all'

  const activeFilterCount = [
    filters.source !== 'all',
    filters.dataset !== 'all',
    filters.tool !== '',
    filters.task !== '',
    filters.status !== 'all',
    filters.method !== 'all',
    filters.period !== 'all',
  ].filter(Boolean).length

  function updateFilters(patch: Partial<JournalFilters>) {
    setFilters((current) => ({ ...current, ...patch }))
  }

  function clearQuery() {
    updateFilters({ query: '' })
    searchRef.current?.focus()
  }

  function clearAll() {
    setFilters({ ...DEFAULT_FILTERS })
    window.requestAnimationFrame(() => searchRef.current?.focus())
  }

  function currentFocusKey() {
    return focusKeyOf(document.activeElement)
  }

  function capturePosition(focusKey = currentFocusKey()) {
    writeJournalPosition({
      route,
      scrollY: window.scrollY,
      focusKey,
      at: Date.now(),
    })
  }

  useEffect(() => {
    let timer: number | undefined
    const matchesRoute = () => (location.hash.slice(1) || 'lab') === route
    const onScroll = () => {
      if (timer !== undefined) return
      timer = window.setTimeout(() => {
        timer = undefined
        if (matchesRoute()) capturePosition()
      }, 50)
    }
    const onFocusIn = () => {
      if (matchesRoute()) capturePosition()
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    document.addEventListener('focusin', onFocusIn)
    return () => {
      if (timer !== undefined) window.clearTimeout(timer)
      window.removeEventListener('scroll', onScroll)
      document.removeEventListener('focusin', onFocusIn)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route])

  useEffect(() => {
    if (restored.current) return
    if (!savedOnly && loading && remote === undefined) return
    const position = readJournalPosition()
    if (!position || position.route !== route) return
    restored.current = true
    let cancelled = false
    const frame = window.requestAnimationFrame(() => {
      if (cancelled) return
      if (position.focusKey) {
        const target = findFocusTarget(position.focusKey)
        if (target) {
          try {
            target.focus({ preventScroll: true })
          } catch {
            target.focus()
          }
        }
      }
      window.scrollTo(0, position.scrollY)
    })
    const later = window.setTimeout(() => {
      if (!cancelled) window.scrollTo(0, position.scrollY)
    }, 90)
    return () => {
      cancelled = true
      window.cancelAnimationFrame(frame)
      window.clearTimeout(later)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route, loading, savedOnly, remote === undefined])

  const grouped = useMemo(() => {
    if (savedOnly) return null
    const groups: { label: string; items: JournalItem[] }[] = []
    for (const item of visible) {
      const label = dayLabel(item.entry.date)
      const last = groups.at(-1)
      if (last && last.label === label) last.items.push(item)
      else groups.push({ label, items: [item] })
    }
    return groups
  }, [visible, savedOnly])

  const showInitialLoading = !savedOnly && loading && remote === undefined && items.length === 0
  const apiFailedWithoutData = Boolean(apiError) && remote !== undefined && items.length === 0
  const apiFailedWithData = Boolean(apiError) && items.length > 0
  const noticeWarnings = savedOnly ? [] : warnings

  return (
    <div className="saved-models" data-view={view} data-source-filter={filters.source}>
      {savedOnly && (
        <a className="saved-models__back" href="#models">
          <ArrowLeft size={16} aria-hidden="true" />
          Все эксперименты
        </a>
      )}

      <div className="saved-models__headline">
        <div className="saved-models__heading">
          <h1>Эксперименты</h1>
          {savedOnly && <span className="saved-models__mode">Мои модели</span>}
        </div>
        {!savedOnly && (
          <div className="saved-models__head-actions">
            <a className="saved-models__head-btn saved-models__head-btn--jobs" href="#models?source=job">
              <History size={17} aria-hidden="true" />
              История подбора
            </a>
            <a className="saved-models__head-btn" href="#models?view=saved">
              <Bookmark size={17} aria-hidden="true" />
              Мои модели
            </a>
          </div>
        )}
      </div>

      {!savedOnly && (
        <div className="saved-models__notices">
          {noticeWarnings.map((warning, index) => (
            <div className="saved-models__notice" role="status" key={`${index}-${warning}`}>
              <Info size={17} aria-hidden="true" />
              <p>{warning}</p>
            </div>
          ))}
          {apiFailedWithData && (
            <div className="saved-models__notice" role="status">
              <Info size={17} aria-hidden="true" />
              <p>
                Не удалось обновить общий журнал: {apiError}. Показаны последние доступные данные и
                сохранённые модели.
              </p>
              <button
                type="button"
                className="saved-models__link-btn"
                onClick={() => void refresh(false)}
              >
                <RefreshCw size={14} aria-hidden="true" />
                Повторить
              </button>
            </div>
          )}
          {apiFailedWithData && items.every((item) => item.kind === 'model') && (
            <div className="saved-models__notice saved-models__notice--quiet" role="status">
              <Info size={17} aria-hidden="true" />
              <p>
                Журнал запусков сейчас недоступен. Показаны только сохранённые модели — они
                читаются из локальной библиотеки.
              </p>
            </div>
          )}
        </div>
      )}

      {showInitialLoading ? (
        <section className="saved-models__state" aria-label="Загрузка журнала">
          <LoaderCircle size={28} className="saved-models__spin" aria-hidden="true" />
          <h2>Загружаем журнал…</h2>
          <p>Читаем сохранённые запуски и связанные модели.</p>
        </section>
      ) : apiFailedWithoutData ? (
        <section className="saved-models__state" role="alert" aria-label="Журнал недоступен">
          <Info size={28} aria-hidden="true" />
          <h2>Журнал запусков недоступен</h2>
          <p>
            Не удалось получить список экспериментов: {apiError}. Обучение не запускалось. Можно
            обновить страницу позже или открыть сохранённые модели.
          </p>
          <div className="saved-models__state-actions">
            <button
              type="button"
              className="saved-models__btn saved-models__btn--primary"
              onClick={() => void refresh(false)}
            >
              <RefreshCw size={16} aria-hidden="true" />
              Повторить
            </button>
            <a className="saved-models__btn saved-models__btn--secondary" href="#models?view=saved">
              Мои модели
            </a>
            <a className="saved-models__btn saved-models__btn--secondary" href="#lab">
              Выбрать инструмент
            </a>
          </div>
        </section>
      ) : items.length === 0 ? (
        savedOnly ? (
          <section className="saved-models__state" aria-label="Сохранённые модели">
            <Bookmark size={28} aria-hidden="true" />
            <h2>Нет сохранённых моделей</h2>
            <p>Сохраните модель в практикуме или лаборатории — она появится здесь.</p>
            <div className="saved-models__state-actions">
              <a className="saved-models__btn saved-models__btn--primary" href="#practice">
                В практикум
              </a>
              <a className="saved-models__btn saved-models__btn--secondary" href="#lab">
                В лабораторию
              </a>
            </div>
          </section>
        ) : (
          <section className="saved-models__state" aria-label="Пустой журнал">
            <Bookmark size={28} aria-hidden="true" />
            <h2>Журнал пока пуст</h2>
            <p>Запустите обучение в лаборатории или решите задачу на своих данных в практикуме.</p>
            <div className="saved-models__state-actions">
              <a className="saved-models__btn saved-models__btn--primary" href="#lab">
                Выбрать инструмент
              </a>
              <a className="saved-models__btn saved-models__btn--secondary" href="#practice">
                Начать задачу
              </a>
            </div>
          </section>
        )
      ) : (
        <>
          {!savedOnly && (
            <div className="saved-models__toolbar">
              <div className="saved-models__quick" role="group" aria-label="Быстрые фильтры статуса">
                {QUICK_STATUSES.map((option) => {
                  const active =
                    option.value === 'all'
                      ? filters.status === 'all'
                      : option.value === 'active'
                        ? filters.status === 'active' ||
                          filters.status === 'running' ||
                          filters.status === 'queued'
                        : filters.status === option.value
                  return (
                    <button
                      key={option.value}
                      type="button"
                      className={`saved-models__quick-btn${active ? ' active' : ''}`}
                      aria-pressed={active}
                      data-journal-focus={`quick:${option.value}`}
                      onClick={() => updateFilters({ status: option.value })}
                    >
                      {option.label}
                    </button>
                  )
                })}
              </div>
              <button
                type="button"
                className="saved-models__filters-toggle"
                aria-expanded={filtersOpen}
                aria-controls={`${uid}-filters`}
                data-journal-focus="filters-toggle"
                onClick={() => setFiltersOpen((open) => !open)}
              >
                <SlidersHorizontal size={16} aria-hidden="true" />
                Фильтры
                {activeFilterCount > 0 && (
                  <span className="saved-models__filter-count">{activeFilterCount}</span>
                )}
              </button>
            </div>
          )}

          <section
            className="saved-models__filters"
            id={`${uid}-filters`}
            data-open={filtersOpen}
            aria-label="Поиск и фильтры"
          >
            <div className="saved-models__field saved-models__field--search">
              <label className="saved-models__label" htmlFor={`${uid}-search`}>
                Поиск
              </label>
              <div className="saved-models__search">
                <Search className="saved-models__search-icon" size={17} aria-hidden="true" />
                <input
                  ref={searchRef}
                  id={`${uid}-search`}
                  type="search"
                  value={filters.query}
                  data-journal-focus="search"
                  onChange={(event) => updateFilters({ query: event.target.value })}
                  placeholder="Название, данные, алгоритм, цель или дата"
                  autoComplete="off"
                  spellCheck={false}
                />
                {filters.query !== '' && (
                  <button
                    type="button"
                    className="saved-models__search-clear"
                    onClick={clearQuery}
                    aria-label="Очистить поиск"
                    title="Очистить поиск"
                  >
                    <X size={16} aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>

            <div className="saved-models__field">
              <label className="saved-models__label" htmlFor={`${uid}-source`}>
                Источник
              </label>
              <div className="saved-models__select">
                <select
                  id={`${uid}-source`}
                  value={filters.source}
                  data-journal-focus="source"
                  onChange={(event) =>
                    updateFilters({ source: event.target.value as SourceFilter })
                  }
                >
                  {sourceFilterOptions(view).map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
                <ChevronDown size={16} aria-hidden="true" />
              </div>
            </div>

            {!savedOnly && (
              <div className="saved-models__field">
                <label className="saved-models__label" htmlFor={`${uid}-method`}>
                  Метод
                </label>
                <div className="saved-models__select">
                  <select
                    id={`${uid}-method`}
                    value={filters.method}
                    data-journal-focus="method"
                    onChange={(event) => updateFilters({ method: event.target.value })}
                  >
                    <option value="all">Все методы</option>
                    {methodOptions.map((method) => (
                      <option key={method} value={method}>
                        {method}
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={16} aria-hidden="true" />
                </div>
              </div>
            )}

            <div className="saved-models__field">
              <label className="saved-models__label" htmlFor={`${uid}-dataset`}>
                Данные
              </label>
              <div className="saved-models__select">
                <select
                  id={`${uid}-dataset`}
                  value={filters.dataset}
                  data-journal-focus="dataset"
                  onChange={(event) => updateFilters({ dataset: event.target.value })}
                >
                  <option value="all">Все данные</option>
                  {datasetOptions.map((option) => (
                    <option key={option.id} value={option.id}>
                      {option.label}
                    </option>
                  ))}
                </select>
                <ChevronDown size={16} aria-hidden="true" />
              </div>
            </div>

            {!savedOnly && (
              <>
                <div className="saved-models__field">
                  <label className="saved-models__label" htmlFor={`${uid}-period`}>
                    Период
                  </label>
                  <div className="saved-models__select">
                    <select
                      id={`${uid}-period`}
                      value={filters.period}
                      data-journal-focus="period"
                      onChange={(event) =>
                        updateFilters({ period: event.target.value as PeriodFilter })
                      }
                    >
                      {PERIOD_OPTIONS.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                    <ChevronDown size={16} aria-hidden="true" />
                  </div>
                </div>

                <div className="saved-models__field">
                  <label className="saved-models__label" htmlFor={`${uid}-status`}>
                    Статус
                  </label>
                  <div className="saved-models__select">
                    <select
                      id={`${uid}-status`}
                      value={filters.status}
                      data-journal-focus="status"
                      onChange={(event) =>
                        updateFilters({ status: statusFilterOf(event.target.value) })
                      }
                    >
                      {STATUS_FILTER_OPTIONS.map((option) => (
                        <option key={option.value} value={option.value}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                    <ChevronDown size={16} aria-hidden="true" />
                  </div>
                </div>
              </>
            )}

            <button
              type="button"
              className="saved-models__clear"
              onClick={clearAll}
              disabled={!hasActiveFilters}
              title="Очистить поиск и фильтры"
              data-journal-focus="clear-all"
            >
              <X size={16} aria-hidden="true" />
              Очистить
            </button>
          </section>

          {(filters.tool || filters.task) && (
            <div className="saved-models__chips" aria-label="Активные встроенные фильтры">
              {filters.tool && (
                <span className="saved-models__chip">
                  Инструмент: {toolLabel(filters.tool)}
                  <code>{filters.tool}</code>
                  <button
                    type="button"
                    onClick={() => updateFilters({ tool: '' })}
                    aria-label="Убрать фильтр по инструменту"
                    title="Убрать фильтр по инструменту"
                  >
                    <X size={14} aria-hidden="true" />
                  </button>
                </span>
              )}
              {filters.task && (
                <span className="saved-models__chip">
                  Задача:{' '}
                  {taskNames[filters.task] ? (
                    <a
                      href={taskHref(filters.task)}
                      title={`ID задачи: ${filters.task}`}
                    >
                      {taskNames[filters.task]}
                    </a>
                  ) : (
                    <code title={`ID задачи: ${filters.task}`}>
                      {taskDisplayName(filters.task, taskNames)}
                    </code>
                  )}
                  <button
                    type="button"
                    onClick={() => updateFilters({ task: '' })}
                    aria-label="Убрать фильтр по задаче"
                    title="Убрать фильтр по задаче"
                  >
                    <X size={14} aria-hidden="true" />
                  </button>
                </span>
              )}
            </div>
          )}

          <p className="saved-models__count" role="status" aria-live="polite">
            {hasActiveFilters
              ? `Найдено: ${visible.length} из ${items.length}`
              : savedOnly
                ? `Сохранённых моделей: ${items.length}`
                : `Записей в журнале: ${items.length}`}
            {!savedOnly && hasActiveRemote && (
              <span className="saved-models__live">
                <LoaderCircle size={13} className="saved-models__spin" aria-hidden="true" />
                Есть активные запуски — список обновляется
              </span>
            )}
          </p>

          {visible.length === 0 ? (
            <section className="saved-models__state" aria-label="Результаты поиска">
              <SearchX size={28} aria-hidden="true" />
              <h2>Ничего не найдено</h2>
              <p>Измените запрос или очистите фильтры — записи в журнале есть.</p>
              <button
                type="button"
                className="saved-models__btn saved-models__btn--primary"
                onClick={clearAll}
              >
                Очистить поиск и фильтры
              </button>
            </section>
          ) : (
            <section
              className="saved-models__results"
              aria-label={savedOnly ? 'Сохранённые модели' : 'Журнал экспериментов'}
            >
              {grouped ? (
                grouped.map((group) => (
                  <div className="saved-models__daygroup" key={group.label}>
                    <h2 className="saved-models__day">{group.label}</h2>
                    <div className="saved-models__list">
                      {group.items.map((item) =>
                        item.kind === 'model' && item.card ? (
                          <ModelCard
                            key={item.key}
                            card={item.card}
                            studio={studio}
                            predict={predict}
                            capturePosition={capturePosition}
                            idLabel={idLabels.get(item.entry.id)}
                            taskNames={taskNames}
                          />
                        ) : (
                          <EntryCard
                            key={item.key}
                            item={item}
                            studio={studio}
                            predict={predict}
                            capturePosition={capturePosition}
                            idLabel={idLabels.get(item.entry.id)}
                            taskNames={taskNames}
                          />
                        ),
                      )}
                    </div>
                  </div>
                ))
              ) : (
                <div className="saved-models__list">
                  {visible.map((item) =>
                    item.kind === 'model' && item.card ? (
                      <ModelCard
                        key={item.key}
                        card={item.card}
                        studio={studio}
                        predict={predict}
                        capturePosition={capturePosition}
                        idLabel={idLabels.get(item.entry.id)}
                        taskNames={taskNames}
                      />
                    ) : (
                      <EntryCard
                        key={item.key}
                        item={item}
                        studio={studio}
                        predict={predict}
                        capturePosition={capturePosition}
                        idLabel={idLabels.get(item.entry.id)}
                        taskNames={taskNames}
                      />
                    ),
                  )}
                </div>
              )}
            </section>
          )}
        </>
      )}

      {!savedOnly && (
        <section className="saved-models__labs-section" aria-label="Обучение в лабораториях">
          <details className="saved-models__labs">
            <summary className="saved-models__labs-summary">
              <span className="saved-models__labs-icon" aria-hidden="true">
                <FlaskConical size={17} />
              </span>
              <span className="saved-models__labs-title">Обучение в лабораториях</span>
              <span className="saved-models__labs-hint">12 переходов</span>
              <ChevronDown className="saved-models__labs-chevron" size={18} aria-hidden="true" />
            </summary>
            <ul className="saved-models__labs-list">
              {LAB_LINKS.map(([href, label]) => (
                <li key={href}>
                  <a href={href}>
                    <FlaskConical size={15} aria-hidden="true" />
                    {label}
                  </a>
                </li>
              ))}
            </ul>
          </details>
        </section>
      )}
    </div>
  )
}
