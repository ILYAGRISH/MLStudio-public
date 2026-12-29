import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import {
  Check,
  ChevronDown,
  Clock,
  Database,
  ExternalLink,
  FileSpreadsheet,
  FlaskConical,
  Info,
  LoaderCircle,
  RotateCcw,
  Table2,
  Upload,
} from 'lucide-react'
import {
  algorithms,
  api,
  defaults,
  feature,
  number,
  tableName,
  type Dataset,
  type Model,
  type Studio,
  type TableConfig,
} from './api'
import { classicHash, distinctShortIds } from './navigation'
import { Profile, type ProfileStatistics } from './Profile'
import './datasets.css'

type TaskRecord = {
  id: string
  name: string
  config: TableConfig
  revision: number
  updated_at: string
}

type Props = {
  studio: Studio
  selectedId?: string
  upload: () => void
  route: string
}

type ViewKey = 'mine' | 'examples'
type DetailTab = 'overview' | 'columns' | 'links'
type Compatibility = { ok: true } | { ok: false; reason: string }
type LibraryTool = {
  id: string
  title: string
  check: (dataset: Dataset) => Compatibility
}

const STORAGE = 'ml-studio:datasets:v1'
const selectedKey = (view: ViewKey) => `${STORAGE}:selected:${view}`
const tabKey = (id: string) => `${STORAGE}:tab:${id}`
const pageScrollKey = (id: string) => `${STORAGE}:scroll:${id}`
const previewScrollKey = (id: string) => `${STORAGE}:preview-scroll:${id}`
const summaryScrollKey = (id: string) => `${STORAGE}:summary-scroll:${id}`

const DETAIL_TABS: [DetailTab, string][] = [
  ['overview', 'Обзор'],
  ['columns', 'Столбцы и распределения'],
  ['links', 'Задачи и модели'],
]

const COURSE_LABS = [
  {
    href: '#lab/l05',
    title: 'MNIST · L05–L08',
    text: '70 000 цифр 28 × 28 · Открыть лабораторию →',
  },
  {
    href: '#lab/l09/forecast',
    title: 'AirPassengers · L09',
    text: '144 месяца · Прогноз пассажиропотока →',
  },
  {
    href: '#lab/l10/news',
    title: 'Новости BBC · L10',
    text: '2 225 статей · Классификация по темам →',
  },
  {
    href: '#lab/l11/photo',
    title: 'COCO 2017 · L11',
    text: '3 фотографии с разметкой · Mask R-CNN →',
  },
]

function readStored(key: string): string | undefined {
  try {
    return sessionStorage.getItem(key) ?? undefined
  } catch {
    return undefined
  }
}

function writeStored(key: string, value: string) {
  try {
    sessionStorage.setItem(key, value)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

function readDetailTab(id: string): DetailTab {
  const stored = readStored(tabKey(id))
  return stored === 'columns' || stored === 'links' || stored === 'overview' ? stored : 'overview'
}

function readPageScroll(id: string): number {
  const stored = readStored(pageScrollKey(id))
  if (!stored) return 0
  try {
    const parsed: unknown = JSON.parse(stored)
    return typeof parsed === 'number' && Number.isFinite(parsed) && parsed > 0 ? parsed : 0
  } catch {
    return 0
  }
}

function saveTableScroll(key: string, top: number, left: number) {
  try {
    sessionStorage.setItem(key, JSON.stringify({ top, left }))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

/** Uploaded tables always have an id with an extension; built-in examples do not. */
function isUploadedDataset(dataset: Dataset) {
  return dataset.id.includes('.')
}

const DATASET_TOKEN_SUFFIX = / · [0-9a-f]{4,}(?:…|:)?$/i

function baseDatasetName(name: string) {
  return name.replace(DATASET_TOKEN_SUFFIX, '')
}

function hasDatasetTokenSuffix(name: string) {
  return / · [0-9a-f]{4,}(?:…|:)$/i.test(name)
}

function shortId(value: string, size = 8) {
  const base = value.includes('.') ? value.slice(0, value.indexOf('.')) : value
  return base.length > size ? base.slice(0, size) : base
}

function plural(n: number, one: string, few: string, many: string) {
  const mod10 = Math.abs(n) % 10
  const mod100 = Math.abs(n) % 100
  if (mod10 === 1 && mod100 !== 11) return one
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 10 || mod100 >= 20)) return few
  return many
}

function parseDate(value?: string): Date | undefined {
  if (typeof value !== 'string' || !value.trim()) return undefined
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? undefined : date
}

function shortDate(value?: string) {
  const date = parseDate(value)
  return date ? date.toLocaleDateString('ru', { day: '2-digit', month: '2-digit', year: 'numeric' }) : undefined
}

function dateTime(value?: string) {
  const date = parseDate(value)
  return date
    ? date.toLocaleString('ru', {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      })
    : undefined
}

function formatBytes(value?: number) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return undefined
  if (value < 1024) return `${Math.round(value)} Б`
  const kb = value / 1024
  if (kb < 1024) return `${kb.toLocaleString('ru', { maximumFractionDigits: 1 })} КБ`
  return `${(kb / 1024).toLocaleString('ru', { maximumFractionDigits: 1 })} МБ`
}

function normalizeRoute(route: string) {
  return route.startsWith('#') ? route.slice(1) : route
}

function viewFromRoute(route: string): ViewKey | undefined {
  const start = route.indexOf('?')
  if (start === -1) return undefined
  return new URLSearchParams(route.slice(start + 1)).get('view') === 'mine' ? 'mine' : undefined
}

function datasetIdFromRoute(route: string) {
  const [path] = route.split('?')
  const segments = path.split('/')
  if (segments[0] !== 'datasets' || segments.length < 2) return undefined
  const raw = segments.slice(1).join('/')
  if (!raw) return undefined
  try {
    return decodeURIComponent(raw)
  } catch {
    return undefined
  }
}

function taskConfig(task: TaskRecord): TableConfig | undefined {
  const config = (task as { config?: unknown })?.config
  return config && typeof config === 'object' ? (config as TableConfig) : undefined
}

function taskTitle(task: TaskRecord) {
  return typeof task.name === 'string' && task.name.trim() ? task.name.trim() : 'Задача без названия'
}

function taskFeatureList(task: TaskRecord) {
  const config = taskConfig(task)
  return config && Array.isArray(config.features)
    ? config.features.filter((item): item is string => typeof item === 'string')
    : []
}

function taskCompatibility(task: TaskRecord, dataset: Dataset): Compatibility {
  const config = taskConfig(task)
  if (!config) return { ok: false, reason: 'Настройки задачи повреждены.' }
  const issues: string[] = []
  const target = typeof config.target === 'string' ? config.target : ''
  const features = taskFeatureList(task)
  const categorical = Array.isArray(config.categorical)
    ? config.categorical.filter((item): item is string => typeof item === 'string')
    : []
  if (!target) issues.push('Не выбрана цель.')
  else if (!dataset.columns.includes(target)) issues.push(`Нет целевого столбца «${target}».`)
  if (!features.length) issues.push('В задаче не выбраны признаки.')
  const missing = features.filter((name) => !dataset.columns.includes(name))
  if (missing.length) issues.push(`Нет признаков: ${missing.join(', ')}.`)
  if (target && features.includes(target)) issues.push('Цель указана среди признаков.')
  const extraCategorical = categorical.filter((name) => !features.includes(name))
  if (extraCategorical.length)
    issues.push(`Категориальные столбцы вне признаков: ${extraCategorical.join(', ')}.`)
  if (config.task === 'regression' && target && dataset.columns.includes(target) && !dataset.numeric.includes(target))
    issues.push(`Цель регрессии «${target}» должна быть числовым столбцом.`)
  if (config.task === 'classification' && target && dataset.columns.includes(target)) {
    const index = dataset.columns.indexOf(target)
    const unique = Array.isArray(dataset.counts) ? dataset.counts[index] : undefined
    if (typeof unique === 'number' && unique < 2)
      issues.push(`В цели «${target}» меньше двух классов.`)
  }
  for (const name of features) {
    if (!dataset.columns.includes(name) || categorical.includes(name)) continue
    if (!dataset.numeric.includes(name))
      issues.push(`Признак «${name}» не числовой; отметьте его категориальным в задаче.`)
  }
  return issues.length ? { ok: false, reason: issues.join(' ') } : { ok: true }
}

function taskDifferences(task: TaskRecord, source: Dataset | undefined, target: Dataset): string[] {
  const config = taskConfig(task)
  const notes: string[] = []
  if (!config) return ['Настройки задачи недоступны.']
  if (!source) {
    notes.push(`исходный набор «${String(config.dataset ?? '') || '—'}» отсутствует в библиотеке`)
    return notes
  }
  if (source.rows !== target.rows) notes.push(`строк: ${source.rows} → ${target.rows}`)
  const added = target.columns.filter((name) => !source.columns.includes(name))
  const removed = source.columns.filter((name) => !target.columns.includes(name))
  if (added.length) notes.push(`новые столбцы: ${added.join(', ')}`)
  if (removed.length) notes.push(`нет столбцов: ${removed.join(', ')}`)
  const changedTypes = target.columns.filter(
    (name) =>
      source.columns.includes(name) && source.numeric.includes(name) !== target.numeric.includes(name),
  )
  if (changedTypes.length) notes.push(`изменился тип: ${changedTypes.join(', ')}`)
  return notes
}

function modelTitle(model: Model) {
  const explicit = typeof model.name === 'string' ? model.name.trim() : ''
  if (explicit) return explicit
  const config = model.config
  if (!config || typeof config !== 'object') return 'Сохранённая модель'
  if (config.algorithm === 'table') return tableName(config) || 'Табличная модель'
  return algorithms[config.algorithm]?.title ?? String(config.algorithm ?? 'Модель')
}

function modelKind(model: Model) {
  const config = model.config
  if (!config || typeof config !== 'object' || config.algorithm !== 'table') return 'Классический метод'
  if (config.tuning) return 'Подбор'
  if (config.comparison) return 'Сравнение моделей'
  return 'Одиночная модель'
}

function taskSummary(task: TaskRecord) {
  const config = taskConfig(task)
  if (!config) return 'Настройки задачи недоступны'
  const taskLabel = config.task === 'regression' ? 'Регрессия' : 'Классификация'
  const target = typeof config.target === 'string' && config.target ? `цель: ${config.target}` : 'цель не выбрана'
  const features = taskFeatureList(task).length
  return `${taskLabel} · ${target} · ${features} ${plural(features, 'признак', 'признака', 'признаков')}`
}

function exploreBase(dataset: Dataset): Compatibility {
  if (dataset.available === false)
    return { ok: false, reason: 'Файл набора данных недоступен в хранилище.' }
  if (!dataset.columns.length) return { ok: false, reason: 'В таблице нет столбцов.' }
  if (dataset.rows < 5)
    return { ok: false, reason: `Нужно минимум 5 строк, сейчас ${dataset.rows}.` }
  const numeric = Array.isArray(dataset.numeric) ? dataset.numeric : []
  if (numeric.length < 2)
    return {
      ok: false,
      reason: `Нужно минимум 2 числовых столбца, сейчас ${numeric.length}.`,
    }
  const counts = Array.isArray(dataset.counts) ? dataset.counts : []
  const varying = numeric.filter((column) => {
    const count = counts[dataset.columns.indexOf(column)]
    return typeof count !== 'number' || count > 1
  })
  if (!varying.length)
    return { ok: false, reason: 'Все числовые столбцы постоянны — исследовать нечего.' }
  return { ok: true }
}

function compareExplore(dataset: Dataset): Compatibility {
  const base = exploreBase(dataset)
  if (!base.ok) return base
  const columns = dataset.columns
  const numeric = Array.isArray(dataset.numeric) ? dataset.numeric : []
  const counts = Array.isArray(dataset.counts) ? dataset.counts : []
  const uniqueOf = (column: string) => {
    const index = columns.indexOf(column)
    return index === -1 ? undefined : counts[index]
  }
  const candidates = columns.flatMap((column) => {
    const unique = uniqueOf(column)
    if (typeof unique !== 'number' || unique < 2 || unique > 12) return []
    const features = numeric.filter((name) => name !== column).length
    return [{ name: column, unique, features }]
  })
  // L04 lets the user choose the target column from the table itself. The
  // dataset's default target is only a hint: even when it is empty or has too
  // many classes, any 2–12-class column with two other numeric features works
  // (for example digits with its 10-class target).
  const preferred = dataset.target
    ? candidates.find((candidate) => candidate.name === dataset.target)
    : undefined
  const valid = preferred && preferred.features >= 2
    ? preferred
    : candidates.find((candidate) => candidate.features >= 2)
  if (valid) return { ok: true }
  if (!candidates.length) {
    const target = dataset.target
    if (target && columns.includes(target)) {
      const unique = uniqueOf(target)
      if (typeof unique === 'number') {
        if (unique < 2)
          return {
            ok: false,
            reason: `В цели «${target}» меньше двух классов — L04 нужно от 2 до 12 классов.`,
          }
        if (unique > 12)
          return {
            ok: false,
            reason: `В цели «${target}» ${unique} классов — L04 поддерживает от 2 до 12; выберите другую метку.`,
          }
      }
    }
    return {
      ok: false,
      reason:
        'Нужна метка с 2–12 классами: подойдёт категориальный столбец или столбец с небольшим числом классов; выберите его как цель в L04.',
    }
  }
  const best = candidates.reduce((left, right) => (right.features > left.features ? right : left))
  return {
    ok: false,
    reason: `Нужно минимум 2 числовых признака кроме цели «${best.name}», сейчас ${best.features}.`,
  }
}

function tsneCheck(dataset: Dataset): Compatibility {
  const base = exploreBase(dataset)
  if (!base.ok) return base
  if (dataset.rows <= 30)
    return {
      ok: false,
      reason: `Для t-SNE с перплексией 30 нужно больше 30 строк, сейчас ${dataset.rows}.`,
    }
  return { ok: true }
}

function umapCheck(dataset: Dataset): Compatibility {
  const base = exploreBase(dataset)
  if (!base.ok) return base
  if (dataset.rows <= 15)
    return {
      ok: false,
      reason: `Для UMAP с 15 соседями по умолчанию нужно больше 15 строк, сейчас ${dataset.rows}.`,
    }
  return { ok: true }
}

const LIBRARY_TOOLS: LibraryTool[] = [
  { id: 'pca', title: 'PCA · проекция', check: exploreBase },
  { id: 'kmeans', title: 'K-Means · кластеры', check: exploreBase },
  { id: 'dbscan', title: 'DBSCAN · плотность', check: exploreBase },
  { id: 'isolation', title: 'Изоляция аномалий', check: exploreBase },
  { id: 'tsne', title: 't-SNE · проекция', check: tsneCheck },
  { id: 'umap', title: 'UMAP · проекция', check: umapCheck },
  { id: 'balance', title: 'Баланс классов', check: compareExplore },
  { id: 'selection', title: 'Отбор признаков', check: compareExplore },
]

/** Remember scroll offsets of a table without touching page history. */
function useTableScroll(key: string, datasetId: string) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    let top = element.scrollTop
    let left = element.scrollLeft
    try {
      const raw = sessionStorage.getItem(key)
      if (raw) {
        const parsed: unknown = JSON.parse(raw)
        if (parsed && typeof parsed === 'object') {
          const saved = parsed as { top?: unknown; left?: unknown }
          if (typeof saved.top === 'number' && Number.isFinite(saved.top)) top = Math.max(0, saved.top)
          if (typeof saved.left === 'number' && Number.isFinite(saved.left))
            left = Math.max(0, saved.left)
          element.scrollTop = top
          element.scrollLeft = left
        }
      }
    } catch {
      // damaged session state is ignored
    }
    let frame = 0
    const onScroll = () => {
      top = element.scrollTop
      left = element.scrollLeft
      if (frame) return
      frame = requestAnimationFrame(() => {
        frame = 0
        saveTableScroll(key, top, left)
      })
    }
    element.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      element.removeEventListener('scroll', onScroll)
      if (frame) cancelAnimationFrame(frame)
      saveTableScroll(key, top, left)
    }
  }, [datasetId, key])
  return ref
}

function DatasetCard({
  dataset,
  name,
  selected,
  taskCount,
  modelCount,
}: {
  dataset: Dataset
  name: string
  selected: boolean
  taskCount: number
  modelCount: number
}) {
  const uploaded = isUploadedDataset(dataset)
  const date = shortDate(dataset.created_at)
  const size = formatBytes(dataset.size_bytes)
  const Icon = uploaded ? FileSpreadsheet : Database
  return (
    <a
      className={`panel ds-card${selected ? ' is-chosen' : ''}${dataset.available === false ? ' is-unavailable' : ''}`}
      href={`#datasets/${encodeURIComponent(dataset.id)}`}
      aria-current={selected ? 'true' : undefined}
      onClick={() => writeStored(selectedKey(uploaded ? 'mine' : 'examples'), dataset.id)}
    >
      <span className="ds-card__icon" aria-hidden="true">
        <Icon size={18} />
      </span>
      <span className="ds-card__body">
        <span className="ds-card__title-row">
          <b className="ds-card__title">{name}</b>
          {dataset.available === false && (
            <span className="ds-badge ds-badge--warn">Файл недоступен</span>
          )}
        </span>
        <span className="ds-card__meta">
          {uploaded && <span>{date ? `загружен ${date}` : 'загружен ранее'}</span>}
          {!uploaded && <span>пример курса</span>}
          <span>
            {number(dataset.rows)} {plural(dataset.rows, 'строка', 'строки', 'строк')}
          </span>
          <span>
            {dataset.columns.length} {plural(dataset.columns.length, 'столбец', 'столбца', 'столбцов')}
          </span>
          {size && <span>{size}</span>}
        </span>
        <span className="ds-card__meta">
          <span className="ds-card__id" title={`ID набора данных: ${dataset.id}`}>
            ID {shortId(dataset.id)}
          </span>
          {dataset.target ? <span>цель: {dataset.target}</span> : <span>без цели</span>}
          {taskCount > 0 && (
            <span>
              {taskCount} {plural(taskCount, 'задача', 'задачи', 'задач')}
            </span>
          )}
          {modelCount > 0 && (
            <span>
              {modelCount} {plural(modelCount, 'модель', 'модели', 'моделей')}
            </span>
          )}
        </span>
      </span>
    </a>
  )
}

function TaskCard({
  task,
  dataset,
  source,
  sourceName,
  versions = [],
  copy = false,
}: {
  task: TaskRecord
  dataset: Dataset
  source?: Dataset
  sourceName?: string
  versions?: { id: string; name: string }[]
  copy?: boolean
}) {
  const config = taskConfig(task)
  const revision = typeof task.revision === 'number' ? `ред. ${task.revision}` : undefined
  const updated = dateTime(task.updated_at)
  const compatibility = copy ? taskCompatibility(task, dataset) : { ok: true as const }
  const differences = copy ? taskDifferences(task, source, dataset) : []
  const target = config && typeof config.target === 'string' ? config.target : undefined
  return (
    <article className={`ds-entity${compatibility.ok ? '' : ' is-incompatible'}`}>
      <div className="ds-entity__body">
        <h4>{taskTitle(task)}</h4>
        <div className="ds-entity__meta">
          {copy && sourceName && <span>версия: {sourceName}</span>}
          {revision && <span>{revision}</span>}
          {updated && (
            <span className="ds-inline-icon">
              <Clock size={13} aria-hidden="true" />
              {updated}
            </span>
          )}
          <span>{taskSummary(task)}</span>
          {!copy && target && (
            <span className="ds-entity__id" title={task.id}>
              ID {shortId(task.id)}
            </span>
          )}
        </div>
        {!copy && versions.length > 0 && (
          <div className="ds-entity__version">
            <label>
              <span>Копия на другой версии:</span>
              <select
                value=""
                aria-label={`Выбрать табличную версию для копии задачи ${taskTitle(task)}`}
                onChange={(event) => {
                  if (!event.target.value) return
                  location.hash =
                    'practice/task/' +
                    encodeURIComponent(task.id) +
                    '?dataset=' +
                    encodeURIComponent(event.target.value)
                }}
              >
                <option value="">Выбрать версию…</option>
                {versions.map((version) => (
                  <option key={version.id} value={version.id}>
                    {version.name}
                    {version.name.includes(shortId(version.id))
                      ? ''
                      : ` · ID ${shortId(version.id)}`}
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}
        {copy && (
          <div className="ds-version-diff">
            <b>Отличия версии:</b>{' '}
            {differences.length ? differences.join(' · ') : 'состав столбцов и число строк совпадают.'}
          </div>
        )}
        {!compatibility.ok && (
          <div className="ds-issues" role="note">
            <b>Копия несовместима с этой версией:</b> {compatibility.reason}
          </div>
        )}
      </div>
      <div className="ds-entity__actions">
        {copy ? (
          <a
            className="secondary ds-btn ds-btn--small"
            href={`#practice/task/${encodeURIComponent(task.id)}?dataset=${encodeURIComponent(dataset.id)}`}
          >
            {compatibility.ok ? 'Открыть копию' : 'Открыть копию с проверкой'}
            <ExternalLink size={14} aria-hidden="true" />
          </a>
        ) : (
          <a
            className="secondary ds-btn ds-btn--small"
            href={`#practice/task/${encodeURIComponent(task.id)}`}
          >
            Открыть задачу
            <ExternalLink size={14} aria-hidden="true" />
          </a>
        )}
      </div>
    </article>
  )
}

function ModelCard({ model, tasks }: { model: Model; tasks: TaskRecord[] }) {
  const config = model.config
  const date = shortDate(model.date) ?? (typeof model.date === 'string' ? model.date : undefined)
  const target =
    config && typeof config === 'object' && typeof config.target === 'string' ? config.target : ''
  const linkedTask =
    typeof model.task_id === 'string' ? tasks.find((task) => task.id === model.task_id) : undefined
  const jobId = typeof model.job_id === 'string' && model.job_id ? model.job_id : undefined
  const runId = typeof model.run_id === 'string' && model.run_id ? model.run_id : undefined
  return (
    <article className={`ds-entity${model.available === false ? ' is-unavailable' : ''}`}>
      <div className="ds-entity__body">
        <h4>{modelTitle(model)}</h4>
        <div className="ds-entity__meta">
          <span className="ds-badge ds-badge--soft">{modelKind(model)}</span>
          {date && (
            <span className="ds-inline-icon">
              <Clock size={13} aria-hidden="true" />
              {date}
            </span>
          )}
          {target && <span>цель: {target}</span>}
          {model.has_report === false && (
            <span className="ds-badge ds-badge--warn">Без полного отчёта</span>
          )}
          {model.available === false && (
            <span className="ds-badge ds-badge--warn">Файл модели недоступен</span>
          )}
          <span className="ds-entity__id" title={`ID модели: ${model.id}`}>
            ID {shortId(model.id)}
          </span>
        </div>
        {(linkedTask || jobId || runId) && (
          <div className="ds-entity__links">
            {linkedTask && (
              <a
                className="link"
                href={`#practice/task/${encodeURIComponent(linkedTask.id)}`}
              >
                Задача: {taskTitle(linkedTask)}
              </a>
            )}
            {jobId && (
              <a className="link" href={`#practice/job/${encodeURIComponent(jobId)}`}>
                Задание подбора
              </a>
            )}
            {!jobId && runId && (
              <span className="ds-run-id" title={`ID запуска: ${runId}`}>
                Запуск {shortId(runId)}
              </span>
            )}
          </div>
        )}
      </div>
      <div className="ds-entity__actions">
        <a
          className="secondary ds-btn ds-btn--small"
          href={`#practice/saved/${encodeURIComponent(model.id)}`}
        >
          Открыть модель
          <ExternalLink size={14} aria-hidden="true" />
        </a>
      </div>
    </article>
  )
}

export default function Datasets({ studio, selectedId, upload, route }: Props) {
  const uid = useId()
  const normalizedRoute = normalizeRoute(route)
  const routeId = useMemo(() => datasetIdFromRoute(normalizedRoute), [normalizedRoute])
  const requestedId = selectedId !== undefined && selectedId !== '' ? selectedId : routeId
  const knownSelected = requestedId
    ? studio.datasets.find((dataset) => dataset.id === requestedId)
    : undefined
  const missingRequested = Boolean(requestedId && !knownSelected)
  const routeView = viewFromRoute(normalizedRoute)
  const view: ViewKey = knownSelected
    ? isUploadedDataset(knownSelected)
      ? 'mine'
      : 'examples'
    : routeView ?? 'examples'

  const uploaded = useMemo(() => studio.datasets.filter(isUploadedDataset), [studio.datasets])
  const examples = useMemo(() => studio.datasets.filter((dataset) => !isUploadedDataset(dataset)), [
    studio.datasets,
  ])
  const pool = view === 'mine' ? uploaded : examples

  const displayNames = useMemo(() => {
    const bases = new Map<string, string>()
    const groups = new Map<string, string[]>()
    for (const dataset of studio.datasets) {
      const base = baseDatasetName((dataset.name || dataset.id).trim() || dataset.id)
      bases.set(dataset.id, base)
      const ids = groups.get(base) ?? []
      ids.push(dataset.id)
      groups.set(base, ids)
    }
    const tokens = new Map<string, string>()
    for (const ids of groups.values()) {
      if (ids.length > 1) {
        for (const [id, token] of distinctShortIds(ids, 8)) tokens.set(id, token)
      }
    }
    const names = new Map<string, string>()
    for (const dataset of studio.datasets) {
      const base = bases.get(dataset.id) ?? dataset.id
      const token = tokens.get(dataset.id)
      const raw = (dataset.name || dataset.id).trim() || dataset.id
      // main.tsx already runs withDistinctDatasetNames, so a name like
      // "clients.csv · 9bc1a6b4…" must not receive a second short ID.
      names.set(
        dataset.id,
        hasDatasetTokenSuffix(raw) ? raw : token ? `${base} · ${token}` : base,
      )
    }
    return names
  }, [studio.datasets])

  const nameOf = (dataset: Dataset) => displayNames.get(dataset.id) ?? dataset.name ?? dataset.id
  const baseOf = (dataset: Dataset) => baseDatasetName((dataset.name || dataset.id).trim() || dataset.id)

  const selected = useMemo(() => {
    if (knownSelected) return knownSelected
    if (requestedId) return undefined
    const saved = readStored(selectedKey(view))
    if (saved) {
      const remembered = pool.find((dataset) => dataset.id === saved)
      if (remembered) return remembered
    }
    return pool[0]
  }, [knownSelected, pool, requestedId, view])

  const [tasks, setTasks] = useState<TaskRecord[]>()
  const [tasksError, setTasksError] = useState('')
  const [tasksLoading, setTasksLoading] = useState(true)
  const [tasksVersion, setTasksVersion] = useState(0)
  const [active, setActive] = useState<{ id: string; tab: DetailTab }>(() =>
    selected ? { id: selected.id, tab: readDetailTab(selected.id) } : { id: '', tab: 'overview' },
  )
  const activeTab: DetailTab = selected
    ? active.id === selected.id
      ? active.tab
      : readDetailTab(selected.id)
    : 'overview'
  const [profile, setProfile] = useState<{ id: string; stats?: ProfileStatistics }>()
  const profileStats =
    selected && profile && profile.id === selected.id ? profile.stats : undefined

  useEffect(() => {
    let mounted = true
    setTasksLoading(true)
    setTasksError('')
    api<unknown>('tasks')
      .then((data) => {
        if (!mounted) return
        const raw = Array.isArray(data)
          ? data
          : data && typeof data === 'object' && Array.isArray((data as { tasks?: unknown }).tasks)
            ? (data as { tasks: unknown[] }).tasks
            : []
        const list = raw.filter(
          (item): item is TaskRecord =>
            Boolean(item && typeof item === 'object' && typeof (item as TaskRecord).id === 'string'),
        )
        setTasks(list)
      })
      .catch((e) => {
        if (!mounted) return
        setTasksError((e as Error).message || 'Не удалось загрузить задачи.')
      })
      .finally(() => {
        if (mounted) setTasksLoading(false)
      })
    return () => {
      mounted = false
    }
  }, [tasksVersion])

  useEffect(() => {
    if (!selected) return
    writeStored(selectedKey(isUploadedDataset(selected) ? 'mine' : 'examples'), selected.id)
  }, [selected])

  const currentDatasetId = selected?.id ?? ''
  const currentHash = typeof location === 'undefined' ? '' : location.hash
  useEffect(() => {
    if (!currentDatasetId) return
    const key = pageScrollKey(currentDatasetId)
    const saved = readPageScroll(currentDatasetId)
    let last = saved
    let frame = 0
    const onScroll = () => {
      if (typeof location !== 'undefined' && location.hash !== currentHash) return
      last = window.scrollY
      if (frame) return
      frame = requestAnimationFrame(() => {
        frame = 0
        try {
          sessionStorage.setItem(key, JSON.stringify(last))
        } catch {
          // sessionStorage may be unavailable in restricted browser modes
        }
      })
    }
    const restore = requestAnimationFrame(() => {
      if (saved > 0) window.scrollTo(0, saved)
    })
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => {
      window.removeEventListener('scroll', onScroll)
      cancelAnimationFrame(restore)
      if (frame) cancelAnimationFrame(frame)
      try {
        sessionStorage.setItem(key, JSON.stringify(last))
      } catch {
        // sessionStorage may be unavailable in restricted browser modes
      }
    }
  }, [currentDatasetId, currentHash])

  const taskCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const task of tasks ?? []) {
      const id = taskConfig(task)?.dataset
      if (typeof id === 'string') counts.set(id, (counts.get(id) ?? 0) + 1)
    }
    return counts
  }, [tasks])

  const modelCounts = useMemo(() => {
    const counts = new Map<string, number>()
    for (const model of studio.saved) {
      const id = model.config && typeof model.config === 'object' ? model.config.dataset : undefined
      if (typeof id === 'string') counts.set(id, (counts.get(id) ?? 0) + 1)
    }
    return counts
  }, [studio.saved])

  const datasetTasks = useMemo(
    () => (tasks ?? []).filter((task) => taskConfig(task)?.dataset === selected?.id),
    [selected?.id, tasks],
  )
  const datasetModels = useMemo(
    () =>
      studio.saved.filter(
        (model) => model.config && typeof model.config === 'object' && model.config.dataset === selected?.id,
      ),
    [selected?.id, studio.saved],
  )
  const relatedDatasets = useMemo(() => {
    if (!selected) return []
    const base = baseOf(selected)
    return studio.datasets
      .filter((dataset) => dataset.id !== selected.id && baseOf(dataset) === base)
      .map((dataset) => ({
        dataset,
        name: nameOf(dataset),
        tasks: taskCounts.get(dataset.id) ?? 0,
        models: modelCounts.get(dataset.id) ?? 0,
      }))
    // name helpers depend on displayNames, which changes with studio.datasets
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [displayNames, modelCounts, selected, studio.datasets, taskCounts])
  const relatedIds = useMemo(
    () => new Set(relatedDatasets.map((entry) => entry.dataset.id)),
    [relatedDatasets],
  )
  const otherTasks = useMemo(
    () => (tasks ?? []).filter((task) => relatedIds.has(taskConfig(task)?.dataset ?? '')),
    [relatedIds, tasks],
  )

  const tools = useMemo(
    () =>
      selected
        ? LIBRARY_TOOLS.map((tool) => ({ ...tool, compatibility: tool.check(selected) }))
        : [],
    [selected],
  )
  const pcaTool = tools.find((tool) => tool.id === 'pca')
  const canUse = selected ? selected.available !== false : false
  const canClassic = canUse && Boolean(selected && selected.numeric.length >= 2)
  const classicHref =
    selected && canClassic ? '#' + classicHash(defaults(selected).algorithm, selected.id) : undefined
  const previewScroll = useTableScroll(previewScrollKey(selected?.id ?? ''), selected?.id ?? '')
  const summaryScroll = useTableScroll(summaryScrollKey(selected?.id ?? ''), selected?.id ?? '')
  const toolMenuRef = useRef<HTMLDetailsElement>(null)

  function chooseTab(next: DetailTab) {
    if (!selected) return
    setActive({ id: selected.id, tab: next })
    writeStored(tabKey(selected.id), next)
  }

  function handleTabKey(event: KeyboardEvent<HTMLButtonElement>, current: DetailTab) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
    event.preventDefault()
    const index = DETAIL_TABS.findIndex(([tab]) => tab === current)
    let nextIndex = index
    if (event.key === 'ArrowRight') nextIndex = (index + 1) % DETAIL_TABS.length
    else if (event.key === 'ArrowLeft')
      nextIndex = (index - 1 + DETAIL_TABS.length) % DETAIL_TABS.length
    else if (event.key === 'Home') nextIndex = 0
    else nextIndex = DETAIL_TABS.length - 1
    const next = DETAIL_TABS[nextIndex][0]
    chooseTab(next)
    document.getElementById(`${uid}-tab-${next}`)?.focus()
  }

  function closeTools() {
    if (toolMenuRef.current) toolMenuRef.current.open = false
  }

  const preview = selected && Array.isArray(selected.preview) ? selected.preview : []
  const missingCells = selected
    ? (Array.isArray(selected.missing) ? selected.missing : []).reduce(
        (sum, value) => sum + (typeof value === 'number' && Number.isFinite(value) ? value : 0),
        0,
      )
    : 0
  const missingColumns = selected
    ? (Array.isArray(selected.missing) ? selected.missing : []).filter((value) => value > 0).length
    : 0
  const numericCount = selected ? selected.numeric.length : 0
  const categoricalCount = selected ? Math.max(0, selected.columns.length - numericCount) : 0
  const topCorrelation = profileStats?.correlations?.[0]
  const selectedName = selected ? nameOf(selected) : ''

  const linksPanel = selected ? (
    <div className="ds-link-groups">
      <section className="ds-group" aria-labelledby={`${uid}-tasks-title`}>
        <div className="ds-group__head">
          <div>
            <h3 id={`${uid}-tasks-title`}>Задачи на этой версии</h3>
            <small>
              Связаны с набором по ID {shortId(selected.id)}. Сохранённые настройки можно продолжить
              или скопировать на другую версию.
            </small>
          </div>
          <div className="ds-group__tools">
            <span className="ds-count" aria-label="Количество задач">
              {tasks ? datasetTasks.length : '…'}
            </span>
            <button
              type="button"
              className="secondary ds-btn ds-btn--small"
              onClick={() => setTasksVersion((value) => value + 1)}
              disabled={tasksLoading}
            >
              <RotateCcw size={14} aria-hidden="true" />
              Обновить
            </button>
          </div>
        </div>
        {tasksError && (
          <div className="ds-issues" role="alert">
            <b>Не удалось загрузить задачи.</b> {tasksError}{' '}
            <button
              type="button"
              className="link ds-inline-button"
              onClick={() => setTasksVersion((value) => value + 1)}
            >
              Повторить
            </button>
          </div>
        )}
        {tasksLoading && !tasks && (
          <p className="ds-loading" role="status">
            <LoaderCircle className="spin" size={16} aria-hidden="true" />
            Загружаем задачи…
          </p>
        )}
        {tasks && datasetTasks.length === 0 && !tasksError && (
          <p className="ds-empty-note">
            На эту версию ещё нет сохранённых задач.{' '}
            <a className="link" href={`#practice/${encodeURIComponent(selected.id)}`}>
              Начать задачу
            </a>
            .
          </p>
        )}
        {datasetTasks.length > 0 && (
          <div className="ds-entities">
            {datasetTasks.map((task) => (
              <TaskCard
                key={task.id}
                task={task}
                dataset={selected}
                versions={relatedDatasets.map(({ dataset, name }) => ({
                  id: dataset.id,
                  name,
                }))}
              />
            ))}
          </div>
        )}
      </section>

      <section className="ds-group" aria-labelledby={`${uid}-models-title`}>
        <div className="ds-group__head">
          <div>
            <h3 id={`${uid}-models-title`}>Модели на этой версии</h3>
            <small>
              Обученные и сохранённые модели остаются привязанными к ID данных{' '}
              {shortId(selected.id)}.
            </small>
          </div>
          <div className="ds-group__tools">
            <span className="ds-count" aria-label="Количество моделей">
              {datasetModels.length}
            </span>
            <a
              className="secondary ds-btn ds-btn--small"
              href={`#models?dataset=${encodeURIComponent(selected.id)}`}
            >
              Эксперименты по данным
              <ExternalLink size={14} aria-hidden="true" />
            </a>
          </div>
        </div>
        {datasetModels.length === 0 ? (
          <p className="ds-empty-note">
            На эту версию ещё нет сохранённых моделей.{' '}
            {canUse ? (
              <a className="link" href={`#practice/${encodeURIComponent(selected.id)}`}>
                Построить модель
              </a>
            ) : (
              'Файл данных недоступен — обучение невозможно.'
            )}
          </p>
        ) : (
          <div className="ds-entities">
            {datasetModels.map((model) => (
              <ModelCard key={model.id} model={model} tasks={tasks ?? []} />
            ))}
          </div>
        )}
      </section>

      {otherTasks.length > 0 && (
        <section className="ds-group" aria-labelledby={`${uid}-other-tasks-title`}>
          <div className="ds-group__head">
            <div>
              <h3 id={`${uid}-other-tasks-title`}>Задачи с других версий</h3>
              <small>
                Копия настроек создаётся по явной ссылке после проверки столбцов и цели. Исходная
                версия и её отчёт не меняются.
              </small>
            </div>
            <span className="ds-count" aria-label="Количество задач других версий">
              {otherTasks.length}
            </span>
          </div>
          <div className="ds-entities">
            {otherTasks.map((task) => {
              const sourceId = taskConfig(task)?.dataset
              const source = studio.datasets.find((dataset) => dataset.id === sourceId)
              return (
                <TaskCard
                  key={task.id}
                  task={task}
                  dataset={selected}
                  source={source}
                  sourceName={source ? nameOf(source) : sourceId}
                  copy
                />
              )
            })}
          </div>
        </section>
      )}

      {relatedDatasets.length > 0 && (
        <section className="ds-group" aria-labelledby={`${uid}-versions-title`}>
          <div className="ds-group__head">
            <div>
              <h3 id={`${uid}-versions-title`}>Другие версии файла</h3>
              <small>
                Одинаковые имена не перезаписывают друг друга: версии различаются по дате, размеру и
                ID.
              </small>
            </div>
            <span className="ds-count" aria-label="Количество других версий">
              {relatedDatasets.length}
            </span>
          </div>
          <div className="ds-entities">
            {relatedDatasets.map(({ dataset, name, tasks: taskTotal, models: modelTotal }) => (
              <article
                className={`ds-entity${dataset.available === false ? ' is-unavailable' : ''}`}
                key={dataset.id}
              >
                <div className="ds-entity__body">
                  <h4>{name}</h4>
                  <div className="ds-entity__meta">
                    {dataset.created_at && <span>загружен {shortDate(dataset.created_at) ?? dataset.created_at}</span>}
                    {formatBytes(dataset.size_bytes) && <span>{formatBytes(dataset.size_bytes)}</span>}
                    <span>
                      {number(dataset.rows)}{' '}
                      {plural(dataset.rows, 'строка', 'строки', 'строк')} · {dataset.columns.length}{' '}
                      {plural(dataset.columns.length, 'столбец', 'столбца', 'столбцов')}
                    </span>
                    <span className="ds-entity__id" title={`ID набора данных: ${dataset.id}`}>
                      ID {shortId(dataset.id)}
                    </span>
                    {taskTotal > 0 && (
                      <span>
                        {taskTotal} {plural(taskTotal, 'задача', 'задачи', 'задач')}
                      </span>
                    )}
                    {modelTotal > 0 && (
                      <span>
                        {modelTotal} {plural(modelTotal, 'модель', 'модели', 'моделей')}
                      </span>
                    )}
                    {dataset.available === false && (
                      <span className="ds-badge ds-badge--warn">Файл недоступен</span>
                    )}
                  </div>
                </div>
                <div className="ds-entity__actions">
                  <a
                    className="secondary ds-btn ds-btn--small"
                    href={`#datasets/${encodeURIComponent(dataset.id)}`}
                    onClick={() => writeStored(selectedKey('mine'), dataset.id)}
                  >
                    Открыть версию
                  </a>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  ) : null

  return (
    <div className="ds-page">
      <div className="ds-headline">
        <div className="ds-heading">
          <h1>Датасеты</h1>
          <p className="ds-subtitle">
            Табличные данные для изучения и практикума: без обязательной цели, с профилями столбцов
            и связью версий.
          </p>
        </div>
        <div className="ds-head-actions">
          <a className="secondary ds-btn" href="#lab/l13/images">
            Свой набор изображений
          </a>
          <button type="button" className="primary ds-btn" onClick={upload}>
            <Upload size={17} aria-hidden="true" />
            Загрузить данные
          </button>
        </div>
      </div>

      <nav className="ds-view-tabs" aria-label="Виды датасетов">
        <a
          href="#datasets?view=mine"
          className={view === 'mine' ? 'is-active' : undefined}
          aria-current={view === 'mine' ? 'page' : undefined}
        >
          Мои данные
        </a>
        <a
          href="#datasets"
          className={view === 'examples' ? 'is-active' : undefined}
          aria-current={view === 'examples' ? 'page' : undefined}
        >
          Примеры курса
        </a>
      </nav>

      {missingRequested ? (
        <section className="panel ds-state" role="alert">
          <Info size={26} aria-hidden="true" />
          <h2>Набор данных не найден</h2>
          <p>
            Набор «{requestedId}» не найден в библиотеке. Возможно, он ещё не загружен или ссылка
            устарела — данные не подменяются другим набором.
          </p>
          <div className="ds-state__actions">
            <a className="primary ds-btn" href="#datasets">
              К датасетам
            </a>
            <button type="button" className="secondary ds-btn" onClick={upload}>
              <Upload size={16} aria-hidden="true" />
              Загрузить данные
            </button>
          </div>
        </section>
      ) : (
        <>
          {pool.length === 0 ? (
            <section className="panel ds-state" role="status">
              {view === 'mine' ? (
                <>
                  <FileSpreadsheet size={26} aria-hidden="true" />
                  <h2>Пока нет своих таблиц</h2>
                  <p>
                    Загрузите CSV, TSV, XLSX или Parquet до 25 МБ. После загрузки откроется обзор
                    этой версии, а прежние файлы с тем же именем останутся доступны отдельно.
                  </p>
                  <div className="ds-state__actions">
                    <button type="button" className="primary ds-btn" onClick={upload}>
                      <Upload size={16} aria-hidden="true" />
                      Загрузить данные
                    </button>
                    <a className="secondary ds-btn" href="#datasets">
                      Примеры курса
                    </a>
                  </div>
                </>
              ) : (
                <>
                  <Database size={26} aria-hidden="true" />
                  <h2>Примеры курса недоступны</h2>
                  <p>
                    В библиотеке нет встроенных таблиц. Можно загрузить свою таблицу или открыть
                    лабораторию.
                  </p>
                  <div className="ds-state__actions">
                    <button type="button" className="primary ds-btn" onClick={upload}>
                      <Upload size={16} aria-hidden="true" />
                      Загрузить данные
                    </button>
                    <a className="secondary ds-btn" href="#lab">
                      В лабораторию
                    </a>
                  </div>
                </>
              )}
            </section>
          ) : (
            <section className="ds-grid" aria-label={view === 'mine' ? 'Мои данные' : 'Примеры курса'}>
              {pool.map((dataset) => (
                <DatasetCard
                  key={dataset.id}
                  dataset={dataset}
                  name={nameOf(dataset)}
                  selected={selected?.id === dataset.id}
                  taskCount={taskCounts.get(dataset.id) ?? 0}
                  modelCount={modelCounts.get(dataset.id) ?? 0}
                />
              ))}
              {view === 'examples' &&
                COURSE_LABS.map((lab) => (
                  <a className="panel ds-card ds-card--lab" href={lab.href} key={lab.href}>
                    <span className="ds-card__icon" aria-hidden="true">
                      <FlaskConical size={18} />
                    </span>
                    <span className="ds-card__body">
                      <b className="ds-card__title">{lab.title}</b>
                      <span className="ds-card__meta">{lab.text}</span>
                    </span>
                  </a>
                ))}
            </section>
          )}

          {selected && (
            <section className="panel ds-details" aria-label={`Набор данных ${selectedName}`}>
              <div className="ds-detail-head">
                <div className="ds-detail-title">
                  <h2>{selectedName}</h2>
                  <span className="ds-badge ds-badge--soft">
                    {isUploadedDataset(selected) ? 'Моя таблица' : 'Пример курса'}
                  </span>
                  {selected.available === false && (
                    <span className="ds-badge ds-badge--warn">Файл недоступен</span>
                  )}
                </div>
                <p className="ds-detail-meta">
                  {isUploadedDataset(selected) ? (
                    <span>
                      {shortDate(selected.created_at)
                        ? `загружен ${shortDate(selected.created_at)}`
                        : 'загружен ранее'}
                    </span>
                  ) : (
                    <span>встроенный пример</span>
                  )}
                  <span>
                    {number(selected.rows)}{' '}
                    {plural(selected.rows, 'строка', 'строки', 'строк')}
                  </span>
                  <span>
                    {selected.columns.length}{' '}
                    {plural(selected.columns.length, 'столбец', 'столбца', 'столбцов')}
                  </span>
                  {formatBytes(selected.size_bytes) && <span>{formatBytes(selected.size_bytes)}</span>}
                  <span>{selected.target ? `цель: ${selected.target}` : 'цель не требуется'}</span>
                  <span className="ds-detail-id" title={`ID набора данных: ${selected.id}`}>
                    ID {shortId(selected.id)}
                  </span>
                </p>
              </div>

              {selected.available === false && (
                <div className="ds-alert ds-alert--error" role="alert">
                  <Info size={18} aria-hidden="true" />
                  <div>
                    <b>Файл таблицы недоступен в хранилище</b>
                    <small>
                      Настройки задач и сохранённые модели остаются в библиотеке, но открыть данные,
                      построить профиль и обучить модель нельзя. Загрузите файл заново или вернитесь
                      к другому набору.
                    </small>
                  </div>
                </div>
              )}

              <div className="ds-actions">
                {canUse ? (
                  <details className="ds-tools" ref={toolMenuRef}>
                    <summary className="secondary ds-btn ds-tools__summary">
                      <FlaskConical size={17} aria-hidden="true" />
                      Исследовать в лаборатории
                      <ChevronDown className="ds-tools__chevron" size={16} aria-hidden="true" />
                    </summary>
                    <div className="ds-tools__menu" role="group" aria-label="Методы исследования">
                      <p className="ds-tools__hint">
                        Без учителя цель не требуется. Проверка учитывает размер таблицы и типы
                        столбцов.
                      </p>
                      <ul>
                        {tools.map((tool) => (
                          <li key={tool.id}>
                            {tool.compatibility.ok ? (
                              <a
                                href={`#lab/l04/${tool.id}/${encodeURIComponent(selected.id)}`}
                                onClick={closeTools}
                              >
                                <span className="ds-tools__icon ds-tools__icon--ok" aria-hidden="true">
                                  <Check size={14} />
                                </span>
                                <span>
                                  <b>{tool.title}</b>
                                </span>
                              </a>
                            ) : (
                              <span className="ds-tools__disabled" aria-disabled="true">
                                <span className="ds-tools__icon" aria-hidden="true">
                                  <Info size={14} />
                                </span>
                                <span>
                                  <b>{tool.title}</b>
                                  <small>{tool.compatibility.reason}</small>
                                </span>
                              </span>
                            )}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </details>
                ) : (
                  <span className="secondary ds-btn is-disabled" aria-disabled="true">
                    <FlaskConical size={17} aria-hidden="true" />
                    Исследовать в лаборатории
                  </span>
                )}

                {canUse ? (
                  <a className="primary ds-btn" href={`#practice/${encodeURIComponent(selected.id)}`}>
                    <Table2 size={17} aria-hidden="true" />
                    Построить модель
                  </a>
                ) : (
                  <span className="primary ds-btn is-disabled" aria-disabled="true">
                    <Table2 size={17} aria-hidden="true" />
                    Построить модель
                  </span>
                )}

                <a
                  className="secondary ds-btn"
                  href={`#models?dataset=${encodeURIComponent(selected.id)}`}
                >
                  Эксперименты по данным
                </a>

                {canUse && pcaTool?.compatibility.ok && (
                  <a
                    className="secondary ds-btn"
                    href={`#lab/l04/pca/${encodeURIComponent(selected.id)}`}
                  >
                    L04 · Проекция
                  </a>
                )}
                {classicHref && (
                  <a className="secondary ds-btn" href={classicHref}>
                    <FlaskConical size={17} aria-hidden="true" />
                    В лабораторию
                  </a>
                )}
              </div>

              <div className="ds-detail-tabs" role="tablist" aria-label="Содержимое набора данных">
                {DETAIL_TABS.map(([tab, label]) => (
                  <button
                    key={tab}
                    id={`${uid}-tab-${tab}`}
                    type="button"
                    role="tab"
                    aria-selected={activeTab === tab}
                    aria-controls={`${uid}-panel-${tab}`}
                    tabIndex={activeTab === tab ? 0 : -1}
                    className={activeTab === tab ? 'is-active' : undefined}
                    onClick={() => chooseTab(tab)}
                    onKeyDown={(event) => handleTabKey(event, tab)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="ds-panels">
                <div
                  id={`${uid}-panel-overview`}
                  className="ds-panel"
                  role="tabpanel"
                  aria-labelledby={`${uid}-tab-overview`}
                  hidden={activeTab !== 'overview'}
                >
                  {canUse ? (
                    <>
                      <div className="ds-facts">
                        <div>
                          <small>Пропуски</small>
                          <b>{number(missingCells)}</b>
                          <span>
                            {missingColumns
                              ? `в ${missingColumns} ${plural(missingColumns, 'столбце', 'столбцах', 'столбцах')}`
                              : 'пропущенных значений нет'}
                          </span>
                        </div>
                        <div>
                          <small>Повторы строк</small>
                          <b>{profileStats ? number(profileStats.duplicates) : '…'}</b>
                          <span>по всей таблице</span>
                        </div>
                        <div>
                          <small>Типы данных</small>
                          <b>
                            {numericCount} чисел · {categoricalCount} других
                          </b>
                          <span>числовые и категориальные столбцы</span>
                        </div>
                        <div>
                          <small>Связи между признаками</small>
                          <b>
                            {topCorrelation
                              ? `${feature(selected.id, topCorrelation[0])}: ${number(topCorrelation[1])}`
                              : profileStats
                                ? 'нет связей'
                                : '…'}
                          </b>
                          <span>корреляция Пирсона, топ-пары — во вкладке столбцов</span>
                        </div>
                      </div>

                      <div className="ds-section">
                        <div className="ds-section__head">
                          <h3>Первые строки</h3>
                          <small>
                            Показано {preview.length} из {number(selected.rows)}{' '}
                            {plural(selected.rows, 'строки', 'строк', 'строк')}
                          </small>
                        </div>
                        {preview.length ? (
                          <div
                            className="ds-table-scroll"
                            ref={previewScroll}
                            key={`preview-${selected.id}`}
                            tabIndex={0}
                            aria-label="Первые строки таблицы"
                          >
                            <table className="ds-table">
                              <thead>
                                <tr>
                                  {selected.columns.map((name) => (
                                    <th key={name} scope="col">
                                      {feature(selected.id, name)}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {preview.map((row, rowIndex) => (
                                  <tr key={rowIndex}>
                                    {selected.columns.map((_, columnIndex) => (
                                      <td key={columnIndex}>
                                        {String((row as unknown[] | undefined)?.[columnIndex] ?? '—')}
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        ) : (
                          <p className="ds-empty-note">Предпросмотр строк недоступен.</p>
                        )}
                      </div>

                      <div className="ds-section">
                        <div className="ds-section__head">
                          <h3>Сводка по столбцам</h3>
                          <small>Типы, уникальные значения и пропуски</small>
                        </div>
                        <div
                          className="ds-table-scroll"
                          ref={summaryScroll}
                          key={`summary-${selected.id}`}
                          tabIndex={0}
                          aria-label="Сводка по столбцам"
                        >
                          <table className="ds-table">
                            <thead>
                              <tr>
                                <th scope="col">Признак</th>
                                <th scope="col">Тип</th>
                                <th scope="col">Уникальных</th>
                                <th scope="col">Пропуски</th>
                              </tr>
                            </thead>
                            <tbody>
                              {selected.columns.map((column, index) => (
                                <tr key={column}>
                                  <td>{feature(selected.id, column)}</td>
                                  <td>{selected.numeric.includes(column) ? 'Число' : 'Категория'}</td>
                                  <td>{Array.isArray(selected.counts) ? selected.counts[index] ?? '—' : '—'}</td>
                                  <td>
                                    {Array.isArray(selected.missing) ? selected.missing[index] ?? '—' : '—'}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </>
                  ) : (
                    <p className="ds-empty-note">
                      Обзор и предпросмотр недоступны, пока файл таблицы не найден в хранилище.
                    </p>
                  )}
                </div>

                <div
                  id={`${uid}-panel-columns`}
                  className="ds-panel"
                  role="tabpanel"
                  aria-labelledby={`${uid}-tab-columns`}
                  hidden={activeTab !== 'columns'}
                >
                  {canUse ? (
                    <Profile
                      key={selected.id}
                      dataset={selected}
                      onStats={(stats) => setProfile({ id: selected.id, stats })}
                    />
                  ) : (
                    <p className="ds-empty-note">
                      Профиль столбцов недоступен: файл таблицы не найден в хранилище.
                    </p>
                  )}
                </div>

                <div
                  id={`${uid}-panel-links`}
                  className="ds-panel"
                  role="tabpanel"
                  aria-labelledby={`${uid}-tab-links`}
                  hidden={activeTab !== 'links'}
                >
                  {linksPanel}
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}
