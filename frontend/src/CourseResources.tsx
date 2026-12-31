import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { createPortal } from 'react-dom'
import {
  ChevronDown, ChevronRight, CircleAlert, FileText, HardDriveDownload,
  Images, LoaderCircle, PackageOpen, RefreshCw, X,
} from 'lucide-react'
import { Cifar10PythonPanel } from './Cifar10Python'
import { ReadingIllustrationsDialog } from './ReadingIllustrations'
import { useLectureInstall } from './useLectureInstall'
import {
  buildQueueSeeds, courseResourcesQueue, type QueueEntry, type QueueSnapshot,
} from './courseResourceQueue'
import './courseResources.css'

type ResourceSource = { id: string; label: string; action: string; size_bytes: number | null }
type ResourceState = 'ready' | 'available' | 'manual' | 'unverified' | 'conflict'
type ResourceItem = {
  id: string; lecture: string; lecture_index: number; kind: string
  name: string; title: string; purpose: string; cells: number[]; files: string[]
  state: ResourceState; state_reason: string | null; selectable: boolean; offline: boolean
  size_bytes: number | null; sources: ResourceSource[]; hint: string | null
  source_label: string; not_author_original?: boolean
}
type LibraryGroup = {
  action: string; label: string; packages: string[]; missing: string[];
  missing_count: number; total: number; state: 'ready' | 'partial' | 'missing'
}
type LibraryInfo = {
  state: 'ready' | 'partial' | 'missing'; installed: number; total: number; missing: number
  groups: LibraryGroup[]; note: string
}
type NotebookInfo = { state: 'ready' | 'manual' | 'conflict'; name: string | null; bytes: number | null; hint?: string }
type LectureInfo = {
  index: number; lecture: string; title: string; notebook: NotebookInfo
  libraries: LibraryInfo; items: ResourceItem[]
}
type CifarSpecial = {
  id: string; title: string; state: ResourceState; lectures: string[]; lecture_index: number
  cache_state: string; cache_reason: string | null; archive_bytes: number | null
  per_lecture_bytes: number | null; all_lectures_bytes: number | null
  lectures_status: Array<{ lecture: string; state: string; files_present: number; files_total: number; bytes_needed: number | null; reason: string | null }>
  note: string
}
type IllustrationsSpecial = {
  id: string; title: string; state: ResourceState; note: string
  packages: number; bindings: number | null; bytes: number | null
}
type Overview = {
  schema: string; source_options: Array<{ id: string; label: string }>
  summary: {
    lectures: number; notebooks_ready: number; items_total: number
    by_state: Record<ResourceState, number>; selectable: number; offline_selectable: number; libraries_ready: number
  }
  lectures: LectureInfo[]
  special: { cifar10: CifarSpecial; illustrations: IllustrationsSpecial }
  notice: string
}
type View = 'browse' | 'preview' | 'queue'

const STATE_LABEL: Record<ResourceState, string> = {
  ready: 'Уже есть', available: 'Можно подготовить', manual: 'Нужен файл / вручную',
  unverified: 'Не проверено', conflict: 'Конфликт / ошибка',
}
const QUEUE_LABEL: Record<string, string> = {
  queued: 'Ожидает', waiting: 'Ждёт очередь', running: 'Выполняется',
  done: 'Готово', error: 'Ошибка', skipped: 'Пропущено',
}
const RESTART_MESSAGE = 'Сервер ML Studio ещё не обновлён. Перезапустите приложение и обновите страницу.'

function isObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}
function isState(value: unknown): value is ResourceState {
  return typeof value === 'string' && value in STATE_LABEL
}
function isInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}
function nullableInt(value: unknown): number | null | undefined {
  if (value === null || value === undefined) return null
  return isInt(value) ? value : undefined
}
function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return 'неизвестен'
  if (bytes < 1024) return `${bytes} Б`
  let value = bytes / 1024
  const units = ['КиБ', 'МиБ', 'ГиБ']
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1 }
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
  return `${value.toLocaleString('ru-RU', { maximumFractionDigits: digits })} ${units[unit]}`
}

function parseSource(value: unknown): ResourceSource | null {
  if (!isObject(value) || typeof value.id !== 'string' || typeof value.label !== 'string' || typeof value.action !== 'string') return null
  const size = nullableInt(value.size_bytes)
  if (size === undefined) return null
  return { id: value.id, label: value.label, action: value.action, size_bytes: size }
}

function parseItem(value: unknown, lecture: string, lectureIndex: number): ResourceItem | null {
  if (!isObject(value) || typeof value.id !== 'string' || typeof value.name !== 'string' ||
      typeof value.title !== 'string' || typeof value.purpose !== 'string' || !isState(value.state) ||
      typeof value.selectable !== 'boolean' || typeof value.offline !== 'boolean') return null
  const cells = Array.isArray(value.cells) ? value.cells.filter(isInt) : []
  const files = Array.isArray(value.files) ? value.files.filter((x): x is string => typeof x === 'string') : []
  const sources: ResourceSource[] = []
  if (Array.isArray(value.sources)) {
    for (const raw of value.sources) {
      const source = parseSource(raw)
      if (!source) return null
      sources.push(source)
    }
  }
  const size = nullableInt(value.size_bytes)
  if (size === undefined) return null
  if (typeof value.lecture !== 'string' || typeof value.lecture_index !== 'number') return null
  return {
    id: value.id, lecture, lecture_index: lectureIndex,
    kind: typeof value.kind === 'string' ? value.kind : 'resource',
    name: value.name, title: value.title, purpose: value.purpose, cells, files,
    state: value.state, state_reason: typeof value.state_reason === 'string' ? value.state_reason : null,
    selectable: value.selectable, offline: value.offline, size_bytes: size, sources,
    hint: typeof value.hint === 'string' ? value.hint : null,
    source_label: typeof value.source_label === 'string' ? value.source_label : '',
    not_author_original: value.not_author_original === true,
  }
}

function parseLibrary(value: unknown): LibraryInfo | null {
  if (!isObject(value) || !['ready', 'partial', 'missing'].includes(value.state as string) ||
      !isInt(value.installed) || !isInt(value.total) || !isInt(value.missing) ||
      !Array.isArray(value.groups) || typeof value.note !== 'string') return null
  const groups: LibraryGroup[] = []
  for (const raw of value.groups) {
    if (!isObject(raw) || typeof raw.action !== 'string' || typeof raw.label !== 'string' ||
        !Array.isArray(raw.packages) || !Array.isArray(raw.missing) ||
        !isInt(raw.missing_count) || !isInt(raw.total) ||
        !['ready', 'partial', 'missing'].includes(raw.state as string)) return null
    groups.push({
      action: raw.action, label: raw.label,
      packages: raw.packages.filter((x): x is string => typeof x === 'string'),
      missing: raw.missing.filter((x): x is string => typeof x === 'string'),
      missing_count: raw.missing_count, total: raw.total, state: raw.state as LibraryGroup['state'],
    })
  }
  return {
    state: value.state as LibraryInfo['state'], installed: value.installed, total: value.total,
    missing: value.missing, groups, note: value.note,
  }
}

function parseOverview(value: unknown): Overview | null {
  if (!isObject(value) || value.schema !== 'mlstudio.course_resources.overview.v1' ||
      !isObject(value.summary) || !Array.isArray(value.lectures) || value.lectures.length !== 15 ||
      !isObject(value.special) || !Array.isArray(value.source_options)) return null
  const summary = value.summary
  if (!isInt(summary.lectures) || !isInt(summary.notebooks_ready) || !isInt(summary.items_total) ||
      !isObject(summary.by_state) || !isInt(summary.selectable) || !isInt(summary.offline_selectable) ||
      !isInt(summary.libraries_ready)) return null
  const byState = {} as Record<ResourceState, number>
  for (const state of Object.keys(STATE_LABEL) as ResourceState[]) {
    const count = summary.by_state[state]
    if (!isInt(count)) return null
    byState[state] = count
  }
  const sourceOptions: Array<{ id: string; label: string }> = []
  for (const raw of value.source_options) {
    if (!isObject(raw) || typeof raw.id !== 'string' || typeof raw.label !== 'string') return null
    sourceOptions.push({ id: raw.id, label: raw.label })
  }
  const lectures: LectureInfo[] = []
  for (let index = 0; index < value.lectures.length; index++) {
    const raw = value.lectures[index]
    if (!isObject(raw) || typeof raw.lecture !== 'string' || typeof raw.title !== 'string' ||
        !isInt(raw.index) || raw.index !== index || !isObject(raw.notebook) ||
        !['ready', 'manual', 'conflict'].includes(raw.notebook.state as string) ||
        !Array.isArray(raw.items)) return null
    const libraries = parseLibrary(raw.libraries)
    if (!libraries) return null
    const notebook: NotebookInfo = {
      state: raw.notebook.state as NotebookInfo['state'],
      name: typeof raw.notebook.name === 'string' ? raw.notebook.name : null,
      bytes: nullableInt(raw.notebook.bytes) ?? null,
      hint: typeof raw.notebook.hint === 'string' ? raw.notebook.hint : undefined,
    }
    const items: ResourceItem[] = []
    for (const rawItem of raw.items) {
      const item = parseItem(rawItem, raw.lecture, index)
      if (!item) return null
      items.push(item)
    }
    lectures.push({ index, lecture: raw.lecture, title: raw.title, notebook, libraries, items })
  }
  const cifarRaw = value.special.cifar10
  const illusRaw = value.special.illustrations
  if (!isObject(cifarRaw) || !isObject(illusRaw)) return null
  if (typeof cifarRaw.title !== 'string' || !isState(cifarRaw.state) || typeof cifarRaw.note !== 'string' ||
      !Array.isArray(cifarRaw.lectures_status) || !Array.isArray(cifarRaw.lectures)) return null
  if (typeof illusRaw.title !== 'string' || !isState(illusRaw.state) || typeof illusRaw.note !== 'string' ||
      !isInt(illusRaw.packages)) return null
  const cifar: CifarSpecial = {
    id: 'cifar10', title: cifarRaw.title, state: cifarRaw.state,
    lectures: cifarRaw.lectures.filter((x): x is string => typeof x === 'string'),
    lecture_index: isInt(cifarRaw.lecture_index) ? cifarRaw.lecture_index : 5,
    cache_state: typeof cifarRaw.cache_state === 'string' ? cifarRaw.cache_state : 'missing',
    cache_reason: typeof cifarRaw.cache_reason === 'string' ? cifarRaw.cache_reason : null,
    archive_bytes: nullableInt(cifarRaw.archive_bytes) ?? null,
    per_lecture_bytes: nullableInt(cifarRaw.per_lecture_bytes) ?? null,
    all_lectures_bytes: nullableInt(cifarRaw.all_lectures_bytes) ?? null,
    lectures_status: cifarRaw.lectures_status.filter(isObject).map((row) => ({
      lecture: typeof row.lecture === 'string' ? row.lecture : '',
      state: typeof row.state === 'string' ? row.state : 'missing',
      files_present: isInt(row.files_present) ? row.files_present : 0,
      files_total: isInt(row.files_total) ? row.files_total : 0,
      bytes_needed: nullableInt(row.bytes_needed) ?? null,
      reason: typeof row.reason === 'string' ? row.reason : null,
    })),
    note: cifarRaw.note,
  }
  const illustrations: IllustrationsSpecial = {
    id: 'illustrations', title: illusRaw.title, state: illusRaw.state, note: illusRaw.note,
    packages: illusRaw.packages,
    bindings: nullableInt(illusRaw.bindings) ?? null,
    bytes: nullableInt(illusRaw.bytes) ?? null,
  }
  return {
    schema: value.schema, source_options: sourceOptions,
    summary: {
      lectures: summary.lectures, notebooks_ready: summary.notebooks_ready, items_total: summary.items_total,
      by_state: byState, selectable: summary.selectable, offline_selectable: summary.offline_selectable,
      libraries_ready: summary.libraries_ready,
    },
    lectures, special: { cifar10: cifar, illustrations },
    notice: typeof value.notice === 'string' ? value.notice : '',
  }
}

async function overviewError(response: Response): Promise<string> {
  if (response.status === 404 || response.status === 405) return RESTART_MESSAGE
  try {
    const raw: unknown = await response.json()
    if (isObject(raw) && typeof raw.detail === 'string') return raw.detail.slice(0, 500)
  } catch { /* ignore */ }
  return 'Не удалось получить каталог материалов курса.'
}

function CifarScenario() {
  const install = useLectureInstall(5, true, () => {})
  return <div className="cr-cifar-panel"><Cifar10PythonPanel index={5} install={install} /></div>
}

function StatusBadge({ state }: { state: ResourceState }) {
  return <span className={`cr-badge is-${state}`}>{STATE_LABEL[state]}</span>
}

function LectureCounts({ items }: { items: ResourceItem[] }) {
  const counts = { ready: 0, available: 0, manual: 0, unverified: 0, conflict: 0 }
  for (const item of items) counts[item.state] += 1
  const parts: string[] = []
  if (counts.available) parts.push(`можно: ${counts.available}`)
  if (counts.ready) parts.push(`есть: ${counts.ready}`)
  if (counts.manual) parts.push(`вручную: ${counts.manual}`)
  if (counts.unverified) parts.push(`не проверено: ${counts.unverified}`)
  if (counts.conflict) parts.push(`конфликт: ${counts.conflict}`)
  return <span className="cr-counts">{parts.join(' · ')}</span>
}

export function CourseResourcesDialog({
  open,
  onClose,
  canOpenCourse = true,
}: {
  open: boolean
  onClose: () => void
  canOpenCourse?: boolean
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const [overview, setOverview] = useState<Overview | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [view, setView] = useState<View>('browse')
  const [expanded, setExpanded] = useState<Set<number>>(new Set())
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [sourceChoice, setSourceChoice] = useState<'' | 'original' | 'github'>('')
  const [readingOpen, setReadingOpen] = useState(false)
  const [cifarOpen, setCifarOpen] = useState(false)
  const [actionError, setActionError] = useState('')
  const queue = useSyncExternalStore(
    courseResourcesQueue.subscribe,
    courseResourcesQueue.getSnapshot,
    courseResourcesQueue.getSnapshot,
  ) as QueueSnapshot
  const lastTerminal = useRef(queue.terminalVersion)

  const loadOverview = useCallback(async (showLoading = true) => {
    if (showLoading) setLoading(true)
    setError('')
    try {
      const response = await fetch('/api/course/resources/overview', { cache: 'no-store' })
      if (!response.ok) throw new Error(await overviewError(response))
      let raw: unknown
      try { raw = await response.json() } catch { throw new Error(RESTART_MESSAGE) }
      const parsed = parseOverview(raw)
      if (!parsed) throw new Error(RESTART_MESSAGE)
      setOverview(parsed)
      setSelected((previous) => {
        if (!previous.size) return previous
        const allowed = new Set(parsed.lectures.flatMap((lecture) => lecture.items.filter((item) => item.selectable).map((item) => item.id)))
        return new Set([...previous].filter((id) => allowed.has(id)))
      })
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Не удалось получить каталог материалов курса.')
    } finally {
      if (showLoading) setLoading(false)
    }
  }, [])

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    if (open) {
      if (!dialog.open) {
        try { dialog.showModal() } catch { onCloseRef.current(); return }
      }
      setError('')
      setActionError('')
      setSelected(new Set())
      setSourceChoice('')
      setExpanded(new Set())
      setCifarOpen(false)
      setReadingOpen(false)
      setView(queue.active ? 'queue' : 'browse')
      void loadOverview(true)
    } else if (dialog.open) {
      dialog.close()
    }
  }, [open, loadOverview])

  useEffect(() => () => { if (dialogRef.current?.open) dialogRef.current.close() }, [])

  useEffect(() => {
    if (!open) return
    if (queue.terminalVersion !== lastTerminal.current) {
      lastTerminal.current = queue.terminalVersion
      void loadOverview(false)
    }
  }, [queue.terminalVersion, open, loadOverview])

  const itemsById = useMemo(() => {
    const map = new Map<string, ResourceItem>()
    for (const lecture of overview?.lectures ?? []) for (const item of lecture.items) map.set(item.id, item)
    return map
  }, [overview])

  const selectedItems = useMemo(() =>
    (overview?.lectures ?? []).flatMap((lecture) => lecture.items.filter((item) => selected.has(item.id))),
  [overview, selected])

  const allSelectableIds = useMemo(() =>
    (overview?.lectures ?? []).flatMap((lecture) => lecture.items.filter((item) => item.selectable).map((item) => item.id)),
  [overview])
  const offlineSelectableIds = useMemo(() =>
    (overview?.lectures ?? []).flatMap((lecture) => lecture.items.filter((item) => item.selectable && item.offline).map((item) => item.id)),
  [overview])

  const chosenSource = useCallback((item: ResourceItem): ResourceSource | null => {
    if (!item.sources.length) return null
    if (item.sources.length === 1) return item.sources[0]
    if (!sourceChoice) return null
    return item.sources.find((source) => source.id === sourceChoice) ?? null
  }, [sourceChoice])

  const needsSourceChoice = selectedItems.some((item) => item.sources.length > 1)
  const missingSourceItems = selectedItems.filter((item) => !chosenSource(item))
  const selectedEntries = selectedItems.map((item) => ({ item, source: chosenSource(item) }))
  const knownBytes = selectedEntries.reduce((sum, { source }) => sum + (source?.size_bytes ?? 0), 0)
  const unknownSizes = selectedEntries.filter(({ source }) => source && source.size_bytes === null).length
  const selectedLectureIndexes = new Set(selectedItems.map((item) => item.lecture_index))
  const unselectedLectures = (overview?.lectures ?? []).filter((lecture) => !selectedLectureIndexes.has(lecture.index))

  const skippedItems = useMemo(() => {
    const skipped: ResourceItem[] = []
    for (const lecture of overview?.lectures ?? []) {
      if (!selectedLectureIndexes.has(lecture.index)) continue
      for (const item of lecture.items) {
        if (!selected.has(item.id) && item.state !== 'ready') skipped.push(item)
      }
    }
    return skipped
  }, [overview, selected, selectedLectureIndexes])

  function close() {
    if (dialogRef.current?.open) dialogRef.current.close()
    else onClose()
  }

  function toggleSelected(id: string) {
    setSelected((previous) => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
    setActionError('')
  }

  function toggleLecture(lecture: LectureInfo) {
    const ids = lecture.items.filter((item) => item.selectable).map((item) => item.id)
    if (!ids.length) return
    setSelected((previous) => {
      const next = new Set(previous)
      const all = ids.every((id) => next.has(id))
      for (const id of ids) { if (all) next.delete(id); else next.add(id) }
      return next
    })
  }

  function goPreview() {
    setActionError('')
    if (!selectedItems.length) return
    setView('preview')
  }

  function confirmQueue() {
    if (missingSourceItems.length) {
      setActionError('Выберите источник для совместимых файлов.')
      return
    }
    if (queue.active) {
      setActionError('Другая очередь уже выполняется. Дождитесь её завершения.')
      return
    }
    const seeds = buildQueueSeeds(selectedEntries.flatMap(({ item, source }) => source ? [{
      id: item.id, lectureIndex: item.lecture_index, lecture: item.lecture,
      name: item.name, title: item.title,
      source: { id: source.id, action: source.action, label: source.label, sizeBytes: source.size_bytes },
    }] : []))
    if (!seeds.length) {
      setActionError('Нет выбранных материалов для подготовки.')
      return
    }
    const started = courseResourcesQueue.start(seeds)
    if (!started) {
      setActionError('Не удалось запустить очередь: уже выполняется другая подготовка.')
      return
    }
    setView('queue')
  }

  function newPreparation() {
    if (queue.active) return
    courseResourcesQueue.clear()
    setSelected(new Set())
    setSourceChoice('')
    setActionError('')
    setView('browse')
    void loadOverview(false)
  }

  const selectedCount = selectedItems.length
  const progressDone = queue.done + queue.failed + queue.skipped
  const progressPercent = queue.total ? Math.round((progressDone / queue.total) * 100) : 0
  const readingLecture = selectedItems[0]?.lecture_index ?? 0

  return createPortal(
    <>
    <dialog ref={dialogRef} className="cr-dialog" aria-labelledby="cr-title"
      onCancel={(event) => { event.preventDefault(); close() }}
      onClose={() => { if (open) onClose() }}
      onClick={(event) => { if (event.target === event.currentTarget) close() }}
    >
      <div className="cr-head">
        <div>
          <h2 id="cr-title"><PackageOpen size={19} aria-hidden="true" /> Подготовка материалов курса</h2>
          <p>L01–L15: что есть на компьютере и что можно подготовить</p>
        </div>
        <button type="button" className="icon cr-close" aria-label="Закрыть подготовку материалов курса"
          title="Закрыть" onClick={close}><X size={18} /></button>
      </div>

      <div className="cr-body">
        {view === 'browse' && (
          <>
            {overview && (
              <div className="cr-summary" aria-label="Сводка по материалам">
                <div className="cr-summary-top">
                  <span><b>Ноутбуки:</b> {overview.summary.notebooks_ready} / 15</span>
                  <span><b>Материалов:</b> {overview.summary.items_total}</span>
                  <span><b>Библиотеки .venv-live:</b> {overview.summary.libraries_ready} / 15 лекций готовы</span>
                </div>
                <div className="cr-state-grid">
                  {(['ready', 'available', 'manual', 'unverified', 'conflict'] as ResourceState[]).map((state) => (
                    <div key={state} className={`cr-state-card is-${state}`}>
                      <b>{overview.summary.by_state[state]}</b>
                      <span>{STATE_LABEL[state]}</span>
                    </div>
                  ))}
                </div>
                <p className="cr-notice">{overview.notice}</p>
              </div>
            )}
            <details className="cr-libraries">
              <summary><span><HardDriveDownload size={15} aria-hidden="true" /> Библиотеки .venv-live — отдельно от материалов</span><ChevronDown size={15} /></summary>
              <div className="cr-libraries-body">
                <p>Библиотеки ставятся только отдельным явным действием в окне «Установить» конкретной лекции; здесь они не устанавливаются, не выбираются для очереди и не смешиваются с файлами и данными.</p>
                {overview ? <ul className="cr-libraries-list">
                  {overview.lectures.map((lecture) => (
                    <li key={lecture.index} className={`is-${lecture.libraries.state}`}>
                      <b>{lecture.lecture}</b>
                      <span>{lecture.libraries.state === 'ready' ? 'библиотеки готовы' :
                        lecture.libraries.state === 'partial' ? `частично: ${lecture.libraries.installed} из ${lecture.libraries.total}` :
                          `не установлены (${lecture.libraries.total})`}</span>
                      {lecture.libraries.groups.some((group) => group.missing.length) && (
                        <small>нет: {lecture.libraries.groups.flatMap((group) => group.missing).slice(0, 8).join(', ')}{
                          lecture.libraries.missing > 8 ? ` и ещё ${lecture.libraries.missing - 8}` : ''}</small>
                      )}
                      {canOpenCourse && <a href={`#course/${lecture.index}/0`} onClick={close}>Открыть лекцию</a>}
                    </li>
                  ))}
                </ul> : <p className="cr-muted">Загрузка…</p>}
              </div>
            </details>

            {overview && (
              <section className="cr-special" aria-label="Отдельные сценарии">
                <div className="cr-special-card">
                  <div className="cr-special-head">
                    <b>{overview.special.cifar10.title}</b>
                    <StatusBadge state={overview.special.cifar10.state} />
                  </div>
                  <p>Один архив на пять лекций: L06, L07, L08, L10, L13. Архив не входит в поставку; подготовка и локальный импорт — в действующем блоке CIFAR-10 Python, без повторного скачивания для каждой лекции.</p>
                  <p className="cr-muted">Кэш: {overview.special.cifar10.cache_state === 'missing' ? 'архива нет' : overview.special.cifar10.cache_state};
                    {' '}архив {formatBytes(overview.special.cifar10.archive_bytes)};
                    {' '}лекции: {overview.special.cifar10.lectures_status.map((row) => `${row.lecture} ${row.state === 'installed' ? 'готово' : row.state === 'missing' ? 'нет' : row.state}`).join(', ')}</p>
                  <button type="button" className="secondary" disabled={queue.active}
                    onClick={() => setCifarOpen((value) => !value)}>
                    {cifarOpen ? 'Скрыть блок CIFAR-10 Python' : 'Открыть блок CIFAR-10 Python'}
                  </button>
                  {cifarOpen && <CifarScenario />}
                </div>
                <div className="cr-special-card">
                  <div className="cr-special-head">
                    <b>{overview.special.illustrations.title}</b>
                    <StatusBadge state={overview.special.illustrations.state} />
                  </div>
                  <p>Пакеты известны по доверенному индексу: {overview.special.illustrations.packages} шт.,
                    {' '}{overview.special.illustrations.bindings ?? '—'} привязок. Проверка на диске и импорт локальных ZIP — только по явному действию в существующем окне «Иллюстрации офлайн».</p>
                  <button type="button" className="secondary" disabled={queue.active}
                    onClick={() => setReadingOpen(true)}>
                    <Images size={15} /> Открыть иллюстрации офлайн
                  </button>
                </div>
              </section>
            )}

            {loading && !overview && <p className="cr-loading" role="status"><LoaderCircle className="cr-spin" size={17} /> Загружаем каталог материалов…</p>}
            {error && <div className="cr-alert" role="alert"><CircleAlert size={16} /> {error}</div>}
            {overview && (
              <>
                <div className="cr-toolbar">
                  <span role="status">Выбрано материалов: <b>{selectedCount}</b></span>
                  <div className="cr-toolbar-actions">
                    <button type="button" className="secondary" disabled={!allSelectableIds.length || queue.active}
                      onClick={() => setSelected(new Set(allSelectableIds))}>Выбрать всё доступное</button>
                    <button type="button" className="secondary" disabled={!offlineSelectableIds.length || queue.active}
                      title="Только действия, которые можно выполнить без сети по текущему состоянию"
                      onClick={() => setSelected(new Set(offlineSelectableIds))}>Только локально (без сети)</button>
                    <button type="button" className="secondary" disabled={!selectedCount}
                      onClick={() => setSelected(new Set())}>Снять выбор</button>
                    <button type="button" className="secondary" disabled={loading}
                      onClick={() => void loadOverview(false)}><RefreshCw size={14} /> Обновить</button>
                  </div>
                </div>
                {queue.entries.length > 0 && !queue.active && (
                  <div className="cr-queue-banner" role="status">
                    <span>Последняя подготовка: готово {queue.done}, ошибок {queue.failed}, пропущено {queue.skipped}.</span>
                    <button type="button" className="secondary" onClick={() => setView('queue')}>Открыть итог</button>
                  </div>
                )}
                <div className="cr-lectures">
                  {overview.lectures.map((lecture) => {
                    const openLecture = expanded.has(lecture.index)
                    const selectableIds = lecture.items.filter((item) => item.selectable).map((item) => item.id)
                    const lectureSelected = selectableIds.filter((id) => selected.has(id)).length
                    const allSelected = selectableIds.length > 0 && lectureSelected === selectableIds.length
                    return (
                      <section key={lecture.index} className="cr-lecture" aria-label={`${lecture.lecture} ${lecture.title}`}>
                        <div className="cr-lecture-head">
                          <button type="button" className="cr-expand" aria-expanded={openLecture}
                            aria-controls={`cr-lecture-${lecture.index}`}
                            onClick={() => setExpanded((previous) => {
                              const next = new Set(previous)
                              if (next.has(lecture.index)) next.delete(lecture.index)
                              else next.add(lecture.index)
                              return next
                            })}>
                            {openLecture ? <ChevronDown size={17} /> : <ChevronRight size={17} />}
                            <b>{lecture.lecture}</b>
                            <span className="cr-lecture-title">{lecture.title}</span>
                          </button>
                          <div className="cr-lecture-meta">
                            <span className={`cr-pill ${lecture.notebook.state === 'ready' ? 'is-ready' : 'is-manual'}`}>
                              Ноутбук: {lecture.notebook.state === 'ready' ? 'есть' : 'не установлен'}
                            </span>
                            <span className={`cr-pill is-lib-${lecture.libraries.state}`}>
                              .venv-live: {lecture.libraries.state === 'ready' ? 'готово' : lecture.libraries.state === 'partial' ? 'частично' : 'нет'}
                            </span>
                            <LectureCounts items={lecture.items} />
                            {lectureSelected > 0 && <span className="cr-pill is-selected">выбрано {lectureSelected}</span>}
                          </div>
                        </div>
                        {openLecture && (
                          <div className="cr-lecture-body" id={`cr-lecture-${lecture.index}`}>
                            <div className="cr-lecture-actions">
                              <label className="cr-check">
                                <input type="checkbox" checked={allSelected} disabled={!selectableIds.length || queue.active}
                                  onChange={() => toggleLecture(lecture)} />
                                <span>{selectableIds.length ? `Выбрать доступное в ${lecture.lecture}` : 'Нет доступных для подготовки файлов'}</span>
                              </label>
                              {canOpenCourse && <a className="cr-link" href={`#course/${lecture.index}/0`} onClick={close}>Открыть лекцию →</a>}
                            </div>
                            <div className="cr-notebook-line">
                              <FileText size={14} aria-hidden="true" />
                              <span>Ноутбук: {lecture.notebook.name || 'файл не найден'}{lecture.notebook.state === 'ready' ? ` · ${formatBytes(lecture.notebook.bytes)}` : ''}</span>
                              {lecture.notebook.hint && <small>{lecture.notebook.hint}</small>}
                            </div>
                            <ul className="cr-items">
                              {lecture.items.map((item) => (
                                <li key={item.id} className={`cr-item is-${item.state}`}>
                                  <label className="cr-item-main">
                                    {item.selectable && (
                                      <input type="checkbox" checked={selected.has(item.id)} disabled={queue.active}
                                        aria-label={`Выбрать ${item.title}`} onChange={() => toggleSelected(item.id)} />
                                    )}
                                    <span className="cr-item-copy">
                                      <span className="cr-item-title">
                                        <b>{item.title}</b>
                                        <StatusBadge state={item.state} />
                                        {item.offline && <span className="cr-pill is-offline">без сети</span>}
                                        {item.not_author_original && <span className="cr-pill is-reserve">не авторский</span>}
                                      </span>
                                      <span className="cr-item-purpose">{item.purpose}</span>
                                      <span className="cr-item-meta">
                                        {item.cells.length > 0 ? `Ячейки ${item.cells.map((cell) => `№${cell}`).join(', ')} · ` : ''}
                                        {item.sources.length > 1
                                          ? `Источник: ${item.sources.map((source) => source.label).join(' или ')}`
                                          : `Источник: ${item.sources[0]?.label ?? item.source_label}`}
                                        {' · '}Размер: {item.size_bytes !== null ? formatBytes(item.size_bytes) : (item.sources.length > 1 ? 'зависит от источника' : 'неизвестен')}
                                      </span>
                                      {item.state_reason && <span className="cr-item-reason">{item.state_reason}</span>}
                                      {item.hint && <span className="cr-item-hint">{item.hint}</span>}
                                    </span>
                                  </label>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </section>
                    )
                  })}
                </div>
                <div className="cr-actions">
                  <span>Выбрано: <b>{selectedCount}</b> · {selectedLectureIndexes.size} лекц.</span>
                  <button type="button" className="primary" disabled={!selectedCount || !!error || queue.active}
                    onClick={goPreview}>Предпросмотр и подготовка ({selectedCount})</button>
                </div>
              </>
            )}
          </>
        )}

        {view === 'preview' && (
          <div className="cr-preview">
            <div className="cr-view-head">
              <button type="button" className="secondary" onClick={() => setView('browse')}>← Назад к выбору</button>
              <h3>Предпросмотр подготовки</h3>
            </div>
            <div className="cr-preview-summary">
              <span>Лекций с файлами: <b>{selectedLectureIndexes.size}</b></span>
              <span>Файлов: <b>{selectedEntries.length}</b></span>
              <span>Известный объём: <b>{formatBytes(knownBytes)}</b></span>
              <span>Неизвестный объём: <b>{unknownSizes}</b></span>
              {unselectedLectures.length > 0 && <span>Вне выбора: <b>{unselectedLectures.length}</b> лекц. ({unselectedLectures.map((lecture) => lecture.lecture).join(', ')})</span>}
            </div>
            {needsSourceChoice && (
              <fieldset className="cr-source-picker">
                <legend>Источник для совместимых файлов L05, L11, L15</legend>
                <p>Выберите источник явно. При ошибке выбранный источник не меняется автоматически; повтор использует тот же источник.</p>
                <div className="cr-source-options">
                  {overview?.source_options.map((option) => (
                    <label key={option.id} className="cr-source-option">
                      <input type="radio" name="cr-source" checked={sourceChoice === option.id}
                        onChange={() => { setSourceChoice(option.id as 'original' | 'github'); setActionError('') }} />
                      <span>{option.label}</span>
                    </label>
                  ))}
                </div>
                {!sourceChoice && <p className="cr-warning" role="alert">Источник ещё не выбран — подтверждение недоступно.</p>}
              </fieldset>
            )}
            <div className="cr-preview-list">
              {[...selectedLectureIndexes].sort().map((lectureIndex) => {
                const lecture = overview?.lectures[lectureIndex]
                if (!lecture) return null
                const entries = selectedEntries.filter(({ item }) => item.lecture_index === lectureIndex)
                return (
                  <section key={lectureIndex} className="cr-preview-group" aria-label={`${lecture.lecture} ${lecture.title}`}>
                    <h4><b>{lecture.lecture}</b> {lecture.title}</h4>
                    <ul>
                      {entries.map(({ item, source }) => (
                        <li key={item.id}>
                          <div>
                            <b>{item.title}</b>
                            <small>{item.purpose}</small>
                          </div>
                          <div className="cr-preview-source">
                            <span>{source ? source.label : 'Выберите источник'}</span>
                            <small>Размер: {source ? (source.size_bytes !== null ? formatBytes(source.size_bytes) : 'неизвестен (уточняется при подготовке)') : '—'}</small>
                          </div>
                        </li>
                      ))}
                    </ul>
                  </section>
                )
              })}
            </div>
            <details className="cr-skipped">
              <summary>Что не войдёт в очередь ({skippedItems.length})</summary>
              {skippedItems.length === 0 ? <p className="cr-muted">В выбранных лекциях нет пропущенных неготовых материалов.</p> : (
                <ul>
                  {skippedItems.map((item) => (
                    <li key={item.id}>
                      <b>{item.lecture} · {item.title}</b>
                      <span><StatusBadge state={item.state} /> {item.state_reason || item.hint || ''}</span>
                    </li>
                  ))}
                </ul>
              )}
            </details>
            {actionError && <div className="cr-alert" role="alert"><CircleAlert size={16} /> {actionError}</div>}
            <div className="cr-preview-note" role="note">
              Очередь запустится только после нажатия кнопки подтверждения. Файлы обрабатываются последовательно, по одному;
              закрытие окна не останавливает и не дублирует очередь. Ничего не устанавливается в .venv-live и не запускается автоматически.
            </div>
            <div className="cr-actions">
              <button type="button" className="secondary" onClick={() => setView('browse')}>Назад</button>
              <button type="button" className="primary" disabled={!selectedEntries.length || missingSourceItems.length > 0 || queue.active}
                onClick={confirmQueue}>Подтвердить и подготовить ({selectedEntries.length})</button>
            </div>
          </div>
        )}

        {view === 'queue' && (
          <div className="cr-queue">
            <div className="cr-view-head">
              <h3>Подготовка материалов</h3>
              {!queue.active && queue.entries.length > 0 && <span className="cr-pill is-ready">Очередь завершена</span>}
            </div>
            {queue.entries.length === 0 ? <p className="cr-muted">Очередь пока не запускалась.</p> : (
              <>
                <div className="cr-queue-summary" role="status">
                  <div><b>Готово: {queue.done}</b> · ошибок: {queue.failed} · пропущено: {queue.skipped} · всего: {queue.total}</div>
                  <div className="cr-progress" aria-label="Прогресс очереди"><span style={{ width: `${progressPercent}%` }} /></div>
                  {queue.active && <div className="cr-current-line">
                    <LoaderCircle className="cr-spin" size={15} />
                    {queue.stopping ? 'Остановка после текущего файла…' :
                      queue.entries.find((entry) => entry.status === 'running' || entry.status === 'waiting')?.title || 'Подготовка…'}
                  </div>}
                </div>
                <div className="cr-queue-actions">
                  {queue.active && <button type="button" className="secondary" disabled={queue.stopping}
                    onClick={() => courseResourcesQueue.stopAfterCurrent()}>Остановить после текущего</button>}
                  {!queue.active && queue.failed > 0 && <button type="button" className="secondary"
                    onClick={() => courseResourcesQueue.retryFailed()}>Повторить неудачные ({queue.failed})</button>}
                  {!queue.active && <button type="button" className="secondary" onClick={newPreparation}>Новая подготовка</button>}
                </div>
                <p className="cr-queue-note">Закрытие окна не останавливает очередь и не отправляет запросы повторно. Обычное окно «Установить» и эта очередь используют общую защиту от одновременной подготовки; при занятом сервере очередь ждёт.</p>
                <ol className="cr-queue-list">
                  {queue.entries.map((entry: QueueEntry, position) => (
                    <li key={entry.id} className={`is-${entry.status}`}>
                      <div className="cr-queue-item-head">
                        <span className="cr-queue-num">{position + 1}.</span>
                        <b>{entry.lecture} · {entry.title}</b>
                        <span className={`cr-badge is-queue-${entry.status}`}>{QUEUE_LABEL[entry.status] ?? entry.status}</span>
                      </div>
                      <small>{entry.name} · {entry.sourceLabel} · {entry.sizeBytes !== null ? formatBytes(entry.sizeBytes) : 'размер уточняется'}</small>
                      {entry.message && <div className="cr-queue-message" role={entry.status === 'error' ? 'alert' : 'status'}>{entry.message}</div>}
                    </li>
                  ))}
                </ol>
              </>
            )}
            {actionError && <div className="cr-alert" role="alert"><CircleAlert size={16} /> {actionError}</div>}
            <div className="cr-actions">
              <button type="button" className="secondary" onClick={() => { setView('browse'); void loadOverview(false) }}>К каталогу</button>
              <button type="button" className="primary" onClick={close}>Закрыть</button>
            </div>
          </div>
        )}
      </div>

      <div className="cr-foot">
        <span>Без сети при просмотре · библиотеки .venv-live отдельно · данные и веса сохраняются отдельно</span>
        <button type="button" className="primary" onClick={close}>Закрыть</button>
      </div>
    </dialog>
    <ReadingIllustrationsDialog open={readingOpen} lecture={readingLecture}
      onClose={() => setReadingOpen(false)} onInstalled={() => {}} />
    </>,
    document.body,
  )
}
