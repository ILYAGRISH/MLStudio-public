import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  Database,
  ExternalLink,
  FileText,
  Film,
  HardDriveDownload,
  Images,
  LayoutGrid,
  LoaderCircle,
  PackageOpen,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  X,
} from 'lucide-react'
import { api } from './api'
import './materials.css'

export type MaterialKind = 'notebook' | 'pdf' | 'image' | 'dataset'

export type Material = {
  kind: MaterialKind
  title: string
  local: boolean
  format: string
  note: string
  adapted: boolean
  locations: { lecture: number | null; chapter: number | null; href: string }[]
  links: { label: string; href: string }[]
  files?: { name: string; sha256: string; present: boolean }[]
}

type Lesson = { title: string; chapters: { title: string }[] }

type KindFilter = 'all' | MaterialKind
type Availability = 'all' | 'local' | 'missing'

type Filters = {
  query: string
  kind: KindFilter
  lecture: string
  availability: Availability
  animations: boolean
  adapted: boolean
  page: number
}

const PAGE_SIZE = 24
const STORAGE_KEY = 'ml-studio.materials.filters.v1'
const DEFAULT_FILTERS: Filters = {
  query: '',
  kind: 'all',
  lecture: 'all',
  availability: 'all',
  animations: false,
  adapted: false,
  page: 1,
}
const KINDS: MaterialKind[] = ['notebook', 'pdf', 'image', 'dataset']
const ANIMATION_FORMAT = /^(gif|apng|mp4|webm)$/i
const KIND_NAMES: Record<MaterialKind, string> = {
  notebook: 'Ноутбук',
  pdf: 'PDF',
  image: 'Изображение',
  dataset: 'Датасет',
}

const lectureCode = (index: number) => `L${String(index + 1).padStart(2, '0')}`

const isKnownLecture = (value: unknown, lessonCount: number): value is number =>
  typeof value === 'number' && Number.isInteger(value) && value >= 0 && value < lessonCount

const isAnimation = (material: Material) => {
  if (material.kind !== 'image') return false
  const format = (material.format ?? '').trim()
  return ANIMATION_FORMAT.test(format) || /анимац/i.test(format)
}

const normalizeSearch = (value: string) => value.toLowerCase().replace(/ё/g, 'е')

function safeDecode(value: string) {
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}

function safeLocationHref(href: unknown): string | undefined {
  if (typeof href !== 'string') return undefined
  const value = href.trim()
  if (!value) return undefined
  if (value.startsWith('#course/') || value.startsWith('#lab/') || value.startsWith('#practice/')) return value
  if (/^\/api\/course\/\d+\/pdf(?:[?#].*)?$/.test(value)) return value
  return undefined
}

function safeExternalHref(href: unknown): string | undefined {
  if (typeof href !== 'string') return undefined
  const value = href.trim()
  if (!/^https?:\/\//i.test(value)) return undefined
  try {
    const url = new URL(value)
    return url.protocol === 'http:' || url.protocol === 'https:' ? value : undefined
  } catch {
    return undefined
  }
}

function errorText(error: unknown) {
  const message = error instanceof Error ? error.message.trim() : ''
  if (!message) return 'Не удалось выполнить запрос. Попробуйте ещё раз.'
  if (/failed to fetch|networkerror|load failed/i.test(message)) {
    return 'Не удалось связаться с сервером. Проверьте подключение и повторите сканирование.'
  }
  return message
}

function readFilters(lessonCount: number): Filters {
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return { ...DEFAULT_FILTERS }
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return { ...DEFAULT_FILTERS }
    const saved = parsed as Record<string, unknown>
    const kind: KindFilter =
      saved.kind === 'notebook' || saved.kind === 'pdf' || saved.kind === 'image' || saved.kind === 'dataset'
        ? saved.kind
        : 'all'
    const availability: Availability =
      saved.availability === 'local' || saved.availability === 'missing' ? saved.availability : 'all'
    let lecture = 'all'
    if (saved.lecture === 'none') lecture = 'none'
    else if (
      typeof saved.lecture === 'string' &&
      /^\d+$/.test(saved.lecture) &&
      (lessonCount <= 0 || Number(saved.lecture) < lessonCount)
    ) {
      lecture = saved.lecture
    }
    return {
      query: typeof saved.query === 'string' ? saved.query : '',
      kind,
      lecture,
      availability,
      animations: saved.animations === true,
      adapted: saved.adapted === true,
      page: typeof saved.page === 'number' && Number.isInteger(saved.page) && saved.page > 0 ? saved.page : 1,
    }
  } catch {
    return { ...DEFAULT_FILTERS }
  }
}

function storeFilters(filters: Filters) {
  try {
    window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(filters))
  } catch {
    // Filters are a convenience: private mode and storage limits must not break the page.
  }
}

function searchText(material: Material, lessons: Lesson[]) {
  const parts: string[] = [
    material.title ?? '',
    material.format ?? '',
    material.note ?? '',
    material.kind ?? '',
    KIND_NAMES[material.kind] ?? '',
  ]
  if (material.adapted) parts.push('адаптация')

  for (const link of material.links ?? []) {
    if (!link) continue
    parts.push(link.label ?? '', link.href ?? '', safeDecode(link.href ?? ''))
  }

  for (const location of material.locations ?? []) {
    if (!location) continue
    parts.push(location.href ?? '', safeDecode(location.href ?? ''))
    const lecture = location.lecture
    if (isKnownLecture(lecture, lessons.length)) {
      const lesson = lessons[lecture]
      parts.push(lectureCode(lecture), lesson.title ?? '')
      if (
        typeof location.chapter === 'number' &&
        Number.isInteger(location.chapter) &&
        location.chapter >= 0
      ) {
        parts.push(`глава ${location.chapter + 1}`, lesson.chapters?.[location.chapter]?.title ?? '')
      }
    } else if (typeof lecture === 'number' && Number.isInteger(lecture) && lecture >= 0) {
      parts.push(lectureCode(lecture))
    }
  }

  for (const file of material.files ?? []) {
    if (file) parts.push(file.name ?? '')
  }

  return normalizeSearch(parts.filter(Boolean).join('\n'))
}

function locationLabel(location: Material['locations'][number], lessons: Lesson[]) {
  const { lecture, chapter } = location
  if (!isKnownLecture(lecture, lessons.length)) {
    if (typeof lecture === 'number' && Number.isInteger(lecture) && lecture >= 0) {
      return `Лекция ${lecture + 1}`
    }
    return 'Вне лекций'
  }
  const lesson = lessons[lecture]
  const base = `${lectureCode(lecture)} · ${lesson.title}`
  if (typeof chapter === 'number' && Number.isInteger(chapter) && chapter >= 0) {
    const title = lesson.chapters?.[chapter]?.title
    return title ? `${base} · глава ${chapter + 1}. ${title}` : `${base} · глава ${chapter + 1}`
  }
  return base
}

function primaryLocation(
  locations: Material['locations'],
  selectedLecture: number | null,
): Material['locations'][number] | undefined {
  const usable = locations.filter((location) => safeLocationHref(location.href) !== undefined)
  if (selectedLecture !== null) return usable.find((location) => location.lecture === selectedLecture)
  return usable[0]
}

function primaryActionLabel(href: string) {
  if (href.startsWith('#course/')) {
    return /^#course\/\d+\/\d+\/\d+/.test(href) ? 'Открыть в галерее' : 'Открыть в читалке'
  }
  if (/^\/api\/course\/\d+\/pdf/.test(href)) return 'Открыть PDF'
  if (href.startsWith('#lab/')) return 'Открыть в лаборатории'
  if (href.startsWith('#practice/')) return 'Открыть в практикуме'
  return 'Открыть'
}

function paginationTokens(current: number, total: number): (number | 'gap')[] {
  if (total <= 7) return Array.from({ length: total }, (_, index) => index + 1)
  const start = Math.max(1, Math.min(current - 2, total - 4))
  const tokens: (number | 'gap')[] = []
  if (start > 1) tokens.push(1)
  if (start > 2) tokens.push('gap')
  for (let page = start; page < start + 5; page += 1) tokens.push(page)
  if (start + 4 < total - 1) tokens.push('gap')
  if (start + 4 < total) tokens.push(total)
  return tokens
}

function KindIcon({ kind, size = 17 }: { kind: KindFilter; size?: number }) {
  if (kind === 'notebook') return <BookOpen size={size} aria-hidden="true" />
  if (kind === 'pdf') return <FileText size={size} aria-hidden="true" />
  if (kind === 'image') return <Images size={size} aria-hidden="true" />
  if (kind === 'dataset') return <Database size={size} aria-hidden="true" />
  return <LayoutGrid size={size} aria-hidden="true" />
}

function MaterialItem({
  material,
  lessons,
  selectedLecture,
}: {
  material: Material
  lessons: Lesson[]
  selectedLecture: number | null
}) {
  const locations = material.locations ?? []
  const links = material.links ?? []
  const files = material.files ?? []

  const lectureIndexes = [
    ...new Set(locations.map((location) => location.lecture).filter((lecture): lecture is number => isKnownLecture(lecture, lessons.length))),
  ].sort((a, b) => a - b)
  const shownLecture =
    selectedLecture !== null && lectureIndexes.includes(selectedLecture) ? selectedLecture : lectureIndexes[0]
  const otherLectures = lectureIndexes.length - (shownLecture !== undefined ? 1 : 0)

  const title = material.title?.trim() || 'Без названия'
  const format = material.format?.trim() || 'Формат не указан'
  const note = material.note?.trim() ?? ''

  const primary = primaryLocation(locations, selectedLecture)
  const href = primary ? safeLocationHref(primary.href) : undefined
  const presentFiles = files.filter((file) => file.present).length
  const detailsHint = [
    `источники: ${links.length}`,
    `места: ${locations.length}`,
    ...(material.kind === 'dataset' ? [`файлы: ${files.length}`] : []),
  ].join(' · ')

  return (
    <li className="materials-item">
      <div className="materials-item-main">
        <span className={`materials-kind materials-kind-${material.kind}`} aria-hidden="true">
          <KindIcon kind={material.kind} size={19} />
        </span>

        <div className="materials-item-body">
          <div className="materials-title-row">
            <h3 className="materials-title">{title}</h3>
            <span className="materials-tag materials-tag-format">{format}</span>
            {material.adapted && (
              <span className="materials-tag materials-tag-adapted">
                <Sparkles size={12} aria-hidden="true" />
                Адаптация
              </span>
            )}
            <span
              className={`materials-status ${material.local ? 'is-local' : 'is-missing'}`}
              title={material.local ? 'Есть локальная копия' : 'Локальная копия не найдена'}
            >
              <i aria-hidden="true" />
              {material.local ? 'Офлайн' : 'Нет копии'}
            </span>
          </div>

          <div className="materials-item-meta">
            {shownLecture !== undefined ? (
              <span
                className="materials-lecture"
                title={lectureIndexes.map((index) => `${lectureCode(index)} · ${lessons[index]?.title ?? ''}`).join('\n')}
              >
                <BookOpen size={14} aria-hidden="true" />
                <span>
                  {lectureCode(shownLecture)}
                  {lessons[shownLecture]?.title ? ` · ${lessons[shownLecture].title}` : ''}
                  {otherLectures > 0 && (
                    <span className="materials-lecture-more"> · ещё {otherLectures}</span>
                  )}
                </span>
              </span>
            ) : (
              <span className="materials-lecture materials-lecture-none">Вне лекций</span>
            )}
            {note && (
              <span className="materials-item-note" title={note}>
                {note}
              </span>
            )}
          </div>
        </div>

        <div className="materials-item-cta">
          {primary && href ? (
            <a
              className="primary materials-open"
              href={href}
              title={`Перейти: ${locationLabel(primary, lessons)} — ${href}`}
            >
              {primaryActionLabel(href)}
              <ArrowRight size={16} aria-hidden="true" />
            </a>
          ) : (
            <span
              className="materials-no-link"
              title={
                selectedLecture !== null
                  ? 'Для выбранной лекции нет доступного перехода'
                  : 'Нет доступного перехода по адресам материала'
              }
            >
              <CircleAlert size={15} aria-hidden="true" />
              Переход недоступен
            </span>
          )}
        </div>
      </div>

      <div className="materials-item-more">
        <details className="materials-details">
          <summary>
            <span className="materials-details-toggle">
              <ChevronRight className="materials-chevron" size={15} aria-hidden="true" />
              Подробности
            </span>
            <span className="materials-details-hint">{detailsHint}</span>
          </summary>

          <div className="materials-details-body">
            {note && (
              <p className="materials-full-note">
                <b>Описание:</b>
                {note}
              </p>
            )}

            <div className="materials-detail-grid">
              <section className="materials-detail-block">
                <h4>Источники</h4>
                {links.length > 0 ? (
                  <ul className="materials-source-list">
                    {links.map((link, index) => {
                      const external = safeExternalHref(link.href)
                      const label = link.label?.trim() || 'Источник'
                      const sourceLabel = (
                        <span className="materials-source-label">
                          {label}
                          {external && <ExternalLink size={13} aria-hidden="true" />}
                        </span>
                      )
                      return (
                        <li key={`${link.href}-${index}`}>
                          {external ? (
                            <a
                              className="materials-source materials-source-link"
                              href={external}
                              target="_blank"
                              rel="noopener noreferrer"
                              title={`Открыть источник: ${external}`}
                            >
                              {sourceLabel}
                              <span className="materials-url materials-url-link">{link.href}</span>
                            </a>
                          ) : (
                            <div className="materials-source">
                              {sourceLabel}
                              <code className="materials-url materials-url-code">{link.href || '—'}</code>
                            </div>
                          )}
                        </li>
                      )
                    })}
                  </ul>
                ) : (
                  <p className="materials-detail-empty">Внешние источники не указаны.</p>
                )}
              </section>

              <section className="materials-detail-block">
                <h4>Места использования</h4>
                {locations.length > 0 ? (
                  <ul className="materials-place-list">
                    {locations.map((location, index) => {
                      const localHref = safeLocationHref(location.href)
                      const label = locationLabel(location, lessons)
                      const raw = location.href?.trim()
                      return (
                        <li key={`${location.lecture}-${location.chapter}-${location.href}-${index}`}>
                          {localHref ? (
                            <a
                              className="materials-place materials-place-link"
                              href={localHref}
                              title={`Перейти: ${label} — ${localHref}`}
                            >
                              <span className="materials-place-label">{label}</span>
                              <span className="materials-url materials-url-link">{location.href}</span>
                            </a>
                          ) : (
                            <div className="materials-place">
                              <span className="materials-place-label">{label}</span>
                              <code className="materials-url materials-url-code">
                                {raw || 'ссылка не указана'}
                              </code>
                            </div>
                          )}
                        </li>
                      )
                    })}
                  </ul>
                ) : (
                  <p className="materials-detail-empty">Места использования не указаны.</p>
                )}
              </section>

              {material.kind === 'dataset' && (
                <section className="materials-detail-block materials-files-block">
                  <div className="materials-block-head">
                    <h4>Файлы датасета</h4>
                    {files.length > 0 && (
                      <small>
                        {presentFiles} из {files.length} в наличии
                      </small>
                    )}
                  </div>
                  {files.length > 0 ? (
                    <ul className="materials-file-list">
                      {files.map((file, index) => (
                        <li key={`${file.name}-${index}`}>
                          <div className="materials-file-head">
                            <FileText size={14} aria-hidden="true" />
                            <code className="materials-file-name">{file.name || 'Без имени'}</code>
                            <span
                              className={`materials-file-state ${file.present ? 'is-present' : 'is-absent'}`}
                            >
                              {file.present ? 'В наличии' : 'Нет файла'}
                            </span>
                          </div>
                          <div className="materials-checksum">
                            <span>SHA-256 из манифеста</span>
                            <code>{file.sha256?.trim() || '—'}</code>
                          </div>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="materials-detail-empty">Файлы не указаны в манифесте.</p>
                  )}
                </section>
              )}
            </div>
          </div>
        </details>
      </div>
    </li>
  )
}

export default function Materials({ lessons }: { lessons: Lesson[] }) {
  const [filters, setFilters] = useState<Filters>(() => readFilters(lessons.length))
  const [items, setItems] = useState<Material[] | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const requestId = useRef(0)
  const mounted = useRef(true)
  const resultsRef = useRef<HTMLDivElement>(null)

  async function load() {
    const id = ++requestId.current
    setLoading(true)
    setError('')
    try {
      const data = await api<Material[]>('materials')
      if (id !== requestId.current || !mounted.current) return
      setItems(Array.isArray(data) ? data : [])
    } catch (reason) {
      if (id !== requestId.current || !mounted.current) return
      setError(errorText(reason))
    } finally {
      if (id === requestId.current && mounted.current) setLoading(false)
    }
  }

  useEffect(() => {
    mounted.current = true
    void load()
    return () => {
      mounted.current = false
    }
    // The list is loaded once on mount and refreshed only by the explicit rescan button.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    storeFilters(filters)
  }, [filters])

  const catalog = useMemo(() => items ?? [], [items])
  const stats = useMemo(() => {
    const byKind: Record<MaterialKind, number> = { notebook: 0, pdf: 0, image: 0, dataset: 0 }
    let local = 0
    let animations = 0
    let adapted = 0
    for (const material of catalog) {
      if (
        material.kind === 'notebook' ||
        material.kind === 'pdf' ||
        material.kind === 'image' ||
        material.kind === 'dataset'
      ) {
        byKind[material.kind] += 1
      }
      if (material.local) local += 1
      if (isAnimation(material)) animations += 1
      if (material.adapted) adapted += 1
    }
    return { byKind, local, animations, adapted, missing: catalog.length - local }
  }, [catalog])

  const indexed = useMemo(
    () => catalog.map((material, original) => ({ material, original, text: searchText(material, lessons) })),
    [catalog, lessons],
  )

  const selectedLecture = /^\d+$/.test(filters.lecture) ? Number(filters.lecture) : null

  const matched = useMemo(() => {
    const tokens = normalizeSearch(filters.query).split(/\s+/).filter(Boolean)
    return indexed.filter(({ material, text }) => {
      if (filters.kind !== 'all' && material.kind !== filters.kind) return false
      if (filters.availability === 'local' && !material.local) return false
      if (filters.availability === 'missing' && material.local) return false
      if (filters.animations && !isAnimation(material)) return false
      if (filters.adapted && !material.adapted) return false

      const locations = material.locations ?? []
      if (filters.lecture === 'none') {
        if (locations.some((location) => isKnownLecture(location.lecture, lessons.length))) return false
      } else if (selectedLecture !== null) {
        if (!locations.some((location) => location.lecture === selectedLecture)) return false
      }

      if (tokens.length > 0 && !tokens.every((token) => text.includes(token))) return false
      return true
    })
  }, [
    indexed,
    filters.kind,
    filters.availability,
    filters.animations,
    filters.adapted,
    filters.lecture,
    filters.query,
    selectedLecture,
    lessons.length,
  ])

  const totalPages = Math.max(1, Math.ceil(matched.length / PAGE_SIZE))
  const currentPage = items === null ? Math.max(1, filters.page) : Math.min(Math.max(1, filters.page), totalPages)
  const pageStart = (currentPage - 1) * PAGE_SIZE
  const visible = matched.slice(pageStart, pageStart + PAGE_SIZE)
  const hasActiveFilters =
    filters.query.trim() !== '' ||
    filters.kind !== 'all' ||
    filters.lecture !== 'all' ||
    filters.availability !== 'all' ||
    filters.animations ||
    filters.adapted ||
    filters.page > 1

  useEffect(() => {
    if (!lessons.length) return
    setFilters((current) => {
      if (current.lecture === 'all' || current.lecture === 'none') return current
      const index = Number(current.lecture)
      if (Number.isInteger(index) && index >= 0 && index < lessons.length) return current
      return { ...current, lecture: 'all', page: 1 }
    })
  }, [lessons.length])

  useEffect(() => {
    if (items !== null && filters.page > totalPages) {
      setFilters((current) => (current.page > totalPages ? { ...current, page: totalPages } : current))
    }
  }, [items, filters.page, totalPages])

  function change(patch: Partial<Filters>) {
    setFilters((current) => ({ ...current, ...patch, page: patch.page ?? 1 }))
  }

  function clearFilters() {
    setFilters({ ...DEFAULT_FILTERS })
  }

  function toggleQuick(which: 'animations' | 'adapted') {
    setFilters((current) => {
      const enabled = !current[which]
      const next: Filters = { ...current, [which]: enabled, page: 1 }
      if (enabled && current.kind !== 'all' && current.kind !== 'image') {
        next.kind = which === 'animations' ? 'image' : 'all'
      }
      return next
    })
  }

  function goPage(next: number) {
    const target = Math.min(Math.max(1, next), totalPages)
    if (target === currentPage) return
    setFilters((current) => ({ ...current, page: target }))
    if (resultsRef.current && typeof resultsRef.current.scrollIntoView === 'function') {
      resultsRef.current.scrollIntoView({ block: 'start' })
    }
  }

  const kindOptions: { value: KindFilter; label: string; count: number }[] = [
    { value: 'all', label: 'Все', count: catalog.length },
    { value: 'notebook', label: 'Ноутбуки', count: stats.byKind.notebook },
    { value: 'pdf', label: 'PDF', count: stats.byKind.pdf },
    { value: 'image', label: 'Изображения', count: stats.byKind.image },
    { value: 'dataset', label: 'Датасеты', count: stats.byKind.dataset },
  ]

  const lectureTitle =
    filters.lecture === 'all'
      ? 'Все лекции'
      : filters.lecture === 'none'
        ? 'Вне лекций'
        : `${lectureCode(Number(filters.lecture))} · ${lessons[Number(filters.lecture)]?.title ?? ''}`

  const localPercent = catalog.length > 0 ? Math.round((stats.local / catalog.length) * 100) : 0
  const pageTokens = paginationTokens(currentPage, totalPages)

  return (
    <div className="materials-page" aria-busy={loading}>
      <div className="headline materials-headline">
        <div className="materials-heading">
          <a className="link materials-back" href="#course">
            <ArrowLeft size={15} aria-hidden="true" />
            Все лекции
          </a>
          <h1>
            Каталог материалов
            {items !== null && items.length > 0 && (
              <span className="badge">Всего: {items.length}</span>
            )}
          </h1>
        </div>
        <div className="materials-head-actions">
          <button
            type="button"
            className="secondary materials-rescan"
            onClick={() => void load()}
            disabled={loading}
            title="Повторное сканирование: GET /api/materials"
          >
            {loading ? (
              <LoaderCircle className="materials-spin" size={17} aria-hidden="true" />
            ) : (
              <RefreshCw size={16} aria-hidden="true" />
            )}
            {loading ? (items === null ? 'Загружаем…' : 'Сканируем…') : 'Пересканировать'}
          </button>
        </div>
      </div>

      {items === null ? (
        error && !loading ? (
          <div className="panel materials-state is-error" role="alert">
            <span className="materials-state-icon">
              <CircleAlert size={24} aria-hidden="true" />
            </span>
            <h2>Не удалось загрузить материалы</h2>
            <p>{error}</p>
            <div className="materials-state-actions">
              <button type="button" className="primary materials-state-btn" onClick={() => void load()}>
                <RefreshCw size={16} aria-hidden="true" />
                Попробовать снова
              </button>
            </div>
          </div>
        ) : (
          <div className="panel materials-state" role="status" aria-live="polite">
            <span className="materials-state-icon">
              <LoaderCircle className="materials-spin" size={24} aria-hidden="true" />
            </span>
            <h2>Загружаем материалы…</h2>
            <p>Сканируем ноутбуки, PDF, иллюстрации и датасеты курса.</p>
          </div>
        )
      ) : (
        <>
          {error && (
            <div className="message error materials-alert" role="alert">
              Не удалось обновить список: {error}
            </div>
          )}

          {catalog.length === 0 ? (
            <div className="panel materials-state materials-empty">
              <span className="materials-state-icon">
                <PackageOpen size={25} aria-hidden="true" />
              </span>
              <h2>Материалов пока нет</h2>
              <p>Список пуст. Попробуйте просканировать материалы ещё раз — результаты появятся здесь.</p>
              <div className="materials-state-actions">
                <button
                  type="button"
                  className="secondary materials-state-btn"
                  onClick={() => void load()}
                  disabled={loading}
                >
                  {loading ? (
                    <LoaderCircle className="materials-spin" size={16} aria-hidden="true" />
                  ) : (
                    <RefreshCw size={16} aria-hidden="true" />
                  )}
                  Попробовать снова
                </button>
              </div>
            </div>
          ) : (
            <>
              <section className="panel materials-summary" aria-label="Наличие материалов офлайн">
                <div className="materials-summary-main">
                  <span className="materials-summary-icon" aria-hidden="true">
                    <HardDriveDownload size={22} />
                  </span>
                  <div className="materials-summary-copy">
                    <small>Доступно офлайн</small>
                    <strong>
                      {stats.local} <span>из {catalog.length}</span>
                    </strong>
                  </div>
                  <div
                    className="materials-progress"
                    role="progressbar"
                    aria-label="Доля материалов, доступных офлайн"
                    aria-valuemin={0}
                    aria-valuemax={catalog.length}
                    aria-valuenow={stats.local}
                    title={`${localPercent}% материалов доступны офлайн`}
                  >
                    <i style={{ width: `${localPercent}%` }} />
                  </div>
                </div>
                <div className="materials-summary-stats">
                  <div>
                    <small>Нет копии</small>
                    <b>{stats.missing}</b>
                  </div>
                  <div>
                    <small>Анимации</small>
                    <b>{stats.animations}</b>
                  </div>
                  <div>
                    <small>Адаптации</small>
                    <b>{stats.adapted}</b>
                  </div>
                </div>
              </section>

              <section className="panel materials-filters" aria-label="Фильтры материалов">
                <div className="materials-filter-grid">
                  <div className="materials-search">
                    <Search size={17} aria-hidden="true" />
                    <input
                      type="search"
                      value={filters.query}
                      onChange={(event) => change({ query: event.target.value })}
                      onKeyDown={(event) => {
                        if (event.key === 'Escape' && filters.query) {
                          event.preventDefault()
                          change({ query: '' })
                        }
                      }}
                      placeholder="Название, формат, URL или глава…"
                      aria-label="Поиск по материалам"
                      autoComplete="off"
                      spellCheck={false}
                    />
                    {filters.query && (
                      <button
                        type="button"
                        className="materials-search-clear"
                        aria-label="Очистить поиск"
                        title="Очистить поиск"
                        onClick={() => change({ query: '' })}
                      >
                        <X size={15} aria-hidden="true" />
                      </button>
                    )}
                  </div>

                  <label className="materials-select">
                    <BookOpen size={16} aria-hidden="true" />
                    <select
                      aria-label="Фильтр по лекции"
                      value={filters.lecture}
                      onChange={(event) => change({ lecture: event.target.value })}
                      title={lectureTitle}
                    >
                      <option value="all">Все лекции</option>
                      {lessons.map((lesson, index) => (
                        <option key={index} value={String(index)}>
                          {lectureCode(index)} · {lesson.title}
                        </option>
                      ))}
                      <option value="none">Вне лекций</option>
                    </select>
                    <ChevronDown size={15} aria-hidden="true" />
                  </label>

                  <label className="materials-select">
                    <HardDriveDownload size={16} aria-hidden="true" />
                    <select
                      aria-label="Фильтр по доступности"
                      value={filters.availability}
                      onChange={(event) => change({ availability: event.target.value as Availability })}
                      title="Фильтр по доступности"
                    >
                      <option value="all">Любая доступность</option>
                      <option value="local">Офлайн</option>
                      <option value="missing">Нет копии</option>
                    </select>
                    <ChevronDown size={15} aria-hidden="true" />
                  </label>

                  <button
                    type="button"
                    className="secondary materials-clear"
                    onClick={clearFilters}
                    disabled={!hasActiveFilters}
                  >
                    <RotateCcw size={15} aria-hidden="true" />
                    Очистить фильтры
                  </button>
                </div>

                <div className="materials-filter-row">
                  <div className="materials-chips" role="group" aria-label="Тип материала">
                    {kindOptions.map((option) => (
                      <button
                        key={option.value}
                        type="button"
                        className={`materials-chip${filters.kind === option.value ? ' is-active' : ''}`}
                        aria-pressed={filters.kind === option.value}
                        onClick={() => change({ kind: option.value })}
                      >
                        <KindIcon kind={option.value} size={15} />
                        {option.label}
                        <span className="materials-chip-count">{option.count}</span>
                      </button>
                    ))}
                  </div>

                  <div className="materials-quick" role="group" aria-label="Быстрые фильтры">
                    <button
                      type="button"
                      className={`materials-chip materials-chip-quick${filters.animations ? ' is-active' : ''}`}
                      aria-pressed={filters.animations}
                      onClick={() => toggleQuick('animations')}
                      title="Показать анимации (GIF)"
                    >
                      <Film size={15} aria-hidden="true" />
                      Анимации
                      <span className="materials-chip-count">{stats.animations}</span>
                    </button>
                    <button
                      type="button"
                      className={`materials-chip materials-chip-quick${filters.adapted ? ' is-active' : ''}`}
                      aria-pressed={filters.adapted}
                      onClick={() => toggleQuick('adapted')}
                      title="Показать адаптированные материалы"
                    >
                      <Sparkles size={15} aria-hidden="true" />
                      Адаптации
                      <span className="materials-chip-count">{stats.adapted}</span>
                    </button>
                  </div>
                </div>
              </section>

              <div className="materials-results" ref={resultsRef}>
                {matched.length === 0 ? (
                  <div className="panel materials-state materials-empty">
                    <span className="materials-state-icon">
                      <Search size={23} aria-hidden="true" />
                    </span>
                    <h2>Ничего не найдено</h2>
                    <p>Попробуйте изменить запрос или сбросить фильтры.</p>
                    <div className="materials-state-actions">
                      <button
                        type="button"
                        className="secondary materials-state-btn"
                        onClick={clearFilters}
                      >
                        <RotateCcw size={15} aria-hidden="true" />
                        Очистить фильтры
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="materials-results-bar">
                      <small aria-live="polite">
                        Найдено: {matched.length} из {catalog.length} · показаны {pageStart + 1}–
                        {Math.min(pageStart + PAGE_SIZE, matched.length)}
                      </small>
                      {totalPages > 1 && (
                        <small>
                          Страница {currentPage} из {totalPages}
                        </small>
                      )}
                    </div>

                    <ul className="panel materials-list" aria-label="Список материалов">
                      {visible.map(({ material, original }) => (
                        <MaterialItem
                          key={`${material.kind}-${material.title}-${original}`}
                          material={material}
                          lessons={lessons}
                          selectedLecture={selectedLecture}
                        />
                      ))}
                    </ul>

                    {totalPages > 1 && (
                      <div className="materials-pagination" role="navigation" aria-label="Страницы материалов">
                        <button
                          type="button"
                          className="secondary materials-page-arrow"
                          onClick={() => goPage(currentPage - 1)}
                          disabled={currentPage <= 1}
                          aria-label="Предыдущая страница"
                        >
                          <ChevronLeft size={16} aria-hidden="true" />
                          <span>Назад</span>
                        </button>
                        <div className="materials-page-numbers">
                          {pageTokens.map((token, index) =>
                            token === 'gap' ? (
                              <span key={`gap-${index}`} className="materials-page-gap" aria-hidden="true">
                                …
                              </span>
                            ) : (
                              <button
                                key={token}
                                type="button"
                                className={`materials-page-num${token === currentPage ? ' is-current' : ''}`}
                                aria-label={`Страница ${token}`}
                                aria-current={token === currentPage ? 'page' : undefined}
                                onClick={() => goPage(token)}
                              >
                                {token}
                              </button>
                            ),
                          )}
                        </div>
                        <button
                          type="button"
                          className="secondary materials-page-arrow"
                          onClick={() => goPage(currentPage + 1)}
                          disabled={currentPage >= totalPages}
                          aria-label="Следующая страница"
                        >
                          <span>Вперёд</span>
                          <ChevronRight size={16} aria-hidden="true" />
                        </button>
                      </div>
                    )}
                  </>
                )}
              </div>
            </>
          )}
        </>
      )}
    </div>
  )
}
