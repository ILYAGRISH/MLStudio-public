import { useCallback, useEffect, useRef, useState } from 'react'
import type { LectureInstall } from './useLectureInstall'

export const CIFAR10_LECTURE_INDICES = [5, 6, 7, 9, 12] as const
export const CIFAR10_LECTURES = ['L06', 'L07', 'L08', 'L10', 'L13'] as const

export function usesCifar10Python(index: number) {
  return (CIFAR10_LECTURE_INDICES as readonly number[]).includes(index)
}

type Cifar10CacheState = 'ready' | 'missing' | 'unverified' | 'conflict'
type Cifar10LectureState = 'installed' | 'partial' | 'missing' | 'conflict'

type Cifar10LectureStatus = {
  lecture: string
  index: number
  state: Cifar10LectureState
  files_present: number
  files_total: number
  bytes_present: number
  bytes_needed: number
  dir: string
  reason: string | null
  current: boolean
}

export type Cifar10Status = {
  index: number
  lecture: string
  supported_lectures: string[]
  archive: {
    name: string
    bytes: number
    sha256: string
    member_count: number
    per_lecture_bytes: number
    all_lectures_bytes: number
    official_url: string
    official_page: string
    report_url: string
    citation: string
  }
  cache: {
    state: Cifar10CacheState
    rel_archive: string
    bytes: number
    reason: string | null
  }
  lectures: Cifar10LectureStatus[]
}

const CACHE_STATES: readonly Cifar10CacheState[] = ['ready', 'missing', 'unverified', 'conflict']
const LECTURE_STATES: readonly Cifar10LectureState[] = ['installed', 'partial', 'missing', 'conflict']

function isSafeInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function isStringOrNull(value: unknown): value is string | null {
  return value === null || typeof value === 'string'
}

export function parseCifar10Status(value: unknown): Cifar10Status | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  const archive = v.archive
  const cache = v.cache
  if (!isSafeInt(v.index) || typeof v.lecture !== 'string' || !archive || typeof archive !== 'object' || Array.isArray(archive)) return null
  if (!cache || typeof cache !== 'object' || Array.isArray(cache)) return null
  const a = archive as Record<string, unknown>
  const c = cache as Record<string, unknown>
  if (
    !Array.isArray(v.supported_lectures) || !v.supported_lectures.every((item) => typeof item === 'string') ||
    typeof a.name !== 'string' || !a.name || !isSafeInt(a.bytes) || a.bytes <= 0 ||
    typeof a.sha256 !== 'string' || !/^[0-9a-fA-F]{64}$/.test(a.sha256) ||
    !isSafeInt(a.member_count) || a.member_count !== 7 ||
    !isSafeInt(a.per_lecture_bytes) || !isSafeInt(a.all_lectures_bytes) ||
    typeof a.official_url !== 'string' || !a.official_url.startsWith('https://') ||
    typeof a.official_page !== 'string' || !a.official_page.startsWith('https://') ||
    typeof a.report_url !== 'string' || !a.report_url.startsWith('https://') ||
    typeof a.citation !== 'string' || !a.citation ||
    typeof c.state !== 'string' || !CACHE_STATES.includes(c.state as Cifar10CacheState) ||
    typeof c.rel_archive !== 'string' || !isSafeInt(c.bytes) || c.bytes !== a.bytes ||
    !isStringOrNull(c.reason) || !Array.isArray(v.lectures)
  ) return null
  const lectures: Cifar10LectureStatus[] = []
  for (const raw of v.lectures) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
    const item = raw as Record<string, unknown>
    if (
      typeof item.lecture !== 'string' || !CIFAR10_LECTURES.includes(item.lecture as typeof CIFAR10_LECTURES[number]) ||
      !isSafeInt(item.index) ||
      typeof item.state !== 'string' || !LECTURE_STATES.includes(item.state as Cifar10LectureState) ||
      !isSafeInt(item.files_present) || !isSafeInt(item.files_total) || item.files_total !== 7 ||
      !isSafeInt(item.bytes_present) || !isSafeInt(item.bytes_needed) ||
      typeof item.dir !== 'string' || !isStringOrNull(item.reason) ||
      typeof item.current !== 'boolean'
    ) return null
    lectures.push({
      lecture: item.lecture,
      index: item.index,
      state: item.state as Cifar10LectureState,
      files_present: item.files_present,
      files_total: item.files_total,
      bytes_present: item.bytes_present,
      bytes_needed: item.bytes_needed,
      dir: item.dir,
      reason: item.reason,
      current: item.current,
    })
  }
  if (lectures.length !== CIFAR10_LECTURES.length) return null
  return {
    index: v.index,
    lecture: v.lecture,
    supported_lectures: v.supported_lectures as string[],
    archive: {
      name: a.name,
      bytes: a.bytes,
      sha256: a.sha256.toLowerCase(),
      member_count: a.member_count,
      per_lecture_bytes: a.per_lecture_bytes,
      all_lectures_bytes: a.all_lectures_bytes,
      official_url: a.official_url,
      official_page: a.official_page,
      report_url: a.report_url,
      citation: a.citation,
    },
    cache: {
      state: c.state as Cifar10CacheState,
      rel_archive: c.rel_archive,
      bytes: c.bytes,
      reason: c.reason,
    },
    lectures,
  }
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} Б`
  const units = ['КиБ', 'МиБ', 'ГиБ']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
  return `${value.toLocaleString('ru-RU', { maximumFractionDigits: digits })} ${units[unit]}`
}

function lectureStateLabel(item: Cifar10LectureStatus) {
  if (item.state === 'installed') return `Готово · ${item.files_present}/${item.files_total} файлов`
  if (item.state === 'partial') return `Частично · ${item.files_present}/${item.files_total} файлов`
  if (item.state === 'conflict') return 'Конфликт файлов'
  return 'Не установлено · 0/7 файлов'
}

export function Cifar10PythonPanel({
  index,
  install,
}: {
  index: number
  install: LectureInstall
}) {
  const [status, setStatus] = useState<Cifar10Status | null>(null)
  const [loading, setLoading] = useState(false)
  const [statusError, setStatusError] = useState('')
  const [localRefresh, setLocalRefresh] = useState(0)
  const [scope, setScope] = useState<'current' | 'all'>('current')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [fileNotice, setFileNotice] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)
  const wasBusy = useRef(false)
  const loadSeq = useRef(0)

  const loadStatus = useCallback(async () => {
    if (!usesCifar10Python(index)) return
    const seq = ++loadSeq.current
    setLoading(true)
    setStatusError('')
    try {
      const response = await fetch(`/api/live/${index}/cifar10-python`, { cache: 'no-store' })
      if (!response.ok) throw new Error(response.status === 404
        ? 'CIFAR-10 Python не используется в этой лекции.'
        : 'Не удалось получить состояние CIFAR-10 Python.')
      const raw: unknown = await response.json()
      const parsed = parseCifar10Status(raw)
      if (!parsed) throw new Error('Сервер вернул неполное состояние CIFAR-10 Python.')
      if (seq === loadSeq.current) setStatus(parsed)
    } catch (error) {
      if (seq === loadSeq.current) {
        setStatus(null)
        setStatusError(error instanceof Error ? error.message : 'Не удалось получить состояние CIFAR-10 Python.')
      }
    } finally {
      if (seq === loadSeq.current) setLoading(false)
    }
  }, [index])

  useEffect(() => {
    setScope('current')
    setSelectedFile(null)
    setFileNotice('')
  }, [index])

  useEffect(() => {
    void loadStatus()
    return () => { loadSeq.current += 1 }
  }, [loadStatus, install.refreshKey, localRefresh])

  useEffect(() => {
    if (install.busy) {
      wasBusy.current = true
      return
    }
    if (wasBusy.current) {
      wasBusy.current = false
      setLocalRefresh((value) => value + 1)
    }
  }, [install.busy])

  if (!usesCifar10Python(index)) return null
  if (statusError) {
    return <section className="cifar10-python" aria-label="CIFAR-10 Python для torchvision">
      <div className="cifar10-head">
        <b>CIFAR-10 Python для torchvision</b>
        <span className="cifar10-badge is-conflict">Недоступно</span>
      </div>
      <div className="cifar10-alert" role="alert">{statusError}</div>
      <button type="button" className="secondary cifar10-refresh" disabled={loading}
        onClick={() => setLocalRefresh((value) => value + 1)}>Проверить состояние CIFAR-10</button>
    </section>
  }
  if (!status) {
    return <section className="cifar10-python" aria-label="CIFAR-10 Python для torchvision">
      <div className="cifar10-head">
        <b>CIFAR-10 Python для torchvision</b>
        <span className="cifar10-badge">Проверка…</span>
      </div>
      <p className="cifar10-note">Читаем состояние файлов без загрузки и без хеширования больших файлов…</p>
    </section>
  }

  const busy = install.busy
  const activeAction = install.action
  const disabled = busy || !install.available
  const selectedLectures = scope === 'all' ? CIFAR10_LECTURES : [status.lecture as typeof CIFAR10_LECTURES[number]]
  const selectedNeededBytes = status.lectures
    .filter((item) => selectedLectures.includes(item.lecture as typeof CIFAR10_LECTURES[number]))
    .reduce((total, item) => total + item.bytes_needed, 0)
  const allNeededBytes = status.lectures.reduce((total, item) => total + item.bytes_needed, 0)
  const cache = status.cache
  const downloadAction = `cifar10:download:${scope}`
  const reuseAction = `cifar10:reuse:${scope}`
  const uploadAction = `cifar10:upload:${scope}`
  const sizeMismatch = selectedFile !== null && selectedFile.size !== status.archive.bytes
  const uploadRunning = busy && activeAction === uploadAction
  const downloadRunning = busy && activeAction === downloadAction
  const reuseRunning = busy && activeAction === reuseAction

  const pickLocal = () => { fileInputRef.current?.click() }
  const onFileChange = (file: File | null) => {
    setSelectedFile(file)
    if (!file) {
      setFileNotice('')
      return
    }
    if (file.size !== status.archive.bytes) {
      setFileNotice(
        `Размер выбранного файла (${formatBytes(file.size)}) не совпадает с ожидаемым ` +
        `(${formatBytes(status.archive.bytes)}, ${status.archive.bytes} байт). Передача не начнётся.`
      )
    } else {
      setFileNotice(`Выбран файл: ${file.name}. Проверьте и передайте его в ML Studio.`)
    }
  }
  const startUpload = () => {
    if (!selectedFile || sizeMismatch || disabled) return
    install.upload(scope, selectedFile)
  }

  return <section className="cifar10-python" aria-label="CIFAR-10 Python для torchvision">
    <div className="cifar10-head">
      <b>CIFAR-10 Python для torchvision · {status.lecture} (L06/L07/L08/L10/L13)</b>
      <span className={`cifar10-badge ${status.lectures.find((item) => item.current)?.state === 'installed' ? 'is-ready' : cache.state === 'conflict' ? 'is-conflict' : 'is-missing'}`}>
        {lectureStateLabel(status.lectures.find((item) => item.current) ?? status.lectures[0])}
      </span>
    </div>
    <p className="cifar10-note">
      Один официальный архив <code>{status.archive.name}</code> для <code>torchvision.datasets.CIFAR10</code> на пять лекций.
      Это <b>не</b> <code>cifar-10-binary.tar.gz</code> для собственного обучения L05/L06. Архив и семь файлов проверяются
      по размеру и SHA-256 до использования; распаковка безопасна, без pickle и запуска кода.
    </p>
    <p className="cifar10-links">
      Источник: <a href={status.archive.official_page} target="_blank" rel="noopener noreferrer">University of Toronto, CIFAR-10</a>
      {' · '}отчёт: <a href={status.archive.report_url} target="_blank" rel="noopener noreferrer">Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images</a>.
    </p>
    <div className="cifar10-size" role="status">
      <span><b>Сеть:</b> {cache.state === 'ready' ? 'не требуется — проверенная копия уже есть' : `${formatBytes(status.archive.bytes)} (${status.archive.bytes.toLocaleString('ru-RU')} байт, один архив)`}</span>
      <span><b>Диск:</b> одна лекция ~{formatBytes(status.archive.per_lecture_bytes)}, все пять ~{formatBytes(status.archive.all_lectures_bytes)}; копия архива ~{formatBytes(status.archive.bytes)} (хранится один раз).</span>
      <span><b>Выбрано сейчас:</b> {selectedLectures.join(', ')}; потребуется файлов ~{formatBytes(selectedNeededBytes)}</span>
    </div>
    <div className="cifar10-scope" role="radiogroup" aria-label="Для каких лекций подготовить CIFAR-10 Python">
      <label className="cifar10-radio">
        <input type="radio" name={`cifar10-scope-${index}`} checked={scope === 'current'} disabled={busy}
          onChange={() => setScope('current')}/>
        <span>Текущая лекция {status.lecture} (по умолчанию)</span>
      </label>
      <label className="cifar10-radio">
        <input type="radio" name={`cifar10-scope-${index}`} checked={scope === 'all'} disabled={busy}
          onChange={() => setScope('all')}/>
        <span>Все пять лекций: L06, L07, L08, L10, L13</span>
      </label>
    </div>
    <ul className="cifar10-lectures" aria-label="Состояние файлов CIFAR-10 Python по лекциям">
      {status.lectures.map((item) => <li key={item.lecture} className={`is-${item.state}`}>
        <code>{item.lecture}</code>
        <span>{lectureStateLabel(item)}</span>
        {item.reason && <small>{item.reason}</small>}
      </li>)}
    </ul>
    {cache.state === 'conflict' && <div className="cifar10-alert" role="alert">
      <b>Локальная копия CIFAR-10 конфликтует или повреждена.</b> {cache.reason || 'Файлы не перезаписываются.'}
    </div>}
    {cache.state === 'unverified' && <div className="cifar10-alert is-warning" role="status">
      В ML Studio найден локальный архив CIFAR-10 без подтверждающих сведений. Его можно явно проверить без сети; перезапись не выполняется.
    </div>}
    {cache.state === 'ready' && <p className="cifar10-cache-state is-ready" role="status">
      Проверенная локальная копия уже есть в <code>{cache.rel_archive}</code>; повторная загрузка не требуется.
    </p>}
    <div className="cifar10-actions">
      {cache.state === 'missing' && (
        <button type="button" className="secondary cifar10-download" disabled={disabled}
          onClick={() => install.start(downloadAction)}>
          {downloadRunning ? 'Скачивание и проверка…' : `Скачать с официального сайта (${scope === 'all' ? 'все пять' : status.lecture})`}
        </button>
      )}
      {(cache.state === 'ready' || cache.state === 'unverified') && (
        <button type="button" className="secondary cifar10-reuse" disabled={disabled}
          onClick={() => install.start(reuseAction)}>
          {reuseRunning ? 'Проверка без сети…' : cache.state === 'ready' ? `Использовать проверенную копию ML Studio (${scope === 'all' ? 'все пять' : status.lecture})` : `Проверить и использовать локальную копию (${scope === 'all' ? 'все пять' : status.lecture})`}
        </button>
      )}
      <button type="button" className="secondary cifar10-refresh" disabled={loading || busy}
        onClick={() => setLocalRefresh((value) => value + 1)}>Проверить состояние CIFAR-10</button>
    </div>
    {cache.state === 'missing' && <p className="cifar10-hint">
      Официальная ссылка: <code>{status.archive.official_url}</code> (HTTPS University of Toronto, без зеркал и автосмены;
      допустим только официальный HTTPS-редирект). Можно также выбрать уже скачанный файл с диска.
    </p>}
    <div className="cifar10-local">
      <div className="cifar10-local-head">
        <b>Локальный архив с диска (без сети)</b>
        <span>Файл выбирается через браузер; серверный путь вводить не нужно. Передача идёт только локальному серверу ML Studio на этом компьютере, не третьим лицам.</span>
      </div>
      <input ref={fileInputRef} className="cifar10-file-input" type="file"
        accept=".gz,.tgz,application/gzip,application/x-gzip"
        onChange={(event) => onFileChange(event.target.files?.[0] ?? null)}/>
      <div className="cifar10-local-actions">
        <button type="button" className="secondary cifar10-choose" disabled={busy}
          onClick={pickLocal}>Выбрать локальный архив…</button>
        <button type="button" className="secondary cifar10-upload" disabled={disabled || !selectedFile || sizeMismatch}
          onClick={startUpload}>
          {uploadRunning ? 'Передача в ML Studio…' : `Передать в ML Studio и подготовить (${scope === 'all' ? 'все пять' : status.lecture})`}
        </button>
      </div>
      {fileNotice && <p className={`cifar10-file-note${sizeMismatch ? ' is-error' : ''}`} role={sizeMismatch ? 'alert' : 'status'}>{fileNotice}</p>}
      {selectedFile && sizeMismatch && <button type="button" className="secondary cifar10-clear-file"
        disabled={busy} onClick={() => { setSelectedFile(null); setFileNotice(''); if (fileInputRef.current) fileInputRef.current.value = '' }}>
        Очистить выбор
      </button>}
    </div>
    {busy && (activeAction?.startsWith('cifar10:') ?? false) && <p className="cifar10-progress" role="status">
      <span className="live-spinner" aria-hidden="true"/> {install.message || 'Подготовка CIFAR-10 Python…'}
    </p>}
  </section>
}
