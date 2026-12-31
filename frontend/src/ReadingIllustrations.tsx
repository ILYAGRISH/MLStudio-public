import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import { createPortal } from 'react-dom'
import { Check, FolderOpen, Images, RefreshCw, Upload, X } from 'lucide-react'
import './readingIllustrations.css'

type ReadingPackage = { lecture: string; bytes: number; images: number }
type ReadingInfo = {
  packages_count: number
  index_bindings: number
  index_bytes: number
  max_package_bytes: number
  packages: ReadingPackage[]
  archives_included: boolean
  network_downloads: boolean
}
type ReadingCheckLecture = {
  lecture: string
  bindings: number
  available: number
  verified: number
  local: number
  missing: number
  conflict: number
}
type ReadingCheck = {
  scope: string
  selected: string[]
  bindings_total: number
  unique_urls_total: number
  selected_unique_urls: number
  manifest_state: 'ok' | 'missing' | 'conflict'
  manifest_reason: string | null
  cache_state: 'ok' | 'missing' | 'conflict'
  cache_reason: string | null
  totals: {
    bindings: number
    available: number
    verified: number
    local: number
    missing: number
    conflict: number
  }
  lectures: ReadingCheckLecture[]
}
type ReadingPreview = {
  lectures: string[]
  bindings: number
  new_images: number
  reused_images: number
  new_bytes: number
  archive_bytes: number
  manifest_changed: boolean
  sources_state: 'updated' | 'unchanged'
}
type ReadingInstallResult = {
  lectures: string[]
  created_images: number
  reused_images: number
  written_bytes: number
  archive_bytes: number
  manifest_changed: boolean
  sources_state: 'updated' | 'unchanged'
}

const DEFAULT_LECTURE = (index: number) => `L${String(index + 1).padStart(2, '0')}`
const SERVER_RESTART = 'Сервер ML Studio ещё не обновлён. Перезапустите приложение и обновите страницу.'

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} Б`
  const units = ['КиБ', 'МиБ', 'ГиБ']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit += 1 }
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
  return `${value.toLocaleString('ru-RU', { maximumFractionDigits: digits })} ${units[unit]}`
}

function isPositiveInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function parseInfo(value: unknown): ReadingInfo | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (!isPositiveInt(v.packages_count) || !isPositiveInt(v.index_bindings) ||
      !isPositiveInt(v.index_bytes) || !isPositiveInt(v.max_package_bytes) ||
      typeof v.archives_included !== 'boolean' || typeof v.network_downloads !== 'boolean' ||
      !Array.isArray(v.packages)) return null
  const packages: ReadingPackage[] = []
  for (const item of v.packages) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return null
    const p = item as Record<string, unknown>
    if (typeof p.lecture !== 'string' || !isPositiveInt(p.bytes) || !isPositiveInt(p.images)) return null
    packages.push({ lecture: p.lecture, bytes: p.bytes, images: p.images })
  }
  if (!packages.length) return null
  return {
    packages_count: v.packages_count,
    index_bindings: v.index_bindings,
    index_bytes: v.index_bytes,
    max_package_bytes: v.max_package_bytes,
    packages,
    archives_included: v.archives_included,
    network_downloads: v.network_downloads,
  }
}

function parseCheckLecture(value: unknown): ReadingCheckLecture | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (typeof v.lecture !== 'string' || !isPositiveInt(v.bindings) || !isPositiveInt(v.available) ||
      !isPositiveInt(v.verified) || !isPositiveInt(v.local) || !isPositiveInt(v.missing) ||
      !isPositiveInt(v.conflict)) return null
  return {
    lecture: v.lecture,
    bindings: v.bindings,
    available: v.available,
    verified: v.verified,
    local: v.local,
    missing: v.missing,
    conflict: v.conflict,
  }
}

function parseCheck(value: unknown): ReadingCheck | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  const totals = v.totals
  if (!totals || typeof totals !== 'object' || Array.isArray(totals)) return null
  const t = totals as Record<string, unknown>
  const manifestStates = ['ok', 'missing', 'conflict']
  const cacheStates = ['ok', 'missing', 'conflict']
  if (typeof v.scope !== 'string' || !Array.isArray(v.selected) ||
      !v.selected.every((x) => typeof x === 'string') ||
      !isPositiveInt(v.bindings_total) || !isPositiveInt(v.unique_urls_total) ||
      !isPositiveInt(v.selected_unique_urls) ||
      typeof v.manifest_state !== 'string' || !manifestStates.includes(v.manifest_state) ||
      typeof v.cache_state !== 'string' || !cacheStates.includes(v.cache_state) ||
      !(v.manifest_reason === null || typeof v.manifest_reason === 'string') ||
      !(v.cache_reason === null || typeof v.cache_reason === 'string') ||
      !isPositiveInt(t.bindings) || !isPositiveInt(t.available) || !isPositiveInt(t.verified) ||
      !isPositiveInt(t.local) || !isPositiveInt(t.missing) || !isPositiveInt(t.conflict) ||
      !Array.isArray(v.lectures)) return null
  const lectures: ReadingCheckLecture[] = []
  for (const item of v.lectures) {
    const parsed = parseCheckLecture(item)
    if (!parsed) return null
    lectures.push(parsed)
  }
  return {
    scope: v.scope,
    selected: v.selected as string[],
    bindings_total: v.bindings_total,
    unique_urls_total: v.unique_urls_total,
    selected_unique_urls: v.selected_unique_urls,
    manifest_state: v.manifest_state as ReadingCheck['manifest_state'],
    manifest_reason: v.manifest_reason,
    cache_state: v.cache_state as ReadingCheck['cache_state'],
    cache_reason: v.cache_reason,
    totals: {
      bindings: t.bindings, available: t.available, verified: t.verified,
      local: t.local, missing: t.missing, conflict: t.conflict,
    },
    lectures,
  }
}

function parsePreview(value: unknown): ReadingPreview | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (!Array.isArray(v.lectures) || !v.lectures.every((x) => typeof x === 'string') ||
      !isPositiveInt(v.bindings) || !isPositiveInt(v.new_images) || !isPositiveInt(v.reused_images) ||
      !isPositiveInt(v.new_bytes) || !isPositiveInt(v.archive_bytes) ||
      typeof v.manifest_changed !== 'boolean' || !['updated', 'unchanged'].includes(v.sources_state as string)) return null
  return {
    lectures: v.lectures as string[],
    bindings: v.bindings,
    new_images: v.new_images,
    reused_images: v.reused_images,
    new_bytes: v.new_bytes,
    archive_bytes: v.archive_bytes,
    manifest_changed: v.manifest_changed,
    sources_state: v.sources_state as ReadingPreview['sources_state'],
  }
}

function parseInstall(value: unknown): ReadingInstallResult | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (!Array.isArray(v.lectures) || !v.lectures.every((x) => typeof x === 'string') ||
      !isPositiveInt(v.created_images) || !isPositiveInt(v.reused_images) ||
      !isPositiveInt(v.written_bytes) || !isPositiveInt(v.archive_bytes) ||
      typeof v.manifest_changed !== 'boolean' || !['updated', 'unchanged'].includes(v.sources_state as string)) return null
  return {
    lectures: v.lectures as string[],
    created_images: v.created_images,
    reused_images: v.reused_images,
    written_bytes: v.written_bytes,
    archive_bytes: v.archive_bytes,
    manifest_changed: v.manifest_changed,
    sources_state: v.sources_state as ReadingInstallResult['sources_state'],
  }
}

function missingEndpoint(status: number) {
  return status === 404 || status === 405
}

async function errorMessage(response: Response): Promise<string> {
  if (missingEndpoint(response.status)) return SERVER_RESTART
  try {
    const raw: unknown = await response.json()
    if (raw && typeof raw === 'object' && typeof (raw as { detail?: unknown }).detail === 'string') {
      return String((raw as { detail: string }).detail).slice(0, 600)
    }
  } catch { /* ignore */ }
  return 'Не удалось выполнить операцию с иллюстрациями.'
}

function parseXhrError(xhr: XMLHttpRequest): string {
  if (missingEndpoint(xhr.status)) return SERVER_RESTART
  try {
    const raw: unknown = JSON.parse(xhr.responseText)
    if (raw && typeof raw === 'object' && typeof (raw as { detail?: unknown }).detail === 'string') {
      return String((raw as { detail: string }).detail).slice(0, 600)
    }
  } catch { /* ignore */ }
  return 'Не удалось выполнить операцию с иллюстрациями.'
}

export function ReadingIllustrationsDialog({
  open,
  lecture,
  onClose,
  onInstalled,
}: {
  open: boolean
  lecture: number
  onClose: () => void
  onInstalled: () => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const xhrRef = useRef<XMLHttpRequest | null>(null)
  const titleId = 'reading-illustrations-title'
  const currentLecture = DEFAULT_LECTURE(lecture)
  const [info, setInfo] = useState<ReadingInfo | null>(null)
  const [infoError, setInfoError] = useState('')
  const [scope, setScope] = useState(currentLecture)
  const [checkLoading, setCheckLoading] = useState(false)
  const [checkError, setCheckError] = useState('')
  const [check, setCheck] = useState<ReadingCheck | null>(null)
  const [files, setFiles] = useState<File[]>([])
  const [preview, setPreview] = useState<ReadingPreview | null>(null)
  const [previewError, setPreviewError] = useState('')
  const [installed, setInstalled] = useState<ReadingInstallResult | null>(null)
  const [installError, setInstallError] = useState('')
  const [busy, setBusy] = useState<'preview' | 'install' | null>(null)
  const [progress, setProgress] = useState<{ loaded: number; total: number; percent: number } | null>(null)
  const [phase, setPhase] = useState('')

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    if (open) {
      if (!dialog.open) {
        try { dialog.showModal() } catch { onClose(); return }
      }
    } else if (dialog.open) {
      dialog.close()
    }
  }, [open, onClose])

  useEffect(() => () => { if (dialogRef.current?.open) dialogRef.current.close() }, [])

  const resetTransient = useCallback(() => {
    setPreview(null); setPreviewError(''); setInstalled(null); setInstallError('')
    setProgress(null); setPhase('')
  }, [])

  useEffect(() => {
    if (!open) {
      if (xhrRef.current) {
        try { xhrRef.current.abort() } catch { /* ignore */ }
        xhrRef.current = null
      }
      return
    }
    setScope(DEFAULT_LECTURE(lecture))
    setCheck(null); setCheckError('')
    setFiles([]); resetTransient()
    if (fileInputRef.current) fileInputRef.current.value = ''
    setInfoError(''); setInfo(null)
    let active = true
    fetch('/api/course/reading/info', { cache: 'no-store' })
      .then(async (response) => {
        if (!response.ok) throw new Error(await errorMessage(response))
        let raw: unknown
        try {
          raw = await response.json()
        } catch {
          throw new Error(SERVER_RESTART)
        }
        const parsed = parseInfo(raw)
        if (!parsed) throw new Error(SERVER_RESTART)
        if (active) setInfo(parsed)
      })
      .catch((e: unknown) => {
        if (!active) return
        const message = e instanceof Error && e.message && e.message !== 'Failed to fetch'
          ? e.message
          : 'Не удалось связаться с локальным сервером ML Studio.'
        setInfoError(message)
      })
    return () => { active = false }
  }, [open, lecture, resetTransient])

  const runCheck = async () => {
    if (checkLoading || busy) return
    setCheckLoading(true); setCheckError(''); setCheck(null)
    try {
      const response = await fetch('/api/course/reading/check', {
        method: 'POST', cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'X-MLStudio': 'live' },
        body: JSON.stringify({ lecture: scope }),
      })
      if (!response.ok) throw new Error(await errorMessage(response))
      const parsed = parseCheck(await response.json())
      if (!parsed) throw new Error('Сервер вернул неполный результат проверки.')
      setCheck(parsed)
    } catch (e) {
      setCheckError(e instanceof Error ? e.message : 'Не удалось проверить иллюстрации на диске.')
    } finally {
      setCheckLoading(false)
    }
  }

  const onFilesChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = Array.from(event.target.files ?? [])
    setFiles(selected)
    resetTransient()
  }

  const precheckFiles = (): string => {
    if (!files.length) return 'Выберите один или несколько ZIP-архивов.'
    if (files.length > 15) return 'Можно выбрать не более 15 ZIP-архивов.'
    if (info) {
      if (files.length > info.packages_count) return 'Выбрано больше ZIP-архивов, чем есть пакетов в индексе.'
      const total = files.reduce((sum, file) => sum + file.size, 0)
      if (files.some((file) => file.size <= 0 || file.size > info.max_package_bytes)) {
        return 'Один из выбранных ZIP-архивов пуст или превышает допустимый размер.'
      }
      if (total > info.index_bytes) return 'Суммарный размер выбранных ZIP-архивов превышает допустимый.'
    }
    return ''
  }

  const sendFiles = (kind: 'preview' | 'install') => {
    if (busy) return
    const problem = precheckFiles()
    if (problem) { setPreviewError(problem); return }
    resetTransient()
    setBusy(kind)
    setPhase(kind === 'preview' ? 'Передача ZIP-архивов локальному серверу ML Studio…' : 'Передача ZIP-архивов локальному серверу ML Studio для установки…')
    setProgress({ loaded: 0, total: files.reduce((sum, f) => sum + f.size, 0), percent: 0 })
    const xhr = new XMLHttpRequest()
    xhrRef.current = xhr
    xhr.open('POST', kind === 'preview' ? '/api/course/reading/preview' : '/api/course/reading/install')
    xhr.timeout = 200000
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.setRequestHeader('X-MLStudio', 'live')
    xhr.setRequestHeader('X-Reading-Sizes', JSON.stringify(files.map((file) => file.size)))
    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable || event.total <= 0) return
      const percent = Math.min(100, Math.round((event.loaded / event.total) * 100))
      setProgress({ loaded: event.loaded, total: event.total, percent })
      setPhase(`${kind === 'preview' ? 'Передача архивов локальному серверу' : 'Передача архивов для установки'}: ${percent}%`)
    }
    xhr.upload.onload = () => {
      setPhase(kind === 'preview' ? 'Проверка ZIP и подготовка предпросмотра…' : 'Установка проверенных иллюстраций…')
    }
    xhr.onload = () => {
      if (xhrRef.current === xhr) xhrRef.current = null
      setBusy(null)
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const raw: unknown = JSON.parse(xhr.responseText)
          if (kind === 'preview') {
            const parsed = parsePreview(raw)
            if (!parsed) throw new Error('Сервер вернул неполный предпросмотр.')
            setPreview(parsed)
          } else {
            const parsed = parseInstall(raw)
            if (!parsed) throw new Error('Сервер вернул неполный итог установки.')
            setInstalled(parsed)
            onInstalled()
          }
          setPhase('')
        } catch (e) {
          const message = e instanceof Error ? e.message : 'Не удалось разобрать ответ сервера.'
          if (kind === 'preview') setPreviewError(message)
          else setInstallError(message)
        }
      } else {
        const message = parseXhrError(xhr)
        if (kind === 'preview') setPreviewError(message)
        else setInstallError(message)
      }
    }
    xhr.onerror = () => {
      if (xhrRef.current === xhr) xhrRef.current = null
      setBusy(null)
      const message = 'Не удалось связаться с локальным сервером ML Studio.'
      if (kind === 'preview') setPreviewError(message)
      else setInstallError(message)
    }
    xhr.ontimeout = () => {
      if (xhrRef.current === xhr) xhrRef.current = null
      setBusy(null)
      const message = 'Превышено время ожидания операции с иллюстрациями.'
      if (kind === 'preview') setPreviewError(message)
      else setInstallError(message)
    }
    xhr.onabort = () => {
      if (xhrRef.current === xhr) xhrRef.current = null
      setBusy(null)
      setPhase('')
      setProgress(null)
      setPreviewError('Передача отменена. При необходимости проверьте иллюстрации на диске.')
    }
    xhr.send(new Blob(files, { type: 'application/octet-stream' }))
  }

  const cancelTransfer = () => {
    if (xhrRef.current) {
      try { xhrRef.current.abort() } catch { /* ignore */ }
    }
  }

  const close = () => {
    if (xhrRef.current) cancelTransfer()
    onClose()
  }

  const currentPackage = info?.packages.find((item) => item.lecture === currentLecture)
  const selectedLectures = preview?.lectures ?? installed?.lectures ?? []
  const checkTotals = check?.totals

  return createPortal(
    <dialog ref={dialogRef} className="reading-dialog" aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); close() }}
      onClose={() => { if (open) onClose() }}
      onClick={(event) => { if (event.target === event.currentTarget) close() }}
    >
      <div className="reading-head">
        <div>
          <h2 id={titleId}><Images size={19} aria-hidden="true" /> Иллюстрации офлайн</h2>
          <p>Наборы для чтения всех 15 лекций L01–L15</p>
        </div>
        <button type="button" className="icon reading-close" aria-label="Закрыть иллюстрации офлайн"
          title="Закрыть" disabled={!!busy} onClick={close}><X size={18} /></button>
      </div>
      <div className="reading-body">
        <p className="reading-purpose">
          <b>Только иллюстрации для чтения</b> — не датасеты, веса или ячейки; ноутбуки курса и оригиналы
          не изменяются. Пакеты <b>не входят в установку ML Studio</b> и не скачиваются из сети: можно
          выбрать только уже имеющиеся локальные ZIP специального формата ML Studio (не произвольный ZIP и не PDF).
        </p>
        {infoError && <div className="reading-alert" role="alert">{infoError}</div>}
        {info && (
          <div className="reading-summary">
            <span>В доверенном индексе: <b>{info.packages_count}</b> пакетов ·{' '}
              <b>{info.index_bindings}</b> привязок к иллюстрациям.</span>
            <span>Пакеты не скачиваются автоматически. Текущая лекция <b>{currentLecture}</b>
              {currentPackage ? ` — пакет ${formatBytes(currentPackage.bytes)}, ${currentPackage.images} иллюстраций.` : '.'}</span>
          </div>
        )}

        <section className="reading-section" aria-label="Проверка имеющихся иллюстраций">
          <h3>Проверить имеющиеся иллюстрации на диске</h3>
          <p className="reading-note">
            Проверка читает только локальные данные и не использует сеть: учитываются установленный пакет,
            кэш, локальные GIF, резерв и встроенный Momentum; показываются доступные, отсутствующие
            и конфликтующие иллюстрации.
          </p>
          <div className="reading-row">
            <label className="reading-select-label">Лекция
              <select value={scope} disabled={checkLoading || !!busy} onChange={(e) => { setScope(e.target.value); setCheck(null); setCheckError('') }}>
                <option value="all">Все 15 лекций (L01–L15)</option>
                {(info?.packages ?? []).map((item) => (
                  <option key={item.lecture} value={item.lecture}>
                    {item.lecture}{item.lecture === currentLecture ? ' — текущая' : ''}
                  </option>
                ))}
              </select>
            </label>
            <button type="button" className="secondary reading-check-button" disabled={checkLoading || !!busy || !info}
              onClick={runCheck}>
              {checkLoading ? 'Проверяем…' : 'Проверить на диске'}
            </button>
          </div>
          {checkError && <div className="reading-alert" role="alert">{checkError}</div>}
          {check && (
            <div className="reading-result" role="status">
              <div className="reading-result-head">
                <b>{check.scope === 'all' ? 'Все 15 лекций' : `Лекция ${check.scope}`}: проверка завершена</b>
                <span>В индексе всего: {check.bindings_total} привязок к {check.unique_urls_total} уникальному URL</span>
              </div>
              <p className="reading-check-totals">
                Доступно: <b>{checkTotals?.available}</b> (подтверждено пакетом: {checkTotals?.verified}; локальные
                источники без пакета: {checkTotals?.local}) · отсутствует: <b>{checkTotals?.missing}</b> ·
                конфликтов: <b>{checkTotals?.conflict}</b> · привязок в выборке: {checkTotals?.bindings}
                {check.scope === 'all' ? '' : ` · уникальных URL: ${check.selected_unique_urls}`}
              </p>
              {check.manifest_state === 'missing' && (
                <p className="reading-note reading-manifest-note">
                  Доверенный <code>sources.json</code> пакета ещё не установлен, но это не значит, что картинок
                  нет: учтены локальные источники на диске (резерв, GIF, Momentum, имеющийся кэш).
                </p>
              )}
              {check.manifest_state === 'conflict' && (
                <div className="reading-alert is-warning" role="alert">
                  <b>Метаданные пакета конфликтуют.</b> {check.manifest_reason || 'Файл sources.json не перезаписывается.'}
                  {' '}Локальные источники по возможности всё равно учтены.
                </div>
              )}
              {check.cache_state === 'conflict' && (
                <div className="reading-alert is-warning" role="alert">
                  <b>Папка кэша иллюстраций конфликтует.</b> {check.cache_reason || 'Небезопасный путь кэша.'}
                </div>
              )}
              <ul className="reading-lecture-list">
                {check.lectures.map((item) => (
                  <li key={item.lecture} className={item.conflict > 0 ? 'is-conflict' : item.available === item.bindings && item.bindings > 0 ? 'is-ready' : ''}>
                    <code>{item.lecture}</code>
                    <span>доступно {item.available} / {item.bindings}</span>
                    <small>пакет {item.verified} · локально {item.local} · нет {item.missing} · конфликт {item.conflict}</small>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        <section className="reading-section" aria-label="Установка из локальных ZIP">
          <h3>Установить из локальных ZIP</h3>
          <p className="reading-note">
            ZIP-архивы обрабатывает локальный сервер ML Studio на этом компьютере; они не отправляются
            в интернет и не сохраняются в storage. Выберите один или несколько уже имеющихся локальных ZIP
            специального формата ML Studio — пакет определяется по доверенному индексу, а не по имени файла.
          </p>
          <input ref={fileInputRef} className="reading-file-input" type="file" multiple
            accept=".zip,application/zip,application/x-zip-compressed"
            onChange={onFilesChange} />
          <div className="reading-row">
            <button type="button" className="secondary reading-choose" disabled={!!busy}
              onClick={() => fileInputRef.current?.click()}>
              <FolderOpen size={15} /> Выбрать ZIP-архивы…
            </button>
            <button type="button" className="secondary reading-preview-button"
              disabled={!!busy || !files.length} onClick={() => sendFiles('preview')}>
              <RefreshCw size={15} /> Проверить выбранные ZIP
            </button>
            {busy && (
              <button type="button" className="secondary reading-cancel-button" onClick={cancelTransfer}>
                Отмена
              </button>
            )}
          </div>
          {files.length > 0 && (
            <div className="reading-files" role="status">
              <b>Выбрано файлов: {files.length} · {formatBytes(files.reduce((sum, file) => sum + file.size, 0))}</b>
              <ul>
                {files.map((file, index) => (
                  <li key={`${file.name}-${index}`}><span>{file.name}</span><small>{formatBytes(file.size)}</small></li>
                ))}
              </ul>
            </div>
          )}
          {progress && busy && (
            <div className="reading-progress" role="status">
              <div className="reading-progress-label"><span>{phase || 'Передача архивов…'}</span><b>{progress.percent}%</b></div>
              <div className="reading-progress-bar"><span style={{ width: `${progress.percent}%` }} /></div>
              <small>{formatBytes(progress.loaded)} из {formatBytes(progress.total)}</small>
            </div>
          )}
          {!progress && busy && <p className="reading-progress-label" role="status">{phase || 'Выполняется проверка…'}</p>}
          {previewError && <div className="reading-alert" role="alert">{previewError}</div>}
          {installError && <div className="reading-alert" role="alert">{installError}</div>}
          {preview && !installed && (
            <div className="reading-result reading-preview" role="status">
              <div className="reading-result-head">
                <b>Предпросмотр до установки</b>
                <span>Ничего не записано до нажатия «Установить»</span>
              </div>
              <ul className="reading-preview-list">
                <li><span>Определённые лекции:</span><b>{preview.lectures.join(', ')}</b></li>
                <li><span>Привязок в выбранных пакетах:</span><b>{preview.bindings}</b></li>
                <li><span>Будет добавлено изображений:</span><b>{preview.new_images} ({formatBytes(preview.new_bytes)})</b></li>
                <li><span>Уже на месте:</span><b>{preview.reused_images}</b></li>
                <li><span>sources.json:</span><b>{preview.manifest_changed ? 'будет обновлён' : 'без изменений'}</b></li>
                <li><span>Размер выбранных архивов:</span><b>{formatBytes(preview.archive_bytes)}</b></li>
              </ul>
              <p className="reading-note">
                Для установки нажмите «Установить». Существующие пользовательские файлы не перезаписываются.
              </p>
              <button type="button" className="primary reading-install-button" disabled={!!busy}
                onClick={() => sendFiles('install')}>
                <Check size={16} /> Установить
              </button>
            </div>
          )}
          {installed && (
            <div className="reading-result reading-installed" role="status">
              <div className="reading-result-head">
                <b>Установка завершена</b>
                <span>{installed.lectures.join(', ')}</span>
              </div>
              <ul className="reading-preview-list">
                <li><span>Добавлено изображений:</span><b>{installed.created_images} ({formatBytes(installed.written_bytes)})</b></li>
                <li><span>Уже было на месте:</span><b>{installed.reused_images}</b></li>
                <li><span>sources.json:</span><b>{installed.manifest_changed ? 'обновлён' : 'без изменений'}</b></li>
              </ul>
              <p className="reading-note">
                Иллюстрации обновлены в чтении; правки, ядро и текущая глава сохраняются. Архивы не сохранены
                в storage, временные файлы удалены. Можно выбрать следующие ZIP или повторить проверку.
              </p>
              <button type="button" className="secondary reading-close-done" onClick={close}>Закрыть</button>
            </div>
          )}
        </section>
      </div>
      <div className="reading-foot">
        <span>Без сети · без изменения ноутбуков, датасетов и весов</span>
        <button type="button" className="primary" disabled={!!busy} onClick={close}>Закрыть</button>
      </div>
    </dialog>,
    document.body,
  )
}
