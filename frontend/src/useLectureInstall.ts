import { useEffect, useRef, useState } from 'react'

export type L06WeightsInfo = {
  reserve_available: boolean
  reserve_ready: boolean
  reserve_accuracy: number | null
  trained_file: string | null
  trained_accuracy: number | null
  dataset_ready: boolean
}
export type LectureSetupInfo = {
  packages: string[]
  files: string[]
  assets?: string[]
  l06?: L06WeightsInfo
}
export type GitHubMaterialStatus = 'missing' | 'verified' | 'conflict'
export type GitHubMaterial = {
  name: string
  bytes: number
  sha256: string
  source: 'EPC-MSU/EduNet-content'
  status: GitHubMaterialStatus
  action: string
}
export type LectureMaterials = {
  github: GitHubMaterial[]
  release: null
}

type Job = { id: string; index: number; action: string; state: 'running' | 'done' | 'error'; message: string }
type SetupResponse = { installed: boolean; setup: LectureSetupInfo; job: Job | null }
type UiState = { available: boolean; busy: boolean; message: string; error: boolean; action: string | null }
type Method = 'GET' | 'POST'
type FetchResult =
  | { type: 'ok'; data: SetupResponse }
  | { type: 'unsupported' }
  | { type: 'busy'; method: Method }
  | { type: 'error'; method: Method; status: number }
  | { type: 'network'; method: Method }
  | { type: 'aborted' }

const POLL_MS = 1000
const INITIAL: UiState = { available: false, busy: false, message: '', error: false, action: null }
const MSG = {
  unavailable: 'Сервер старой версии не поддерживает подготовку. Перезапустите приложение: stop.bat, затем start.bat; ручные команды доступны.',
  getNetwork: 'Не удалось получить состояние подготовки. Проверьте подключение и повторите попытку.',
  postNetwork: 'Не удалось запустить подготовку. Проверьте подключение и повторите попытку.',
  getError: 'Не удалось получить состояние подготовки. Повторите попытку.',
  postError: 'Не удалось запустить подготовку. Повторите попытку.',
  busy: 'Другая задача уже выполняется. Дождитесь её завершения и повторите.',
  running: 'Подготовка выполняется…',
}
const isStrings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === 'string')
const text = (value: string, fallback: string) => {
  const clean = value.replace(/\x1b\[[0-9;]*m/g, '').trim()
  return clean ? clean.slice(0, 500) : fallback
}

function parseL06Info(value: unknown): L06WeightsInfo | undefined | null {
  if (value === undefined || value === null) return undefined
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  const bool = (item: unknown): item is boolean => typeof item === 'boolean'
  const acc = (item: unknown): item is number | null =>
    item === null || (typeof item === 'number' && Number.isFinite(item) && item >= 0 && item <= 1)
  if (
    !bool(v.reserve_available) || !bool(v.reserve_ready) || !acc(v.reserve_accuracy) ||
    !(v.trained_file === null || typeof v.trained_file === 'string') ||
    !acc(v.trained_accuracy) || !bool(v.dataset_ready)
  ) return null
  return {
    reserve_available: v.reserve_available,
    reserve_ready: v.reserve_ready,
    reserve_accuracy: v.reserve_accuracy,
    trained_file: v.trained_file,
    trained_accuracy: v.trained_accuracy,
    dataset_ready: v.dataset_ready,
  }
}

const GITHUB_SOURCE = 'EPC-MSU/EduNet-content' as const
const GITHUB_MIRRORS: Record<number, readonly string[]> = {
  4: ['universal_approximation.mp4'],
  // L09 encoder/decoder weights are intentionally absent: the old GitHub
  // versions do not fit example №386. Only original edunet/asset remains.
  10: ['cat.png'],
  14: ['checkpoint.pth'],
}
const MATERIAL_STATUSES: readonly GitHubMaterialStatus[] = ['missing', 'verified', 'conflict']

function parseMaterials(index: number, value: unknown): LectureMaterials | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (!Object.prototype.hasOwnProperty.call(v, 'release') || v.release !== null || !Array.isArray(v.github)) return null
  const allowed = GITHUB_MIRRORS[index] ?? []
  const seen = new Set<string>()
  const github: GitHubMaterial[] = []
  for (const item of v.github) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return null
    const m = item as Record<string, unknown>
    if (typeof m.name !== 'string' || !m.name || !allowed.includes(m.name) || seen.has(m.name)) return null
    if (typeof m.bytes !== 'number' || !Number.isSafeInteger(m.bytes) || m.bytes <= 0) return null
    if (typeof m.sha256 !== 'string' || !/^[0-9a-fA-F]{64}$/.test(m.sha256)) return null
    if (m.source !== GITHUB_SOURCE) return null
    if (typeof m.status !== 'string' || !MATERIAL_STATUSES.includes(m.status as GitHubMaterialStatus)) return null
    if (m.action !== `github:${m.name}`) return null
    seen.add(m.name)
    github.push({
      name: m.name,
      bytes: m.bytes,
      sha256: m.sha256.toLowerCase(),
      source: GITHUB_SOURCE,
      status: m.status as GitHubMaterialStatus,
      action: m.action,
    })
  }
  return { github, release: null }
}

function parseSetup(value: unknown): SetupResponse | null {
  if (!value || typeof value !== 'object') return null
  const v = value as Record<string, any>
  const s = v.setup
  const j = v.job
  if (typeof v.installed !== 'boolean' || !s || !isStrings(s.packages) || !isStrings(s.files) ||
      (s.assets !== undefined && !isStrings(s.assets))) return null
  const l06 = parseL06Info(s.l06)
  if (l06 === null) return null
  if (j !== null && (!j || typeof j !== 'object' || typeof j.id !== 'string' || !j.id ||
      !Number.isInteger(j.index) || typeof j.action !== 'string' || typeof j.message !== 'string' ||
      !['running', 'done', 'error'].includes(j.state))) return null
  return {
    installed: v.installed,
    setup: {
      packages: [...s.packages],
      files: [...s.files],
      ...(s.assets ? { assets: [...s.assets] } : {}),
      ...(l06 ? { l06 } : {}),
    },
    job: j ? { id: j.id, index: j.index, action: j.action, state: j.state, message: j.message } : null,
  }
}

async function requestSetup(index: number, method: Method, signal: AbortSignal, action?: string): Promise<FetchResult> {
  let response: Response
  try {
    response = await fetch(`/api/live/${index}/setup`, {
      method, cache: 'no-store', signal,
      ...(method === 'POST'
        ? { headers: { 'Content-Type': 'application/json', 'X-MLStudio': 'live' }, body: JSON.stringify({ action }) }
        : {}),
    })
  } catch {
    return signal.aborted ? { type: 'aborted' } : { type: 'network', method }
  }
  if ([404, 405, 501].includes(response.status)) return { type: 'unsupported' }
  if (response.status === 409) return { type: 'busy', method }
  if (!response.ok) return { type: 'error', method, status: response.status }
  if ((response.headers.get('content-type') ?? '').toLowerCase().includes('text/html')) return { type: 'unsupported' }
  let raw: unknown
  try {
    raw = await response.json()
  } catch {
    return { type: 'unsupported' }
  }
  const data = parseSetup(raw)
  return data ? { type: 'ok', data } : { type: 'unsupported' }
}

async function requestMaterials(index: number, signal: AbortSignal): Promise<LectureMaterials | null> {
  let response: Response
  try {
    response = await fetch(`/api/live/${index}/materials`, { method: 'GET', cache: 'no-store', signal })
  } catch {
    return null
  }
  if (!response.ok) return null
  if ((response.headers.get('content-type') ?? '').toLowerCase().includes('text/html')) return null
  let raw: unknown
  try {
    raw = await response.json()
  } catch {
    return null
  }
  return parseMaterials(index, raw)
}

function otherLectureMessage(jobIndex: number) {
  const label = Number.isInteger(jobIndex) && jobIndex >= 0 && jobIndex < 15
    ? ` (L${String(jobIndex + 1).padStart(2, '0')})` : ''
  return `Подготовка выполняется в другой лекции${label}…`
}
function postError(status: number) {
  if (status === 400) return 'Это действие подготовки недоступно.'
  if (status === 503) return 'Подготовка сейчас недоступна. Повторите попытку позже.'
  return MSG.postError
}

export function useLectureInstall(
  index: number,
  open: boolean,
  onUpdate: (installed: boolean, setup: LectureSetupInfo) => void,
) {
  const [state, setState] = useState<UiState>(INITIAL)
  const [materials, setMaterials] = useState<LectureMaterials | null>(null)
  const [refreshKey, setRefreshKey] = useState(0)
  const onUpdateRef = useRef(onUpdate)
  onUpdateRef.current = onUpdate
  const rt = useRef({
    index, open, session: 0, request: 0, materialRequest: 0, posting: false, busy: false, blocked: false,
    timer: null as ReturnType<typeof setTimeout> | null,
    abort: null as AbortController | null,
    xhr: null as XMLHttpRequest | null,
    tracked: null as { id: string; index: number } | null,
    lastIndex: index,
  }).current
  rt.index = index
  rt.open = open

  function setUi(patch: Partial<UiState>) {
    if (patch.busy !== undefined) rt.busy = patch.busy
    setState((prev) => ({ ...prev, ...patch }))
  }
  function clearTimer() {
    if (rt.timer !== null) {
      clearTimeout(rt.timer)
      rt.timer = null
    }
  }
  function active(session: number, request: number) {
    return rt.session === session && rt.request === request && rt.open
  }
  function schedulePoll(session: number, target: number) {
    clearTimer()
    if (rt.session !== session || rt.index !== target || !rt.open) return
    rt.timer = setTimeout(() => {
      rt.timer = null
      void loadStatus(session, target)
    }, POLL_MS)
  }

  function applyResult(
    target: number,
    session: number,
    result: FetchResult,
    opts: { post?: boolean; action?: string; afterBusy?: string } = {},
  ) {
    if (rt.session !== session || rt.index !== target || !rt.open || result.type === 'aborted') return
    if (result.type === 'unsupported') {
      clearTimer()
      rt.posting = false
      rt.blocked = true
      rt.tracked = null
      setUi({ available: false, busy: false, error: true, action: null, message: MSG.unavailable })
      return
    }
    if (result.type !== 'ok') {
      clearTimer()
      rt.posting = false
      if (result.type === 'busy' && opts.post) {
        setUi({ busy: false, error: true, action: null, message: MSG.busy })
        void loadStatus(session, target, MSG.busy)
        return
      }
      const message = result.type === 'network'
        ? (result.method === 'POST' ? MSG.postNetwork : MSG.getNetwork)
        : result.type === 'error'
          ? (result.method === 'POST' ? postError(result.status) : MSG.getError)
          : MSG.busy
      setUi({ busy: false, error: true, action: null, message })
      return
    }
    rt.posting = false
    rt.blocked = false
    const { data } = result
    onUpdateRef.current(data.installed, data.setup)
    const job = data.job
    if (job?.state === 'running') {
      if (rt.tracked?.id !== job.id) rt.tracked = { id: job.id, index: job.index }
      const own = job.index === target
      setUi({
        available: true, busy: true, error: false,
        action: own ? job.action || opts.action || null : null,
        message: own ? text(job.message, MSG.running) : otherLectureMessage(job.index),
      })
      schedulePoll(session, target)
      return
    }
    const tracked = rt.tracked
    const show = Boolean(job && job.index === target &&
      ((tracked && tracked.id === job.id && tracked.index === job.index) || opts.post))
    rt.tracked = null
    if (show && job) {
      const ok = job.state === 'done'
      setUi({
        available: true, busy: false, action: null, error: !ok,
        message: text(job.message, ok ? 'Подготовка завершена.' : 'Не удалось выполнить подготовку.'),
      })
      if (ok) void loadMaterials(session, target)
    } else if (opts.afterBusy) {
      setUi({ available: true, busy: false, action: null, error: true, message: opts.afterBusy })
    } else {
      setUi({ available: true, busy: false, action: null, error: false, message: '' })
    }
  }

  async function loadStatus(session: number, target: number, afterBusy?: string) {
    if (rt.session !== session || rt.index !== target || !rt.open || !rt.abort) return
    clearTimer()
    const request = ++rt.request
    const result = await requestSetup(target, 'GET', rt.abort.signal)
    if (!active(session, request)) return
    applyResult(target, session, result, { afterBusy })
  }

  async function loadMaterials(session: number, target: number) {
    if (rt.session !== session || rt.index !== target || !rt.open || !rt.abort) return
    const request = ++rt.materialRequest
    const result = await requestMaterials(target, rt.abort.signal)
    if (request !== rt.materialRequest || rt.session !== session || rt.index !== target || !rt.open) return
    setMaterials(result)
  }

  useEffect(() => {
    if (rt.lastIndex !== index) {
      rt.lastIndex = index
      rt.tracked = null
    }
    const session = ++rt.session
    const previous = rt.abort
    clearTimer()
    rt.request += 1
    rt.posting = false
    rt.busy = false
    rt.blocked = false
    previous?.abort()
    if (rt.xhr) {
      try { rt.xhr.abort() } catch { /* ignore */ }
      rt.xhr = null
    }
    rt.abort = null
    if (!open) {
      setUi(INITIAL)
      setMaterials(null)
      return
    }
    const abort = new AbortController()
    rt.abort = abort
    setUi(INITIAL)
    setMaterials(null)
    void loadStatus(session, index)
    void loadMaterials(session, index)
    return () => {
      if (rt.session === session) rt.session += 1
      clearTimer()
      rt.request += 1
      abort.abort()
      if (rt.xhr) {
        try { rt.xhr.abort() } catch { /* ignore */ }
        rt.xhr = null
      }
      if (rt.abort === abort) rt.abort = null
      rt.posting = false
      rt.busy = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [index, open])

  function start(action: string) {
    if (!rt.open || rt.blocked || rt.busy || rt.posting || !action.trim() || !rt.abort) return
    const target = rt.index
    const session = rt.session
    const request = ++rt.request
    const signal = rt.abort.signal
    clearTimer()
    rt.posting = true
    rt.busy = true
    setUi({ busy: true, action, message: MSG.running, error: false })
    void (async () => {
      const result = await requestSetup(target, 'POST', signal, action)
      if (!active(session, request)) return
      applyResult(target, session, result, { post: true, action })
    })()
  }

  function upload(scope: 'current' | 'all', file: File) {
    if (!rt.open || rt.blocked || rt.busy || rt.posting || !rt.abort) return
    const target = rt.index
    const session = rt.session
    const request = ++rt.request
    const action = `cifar10:upload:${scope}`
    clearTimer()
    rt.posting = true
    rt.busy = true
    rt.tracked = null
    setUi({ busy: true, action, message: 'Передача архива CIFAR-10 в ML Studio…', error: false })
    const xhr = new XMLHttpRequest()
    rt.xhr = xhr
    const finishError = (status: number, payload: unknown) => {
      if (rt.xhr === xhr) rt.xhr = null
      if (!active(session, request)) return
      clearTimer()
      rt.posting = false
      rt.busy = false
      let detail = ''
      if (payload && typeof payload === 'object' && typeof (payload as { detail?: unknown }).detail === 'string') {
        const clean = ((payload as { detail: string }).detail || '').replace(/\x1b\[[0-9;]*m/g, '').trim()
        if (clean) detail = clean.slice(0, 500)
      }
      let message: string
      if (status === 409) message = detail || MSG.busy
      else if (status === 413) message = detail || 'Архив CIFAR-10 превышает допустимый размер.'
      else if (status === 400) message = detail || 'Выбранный архив CIFAR-10 не подходит.'
      else if (status === 503) message = detail || 'Подготовка сейчас недоступна. Повторите попытку позже.'
      else if (status === 0) message = MSG.postNetwork
      else message = detail || MSG.postError
      setUi({ available: true, busy: false, error: true, action: null, message })
    }
    const finishOk = () => {
      if (rt.xhr === xhr) rt.xhr = null
      if (!active(session, request)) return
      let raw: unknown = null
      try { raw = JSON.parse(xhr.responseText) } catch { raw = null }
      const data = parseSetup(raw)
      if (data) {
        applyResult(target, session, { type: 'ok', data }, { post: true, action })
      } else {
        finishError(500, null)
      }
    }
    xhr.open('POST', `/api/live/${target}/cifar10-python/upload?scope=${scope}`)
    xhr.setRequestHeader('X-MLStudio', 'live')
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.upload.onprogress = (event) => {
      if (!active(session, request) || !event.lengthComputable || event.total <= 0) return
      const percent = Math.max(0, Math.min(100, Math.round((event.loaded / event.total) * 100)))
      setUi({
        message: `Передача архива CIFAR-10 в ML Studio: ${percent}% (${event.loaded} из ${event.total} байт)…`,
        error: false,
      })
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) finishOk()
      else {
        let payload: unknown = null
        try { payload = JSON.parse(xhr.responseText) } catch { payload = null }
        finishError(xhr.status, payload)
      }
    }
    xhr.onerror = () => finishError(0, null)
    xhr.onabort = () => {
      if (rt.xhr === xhr) rt.xhr = null
      if (!active(session, request)) return
      rt.posting = false
      rt.busy = false
      setUi({ available: true, busy: false, error: true, action: null, message: 'Передача архива CIFAR-10 отменена.' })
    }
    xhr.send(file)
  }

  function refresh() {
    if (!rt.open || rt.posting || !rt.abort) return
    clearTimer()
    setUi({ message: '', error: false })
    setRefreshKey((value) => value + 1)
    void loadStatus(rt.session, rt.index)
    void loadMaterials(rt.session, rt.index)
  }

  return {
    available: state.available, busy: state.busy, message: state.message,
    error: state.error, action: state.action, materials, refreshKey, start, upload, refresh,
  }
}

export type LectureInstall = ReturnType<typeof useLectureInstall>
