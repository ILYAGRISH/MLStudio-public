export type QueueStatus = 'queued' | 'waiting' | 'running' | 'done' | 'error' | 'skipped'

export type QueueEntry = {
  id: string
  lectureIndex: number
  lecture: string
  name: string
  title: string
  action: string
  sourceId: string
  sourceLabel: string
  sizeBytes: number | null
  status: QueueStatus
  message: string
}

export type QueueSnapshot = {
  active: boolean
  stopping: boolean
  entries: QueueEntry[]
  currentId: string | null
  revision: number
  terminalVersion: number
  done: number
  failed: number
  skipped: number
  total: number
}

export type QueueJob = {
  id: string
  index?: number
  action?: string
  state: string
  message?: string
}

export type QueueSetupSnapshot = { job: QueueJob | null }

export type QueueStartResult =
  | { status: number; job?: QueueJob | null; detail?: string; networkError?: boolean }

export type QueueTransport = {
  getSetup(index: number): Promise<QueueSetupSnapshot>
  startSetup(index: number, action: string): Promise<QueueStartResult>
  sleep(ms: number): Promise<void>
}

export type QueueSeed = Omit<QueueEntry, 'status' | 'message'>

const EMPTY: QueueSnapshot = {
  active: false, stopping: false, entries: [], currentId: null,
  revision: 0, terminalVersion: 0, done: 0, failed: 0, skipped: 0, total: 0,
}

function errorDetail(payload: unknown): string {
  if (payload && typeof payload === 'object' && typeof (payload as { detail?: unknown }).detail === 'string') {
    const text = String((payload as { detail: string }).detail).replace(/\x1b\[[0-9;]*m/g, '').trim()
    if (text) return text.slice(0, 500)
  }
  return ''
}

const browserTransport: QueueTransport = {
  async getSetup(index) {
    const response = await fetch(`/api/live/${index}/setup`, { cache: 'no-store' })
    if (!response.ok) throw new Error(response.status === 404 ? 'Сервер ещё не обновлён.' : 'Не удалось получить состояние подготовки.')
    const raw = await response.json() as { job?: QueueJob | null }
    return { job: raw?.job && typeof raw.job.id === 'string' ? raw.job : null }
  },
  async startSetup(index, action) {
    try {
      const response = await fetch(`/api/live/${index}/setup`, {
        method: 'POST', cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'X-MLStudio': 'live' },
        body: JSON.stringify({ action }),
      })
      let payload: unknown = null
      try { payload = await response.json() } catch { payload = null }
      if (response.status === 409) return { status: 409 }
      if (!response.ok) return { status: response.status, detail: errorDetail(payload) || `Ошибка подготовки (HTTP ${response.status}).` }
      const data = payload as { job?: QueueJob | null } | null
      const job = data?.job && typeof data.job.id === 'string' ? data.job : null
      if (!job) return { status: 502, detail: 'Сервер не вернул задачу подготовки.' }
      return { status: response.status, job }
    } catch {
      return { status: 0, detail: 'Нет связи с локальным сервером ML Studio.', networkError: true }
    }
  },
  sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms))
  },
}

export function createQueueController(transport: QueueTransport = browserTransport) {
  let snapshot: QueueSnapshot = EMPTY
  const listeners = new Set<() => void>()
  let stopFlag = false
  let runPromise: Promise<void> | null = null

  function emit(next: QueueSnapshot) {
    snapshot = { ...next, revision: snapshot.revision + 1 }
    for (const listener of listeners) listener()
  }

  function setEntry(id: string, patch: Partial<QueueEntry>, terminal = false) {
    const entries = snapshot.entries.map((entry) => entry.id === id ? { ...entry, ...patch } : entry)
    const done = entries.filter((entry) => entry.status === 'done').length
    const failed = entries.filter((entry) => entry.status === 'error').length
    const skipped = entries.filter((entry) => entry.status === 'skipped').length
    emit({
      ...snapshot, entries, done, failed, skipped,
      terminalVersion: snapshot.terminalVersion + (terminal ? 1 : 0),
    })
  }

  function finish() {
    stopFlag = false
    emit({ ...snapshot, active: false, stopping: false, currentId: null })
  }

  function skipQueued(message: string) {
    const entries = snapshot.entries.map((entry) =>
      entry.status === 'queued' ? { ...entry, status: 'skipped' as const, message } : entry)
    const skipped = entries.filter((entry) => entry.status === 'skipped').length
    emit({ ...snapshot, entries, skipped })
  }

  async function run() {
    try {
      while (true) {
        if (!snapshot.active) return
        if (stopFlag) {
          skipQueued('Остановлено пользователем')
          return
        }
        const current = snapshot.entries.find((entry) => entry.status === 'queued')
        if (!current) return
        if (snapshot.currentId === null) emit({ ...snapshot, currentId: current.id })
        else emit({ ...snapshot, currentId: current.id })
        setEntry(current.id, { status: 'waiting', message: 'Проверка занятости…' })
        let jobId = ''
        try {
          while (true) {
            if (stopFlag) {
              setEntry(current.id, { status: 'skipped', message: 'Остановлено до начала' })
              skipQueued('Остановлено пользователем')
              return
            }
            let pre: QueueSetupSnapshot
            try {
              pre = await transport.getSetup(current.lectureIndex)
            } catch (error) {
              throw new Error(error instanceof Error ? error.message : 'Не удалось получить состояние подготовки.')
            }
            if (pre?.job && pre.job.state === 'running') {
              setEntry(current.id, { status: 'waiting', message: 'Ожидает завершения другой подготовки…' })
              await transport.sleep(700)
              continue
            }
            const started = await transport.startSetup(current.lectureIndex, current.action)
            if (started.status === 409) {
              setEntry(current.id, { status: 'waiting', message: 'Ожидает завершения другой подготовки…' })
              await transport.sleep(700)
              continue
            }
            if (started.status < 200 || started.status >= 300 || !started.job?.id) {
              throw new Error(started.detail || 'Не удалось запустить подготовку.')
            }
            jobId = started.job.id
            setEntry(current.id, {
              status: 'running',
              message: typeof started.job.message === 'string' && started.job.message ? started.job.message : 'Подготовка выполняется…',
            })
            break
          }
        } catch (error) {
          setEntry(current.id, {
            status: 'error', message: error instanceof Error ? error.message : 'Не удалось запустить подготовку.',
          }, true)
          if (stopFlag) {
            skipQueued('Остановлено пользователем')
            return
          }
          continue
        }
        let terminal = false
        while (jobId && !terminal) {
          await transport.sleep(450)
          try {
            const pre = await transport.getSetup(current.lectureIndex)
            const job = pre?.job
            if (!job || job.id !== jobId) {
              setEntry(current.id, { status: 'error', message: 'Состояние задачи изменилось; проверьте статус или повторите.' }, true)
              terminal = true
              break
            }
            if (typeof job.message === 'string' && job.message) {
              setEntry(current.id, { message: job.message })
            }
            if (job.state === 'done') {
              setEntry(current.id, { status: 'done', message: job.message || 'Готово.' }, true)
              terminal = true
            } else if (job.state === 'error') {
              setEntry(current.id, { status: 'error', message: job.message || 'Не удалось выполнить подготовку.' }, true)
              terminal = true
            }
          } catch (error) {
            setEntry(current.id, {
              status: 'error',
              message: error instanceof Error ? error.message : 'Не удалось получить состояние подготовки.',
            }, true)
            terminal = true
          }
        }
        if (stopFlag) {
          skipQueued('Остановлено после текущего файла')
          return
        }
      }
    } finally {
      runPromise = null
      finish()
    }
  }

  return {
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    getSnapshot() { return snapshot },
    /** Explicitly start a new sequential queue. Existing active queue is never replaced. */
    start(seeds: QueueSeed[]): boolean {
      if (snapshot.active || !seeds.length) return false
      const entries: QueueEntry[] = seeds.map((seed) => ({ ...seed, status: 'queued', message: 'Ожидает запуска' }))
      stopFlag = false
      emit({
        ...snapshot, active: true, stopping: false, entries, currentId: null,
        done: 0, failed: 0, skipped: 0, total: entries.length,
      })
      runPromise = run()
      return true
    },
    stopAfterCurrent(): void {
      if (!snapshot.active || stopFlag) return
      stopFlag = true
      emit({ ...snapshot, stopping: true })
    },
    retryFailed(): boolean {
      if (snapshot.active || !snapshot.entries.some((entry) => entry.status === 'error')) return false
      const entries = snapshot.entries.map((entry) =>
        entry.status === 'error' ? { ...entry, status: 'queued' as const, message: 'Ожидает повтора' } : entry)
      stopFlag = false
      emit({
        ...snapshot, active: true, stopping: false, entries, currentId: null,
        done: entries.filter((entry) => entry.status === 'done').length,
        failed: 0,
        skipped: entries.filter((entry) => entry.status === 'skipped').length,
        total: entries.length,
      })
      runPromise = run()
      return true
    },
    clear(): void {
      if (snapshot.active) return
      stopFlag = false
      emit({ ...EMPTY, revision: snapshot.revision, terminalVersion: snapshot.terminalVersion })
    },
    waitForIdle(): Promise<void> {
      return runPromise ?? Promise.resolve()
    },
  }
}

export type CourseQueueController = ReturnType<typeof createQueueController>

export const courseResourcesQueue = createQueueController()

/** Build immutable queue seeds for selected overview items with an explicit source. */
export function buildQueueSeeds(selected: Array<{
  id: string
  lectureIndex: number
  lecture: string
  name: string
  title: string
  source: { action: string; id: string; label: string; sizeBytes: number | null }
}>): QueueSeed[] {
  const seen = new Set<string>()
  const seeds: QueueSeed[] = []
  for (const item of selected) {
    if (seen.has(item.id)) continue
    seen.add(item.id)
    seeds.push({
      id: item.id,
      lectureIndex: item.lectureIndex,
      lecture: item.lecture,
      name: item.name,
      title: item.title,
      action: item.source.action,
      sourceId: item.source.id,
      sourceLabel: item.source.label,
      sizeBytes: item.source.sizeBytes,
    })
  }
  return seeds
}
