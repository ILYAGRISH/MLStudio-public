const KEY = 'ml-studio:practice-dataset'
const SESSION_KEY = 'ml-studio:practice-last'
const REMEMBER_KEY = 'ml-studio:practice-remember'

export type PracticeSessionMode = 'plain' | 'compare' | 'tune'
export type PracticeRememberedSession = {
  dataset: string
  mode: PracticeSessionMode
  taskId?: string
}

export function rememberPracticeDataset(dataset: string) {
  try {
    sessionStorage.setItem(KEY, dataset)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function rememberedPracticeDataset() {
  try {
    return sessionStorage.getItem(KEY) || undefined
  } catch {
    return undefined
  }
}

export function rememberPracticeSession(
  dataset: string,
  mode: PracticeSessionMode,
  taskId?: string,
) {
  try {
    const session: PracticeRememberedSession = taskId ? { dataset, mode, taskId } : { dataset, mode }
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(session))
    sessionStorage.setItem(KEY, dataset)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function rememberedPracticeSession(): PracticeRememberedSession | undefined {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as { dataset?: unknown; mode?: unknown; taskId?: unknown }
    if (typeof parsed.dataset !== 'string') return undefined
    if (parsed.mode !== 'plain' && parsed.mode !== 'compare' && parsed.mode !== 'tune') return undefined
    const session: PracticeRememberedSession = { dataset: parsed.dataset, mode: parsed.mode }
    if (typeof parsed.taskId === 'string' && parsed.taskId) session.taskId = parsed.taskId
    return session
  } catch {
    return undefined
  }
}

/** Remove only the remembered task id (e.g. after selecting another draft or deleting the task). */
export function forgetRememberedTask(taskId?: string) {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY)
    if (!raw) return
    const parsed = JSON.parse(raw) as Partial<PracticeRememberedSession>
    if (!parsed || typeof parsed !== 'object') return
    if (!parsed.taskId) return
    if (taskId && parsed.taskId !== taskId) return
    const next: PracticeRememberedSession =
      typeof parsed.dataset === 'string' &&
      (parsed.mode === 'plain' || parsed.mode === 'compare' || parsed.mode === 'tune')
        ? { dataset: parsed.dataset, mode: parsed.mode }
        : { dataset: typeof parsed.dataset === 'string' ? parsed.dataset : '', mode: 'plain' }
    if (!next.dataset) {
      sessionStorage.removeItem(SESSION_KEY)
      return
    }
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(next))
  } catch {
    // ignore unavailable storage
  }
}

/** Optional local preference: remember working settings between browser sessions. */
export function rememberPracticeSettings() {
  try {
    return localStorage.getItem(REMEMBER_KEY) === '1'
  } catch {
    return false
  }
}

export function setRememberPracticeSettings(enabled: boolean) {
  try {
    if (enabled) localStorage.setItem(REMEMBER_KEY, '1')
    else localStorage.removeItem(REMEMBER_KEY)
  } catch {
    // localStorage may be unavailable in restricted browser modes
  }
}
