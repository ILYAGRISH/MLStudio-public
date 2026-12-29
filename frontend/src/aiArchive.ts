// AI-06.1: shared client and contract for the optional local assistant archive.
// The archive is a separate backend API and is never mixed into settings JSON.
import type { DraftContextItem } from './aiContext'
import type { SelectionPlace } from './lectureSelection'

export type ArchiveState = { enabled: boolean; epoch: string }

export type ArchiveSummary = {
  id: string
  title: string
  lecture: number
  profile_id: string
  profile_name: string
  identity: string
  model: string
  mode: 'local' | 'cloud'
  created_at: string
  updated_at: string
  turn_count: number
  favorite_count: number
}

export type ArchiveTurn = {
  id: string
  user_id: string
  assistant_id: string
  question: string
  answer: string
  status: 'done'
  favorite: boolean
  created_at: string
  place: SelectionPlace | null
  context: DraftContextItem[]
}

export type ArchiveDetail = ArchiveSummary & { turns: ArchiveTurn[] }
export type ArchiveMeta = { chat_id: string; turn_id: string; epoch: string }

const ARCHIVE_PREFIX = '/api/assistant/archive'
const ARCHIVE_EVENT = 'mlstudio:ai-archive'
const ARCHIVE_CHANNEL = 'mlstudio:ai-archive'

let archiveChannel: BroadcastChannel | null = null

function archiveChannelInstance(): BroadcastChannel | null {
  if (typeof window === 'undefined' || typeof BroadcastChannel === 'undefined') return null
  if (!archiveChannel) {
    try {
      archiveChannel = new BroadcastChannel(ARCHIVE_CHANNEL)
      archiveChannel.onmessage = () => window.dispatchEvent(new CustomEvent(ARCHIVE_EVENT))
    } catch {
      archiveChannel = null
    }
  }
  return archiveChannel
}

export function subscribeArchive(callback: () => void): () => void {
  if (typeof window === 'undefined') return () => {}
  window.addEventListener(ARCHIVE_EVENT, callback)
  archiveChannelInstance()
  return () => window.removeEventListener(ARCHIVE_EVENT, callback)
}

export function notifyArchive(): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent(ARCHIVE_EVENT))
  try {
    archiveChannelInstance()?.postMessage('changed')
  } catch {
    // The local event is already delivered; cross-tab notification is best-effort.
  }
}

function statusMessage(status: number): string {
  if (status === 404) return 'Архив или запись не найдены (код 404). Возможно, запись уже удалена или сервер не поддерживает архив.'
  if (status === 403) return 'Действие с архивом запрещено. Откройте настройки из ML Studio.'
  if (status === 409) return 'Состояние архива изменилось. Обновите данные и повторите действие.'
  if (status === 413) return 'Диалог слишком большой для сохранения в архиве.'
  if (status === 422) return 'Некорректные данные запроса к архиву.'
  if (status === 429) return 'Слишком много запросов к архиву. Повторите немного позже.'
  if (status === 500) return 'Ошибка сервера ML Studio при работе с архивом.'
  if (status === 502 || status === 503 || status === 504) return 'Архив временно недоступен. Повторите попытку позже.'
  return `Не удалось выполнить действие с архивом (код ${status}).`
}

function errorDetail(data: unknown): string {
  if (typeof data === 'string') return data.trim()
  if (!data || typeof data !== 'object') return ''
  const detail = (data as { detail?: unknown }).detail
  if (typeof detail === 'string') return detail.trim()
  if (Array.isArray(detail)) {
    const first = detail[0] as { msg?: unknown } | undefined
    if (typeof first?.msg === 'string') return first.msg.trim()
  }
  const message = (data as { message?: unknown }).message
  return typeof message === 'string' ? message.trim() : ''
}

async function readResponseBody(response: Response): Promise<{ present: boolean; data: unknown; invalid: boolean }> {
  if (typeof response.text === 'function') {
    let text = ''
    try {
      text = await response.text()
    } catch {
      return { present: false, data: undefined, invalid: false }
    }
    if (!text.trim()) return { present: false, data: undefined, invalid: false }
    try {
      return { present: true, data: JSON.parse(text) as unknown, invalid: false }
    } catch {
      return { present: true, data: undefined, invalid: true }
    }
  }
  if (typeof response.json === 'function') {
    try {
      const data: unknown = await response.json()
      return { present: data !== undefined && data !== null, data, invalid: false }
    } catch {
      return { present: false, data: undefined, invalid: false }
    }
  }
  return { present: false, data: undefined, invalid: false }
}

async function archiveRequest<T>(
  path: string,
  method: 'GET' | 'PUT' | 'PATCH' | 'DELETE' = 'GET',
  body?: unknown,
  expectJson = true,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${ARCHIVE_PREFIX}/${path}`, {
      method,
      cache: 'no-store',
      headers: {
        'X-MLStudio': 'ai-settings',
        ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new Error('Не удалось связаться с ML Studio. Проверьте, что сервер запущен, и повторите действие.')
  }

  const parsed = await readResponseBody(response)
  if (!response.ok) {
    const detail = errorDetail(parsed.data)
    // FastAPI's default 404/500 bodies are English; never leak them as the only message.
    if (detail && /[А-Яа-яЁё]/.test(detail)) throw new Error(detail)
    throw new Error(statusMessage(response.status))
  }
  if (!expectJson) return undefined as T
  if (!parsed.present || parsed.invalid) {
    throw new Error(parsed.invalid ? 'Сервер вернул некорректный ответ архива.' : 'Сервер вернул пустой ответ архива.')
  }
  return parsed.data as T
}

async function archiveMutation<T>(path: string, method: 'PUT' | 'PATCH' | 'DELETE', body?: unknown): Promise<T> {
  const data = await archiveRequest<T>(path, method, body, method !== 'DELETE' || path.includes('/turns/'))
  notifyArchive()
  return data
}

export async function getArchiveState(): Promise<ArchiveState> {
  return archiveRequest<ArchiveState>('state')
}

export async function setArchiveEnabled(enabled: boolean): Promise<ArchiveState> {
  return archiveMutation<ArchiveState>('state', 'PUT', { enabled })
}

export async function listArchive(filters?: { q?: string; lecture?: number; favorite?: boolean }): Promise<ArchiveSummary[]> {
  const params = new URLSearchParams()
  const query = filters?.q?.trim()
  if (query) params.set('q', query)
  if (typeof filters?.lecture === 'number' && Number.isFinite(filters.lecture)) {
    params.set('lecture', String(filters.lecture))
  }
  if (filters?.favorite === true) params.set('favorite', 'true')
  const search = params.toString()
  const data = await archiveRequest<{ chats?: unknown }>(`chats${search ? `?${search}` : ''}`)
  if (!data || typeof data !== 'object' || !Array.isArray(data.chats)) {
    throw new Error('Сервер вернул некорректный список диалогов архива.')
  }
  return data.chats as ArchiveSummary[]
}

export async function getArchiveChat(id: string): Promise<ArchiveDetail> {
  return archiveRequest<ArchiveDetail>(`chats/${encodeURIComponent(id)}`)
}

export async function renameArchiveChat(id: string, title: string): Promise<ArchiveDetail> {
  return archiveMutation<ArchiveDetail>(`chats/${encodeURIComponent(id)}`, 'PATCH', { title })
}

export async function favoriteArchiveTurn(id: string, turnId: string, favorite: boolean): Promise<ArchiveDetail> {
  return archiveMutation<ArchiveDetail>(
    `chats/${encodeURIComponent(id)}/turns/${encodeURIComponent(turnId)}/favorite`,
    'PUT',
    { favorite },
  )
}

export async function deleteArchiveChat(id: string): Promise<void> {
  await archiveRequest<void>(`chats/${encodeURIComponent(id)}`, 'DELETE', undefined, false)
  notifyArchive()
}

export async function clearArchive(): Promise<void> {
  await archiveRequest<void>('chats', 'DELETE', undefined, false)
  notifyArchive()
}

export function archiveExportUrl(id: string): string {
  return `${ARCHIVE_PREFIX}/chats/${encodeURIComponent(id)}/export`
}
