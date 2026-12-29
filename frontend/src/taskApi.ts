import type { Scores, TableConfig } from './api'
import type { Comparison } from './Comparison'
import type { SearchResult } from './Tuning'
import type { DraftModes } from './practiceDraft'

export type PracticeReport = {
  tuning?: SearchResult
  comparison?: Comparison
  run_id?: string
  scores: Scores
  train: number
  used: number
  excluded: number
  dimension: number
  prepared?: number
  selected?: string[]
  preview: { row: number; actual: string | number; prediction: string | number }[]
  code: string
}

export type Task = {
  id: string
  name: string
  config: TableConfig
  modes: DraftModes
  revision: number
  created_at: string
  updated_at: string
}

export type TaskInput = { name: string; config: TableConfig; modes: DraftModes }

export type RunSnapshot = {
  run_id: string
  config: TableConfig
  report: PracticeReport
}

export class TaskHttpError extends Error {
  status: number
  current?: Task
  constructor(status: number, message: string, current?: Task) {
    super(message)
    this.name = 'TaskHttpError'
    this.status = status
    this.current = current
  }
}

type ErrorInfo = {
  detail?: unknown
  message?: unknown
  task?: unknown
  current?: unknown
}

function errorMessage(info: ErrorInfo | null): string {
  if (!info) return 'Не удалось выполнить запрос. Проверьте параметры.'
  if (typeof info.detail === 'string' && info.detail) return info.detail
  if (Array.isArray(info.detail)) {
    const text = info.detail
      .map((item) => {
        if (typeof item === 'string') return item
        if (!item || typeof item !== 'object') return ''
        const entry = item as { msg?: unknown; loc?: unknown }
        const loc = Array.isArray(entry.loc) ? entry.loc.join('.') : ''
        const msg = typeof entry.msg === 'string' ? entry.msg : ''
        return [loc, msg].filter(Boolean).join(': ')
      })
      .filter(Boolean)
      .join('; ')
    if (text) return text
  }
  if (typeof info.message === 'string' && info.message) return info.message
  if (info.detail && typeof info.detail === 'object') {
    const details = info.detail as { msg?: unknown; message?: unknown }
    if (typeof details.msg === 'string') return details.msg
    if (typeof details.message === 'string') return details.message
  }
  return 'Не удалось выполнить запрос. Проверьте параметры.'
}

async function taskRequest<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch('/api/' + url, init)
  } catch {
    throw new TaskHttpError(0, 'Сервер недоступен. Проверьте соединение и повторите.')
  }
  if (!response.ok) {
    let info: ErrorInfo | null = null
    try {
      info = (await response.json()) as ErrorInfo
    } catch {
      info = null
    }
    const current =
      response.status === 409 && info && typeof info === 'object'
        ? ((info.current ?? info.task) as Task | undefined)
        : undefined
    throw new TaskHttpError(response.status, errorMessage(info), current)
  }
  if (response.status === 204) return undefined as T
  const text = await response.text()
  if (!text) return undefined as T
  try {
    return JSON.parse(text) as T
  } catch {
    throw new TaskHttpError(0, 'Сервер вернул неожиданный ответ.')
  }
}

const jsonInit = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
})

export function listTasks(): Promise<Task[]> {
  return taskRequest<Task[]>('tasks')
}

export function getTask(id: string): Promise<Task> {
  return taskRequest<Task>('tasks/' + encodeURIComponent(id))
}

export function createTask(input: TaskInput): Promise<Task> {
  return taskRequest<Task>('tasks', jsonInit('POST', input))
}

export function updateTask(id: string, input: TaskInput & { revision: number }): Promise<Task> {
  return taskRequest<Task>('tasks/' + encodeURIComponent(id), jsonInit('PUT', input))
}

export async function deleteTask(id: string, revision: number): Promise<void> {
  await taskRequest<unknown>(
    'tasks/' + encodeURIComponent(id) + '?revision=' + encodeURIComponent(String(revision)),
    { method: 'DELETE' },
  )
}

export function getRun(runId: string): Promise<RunSnapshot> {
  return taskRequest<RunSnapshot>('runs/' + encodeURIComponent(runId))
}
