import { useEffect, useMemo, useState } from 'react'
import { api } from './api'
import { shortId } from './ExperimentShared'

export type TaskNameMap = Record<string, string>

/** Loads human task names without blocking model/journal rendering. */
export function useTaskNames(taskIds: string[]): TaskNameMap {
  const idsKey = useMemo(
    () => [...new Set(taskIds.filter((id) => typeof id === 'string' && id.length > 0))].sort().join('|'),
    [taskIds],
  )
  const [names, setNames] = useState<TaskNameMap>({})
  useEffect(() => {
    if (!idsKey) return
    let active = true
    api<unknown>('tasks')
      .then((raw) => {
        if (!active || !Array.isArray(raw)) return
        const next: TaskNameMap = {}
        for (const item of raw) {
          if (!item || typeof item !== 'object') continue
          const record = item as Record<string, unknown>
          if (typeof record.id !== 'string' || typeof record.name !== 'string') continue
          const name = record.name.trim()
          if (name) next[record.id] = name
        }
        setNames(next)
      })
      .catch(() => {
        // Task list is optional for viewing models; short id remains as fallback.
      })
    return () => {
      active = false
    }
  }, [idsKey])
  return names
}

export function taskDisplayName(id: string, names: TaskNameMap) {
  const name = names[id]
  return name && name.trim() ? name.trim() : shortId(id, 10)
}

export function taskHref(id: string) {
  return `#practice/task/${encodeURIComponent(id)}`
}
