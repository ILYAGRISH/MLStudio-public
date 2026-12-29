import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, History, RefreshCw, TriangleAlert } from 'lucide-react'
import './runNavigation.css'

/**
 * Tool ids match the backend experiment journal (`experiment_log.py`) and the
 * laboratory registry (`labTools.ts`). LoRA runs belong to `lab/l13/images`;
 * for vision the journal records `lab/l08` while exact links carry the model.
 */
export const RUN_TOOLS = {
  l05mlp: 'lab/l05',
  l06cnn: 'lab/l06/cnn',
  l07study: 'lab/l07/training',
  // Backend records vision runs with tool "lab/l08" while their link lives
  // under the concrete family/width route.
  l08vision: 'lab/l08',
  l09forecast: 'lab/l09/forecast',
  l09char: 'lab/l09/text',
  l10news: 'lab/l10/news',
  l12ae: 'lab/l12/ae',
  l12vae: 'lab/l12/vae',
  l12cvae: 'lab/l12/cvae',
  l13gan: 'lab/l13/gan',
  l13ddpm: 'lab/l13/ddpm',
  l13images: 'lab/l13/images',
  // LoRA adapters are trained and stored as images runs.
  l13prompt: 'lab/l13/images',
  l15cartpole: 'lab/l15/cartpole',
} as const

export type RunTool = (typeof RUN_TOOLS)[keyof typeof RUN_TOOLS]

/** Link to the global experiment journal (optionally filtered by tool). */
export function runJournalHref(tool?: RunTool | string) {
  return tool ? `#models?tool=${encodeURIComponent(tool)}` : '#models'
}

/** Build an exact run link on a laboratory route. */
export function runHref(path: string, runId: string) {
  const cleanPath = path.replace(/^#/, '').split('?')[0]
  return `#${cleanPath}?run=${encodeURIComponent(runId)}`
}

/** Canonical per-source link rules for saved neural/RL runs. */
export type RunLocation = {
  /** Hash without the leading `#`. */
  raw: string
  path: string
  /** Decoded `run` value or null when the parameter is absent. */
  requestedId: string | null
  hasRunParam: boolean
  /** Current hash with the `run` parameter removed (other query params kept). */
  labHref: string
}

function normalizeIdPart(value: string) {
  const compact = value.replace(/-/g, '').toLowerCase()
  return /^[0-9a-f]{32}$/.test(compact) ? compact : value
}

/**
 * Compares run ids from URLs and storage. Hex UUIDs are accepted with hyphens
 * (as UUIDs) as well as in the 32-hex form used by storage folders.
 */
export function sameRunId(left: string, right: string) {
  return left === right || normalizeIdPart(left) === normalizeIdPart(right)
}

/** Finds the requested run without ever falling back to another entry. */
export function resolveRequestedRun<T extends { id: string }>(
  runs: readonly T[],
  requestedId: string | null | undefined,
): T | undefined {
  if (requestedId === null || requestedId === undefined || requestedId === '') return undefined
  return runs.find((run) => sameRunId(run.id, requestedId))
}

function splitHash(hash: string) {
  const raw = (hash.replace(/^#/, '') || 'lab').replace(/^\?+/, '')
  const index = raw.indexOf('?')
  return {
    raw,
    path: index === -1 ? raw : raw.slice(0, index),
    query: index === -1 ? '' : raw.slice(index + 1),
  }
}

/** Reads `?run=` from the current location.hash without touching app state. */
export function readRunLocation(hash = typeof window === 'undefined' ? '' : window.location.hash): RunLocation {
  const { raw, path, query } = splitHash(hash)
  const params = new URLSearchParams(query)
  const hasRunParam = params.has('run')
  const requestedId = hasRunParam ? (params.get('run') ?? '') : null
  const withoutRun = new URLSearchParams(query)
  withoutRun.delete('run')
  const rest = withoutRun.toString()
  return {
    raw,
    path,
    requestedId,
    hasRunParam,
    labHref: '#' + path + (rest ? '?' + rest : ''),
  }
}

/** Fresh request snapshot for async callbacks that must not use stale closures. */
export function currentRunRequest() {
  const location = readRunLocation()
  return { requestedId: location.requestedId, hasRunParam: location.hasRunParam }
}

/**
 * Keeps local selection in sync with `location.hash?run=`.
 * Reads location.hash directly (main passes a query-less route) and listens to
 * hashchange/popstate so in-place navigation without remount also works.
 */
export function useRunLocation() {
  const [location, setLocation] = useState<RunLocation>(() => readRunLocation())
  const aliveRef = useRef(false)
  const { path: expectedPath, hasRunParam: expectedHasRun, requestedId: expectedRunId } = location

  useEffect(() => {
    aliveRef.current = true
    const sync = () =>
      setLocation((prev) => {
        const next = readRunLocation()
        return prev.raw === next.raw ? prev : next
      })
    window.addEventListener('hashchange', sync)
    window.addEventListener('popstate', sync)
    sync()
    return () => {
      aliveRef.current = false
      window.removeEventListener('hashchange', sync)
      window.removeEventListener('popstate', sync)
    }
  }, [])

  const selectRun = useCallback(
    (id: string | null | undefined) => {
      if (!aliveRef.current) return
      const current = readRunLocation()
      if (
        current.path !== expectedPath ||
        current.hasRunParam !== expectedHasRun ||
        current.requestedId !== expectedRunId
      ) {
        return
      }
      const { query } = splitHash(current.raw)
      const params = new URLSearchParams(query)
      if (id) params.set('run', id)
      else params.delete('run')
      const nextQuery = params.toString()
      const nextHash = '#' + current.path + (nextQuery ? '?' + nextQuery : '')
      if (window.location.hash !== nextHash) {
        window.history.replaceState(window.history.state, '', nextHash)
      }
      setLocation(readRunLocation())
    },
    [expectedPath, expectedHasRun, expectedRunId],
  )

  const clearRun = useCallback(() => selectRun(null), [selectRun])

  return {
    ...location,
    selectRun,
    clearRun,
  }
}

export function RunNotFound({
  runId,
  kind = 'missing',
  error,
  journalHref,
  labHref,
  onRetry,
}: {
  runId?: string | null
  kind?: 'missing' | 'error'
  error?: string
  journalHref: string
  labHref: string
  onRetry?: () => void
}) {
  const missing = kind === 'missing'
  return (
    <section className="panel run-nav-notice" role="alert" aria-live="polite">
      <div className="run-nav-notice__icon" aria-hidden="true">
        <TriangleAlert size={26} />
      </div>
      <div className="run-nav-notice__body">
        <h2>{missing ? 'Запуск не найден' : 'Не удалось загрузить запуски'}</h2>
        {missing ? (
          runId ? (
            <p>
              Запуск <code className="run-nav-notice__id">{runId}</code> не найден в этом разделе
              лаборатории. Возможно, он удалён, относится к другому режиму или ссылка устарела.
              Текущий запуск не подставляется.
            </p>
          ) : (
            <p>
              В ссылке не указан идентификатор запуска. Выберите сохранённый запуск в журнале или
              вернитесь в лабораторию без параметра запуска.
            </p>
          )
        ) : (
          <>
            <p>
              {error || 'Сервер не вернул список сохранённых запусков.'} Текущий запуск не
              подставляется.
            </p>
            {runId ? (
              <p className="run-nav-notice__note">
                Запрошенный запуск: <code className="run-nav-notice__id">{runId}</code>
              </p>
            ) : null}
          </>
        )}
        <div className="run-nav-notice__actions">
          <a className="primary run-nav-notice__action" href={journalHref}>
            <History size={16} aria-hidden="true" />
            Открыть журнал запусков
          </a>
          <a className="secondary run-nav-notice__action" href={labHref}>
            <ArrowLeft size={16} aria-hidden="true" />
            К лаборатории
          </a>
          {onRetry ? (
            <button type="button" className="secondary run-nav-notice__action" onClick={onRetry}>
              <RefreshCw size={16} aria-hidden="true" />
              Повторить
            </button>
          ) : null}
        </div>
      </div>
    </section>
  )
}
