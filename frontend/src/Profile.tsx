import { useEffect, useRef, useState } from 'react'
import { api, feature, number, type Dataset } from './api'

export type ProfileStatistics = {
  valid: number
  duplicates: number
  summary?: number[]
  correlations: [string, number][]
  categories?: [string, number][]
  counts?: number[]
  edges?: number[]
}

type ProfileProps = {
  dataset: Dataset
  /** Controlled column. When omitted Profile keeps the choice itself. */
  column?: string
  initialColumn?: string
  onColumnChange?: (column: string) => void
  /** Fires when statistics change so surrounding overview cards can use them. */
  onStats?: (stats: ProfileStatistics | undefined) => void
}

const columnKey = (id: string) => `ml-studio:datasets:v1:column:${id}`

function readColumn(dataset: Dataset, initial?: string): string {
  const fallback =
    (initial && dataset.columns.includes(initial) ? initial : undefined) ??
    dataset.numeric[0] ??
    dataset.columns[0] ??
    ''
  try {
    const stored = sessionStorage.getItem(columnKey(dataset.id))
    if (stored && dataset.columns.includes(stored)) return stored
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
  return fallback
}

function storeColumn(id: string, column: string) {
  try {
    sessionStorage.setItem(columnKey(id), column)
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

const percentWidth = (value: number, max: number) =>
  max > 0 && Number.isFinite(value) ? `${Math.max(0, Math.min(100, (100 * value) / max))}%` : '0%'

export function Profile({
  dataset: d,
  column: controlledColumn,
  initialColumn,
  onColumnChange,
  onStats,
}: ProfileProps) {
  const [ownColumn, setOwnColumn] = useState(() => readColumn(d, initialColumn))
  const [stats, setStats] = useState<ProfileStatistics>()
  const [error, setError] = useState('')
  const statsCallback = useRef(onStats)
  statsCallback.current = onStats
  const previousDataset = useRef(d.id)

  useEffect(() => {
    if (previousDataset.current === d.id) return
    previousDataset.current = d.id
    setOwnColumn(readColumn(d, initialColumn))
  }, [d.id, initialColumn])

  const fallback = initialColumn && d.columns.includes(initialColumn)
    ? initialColumn
    : undefined
  const controlled =
    controlledColumn && d.columns.includes(controlledColumn) ? controlledColumn : undefined
  const own = d.columns.includes(ownColumn)
    ? ownColumn
    : fallback ?? d.numeric[0] ?? d.columns[0] ?? ''
  const column = controlled ?? own

  useEffect(() => {
    let active = true
    setStats(undefined)
    setError('')
    statsCallback.current?.(undefined)
    if (d.available === false) {
      setError('Файл набора данных недоступен в хранилище. Профиль столбца нельзя построить.')
      return () => {
        active = false
      }
    }
    if (!column || !d.columns.includes(column)) {
      setError(d.columns.length ? 'Выберите столбец для анализа.' : 'В наборе данных нет столбцов.')
      return () => {
        active = false
      }
    }
    api<ProfileStatistics>('profile', { dataset: d.id, column })
      .then((data) => {
        if (!active) return
        setStats(data)
        statsCallback.current?.(data)
      })
      .catch((e) => {
        if (!active) return
        setError((e as Error).message || 'Не удалось построить профиль столбца.')
        statsCallback.current?.(undefined)
      })
    return () => {
      active = false
    }
  }, [column, d.available, d.columns, d.id])

  function selectColumn(next: string) {
    if (!next || !d.columns.includes(next)) return
    storeColumn(d.id, next)
    if (controlledColumn === undefined) setOwnColumn(next)
    onColumnChange?.(next)
  }

  const label = (c: string) => feature(d.id, c)
  const correlations = stats
    ? stats.correlations.filter(([name]) => d.columns.includes(name))
    : []
  const maxCategory = stats?.categories?.length
    ? Math.max(1, ...stats.categories.map((entry) => entry[1]))
    : 1
  const maxCount = stats?.counts?.length ? Math.max(1, ...stats.counts) : 1
  const hasDistribution = Boolean(stats?.counts || stats?.categories)

  return (
    <section
      className="profile ds-profile"
      aria-label="Профиль столбца"
      aria-busy={!stats && !error ? true : undefined}
    >
      <div className="ds-profile__top">
        <div>
          <h3>Распределение значений</h3>
          <small>Один столбец за раз: пропуски, частоты, форма распределения и связи.</small>
        </div>
        <select
          value={column}
          aria-label="Столбец для анализа"
          onChange={(e) => selectColumn(e.target.value)}
          disabled={!d.columns.length}
        >
          {d.columns.map((c) => (
            <option key={c} value={c}>
              {label(c)}
              {label(c) !== c ? ` · ${c}` : ''}
            </option>
          ))}
        </select>
      </div>
      {!stats ? (
        error ? (
          <p className="message error ds-profile__message" role="alert">
            {error}
          </p>
        ) : (
          <p className="ds-profile__message">Анализируем…</p>
        )
      ) : (
        <>
          <div className="ds-profile__meta">
            <span>
              <b>{number(stats.valid)}</b> значений
            </span>
            <span>
              <b>{number(Math.max(0, d.rows - stats.valid))}</b> нет данных
            </span>
            <span>
              <b>{number(stats.duplicates)}</b> повторных строк в таблице
            </span>
          </div>
          {stats.summary && (
            <div className="summary">
              {['Минимум', 'Среднее', 'Медиана', 'Станд. откл.', 'Максимум'].map((s, i) => (
                <div key={s}>
                  <small>{s}</small>
                  <b>{number(stats.summary![i])}</b>
                </div>
              ))}
            </div>
          )}
          {(hasDistribution || correlations.length > 0) && (
            <div className="overview">
              {stats.counts && stats.edges && (
                <div className="ds-profile__chart">
                  <small>Распределение · {label(column)}</small>
                  <div className="histogram" role="img" aria-label={`Гистограмма столбца ${label(column)}`}>
                    {stats.counts.map((n, i) => (
                      <div
                        key={i}
                        title={`${number(stats.edges![i])} – ${number(stats.edges![i + 1])}: ${n}`}
                        style={{ height: percentWidth(n, maxCount) }}
                      >
                        <span>{n}</span>
                      </div>
                    ))}
                  </div>
                  <div className="row spread">
                    <small>{number(stats.edges[0])}</small>
                    <small>{label(column)}</small>
                    <small>{number(stats.edges.at(-1)!)}</small>
                  </div>
                </div>
              )}
              {stats.categories && stats.categories.length > 0 && (
                <div className="ds-profile__chart">
                  <small>Частоты · до 10 значений</small>
                  {stats.categories.map(([v, n], i) => (
                    <div className="bar-row" key={`${v}-${i}`}>
                      <span title={v}>{v}</span>
                      <div>
                        <i style={{ width: percentWidth(n, maxCategory) }} />
                      </div>
                      <b>{n}</b>
                    </div>
                  ))}
                </div>
              )}
              {correlations.length > 0 && (
                <div className="ds-profile__chart">
                  <small>Корреляция Пирсона · топ-5 по модулю</small>
                  {correlations.slice(0, 5).map(([name, r]) => (
                    <button
                      type="button"
                      className="bar-row"
                      key={name}
                      title={`${label(name)}: ${number(r)}`}
                      onClick={() => selectColumn(name)}
                    >
                      <span>{label(name)}</span>
                      <div>
                        <i
                          style={{
                            width: `${Math.min(100, Math.abs(r) * 100)}%`,
                            background: r < 0 ? '#ff9352' : '#15b198',
                          }}
                        />
                      </div>
                      <b>{number(r)}</b>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          {!hasDistribution && correlations.length === 0 && (
            <p className="ds-profile__empty">
              В этом столбце нет значений для распределения или связей. Проверьте пропуски и выберите
              другой столбец.
            </p>
          )}
        </>
      )}
    </section>
  )
}
