import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'

export type HistoryPoint = { epoch: number; loss: number; accuracy: number; macro_f1: number }
export type Metrics = { accuracy: number; macro_f1: number; confusion: number[][] }

export const CLASS_RU: Record<string, string> = {
  business: 'Бизнес',
  entertainment: 'Развлечения',
  politics: 'Политика',
  sport: 'Спорт',
  tech: 'Технологии',
}
export const CLASS_SHORT: Record<string, string> = {
  business: 'Бизн.',
  entertainment: 'Развл.',
  politics: 'Полит.',
  sport: 'Спорт',
  tech: 'Тех.',
}
export const classRu = (name: string) => CLASS_RU[name.toLowerCase()] ?? name
export const classShort = (name: string) => CLASS_SHORT[name.toLowerCase()] ?? name

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
const formatInt = (value: number) =>
  Number.isFinite(value) ? Math.round(value).toLocaleString('ru-RU') : '—'
const formatPct = (value: number) =>
  Number.isFinite(value) ? (100 * clamp(value, 0, 1)).toFixed(1).replace('.', ',') + '%' : '—'
const formatLoss = (value: number) =>
  Number.isFinite(value) ? value.toFixed(4).replace('.', ',') : '—'

function useWidth() {
  const ref = useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = useState(620)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const update = () => setWidth(Math.max(240, Math.round(el.getBoundingClientRect().width)))
    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

function niceScale(min: number, max: number, count: number) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { lo: 0, hi: 1, ticks: [0, 1], step: 1 }
  let a = min
  let b = max
  if (b - a < 1e-9) {
    const pad = Math.abs(b) * 0.08 || 1
    a -= pad
    b += pad
  }
  const raw = (b - a) / Math.max(2, count)
  const mag = 10 ** Math.floor(Math.log10(raw))
  const norm = raw / mag
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag
  const ticks: number[] = []
  const first = Math.ceil(a / step - 1e-9) * step
  for (let v = first; v <= b + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)))
  if (ticks.length < 2) ticks.push(Number(a.toPrecision(12)), Number(b.toPrecision(12)))
  return { lo: a, hi: b, ticks, step }
}

function valueScale(values: number[], count: number, zeroFloor: boolean) {
  const finite = values.filter((v) => Number.isFinite(v))
  if (!finite.length) return niceScale(0, 1, count)
  let min = Infinity
  let max = -Infinity
  for (const v of finite) {
    if (v < min) min = v
    if (v > max) max = v
  }
  const pad = (max - min || Math.abs(max) || 1) * 0.07
  const lo = zeroFloor ? Math.max(0, min - pad) : min - pad
  return niceScale(lo, max + pad, count)
}

type ChartMetric = 'loss' | 'accuracy' | 'macro_f1'
const METRICS: { key: ChartMetric; label: string; color: string; axis: string }[] = [
  { key: 'loss', label: 'Loss', color: '#6847ee', axis: 'Loss' },
  { key: 'accuracy', label: 'Accuracy', color: '#0e9f86', axis: 'Accuracy, %' },
  { key: 'macro_f1', label: 'Macro-F1', color: '#d97706', axis: 'Macro-F1, %' },
]
const rawValue = (p: HistoryPoint, metric: ChartMetric, percentScale: number) =>
  metric === 'loss' ? p.loss : (metric === 'accuracy' ? p.accuracy : p.macro_f1) * percentScale
const formatTick = (v: number, step: number, percent: boolean) => {
  const abs = Math.abs(step)
  const digits =
    abs >= 1 ? (Number.isInteger(Number(step.toPrecision(6))) ? 0 : 1) : abs >= 0.1 ? 1 : abs >= 0.01 ? 2 : abs >= 0.001 ? 3 : 4
  const text = v.toLocaleString('ru-RU', { minimumFractionDigits: 0, maximumFractionDigits: digits })
  return percent ? text + '%' : text
}

export function HistoryChart({ history, bestEpoch }: { history: HistoryPoint[]; bestEpoch: number }) {
  const [metric, setMetric] = useState<ChartMetric>('loss')
  const [wrapRef, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)

  const points = useMemo(
    () =>
      history
        .filter((p) => p && Number.isFinite(p.epoch))
        .slice()
        .sort((a, b) => a.epoch - b.epoch),
    [history],
  )
  const meta = METRICS.find((m) => m.key === metric) ?? METRICS[0]
  const color = meta.color
  const percent = metric !== 'loss'
  // Метрики обычно лежат в 0..1; если сервер вернул проценты, не масштабируем их повторно.
  const percentScale = points.some(
    (p) => (Number.isFinite(p.accuracy) && p.accuracy > 1.5) || (Number.isFinite(p.macro_f1) && p.macro_f1 > 1.5),
  )
    ? 1
    : 100
  const displayPct = (v: number) =>
    Number.isFinite(v)
      ? (percentScale === 100 ? v * 100 : v).toFixed(1).replace('.', ',') + '%'
      : '—'

  const height = 236
  const narrow = width < 540
  const padL = narrow ? 46 : 56
  const padR = 16
  const padT = 26
  const padB = 34
  const plotW = Math.max(60, width - padL - padR)
  const plotH = Math.max(100, height - padT - padB)
  const right = padL + plotW
  const bottom = padT + plotH

  const eMin = points.length ? points[0].epoch : 0
  const eMax = points.length ? points[points.length - 1].epoch : 1
  const single = eMin === eMax
  const xAtE = (epoch: number) => (single ? padL + plotW / 2 : padL + ((epoch - eMin) / (eMax - eMin)) * plotW)

  const activeValues = points.map((p) => rawValue(p, metric, percentScale))
  const y = valueScale(activeValues, narrow ? 4 : 5, metric === 'loss')
  const yAt = (v: number) => padT + plotH - ((v - y.lo) / (y.hi - y.lo || 1)) * plotH

  const pts = points
    .map((p, i) => ({ x: xAtE(p.epoch), v: activeValues[i], y: yAt(activeValues[i]), p }))
    .filter((item) => Number.isFinite(item.v))

  const xTicks: number[] = []
  if (points.length) {
    if (single) xTicks.push(eMin)
    else {
      const n = Math.min(5, Math.max(2, Math.floor(plotW / 100) + 1))
      for (let i = 0; i < n; i++) {
        const v = Math.round(eMin + ((eMax - eMin) * i) / (n - 1))
        if (!xTicks.includes(v)) xTicks.push(v)
      }
    }
  }

  function move(e: ReactPointerEvent<SVGSVGElement>) {
    if (!points.length) return
    const rect = e.currentTarget.getBoundingClientRect()
    if (!rect.width) return
    const px = ((e.clientX - rect.left) / rect.width) * width
    if (px < padL - 14 || px > right + 14) {
      setHover(null)
      return
    }
    const ratio = Math.min(1, Math.max(0, (px - padL) / plotW))
    setHover(Math.round(ratio * (points.length - 1)))
  }

  const hasBest = Number.isFinite(bestEpoch) && bestEpoch > 0 && points.some((p) => p.epoch === bestEpoch)
  const bestX = hasBest ? xAtE(bestEpoch) : null
  const bestPoint = hasBest ? points.find((p) => p.epoch === bestEpoch) ?? null : null
  const bestValue = bestPoint ? rawValue(bestPoint, metric, percentScale) : NaN

  const hoverPoint = hover !== null && hover >= 0 && hover < points.length ? points[hover] : null
  const hoverX = hoverPoint ? xAtE(hoverPoint.epoch) : 0
  const hoverY = hoverPoint ? yAt(rawValue(hoverPoint, metric, percentScale)) : 0
  const tipClass = hoverX > padL + plotW * 0.62 ? 'news10-tip is-left' : 'news10-tip'

  const lineD = pts.map((item, i) => `${i ? 'L' : 'M'}${item.x.toFixed(1)} ${item.y.toFixed(1)}`).join(' ')
  const areaD =
    pts.length >= 2
      ? `${lineD} L${pts[pts.length - 1].x.toFixed(1)} ${bottom.toFixed(1)} L${pts[0].x.toFixed(1)} ${bottom.toFixed(1)} Z`
      : ''

  return (
    <div className="news10-history">
      <div className="news10-history-bar">
        <div className="news10-seg news10-seg-sm" role="group" aria-label="Показатель графика истории">
          {METRICS.map((item) => (
            <button
              key={item.key}
              type="button"
              className={item.key === metric ? 'is-active' : ''}
              aria-pressed={item.key === metric}
              onClick={() => setMetric(item.key)}
            >
              {item.label}
            </button>
          ))}
        </div>
        <span className="news10-history-legend">
          <i style={{ background: color }} />
          {meta.axis}
          {hasBest && (
            <>
              <i className="is-best" />
              лучшая эпоха {bestEpoch}
            </>
          )}
        </span>
      </div>
      <div className="news10-chart" ref={wrapRef}>
        <svg
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`График ${meta.label} по эпохам обучения`}
          onPointerMove={move}
          onPointerLeave={() => setHover(null)}
          onPointerDown={move}
        >
          <text x={padL} y={15} fontSize={11} fontWeight={550} fill="#7d8499">
            {meta.axis}
          </text>
          {y.ticks.map((tick) => (
            <g key={tick}>
              <line x1={padL} x2={right} y1={yAt(tick)} y2={yAt(tick)} stroke="#e7e9f1" strokeWidth={1} />
              <text x={padL - 7} y={yAt(tick) + 3.5} textAnchor="end" fontSize={10.5} fill="#7d8499">
                {formatTick(tick, y.step, percent)}
              </text>
            </g>
          ))}
          <line x1={padL} x2={right} y1={bottom} y2={bottom} stroke="#ccd1e0" strokeWidth={1} />
          {xTicks.map((tick) => (
            <text key={tick} x={xAtE(tick)} y={bottom + 18} textAnchor="middle" fontSize={11} fill="#5f667c">
              {tick}
            </text>
          ))}
          <text x={right} y={bottom + 31} textAnchor="end" fontSize={10} fill="#8a91a6">
            эпоха
          </text>

          {areaD && <path d={areaD} fill={color} opacity={0.08} />}
          {lineD && (
            <path d={lineD} fill="none" stroke={color} strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" />
          )}
          {pts.length > 0 &&
            pts.length <= 48 &&
            pts.map((item) => <circle key={item.p.epoch} cx={item.x} cy={item.y} r={2.3} fill={color} />)}

          {bestX !== null && (
            <g pointerEvents="none">
              <line x1={bestX} x2={bestX} y1={padT} y2={bottom} stroke="#f08a3c" strokeWidth={1.4} strokeDasharray="4 4" />
              <text
                x={bestX > right - 118 ? bestX - 6 : bestX + 6}
                y={padT + 10}
                textAnchor={bestX > right - 118 ? 'end' : 'start'}
                fontSize={10.5}
                fontWeight={600}
                fill="#c96d1d"
              >
                лучшая эпоха {bestEpoch}
              </text>
              {Number.isFinite(bestValue) && (
                <circle cx={bestX} cy={yAt(bestValue)} r={5} fill="white" stroke="#f08a3c" strokeWidth={2.2} />
              )}
            </g>
          )}

          {hoverPoint && hover !== null && (
            <g pointerEvents="none">
              <line x1={hoverX} x2={hoverX} y1={padT} y2={bottom} stroke="#8f96ad" strokeWidth={1} strokeDasharray="3 3" />
              {Number.isFinite(hoverY) && (
                <circle cx={hoverX} cy={hoverY} r={4} fill="white" stroke={color} strokeWidth={2.2} />
              )}
            </g>
          )}
        </svg>

        {hoverPoint && hover !== null && (
          <div className={tipClass} style={{ left: hoverX, top: padT + 6 }}>
            <b>Эпоха {hoverPoint.epoch}</b>
            <div className="news10-tip-row">
              <span>
                <i style={{ background: '#6847ee' }} />
                Loss
              </span>
              <b>{formatLoss(hoverPoint.loss)}</b>
            </div>
            <div className="news10-tip-row">
              <span>
                <i style={{ background: '#0e9f86' }} />
                Accuracy
              </span>
              <b>{displayPct(hoverPoint.accuracy)}</b>
            </div>
            <div className="news10-tip-row">
              <span>
                <i style={{ background: '#d97706' }} />
                Macro-F1
              </span>
              <b>{displayPct(hoverPoint.macro_f1)}</b>
            </div>
          </div>
        )}
      </div>
      <div className="news10-chart-foot">
        {hoverPoint ? (
          <>
            <b>Эпоха {hoverPoint.epoch}</b>
            <span>loss {formatLoss(hoverPoint.loss)}</span>
            <span>accuracy {displayPct(hoverPoint.accuracy)}</span>
            <span>macro-F1 {displayPct(hoverPoint.macro_f1)}</span>
          </>
        ) : (
          <span>Наведите курсор или коснитесь графика: эпоха, loss, accuracy и macro-F1.</span>
        )}
      </div>
    </div>
  )
}

export function ConfusionMatrix({
  metrics,
  classes,
  model,
  label,
}: {
  metrics: Metrics
  classes: string[]
  model: 'transformer' | 'tfidf'
  label?: string
}) {
  const rows = Array.isArray(metrics.confusion) ? metrics.confusion : []
  const hasMatrix = rows.length > 0 && rows.some((row) => Array.isArray(row) && row.length > 0)
  const title = label ?? (model === 'transformer' ? 'Transformer' : 'TF-IDF')
  return (
    <div className={`news10-cmat is-${model}`}>
      <div className="news10-cmat-head">
        <b>{title}</b>
        <span>
          accuracy {formatPct(metrics.accuracy)} · macro-F1 {formatPct(metrics.macro_f1)}
        </span>
      </div>
      {hasMatrix ? (
        <div className="news10-cmat-scroll">
          <table className="news10-cmat-table">
            <thead>
              <tr>
                <th scope="col" className="news10-cmat-corner">
                  факт \ прогноз
                </th>
                {classes.map((name, j) => (
                  <th key={j} scope="col" title={classRu(name)}>
                    {classShort(name)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {classes.map((rowName, i) => {
                const row = Array.isArray(rows[i]) ? rows[i] : []
                const rowMax = Math.max(1, ...row.filter((v) => Number.isFinite(v)))
                return (
                  <tr key={i}>
                    <th scope="row" title={classRu(rowName)}>
                      {classShort(rowName)}
                    </th>
                    {classes.map((colName, j) => {
                      const raw = row[j]
                      const value = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0
                      const ratio = Math.min(1, value / rowMax)
                      const diag = i === j
                      const cls = diag ? 'is-diag' : value > 0 ? 'is-err' : 'is-zero'
                      const bg = diag
                        ? `rgba(14, 159, 134, ${(0.1 + 0.4 * ratio).toFixed(3)})`
                        : value > 0
                          ? `rgba(214, 86, 54, ${(0.06 + 0.28 * ratio).toFixed(3)})`
                          : undefined
                      return (
                        <td
                          key={j}
                          className={cls}
                          style={bg ? { background: bg } : undefined}
                          title={`Факт: ${classRu(rowName)} → прогноз: ${classRu(colName)}: ${formatInt(value)}`}
                        >
                          {formatInt(value)}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="news10-cmat-empty">Матрица ошибок недоступна.</div>
      )}
    </div>
  )
}
