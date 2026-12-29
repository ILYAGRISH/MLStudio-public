import { useEffect, useId, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'

export type ForecastCell = 'rnn' | 'gru' | 'lstm'
export type ForecastHidden = 4 | 8 | 16 | 32 | 64
export type ForecastWindow = 3 | 6 | 12 | 18 | 24
export type ForecastConfig = {
  architecture: 'forecast'
  cell: ForecastCell
  hidden: ForecastHidden
  window: ForecastWindow
  epochs: number
  rate: number
  seed: number
  log: boolean
  detrend: boolean
}
export type RunStatus = 'running' | 'testing' | 'done' | 'error' | 'cancelled'
export type HistoryPoint = { epoch: number; train_loss: number; val_rmse: number }
export type ValidationResult = {
  actual: number[]
  forced: number[]
  rolling: number[]
  seasonal: number[]
  forced_rmse: number
  rolling_rmse: number
  seasonal_rmse: number
}
export type TestResult = {
  actual: number[]
  rolling: number[]
  seasonal: number[]
  rolling_rmse: number
  seasonal_rmse: number
}
export type ForecastResult = {
  device: 'cpu'
  history: HistoryPoint[]
  best_epoch: number
  params: number
  validation: ValidationResult
  test: TestResult | null
}
export type ForecastRun = {
  id: string
  config: ForecastConfig
  created: string
  status: RunStatus
  error: string
  checkpoint: boolean
  result: ForecastResult | null
}
export type ForecastBusy = { href: string; title: string }
export type ForecastState = {
  ready: boolean
  reason: string
  series: number[]
  busy: ForecastBusy | null
  runs: ForecastRun[]
}

export type ChartLine = {
  key: string
  label: string
  color: string
  width?: number
  dash?: string
  start: number
  values: number[]
  area?: boolean
}
export type ChartBand = {
  from: number
  to: number
  label: string
  short?: string
  sub?: string
  tone: 'train' | 'val' | 'test' | 'locked'
}

const MONTHS_SHORT = ['янв', 'фев', 'мар', 'апр', 'май', 'июн', 'июл', 'авг', 'сен', 'окт', 'ноя', 'дек']
const MONTHS_FULL = [
  'январь',
  'февраль',
  'март',
  'апрель',
  'май',
  'июнь',
  'июль',
  'август',
  'сентябрь',
  'октябрь',
  'ноябрь',
  'декабрь',
]
const monthOf = (m: number) => ((m % 12) + 12) % 12
const yearOf = (m: number) => 1949 + Math.floor(m / 12)
export const monthShort = (m: number) => `${MONTHS_SHORT[monthOf(m)]} ${yearOf(m)}`
export const monthFull = (m: number) => `${MONTHS_FULL[monthOf(m)]} ${yearOf(m)}`

function useWidth() {
  const ref = useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = useState(720)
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

function valueScale(values: number[], count: number) {
  const finite = values.filter((v) => Number.isFinite(v))
  if (!finite.length) return niceScale(0, 1, count)
  let min = Infinity
  let max = -Infinity
  for (const v of finite) {
    if (v < min) min = v
    if (v > max) max = v
  }
  const pad = (max - min || Math.abs(max) || 1) * 0.07
  const lo = min >= 0 ? Math.max(0, min - pad) : min - pad
  return niceScale(lo, max + pad, count)
}

function formatTick(v: number, step: number) {
  const abs = Math.abs(step)
  const digits =
    abs >= 1 ? (Number.isInteger(Number(step.toPrecision(6))) ? 0 : 1) : abs >= 0.1 ? 1 : abs >= 0.01 ? 2 : abs >= 0.001 ? 3 : 4
  return v.toLocaleString('ru-RU', { minimumFractionDigits: 0, maximumFractionDigits: digits })
}

const fmtValue = (v: number, digits = 1) =>
  Number.isFinite(v) ? v.toLocaleString('ru-RU', { minimumFractionDigits: digits, maximumFractionDigits: digits }) : '—'

export function MonthChart({
  lines,
  start,
  end,
  height = 380,
  bands = [],
  yLabel = 'тыс. пассажиров',
  note,
  emptyText = 'Нет данных для отображения',
}: {
  lines: ChartLine[]
  start: number
  end: number
  height?: number
  bands?: ChartBand[]
  yLabel?: string
  note?: (month: number) => string | null
  emptyText?: string
}) {
  const [wrapRef, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const rawId = useId()
  const uid = rawId.replace(/[^a-zA-Z0-9_-]/g, '')
  const hatchId = `fc9hatch-${uid}`
  const clipId = `fc9clip-${uid}`

  const total = Math.max(1, end - start + 1)
  const narrow = width < 560
  const padL = narrow ? 34 : 48
  const padR = narrow ? 8 : 16
  const padT = 42
  const padB = 34
  const plotW = Math.max(60, width - padL - padR)
  const plotH = Math.max(120, height - padT - padB)
  const slot = plotW / total
  const right = padL + plotW
  const bottom = padT + plotH
  const xAt = (m: number) => padL + (m - start + 0.5) * slot
  const bxAt = (m: number) => padL + (m - start) * slot

  const values = useMemo(() => {
    const list: number[] = []
    for (const line of lines) {
      for (let j = 0; j < line.values.length; j++) {
        const m = line.start + j
        if (m >= start && m <= end) list.push(line.values[j])
      }
    }
    return list
  }, [lines, start, end])
  const y = useMemo(() => valueScale(values, narrow ? 4 : 5), [values, narrow])
  const yAt = (v: number) => padT + plotH - ((v - y.lo) / (y.hi - y.lo || 1)) * plotH

  function valueAt(line: ChartLine, m: number): number | undefined {
    const idx = m - line.start
    if (idx < 0 || idx >= line.values.length) return undefined
    const v = line.values[idx]
    return Number.isFinite(v) ? v : undefined
  }

  function visiblePoints(line: ChartLine) {
    const pts: { x: number; y: number }[] = []
    for (let j = 0; j < line.values.length; j++) {
      const m = line.start + j
      if (m < start || m > end) continue
      const v = line.values[j]
      if (!Number.isFinite(v)) continue
      pts.push({ x: xAt(m), y: yAt(v) })
    }
    return pts
  }

  const hasData = values.some((v) => Number.isFinite(v))

  const yearPx = slot * 12
  const yearStep = yearPx >= 46 ? 1 : yearPx >= 24 ? 2 : 3
  const firstYear = 1949 + Math.floor(start / 12)
  const lastYear = 1949 + Math.floor(end / 12)
  const years: { year: number; x: number }[] = []
  for (let yr = firstYear; yr <= lastYear; yr++) {
    if ((yr - firstYear) % yearStep !== 0) continue
    const cx = padL + (((yr - 1949) * 12 + 6 - start) / total) * plotW
    years.push({ year: yr, x: Math.min(right - 16, Math.max(padL + 16, cx)) })
  }

  function move(e: ReactPointerEvent<SVGSVGElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    if (!rect.width) return
    const px = ((e.clientX - rect.left) / rect.width) * width
    if (px < padL - slot * 0.5 || px > right + slot * 0.5) {
      setHover(null)
      return
    }
    const m = Math.max(start, Math.min(end, start + Math.floor((px - padL) / slot)))
    setHover(m)
  }

  const hoverRows =
    hover === null
      ? []
      : lines
          .map((line) => ({ line, value: valueAt(line, hover) }))
          .filter((row): row is { line: ChartLine; value: number } => row.value !== undefined)
  const hoverNote = hover !== null && note ? note(hover) : null
  const tipLeft = hover !== null ? xAt(hover) : 0
  const tipClass = tipLeft > padL + plotW * 0.62 ? 'fc9-tip is-left' : 'fc9-tip'

  return (
    <div className="fc9-chart" ref={wrapRef}>
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${yLabel}: ${monthShort(start)} — ${monthShort(end)}`}
        onPointerMove={move}
        onPointerLeave={() => setHover(null)}
        onPointerDown={move}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={padL} y={padT} width={plotW} height={plotH} />
          </clipPath>
          <pattern id={hatchId} width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="9" height="9" fill="#fdf4e8" />
            <line x1="0" y1="0" x2="0" y2="9" stroke="#f2d5ae" strokeWidth="2.5" />
          </pattern>
        </defs>

        {bands.map((band, i) => {
          const x1 = bxAt(Math.max(start, band.from))
          const x2 = bxAt(Math.min(end + 1, band.to))
          const w = x2 - x1
          if (w <= 0) return null
          const fill =
            band.tone === 'locked'
              ? `url(#${hatchId})`
              : band.tone === 'val'
                ? '#effaf6'
                : band.tone === 'test'
                  ? '#fff6ea'
                  : '#f5f4ff'
          const color =
            band.tone === 'locked'
              ? '#9a5a14'
              : band.tone === 'test'
                ? '#a2611b'
                : band.tone === 'val'
                  ? '#0c806b'
                  : '#4a3bb8'
          const center = x1 + w / 2
          const label = w >= 66 ? band.label : (band.short ?? band.label)
          const showSub = w >= 104 && Boolean(band.sub)
          return (
            <g key={`${band.from}-${band.to}-${i}`}>
              <rect x={x1} y={padT} width={w} height={plotH} fill={fill} />
              {i > 0 && (
                <line x1={x1} x2={x1} y1={padT} y2={bottom} stroke="#cbd0e0" strokeWidth={1} strokeDasharray="4 4" />
              )}
              <text x={center} y={padT + 16} textAnchor="middle" fontSize={11} fontWeight={650} fill={color}>
                {label}
              </text>
              {showSub && (
                <text x={center} y={padT + 29} textAnchor="middle" fontSize={10.5} fill="#7a8298">
                  {band.sub}
                </text>
              )}
              {band.tone === 'locked' && w >= 42 && (
                <>
                  {w >= 72 && (
                    <text x={center} y={padT + plotH / 2 - 3} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="#9a5a14">
                      1959–1960
                    </text>
                  )}
                  <text
                    x={center}
                    y={padT + plotH / 2 + (w >= 72 ? 13 : 4)}
                    textAnchor="middle"
                    fontSize={w >= 78 ? 10.5 : 10}
                    fill="#ad7638"
                  >
                    {w >= 78 ? 'скрыт до теста' : 'скрыт'}
                  </text>
                </>
              )}
            </g>
          )
        })}

        {y.ticks.map((tick) => (
          <g key={tick}>
            <line x1={padL} x2={right} y1={yAt(tick)} y2={yAt(tick)} stroke="#e7e9f1" strokeWidth={1} />
            <text x={padL - 7} y={yAt(tick) + 3.5} textAnchor="end" fontSize={10.5} fill="#7d8499">
              {formatTick(tick, y.step)}
            </text>
          </g>
        ))}
        <text x={padL} y={17} textAnchor="start" fontSize={11} fontWeight={550} fill="#7d8499">
          {yLabel}
        </text>

        <line x1={padL} x2={right} y1={bottom} y2={bottom} stroke="#ccd1e0" strokeWidth={1} />
        {years.map(({ year, x }) => (
          <g key={year}>
            <line x1={x} x2={x} y1={bottom} y2={bottom + 4} stroke="#ccd1e0" strokeWidth={1} />
            <text x={x} y={bottom + 17} textAnchor="middle" fontSize={11} fontWeight={500} fill="#5f667c">
              {year}
            </text>
          </g>
        ))}

        <g clipPath={`url(#${clipId})`}>
          {lines.map((line) => {
            if (!line.area) return null
            const pts = visiblePoints(line)
            if (pts.length < 2) return null
            const d =
              `M${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)} ` +
              pts
                .slice(1)
                .map((p) => `L${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
                .join(' ') +
              ` L${pts[pts.length - 1].x.toFixed(1)} ${bottom.toFixed(1)} L${pts[0].x.toFixed(1)} ${bottom.toFixed(1)} Z`
            return <path key={`area-${line.key}`} d={d} fill={line.color} opacity={0.07} />
          })}
          {lines.map((line) => {
            const pts = visiblePoints(line)
            if (!pts.length) return null
            const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
            return (
              <path
                key={line.key}
                d={d}
                fill="none"
                stroke={line.color}
                strokeWidth={line.width ?? 2.1}
                strokeDasharray={line.dash}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )
          })}
        </g>

        {!hasData && (
          <text x={padL + plotW / 2} y={padT + plotH / 2} textAnchor="middle" fontSize={13} fill="#858ca2">
            {emptyText}
          </text>
        )}

        {hover !== null && (
          <g pointerEvents="none">
            <line x1={xAt(hover)} x2={xAt(hover)} y1={padT} y2={bottom} stroke="#8f96ad" strokeWidth={1} strokeDasharray="3 3" />
            {hoverRows.map(({ line, value }) => (
              <circle
                key={line.key}
                cx={xAt(hover)}
                cy={yAt(value)}
                r={4}
                fill="white"
                stroke={line.color}
                strokeWidth={2.2}
              />
            ))}
          </g>
        )}
      </svg>

      {hover !== null && (hoverRows.length > 0 || hoverNote) && (
        <div className={tipClass} style={{ left: tipLeft, top: padT + 8 }}>
          <b>
            {monthFull(hover)} <span>тыс.</span>
          </b>
          {hoverRows.map(({ line, value }) => (
            <div key={line.key} className="fc9-tip-row">
              <span>
                <i style={{ background: line.color }} />
                {line.label}
              </span>
              <b>{fmtValue(value)}</b>
            </div>
          ))}
          {hoverNote && <div className="fc9-tip-note">{hoverNote}</div>}
          {hoverRows.length === 0 && !hoverNote && <div className="fc9-tip-empty">Нет данных за этот месяц</div>}
        </div>
      )}
    </div>
  )
}

export function HistoryChart({ history, bestEpoch }: { history: HistoryPoint[]; bestEpoch: number }) {
  const [metric, setMetric] = useState<'val' | 'train'>('val')
  const [wrapRef, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)

  const points = useMemo(
    () =>
      history
        .filter((p) => p && Number.isFinite(p.epoch))
        .map((p) => ({
          epoch: p.epoch,
          train: Number.isFinite(p.train_loss) ? p.train_loss : NaN,
          val: Number.isFinite(p.val_rmse) ? p.val_rmse : NaN,
        }))
        .sort((a, b) => a.epoch - b.epoch),
    [history],
  )

  const height = 236
  const narrow = width < 540
  const padL = narrow ? 38 : 50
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

  const activeValues = points.map((p) => (metric === 'val' ? p.val : p.train))
  const y = useMemo(() => valueScale(activeValues, narrow ? 4 : 5), [activeValues, narrow])
  const yAt = (v: number) => padT + plotH - ((v - y.lo) / (y.hi - y.lo || 1)) * plotH

  const pts = points
    .map((p, i) => {
      const v = activeValues[i]
      return { x: xAtE(p.epoch), v, y: yAt(v), p }
    })
    .filter((item) => Number.isFinite(item.v))

  const color = metric === 'val' ? '#0e9f86' : '#6847ee'
  const unit = metric === 'val' ? 'Val RMSE, тыс.' : 'Train MSE'

  const xTicks: number[] = []
  if (points.length) {
    if (single) xTicks.push(eMin)
    else {
      const n = Math.min(5, Math.max(2, Math.floor(plotW / 110) + 1))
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
    if (px < padL - 12 || px > right + 12) {
      setHover(null)
      return
    }
    const ratio = Math.min(1, Math.max(0, (px - padL) / plotW))
    setHover(Math.round(ratio * (points.length - 1)))
  }

  const bestX = Number.isFinite(bestEpoch) && points.length ? xAtE(bestEpoch) : null
  const bestVisible = bestX !== null && bestX >= padL - 1 && bestX <= right + 1
  const bestPoint = points.find((p) => p.epoch === bestEpoch)
  const bestValue = bestPoint ? (metric === 'val' ? bestPoint.val : bestPoint.train) : NaN

  const hoverPoint = hover !== null ? points[hover] : null
  const hoverX = hoverPoint ? xAtE(hoverPoint.epoch) : 0
  const tipClass = hoverX > padL + plotW * 0.64 ? 'fc9-tip is-left' : 'fc9-tip'
  const hoverY = hoverPoint ? yAt(metric === 'val' ? hoverPoint.val : hoverPoint.train) : 0
  const lineD = pts.map((item, i) => `${i ? 'L' : 'M'}${item.x.toFixed(1)} ${item.y.toFixed(1)}`).join(' ')
  const areaD =
    pts.length >= 2
      ? `${lineD} L${pts[pts.length - 1].x.toFixed(1)} ${bottom.toFixed(1)} L${pts[0].x.toFixed(1)} ${bottom.toFixed(1)} Z`
      : ''

  return (
    <div className="fc9-history">
      <div className="fc9-history-bar">
        <div className="fc9-seg fc9-seg-sm" role="group" aria-label="Показатель кривой">
          <button type="button" className={metric === 'val' ? 'is-active' : ''} onClick={() => setMetric('val')}>
            Val RMSE
          </button>
          <button type="button" className={metric === 'train' ? 'is-active' : ''} onClick={() => setMetric('train')}>
            Train MSE
          </button>
        </div>
        <span className="fc9-history-legend">
          <i style={{ background: color }} />
          {unit}
          {bestVisible && (
            <>
              <i className="is-best" />
              лучшая эпоха {bestEpoch}
            </>
          )}
        </span>
      </div>
      <div className="fc9-chart" ref={wrapRef}>
        <svg
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Кривая ${unit} по эпохам`}
          onPointerMove={move}
          onPointerLeave={() => setHover(null)}
          onPointerDown={move}
        >
          <text x={padL} y={15} fontSize={11} fontWeight={550} fill="#7d8499">
            {unit}
          </text>
          {y.ticks.map((tick) => (
            <g key={tick}>
              <line x1={padL} x2={right} y1={yAt(tick)} y2={yAt(tick)} stroke="#e7e9f1" strokeWidth={1} />
              <text x={padL - 7} y={yAt(tick) + 3.5} textAnchor="end" fontSize={10.5} fill="#7d8499">
                {formatTick(tick, y.step)}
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
          {pts.length > 0 && pts.length <= 48 &&
            pts.map((item) => <circle key={item.p.epoch} cx={item.x} cy={item.y} r={2.3} fill={color} />)}

          {bestVisible && bestX !== null && (
            <g pointerEvents="none">
              <line x1={bestX} x2={bestX} y1={padT} y2={bottom} stroke="#f08a3c" strokeWidth={1.4} strokeDasharray="4 4" />
              <text
                x={bestX > right - 120 ? bestX - 6 : bestX + 6}
                y={padT + 10}
                textAnchor={bestX > right - 120 ? 'end' : 'start'}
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
              <line
                x1={hoverX}
                x2={hoverX}
                y1={padT}
                y2={bottom}
                stroke="#8f96ad"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              {Number.isFinite(hoverY) && (
                <circle cx={hoverX} cy={hoverY} r={4} fill="white" stroke={color} strokeWidth={2.2} />
              )}
            </g>
          )}
        </svg>

        {hoverPoint && hover !== null && (
          <div className={tipClass} style={{ left: hoverX, top: padT + 6 }}>
            <b>Эпоха {hoverPoint.epoch}</b>
            <div className="fc9-tip-row">
              <span>
                <i style={{ background: '#0e9f86' }} />
                Val RMSE
              </span>
              <b>{fmtValue(hoverPoint.val, 2)}</b>
            </div>
            <div className="fc9-tip-row">
              <span>
                <i style={{ background: '#6847ee' }} />
                Train MSE
              </span>
              <b>{Number.isFinite(hoverPoint.train) ? fmtValue(hoverPoint.train, hoverPoint.train >= 1 ? 3 : 4) : '—'}</b>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
