import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import {
  Activity,
  BookOpen,
  ChartLine,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleCheck,
  Dices,
  History,
  Info,
  LoaderCircle,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Route,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Square,
  TrendingUp,
  TriangleAlert,
} from 'lucide-react'
import { api } from './api'
import {
  RUN_TOOLS,
  RunNotFound,
  currentRunRequest,
  resolveRequestedRun,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './reinforcement.css'

/* ───────────────────────── helpers ───────────────────────── */

function errorText(error: unknown): string {
  if (error instanceof Error && error.message) return error.message
  if (typeof error === 'string' && error) return error
  return 'Не удалось выполнить запрос. Попробуйте ещё раз.'
}

const finiteOr = (value: unknown, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value))

function fmt(value: number | null | undefined, digits = 3): string {
  if (value == null || !Number.isFinite(value)) return '—'
  const abs = Math.abs(value)
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e6)) return value.toExponential(2).replace('.', ',')
  return value.toLocaleString('ru-RU', { maximumFractionDigits: digits })
}

function fmtInt(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return Math.round(value).toLocaleString('ru-RU')
}

function pct(share: number, digits = 1): string {
  if (!Number.isFinite(share)) return '—'
  return (share * 100).toLocaleString('ru-RU', { maximumFractionDigits: digits }) + '%'
}

function plural(n: number, one: string, few: string, many: string): string {
  const abs = Math.abs(Math.trunc(n))
  const mod100 = abs % 100
  const mod10 = abs % 10
  if (mod100 > 10 && mod100 < 20) return many
  if (mod10 > 1 && mod10 < 5) return few
  if (mod10 === 1) return one
  return many
}

function formatDate(iso?: string): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

const shortId = (id: string) => (id.length > 10 ? id.slice(0, 8) + '…' : id)

function useElementWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const measure = () => {
      const next = Math.round(element.getBoundingClientRect().width)
      setWidth((prev) => (prev === next ? prev : next))
    }
    measure()
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', measure)
      return () => window.removeEventListener('resize', measure)
    }
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

function useStableId(prefix: string): string {
  return prefix + useId().replace(/[^a-zA-Z0-9_-]/g, '')
}

/* ───────────────────────── ticks & formatting ───────────────────────── */

type TickScale = { min: number; max: number; ticks: number[]; step: number }

function buildTicks(lo: number, hi: number, intervals = 5): TickScale {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    return { min: 0, max: 1, ticks: [0, 0.5, 1], step: 0.5 }
  }
  let a = Math.min(lo, hi)
  let b = Math.max(lo, hi)
  if (a === b) {
    const pad = Math.abs(a) > 1e-9 ? Math.abs(a) * 0.2 : 1
    a -= pad
    b += pad
  }
  const count = Math.max(1, Math.round(intervals))
  const raw = (b - a) / count
  const magnitude = Math.pow(10, Math.floor(Math.log10(raw)))
  const normalized = raw / magnitude
  const step = (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 2.5 ? 2.5 : normalized <= 5 ? 5 : 10) * magnitude
  const min = Math.floor(a / step + 1e-9) * step
  const max = Math.ceil(b / step - 1e-9) * step
  const countTicks = Math.min(40, Math.max(1, Math.round((max - min) / step)))
  const ticks: number[] = []
  for (let i = 0; i <= countTicks; i++) {
    const value = Number((min + i * step).toPrecision(12))
    ticks.push(Object.is(value, -0) ? 0 : value)
  }
  return { min, max, ticks, step }
}

function stepDecimals(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 0
  const text = step.toFixed(10).replace(/0+$/, '')
  const dot = text.indexOf('.')
  return dot < 0 ? 0 : text.length - dot - 1
}

const compactNumber = new Intl.NumberFormat('ru-RU', { notation: 'compact', maximumFractionDigits: 1 })

function formatTick(value: number, step: number): string {
  const cleanValue = Object.is(value, -0) ? 0 : value
  if (Math.abs(cleanValue) >= 100000) return compactNumber.format(cleanValue)
  const decimals = stepDecimals(step)
  return cleanValue.toLocaleString('ru-RU', {
    maximumFractionDigits: decimals,
    minimumFractionDigits: step < 1 ? decimals : 0,
  })
}

function xTicks(xMin: number, xMax: number, target: number): { ticks: number[]; step: number } {
  const count = Math.max(2, Math.round(target))
  if (Number.isInteger(xMin) && Number.isInteger(xMax) && xMax > xMin) {
    const raw = (xMax - xMin) / count
    const magnitude = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-9))))
    const candidates = [1, 2, 5, 10]
      .map((multiple) => multiple * magnitude)
      .filter((candidate) => candidate >= 1)
    if (!candidates.length) candidates.push(1)
    const distance = (candidate: number) => Math.abs(Math.log(candidate / Math.max(raw, 1e-9)))
    candidates.sort((a, b) => distance(a) - distance(b))
    const build = (step: number) => {
      const first = Math.ceil(xMin / step - 1e-9) * step
      const list: number[] = []
      for (let value = first; value <= xMax + 1e-9 && list.length < 30; value += step) {
        const rounded = Number(value.toPrecision(12))
        list.push(Object.is(rounded, -0) ? 0 : rounded)
      }
      return list
    }
    let step = candidates[0]
    let ticks = build(step)
    if (ticks.length > count + 3) {
      const larger = candidates.find((candidate) => candidate > step)
      if (larger) {
        step = larger
        ticks = build(step)
      }
    }
    if (ticks.length) return { ticks, step }
  }
  const scale = buildTicks(xMin, xMax, count)
  const eps = (xMax - xMin) * 1e-6 + 1e-12
  const ticks = scale.ticks.filter((tick) => tick >= xMin - eps && tick <= xMax + eps)
  return { ticks: ticks.length ? ticks : [xMin, xMax], step: scale.step }
}

function nearestIndex(points: [number, number][], target: number): number {
  let lo = 0
  let hi = points.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (points[mid][0] < target) lo = mid + 1
    else hi = mid
  }
  if (lo > 0 && Math.abs(points[lo - 1][0] - target) <= Math.abs(points[lo][0] - target)) return lo - 1
  return lo
}

/* ───────────────────────── shared UI ───────────────────────── */

function Spinner({ size = 16 }: { size?: number }) {
  return <LoaderCircle className="rl-spin" size={size} aria-hidden="true" />
}

function Loading({ label }: { label: string }) {
  return (
    <div className="rl-loading" role="status" aria-live="polite">
      <Spinner size={19} /> {label}
    </div>
  )
}

function Alert({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rl-alert" role="alert">
      <TriangleAlert size={17} aria-hidden="true" />
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="secondary" onClick={onRetry}>
          <RefreshCw size={14} aria-hidden="true" /> Повторить
        </button>
      )}
    </div>
  )
}

function RangeField({
  id,
  label,
  value,
  min,
  max,
  step,
  display,
  hint,
  ends,
  disabled,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  display: string
  hint?: string
  ends?: string
  disabled?: boolean
  onChange: (value: number) => void
}) {
  return (
    <div className="rl-field">
      <div className="rl-field-head">
        <label htmlFor={id}>{label}</label>
        <output className="rl-value" htmlFor={id}>
          {display}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {(hint || ends) && (
        <div className="rl-field-foot">
          {hint ? <small>{hint}</small> : <span />}
          {ends && <small className="rl-ends">{ends}</small>}
        </div>
      )}
    </div>
  )
}

function Segmented<K extends string>({
  label,
  value,
  options,
  onChange,
  disabled,
}: {
  label: string
  value: K
  options: { key: K; label: string; hint?: string }[]
  onChange: (key: K) => void
  disabled?: boolean
}) {
  return (
    <fieldset className="rl-fieldset" disabled={disabled}>
      <legend>{label}</legend>
      <div className="rl-segmented" role="group" aria-label={label}>
        {options.map((option) => (
          <button
            key={option.key}
            type="button"
            className="rl-seg"
            aria-pressed={value === option.key}
            title={option.hint}
            onClick={() => onChange(option.key)}
          >
            {option.label}
          </button>
        ))}
      </div>
    </fieldset>
  )
}

/* ───────────────────────── line chart ───────────────────────── */

type ChartSeries = {
  id: string
  label: string
  color: string
  points: [number, number][]
  width?: number
  dash?: string
  opacity?: number
  kind?: 'line' | 'dots'
  digits?: number
}

function MultiLineChart({
  series,
  ariaLabel,
  xMin: xMinProp,
  xMax: xMaxProp,
  includeZero = false,
  height,
  xTitle,
  yTitle,
  readoutTitle,
  primaryId,
  emptyText,
  hintText,
  digits = 3,
}: {
  series: ChartSeries[]
  ariaLabel: string
  xMin?: number
  xMax?: number
  includeZero?: boolean
  height?: number
  xTitle?: string
  yTitle?: string
  readoutTitle?: (x: number) => string
  primaryId?: string
  emptyText?: string
  hintText?: string
  digits?: number
}) {
  const [wrapRef, measured] = useElementWidth<HTMLDivElement>()
  const [hoverX, setHoverX] = useState<number | null>(null)
  const clipId = useStableId('rl-clip-')
  const width = Math.max(270, measured || 640)
  const compact = width < 460
  const chartHeight = height ?? (compact ? 232 : 272)

  const clean = useMemo(
    () =>
      series.map((item) => ({
        ...item,
        points: item.points
          .filter((point) => Number.isFinite(point[0]) && Number.isFinite(point[1]))
          .slice()
          .sort((a, b) => a[0] - b[0]),
      })),
    [series],
  )

  const allPoints = clean.flatMap((item) => item.points)
  const hasData = allPoints.length > 0

  let dataMinX = Infinity
  let dataMaxX = -Infinity
  let dataMinY = Infinity
  let dataMaxY = -Infinity
  for (const point of allPoints) {
    if (point[0] < dataMinX) dataMinX = point[0]
    if (point[0] > dataMaxX) dataMaxX = point[0]
    if (point[1] < dataMinY) dataMinY = point[1]
    if (point[1] > dataMaxY) dataMaxY = point[1]
  }

  let xMin = xMinProp ?? (hasData ? dataMinX : 0)
  let xMax = xMaxProp ?? (hasData ? dataMaxX : 1)
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) {
    xMin = 0
    xMax = 1
  }
  if (xMin > xMax) [xMin, xMax] = [xMax, xMin]
  if (xMin === xMax) {
    const pad = Number.isInteger(xMin) && Math.abs(xMin) >= 1 ? 1 : 0.5
    xMin -= pad
    xMax += pad
  }

  let yLo = hasData ? dataMinY : 0
  let yHi = hasData ? dataMaxY : 1
  if (includeZero) {
    yLo = Math.min(yLo, 0)
    yHi = Math.max(yHi, 0)
  }
  const rawSpan = yHi - yLo
  const span = rawSpan > 0 ? rawSpan : Math.max(Math.abs(yHi) * 0.2, Math.abs(yLo) * 0.2, 1)
  let yA: number
  let yB: number
  if (yLo === yHi) {
    if (includeZero) {
      yA = Math.min(yLo, 0)
      yB = yA + 1
    } else {
      yA = yLo - span * 0.35
      yB = yHi + span * 0.35
    }
  } else {
    yA = includeZero ? Math.min(yLo, 0) : yLo - span * 0.06
    yB = includeZero ? Math.max(yHi, 0) + span * 0.07 : yHi + span * 0.06
  }
  const yScale = buildTicks(yA, yB, compact ? 4 : 5)

  const margin = { top: 20, right: 16, bottom: xTitle ? 42 : 30, left: compact ? 44 : 54 }
  const plotW = Math.max(40, width - margin.left - margin.right)
  const plotH = Math.max(40, chartHeight - margin.top - margin.bottom)
  const sx = (x: number) => margin.left + ((x - xMin) / (xMax - xMin)) * plotW
  const sy = (y: number) => margin.top + ((yScale.max - y) / (yScale.max - yScale.min)) * plotH
  const xInfo = xTicks(xMin, xMax, Math.max(2, Math.floor(plotW / (compact ? 68 : 92))))

  const primary =
    clean.find((item) => item.id === primaryId && item.points.length) ?? clean.find((item) => item.points.length)
  const hover = useMemo(() => {
    if (hoverX === null || !primary || !primary.points.length) return null
    const nearest = primary.points[nearestIndex(primary.points, hoverX)]
    const x = nearest[0]
    const tolerance = Math.max(1e-9, (xMax - xMin) * 1e-6)
    const values = new Map<string, number>()
    for (const item of clean) {
      if (!item.points.length) continue
      const point = item.points[nearestIndex(item.points, x)]
      if (Math.abs(point[0] - x) <= tolerance) values.set(item.id, point[1])
    }
    return { x, values }
  }, [hoverX, primary, clean, xMin, xMax])

  const readoutItems = hover
    ? clean
        .filter((item) => hover.values.has(item.id))
        .map((item) => ({ series: item, value: hover.values.get(item.id) as number }))
    : []

  function handlePointer(e: ReactPointerEvent<SVGSVGElement>) {
    if (e.pointerType === 'touch' && e.buttons === 0) return
    const rect = e.currentTarget.getBoundingClientRect()
    if (!rect.width) return
    const localX = (e.clientX - rect.left) * (width / rect.width)
    if (localX < margin.left || localX > margin.left + plotW) {
      setHoverX(null)
      return
    }
    const ratio = clamp((localX - margin.left) / plotW, 0, 1)
    setHoverX(xMin + ratio * (xMax - xMin))
  }

  return (
    <div className="rl-chart-wrap" ref={wrapRef}>
      {hasData && (
        <div className={`rl-readout${hover ? '' : ' is-empty'}`}>
          {hover ? (
            <>
              <b>{readoutTitle ? readoutTitle(hover.x) : fmt(hover.x, 0)}</b>
              {readoutItems.map(({ series: item, value }) => (
                <span key={item.id}>
                  <i style={{ background: item.color }} aria-hidden="true" />
                  {item.label}: <b>{fmt(value, item.digits ?? digits)}</b>
                </span>
              ))}
            </>
          ) : (
            hintText ?? 'Наведите курсор на график, чтобы увидеть значения в точке.'
          )}
        </div>
      )}
      {!hasData ? (
        <div className="rl-chart-empty" style={{ minHeight: chartHeight }}>
          {emptyText ?? 'Нет данных для построения графика.'}
        </div>
      ) : (
        <svg
          className="rl-chart-svg"
          width={width}
          height={chartHeight}
          viewBox={`0 0 ${width} ${chartHeight}`}
          role="img"
          aria-label={ariaLabel}
          onPointerMove={handlePointer}
          onPointerDown={handlePointer}
          onPointerLeave={() => setHoverX(null)}
          onPointerCancel={() => setHoverX(null)}
        >
          <title>{ariaLabel}</title>
          <defs>
            <clipPath id={clipId}>
              <rect x={margin.left} y={margin.top} width={plotW} height={plotH} />
            </clipPath>
          </defs>

          {yScale.ticks.map((tick) => {
            const y = sy(tick)
            return (
              <g key={`y-${tick}`}>
                <line x1={margin.left} x2={margin.left + plotW} y1={y} y2={y} stroke="#edf0f6" strokeWidth={1} />
                <text x={margin.left - 8} y={y + 4} textAnchor="end">
                  {formatTick(tick, yScale.step)}
                </text>
              </g>
            )
          })}
          {xInfo.ticks.map((tick) => {
            const x = sx(tick)
            return (
              <g key={`x-${tick}`}>
                <line x1={x} x2={x} y1={margin.top} y2={margin.top + plotH} stroke="#f2f4f9" strokeWidth={1} />
                <text x={x} y={margin.top + plotH + 18} textAnchor="middle">
                  {formatTick(tick, xInfo.step)}
                </text>
              </g>
            )
          })}

          <line
            x1={margin.left}
            x2={margin.left}
            y1={margin.top}
            y2={margin.top + plotH}
            stroke="#d9deea"
            strokeWidth={1}
          />
          <line
            x1={margin.left}
            x2={margin.left + plotW}
            y1={margin.top + plotH}
            y2={margin.top + plotH}
            stroke="#d9deea"
            strokeWidth={1}
          />
          {yScale.min < 0 && yScale.max > 0 && (
            <line
              x1={margin.left}
              x2={margin.left + plotW}
              y1={sy(0)}
              y2={sy(0)}
              stroke="#c8cfe0"
              strokeWidth={1}
            />
          )}
          {yTitle && (
            <text x={margin.left} y={12} className="rl-axis-title">
              {yTitle}
            </text>
          )}
          {xTitle && (
            <text x={margin.left + plotW} y={chartHeight - 4} textAnchor="end" className="rl-axis-title">
              {xTitle}
            </text>
          )}

          <g clipPath={`url(#${clipId})`}>
            {clean.map((item) => {
              if (!item.points.length) return null
              if (item.kind === 'dots') {
                return item.points.map((point, index) => (
                  <circle
                    key={`${item.id}-${index}`}
                    cx={sx(point[0])}
                    cy={sy(point[1])}
                    r={4}
                    fill={item.color}
                    stroke="white"
                    strokeWidth={1.4}
                    opacity={item.opacity ?? 1}
                  />
                ))
              }
              if (item.points.length === 1) {
                return (
                  <circle
                    key={item.id}
                    cx={sx(item.points[0][0])}
                    cy={sy(item.points[0][1])}
                    r={3.6}
                    fill={item.color}
                    opacity={item.opacity ?? 1}
                  />
                )
              }
              return (
                <path
                  key={item.id}
                  d={item.points
                    .map(
                      (point, index) =>
                        `${index ? 'L' : 'M'}${sx(point[0]).toFixed(1)} ${sy(point[1]).toFixed(1)}`,
                    )
                    .join(' ')}
                  fill="none"
                  stroke={item.color}
                  strokeWidth={item.width ?? 2.2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeDasharray={item.dash}
                  opacity={item.opacity ?? 1}
                />
              )
            })}
          </g>

          {hover && (
            <g pointerEvents="none">
              <line
                x1={sx(hover.x)}
                x2={sx(hover.x)}
                y1={margin.top}
                y2={margin.top + plotH}
                stroke="#8d84d9"
                strokeWidth={1}
                strokeDasharray="4 4"
              />
              {readoutItems.map(({ series: item, value }) => (
                <circle
                  key={`hover-${item.id}`}
                  cx={sx(hover.x)}
                  cy={sy(value)}
                  r={4.4}
                  fill="white"
                  stroke={item.color}
                  strokeWidth={2.2}
                />
              ))}
            </g>
          )}
        </svg>
      )}
    </div>
  )
}

/* ───────────────────────── L15 · multi-armed bandit ───────────────────────── */

type BanditConfig = { epsilon: number; temperature: number; steps: number; runs: number; seed: number }
type BanditStrategy = {
  id: string
  title: string
  rewards: number[]
  regret: number[]
  choices: number[]
}
type BanditResult = { means: number[]; strategies: BanditStrategy[]; steps: number; runs: number }

const BANDIT_DEFAULTS: BanditConfig = { epsilon: 0.15, temperature: 0.15, steps: 250, runs: 80, seed: 42 }

const STRATEGY_COLORS: Record<string, string> = {
  random: '#8c93a8',
  greedy: '#e08a2e',
  epsilon: '#6847ee',
  softmax: '#0e9f86',
}
const FALLBACK_COLORS = ['#6847ee', '#0e9f86', '#e08a2e', '#c04c8f', '#2f8fca', '#8c93a8']
const STRATEGY_FALLBACK: Record<string, string> = {
  random: 'Случайный агент',
  greedy: 'Жадная стратегия',
  epsilon: 'ε-жадная стратегия',
  softmax: 'Softmax-стратегия',
}

const strategyColor = (id: string, index: number) =>
  STRATEGY_COLORS[id] ?? FALLBACK_COLORS[index % FALLBACK_COLORS.length]

function nums(value: unknown): number[] {
  if (!Array.isArray(value)) return []
  return value.map((item) => (typeof item === 'number' && Number.isFinite(item) ? item : 0))
}

function sanitizeBandit(raw: unknown): BanditResult {
  if (!raw || typeof raw !== 'object') throw new Error('Сервер вернул некорректный ответ.')
  const obj = raw as Record<string, unknown>
  const means = nums(obj.means)
  const strategies: BanditStrategy[] = []
  if (Array.isArray(obj.strategies)) {
    for (const item of obj.strategies) {
      if (!item || typeof item !== 'object') continue
      const source = item as Record<string, unknown>
      const id = typeof source.id === 'string' && source.id ? source.id : `strategy-${strategies.length + 1}`
      strategies.push({
        id,
        title:
          typeof source.title === 'string' && source.title
            ? source.title
            : (STRATEGY_FALLBACK[id] ?? id),
        rewards: nums(source.rewards),
        regret: nums(source.regret),
        choices: nums(source.choices),
      })
    }
  }
  if (!means.length && !strategies.length) throw new Error('Сервер вернул пустой результат.')
  return {
    means,
    strategies,
    steps: Math.max(0, Math.round(finiteOr(obj.steps, strategies[0]?.rewards.length ?? 0))),
    runs: Math.max(0, Math.round(finiteOr(obj.runs, 0))),
  }
}

function validateBandit(config: BanditConfig): string {
  if (![config.epsilon, config.temperature, config.steps, config.runs, config.seed].every(Number.isFinite)) {
    return 'Заполните все параметры числами.'
  }
  if (config.epsilon < 0 || config.epsilon > 1) return 'ε должно быть от 0 до 1.'
  if (config.temperature < 0.01 || config.temperature > 2) return 'Температура τ должна быть от 0,01 до 2.'
  if (!Number.isInteger(config.steps) || config.steps < 2 || config.steps > 1000) {
    return 'Число шагов — целое от 2 до 1000.'
  }
  if (!Number.isInteger(config.runs) || config.runs < 1 || config.runs > 200) {
    return 'Число запусков — целое от 1 до 200.'
  }
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 1000000) {
    return 'Seed — целое число от 0 до 1 000 000.'
  }
  return ''
}

function BanditPage() {
  const [cfg, setCfg] = useState<BanditConfig>(BANDIT_DEFAULTS)
  const [result, setResult] = useState<BanditResult | null>(null)
  const [applied, setApplied] = useState<BanditConfig>(BANDIT_DEFAULTS)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [formError, setFormError] = useState('')
  const [hidden, setHidden] = useState<Record<string, boolean>>({})
  const seq = useRef(0)
  const uid = useStableId('rl-bandit-')

  const execute = useCallback(async (next: BanditConfig) => {
    const cleanCfg: BanditConfig = {
      epsilon: Math.round(next.epsilon * 100) / 100,
      temperature: Math.round(next.temperature * 100) / 100,
      steps: Math.round(next.steps),
      runs: Math.round(next.runs),
      seed: Math.trunc(next.seed),
    }
    const problem = validateBandit(cleanCfg)
    if (problem) {
      setFormError(problem)
      return
    }
    const ticket = ++seq.current
    setPending(true)
    setError('')
    setFormError('')
    try {
      const raw = await api<unknown>('reinforcement/bandits', cleanCfg)
      const data = sanitizeBandit(raw)
      if (ticket !== seq.current) return
      setResult(data)
      setApplied(cleanCfg)
    } catch (e) {
      if (ticket !== seq.current) return
      setError(errorText(e))
    } finally {
      if (ticket === seq.current) setPending(false)
    }
  }, [])

  useEffect(() => {
    void execute(BANDIT_DEFAULTS)
    return () => {
      seq.current++
    }
  }, [execute])

  const update = (patch: Partial<BanditConfig>) => {
    setCfg((current) => ({ ...current, ...patch }))
    setFormError('')
  }

  const reset = () => {
    setCfg(BANDIT_DEFAULTS)
    setHidden({})
    setFormError('')
    void execute(BANDIT_DEFAULTS)
  }

  const submit = () => {
    if (pending) return
    void execute(cfg)
  }

  const colored = useMemo(
    () =>
      (result?.strategies ?? []).map((strategy, index) => ({
        ...strategy,
        color: strategyColor(strategy.id, index),
      })),
    [result],
  )
  const visible = colored.filter((strategy) => !hidden[strategy.id])
  const means = result?.means ?? []
  const bestArm = means.reduce((best, value, index) => (index === 0 || value > means[best] ? index : best), means.length ? 0 : -1)
  let armCount = means.length
  for (const strategy of colored) armCount = Math.max(armCount, strategy.choices.length)

  let totalSteps = Math.max(1, result?.steps ?? 0)
  for (const strategy of colored) {
    totalSteps = Math.max(totalSteps, strategy.rewards.length, strategy.regret.length)
  }
  const maxMean = means.length ? Math.max(...means) : 0

  const rewardSeries: ChartSeries[] = visible.map((strategy) => ({
    id: strategy.id,
    label: strategy.title,
    color: strategy.color,
    points: strategy.rewards.map((value, index) => [index + 1, value] as [number, number]),
    width: 2.2,
  }))
  const regretSeries: ChartSeries[] = visible.map((strategy) => ({
    id: strategy.id,
    label: strategy.title,
    color: strategy.color,
    points: strategy.regret.map((value, index) => [index + 1, value] as [number, number]),
    width: 2.2,
  }))

  const toggleStrategy = (id: string) =>
    setHidden((current) => ({ ...current, [id]: !current[id] }))

  return (
    <div className="rl-lab">
      <section className="panel rl-panel" aria-label="Параметры эксперимента с многорукими бандитами">
        <div className="rl-panel-head">
          <h2>
            <SlidersHorizontal size={18} aria-hidden="true" /> Условия эксперимента
          </h2>
        </div>
        <p className="rl-text">
          Одна и та же среда с несколькими рычагами и фиксированным seed. Меняйте параметры и сравнивайте,
          как исследование влияет на накопленную награду и сожаление.
        </p>
        <form
          className="rl-form"
          noValidate
          onSubmit={(e) => {
            e.preventDefault()
            submit()
          }}
        >
          <RangeField
            id={`${uid}-epsilon`}
            label="ε · вероятность случайного шага"
            value={cfg.epsilon}
            min={0}
            max={1}
            step={0.01}
            display={fmt(cfg.epsilon, 2)}
            hint="Используется только ε-жадной стратегией."
            ends="0 … 1"
            onChange={(value) => update({ epsilon: value })}
          />
          <RangeField
            id={`${uid}-temperature`}
            label="τ · температура softmax"
            value={cfg.temperature}
            min={0.01}
            max={2}
            step={0.01}
            display={fmt(cfg.temperature, 2)}
            hint="Меньше τ — стратегия жаднее, больше — случайнее."
            ends="0,01 … 2"
            onChange={(value) => update({ temperature: value })}
          />
          <RangeField
            id={`${uid}-steps`}
            label="Шагов в одном запуске"
            value={cfg.steps}
            min={25}
            max={1000}
            step={25}
            display={fmtInt(cfg.steps)}
            ends="25 … 1 000"
            onChange={(value) => update({ steps: value })}
          />
          <RangeField
            id={`${uid}-runs`}
            label="Независимых запусков"
            value={cfg.runs}
            min={10}
            max={200}
            step={5}
            display={fmtInt(cfg.runs)}
            hint="Кривые усредняются по запускам."
            ends="10 … 200"
            onChange={(value) => update({ runs: value })}
          />
          <div className="rl-field">
            <label htmlFor={`${uid}-seed`}>Seed</label>
            <div className="rl-inline">
              <input
                id={`${uid}-seed`}
                type="number"
                min={0}
                max={1000000}
                step={1}
                value={Number.isFinite(cfg.seed) ? cfg.seed : ''}
                onChange={(e) => update({ seed: e.target.value === '' ? NaN : Number(e.target.value) })}
              />
              <button
                type="button"
                className="rl-icon-btn"
                title="Случайный seed"
                aria-label="Случайный seed"
                onClick={() => update({ seed: Math.floor(Math.random() * 1000000) })}
              >
                <Dices size={16} aria-hidden="true" />
              </button>
            </div>
          </div>
          {formError && (
            <div className="rl-alert" role="alert">
              <TriangleAlert size={17} aria-hidden="true" />
              <span>{formError}</span>
            </div>
          )}
          <div className="rl-actions">
            <button type="submit" className="primary" disabled={pending}>
              {pending ? (
                <>
                  <Spinner /> Считаем…
                </>
              ) : (
                <>
                  <Play size={16} aria-hidden="true" /> Запустить
                </>
              )}
            </button>
            <button type="button" className="secondary" disabled={pending} onClick={reset}>
              <RotateCcw size={16} aria-hidden="true" /> Сброс
            </button>
          </div>
        </form>
        <div className="rl-hint-box">
          <b>Что сравниваем.</b> Случайный агент выбирает рычаг равновероятно, жадный — всегда максимум
          текущей оценки, ε-жадный с вероятностью ε пробует случайный рычаг, softmax семплирует рычаг
          пропорционально экспонентам оценок. ε и τ действуют только на свои стратегии.
        </div>
      </section>

      <section className="panel rl-panel" aria-label="Результаты сравнения стратегий" aria-busy={pending}>
        <div className="rl-panel-head">
          <h2>
            <TrendingUp size={18} aria-hidden="true" /> Сравнение стратегий
          </h2>
          <div className="rl-chips">
            {result && (
              <>
                <span className="rl-chip">
                  Запусков <b>{result.runs || applied.runs}</b>
                </span>
                <span className="rl-chip">
                  Шагов <b>{result.steps || applied.steps}</b>
                </span>
                <span className="rl-chip">
                  seed <b>{applied.seed}</b>
                </span>
              </>
            )}
            {pending && result && (
              <span className="rl-chip is-brand">
                <Spinner size={12} /> Пересчёт…
              </span>
            )}
          </div>
        </div>

        {error && <Alert message={error} onRetry={() => void execute(cfg)} />}

        {!result && pending && <Loading label="Считаем стратегии на бандитах…" />}

        {!result && !pending && !error && (
          <div className="rl-empty">
            <Dices size={30} aria-hidden="true" />
            <h3>Запустите эксперимент</h3>
            <p>Выберите параметры слева и нажмите «Запустить» — здесь появятся кривые награды, сожаления и выборов рычагов.</p>
          </div>
        )}

        {result && (
          <>
            {colored.length === 0 ? (
              <div className="rl-empty">
                <Dices size={28} aria-hidden="true" />
                <h3>Нет стратегий в ответе</h3>
                <p>Сервер не вернул ни одной стратегии для сравнения. Попробуйте пересчитать эксперимент.</p>
              </div>
            ) : (
              <>
                <div className="rl-strategy-grid">
                  {colored.map((strategy) => {
                    const lastReward = strategy.rewards.at(-1)
                    const lastRegret = strategy.regret.at(-1)
                    const totalChoices = strategy.choices.reduce((sum, value) => sum + value, 0)
                    let topArm = 0
                    for (let i = 1; i < strategy.choices.length; i++) {
                      if (strategy.choices[i] > strategy.choices[topArm]) topArm = i
                    }
                    const topShare = totalChoices > 0 ? (strategy.choices[topArm] ?? 0) / totalChoices : 0
                    return (
                      <article key={strategy.id} className="rl-strategy-card" style={{ borderTopColor: strategy.color }}>
                        <h3>
                          <i style={{ background: strategy.color }} aria-hidden="true" />
                          {strategy.title}
                        </h3>
                        <dl>
                          <div>
                            <dt>Средняя награда</dt>
                            <dd>{fmt(lastReward, 3)}</dd>
                          </div>
                          <div>
                            <dt>Сожаление</dt>
                            <dd>{fmt(lastRegret, 3)}</dd>
                          </div>
                          <div>
                            <dt>Чаще всего</dt>
                            <dd>{armCount > 0 ? `Рычаг ${topArm + 1} · ${pct(topShare)}` : '—'}</dd>
                          </div>
                        </dl>
                      </article>
                    )
                  })}
                </div>

                <div className="rl-legend" role="group" aria-label="Стратегии на графиках">
                  {colored.map((strategy) => (
                    <button
                      key={strategy.id}
                      type="button"
                      className="rl-legend-item"
                      aria-pressed={!hidden[strategy.id]}
                      title={hidden[strategy.id] ? 'Показать стратегию на графиках' : 'Скрыть стратегию на графиках'}
                      onClick={() => toggleStrategy(strategy.id)}
                    >
                      <i style={{ background: strategy.color }} aria-hidden="true" />
                      {strategy.title}
                    </button>
                  ))}
                </div>

                <div className="rl-charts-stack">
                  <section className="rl-chart-card" aria-label="Средняя накопленная награда по шагам">
                    <div className="rl-chart-head">
                      <div>
                        <h3>Средняя накопленная награда</h3>
                        <small>
                          Накопленная к шагу t награда, усреднённая по {result.runs || applied.runs}{' '}
                          {plural(result.runs || applied.runs, 'запуску', 'запускам', 'запускам')}. Выше — лучше.
                        </small>
                      </div>
                    </div>
                    <MultiLineChart
                      series={rewardSeries}
                      ariaLabel={`Средняя накопленная награда по шагам: ${visible.map((s) => s.title).join(', ') || 'все серии скрыты'}`}
                      xMin={1}
                      xMax={totalSteps}
                      includeZero
                      xTitle="Шаг"
                      yTitle="Средняя награда"
                      readoutTitle={(x) => `Шаг ${fmtInt(x)}`}
                      emptyText="Все стратегии скрыты. Включите хотя бы одну в легенде выше."
                    />
                  </section>

                  <section className="rl-chart-card" aria-label="Среднее накопленное сожаление по шагам">
                    <div className="rl-chart-head">
                      <div>
                        <h3>Среднее накопленное сожаление</h3>
                        <small>
                          Сколько награды агент недополучил по сравнению с оптимальным рычагом
                          (μ* = {fmt(maxMean, 3)}). Ниже — лучше.
                        </small>
                      </div>
                    </div>
                    <MultiLineChart
                      series={regretSeries}
                      ariaLabel={`Среднее накопленное сожаление по шагам: ${visible.map((s) => s.title).join(', ') || 'все серии скрыты'}`}
                      xMin={1}
                      xMax={totalSteps}
                      includeZero
                      xTitle="Шаг"
                      yTitle="Сожаление"
                      readoutTitle={(x) => `Шаг ${fmtInt(x)}`}
                      emptyText="Все стратегии скрыты. Включите хотя бы одну в легенде выше."
                    />
                  </section>
                </div>

                <div className="rl-bandit-bottom">
                  <div className="rl-subcard">
                    <div className="rl-subhead">
                      <h3>Ценность рычагов</h3>
                      <small>средний выигрыш за одно действие</small>
                    </div>
                    {means.length === 0 ? (
                      <p className="rl-footnote">Сервер не вернул оценки рычагов.</p>
                    ) : (
                      <div className="rl-arm-list">
                        {means.map((mean, index) => (
                          <div key={index} className={`rl-arm-row${index === bestArm ? ' is-best' : ''}`}>
                            <span className="rl-arm-name">
                              Рычаг {index + 1}
                              {index === bestArm && <em>максимум</em>}
                            </span>
                            <span className="rl-arm-track" aria-hidden="true">
                              <i style={{ width: `${maxMean > 0 ? clamp(mean / maxMean, 0, 1) * 100 : 0}%` }} />
                            </span>
                            <b>{fmt(mean, 3)}</b>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rl-subcard">
                    <div className="rl-subhead">
                      <h3>Выборы рычагов</h3>
                      <small>сумма по всем запускам и доля внутри стратегии</small>
                    </div>
                    {armCount === 0 ? (
                      <p className="rl-footnote">Сервер не вернул счётчики выборов.</p>
                    ) : (
                      <div className="rl-table-scroll">
                        <table className="rl-table rl-choices">
                          <thead>
                            <tr>
                              <th scope="col">Стратегия</th>
                              {Array.from({ length: armCount }, (_, index) => (
                                <th key={index} scope="col" className={index === bestArm ? 'is-best' : ''}>
                                  Рычаг {index + 1}
                                </th>
                              ))}
                              <th scope="col">Всего</th>
                            </tr>
                          </thead>
                          <tbody>
                            {colored.map((strategy) => {
                              const total = strategy.choices.reduce((sum, value) => sum + value, 0)
                              return (
                                <tr key={strategy.id}>
                                  <th scope="row">
                                    <span className="rl-table-name">
                                      <i style={{ background: strategy.color }} aria-hidden="true" />
                                      {strategy.title}
                                    </span>
                                  </th>
                                  {Array.from({ length: armCount }, (_, index) => {
                                    const count = strategy.choices[index] ?? 0
                                    const share = total > 0 ? count / total : 0
                                    return (
                                      <td key={index} className={index === bestArm ? 'is-best' : ''}>
                                        <span className="rl-choice">
                                          <b>{fmtInt(count)}</b>
                                          <small>{total > 0 ? pct(share) : '—'}</small>
                                          <span className="rl-choice-bar" aria-hidden="true">
                                            <i
                                              style={{
                                                width: `${clamp(share, 0, 1) * 100}%`,
                                                background: strategy.color,
                                              }}
                                            />
                                          </span>
                                        </span>
                                      </td>
                                    )
                                  })}
                                  <td className="rl-total">{fmtInt(total)}</td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>

                <p className="rl-footnote">
                  Награда и сожаление — средние по {result.runs || applied.runs}{' '}
                  {plural(result.runs || applied.runs, 'запуску', 'запускам', 'запускам')} с общим seed; счётчики
                  выборов суммируются по запускам. Жадная стратегия может застрять на субоптимальном рычаге, если он
                  первым принёс награду, поэтому при большом ε или τ кривые исследования могут выигрывать на длинном
                  горизонте. Конкретные значения зависят от seed и параметров среды на сервере.
                </p>
              </>
            )}
          </>
        )}
      </section>
    </div>
  )
}

/* ───────────────────────── L15 · MDP ───────────────────────── */

type MdpAlgorithm = 'value' | 'policy' | 'q'
type MdpConfig = { gamma: number; slip: number; iterations: number; algorithm: MdpAlgorithm }
type MdpFrame = { values: number[]; policy: (number | null)[]; delta: number }
type MdpResult = {
  rows: number
  cols: number
  walls: number[]
  goal: number
  pit: number
  start: number
  frames: MdpFrame[]
  path: number[]
  returns: number[]
}

const MDP_DEFAULTS: MdpConfig = { gamma: 0.95, slip: 0.1, iterations: 100, algorithm: 'value' }

const MDP_ALGORITHMS: {
  key: MdpAlgorithm
  label: string
  desc: string
  formula: string
  frameNote: string
}[] = [
  {
    key: 'value',
    label: 'Value iteration',
    desc: 'На каждой итерации ценности состояний обновляются по уравнению Беллмана, а политика выбирается жадно по новым значениям.',
    formula: 'V(s) ← max_a Σ P(s′ | s, a) · [r + γ · V(s′)]',
    frameNote: 'Кадр — оценка V после очередной итерации и жадная политика.',
  },
  {
    key: 'policy',
    label: 'Policy iteration',
    desc: 'Чередуются оценка текущей политики и её улучшение: π(s) = argmax_a Q_π(s, a). Обычно сходится за несколько итераций.',
    formula: 'Q_π(s, a) = Σ P(s′ | s, a) · [r + γ · V_π(s′)],   π′(s) = argmax_a Q_π(s, a)',
    frameNote: 'Кадр — очередная оценка V и улучшенная политика.',
  },
  {
    key: 'q',
    label: 'Q-learning',
    desc: 'Агент изучает Q-таблицу по эпизодам, подкрепляя удачные переходы. На карте показаны max_a Q(s, a) и жадная политика.',
    formula: 'Q(s, a) ← Q(s, a) + α · [r + γ · max_a′ Q(s′, a′) − Q(s, a)]',
    frameNote: 'Кадр — V(s) = max_a Q(s, a) и жадная политика после эпизода.',
  },
]

const mdpAlgorithm = (key: MdpAlgorithm) =>
  MDP_ALGORITHMS.find((item) => item.key === key) ?? MDP_ALGORITHMS[0]

function sanitizeMdp(raw: unknown): MdpResult {
  if (!raw || typeof raw !== 'object') throw new Error('Сервер вернул некорректный ответ MDP.')
  const obj = raw as Record<string, unknown>
  const rows = clamp(Math.trunc(finiteOr(obj.rows, 4)), 1, 30)
  const cols = clamp(Math.trunc(finiteOr(obj.cols, 4)), 1, 30)
  const cells = rows * cols
  const cellIndex = (value: unknown): number => {
    if (typeof value !== 'number' || !Number.isFinite(value)) return -1
    const index = Math.trunc(value)
    return index >= 0 && index < cells ? index : -1
  }
  const walls = (Array.isArray(obj.walls) ? obj.walls : []).map(cellIndex).filter((index) => index >= 0)
  const frames: MdpFrame[] = []
  if (Array.isArray(obj.frames)) {
    for (const item of obj.frames) {
      if (!item || typeof item !== 'object') continue
      const source = item as Record<string, unknown>
      const values = Array.from({ length: cells }, (_, index) =>
        finiteOr(Array.isArray(source.values) ? source.values[index] : 0, 0),
      )
      const policy = Array.from({ length: cells }, (_, index) => {
        const value = Array.isArray(source.policy) ? source.policy[index] : null
        return typeof value === 'number' && Number.isFinite(value) ? Math.trunc(value) : null
      })
      frames.push({ values, policy, delta: finiteOr(source.delta, 0) })
    }
  }
  return {
    rows,
    cols,
    walls,
    goal: cellIndex(obj.goal),
    pit: cellIndex(obj.pit),
    start: cellIndex(obj.start),
    frames,
    path: (Array.isArray(obj.path) ? obj.path : []).map(cellIndex).filter((index) => index >= 0),
    returns: (Array.isArray(obj.returns) ? obj.returns : []).filter(
      (value): value is number => typeof value === 'number' && Number.isFinite(value),
    ),
  }
}

function validateMdp(config: MdpConfig): string {
  if (![config.gamma, config.slip, config.iterations].every(Number.isFinite)) {
    return 'Заполните все параметры числами.'
  }
  if (config.gamma < 0 || config.gamma > 0.99) return 'γ должно быть от 0 до 0,99.'
  if (config.slip < 0 || config.slip > 0.5) return 'Вероятность скольжения — от 0 до 50 %.'
  if (!Number.isInteger(config.iterations) || config.iterations < 1 || config.iterations > 300) {
    return 'Число итераций — целое от 1 до 300.'
  }
  return ''
}

function mixRgb(
  first: [number, number, number],
  second: [number, number, number],
  ratio: number,
): [number, number, number] {
  const t = clamp(ratio, 0, 1)
  return [
    Math.round(first[0] + (second[0] - first[0]) * t),
    Math.round(first[1] + (second[1] - first[1]) * t),
    Math.round(first[2] + (second[2] - first[2]) * t),
  ]
}

function valueColor(normalized: number): string {
  const low: [number, number, number] = [248, 214, 205]
  const middle: [number, number, number] = [242, 244, 250]
  const high: [number, number, number] = [198, 238, 224]
  const t = clamp(normalized, 0, 1)
  const rgb = t <= 0.5 ? mixRgb(low, middle, t * 2) : mixRgb(middle, high, (t - 0.5) * 2)
  return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`
}

function mdpValueRange(result: MdpResult, values: number[]): { lo: number; hi: number } {
  const walls = new Set(result.walls)
  let lo = Infinity
  let hi = -Infinity
  for (let index = 0; index < result.rows * result.cols; index++) {
    if (walls.has(index)) continue
    const value = finiteOr(values[index], 0)
    if (value < lo) lo = value
    if (value > hi) hi = value
  }
  return Number.isFinite(lo) && Number.isFinite(hi) ? { lo, hi } : { lo: 0, hi: 0 }
}

function MdpBoard({
  result,
  frame,
  frameIndex,
  frameCount,
}: {
  result: MdpResult
  frame: MdpFrame
  frameIndex: number
  frameCount: number
}) {
  const patternId = useStableId('rl-wall-')
  const walls = useMemo(() => new Set(result.walls), [result])
  const { rows, cols } = result
  const cell = 88
  const gap = 8
  const pad = 14
  const width = pad * 2 + cols * cell + (cols - 1) * gap
  const height = pad * 2 + rows * cell + (rows - 1) * gap
  const pos = (index: number) => ({
    x: pad + (index % cols) * (cell + gap),
    y: pad + Math.floor(index / cols) * (cell + gap),
  })
  const center = (index: number) => {
    const point = pos(index)
    return { cx: point.x + cell / 2, cy: point.y + cell / 2 }
  }
  const { lo, hi } = mdpValueRange(result, frame.values)
  const digits = Math.max(Math.abs(lo), Math.abs(hi)) < 0.1 ? 3 : 2
  const pathPoints = result.path
    .map((index) => {
      const point = center(index)
      return `${point.cx.toFixed(1)},${point.cy.toFixed(1)}`
    })
    .join(' ')
  const arrows = ['↑', '→', '↓', '←']
  const label = `Поле ${rows}×${cols}, кадр ${frameIndex + 1} из ${frameCount}: значения состояний и жадная политика.`
  const cells = Array.from({ length: rows * cols }, (_, index) => index)

  return (
    <div className="rl-board-wrap">
      <svg
        className="rl-board"
        viewBox={`0 0 ${width} ${height}`}
        style={{ maxWidth: Math.min(560, Math.max(330, width + 40)) }}
        role="img"
        aria-label={label}
      >
        <title>{label}</title>
        <defs>
          <pattern id={patternId} width="11" height="11" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="11" height="11" fill="#edeff6" />
            <line x1="0" y1="0" x2="0" y2="11" stroke="#d3d8e6" strokeWidth="3" />
          </pattern>
        </defs>

        {cells.map((index) => {
          const point = pos(index)
          if (walls.has(index)) {
            return (
              <rect
                key={`cell-${index}`}
                x={point.x}
                y={point.y}
                width={cell}
                height={cell}
                rx={14}
                fill={`url(#${patternId})`}
                stroke="#dfe3ee"
                strokeWidth={1.5}
              />
            )
          }
          const isGoal = index === result.goal
          const isPit = index === result.pit
          const isStart = index === result.start
          const normalized = clamp((finiteOr(frame.values[index], 0) - lo) / (hi - lo || 1), 0, 1)
          const fill = isGoal ? '#c9efe2' : isPit ? '#f8d7cf' : valueColor(normalized)
          const stroke = isGoal ? '#0e9f86' : isPit ? '#d9644b' : isStart ? '#6847ee' : '#e1e5ef'
          return (
            <rect
              key={`cell-${index}`}
              x={point.x}
              y={point.y}
              width={cell}
              height={cell}
              rx={14}
              fill={fill}
              stroke={stroke}
              strokeWidth={isGoal || isPit || isStart ? 2.2 : 1.2}
            />
          )
        })}

        {result.path.length > 1 && (
          <g aria-hidden="true">
            <polyline
              points={pathPoints}
              fill="none"
              stroke="#6847ee"
              strokeWidth={7}
              strokeLinecap="round"
              strokeLinejoin="round"
              opacity={0.22}
            />
            {result.path.map((index, order) => {
              const point = center(index)
              return <circle key={`path-${order}`} cx={point.cx} cy={point.cy} r={3.2} fill="#6847ee" opacity={0.5} />
            })}
          </g>
        )}

        {cells.map((index) => {
          if (walls.has(index)) return null
          const point = pos(index)
          const cx = point.x + cell / 2
          const isGoal = index === result.goal
          const isPit = index === result.pit
          const isStart = index === result.start
          const rawPolicy = frame.policy[index]
          const policy = typeof rawPolicy === 'number' && Number.isFinite(rawPolicy) ? Math.trunc(rawPolicy) : null
          const terminal = isGoal || isPit
          const arrow = !terminal && policy !== null && policy >= 0 && policy < 4 ? arrows[policy] : null
          const caption = isGoal ? 'цель' : isPit ? 'яма' : isStart && !arrow ? 'старт' : null
          return (
            <g key={`content-${index}`}>
              <text
                x={cx + (isStart ? 4 : 0)}
                y={point.y + 32}
                textAnchor="middle"
                className="rl-cell-value"
                fontSize={16.5}
              >
                {fmt(finiteOr(frame.values[index], 0), digits)}
              </text>
              {arrow && (
                <text x={cx + (isStart ? 4 : 0)} y={point.y + 63} textAnchor="middle" className="rl-policy-arrow">
                  {arrow}
                </text>
              )}
              {caption && (
                <text
                  x={cx + (isStart ? 4 : 0)}
                  y={point.y + 63}
                  textAnchor="middle"
                  className="rl-cell-caption"
                  fill={isGoal ? '#0b7f68' : isPit ? '#a53a23' : '#5a3fe0'}
                >
                  {caption}
                </text>
              )}
              {isStart && (
                <g aria-hidden="true">
                  <circle cx={point.x + 13} cy={point.y + 13} r={8.5} fill="#6847ee" />
                  <text x={point.x + 13} y={point.y + 16.7} textAnchor="middle" className="rl-start-badge-text">
                    С
                  </text>
                </g>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

function MdpPage() {
  const [cfg, setCfg] = useState<MdpConfig>(MDP_DEFAULTS)
  const [result, setResult] = useState<MdpResult | null>(null)
  const [applied, setApplied] = useState<MdpConfig>(MDP_DEFAULTS)
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [formError, setFormError] = useState('')
  const seq = useRef(0)
  const uid = useStableId('rl-mdp-')

  const execute = useCallback(async (next: MdpConfig) => {
    const cleanCfg: MdpConfig = {
      gamma: Math.round(next.gamma * 100) / 100,
      slip: Math.round(next.slip * 100) / 100,
      iterations: Math.round(next.iterations),
      algorithm: next.algorithm,
    }
    const problem = validateMdp(cleanCfg)
    if (problem) {
      setFormError(problem)
      return
    }
    const ticket = ++seq.current
    setPending(true)
    setError('')
    setFormError('')
    setPlaying(false)
    try {
      const raw = await api<unknown>('reinforcement/mdp', cleanCfg)
      const data = sanitizeMdp(raw)
      if (ticket !== seq.current) return
      setResult(data)
      setApplied(cleanCfg)
      setFrame(Math.max(0, data.frames.length - 1))
    } catch (e) {
      if (ticket !== seq.current) return
      setError(errorText(e))
    } finally {
      if (ticket === seq.current) setPending(false)
    }
  }, [])

  useEffect(() => {
    void execute(MDP_DEFAULTS)
    return () => {
      seq.current++
    }
  }, [execute])

  const frames = result?.frames ?? []
  const frameCount = frames.length
  const safeFrame = frameCount ? clamp(frame, 0, frameCount - 1) : 0
  const current = frameCount ? frames[safeFrame] : null

  useEffect(() => {
    if (!playing || !result || result.frames.length <= 1) return
    if (safeFrame >= result.frames.length - 1) {
      setPlaying(false)
      return
    }
    const timer = window.setTimeout(() => {
      setFrame((value) => Math.min(value + 1, result.frames.length - 1))
    }, 650)
    return () => window.clearTimeout(timer)
  }, [playing, safeFrame, result])

  const update = (patch: Partial<MdpConfig>) => {
    setCfg((currentCfg) => ({ ...currentCfg, ...patch }))
    setFormError('')
  }

  const pickAlgorithm = (algorithm: MdpAlgorithm) => {
    if (pending) return
    const next: MdpConfig = { ...cfg, algorithm }
    setCfg(next)
    void execute(next)
  }

  const reset = () => {
    setCfg(MDP_DEFAULTS)
    setFormError('')
    void execute(MDP_DEFAULTS)
  }

  const stepFrame = (delta: number) => {
    setPlaying(false)
    setFrame(clamp(safeFrame + delta, 0, Math.max(0, frameCount - 1)))
  }

  const togglePlay = () => {
    if (frameCount <= 1) return
    if (!playing && safeFrame >= frameCount - 1) {
      setFrame(0)
      setPlaying(true)
    } else {
      setPlaying((value) => !value)
    }
  }

  const algo = mdpAlgorithm(cfg.algorithm)
  const appliedAlgo = mdpAlgorithm(applied.algorithm)
  const range = result && current ? mdpValueRange(result, current.values) : { lo: 0, hi: 0 }
  const path = result?.path ?? []
  const pathReached = Boolean(result && path.length > 0 && path[path.length - 1] === result.goal)
  const pathSteps = Math.max(0, path.length - 1)
  const startValue =
    result && current && result.start >= 0 ? finiteOr(current.values[result.start], 0) : null
  const returns = result?.returns ?? []

  return (
    <div className="rl-lab">
      <section className="panel rl-panel" aria-label="Параметры MDP">
        <div className="rl-panel-head">
          <h2>
            <SlidersHorizontal size={18} aria-hidden="true" /> Параметры MDP
          </h2>
        </div>
        <form
          className="rl-form"
          noValidate
          onSubmit={(e) => {
            e.preventDefault()
            if (!pending) void execute(cfg)
          }}
        >
          <div className="rl-field">
            <div className="rl-field-head">
              <label htmlFor={`${uid}-algo-value`}>Алгоритм</label>
              {pending && (
                <span className="rl-chip is-brand">
                  <Spinner size={12} /> Пересчёт…
                </span>
              )}
            </div>
            <div className="rl-segmented" role="group" aria-label="Алгоритм решения MDP">
              {MDP_ALGORITHMS.map((item) => (
                <button
                  key={item.key}
                  id={`${uid}-algo-${item.key}`}
                  type="button"
                  className="rl-seg"
                  aria-pressed={cfg.algorithm === item.key}
                  onClick={() => pickAlgorithm(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="rl-hint-box">
            <b>{algo.label}.</b> {algo.desc}
            <span className="rl-formula">{algo.formula}</span>
            <small>{algo.frameNote}</small>
          </div>

          <RangeField
            id={`${uid}-gamma`}
            label="γ · коэффициент дисконтирования"
            value={cfg.gamma}
            min={0}
            max={0.99}
            step={0.01}
            display={fmt(cfg.gamma, 2)}
            hint="Чем ближе к 1, тем важнее отложенная награда."
            ends="0 … 0,99"
            onChange={(value) => update({ gamma: value })}
          />
          <RangeField
            id={`${uid}-slip`}
            label="slip · скольжение среды"
            value={cfg.slip}
            min={0}
            max={0.5}
            step={0.05}
            display={pct(cfg.slip, 0)}
            hint="Шум в переходах; на путь жадной политики без скольжения не влияет."
            ends="0 … 50 %"
            onChange={(value) => update({ slip: value })}
          />
          <RangeField
            id={`${uid}-iterations`}
            label={cfg.algorithm === 'q' ? 'Эпизодов обучения' : 'Итераций алгоритма'}
            value={cfg.iterations}
            min={1}
            max={300}
            step={1}
            display={fmtInt(cfg.iterations)}
            hint={
              cfg.algorithm === 'q'
                ? 'Сколько эпизодов Q-learning показать в кадрах.'
                : 'Сколько итераций алгоритма показать в кадрах.'
            }
            ends="1 … 300"
            onChange={(value) => update({ iterations: value })}
          />
          {formError && (
            <div className="rl-alert" role="alert">
              <TriangleAlert size={17} aria-hidden="true" />
              <span>{formError}</span>
            </div>
          )}
          <div className="rl-actions">
            <button type="submit" className="primary" disabled={pending}>
              {pending ? (
                <>
                  <Spinner /> Считаем…
                </>
              ) : (
                <>
                  <Play size={16} aria-hidden="true" /> Рассчитать
                </>
              )}
            </button>
            <button type="button" className="secondary" disabled={pending} onClick={reset}>
              <RotateCcw size={16} aria-hidden="true" /> Сброс
            </button>
          </div>
        </form>
        <p className="rl-footnote">
          Смена алгоритма сразу пересчитывает поле. Ползунки γ, slip и числа итераций применяются по кнопке
          «Рассчитать». Путь на карте — жадный проход из старта без скольжения.
        </p>
      </section>

      <section className="panel rl-panel" aria-label="Карта ценностей и политики MDP" aria-busy={pending}>
        <div className="rl-panel-head">
          <h2>
            <Route size={18} aria-hidden="true" /> Ценности и политика
          </h2>
          <div className="rl-chips">
            <span className="rl-chip is-brand">{appliedAlgo.label}</span>
            {frameCount > 0 && (
              <span className="rl-chip">
                Кадр <b>{safeFrame + 1}</b> / {frameCount}
              </span>
            )}
            {current && (
              <span className="rl-chip">
                Δ <b>{fmt(current.delta, 4)}</b>
              </span>
            )}
          </div>
        </div>

        {error && <Alert message={error} onRetry={() => void execute(cfg)} />}

        {!result && pending && <Loading label="Решаем MDP…" />}

        {!result && !pending && !error && (
          <div className="rl-empty">
            <Route size={30} aria-hidden="true" />
            <h3>Выберите алгоритм и параметры</h3>
            <p>Нажмите «Рассчитать» — на поле появятся ценности состояний, стрелки политики и жадный путь из старта.</p>
          </div>
        )}

        {result && frameCount === 0 && (
          <div className="rl-empty">
            <Info size={28} aria-hidden="true" />
            <h3>Сервер не вернул кадры</h3>
            <p>Ответ содержит поле, но без кадров с ценностями и политикой. Попробуйте пересчитать MDP или изменить число итераций.</p>
          </div>
        )}

        {result && current && (
          <>
            <div className="rl-playback" role="group" aria-label="Управление кадрами">
              <button
                type="button"
                className="rl-step-btn"
                onClick={() => {
                  setPlaying(false)
                  setFrame(0)
                }}
                disabled={safeFrame === 0 && !playing}
                aria-label="Первый кадр"
                title="Первый кадр"
              >
                <SkipBack size={16} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="rl-step-btn"
                onClick={() => stepFrame(-1)}
                disabled={safeFrame === 0}
                aria-label="Предыдущий кадр"
                title="Предыдущий кадр"
              >
                <ChevronLeft size={17} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="primary rl-play-btn"
                onClick={togglePlay}
                disabled={frameCount <= 1}
              >
                {playing ? (
                  <>
                    <Pause size={15} aria-hidden="true" /> Пауза
                  </>
                ) : (
                  <>
                    <Play size={15} aria-hidden="true" /> {safeFrame >= frameCount - 1 ? 'Сначала' : 'Проиграть'}
                  </>
                )}
              </button>
              <button
                type="button"
                className="rl-step-btn"
                onClick={() => stepFrame(1)}
                disabled={safeFrame >= frameCount - 1}
                aria-label="Следующий кадр"
                title="Следующий кадр"
              >
                <ChevronRight size={17} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="rl-step-btn"
                onClick={() => {
                  setPlaying(false)
                  setFrame(frameCount - 1)
                }}
                disabled={safeFrame >= frameCount - 1 && !playing}
                aria-label="Последний кадр"
                title="Последний кадр"
              >
                <SkipForward size={16} aria-hidden="true" />
              </button>
              <span className="rl-frame-counter">
                Кадр <b>{safeFrame + 1}</b> из {frameCount}
              </span>
            </div>

            <div className="rl-scrubber">
              <input
                type="range"
                min={0}
                max={Math.max(0, frameCount - 1)}
                step={1}
                value={safeFrame}
                disabled={frameCount <= 1}
                aria-label="Номер кадра"
                aria-valuetext={`Кадр ${safeFrame + 1} из ${frameCount}`}
                onChange={(e) => {
                  setPlaying(false)
                  setFrame(Number(e.target.value))
                }}
              />
            </div>

            <div className="rl-chips">
              <span className="rl-chip">
                V(старт) <b>{fmt(startValue, 3)}</b>
              </span>
              <span className="rl-chip">
                Путь <b>{fmtInt(pathSteps)}</b> {plural(pathSteps, 'шаг', 'шага', 'шагов')}
              </span>
              <span className={`rl-chip ${pathReached ? 'is-good' : 'is-bad'}`}>
                {pathReached ? 'Цель достигнута' : 'Цель не достигнута'}
              </span>
              <span className="rl-chip">
                Размер поля <b>{result.rows}×{result.cols}</b>
              </span>
            </div>

            <MdpBoard result={result} frame={current} frameIndex={safeFrame} frameCount={frameCount} />

            <div className="rl-value-legend" aria-label="Обозначения на поле">
              <span className="rl-legend-key">
                <span className="rl-gradient" aria-hidden="true" />
                {fmt(range.lo, 2)} … {fmt(range.hi, 2)} — ценность состояния
              </span>
              <span className="rl-legend-key">
                <span className="rl-swatch rl-swatch-start" aria-hidden="true">С</span> старт
              </span>
              <span className="rl-legend-key">
                <span className="rl-swatch rl-swatch-goal" aria-hidden="true" /> цель
              </span>
              <span className="rl-legend-key">
                <span className="rl-swatch rl-swatch-pit" aria-hidden="true" /> яма
              </span>
              <span className="rl-legend-key">
                <span className="rl-swatch rl-swatch-wall" aria-hidden="true" /> стена
              </span>
              <span className="rl-legend-key">
                <span className="rl-arrow-key" aria-hidden="true">↑</span> действие политики
              </span>
              <span className="rl-legend-key">
                <span className="rl-path-key" aria-hidden="true" /> жадный путь
              </span>
            </div>

            {returns.length > 0 && (
              <section className="rl-chart-card" aria-label="График возврата">
                <div className="rl-chart-head">
                  <div>
                    <h3>{appliedAlgo.key === 'q' ? 'Возврат по эпизодам обучения' : 'Возврат по итерациям'}</h3>
                    <small>
                      {appliedAlgo.key === 'q'
                        ? 'Суммарная награда, полученная агентом в каждом эпизоде Q-learning.'
                        : 'Суммарный дисконтированный возврат, который показал алгоритм.'}
                    </small>
                  </div>
                </div>
                <MultiLineChart
                  series={[
                    {
                      id: 'returns',
                      label: 'Возврат',
                      color: '#6847ee',
                      width: 2.4,
                      points: returns.map((value, index) => [index + 1, value] as [number, number]),
                    },
                  ]}
                  ariaLabel="График возврата по эпизодам или итерациям"
                  xMin={1}
                  xMax={Math.max(1, returns.length)}
                  height={220}
                  xTitle={appliedAlgo.key === 'q' ? 'Эпизод' : 'Итерация'}
                  yTitle="Возврат"
                  readoutTitle={(x) => `${appliedAlgo.key === 'q' ? 'Эпизод' : 'Итерация'} ${fmtInt(x)}`}
                />
              </section>
            )}

            <p className="rl-footnote">
              Значение в клетке — V(s) для показанного кадра; стрелка — выбранное политикой действие
              (вверх, вправо, вниз, влево). Δ — максимальное изменение ценностей на этом шаге. Путь строятся
              жадно из старта без скольжения, поэтому при высокой вероятности сбоя реальный эпизод может
              отклониться от линии. Терминальные клетки не имеют стрелок.
            </p>
          </>
        )}
      </section>
    </div>
  )
}

/* ───────────────────────── L15 · CartPole ───────────────────────── */

type CartAlgorithm = 'dqn' | 'cem'
type CartDevice = 'auto' | 'cpu' | 'cuda'
type CartHistoryPoint = {
  episode: number
  reward: number
  mean: number
  evaluation?: number
  loss?: number
}
type CartResult = {
  history: CartHistoryPoint[]
  best_score: number
  best_episode: number
  device: string
}
type CartRun = {
  id: string
  status: string
  config: Record<string, unknown>
  result: CartResult | null
  error: string
  checkpoint: boolean
  created: string
}
type CartBusy = { href: string; title: string }
type CartState = { ready: boolean; reason: string; runs: CartRun[]; busy: CartBusy | null }
type ReplayData = { frames: number[][]; reward: number; terminated: boolean; truncated: boolean }

const CART_ALGO_LABEL: Record<CartAlgorithm, string> = { dqn: 'DQN', cem: 'CEM' }
const CART_ALGO_NAME: Record<CartAlgorithm, string> = {
  dqn: 'Deep Q-Learning',
  cem: 'Cross-Entropy Method',
}
const CART_ALGO_DESC: Record<CartAlgorithm, string> = {
  dqn: 'Нейросеть приближает Q-функцию по опыту из replay buffer; действие выбирается ε-жадно.',
  cem: 'Кросс-энтропийный метод ищет параметры линейной политики: в каждом поколении семплируется популяция кандидатов, а распределение сдвигается к лучшим из них.',
}
const CART_STATUS_LABEL: Record<string, string> = {
  running: 'Обучается',
  testing: 'Проверка',
  done: 'Готово',
  cancelled: 'Остановлен',
  error: 'Ошибка',
}
const cartStatusClass = (status: string) =>
  ['running', 'testing', 'done', 'cancelled', 'error'].includes(status) ? status : 'idle'
const isActiveRun = (run: CartRun) => run.status === 'running' || run.status === 'testing'

const runAlgorithm = (run: CartRun): CartAlgorithm | null => {
  const value = run.config.algorithm
  return value === 'dqn' || value === 'cem' ? value : null
}
const runEpisodes = (run: CartRun): number | null =>
  typeof run.config.episodes === 'number' && Number.isFinite(run.config.episodes)
    ? run.config.episodes
    : null
const runSeed = (run: CartRun): number | null =>
  typeof run.config.seed === 'number' && Number.isFinite(run.config.seed) ? run.config.seed : null
const runDevice = (run: CartRun): string =>
  typeof run.config.device === 'string' ? run.config.device : ''
const deviceLabel = (device: string) => {
  if (!device) return '—'
  if (device === 'auto') return 'авто'
  if (device === 'cpu') return 'CPU'
  if (device === 'cuda') return 'CUDA'
  return device
}

function normalizeCartResult(raw: unknown): CartResult | null {
  if (!raw || typeof raw !== 'object') return null
  const source = raw as Record<string, unknown>
  const points: CartHistoryPoint[] = []
  if (Array.isArray(source.history)) {
    for (const item of source.history) {
      if (!item || typeof item !== 'object') continue
      const point = item as Record<string, unknown>
      const episode =
        typeof point.episode === 'number' && Number.isFinite(point.episode) ? point.episode : null
      const reward = typeof point.reward === 'number' && Number.isFinite(point.reward) ? point.reward : null
      const mean =
        typeof point.mean === 'number' && Number.isFinite(point.mean) ? point.mean : reward
      if (episode === null || reward === null || mean === null) continue
      points.push({
        episode,
        reward,
        mean,
        evaluation:
          typeof point.evaluation === 'number' && Number.isFinite(point.evaluation)
            ? point.evaluation
            : undefined,
        loss: typeof point.loss === 'number' && Number.isFinite(point.loss) ? point.loss : undefined,
      })
    }
  }
  points.sort((a, b) => a.episode - b.episode)
  let bestScore =
    typeof source.best_score === 'number' && Number.isFinite(source.best_score) ? source.best_score : null
  let bestEpisode =
    typeof source.best_episode === 'number' && Number.isFinite(source.best_episode)
      ? source.best_episode
      : null
  if (bestScore === null) bestScore = points.reduce((max, point) => Math.max(max, point.reward), 0)
  if (bestEpisode === null) {
    let best: CartHistoryPoint | undefined
    for (const point of points) {
      if (!best || point.reward > best.reward) best = point
    }
    bestEpisode = best?.episode ?? 0
  }
  return {
    history: points,
    best_score: bestScore,
    best_episode: bestEpisode,
    device: typeof source.device === 'string' ? source.device : '',
  }
}

function normalizeCartRun(raw: unknown): CartRun | null {
  if (!raw || typeof raw !== 'object') return null
  const source = raw as Record<string, unknown>
  if (typeof source.id !== 'string' || !source.id) return null
  const config =
    source.config && typeof source.config === 'object' && !Array.isArray(source.config)
      ? (source.config as Record<string, unknown>)
      : {}
  return {
    id: source.id,
    status: typeof source.status === 'string' ? source.status : 'cancelled',
    config,
    result: normalizeCartResult(source.result),
    error: typeof source.error === 'string' ? source.error : '',
    checkpoint: Boolean(source.checkpoint),
    created: typeof source.created === 'string' ? source.created : '',
  }
}

function normalizeCartState(raw: unknown): CartState {
  if (!raw || typeof raw !== 'object') throw new Error('Сервер вернул некорректный ответ.')
  const source = raw as Record<string, unknown>
  const runs: CartRun[] = []
  if (Array.isArray(source.runs)) {
    for (const item of source.runs) {
      const run = normalizeCartRun(item)
      if (run) runs.push(run)
    }
  }
  runs.sort((a, b) => {
    const timeA = Date.parse(a.created)
    const timeB = Date.parse(b.created)
    if (Number.isFinite(timeA) && Number.isFinite(timeB) && timeA !== timeB) return timeB - timeA
    return 0
  })
  const busyRaw =
    source.busy && typeof source.busy === 'object' ? (source.busy as Record<string, unknown>) : null
  const busy: CartBusy | null =
    busyRaw && typeof busyRaw.href === 'string'
      ? { href: busyRaw.href, title: typeof busyRaw.title === 'string' ? busyRaw.title : '' }
      : null
  return {
    ready: Boolean(source.ready),
    reason: typeof source.reason === 'string' ? source.reason : '',
    runs,
    busy,
  }
}

function CartStage({ obs, dim = false }: { obs: number[]; dim?: boolean }) {
  const cartX = finiteOr(obs[0], 0)
  const theta = finiteOr(obs[2], 0)
  const center = 300
  const half = 200
  const cartPx = center + (clamp(cartX, -2.6, 2.6) / 2.6) * half
  const angle = clamp(theta, -Math.PI, Math.PI)
  const pivotY = 140
  const poleLength = 92
  const tipX = cartPx + Math.sin(angle) * poleLength
  const tipY = pivotY - Math.cos(angle) * poleLength
  const boundary = (center - half * (2.4 / 2.6)).toFixed(1)
  const boundaryRight = (center + half * (2.4 / 2.6)).toFixed(1)
  return (
    <svg
      className={`rl-cart-svg${dim ? ' is-dim' : ''}`}
      viewBox="0 0 600 236"
      role="img"
      aria-label={
        dim
          ? 'Схема тележки с маятником CartPole'
          : `CartPole: тележка в точке ${fmt(cartX, 2)}, маятник отклонён на ${fmt((theta * 180) / Math.PI, 1)} градусов`
      }
    >
      <rect x="0" y="0" width="600" height="236" rx="18" fill="#f7f8fd" />
      <line x1="70" x2="530" y1="184" y2="184" stroke="#dfe3ee" strokeWidth="5" strokeLinecap="round" />
      <line x1={boundary} x2={boundaryRight} y1="184" y2="184" stroke="#c9c2f6" strokeWidth="5" strokeLinecap="round" />
      <line x1="300" x2="300" y1="34" y2="174" stroke="#e4e7f2" strokeWidth="1.5" strokeDasharray="4 7" />
      {[-2.4, 0, 2.4].map((mark) => {
        const x = center + (mark / 2.6) * half
        return (
          <g key={mark}>
            <line x1={x} x2={x} y1="188" y2="195" stroke="#b9c0d6" strokeWidth="1.5" />
            <text x={x} y="213" textAnchor="middle" className="rl-cart-label">
              {mark === 0 ? '0' : fmt(mark, 1)}
            </text>
          </g>
        )
      })}
      <ellipse cx={cartPx} cy="186" rx="46" ry="4.5" fill="#c9cde4" opacity="0.55" />
      <line
        x1={cartPx}
        y1={pivotY}
        x2={tipX}
        y2={tipY}
        stroke="#252a44"
        strokeWidth="7.5"
        strokeLinecap="round"
      />
      <circle cx={tipX} cy={tipY} r="6.5" fill="#e8902e" stroke="white" strokeWidth="2" />
      <rect x={cartPx - 36} y="138" width="72" height="34" rx="10" fill="#6847ee" />
      <rect x={cartPx - 27} y="144" width="54" height="5" rx="2.5" fill="white" opacity="0.22" />
      <circle cx={cartPx - 21} cy="176" r="8" fill="#262b43" />
      <circle cx={cartPx - 21} cy="176" r="3" fill="#b8bdd2" />
      <circle cx={cartPx + 21} cy="176" r="8" fill="#262b43" />
      <circle cx={cartPx + 21} cy="176" r="3" fill="#b8bdd2" />
      <circle cx={cartPx} cy={pivotY} r="6" fill="white" stroke="#6847ee" strokeWidth="3" />
      <text x="586" y="22" textAnchor="end" className="rl-cart-label">
        CartPole
      </text>
    </svg>
  )
}

function RunPanel({ run }: { run: CartRun | null }) {
  if (!run) {
    return (
      <section className="panel rl-panel" aria-label="Результат обучения">
        <div className="rl-panel-head">
          <h2>
            <Activity size={18} aria-hidden="true" /> Обучение агента
          </h2>
        </div>
        <div className="rl-empty">
          <Activity size={30} aria-hidden="true" />
          <h3>Выберите или запустите обучение</h3>
          <p>
            История обучения, график награды и лучшая модель появятся здесь после запуска DQN или CEM.
          </p>
        </div>
      </section>
    )
  }

  const algo = runAlgorithm(run)
  const episodes = runEpisodes(run)
  const seed = runSeed(run)
  const result = run.result
  const history = result?.history ?? []
  const isCem = algo === 'cem'
  const pointTitle = isCem ? 'Поколение' : 'Эпизод'
  const pointLower = isCem ? 'поколение' : 'эпизод'
  const pointPrepositional = isCem ? 'поколении' : 'эпизоде'
  const last = history.at(-1)
  let evalEpisode: number | undefined
  let lastEval: number | undefined
  for (let index = history.length - 1; index >= 0; index--) {
    if (history[index].evaluation !== undefined) {
      evalEpisode = history[index].episode
      lastEval = history[index].evaluation
      break
    }
  }
  const meanPoints = history.map((point) => [point.episode, point.mean] as [number, number])
  const rewardPoints = history.map((point) => [point.episode, point.reward] as [number, number])
  const evalPoints = history
    .filter((point) => point.evaluation !== undefined)
    .map((point) => [point.episode, point.evaluation as number] as [number, number])
  const lossPoints = history
    .filter((point) => point.loss !== undefined)
    .map((point) => [point.episode, point.loss as number] as [number, number])
  const rewardSeries: ChartSeries[] = [
    {
      id: 'reward',
      label: isCem ? 'Награда за поколение' : 'Награда за эпизод',
      color: '#b3aef5',
      points: rewardPoints,
      width: 1.4,
      opacity: 0.85,
      digits: 1,
    },
    { id: 'mean', label: 'Среднее', color: '#6847ee', points: meanPoints, width: 2.6, digits: 1 },
    ...(evalPoints.length
      ? [
          {
            id: 'evaluation',
            label: 'Оценка',
            color: '#0e9f86',
            points: evalPoints,
            kind: 'dots' as const,
            digits: 1,
          },
        ]
      : []),
  ]
  const lossSeries: ChartSeries[] = [
    { id: 'loss', label: 'Потеря', color: '#e08a2e', points: lossPoints, width: 2.2, digits: 4 },
  ]
  const active = isActiveRun(run)

  return (
    <section className="panel rl-panel" aria-label="Результат обучения выбранного запуска" aria-busy={active}>
      <div className="rl-run-headline">
        <div>
          <h2>
            <Activity size={18} aria-hidden="true" /> {algo ? CART_ALGO_NAME[algo] : 'Запуск'}{' '}
            <span className="rl-run-id">#{shortId(run.id)}</span>
          </h2>
          <small title={run.created}>{formatDate(run.created)}</small>
        </div>
        <span className={`rl-status is-${cartStatusClass(run.status)}`}>
          {CART_STATUS_LABEL[run.status] ?? run.status}
        </span>
      </div>

      <div className="rl-chips">
        <span className="rl-chip">
          Алгоритм <b>{algo ? CART_ALGO_LABEL[algo] : '—'}</b>
        </span>
        <span className="rl-chip">
          {isCem ? 'Поколений CEM' : 'Эпизодов'} <b>{episodes !== null ? fmtInt(episodes) : '—'}</b>
        </span>
        <span className="rl-chip">
          seed <b>{seed !== null ? fmtInt(seed) : '—'}</b>
        </span>
        <span className="rl-chip">
          Устройство <b>{deviceLabel(runDevice(run))}</b>
        </span>
        <span className={`rl-chip ${run.checkpoint ? 'is-good' : ''}`}>
          Checkpoint <b>{run.checkpoint ? 'сохранён' : 'нет'}</b>
        </span>
        {result?.device && (
          <span className="rl-chip">
            Расчёт <b>{deviceLabel(result.device)}</b>
          </span>
        )}
      </div>

      {run.error && <Alert message={run.error} />}

      {active && (
        <div className="rl-progress" role="status">
          <Spinner size={17} />
          <div>
            <b>Обучение выполняется…</b>
            <small>История и графики обновляются автоматически. Можно перейти к другому запуску или дождаться завершения.</small>
          </div>
        </div>
      )}

      {result ? (
        <>
          <div className="rl-stats">
            <div className="rl-stat">
              <small>Лучшая оценка</small>
              <b>{fmt(result.best_score, 1)}</b>
              <span>
                {pointLower} {fmtInt(result.best_episode)}
              </span>
            </div>
            <div className="rl-stat">
              <small>{isCem ? 'Поколений в истории' : 'Эпизодов в истории'}</small>
              <b>{fmtInt(history.length)}</b>
              <span>{episodes !== null ? `настроено ${fmtInt(episodes)}` : 'по данным сервера'}</span>
            </div>
            <div className="rl-stat">
              <small>Среднее в конце</small>
              <b>{last ? fmt(last.mean, 1) : '—'}</b>
              <span>{last ? `${pointLower} ${fmtInt(last.episode)}` : 'ещё нет точек'}</span>
            </div>
            <div className="rl-stat">
              <small>Последняя оценка</small>
              <b>{lastEval !== undefined ? fmt(lastEval, 1) : '—'}</b>
              <span>{evalEpisode !== undefined ? `${pointLower} ${fmtInt(evalEpisode)}` : 'пока не проводилась'}</span>
            </div>
          </div>

          {history.length === 0 ? (
            <div className="rl-empty rl-empty-sm">
              <ChartLine size={26} aria-hidden="true" />
              <h3>История пока пуста</h3>
              <p>Первые точки появятся после одного-двух шагов обучения.</p>
            </div>
          ) : (
            <>
              <section className="rl-chart-card" aria-label={`Награда по ${isCem ? 'поколениям CEM' : 'эпизодам'} обучения`}>
                <div className="rl-chart-head">
                  <div>
                    <h3>{isCem ? 'Награда по поколениям CEM' : 'Награда по эпизодам'}</h3>
                    <small>
                      Светлая линия — награда за {pointLower}, фиолетовая — скользящее среднее по последним
                      10 точкам. Зелёные точки — оценка политики на фиксированных seed, если сервер её сохраняет.
                    </small>
                  </div>
                  <div className="rl-legend" aria-hidden="true">
                    {rewardSeries.map((item) => (
                      <span key={item.id} className="rl-legend-item">
                        <i
                          className={item.kind === 'dots' ? '' : 'is-line'}
                          style={{ background: item.color }}
                        />
                        {item.label}
                      </span>
                    ))}
                  </div>
                </div>
                <MultiLineChart
                  series={rewardSeries}
                  primaryId="mean"
                  ariaLabel={`${isCem ? 'Награда по поколениям CEM' : 'Награда по эпизодам'}: лучшая оценка ${fmt(result.best_score, 1)} на ${pointPrepositional} ${fmtInt(result.best_episode)}`}
                  includeZero
                  xTitle={pointTitle}
                  yTitle="Награда"
                  readoutTitle={(x) => `${pointTitle} ${fmtInt(x)}`}
                />
              </section>

              {lossPoints.length > 0 && (
                <section className="rl-chart-card" aria-label="Функция потерь по эпизодам">
                  <div className="rl-chart-head">
                    <div>
                      <h3>Функция потерь</h3>
                      <small>Средние TD-потери эпизода, которые сервер сохранил вместе с историей обучения.</small>
                    </div>
                  </div>
                  <MultiLineChart
                    series={lossSeries}
                    ariaLabel="График функции потерь по эпизодам"
                    height={220}
                    includeZero
                    xTitle={pointTitle}
                    yTitle="Потеря"
                    readoutTitle={(x) => `${pointTitle} ${fmtInt(x)}`}
                  />
                </section>
              )}

              <details className="rl-details">
                <summary>{isCem ? 'Таблица последних поколений' : 'Таблица последних эпизодов'}</summary>
                <div className="rl-table-scroll">
                  <table className="rl-table rl-history-table">
                    <thead>
                      <tr>
                        <th scope="col">{pointTitle}</th>
                        <th scope="col">Награда</th>
                        <th scope="col">Среднее</th>
                        <th scope="col">Оценка</th>
                        <th scope="col">Потеря</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.slice(-12).map((point) => (
                        <tr key={point.episode}>
                          <th scope="row">{fmtInt(point.episode)}</th>
                          <td>{fmt(point.reward, 1)}</td>
                          <td>{fmt(point.mean, 1)}</td>
                          <td>{point.evaluation !== undefined ? fmt(point.evaluation, 1) : '—'}</td>
                          <td>{point.loss !== undefined ? fmt(point.loss, 4) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </>
          )}
        </>
      ) : !active ? (
        <div className="rl-empty rl-empty-sm">
          <ChartLine size={26} aria-hidden="true" />
          <p>
            {run.status === 'cancelled'
              ? 'Запуск остановлен до сохранения истории эпизодов.'
              : run.status === 'error'
                ? 'Обучение завершилось с ошибкой — история недоступна.'
                : 'Сервер пока не вернул результат обучения.'}
          </p>
        </div>
      ) : (
        <div className="rl-skeleton" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>
      )}
    </section>
  )
}

function ReplayPanel({ run, ready, reason }: { run: CartRun; ready: boolean; reason: string }) {
  const uid = useStableId('rl-replay-')
  const [seed, setSeed] = useState(42)
  const [random, setRandom] = useState(false)
  const [data, setData] = useState<ReplayData | null>(null)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [frame, setFrame] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const seq = useRef(0)

  useEffect(
    () => () => {
      seq.current++
    },
    [],
  )

  const frames = data?.frames ?? []
  const lastFrame = Math.max(0, frames.length - 1)
  const safeFrame = frames.length ? clamp(frame, 0, lastFrame) : 0
  const obs = frames.length ? frames[safeFrame] : null
  const atEnd = frames.length > 0 && safeFrame >= lastFrame

  useEffect(() => {
    if (!playing || !data) return
    if (safeFrame >= data.frames.length - 1) {
      setPlaying(false)
      return
    }
    const timer = window.setTimeout(() => {
      setFrame((value) => Math.min(value + 1, data.frames.length - 1))
    }, 60 / speed)
    return () => window.clearTimeout(timer)
  }, [playing, safeFrame, speed, data])

  async function startReplay() {
    if (pending || !run.checkpoint) return
    if (!Number.isFinite(seed) || !Number.isInteger(seed) || seed < 0 || seed > 1000000) {
      setError('Seed повтора — целое число от 0 до 1 000 000.')
      return
    }
    const ticket = ++seq.current
    setPending(true)
    setError('')
    setPlaying(false)
    try {
      const raw = await api<unknown>(`reinforcement/cartpole/${encodeURIComponent(run.id)}/replay`, {
        seed,
        random,
      })
      if (ticket !== seq.current) return
      if (!raw || typeof raw !== 'object') throw new Error('Сервер вернул некорректный ответ повтора.')
      const source = raw as Record<string, unknown>
      const nextFrames: number[][] = []
      if (Array.isArray(source.frames)) {
        for (const item of source.frames) {
          if (!Array.isArray(item) || item.length < 4) continue
          const first = item.slice(0, 4)
          if (first.every((value) => typeof value === 'number' && Number.isFinite(value))) {
            nextFrames.push(first as number[])
          }
        }
      }
      if (!nextFrames.length) {
        throw new Error('Сервер не вернул кадры повтора. Возможно, у запуска нет сохранённой модели.')
      }
      setData({
        frames: nextFrames,
        reward: finiteOr(source.reward, 0),
        terminated: Boolean(source.terminated),
        truncated: Boolean(source.truncated),
      })
      setFrame(0)
      setPlaying(true)
    } catch (e) {
      if (ticket !== seq.current) return
      setError(errorText(e))
      setData(null)
    } finally {
      if (ticket === seq.current) setPending(false)
    }
  }

  const toggleReplay = () => {
    if (!data) return
    if (playing) {
      setPlaying(false)
      return
    }
    if (atEnd) setFrame(0)
    setPlaying(true)
  }

  const stepReplay = (delta: number) => {
    if (!data) return
    setPlaying(false)
    setFrame(clamp(safeFrame + delta, 0, lastFrame))
  }

  const outcome = !data
    ? ''
    : atEnd
      ? data.terminated
        ? 'Эпизод завершён: равновесие потеряно'
        : data.truncated
          ? 'Эпизод завершён: лимит шагов'
          : 'Эпизод завершён'
      : playing
        ? 'Воспроизведение'
        : 'Пауза'

  return (
    <section className="panel rl-panel rl-replay-panel" aria-label="Повтор обученной политики" aria-busy={pending}>
      <div className="rl-panel-head">
        <h2>
          <RotateCcw size={18} aria-hidden="true" /> Повтор политики
        </h2>
        <div className="rl-chips">
          {data && (
            <span className="rl-chip">
              Кадров <b>{fmtInt(frames.length)}</b>
            </span>
          )}
          {random && <span className="rl-chip is-brand">Случайные действия</span>}
        </div>
      </div>

      {!run.checkpoint ? (
        <div className="rl-note">
          <Info size={17} aria-hidden="true" />
          <span>
            <b>Контрольная точка ещё не сохранена.</b> Повтор станет доступен, когда обучение сохранит
            модель (checkpoint) для этого запуска.
          </span>
        </div>
      ) : (
        <>
          {!ready && (
            <div className="rl-alert" role="alert">
              <TriangleAlert size={17} aria-hidden="true" />
              <span>{reason || 'Повтор недоступен: окружение CartPole не готово.'}</span>
            </div>
          )}

          <form
            className="rl-replay-form"
            noValidate
            onSubmit={(e) => {
              e.preventDefault()
              void startReplay()
            }}
          >
            <div className="rl-field">
              <label htmlFor={`${uid}-seed`}>Seed повтора</label>
              <div className="rl-inline">
                <input
                  id={`${uid}-seed`}
                  type="number"
                  min={0}
                  max={1000000}
                  step={1}
                  value={Number.isFinite(seed) ? seed : ''}
                  disabled={pending || !ready}
                  onChange={(e) => {
                    setSeed(e.target.value === '' ? NaN : Number(e.target.value))
                    setError('')
                  }}
                />
                <button
                  type="button"
                  className="rl-icon-btn"
                  title="Случайный seed повтора"
                  aria-label="Случайный seed повтора"
                  disabled={pending || !ready}
                  onClick={() => {
                    setSeed(Math.floor(Math.random() * 1000000))
                    setError('')
                  }}
                >
                  <Dices size={15} aria-hidden="true" />
                </button>
              </div>
            </div>
            <fieldset className="rl-fieldset rl-replay-mode" disabled={pending || !ready}>
              <legend>Действия в эпизоде</legend>
              <div className="rl-segmented" role="group" aria-label="Режим повтора">
                <button
                  type="button"
                  className="rl-seg"
                  aria-pressed={!random}
                  onClick={() => setRandom(false)}
                >
                  Политика модели
                </button>
                <button
                  type="button"
                  className="rl-seg"
                  aria-pressed={random}
                  onClick={() => setRandom(true)}
                >
                  Случайные действия
                </button>
              </div>
            </fieldset>
            <button type="submit" className="primary rl-replay-run" disabled={pending || !ready}>
              {pending ? (
                <>
                  <Spinner /> Запускаем…
                </>
              ) : (
                <>
                  <Play size={15} aria-hidden="true" /> {data ? 'Повторить' : 'Запустить повтор'}
                </>
              )}
            </button>
          </form>

          <p className="rl-footnote">
            {random
              ? 'Случайные действия — базовая линия без обученной политики.'
              : 'Действия выбирает сохранённая политика выбранного запуска.'}{' '}
            Seed задаёт начальное состояние среды. Каждый кадр — наблюдение [x, v, θ, ω].
          </p>

          {error && <Alert message={error} onRetry={() => void startReplay()} />}

          {pending && !data && <Loading label="Собираем эпизод…" />}

          {data && obs && (
            <>
              <div className="rl-replay-top">
                <span className="rl-frame-counter">
                  Кадр <b>{safeFrame + 1}</b> из {fmtInt(frames.length)}
                </span>
                <span className="rl-chip is-brand">
                  Награда <b>{fmt(data.reward, 1)}</b>
                </span>
                <span className={`rl-chip ${atEnd ? (data.terminated ? 'is-bad' : 'is-good') : ''}`}>
                  {outcome}
                </span>
              </div>

              <div className="rl-cart-frame">
                <CartStage obs={obs} />
              </div>

              <div className="rl-playback" role="group" aria-label="Управление воспроизведением">
                <button
                  type="button"
                  className="rl-step-btn"
                  onClick={() => {
                    setPlaying(false)
                    setFrame(0)
                  }}
                  disabled={safeFrame === 0}
                  aria-label="В начало"
                  title="В начало"
                >
                  <SkipBack size={16} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="rl-step-btn"
                  onClick={() => stepReplay(-1)}
                  disabled={safeFrame === 0}
                  aria-label="Предыдущий кадр"
                  title="Предыдущий кадр"
                >
                  <ChevronLeft size={17} aria-hidden="true" />
                </button>
                <button type="button" className="primary rl-play-btn" onClick={toggleReplay}>
                  {playing ? (
                    <>
                      <Pause size={15} aria-hidden="true" /> Пауза
                    </>
                  ) : (
                    <>
                      <Play size={15} aria-hidden="true" /> {atEnd ? 'Ещё раз' : 'Продолжить'}
                    </>
                  )}
                </button>
                <button
                  type="button"
                  className="rl-step-btn"
                  onClick={() => stepReplay(1)}
                  disabled={safeFrame >= lastFrame}
                  aria-label="Следующий кадр"
                  title="Следующий кадр"
                >
                  <ChevronRight size={17} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="rl-step-btn"
                  onClick={() => {
                    setPlaying(false)
                    setFrame(lastFrame)
                  }}
                  disabled={safeFrame >= lastFrame}
                  aria-label="В конец"
                  title="В конец"
                >
                  <SkipForward size={16} aria-hidden="true" />
                </button>
                <label className="rl-speed">
                  Скорость
                  <span className="rl-select rl-select-sm">
                    <select
                      value={speed}
                      aria-label="Скорость воспроизведения"
                      onChange={(e) => setSpeed(Number(e.target.value))}
                    >
                      {[0.5, 1, 2, 4].map((value) => (
                        <option key={value} value={value}>
                          {String(value).replace('.', ',')}×
                        </option>
                      ))}
                    </select>
                    <ChevronDown size={13} aria-hidden="true" />
                  </span>
                </label>
              </div>

              <div className="rl-scrubber">
                <input
                  type="range"
                  min={0}
                  max={lastFrame}
                  step={1}
                  value={safeFrame}
                  aria-label="Кадр повтора"
                  aria-valuetext={`Кадр ${safeFrame + 1} из ${frames.length}`}
                  onChange={(e) => {
                    setPlaying(false)
                    setFrame(Number(e.target.value))
                  }}
                />
              </div>

              <div className="rl-obs" aria-label="Наблюдение среды в текущем кадре">
                <div className="rl-obs-item">
                  <small>x · позиция тележки</small>
                  <b>{fmt(obs[0], 3)}</b>
                </div>
                <div className="rl-obs-item">
                  <small>v · скорость тележки</small>
                  <b>{fmt(obs[1], 3)}</b>
                </div>
                <div className="rl-obs-item">
                  <small>θ · угол маятника</small>
                  <b>{fmt((obs[2] * 180) / Math.PI, 1)}°</b>
                  <span>{fmt(obs[2], 3)} рад</span>
                </div>
                <div className="rl-obs-item">
                  <small>ω · угловая скорость</small>
                  <b>{fmt(obs[3], 3)}</b>
                </div>
              </div>
              <p className="rl-footnote">
                Наблюдение CartPole: [позиция тележки, её скорость, угол маятника, угловая скорость]. Угол
                показан в градусах и радианах; положительный угол — отклонение вправо. Анимация замедлена для
                наглядности, ползунок позволяет перейти к любому кадру.
              </p>
            </>
          )}

          {!data && !pending && !error && (
            <>
              <div className="rl-cart-frame rl-cart-preview">
                <CartStage obs={[0, 0, 0, 0]} dim />
              </div>
              <div className="rl-note">
                <Info size={17} aria-hidden="true" />
                <span>
                  Нажмите «Запустить повтор»: сервер вернёт кадры эпизода, а здесь появится анимация с
                  управлением, ползунком и наблюдениями среды.
                </span>
              </div>
            </>
          )}
        </>
      )}
    </section>
  )
}

function CartPolePage() {
  const [state, setState] = useState<CartState | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [cartCfg, setCartCfg] = useState<{
    algorithm: CartAlgorithm
    episodes: Record<CartAlgorithm, number>
    seed: number
    device: CartDevice
  }>({
    algorithm: 'dqn',
    episodes: { dqn: 120, cem: 25 },
    seed: 42,
    device: 'cpu',
  })
  const [pending, setPending] = useState('')
  const [actionError, setActionError] = useState('')
  const [notice, setNotice] = useState('')
  const seq = useRef(0)
  const uid = useStableId('rl-cart-')
  const runNav = useRunLocation()
  const journalHref = runJournalHref(RUN_TOOLS.l15cartpole)

  const reload = useCallback(async (silent = false) => {
    const ticket = ++seq.current
    try {
      const raw = await api<unknown>('reinforcement/cartpole')
      if (ticket !== seq.current) return
      const data = normalizeCartState(raw)
      setState(data)
      setInitialError('')
      setSyncError('')
      const request = currentRunRequest()
      setSelectedId((current) => {
        if (request.hasRunParam) return resolveRequestedRun(data.runs, request.requestedId)?.id ?? null
        if (current && data.runs.some((run) => run.id === current)) return current
        return data.runs.find(isActiveRun)?.id ?? data.runs[0]?.id ?? null
      })
    } catch (e) {
      if (ticket !== seq.current) return
      if (silent) setSyncError(errorText(e))
      else setInitialError(errorText(e))
    } finally {
      if (ticket === seq.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void reload(false)
    const onFocus = () => void reload(true)
    const onVisibility = () => {
      if (document.visibilityState === 'visible') void reload(true)
    }
    window.addEventListener('focus', onFocus)
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      seq.current++
      window.removeEventListener('focus', onFocus)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [reload])

  const runs = state?.runs ?? []
  const activeRun = runs.find(isActiveRun) ?? null
  const busyElsewhere = state?.busy ?? null
  const polling = Boolean(activeRun || busyElsewhere || pending)

  useEffect(() => {
    if (!polling) return
    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'hidden') void reload(true)
    }, 1500)
    return () => window.clearInterval(timer)
  }, [polling, reload])

  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const selected = explicitRun
    ? (requestedRun ?? null)
    : (runs.find((run) => run.id === selectedId) ?? null)
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const selectedAlgo = selected ? runAlgorithm(selected) : null

  async function train() {
    if (pending || !state) return
    const episodeCount = cartCfg.episodes[cartCfg.algorithm]
    let problem = ''
    if (!Number.isFinite(episodeCount) || !Number.isInteger(episodeCount) || episodeCount < 10 || episodeCount > 300) {
      problem = 'Число эпизодов (для CEM — поколений поиска) — целое от 10 до 300.'
    } else if (!Number.isFinite(cartCfg.seed) || !Number.isInteger(cartCfg.seed) || cartCfg.seed < 0 || cartCfg.seed > 1000000) {
      problem = 'Seed — целое число от 0 до 1 000 000.'
    }
    if (problem) {
      setActionError(problem)
      setNotice('')
      return
    }
    if (!state.ready || activeRun || busyElsewhere) return
    const body = {
      algorithm: cartCfg.algorithm,
      episodes: episodeCount,
      seed: cartCfg.seed,
      device: cartCfg.device,
    }
    setPending('train')
    setActionError('')
    setNotice('')
    try {
      const raw = await api<unknown>('reinforcement/cartpole/train', body)
      const run = normalizeCartRun(raw)
      if (!run) throw new Error('Сервер не вернул данные нового запуска.')
      setState((current) =>
        current ? { ...current, runs: [run, ...current.runs.filter((item) => item.id !== run.id)] } : current,
      )
      setSelectedId(run.id)
      runNav.selectRun(run.id)
      setNotice(
        `Запуск ${shortId(run.id)} создан: ${CART_ALGO_LABEL[body.algorithm]} · ${body.episodes} ${body.algorithm === 'cem' ? 'покол.' : 'эп.'} · seed ${body.seed}.`,
      )
      await reload(true)
    } catch (e) {
      setActionError(errorText(e))
      await reload(true)
    } finally {
      setPending('')
    }
  }

  async function cancel(run: CartRun) {
    if (pending) return
    setPending(`cancel:${run.id}`)
    setActionError('')
    setNotice('')
    try {
      const raw = await api<unknown>(`neural/${encodeURIComponent(run.id)}/cancel`, {})
      const updated = normalizeCartRun(raw)
      if (updated) {
        setState((current) =>
          current
            ? { ...current, runs: current.runs.map((item) => (item.id === updated.id ? updated : item)) }
            : current,
        )
      }
      setNotice(`Запуск ${shortId(run.id)} остановлен.`)
      await reload(true)
    } catch (e) {
      setActionError(errorText(e))
      await reload(true)
    } finally {
      setPending('')
    }
  }

  if (!state) {
    return (
      <section className="panel rl-panel" aria-live="polite">
        {loading ? (
          <Loading label="Проверяем готовность среды CartPole…" />
        ) : (
          <RunNotFound
            kind="error"
            runId={runNav.requestedId}
            error={initialError || 'Не удалось загрузить состояние CartPole.'}
            journalHref={journalHref}
            labHref={runNav.labHref}
            onRetry={() => {
              setLoading(true)
              setInitialError('')
              void reload(false)
            }}
          />
        )}
      </section>
    )
  }

  const locked =
    !state.ready || Boolean(activeRun) || Boolean(busyElsewhere) || pending !== '' || loading
  const currentEpisodes = cartCfg.episodes[cartCfg.algorithm]
  const algoOptions = [
    { key: 'dqn' as const, label: 'DQN', hint: 'Deep Q-Learning' },
    { key: 'cem' as const, label: 'CEM', hint: 'Cross-Entropy Method' },
  ]

  return (
    <div className="rl-cart-layout">
      <div className="rl-side">
        <section className="panel rl-panel" aria-label="Новое обучение CartPole">
          <div className="rl-panel-head">
            <h2>
              <SlidersHorizontal size={18} aria-hidden="true" /> Новое обучение
            </h2>
          </div>

          {!state.ready && (
            <div className="rl-alert" role="alert">
              <TriangleAlert size={17} aria-hidden="true" />
              <span>{state.reason || 'Обучение CartPole недоступно: окружение не готово.'}</span>
            </div>
          )}
          {busyElsewhere && (
            <a className="rl-banner info" href={busyElsewhere.href}>
              <Info size={16} aria-hidden="true" />
              <span>
                Сейчас занято: {busyElsewhere.title || 'другое задание'}. Дождитесь завершения, чтобы запустить
                обучение →
              </span>
            </a>
          )}
          {activeRun && (
            <div className="rl-banner warn" role="status">
              <Spinner size={16} />
              <span>
                Идёт обучение запуска {shortId(activeRun.id)}
                {runAlgorithm(activeRun) ? ` · ${CART_ALGO_LABEL[runAlgorithm(activeRun) as CartAlgorithm]}` : ''}.
                История обновляется автоматически.
              </span>
            </div>
          )}

          <form
            className="rl-form"
            noValidate
            onSubmit={(e) => {
              e.preventDefault()
              void train()
            }}
          >
            <Segmented
              label="Алгоритм"
              value={cartCfg.algorithm}
              options={algoOptions}
              disabled={pending === 'train'}
              onChange={(algorithm) => {
                setCartCfg((current) => ({ ...current, algorithm }))
                setActionError('')
              }}
            />
            <div className="rl-hint-box">
              <b>{CART_ALGO_NAME[cartCfg.algorithm]}.</b> {CART_ALGO_DESC[cartCfg.algorithm]}{' '}
              Ориентир: {cartCfg.algorithm === 'dqn' ? '100–300 эпизодов' : '20–60 поколений'}.
            </div>

            <div className="rl-row-2">
              <div className="rl-field">
                <label htmlFor={`${uid}-episodes`}>
                  {cartCfg.algorithm === 'cem' ? 'Поколений CEM' : 'Эпизодов'}
                </label>
                <input
                  id={`${uid}-episodes`}
                  type="number"
                  min={10}
                  max={300}
                  step={1}
                  value={Number.isFinite(currentEpisodes) ? currentEpisodes : ''}
                  onChange={(e) => {
                    const value = e.target.value === '' ? NaN : Number(e.target.value)
                    setCartCfg((current) => ({
                      ...current,
                      episodes: { ...current.episodes, [current.algorithm]: value },
                    }))
                    setActionError('')
                  }}
                />
                <small>{cartCfg.algorithm === 'dqn' ? 'эпизодов обучения · 10–300' : 'поколений (итераций) поиска · 10–300'}</small>
              </div>
              <div className="rl-field">
                <label htmlFor={`${uid}-seed`}>Seed</label>
                <div className="rl-inline">
                  <input
                    id={`${uid}-seed`}
                    type="number"
                    min={0}
                    max={1000000}
                    step={1}
                    value={Number.isFinite(cartCfg.seed) ? cartCfg.seed : ''}
                    onChange={(e) => {
                      setCartCfg((current) => ({
                        ...current,
                        seed: e.target.value === '' ? NaN : Number(e.target.value),
                      }))
                      setActionError('')
                    }}
                  />
                  <button
                    type="button"
                    className="rl-icon-btn"
                    title="Случайный seed"
                    aria-label="Случайный seed"
                    onClick={() => {
                      setCartCfg((current) => ({ ...current, seed: Math.floor(Math.random() * 1000000) }))
                      setActionError('')
                    }}
                  >
                    <Dices size={16} aria-hidden="true" />
                  </button>
                </div>
                <small>воспроизводимость</small>
              </div>
            </div>

            <div className="rl-field">
              <label htmlFor={`${uid}-device`}>Устройство</label>
              <div className="rl-select">
                <select
                  id={`${uid}-device`}
                  value={cartCfg.device}
                  onChange={(e) => {
                    setCartCfg((current) => ({ ...current, device: e.target.value as CartDevice }))
                    setActionError('')
                  }}
                >
                  <option value="auto">Авто · CUDA, если доступна</option>
                  <option value="cpu">CPU</option>
                  <option value="cuda">CUDA</option>
                </select>
                <ChevronDown size={15} aria-hidden="true" />
              </div>
            </div>

            {actionError && (
              <div className="rl-alert" role="alert">
                <TriangleAlert size={17} aria-hidden="true" />
                <span>{actionError}</span>
              </div>
            )}
            {notice && (
              <div className="rl-banner info" role="status">
                <CircleCheck size={16} aria-hidden="true" />
                <span>{notice}</span>
              </div>
            )}

            <div className="rl-actions">
              <button type="submit" className="primary" disabled={locked}>
                {pending === 'train' ? (
                  <>
                    <Spinner /> Запускаем…
                  </>
                ) : (
                  <>
                    <Play size={16} aria-hidden="true" /> Обучить {CART_ALGO_LABEL[cartCfg.algorithm]}
                  </>
                )}
              </button>
              {activeRun && (
                <button
                  type="button"
                  className="secondary"
                  disabled={pending !== ''}
                  onClick={() => void cancel(activeRun)}
                >
                  {pending === `cancel:${activeRun.id}` ? <Spinner size={15} /> : <Square size={15} aria-hidden="true" />}
                  Остановить
                </button>
              )}
            </div>
            {(activeRun || busyElsewhere) && (
              <small className="rl-footnote">
                {busyElsewhere
                  ? `Сейчас занято: ${busyElsewhere.title || 'другое задание'}.`
                  : `Идёт обучение ${shortId(activeRun?.id ?? '')} — дождитесь завершения или остановите его.`}
              </small>
            )}
          </form>
        </section>

        {!missingRun && <section className="panel rl-panel" aria-label="История запусков CartPole">
          <div className="rl-panel-head">
            <h2>
              <History size={18} aria-hidden="true" /> История запусков
            </h2>
            <span className="rl-chip">{runs.length}</span>
          </div>
          {runs.length === 0 ? (
            <div className="rl-empty rl-empty-sm">
              <History size={26} aria-hidden="true" />
              <p>Запусков пока нет. Настройте обучение и нажмите «Обучить» — сохранённые запуски появятся здесь.</p>
            </div>
          ) : (
            <div className="rl-run-list">
              {runs.map((run) => {
                const algo = runAlgorithm(run)
                const episodes = runEpisodes(run)
                const seed = runSeed(run)
                return (
                  <button
                    key={run.id}
                    type="button"
                    className="rl-run-item"
                    aria-pressed={run.id === selected?.id}
                    onClick={() => {
                      setSelectedId(run.id)
                      runNav.selectRun(run.id)
                      setActionError('')
                      setNotice('')
                    }}
                  >
                    <span className={`rl-run-dot is-${cartStatusClass(run.status)}`} aria-hidden="true" />
                    <span className="rl-run-main">
                      <span className="rl-run-top">
                        <b>{algo ? CART_ALGO_LABEL[algo] : 'Запуск'} · #{shortId(run.id)}</b>
                        <span className={`rl-status is-${cartStatusClass(run.status)}`}>
                          {CART_STATUS_LABEL[run.status] ?? run.status}
                        </span>
                      </span>
                      <small>
                        {episodes !== null ? `${fmtInt(episodes)} ${algo === 'cem' ? 'покол.' : 'эп.'}` : 'длина —'} · seed{' '}
                        {seed !== null ? fmtInt(seed) : '—'} · {deviceLabel(runDevice(run))}
                      </small>
                      <small>
                        {formatDate(run.created)}
                        {run.result ? ` · лучшая оценка ${fmt(run.result.best_score, 1)}` : ''}
                      </small>
                    </span>
                  </button>
                )
              })}
            </div>
          )}
          {syncError && <Alert message={syncError} onRetry={() => void reload(true)} />}
        </section>}
      </div>

      <div className="rl-main">
        {missingRun ? (
          <RunNotFound
            runId={runNav.requestedId}
            journalHref={journalHref}
            labHref={runNav.labHref}
          />
        ) : (
          <RunPanel run={selected} />
        )}
        {selected && (
          <ReplayPanel key={`${selected.id}:${selectedAlgo ?? 'run'}`} run={selected} ready={state.ready} reason={state.reason} />
        )}
      </div>
    </div>
  )
}

/* ───────────────────────── page shell ───────────────────────── */

const RL_PAGES = [
  {
    key: '',
    tab: 'Многорукие бандиты',
    badge: 'L15 · Бандиты',
    icon: <Dices size={17} aria-hidden="true" />,
    intro:
      'Агент выбирает один из рычагов и видит только награду. Сравните случайную, жадную, ε-жадную и softmax-стратегии на одной задаче о многоруком бандите: как исследование влияет на среднюю награду и сожаление.',
  },
  {
    key: 'mdp',
    tab: 'MDP-лабиринт',
    badge: 'L15 · MDP',
    icon: <Route size={17} aria-hidden="true" />,
    intro:
      'В MDP награда зависит от последовательности действий. Посмотрите, как value iteration, policy iteration и Q-learning заполняют ценности состояний и строят политику на одном поле; меняйте γ и вероятность скольжения.',
  },
  {
    key: 'cartpole',
    tab: 'CartPole',
    badge: 'L15 · CartPole',
    icon: <Activity size={17} aria-hidden="true" />,
    intro:
      'Агент учится удерживать перевёрнутый маятник на тележке. Запустите обучение DQN или CEM, следите за наградой по эпизодам и проверьте сохранённую политику в пошаговом повторе.',
  },
] as const

function pageKey(page: string): string {
  let key = (page ?? '').trim()
  if (key.startsWith('lab/l15')) key = key.slice('lab/l15'.length)
  key = key.replace(/^\/+/, '').split('/')[0]
  if (key === 'bandit' || key === 'bandits') return ''
  return key
}

export default function Reinforcement({ page }: { page: string; route?: string }) {
  const key = pageKey(page)
  const current = RL_PAGES.find((item) => item.key === key) ?? RL_PAGES[0]
  return (
    <section className="rl">
      <div className="rl-head">
        <div>
          <h1>
            Обучение с подкреплением <span className="badge">{current.badge}</span>
          </h1>
          <p className="rl-lead">{current.intro}</p>
        </div>
        <div className="rl-tabs" role="navigation" aria-label="Разделы лаборатории L15">
          {RL_PAGES.map((item) => (
            <a
              key={item.key}
              className={item.key === current.key ? 'primary' : 'secondary'}
              aria-current={item.key === current.key ? 'page' : undefined}
              href={'#lab/l15' + (item.key ? '/' + item.key : '')}
            >
              {item.icon}
              {item.tab}
            </a>
          ))}
          <a className="secondary" href="#course/14/0">
            <BookOpen size={17} aria-hidden="true" /> Лекция L15
          </a>
          <a className="secondary" href="#course/exercises/l15">
            <CircleCheck size={17} aria-hidden="true" /> Упражнения L15
          </a>
        </div>
      </div>

      {current.key === 'mdp' ? (
        <MdpPage />
      ) : current.key === 'cartpole' ? (
        <CartPolePage />
      ) : (
        <BanditPage />
      )}
    </section>
  )
}
