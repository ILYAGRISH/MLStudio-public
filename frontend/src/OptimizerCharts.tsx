import { useId, useMemo, type MouseEvent } from 'react'

export type Surface = 'bowl' | 'ravine' | 'beale'
export type AlgorithmId = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam'
export type OptPoint = { x: number; y: number; loss: number; gx: number; gy: number }
export type OptRun = { method: AlgorithmId; rate: number; points: OptPoint[]; diverged: boolean }
export type OptimizerResponse = { runs: OptRun[]; code: string }

export const LIMIT = 4.5

export const ALGORITHMS: { id: AlgorithmId; name: string; short: string; color: string }[] = [
  { id: 'sgd', name: 'SGD', short: 'SGD', color: '#6847ee' },
  { id: 'momentum', name: 'Momentum', short: 'Momentum', color: '#e8590c' },
  { id: 'nesterov', name: 'Nesterov', short: 'Nesterov', color: '#0ea5c4' },
  { id: 'adagrad', name: 'Adagrad', short: 'Adagrad', color: '#3b5bdb' },
  { id: 'rmsprop', name: 'RMSprop', short: 'RMSprop', color: '#cf3d8e' },
  { id: 'adam', name: 'Adam', short: 'Adam', color: '#0a9d78' },
]

export const ALG_BY_ID = Object.fromEntries(ALGORITHMS.map((a) => [a.id, a])) as Record<
  AlgorithmId,
  (typeof ALGORITHMS)[number]
>

export const SURFACES: Record<
  Surface,
  { title: string; formula: string; note: string; min: [number, number]; minLabel: string }
> = {
  bowl: {
    title: 'Чаша',
    formula: 'f(x, y) = (x² + y²) / 2',
    note: 'хорошо обусловленная чаша',
    min: [0, 0],
    minLabel: '(0; 0)',
  },
  ravine: {
    title: 'Овраг',
    formula: 'f(x, y) = (x² + 20y²) / 2',
    note: 'узкий овраг вдоль оси x',
    min: [0, 0],
    minLabel: '(0; 0)',
  },
  beale: {
    title: 'Функция Била',
    formula: 'f(x, y) = Σ (aᵢ + x(yⁱ − 1))²,  a = (1.5; 2.25; 2.625)',
    note: 'извилистая долина',
    min: [3, 0.5],
    minLabel: '(3; 0,5)',
  },
}

export const SURFACE_IDS: Surface[] = ['ravine', 'bowl', 'beale']

export function surfaceLoss(surface: Surface, x: number, y: number) {
  if (surface === 'beale') {
    let total = 0
    let power = 1
    for (const a of [1.5, 2.25, 2.625]) {
      power *= y
      const residual = a + x * (power - 1)
      total += residual * residual
    }
    return total
  }
  const k = surface === 'ravine' ? 20 : 1
  return (x * x + k * y * y) / 2
}

export type RunStatus = 'ok' | 'outside' | 'diverged'

export const outside = (p: OptPoint) => Math.abs(p.x) > LIMIT || Math.abs(p.y) > LIMIT

export function runState(run: OptRun, iter: number): { point: OptPoint; index: number; status: RunStatus } {
  const index = Math.max(0, Math.min(iter, run.points.length - 1))
  const point = run.points[index]
  const status: RunStatus =
    run.diverged && iter >= run.points.length - 1
      ? 'diverged'
      : Math.abs(point.x) > LIMIT || Math.abs(point.y) > LIMIT
        ? 'outside'
        : 'ok'
  return { point, index, status }
}

const SUPER: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
}
export const sup = (n: number) =>
  String(n)
    .split('')
    .map((c) => SUPER[c] ?? c)
    .join('')

export function fmtSci(v: number, digits = 2) {
  const [mantissa, exponent] = v.toExponential(digits).split('e')
  return `${mantissa.replace('.', ',')}·10${sup(Number(exponent))}`
}

export function fmtLoss(v: number) {
  if (!Number.isFinite(v)) return '—'
  if (v === 0) return '0'
  if (v >= 1e5 || v < 1e-3) return fmtSci(v, 2)
  return v.toLocaleString('ru', { maximumFractionDigits: v < 1 ? 4 : 2 })
}

export function fmtCoord(v: number) {
  if (!Number.isFinite(v)) return '—'
  const a = Math.abs(v)
  if (a >= 1e4) return fmtSci(v, 1)
  return v.toLocaleString('ru', { maximumFractionDigits: a < 0.1 ? 4 : 3 })
}

export function fmtRate(v: number) {
  if (v < 0.0001) return v.toExponential(1).replace('.', ',')
  return String(+v.toFixed(5)).replace('.', ',')
}

// SVG geometry: 600 × 600 viewBox, square plot 546 × 546.
const PAD = { l: 46, t: 8, s: 546 }
const CX = PAD.l + PAD.s / 2
const CY = PAD.t + PAD.s / 2
const sx = (x: number) => PAD.l + ((x + LIMIT) / (2 * LIMIT)) * PAD.s
const sy = (y: number) => PAD.t + ((LIMIT - y) / (2 * LIMIT)) * PAD.s
const TICKS = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
const tickLabel = (v: number) => (v < 0 ? '−' + Math.abs(v) : String(v))

// Shared "light valley → dusky plum" heat palette. Trajectories keep their saturated colors.
const STOPS: [number, [number, number, number]][] = [
  [0, [251, 248, 241]],
  [0.16, [250, 240, 226]],
  [0.32, [247, 226, 211]],
  [0.48, [240, 205, 199]],
  [0.62, [228, 178, 192]],
  [0.76, [203, 146, 182]],
  [0.88, [166, 117, 174]],
  [1, [112, 84, 149]],
]
const LUT = Array.from({ length: 256 }, (_, i): [number, number, number] => {
  const t = i / 255
  for (let s = 1; s < STOPS.length; s++) {
    const [t1, c1] = STOPS[s]
    const [t0, c0] = STOPS[s - 1]
    if (t <= t1) {
      const k = (t - t0) / (t1 - t0)
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * k),
        Math.round(c0[1] + (c1[1] - c0[1]) * k),
        Math.round(c0[2] + (c1[2] - c0[2]) * k),
      ]
    }
  }
  return STOPS[STOPS.length - 1][1]
})

const tone = (v: number, vmax: number) => Math.pow(Math.min(1, Math.max(0, v / vmax)), 0.62)

function buildHeat(surface: Surface, vmax: number) {
  const N = 420
  const canvas = document.createElement('canvas')
  canvas.width = N
  canvas.height = N
  const ctx = canvas.getContext('2d')
  if (!ctx) return ''
  const image = ctx.createImageData(N, N)
  const px = image.data
  let p = 0
  for (let j = 0; j < N; j++) {
    const y = LIMIT - ((j + 0.5) / N) * 2 * LIMIT
    for (let i = 0; i < N; i++) {
      const x = -LIMIT + ((i + 0.5) / N) * 2 * LIMIT
      const t = tone(Math.log1p(surfaceLoss(surface, x, y)), vmax)
      const color = LUT[Math.round(t * 255)]
      px[p++] = color[0]
      px[p++] = color[1]
      px[p++] = color[2]
      px[p++] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
  return canvas.toDataURL('image/png')
}

// Isolines evenly spaced in log1p(loss), extracted with marching squares.
function buildContours(surface: Surface, vmax: number) {
  const G = 100
  const xs = Array.from({ length: G + 1 }, (_, i) => -LIMIT + (2 * LIMIT * i) / G)
  const vals: number[][] = []
  for (let j = 0; j <= G; j++) {
    const row: number[] = new Array(G + 1)
    for (let i = 0; i <= G; i++) row[i] = Math.log1p(surfaceLoss(surface, xs[i], xs[j]))
    vals.push(row)
  }
  const minor: string[] = []
  const major: string[] = []
  const LEVELS = 14
  const seg = (a: [number, number], b: [number, number]) =>
    `M${sx(a[0]).toFixed(1)} ${sy(a[1]).toFixed(1)}L${sx(b[0]).toFixed(1)} ${sy(b[1]).toFixed(1)}`
  for (let k = 0; k < LEVELS; k++) {
    const level = (vmax * (k + 1)) / (LEVELS + 1)
    const parts: string[] = []
    for (let j = 0; j < G; j++) {
      for (let i = 0; i < G; i++) {
        const v0 = vals[j][i]
        const v1 = vals[j][i + 1]
        const v2 = vals[j + 1][i + 1]
        const v3 = vals[j + 1][i]
        const pts: [number, number][] = []
        if (v0 > level !== v1 > level)
          pts.push([xs[i] + (xs[i + 1] - xs[i]) * ((level - v0) / (v1 - v0)), xs[j]])
        if (v1 > level !== v2 > level)
          pts.push([xs[i + 1], xs[j] + (xs[j + 1] - xs[j]) * ((level - v1) / (v2 - v1))])
        if (v2 > level !== v3 > level)
          pts.push([xs[i + 1] + (xs[i] - xs[i + 1]) * ((level - v2) / (v3 - v2)), xs[j + 1]])
        if (v3 > level !== v0 > level)
          pts.push([xs[i], xs[j + 1] + (xs[j] - xs[j + 1]) * ((level - v3) / (v0 - v3))])
        if (pts.length < 2) continue
        parts.push(seg(pts[0], pts[1]))
        if (pts.length === 4) parts.push(seg(pts[2], pts[3]))
      }
    }
    ;((k + 1) % 3 === 0 ? major : minor).push(parts.join(''))
  }
  return { minor: minor.join(''), major: major.join('') }
}

function buildVisual(surface: Surface) {
  const G = 48
  let vmax = 0
  for (let j = 0; j <= G; j++) {
    for (let i = 0; i <= G; i++) {
      const x = -LIMIT + (2 * LIMIT * i) / G
      const y = -LIMIT + (2 * LIMIT * j) / G
      vmax = Math.max(vmax, Math.log1p(surfaceLoss(surface, x, y)))
    }
  }
  const heat = buildHeat(surface, vmax)
  const contours = buildContours(surface, vmax)
  return { heat, ...contours }
}

function exitOf(run: OptRun, last: number): { x: number; y: number } | undefined {
  for (let i = 1; i <= last; i++) {
    const a = run.points[i - 1]
    const b = run.points[i]
    if (outside(a) || !outside(b)) continue
    let t = 1
    if (b.x > LIMIT) t = Math.min(t, (LIMIT - a.x) / (b.x - a.x))
    if (b.x < -LIMIT) t = Math.min(t, (-LIMIT - a.x) / (b.x - a.x))
    if (b.y > LIMIT) t = Math.min(t, (LIMIT - a.y) / (b.y - a.y))
    if (b.y < -LIMIT) t = Math.min(t, (-LIMIT - a.y) / (b.y - a.y))
    t = Math.max(0, Math.min(1, t))
    return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t }
  }
  return undefined
}

export function ContourMap({
  surface,
  runs,
  iter,
  start,
  onPick,
}: {
  surface: Surface
  runs?: OptRun[]
  iter: number
  start: { x: number; y: number }
  onPick: (x: number, y: number) => void
}) {
  const clipId = 'opt7-clip-' + useId().replace(/[^a-zA-Z0-9_-]/g, '')
  const visual = useMemo(() => buildVisual(surface), [surface])
  const states = (runs ?? []).map((run) => ({
    run,
    ...runState(run, iter),
    color: ALG_BY_ID[run.method].color,
    name: ALG_BY_ID[run.method].name,
    short: ALG_BY_ID[run.method].short,
  }))
  const warnings = states.filter((s) => s.status !== 'ok')
  const exits = states
    .map((s) => {
      const e = exitOf(s.run, s.index)
      return e ? { ...e, method: s.run.method, color: s.color, short: s.short } : undefined
    })
    .filter((e): e is NonNullable<typeof e> => Boolean(e))

  function pick(e: MouseEvent<SVGSVGElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    if (!rect.width || !rect.height) return
    const vx = ((e.clientX - rect.left) / rect.width) * 600
    const vy = ((e.clientY - rect.top) / rect.height) * 600
    const rawX = -LIMIT + ((vx - PAD.l) / PAD.s) * 2 * LIMIT
    const rawY = LIMIT - ((vy - PAD.t) / PAD.s) * 2 * LIMIT
    const snap = (v: number) => Math.round(Math.min(LIMIT, Math.max(-LIMIT, v)) * 20) / 20
    onPick(snap(rawX), snap(rawY))
  }

  const surfaceInfo = SURFACES[surface]
  const [mx, my] = surfaceInfo.min
  const msx = sx(mx)
  const msy = sy(my)
  const beale = surface === 'beale'
  const stx = sx(start.x)
  const sty = sy(start.y)
  const startLeft = start.x > 1.5
  const startLabelX = stx + (startLeft ? -14 : 14)
  const startLabelY = start.y > 3.4 ? sty + 24 : sty - 13

  const label = {
    fontSize: 11.5,
    fontWeight: 650,
    stroke: '#ffffff',
    strokeWidth: 4,
    paintOrder: 'stroke',
    strokeLinejoin: 'round' as const,
  }

  return (
    <svg
      className="opt7-map"
      viewBox="0 0 600 600"
      preserveAspectRatio="none"
      role="img"
      aria-label={`Карта линий уровня функции «${surfaceInfo.title}» с траекториями оптимизаторов. Нажмите на карту, чтобы выбрать общую стартовую точку.`}
      onClick={pick}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={PAD.l} y={PAD.t} width={PAD.s} height={PAD.s} rx={18} />
        </clipPath>
      </defs>
      <image href={visual.heat} x={PAD.l} y={PAD.t} width={PAD.s} height={PAD.s} preserveAspectRatio="none" />
      <g clipPath={`url(#${clipId})`}>
        {TICKS.map((v) => (
          <line
            key={'gx' + v}
            x1={sx(v)}
            x2={sx(v)}
            y1={PAD.t}
            y2={PAD.t + PAD.s}
            stroke="#2f2a4f"
            strokeOpacity={v === 0 ? 0.15 : 0.055}
            strokeWidth={v === 0 ? 1.1 : 1}
          />
        ))}
        {TICKS.map((v) => (
          <line
            key={'gy' + v}
            x1={PAD.l}
            x2={PAD.l + PAD.s}
            y1={sy(v)}
            y2={sy(v)}
            stroke="#2f2a4f"
            strokeOpacity={v === 0 ? 0.15 : 0.055}
            strokeWidth={v === 0 ? 1.1 : 1}
          />
        ))}
      </g>
      <g clipPath={`url(#${clipId})`} fill="none" strokeLinecap="round" strokeLinejoin="round">
        <path d={visual.minor + visual.major} stroke="#3a2b52" strokeOpacity={0.22} strokeWidth={2.2} />
        <path d={visual.minor} stroke="#ffffff" strokeOpacity={0.62} strokeWidth={1.05} />
        <path d={visual.major} stroke="#ffffff" strokeOpacity={0.86} strokeWidth={1.35} />
      </g>
      <rect
        x={PAD.l}
        y={PAD.t}
        width={PAD.s}
        height={PAD.s}
        rx={18}
        fill="none"
        stroke="#cfc7e0"
        strokeWidth={1.2}
      />
      {TICKS.map((v) => (
        <g key={'tick' + v}>
          <line
            x1={sx(v)}
            x2={sx(v)}
            y1={PAD.t + PAD.s}
            y2={PAD.t + PAD.s + 4}
            stroke="#c9c2d9"
            strokeWidth={1}
          />
          <text x={sx(v)} y={PAD.t + PAD.s + 19} textAnchor="middle" fontSize={11.5} fill="#6b7388">
            {tickLabel(v)}
          </text>
          <line x1={PAD.l - 4} x2={PAD.l} y1={sy(v)} y2={sy(v)} stroke="#c9c2d9" strokeWidth={1} />
          <text x={PAD.l - 8} y={sy(v) + 4} textAnchor="end" fontSize={11.5} fill="#6b7388">
            {tickLabel(v)}
          </text>
        </g>
      ))}
      <text x={PAD.l + PAD.s - 2} y={592} textAnchor="end" fontSize={11} fontWeight={600} fill="#8a91a4">
        x
      </text>
      <text x={8} y={PAD.t + 13} fontSize={11} fontWeight={600} fill="#8a91a4">
        y
      </text>

      <g clipPath={`url(#${clipId})`}>
        {states.map((s) => {
          const pts = s.run.points.slice(0, s.index + 1)
          if (pts.length < 2) return null
          const d = pts
            .map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(2)} ${sy(p.y).toFixed(2)}`)
            .join('')
          return (
            <path
              key={'halo-' + s.run.method}
              d={d}
              fill="none"
              stroke="#ffffff"
              strokeOpacity={0.9}
              strokeWidth={4.4}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )
        })}
        {states.map((s) => {
          const pts = s.run.points.slice(0, s.index + 1)
          if (pts.length < 2) return null
          const d = pts
            .map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(2)} ${sy(p.y).toFixed(2)}`)
            .join('')
          return (
            <path
              key={'line-' + s.run.method}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth={2.5}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )
        })}
        {states.map((s) => {
          const stride = Math.max(1, Math.ceil(s.run.points.length / 90))
          return s.run.points.slice(0, s.index + 1).map((p, i) =>
            i % stride === 0 || i === s.index ? (
              <circle
                key={`${s.run.method}-${i}`}
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={1.9}
                fill={s.color}
                stroke="#ffffff"
                strokeWidth={0.7}
              />
            ) : null,
          )
        })}
        {states.map(
          (s) =>
            !outside(s.point) && (
              <circle
                key={'now-' + s.run.method}
                cx={sx(s.point.x)}
                cy={sy(s.point.y)}
                r={5}
                fill={s.color}
                stroke="#ffffff"
                strokeWidth={2}
              />
            ),
        )}
        {exits.map((e, n) => {
          const ex = sx(e.x)
          const ey = sy(e.y)
          const dx = CX - ex
          const dy = CY - ey
          const len = Math.hypot(dx, dy) || 1
          const dist = 25 + n * 17
          return (
            <g key={'exit-' + e.method}>
              <circle cx={ex} cy={ey} r={4.5} fill={e.color} stroke="#ffffff" strokeWidth={2} />
              <text
                x={ex + (dx / len) * dist}
                y={ey + (dy / len) * dist}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={11.5}
                fontWeight={700}
                fill={e.color}
                stroke="#ffffff"
                strokeWidth={4}
                paintOrder="stroke"
                strokeLinejoin="round"
              >
                {e.short} ↗
              </text>
            </g>
          )
        })}
      </g>

      <g>
        <circle cx={msx} cy={msy} r={11} fill="#ffffff" fillOpacity={0.88} />
        <rect
          x={-5.6}
          y={-5.6}
          width={11.2}
          height={11.2}
          rx={2}
          transform={`translate(${msx} ${msy}) rotate(45)`}
          fill="#1c2033"
          stroke="#ffffff"
          strokeWidth={1.8}
        />
        <text
          x={beale ? msx - 13 : msx + 14}
          y={beale ? msy - 13 : msy + 25}
          textAnchor={beale ? 'end' : 'start'}
          {...label}
          fill="#3b3550"
        >
          минимум {surfaceInfo.minLabel}
        </text>
      </g>
      <g>
        <circle cx={stx} cy={sty} r={10.5} fill="#ffffff" fillOpacity={0.9} />
        <circle cx={stx} cy={sty} r={6.8} fill="none" stroke="#1c2033" strokeWidth={2.4} />
        <circle cx={stx} cy={sty} r={2.3} fill="#1c2033" />
        <text x={startLabelX} y={startLabelY} textAnchor={startLeft ? 'end' : 'start'} {...label} fill="#33394e">
          старт
        </text>
      </g>

      {warnings.map((w, i) => {
        const text = `${w.name}: ${w.status === 'diverged' ? 'расходится' : 'за пределами графика'}`
        const width = 24 + text.length * 6.2
        const x = PAD.l + PAD.s - 10 - width
        const y = PAD.t + 10 + i * 25
        const diverged = w.status === 'diverged'
        return (
          <g key={'warn-' + w.run.method}>
            <title>
              {diverged
                ? `${w.name}: следующая точка выходит за |x| или |y| > 1000 — расчёт остановлен`
                : `${w.name}: точка вышла за пределы области x, y ∈ [−4,5; 4,5]`}
            </title>
            <rect
              x={x}
              y={y}
              width={width}
              height={21}
              rx={7}
              fill="#ffffff"
              fillOpacity={0.94}
              stroke={diverged ? '#f0b6a8' : '#f1cfa4'}
            />
            <circle cx={x + 11} cy={y + 10.5} r={3.3} fill={w.color} />
            <text x={x + 19} y={y + 14.3} fontSize={11} fontWeight={620} fill={diverged ? '#a53a23' : '#945410'}>
              {text}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export function LossChart({ runs, iter, steps }: { runs?: OptRun[]; iter: number; steps: number }) {
  const W = 340
  const H = 206
  const L = 46
  const R = 12
  const T = 10
  const B = 30
  const pw = W - L - R
  const ph = H - T - B
  const losses: number[] = []
  if (runs) {
    for (const run of runs) {
      for (const p of run.points) if (Number.isFinite(p.loss)) losses.push(Math.max(p.loss, 1e-15))
    }
  }
  if (!runs?.length || !losses.length) return <div className="opt7-chart-empty">Нет данных для графика</div>

  const logLo = Math.floor(Math.log10(Math.min(...losses)))
  let logHi = Math.ceil(Math.log10(Math.max(...losses)))
  if (logHi <= logLo) logHi = logLo + 1
  const x = (i: number) => L + (i / Math.max(1, steps)) * pw
  const y = (v: number) => T + ((logHi - Math.log10(Math.max(v, 1e-15))) / (logHi - logLo)) * ph
  const step = Math.max(1, Math.ceil((logHi - logLo) / 4))
  const yTicks: number[] = []
  for (let e = Math.ceil(logLo / step) * step; e <= logHi; e += step) yTicks.push(e)
  const xTicks = [...new Set([0, Math.round(steps / 2), steps])]
  const cursor = Math.min(iter, steps)

  return (
    <svg
      className="opt7-loss-svg"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="График потерь по итерациям, логарифмическая шкала"
    >
      {yTicks.map((e) => (
        <g key={'y' + e}>
          <line
            x1={L}
            x2={L + pw}
            y1={y(Math.pow(10, e))}
            y2={y(Math.pow(10, e))}
            stroke="#e7e8f0"
            strokeDasharray="3 4"
          />
          <text x={L - 7} y={y(Math.pow(10, e)) + 3.5} textAnchor="end" fontSize={10.5} fill="#80879b">
            10{sup(e)}
          </text>
        </g>
      ))}
      <line x1={L} x2={L} y1={T} y2={T + ph} stroke="#d5d8e4" />
      <line x1={L} x2={L + pw} y1={T + ph} y2={T + ph} stroke="#d5d8e4" />
      {xTicks.map((t) => (
        <g key={'x' + t}>
          <line x1={x(t)} x2={x(t)} y1={T + ph} y2={T + ph + 4} stroke="#c9cddb" />
          <text x={x(t)} y={T + ph + 17} textAnchor="middle" fontSize={10.5} fill="#80879b">
            {t}
          </text>
        </g>
      ))}
      <text x={L + pw} y={H - 3} textAnchor="end" fontSize={10} fill="#9aa0b2">
        итерация
      </text>
      <line x1={x(cursor)} x2={x(cursor)} y1={T} y2={T + ph} stroke="#b6a9f6" strokeWidth={1.3} />
      {runs.map((run) => {
        const meta = ALG_BY_ID[run.method]
        const last = Math.max(0, Math.min(iter, run.points.length - 1))
        const pts = run.points.slice(0, last + 1)
        const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(p.loss).toFixed(1)}`).join('')
        const end = pts[pts.length - 1]
        return (
          <g key={run.method}>
            {pts.length > 1 && (
              <path
                d={d}
                fill="none"
                stroke={meta.color}
                strokeWidth={2.1}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}
            {end && (
              <circle cx={x(last)} cy={y(end.loss)} r={3.1} fill={meta.color} stroke="#ffffff" strokeWidth={1.4} />
            )}
          </g>
        )
      })}
    </svg>
  )
}
