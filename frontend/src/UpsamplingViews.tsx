import type { CSSProperties, ReactNode } from 'react'
import { clamp, fmtCell, fmtNum, type Grid, type HeatBounds } from './upsamplingMath'

/* ---------- Цвета теплокарт (общая шкала для всех четырёх методов) ---------- */

type Rgb = [number, number, number]
const ZERO_RGB: Rgb = [245, 246, 251]
const POS_RGB: Rgb = [232, 85, 45]
const NEG_RGB: Rgb = [43, 110, 230]
const INK = '#1c2033'

function mix(a: Rgb, b: Rgb, t: number): Rgb {
  const k = clamp(t, 0, 1)
  return [Math.round(a[0] + (b[0] - a[0]) * k), Math.round(a[1] + (b[1] - a[1]) * k), Math.round(a[2] + (b[2] - a[2]) * k)]
}
const css = (c: Rgb) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`

export function heatBackground(v: number, bounds: HeatBounds): string {
  if (!Number.isFinite(v)) return css(ZERO_RGB)
  if (bounds.diverging) {
    const m = Math.max(Math.abs(bounds.lo), Math.abs(bounds.hi), 1e-9)
    const t = clamp(v / m, -1, 1)
    return css(t >= 0 ? mix(ZERO_RGB, POS_RGB, t) : mix(ZERO_RGB, NEG_RGB, -t))
  }
  const t = bounds.hi > 0 ? clamp(v / bounds.hi, 0, 1) : 0
  return css(mix(ZERO_RGB, POS_RGB, t))
}

export function heatInk(v: number, bounds: HeatBounds): string {
  if (bounds.diverging) {
    const m = Math.max(Math.abs(bounds.lo), Math.abs(bounds.hi), 1e-9)
    return clamp(v / m, -1, 1) < -0.55 ? '#ffffff' : INK
  }
  return INK
}

/* ---------- Теплокарта 8×8 с выбором пикселя ---------- */

export type HeatMapProps = {
  values: Grid
  bounds: HeatBounds
  selected?: { row: number; col: number }
  onPick?: (row: number, col: number) => void
  ariaLabel: string
  className?: string
}

export function HeatMap({ values, bounds, selected, onPick, ariaLabel, className = '' }: HeatMapProps) {
  const n = values[0]?.length ?? 0
  const style = { '--n': n } as CSSProperties
  return (
    <div className={`up11-heat up11-mainheat ${className}`} style={style} role="group" aria-label={ariaLabel}>
      {values.map((line, r) =>
        line.map((v, c) => {
          const isSel = selected?.row === r && selected?.col === c
          const cls = `up11-hcell${isSel ? ' up11-sel' : ''}${onPick ? ' up11-click' : ''}`
          const st = { background: heatBackground(v, bounds), color: heatInk(v, bounds) }
          const title = `y[${r},${c}] = ${fmtNum(v, 4)}${isSel ? ' · выбранный пиксель' : ''}`
          if (!onPick) {
            return (
              <div key={`${r}-${c}`} className={cls} style={st} title={title}>
                <span>{fmtCell(v)}</span>
              </div>
            )
          }
          return (
            <button
              key={`${r}-${c}`}
              type="button"
              className={cls}
              style={st}
              title={`${title}. Нажмите, чтобы выбрать пиксель и шаг.`}
              aria-label={`Выходной пиксель y[${r},${c}] = ${fmtNum(v, 4)}`}
              aria-pressed={isSel}
              onClick={() => onPick(r, c)}
            >
              <span>{fmtCell(v)}</span>
            </button>
          )
        }),
      )}
    </div>
  )
}

/* ---------- Маленькая теплокарта (вход p, ядро, окно, карта E) ---------- */

export type MiniHeatProps = {
  values: Grid
  bounds: HeatBounds
  ariaLabel: string
  /** Клетки «r,c», которые обводятся фиолетовым: они участвуют в расчёте. */
  marks?: string[]
  dimUnmarked?: boolean
  showValues?: boolean
  className?: string
}

export function MiniHeat({
  values,
  bounds,
  ariaLabel,
  marks,
  dimUnmarked = false,
  showValues = true,
  className = '',
}: MiniHeatProps) {
  const n = values[0]?.length ?? 0
  const markSet = new Set(marks ?? [])
  const hasMarks = markSet.size > 0
  return (
    <div className={`up11-heat up11-mini ${className}`} style={{ '--n': n } as CSSProperties} role="group" aria-label={ariaLabel}>
      {values.map((line, r) =>
        line.map((v, c) => {
          const key = `${r},${c}`
          const marked = markSet.has(key)
          const cls = `up11-hcell${marked ? ' up11-mark' : ''}${dimUnmarked && hasMarks && !marked ? ' up11-dim' : ''}`
          return (
            <div
              key={key}
              className={cls}
              style={{ background: heatBackground(v, bounds), color: heatInk(v, bounds) }}
              title={`${ariaLabel}: [${r},${c}] = ${fmtNum(v, 4)}`}
            >
              {showValues && <span>{fmtCell(v)}</span>}
            </div>
          )
        }),
      )}
    </div>
  )
}

export function MiniBlock({ caption, children }: { caption: string; children: ReactNode }) {
  return (
    <div className="up11-miniblock">
      {children}
      <small className="up11-caption">{caption}</small>
    </div>
  )
}

/* ---------- Общая легенда шкалы ---------- */

export function HeatLegend({ bounds }: { bounds: HeatBounds }) {
  if (bounds.diverging) {
    const m = Math.max(Math.abs(bounds.lo), Math.abs(bounds.hi))
    return (
      <div className="up11-legend" aria-label={`Общая шкала от ${fmtNum(-m, 3)} до ${fmtNum(m, 3)}`}>
        <span className="up11-legend-cap">общая шкала</span>
        <span className="up11-legend-num">{fmtNum(-m, 2)}</span>
        <i
          className="up11-legend-bar"
          style={{ background: 'linear-gradient(90deg, rgb(43,110,230), rgb(245,246,251) 50%, rgb(232,85,45))' }}
        />
        <span className="up11-legend-num">{fmtNum(m, 2)}</span>
        <span className="up11-legend-note">0 в центре — ядро даёт отрицательные вклады</span>
      </div>
    )
  }
  return (
    <div className="up11-legend" aria-label={`Общая шкала от 0 до ${fmtNum(bounds.hi, 3)}`}>
      <span className="up11-legend-cap">общая шкала</span>
      <span className="up11-legend-num">0</span>
      <i className="up11-legend-bar" style={{ background: 'linear-gradient(90deg, rgb(245,246,251), rgb(232,85,45))' }} />
      <span className="up11-legend-num">{fmtNum(bounds.hi, 2)}</span>
    </div>
  )
}

/* ---------- Компактная схема U-Net со skip-связями ---------- */

function SvgBlock({
  x,
  y,
  w,
  h,
  tone,
  title,
  sub,
}: {
  x: number
  y: number
  w: number
  h: number
  tone: 'enc' | 'neck' | 'dec' | 'out'
  title: string
  sub: string
}) {
  const cx = x + w / 2
  const cy = y + h / 2
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx="11" className={`up11-svg-block up11-svg-${tone}`} />
      <text x={cx} y={cy - 2} textAnchor="middle" className="up11-svg-title">
        {title}
      </text>
      <text x={cx} y={cy + 13} textAnchor="middle" className="up11-svg-sub">
        {sub}
      </text>
    </g>
  )
}

export function UNetDiagram() {
  return (
    <svg
      viewBox="0 0 900 252"
      className="up11-svg"
      role="img"
      aria-label="Схема U-Net: энкодер 8×8, 4×4, 2×2; декодер поднимает карты обратно до 8×8; skip-связи конкатенируют карты энкодера 4×4 и 8×8 с поднятыми картами декодера"
    >
      <defs>
        <marker id="up11-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="#5c6480" />
        </marker>
        <marker id="up11-arr-skip" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="#6847ee" />
        </marker>
        <marker id="up11-arr-up" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="#e8552d" />
        </marker>
      </defs>

      {/* Карты энкодера */}
      <SvgBlock x={34} y={22} w={132} h={54} tone="enc" title="E · 8×8" sub="вход, C каналов" />
      <SvgBlock x={46} y={106} w={108} h={48} tone="enc" title="4×4" sub="после MaxPool" />
      <SvgBlock x={62} y={180} w={76} h={40} tone="neck" title="2×2" sub="горлышко" />

      {/* Карты декодера */}
      <SvgBlock x={746} y={106} w={108} h={48} tone="dec" title="D1 · 4×4" sub="свёртки после concat" />
      <SvgBlock x={734} y={22} w={132} h={54} tone="out" title="маска 8×8" sub="логиты классов, 1×1" />

      {/* Сжатие */}
      <line x1="100" y1="76" x2="100" y2="102" stroke="#5c6480" strokeWidth="1.8" markerEnd="url(#up11-arr)" />
      <text x="110" y="95" className="up11-svg-lab up11-svg-lab-mut">
        MaxPool 2×2 ↓
      </text>
      <line x1="100" y1="154" x2="100" y2="176" stroke="#5c6480" strokeWidth="1.8" markerEnd="url(#up11-arr)" />
      <text x="110" y="171" className="up11-svg-lab up11-svg-lab-mut">
        MaxPool 2×2 ↓
      </text>

      {/* Подъём из горлышка в D1 */}
      <path
        d="M138 200 H786 Q800 200 800 186 V158"
        fill="none"
        stroke="#e8552d"
        strokeWidth="2"
        markerEnd="url(#up11-arr-up)"
      />
      <text x="470" y="192" textAnchor="middle" className="up11-svg-lab up11-svg-lab-up">
        Up ×2: Upsample / MaxUnpool / ConvTranspose2d
      </text>

      {/* Подъём D1 → выход */}
      <line x1="800" y1="106" x2="800" y2="80" stroke="#e8552d" strokeWidth="2" markerEnd="url(#up11-arr-up)" />
      <text x="790" y="97" textAnchor="end" className="up11-svg-lab up11-svg-lab-up">
        Up ×2
      </text>

      {/* Skip-связи: конкатенация каналов */}
      <line x1="166" y1="38" x2="730" y2="38" stroke="#6847ee" strokeWidth="2" strokeDasharray="6 5" markerEnd="url(#up11-arr-skip)" />
      <text x="450" y="30" textAnchor="middle" className="up11-svg-lab up11-svg-lab-skip">
        skip: concat([up(p); E]) — 8×8
      </text>
      <line x1="154" y1="130" x2="742" y2="130" stroke="#6847ee" strokeWidth="2" strokeDasharray="6 5" markerEnd="url(#up11-arr-skip)" />
      <text x="450" y="122" textAnchor="middle" className="up11-svg-lab up11-svg-lab-skip">
        skip: concat([up; 4×4]) — 4×4
      </text>
    </svg>
  )
}
