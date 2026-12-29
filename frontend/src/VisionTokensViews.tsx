import {
  useEffect,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import {
  ALL_TOKEN_STATS,
  DIM,
  IMAGE_SIZE,
  PE_SCALE,
  PIXEL_LEVELS,
  clamp,
  fmt,
  fmtHex,
  fmtInt,
  patchWord,
  tokenLabel,
  type PatchData,
  type PatchSize,
  type QueryMode,
  type VisionDemo,
} from './visionTokenMath'

/* ---------- Цветовые шкалы ---------- */

const HEAT_STOPS: [number, [number, number, number]][] = [
  [0, [255, 248, 231]],
  [0.25, [255, 224, 138]],
  [0.5, [249, 169, 79]],
  [0.72, [236, 95, 76]],
  [0.88, [194, 47, 107]],
  [1, [122, 26, 99]],
]

const lerp = (a: number, b: number, t: number) => a + (b - a) * t

export function heatRgb(t: number): [number, number, number] {
  const x = clamp(t, 0, 1)
  for (let i = 0; i < HEAT_STOPS.length - 1; i++) {
    const [t0, c0] = HEAT_STOPS[i]
    const [t1, c1] = HEAT_STOPS[i + 1]
    if (x <= t1) {
      const k = t1 === t0 ? 0 : (x - t0) / (t1 - t0)
      return [Math.round(lerp(c0[0], c1[0], k)), Math.round(lerp(c0[1], c1[1], k)), Math.round(lerp(c0[2], c1[2], k))]
    }
  }
  return HEAT_STOPS[HEAT_STOPS.length - 1][1]
}

export const heatColor = (t: number) => {
  const [r, g, b] = heatRgb(t)
  return `rgb(${r}, ${g}, ${b})`
}

function luminance(rgb: [number, number, number]) {
  const lin = (c: number) => {
    const x = c / 255
    return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4
  }
  return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
}

export function heatTextColor(t: number) {
  return luminance(heatRgb(t)) < 0.38 ? '#ffffff' : '#1c2033'
}

export const heatCss = () =>
  `linear-gradient(90deg, ${HEAT_STOPS.map(([t, c]) => `rgb(${c.join(', ')}) ${Math.round(t * 100)}%`).join(', ')})`

/** Заливка и цвет текста для знакового числа: синий — минус, фиолетовый — плюс. */
export function signedTint(v: number, scale = 1): { background: string; color: string } {
  const t = clamp(v / (scale || 1), -1, 1)
  const a = Math.abs(t)
  const target = t >= 0 ? [104, 71, 238] : [47, 111, 237]
  const base = [245, 246, 251]
  const mix = (i: number) => Math.round(lerp(base[i], target[i], a * 0.9))
  return {
    background: `rgb(${mix(0)}, ${mix(1)}, ${mix(2)})`,
    color: a > 0.72 ? '#ffffff' : '#1c2033',
  }
}

/* ---------- Редактируемое поле 28×28 ---------- */

const CELL = 20
const CANVAS_SIZE = IMAGE_SIZE * CELL

function paintOriginal(
  canvas: HTMLCanvasElement,
  pixels: number[],
  patchSize: PatchSize,
  selectedPatch: number,
  showGrid: boolean,
) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.imageSmoothingEnabled = false
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
  ctx.fillStyle = '#fbfaf6'
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const t = clamp((pixels[y * IMAGE_SIZE + x] ?? 0) / PIXEL_LEVELS, 0, 1)
      if (t <= 0) continue
      ctx.fillStyle = `rgb(${Math.round(lerp(251, 27, t))}, ${Math.round(lerp(250, 32, t))}, ${Math.round(lerp(246, 59, t))})`
      ctx.fillRect(x * CELL, y * CELL, CELL, CELL)
    }
  }
  if (!showGrid) return
  const g = IMAGE_SIZE / patchSize
  ctx.lineWidth = 2
  ctx.strokeStyle = 'rgba(104, 71, 238, 0.38)'
  for (let k = 1; k < g; k++) {
    const pos = k * patchSize * CELL
    ctx.beginPath()
    ctx.moveTo(pos, 0)
    ctx.lineTo(pos, CANVAS_SIZE)
    ctx.moveTo(0, pos)
    ctx.lineTo(CANVAS_SIZE, pos)
    ctx.stroke()
  }
  const pr = Math.floor(selectedPatch / g)
  const pc = selectedPatch % g
  const x = pc * patchSize * CELL
  const y = pr * patchSize * CELL
  const w = patchSize * CELL
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)'
  ctx.lineWidth = 6
  ctx.strokeRect(x + 3, y + 3, w - 6, w - 6)
  ctx.strokeStyle = '#5535e0'
  ctx.lineWidth = 3
  ctx.strokeRect(x + 3, y + 3, w - 6, w - 6)
}

function stampBrush(buf: number[], cx: number, cy: number, radius: number, erase: boolean) {
  const soft = 1.0
  const reach = radius + soft
  const y0 = Math.max(0, Math.floor(cy - reach - 0.5))
  const y1 = Math.min(IMAGE_SIZE - 1, Math.ceil(cy + reach - 0.5))
  const x0 = Math.max(0, Math.floor(cx - reach - 0.5))
  const x1 = Math.min(IMAGE_SIZE - 1, Math.ceil(cx + reach - 0.5))
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy)
      const w = clamp((radius + soft - d) / soft, 0, 1)
      if (w <= 0) continue
      const idx = y * IMAGE_SIZE + x
      if (erase) {
        buf[idx] = Math.round(buf[idx] * (1 - clamp(w * 1.7, 0, 1)))
      } else {
        const level = Math.round(PIXEL_LEVELS * clamp(w * 1.1, 0, 1))
        if (level > buf[idx]) buf[idx] = level
      }
    }
  }
}

const brushRadius = (brush: number) => 0.95 + (brush - 1) * 0.8

function strokeSegment(buf: number[], x0: number, y0: number, x1: number, y1: number, brush: number, erase: boolean) {
  const radius = brushRadius(brush)
  const dist = Math.hypot(x1 - x0, y1 - y0)
  const steps = Math.max(1, Math.ceil(dist / 0.45))
  for (let s = 1; s <= steps; s++) {
    stampBrush(buf, x0 + ((x1 - x0) * s) / steps, y0 + ((y1 - y0) * s) / steps, radius, erase)
  }
}

export function DigitEditorCanvas({
  pixels,
  patchSize,
  selectedPatch,
  showGrid,
  tool,
  brush,
  onPixels,
}: {
  pixels: number[]
  patchSize: PatchSize
  selectedPatch: number
  showGrid: boolean
  tool: 'brush' | 'eraser'
  brush: number
  onPixels: (next: number[]) => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const pixelsRef = useRef(pixels)
  pixelsRef.current = pixels
  const strokeRef = useRef({ active: false, x: 0, y: 0 })

  useEffect(() => {
    if (ref.current) paintOriginal(ref.current, pixels, patchSize, selectedPatch, showGrid)
  }, [pixels, patchSize, selectedPatch, showGrid])

  const pointOf = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    return {
      x: clamp(((event.clientX - rect.left) / rect.width) * IMAGE_SIZE, 0.01, IMAGE_SIZE - 0.01),
      y: clamp(((event.clientY - rect.top) / rect.height) * IMAGE_SIZE, 0.01, IMAGE_SIZE - 0.01),
    }
  }

  const start = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (event.button !== undefined && event.button !== 0 && event.pointerType === 'mouse') return
    event.preventDefault()
    try {
      event.currentTarget.setPointerCapture(event.pointerId)
    } catch {
      /* синтетические события могут не поддерживать захват */
    }
    const p = pointOf(event)
    const next = pixelsRef.current.slice()
    stampBrush(next, p.x, p.y, brushRadius(brush), tool === 'eraser')
    pixelsRef.current = next
    strokeRef.current = { active: true, x: p.x, y: p.y }
    onPixels(next)
  }

  const move = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!strokeRef.current.active) return
    event.preventDefault()
    const p = pointOf(event)
    const next = pixelsRef.current.slice()
    strokeSegment(next, strokeRef.current.x, strokeRef.current.y, p.x, p.y, brush, tool === 'eraser')
    pixelsRef.current = next
    strokeRef.current.x = p.x
    strokeRef.current.y = p.y
    onPixels(next)
  }

  const end = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!strokeRef.current.active) return
    strokeRef.current.active = false
    try {
      event.currentTarget.releasePointerCapture(event.pointerId)
    } catch {
      /* уже отпущено */
    }
  }

  return (
    <canvas
      ref={ref}
      width={CANVAS_SIZE}
      height={CANVAS_SIZE}
      className="vit10-canvas vit10-canvas-edit"
      aria-label="Оригинал 28 на 28: рисуйте цифру мышкой или пальцем. Сетка показывает разбиение на патчи, фиолетовая рамка — выбранный патч."
      onPointerDown={start}
      onPointerMove={move}
      onPointerUp={end}
      onPointerCancel={end}
      onContextMenu={(event) => event.preventDefault()}
    />
  )
}

/* ---------- Карта внимания на патчах ---------- */

function paintAttention(
  canvas: HTMLCanvasElement,
  demo: VisionDemo,
  queryIndex: number,
  selectedPatch: number,
  queryMode: QueryMode,
  hoverPatch: number | null,
) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const p = demo.patchSize
  const g = demo.grid
  const row = demo.attn[queryIndex]
  let maxW = 1e-12
  for (let i = 0; i < demo.patchCount; i++) if (row[i + 1] > maxW) maxW = row[i + 1]

  ctx.imageSmoothingEnabled = false
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)

  for (let pr = 0; pr < g; pr++) {
    for (let pc = 0; pc < g; pc++) {
      const patch = pr * g + pc
      const w = row[patch + 1]
      const t = clamp(w / maxW, 0, 1)
      const x0 = pc * p * CELL
      const y0 = pr * p * CELL
      const size = p * CELL
      ctx.fillStyle = heatColor(t)
      ctx.fillRect(x0, y0, size, size)

      const ink = heatTextColor(t)
      ctx.fillStyle = ink
      for (let a = 0; a < p; a++) {
        for (let b = 0; b < p; b++) {
          const v = demo.pixelsInt[(pr * p + a) * IMAGE_SIZE + (pc * p + b)] / PIXEL_LEVELS
          if (v <= 0) continue
          ctx.globalAlpha = clamp(0.22 + 0.78 * v, 0, 1)
          ctx.fillRect((pc * p + b) * CELL, (pr * p + a) * CELL, CELL, CELL)
        }
      }
      ctx.globalAlpha = 1
    }
  }

  // Сетка патчей: светлая подложка + тёмная линия, чтобы границы читались на любом цвете.
  for (let k = 1; k < g; k++) {
    const pos = k * p * CELL
    ctx.beginPath()
    ctx.moveTo(pos, 0)
    ctx.lineTo(pos, CANVAS_SIZE)
    ctx.moveTo(0, pos)
    ctx.lineTo(CANVAS_SIZE, pos)
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.72)'
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.strokeStyle = 'rgba(24, 28, 51, 0.55)'
    ctx.lineWidth = 1.6
    ctx.stroke()
  }
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)'
  ctx.lineWidth = 4
  ctx.strokeRect(2, 2, CANVAS_SIZE - 4, CANVAS_SIZE - 4)
  ctx.strokeStyle = 'rgba(24, 28, 51, 0.6)'
  ctx.lineWidth = 1.6
  ctx.strokeRect(2, 2, CANVAS_SIZE - 4, CANVAS_SIZE - 4)

  if (hoverPatch !== null && hoverPatch !== selectedPatch) {
    const hx = (hoverPatch % g) * p * CELL
    const hy = Math.floor(hoverPatch / g) * p * CELL
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)'
    ctx.lineWidth = 5
    ctx.strokeRect(hx + 3, hy + 3, p * CELL - 6, p * CELL - 6)
    ctx.strokeStyle = 'rgba(28, 32, 51, 0.65)'
    ctx.lineWidth = 2
    ctx.strokeRect(hx + 3, hy + 3, p * CELL - 6, p * CELL - 6)
  }

  const sx = (selectedPatch % g) * p * CELL
  const sy = Math.floor(selectedPatch / g) * p * CELL
  const sw = p * CELL
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.96)'
  ctx.lineWidth = 7
  ctx.strokeRect(sx + 4, sy + 4, sw - 8, sw - 8)
  ctx.strokeStyle = '#4f2fe0'
  ctx.lineWidth = 3.5
  ctx.strokeRect(sx + 4, sy + 4, sw - 8, sw - 8)

  if (queryMode === 'patch') {
    const r = 17
    const cx = sx + 24
    const cy = sy + 24
    ctx.beginPath()
    ctx.arc(cx, cy, r, 0, Math.PI * 2)
    ctx.fillStyle = '#4f2fe0'
    ctx.fill()
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 2.5
    ctx.stroke()
    ctx.fillStyle = '#ffffff'
    ctx.font = '700 18px Onest, Arial, sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText('Q', cx, cy + 1)
  }
}

export function AttentionMapCanvas({
  demo,
  queryIndex,
  selectedPatch,
  queryMode,
  onSelectPatch,
}: {
  demo: VisionDemo
  queryIndex: number
  selectedPatch: number
  queryMode: QueryMode
  onSelectPatch: (patch: number) => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<number | null>(null)

  useEffect(() => {
    if (ref.current) paintAttention(ref.current, demo, queryIndex, selectedPatch, queryMode, hover)
  }, [demo, queryIndex, selectedPatch, queryMode, hover])

  const patchAt = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const g = demo.grid
    const col = clamp(Math.floor(((event.clientX - rect.left) / rect.width) * g), 0, g - 1)
    const row = clamp(Math.floor(((event.clientY - rect.top) / rect.height) * g), 0, g - 1)
    return row * g + col
  }

  return (
    <canvas
      ref={ref}
      width={CANVAS_SIZE}
      height={CANVAS_SIZE}
      className="vit10-canvas vit10-canvas-map"
      aria-label={`Карта внимания запроса «${tokenLabel(queryIndex)}» к патчам ${demo.grid} на ${demo.grid}. Нажмите на патч, чтобы выбрать его.`}
      onPointerMove={(event) => {
        const p = patchAt(event)
        if (p !== hover) setHover(p)
      }}
      onPointerLeave={() => setHover(null)}
      onClick={(event) => {
        const rect = event.currentTarget.getBoundingClientRect()
        const g = demo.grid
        const col = clamp(Math.floor(((event.clientX - rect.left) / rect.width) * g), 0, g - 1)
        const row = clamp(Math.floor(((event.clientY - rect.top) / rect.height) * g), 0, g - 1)
        onSelectPatch(row * g + col)
      }}
    />
  )
}

/* ---------- Матрица внимания N×N ---------- */

const MATRIX_SIZE = 640
const MATRIX_LEFT = 48
const MATRIX_TOP = 14
const MATRIX_PLOT = 580

function paintMatrix(canvas: HTMLCanvasElement, demo: VisionDemo, queryIndex: number) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const n = demo.tokenCount
  const cell = MATRIX_PLOT / n
  let maxA = 1e-12
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (demo.attn[i][j] > maxA) maxA = demo.attn[i][j]

  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, MATRIX_SIZE, MATRIX_SIZE)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      ctx.fillStyle = heatColor(clamp(demo.attn[i][j] / maxA, 0, 1))
      ctx.fillRect(MATRIX_LEFT + j * cell, MATRIX_TOP + i * cell, cell + 0.35, cell + 0.35)
    }
  }
  if (n <= 20) {
    ctx.strokeStyle = 'rgba(255,255,255,0.38)'
    ctx.lineWidth = 0.8
    for (let k = 1; k < n; k++) {
      const pos = k * cell
      ctx.beginPath()
      ctx.moveTo(MATRIX_LEFT + pos, MATRIX_TOP)
      ctx.lineTo(MATRIX_LEFT + pos, MATRIX_TOP + MATRIX_PLOT)
      ctx.moveTo(MATRIX_LEFT, MATRIX_TOP + pos)
      ctx.lineTo(MATRIX_LEFT + MATRIX_PLOT, MATRIX_TOP + pos)
      ctx.stroke()
    }
  }
  ctx.strokeStyle = '#cfd3e4'
  ctx.lineWidth = 1
  ctx.strokeRect(MATRIX_LEFT - 0.5, MATRIX_TOP - 0.5, MATRIX_PLOT + 1, MATRIX_PLOT + 1)

  const qy = MATRIX_TOP + queryIndex * cell
  ctx.strokeStyle = 'rgba(255,255,255,0.96)'
  ctx.lineWidth = 5.5
  ctx.strokeRect(MATRIX_LEFT - 3, qy - 1.5, MATRIX_PLOT + 6, cell + 3)
  ctx.strokeStyle = '#5535e0'
  ctx.lineWidth = 2.6
  ctx.strokeRect(MATRIX_LEFT - 3, qy - 1.5, MATRIX_PLOT + 6, cell + 3)

  ctx.textBaseline = 'middle'
  const small = n > 20
  // Подписи столбцов (ключи).
  ctx.font = `600 ${small ? 9.5 : 11}px Onest, Arial, sans-serif`
  ctx.textAlign = 'center'
  for (let j = 0; j < n; j++) {
    const show = !small || j === 0 || (j - 1) % demo.grid === 0 || j === n - 1
    if (!show) continue
    const label = j === 0 ? 'C' : String(j - 1)
    ctx.fillStyle = j === 0 ? '#5535e0' : '#676f85'
    ctx.fillText(label, MATRIX_LEFT + (j + 0.5) * cell, MATRIX_TOP + MATRIX_PLOT + 13)
  }
  // Подписи строк (запросы).
  ctx.font = `600 ${small ? 9.5 : 11}px Onest, Arial, sans-serif`
  ctx.textAlign = 'right'
  for (let i = 0; i < n; i++) {
    const show = !small || i === 0 || i === 1 || (i - 1) % demo.grid === 0 || i === n - 1 || i === queryIndex
    if (!show) continue
    const label = i === 0 ? 'C' : String(i - 1)
    const isQuery = i === queryIndex
    ctx.fillStyle = isQuery ? '#5535e0' : '#676f85'
    ctx.font = `700 ${small ? 9.5 : 11}px Onest, Arial, sans-serif`
    ctx.fillText(label, MATRIX_LEFT - 7, MATRIX_TOP + (i + 0.5) * cell)
  }
  ctx.fillStyle = '#676f85'
  ctx.font = '600 11px Onest, Arial, sans-serif'
  ctx.textAlign = 'center'
  ctx.fillText('ключи j (к кому обращаемся) →', MATRIX_LEFT + MATRIX_PLOT / 2, MATRIX_SIZE - 11)
  ctx.save()
  ctx.translate(12, MATRIX_TOP + MATRIX_PLOT / 2)
  ctx.rotate(-Math.PI / 2)
  ctx.textAlign = 'center'
  ctx.fillText('запросы i (кто спрашивает) →', 0, 0)
  ctx.restore()
}

export function AttentionMatrixCanvas({
  demo,
  queryIndex,
  onPickQuery,
}: {
  demo: VisionDemo
  queryIndex: number
  onPickQuery: (tokenIndex: number) => void
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (ref.current) paintMatrix(ref.current, demo, queryIndex)
  }, [demo, queryIndex])

  const pick = (event: ReactMouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = ((event.clientX - rect.left) / rect.width) * MATRIX_SIZE
    const y = ((event.clientY - rect.top) / rect.height) * MATRIX_SIZE
    const cell = MATRIX_PLOT / demo.tokenCount
    if (x < MATRIX_LEFT || y < MATRIX_TOP) return
    const row = Math.floor((y - MATRIX_TOP) / cell)
    const col = Math.floor((x - MATRIX_LEFT) / cell)
    if (row >= 0 && row < demo.tokenCount && col >= 0 && col < demo.tokenCount) onPickQuery(row)
  }

  return (
    <canvas
      ref={ref}
      width={MATRIX_SIZE}
      height={MATRIX_SIZE}
      className="vit10-matrix"
      aria-label={`Матрица внимания ${demo.tokenCount} на ${demo.tokenCount}: строка — запрос, столбец — ключ. Клик по строке выбирает запрос.`}
      onClick={pick}
    />
  )
}

/* ---------- Векторные ячейки, распрямление, мини-патч ---------- */

export function ValueChips({
  values,
  scale = 1,
  digits = 3,
  label,
}: {
  values: number[]
  scale?: number
  digits?: number
  label?: string
}) {
  return (
    <div className="vit10-vec" role="list" aria-label={label}>
      {values.map((v, i) => {
        const tint = signedTint(v, scale)
        return (
          <span
            key={i}
            role="listitem"
            className="vit10-vec-cell"
            style={{ background: tint.background, color: tint.color }}
            title={`${label ? label + '[' + i + ']' : 'компонента ' + i} = ${fmt(v, digits)}`}
          >
            <small>{i}</small>
            <b>{fmt(v, digits)}</b>
          </span>
        )
      })}
    </div>
  )
}

export function FlatStrip({ patch, patchSize }: { patch: PatchData; patchSize: PatchSize }) {
  return (
    <div
      className="vit10-flat"
      role="list"
      aria-label={`Распрямлённый вектор выбранного патча длины ${patch.pixelsInt.length}: значения по строкам патча`}
    >
      {patch.pixelsInt.map((v, k) => {
        const t = v / PIXEL_LEVELS
        return (
          <span
            key={k}
            role="listitem"
            className="vit10-flat-cell"
            style={{
              background: `rgb(${Math.round(lerp(251, 27, t))}, ${Math.round(lerp(250, 32, t))}, ${Math.round(lerp(246, 59, t))})`,
              color: t > 0.45 ? '#ffffff' : '#5b6078',
            }}
            title={`x_p[${k}] = ${v}/${PIXEL_LEVELS} = ${fmt(t)} (строка ${Math.floor(k / patchSize) + 1}, столбец ${(k % patchSize) + 1})`}
          >
            <small>{k}</small>
            <b>{fmtHex(v)}</b>
          </span>
        )
      })}
    </div>
  )
}

export function PatchPreview({ patch, patchSize }: { patch: PatchData; patchSize: PatchSize }) {
  return (
    <div
      className={`vit10-patchgrid${patchSize >= 14 ? ' vit10-patchgrid-dense' : ''}`}
      style={{ gridTemplateColumns: `repeat(${patchSize}, minmax(0, 1fr))` }}
      role="img"
      aria-label={`Пиксели выбранного патча ${patchSize} на ${patchSize}; значения в hex от 0 до F`}
    >
      {patch.pixelsInt.map((v, k) => {
        const t = v / PIXEL_LEVELS
        return (
          <span
            key={k}
            className="vit10-patchcell"
            style={{
              background: `rgb(${Math.round(lerp(251, 27, t))}, ${Math.round(lerp(250, 32, t))}, ${Math.round(lerp(246, 59, t))})`,
              color: t > 0.45 ? '#ffffff' : '#6a6f85',
            }}
            title={`x_p[${k}] = ${v}/${PIXEL_LEVELS} = ${fmt(t)} (строка ${Math.floor(k / patchSize) + 1}, столбец ${(k % patchSize) + 1})`}
          >
            {patchSize <= 7 ? fmtHex(v) : ''}
          </span>
        )
      })}
    </div>
  )
}

/* ---------- Позиционное кодирование ---------- */

export function PositionGrid({ demo, selectedPatch }: { demo: VisionDemo; selectedPatch: number }) {
  const n = demo.tokenCount
  const g = demo.grid
  const selCol = selectedPatch + 1
  const cols = `repeat(${n}, minmax(0, 1fr))`
  return (
    <div className="vit10-pos-wrap">
      <div className="vit10-pos-labels" aria-hidden="true">
        {Array.from({ length: DIM }, (_, d) => (
          <span key={d}>d{d}</span>
        ))}
      </div>
      <div className="vit10-pos-main">
        <div className="vit10-pos-grid" style={{ gridTemplateColumns: cols }} role="img" aria-label="Матрица позиционного кодирования: 8 измерений на N токенов">
          {Array.from({ length: DIM }, (_, d) =>
            Array.from({ length: n }, (_, j) => {
              const v = demo.posEmbed[j][d]
              const tint = signedTint(v, PE_SCALE)
              return (
                <span
                  key={`${d}-${j}`}
                  className={`vit10-pos-cell${j === selCol ? ' is-sel' : ''}${j === 0 ? ' is-cls' : ''}`}
                  style={{ background: tint.background }}
                  title={`${tokenLabel(j)}, d${d}: ${fmt(v)}`}
                />
              )
            }),
          )}
        </div>
        <div className="vit10-pos-axis" style={{ gridTemplateColumns: cols }} aria-hidden="true">
          {Array.from({ length: n }, (_, j) => {
            const label = j === 0 ? 'C' : String(j - 1)
            const show = n <= 20 || j === 0 || (j - 1) % g === 0 || j === n - 1
            return (
              <span key={j} className={j === 0 ? 'is-cls' : j === selCol ? 'is-sel' : ''}>
                {show ? label : ''}
              </span>
            )
          })}
        </div>
      </div>
    </div>
  )
}

/* ---------- Таблица цены N² для трёх размеров патча ---------- */

export function CostCards({
  patchSize,
  onPick,
}: {
  patchSize: PatchSize
  onPick: (p: PatchSize) => void
}) {
  const sizes: PatchSize[] = [4, 7, 14]
  return (
    <div className="vit10-costs" role="group" aria-label="Количество токенов и цена внимания для P = 4, 7 и 14">
      {sizes.map((p) => {
        const s = ALL_TOKEN_STATS[p]
        const active = p === patchSize
        return (
          <button
            key={p}
            type="button"
            className={`vit10-cost${active ? ' is-active' : ''}`}
            aria-pressed={active}
            onClick={() => onPick(p)}
            title={`Переключить размер патча на P = ${p}`}
          >
            <div className="vit10-cost-head">
              <span className="vit10-cost-p">P = {p}</span>
              <span className="vit10-cost-grid">
                {s.grid}×{s.grid} · {s.patchCount} {patchWord(s.patchCount)}
              </span>
            </div>
            <div className="vit10-cost-main">
              <b>{fmtInt(s.pairs)}</b>
              <small>
                N² = {s.tokenCount}² пар токенов
              </small>
            </div>
            <dl className="vit10-cost-rows">
              <div>
                <dt>Токенов N = 1 + {s.patchCount}</dt>
                <dd>{s.tokenCount}</dd>
              </div>
              <div>
                <dt>QKᵀ: N²·d</dt>
                <dd>{fmtInt(s.qk)}</dd>
              </div>
              <div>
                <dt>α·V: N²·d</dt>
                <dd>{fmtInt(s.av)}</dd>
              </div>
              <div>
                <dt>Q, K, V: 3·N·d²</dt>
                <dd>{fmtInt(s.qkv)}</dd>
              </div>
              <div>
                <dt>Проекция патчей: 784·d</dt>
                <dd>{fmtInt(s.proj)}</dd>
              </div>
              <div className="vit10-cost-total">
                <dt>Всего умножений-сложений</dt>
                <dd>{fmtInt(s.total)}</dd>
              </div>
            </dl>
            <div className="vit10-cost-ratio">
              пар в 784² = {fmtInt(s.pixelPairs)} → в {fmtInt(Math.round(s.ratio))} раз больше, чем N²
            </div>
          </button>
        )
      })}
    </div>
  )
}
