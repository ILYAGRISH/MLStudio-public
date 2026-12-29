import { useRef, type CSSProperties, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react'
import { fmt, TYPE_MEANING, type CellType, type Tool } from './segmentationMath'

export type GridKind = 'gt' | 'conf' | 'pred' | 'overlay'

const GRID_LABEL: Record<GridKind, string> = {
  gt: 'Эталон y',
  conf: 'Уверенность p',
  pred: 'Бинарный прогноз M',
  overlay: 'Наложение ошибок TP, FP, FN, TN',
}

/** Тепловая карта вероятности p: от почти белого к синему. */
export function probColor(v: number): string {
  const t = Math.max(0, Math.min(1, v))
  const stops = [
    [244, 245, 255],
    [165, 180, 252],
    [67, 56, 202],
  ]
  const k = t <= 0.5 ? 0 : 1
  const u = k === 0 ? t / 0.5 : (t - 0.5) / 0.5
  const a = stops[k]
  const b = stops[k + 1]
  const c = a.map((x, i) => Math.round(x + (b[i] - x) * u))
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`
}

type MaskGridProps = {
  kind: GridKind
  rows: number
  cols: number
  y: number[]
  p: number[]
  pred: number[]
  cells: CellType[]
  threshold: number
  selected: number
  tool: Tool
  onSelect: (index: number) => void
  onPaint?: (index: number, value: number) => void
  brushValue?: number
  eraseValue?: number
}

export function MaskGrid({
  kind,
  rows,
  cols,
  y,
  p,
  pred,
  cells,
  threshold,
  selected,
  tool,
  onSelect,
  onPaint,
  brushValue = 1,
  eraseValue = 0,
}: MaskGridProps) {
  const ref = useRef<HTMLDivElement>(null)
  const active = useRef(false)
  const last = useRef(-1)
  const editable = kind === 'gt' || kind === 'conf'
  const painting = editable && tool !== 'select' && Boolean(onPaint)
  const paintValue = tool === 'brush' ? brushValue : eraseValue

  /* Определяем ячейку под указателем: мышь и палец работают одинаково. */
  const cellAt = (clientX: number, clientY: number): number | null => {
    const root = ref.current
    if (!root) return null
    const rect = root.getBoundingClientRect()
    if (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom) return null
    const hit = document.elementFromPoint(clientX, clientY) as HTMLElement | null
    const cellEl = hit?.closest('[data-cell]') as HTMLElement | null
    if (cellEl && root.contains(cellEl)) {
      const idx = Number(cellEl.dataset.cell)
      if (Number.isInteger(idx)) return idx
    }
    if (rect.width <= 0 || rect.height <= 0) return null
    const col = Math.min(cols - 1, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * cols)))
    const row = Math.min(rows - 1, Math.max(0, Math.floor(((clientY - rect.top) / rect.height) * rows)))
    return row * cols + col
  }

  const handleDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return
    const idx = cellAt(e.clientX, e.clientY)
    if (idx === null) return
    last.current = idx
    if (painting) {
      e.preventDefault()
      active.current = true
      try {
        e.currentTarget.setPointerCapture(e.pointerId)
      } catch {
        /* синтетические события могут не поддерживать захват указателя */
      }
      onPaint?.(idx, paintValue)
    }
    onSelect(idx)
  }

  const handleMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!active.current || !painting) return
    const idx = cellAt(e.clientX, e.clientY)
    if (idx === null || idx === last.current) return
    e.preventDefault()
    last.current = idx
    onPaint?.(idx, paintValue)
    onSelect(idx)
  }

  const handleEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!active.current) return
    active.current = false
    last.current = -1
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
  }

  const gridClass = ['seg11-grid', 'seg11-grid-int', painting ? 'seg11-grid-live' : ''].filter(Boolean).join(' ')

  const gridStyle = {
    '--cols': cols,
    '--rows': rows,
    '--fs': cols <= 4 ? '14px' : '10px',
  } as CSSProperties

  const showValues = cols <= 4
  const items: ReactNode[] = []

  for (let i = 0; i < rows * cols; i++) {
    const r = Math.floor(i / cols)
    const c = i % cols
    const isSel = i === selected
    let cls = 'seg11-cell'
    let style: CSSProperties | undefined
    let text = ''
    let label = ''

    if (kind === 'gt') {
      const on = y[i] === 1
      cls += on ? ' seg11-gt-on' : ' seg11-gt-off'
      if (showValues) text = on ? '1' : '0'
      label = `${GRID_LABEL.gt}, строка ${r + 1}, столбец ${c + 1}: y = ${y[i]}`
    } else if (kind === 'conf') {
      const v = p[i]
      style = { background: probColor(v), color: v >= 0.75 ? '#ffffff' : '#1c2033' }
      if (showValues) text = fmt(v, 2)
      label = `${GRID_LABEL.conf}, строка ${r + 1}, столбец ${c + 1}: p = ${fmt(v, 2)}`
    } else if (kind === 'pred') {
      const on = pred[i] === 1
      cls += on ? ' seg11-pred-on' : ' seg11-pred-off'
      if (showValues) text = on ? '1' : '0'
      label = `${GRID_LABEL.pred} при θ = ${fmt(threshold, 2)}, строка ${r + 1}, столбец ${c + 1}: M = ${pred[i]}`
    } else {
      const t = cells[i]
      cls += ` seg11-ov-${t.toLowerCase()}`
      text = showValues || t !== 'TN' ? t : ''
      label = `Строка ${r + 1}, столбец ${c + 1}: ${t} — ${TYPE_MEANING[t]}`
    }

    if (isSel) cls += ' seg11-sel'

    items.push(
      <button
        key={i}
        type="button"
        tabIndex={-1}
        data-cell={i}
        className={cls}
        style={style}
        title={label}
        aria-label={label}
        aria-pressed={isSel}
      >
        {text}
      </button>,
    )
  }

  return (
    <div
      ref={ref}
      className={gridClass}
      style={gridStyle}
      role="group"
      aria-label={`${GRID_LABEL[kind]}: сетка ${rows} на ${cols}`}
      onPointerDown={handleDown}
      onPointerMove={handleMove}
      onPointerUp={handleEnd}
      onPointerCancel={handleEnd}
      onLostPointerCapture={() => {
        active.current = false
        last.current = -1
      }}
    >
      {items}
    </div>
  )
}
