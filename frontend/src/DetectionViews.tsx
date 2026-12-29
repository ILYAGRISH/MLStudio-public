import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { fitBox, fmt, IMG, MIN_BOX, type Box, type PrCurve } from './detectionMath'

export type BoxSel = { kind: 'gt' | 'pred'; id: string }
export type PredVisual = 'TP' | 'FP' | 'suppressed' | 'low'

/* ---------- Фото с редактируемыми рамками ---------- */

interface PhotoStageProps {
  gt: Box[]
  preds: Box[]
  selected: BoxSel | null
  predStatus: Record<string, PredVisual>
  gtMatched: Set<string>
  confThreshold: number
  onSelect: (sel: BoxSel | null) => void
  /** Геометрия уже ограничена пределами фото. */
  onChange: (kind: 'gt' | 'pred', id: string, box: { x: number; y: number; w: number; h: number }) => void
}

type Handle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w'

const HANDLES: { h: Handle; fx: number; fy: number }[] = [
  { h: 'nw', fx: 0, fy: 0 },
  { h: 'n', fx: 0.5, fy: 0 },
  { h: 'ne', fx: 1, fy: 0 },
  { h: 'e', fx: 1, fy: 0.5 },
  { h: 'se', fx: 1, fy: 1 },
  { h: 's', fx: 0.5, fy: 1 },
  { h: 'sw', fx: 0, fy: 1 },
  { h: 'w', fx: 0, fy: 0.5 },
]

type Drag =
  | {
      mode: 'move'
      kind: 'gt' | 'pred'
      id: string
      startX: number
      startY: number
      orig: Box
    }
  | {
      mode: 'resize'
      kind: 'gt' | 'pred'
      id: string
      handle: Handle
      startX: number
      startY: number
      orig: Box
    }

const GT_MATCHED = '#0f9b73'
const GT_MISSED = '#e07b00'
const PRED_COLORS: Record<PredVisual, string> = {
  TP: '#6847ee',
  FP: '#e5484d',
  suppressed: '#8b93a8',
  low: '#9aa3b8',
}

function labelWidth(text: string) {
  return Math.max(26, text.length * 5.9 + 12)
}

export function PhotoStage({
  gt,
  preds,
  selected,
  predStatus,
  gtMatched,
  confThreshold,
  onSelect,
  onChange,
}: PhotoStageProps) {
  const svgRef = useRef<SVGSVGElement>(null)
  const [drag, setDrag] = useState<Drag | null>(null)
  const [imgError, setImgError] = useState(false)
  const changeRef = useRef(onChange)
  changeRef.current = onChange

  const toPoint = (clientX: number, clientY: number) => {
    const el = svgRef.current
    if (!el) return { x: 0, y: 0 }
    const r = el.getBoundingClientRect()
    return {
      x: ((clientX - r.left) / Math.max(1, r.width)) * IMG.width,
      y: ((clientY - r.top) / Math.max(1, r.height)) * IMG.height,
    }
  }

  useEffect(() => {
    if (!drag) return
    const move = (ev: PointerEvent) => {
      const p = toPoint(ev.clientX, ev.clientY)
      const dx = p.x - drag.startX
      const dy = p.y - drag.startY
      const o = drag.orig
      if (drag.mode === 'move') {
        const nx = Math.round(o.x + dx)
        const ny = Math.round(o.y + dy)
        const f = fitBox(nx, ny, o.w, o.h)
        changeRef.current(drag.kind, drag.id, f)
        return
      }
      let x = o.x
      let y = o.y
      let w = o.w
      let h = o.h
      const right = o.x + o.w
      const bottom = o.y + o.h
      const hd = drag.handle
      if (hd.includes('e')) w = Math.min(Math.max(MIN_BOX, o.w + dx), IMG.width - o.x)
      if (hd.includes('s')) h = Math.min(Math.max(MIN_BOX, o.h + dy), IMG.height - o.y)
      if (hd.includes('w')) {
        x = Math.min(Math.max(0, o.x + dx), right - MIN_BOX)
        w = right - x
      }
      if (hd.includes('n')) {
        y = Math.min(Math.max(0, o.y + dy), bottom - MIN_BOX)
        h = bottom - y
      }
      const f = fitBox(Math.round(x), Math.round(y), Math.round(w), Math.round(h))
      changeRef.current(drag.kind, drag.id, f)
    }
    const up = () => setDrag(null)
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
    window.addEventListener('pointercancel', up)
    return () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      window.removeEventListener('pointercancel', up)
    }
  }, [drag])

  const startMove = (ev: ReactPointerEvent<SVGRectElement>, kind: 'gt' | 'pred', box: Box) => {
    if (ev.pointerType === 'mouse' && ev.button !== 0) return
    ev.stopPropagation()
    ev.preventDefault()
    onSelect({ kind, id: box.id })
    const p = toPoint(ev.clientX, ev.clientY)
    setDrag({ mode: 'move', kind, id: box.id, startX: p.x, startY: p.y, orig: { ...box } })
  }

  const startResize = (ev: ReactPointerEvent<SVGRectElement>, kind: 'gt' | 'pred', handle: Handle, box: Box) => {
    if (ev.pointerType === 'mouse' && ev.button !== 0) return
    ev.stopPropagation()
    ev.preventDefault()
    onSelect({ kind, id: box.id })
    const p = toPoint(ev.clientX, ev.clientY)
    setDrag({ mode: 'resize', kind, id: box.id, handle, startX: p.x, startY: p.y, orig: { ...box } })
  }

  const selBox: Box | null = selected
    ? selected.kind === 'gt'
      ? (gt.find((b) => b.id === selected.id) ?? null)
      : (preds.find((b) => b.id === selected.id) ?? null)
    : null
  const selKind = selected?.kind ?? null

  return (
    <div className="det11-stage">
      <img
        className="det11-photo"
        src={IMG.photoSrc}
        alt={`Фото COCO ${IMG.photoId}: яблоки на столе, ${IMG.width}×${IMG.height}`}
        draggable={false}
        style={{ opacity: imgError ? 0 : 1 }}
        onError={() => setImgError(true)}
        onLoad={() => setImgError(false)}
      />
      {imgError && (
        <div className="det11-imgfallback" role="status">
          <b>Фото не загрузилось</b>
          <code>{IMG.photoSrc}</code>
          <span>Рамки и расчёт продолжают работать.</span>
        </div>
      )}
      <svg
        ref={svgRef}
        className="det11-overlay"
        viewBox={`0 0 ${IMG.width} ${IMG.height}`}
        preserveAspectRatio="none"
        role="application"
        aria-label="Редактируемые рамки на фото: кликните для выбора, тяните за тело или за маркеры размера"
        onPointerDown={(ev) => {
          if (ev.target === ev.currentTarget) onSelect(null)
        }}
      >
        {/* Ground truth */}
        {gt.map((b, i) => {
          const matched = gtMatched.has(b.id)
          const color = matched ? GT_MATCHED : GT_MISSED
          const text = matched ? `GT${i + 1}` : `GT${i + 1} · FN`
          const lw = labelWidth(text)
          const lx = Math.min(Math.max(0, b.x), IMG.width - lw)
          const ly = b.y >= 19 ? b.y - 18 : b.y + 2
          return (
            <g key={b.id}>
              <rect
                className="det11-box det11-box-gt"
                x={b.x}
                y={b.y}
                width={b.w}
                height={b.h}
                fill="none"
                stroke={color}
                strokeWidth={2.6}
                strokeDasharray="7 4"
                onPointerDown={(ev) => startMove(ev, 'gt', b)}
              >
                <title>{`${text}: x=${fmt(b.x, 2)}, y=${fmt(b.y, 2)}, w=${fmt(b.w, 2)}, h=${fmt(b.h, 2)}`}</title>
              </rect>
              <g className="det11-tag" pointerEvents="none">
                <rect x={lx} y={ly} width={lw} height={16} rx={4} fill={color} />
                <text x={lx + 6} y={ly + 11.6} fontSize={10.5} fontWeight={750} fill="#fff">
                  {text}
                </text>
              </g>
            </g>
          )
        })}

        {/* Predictions */}
        {preds.map((b, i) => {
          const st = predStatus[b.id] ?? 'low'
          const color = PRED_COLORS[st]
          const base = `P${i + 1}`
          let text = `${base} · ${(b.conf ?? 0).toFixed(2)}`
          if (st === 'TP') text = `${base} TP · ${(b.conf ?? 0).toFixed(2)}`
          else if (st === 'FP') text = `${base} FP · ${(b.conf ?? 0).toFixed(2)}`
          else if (st === 'suppressed') text = `${base} · NMS`
          else text = `${base} · conf < ${fmt(confThreshold, 2)}`
          const lw = labelWidth(text)
          const lx = Math.min(Math.max(0, b.x), IMG.width - lw)
          const ly = b.y >= 19 ? b.y - 18 : b.y + 2
          const dashed = st === 'suppressed' ? '5 4' : st === 'low' ? '2 4' : undefined
          const opacity = st === 'suppressed' ? 0.78 : st === 'low' ? 0.62 : 1
          return (
            <g key={b.id}>
              <rect
                className="det11-box det11-box-pred"
                x={b.x}
                y={b.y}
                width={b.w}
                height={b.h}
                fill={st === 'TP' || st === 'FP' ? color : 'none'}
                fillOpacity={st === 'TP' || st === 'FP' ? 0.05 : 0}
                stroke={color}
                strokeWidth={st === 'suppressed' || st === 'low' ? 2 : 2.8}
                strokeDasharray={dashed}
                opacity={opacity}
                onPointerDown={(ev) => startMove(ev, 'pred', b)}
              >
                <title>{`${text}: x=${fmt(b.x, 2)}, y=${fmt(b.y, 2)}, w=${fmt(b.w, 2)}, h=${fmt(b.h, 2)}, conf=${fmt(b.conf ?? 0, 2)}`}</title>
              </rect>
              <g className="det11-tag" pointerEvents="none" opacity={opacity}>
                <rect x={lx} y={ly} width={lw} height={16} rx={4} fill={st === 'low' ? '#6f778c' : color} />
                <text x={lx + 6} y={ly + 11.6} fontSize={10.5} fontWeight={750} fill="#fff">
                  {text}
                </text>
              </g>
            </g>
          )
        })}

        {/* Выбранная рамка: ореол и 8 маркеров */}
        {selBox && (
          <g className="det11-selection" pointerEvents="none">
            <rect
              x={selBox.x - 3}
              y={selBox.y - 3}
              width={selBox.w + 6}
              height={selBox.h + 6}
              rx={3}
              fill="none"
              stroke="#f59e0b"
              strokeWidth={2.2}
              strokeDasharray="3 3"
            />
          </g>
        )}
        {selBox &&
          selKind &&
          HANDLES.map((hn) => {
            const cx = selBox.x + selBox.w * hn.fx
            const cy = selBox.y + selBox.h * hn.fy
            return (
              <rect
                key={hn.h}
                className={`det11-handle det11-handle-${hn.h}`}
                x={cx - 5.5}
                y={cy - 5.5}
                width={11}
                height={11}
                rx={2}
                fill="#fff"
                stroke="#f59e0b"
                strokeWidth={2}
                onPointerDown={(ev) => startResize(ev, selKind, hn.h, selBox)}
              >
                <title>Потяните, чтобы изменить размер</title>
              </rect>
            )
          })}
      </svg>
    </div>
  )
}

/* ---------- PR-график ---------- */

interface PrChartProps {
  curve: PrCurve
  operating: { precision: number; recall: number }
}

const CH_W = 440
const CH_H = 296
const PAD_L = 46
const PAD_R = 14
const PAD_T = 14
const PAD_B = 42
const PW = CH_W - PAD_L - PAD_R
const PH = CH_H - PAD_T - PAD_B

const cx = (r: number) => PAD_L + Math.min(1, Math.max(0, r)) * PW
const cy = (p: number) => PAD_T + (1 - Math.min(1, Math.max(0, p))) * PH

export function PrChart({ curve, operating }: PrChartProps) {
  const { points, steps, maxRecall, ap } = curve
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1]
  const tickText = (v: number) => (v === 0 || v === 1 ? String(v) : v.toFixed(1))

  let line = ''
  let area = ''
  if (steps.length) {
    line = `M ${cx(0)} ${cy(steps[0].precision)}`
    steps.forEach((s, i) => {
      line += ` H ${cx(s.to)}`
      if (i < steps.length - 1) line += ` V ${cy(steps[i + 1].precision)}`
    })
    area = `${line} V ${cy(0)} H ${cx(0)} Z`
    line += ` V ${cy(0)} H ${cx(1)}`
  }

  const rawPath = points.length
    ? points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${cx(p.recall)} ${cy(p.precision)}`).join(' ')
    : ''

  // Плашка рабочей точки: не вылезает за пределы поля графика.
  const ox = cx(operating.recall)
  const oy = cy(operating.precision)
  const badgeW = 88
  const badgeH = 18
  const bx = ox + 9 + badgeW > PAD_L + PW ? Math.max(PAD_L, ox - 9 - badgeW) : ox + 9
  const by = oy - 8 - badgeH < PAD_T ? Math.min(PAD_T + PH - badgeH, oy + 8) : oy - 8 - badgeH

  return (
    <svg
      className="det11-prsvg"
      viewBox={`0 0 ${CH_W} ${CH_H}`}
      role="img"
      aria-label={`PR-кривая при IoU 0.50: AP ${fmt(ap, 3)}; рабочая точка Precision ${fmt(operating.precision, 3)}, Recall ${fmt(operating.recall, 3)}`}
    >
      {/* сетка */}
      {ticks.map((t) => (
        <g key={t}>
          <line x1={cx(t)} y1={PAD_T} x2={cx(t)} y2={PAD_T + PH} stroke="#e9ebf3" strokeWidth={1} />
          <line x1={PAD_L} y1={cy(t)} x2={PAD_L + PW} y2={cy(t)} stroke="#e9ebf3" strokeWidth={1} />
          <text x={cx(t)} y={PAD_T + PH + 16} textAnchor="middle" fontSize={10} fill="#7a8198">
            {tickText(t)}
          </text>
          <text x={PAD_L - 8} y={cy(t) + 3.5} textAnchor="end" fontSize={10} fill="#7a8198">
            {tickText(t)}
          </text>
        </g>
      ))}
      <line x1={PAD_L} y1={PAD_T + PH} x2={PAD_L + PW} y2={PAD_T + PH} stroke="#c9cedd" strokeWidth={1.2} />
      <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={PAD_T + PH} stroke="#c9cedd" strokeWidth={1.2} />
      <text x={PAD_L + PW / 2} y={CH_H - 8} textAnchor="middle" fontSize={11} fontWeight={650} fill="#5c647c">
        Recall
      </text>
      <text
        x={13}
        y={PAD_T + PH / 2}
        textAnchor="middle"
        fontSize={11}
        fontWeight={650}
        fill="#5c647c"
        transform={`rotate(-90 13 ${PAD_T + PH / 2})`}
      >
        Precision
      </text>

      {/* площадь под сглаженной кривой */}
      {area && <path d={area} fill="#6847ee" fillOpacity={0.11} />}
      {/* сглаженная 101-точечная интерполяция */}
      {line && <path d={line} fill="none" stroke="#6847ee" strokeWidth={2.5} strokeLinejoin="round" />}
      {/* сырая PR-ломаная */}
      {rawPath && <path d={rawPath} fill="none" stroke="#e39a1c" strokeWidth={1.6} strokeDasharray="5 4" />}

      {points.map((p) => (
        <circle
          key={`${p.predId}-${p.rank}`}
          cx={cx(p.recall)}
          cy={cy(p.precision)}
          r={3.4}
          fill="#fff"
          stroke={p.isTp ? '#0f9b73' : '#e5484d'}
          strokeWidth={1.8}
        >
          <title>
            {`Точка #${p.rank}: conf ${fmt(p.conf, 2)} · ${p.isTp ? 'TP' : 'FP'} · Recall ${fmt(p.recall, 3)} · Precision ${fmt(p.precision, 3)}`}
          </title>
        </circle>
      ))}

      {/* рабочая точка */}
      <g>
        <circle cx={ox} cy={oy} r={5.5} fill="#111827" stroke="#fff" strokeWidth={2}>
          <title>{`Рабочая точка: Precision ${fmt(operating.precision, 3)}, Recall ${fmt(operating.recall, 3)}`}</title>
        </circle>
        <rect x={bx} y={by} width={badgeW} height={badgeH} rx={5} fill="#111827" />
        <text x={bx + badgeW / 2} y={by + 12.3} textAnchor="middle" fontSize={9.5} fontWeight={650} fill="#fff">
          рабочая точка
        </text>
      </g>

      {!points.length && (
        <text x={PAD_L + PW / 2} y={PAD_T + PH / 2} textAnchor="middle" fontSize={12} fill="#8a91a6">
          Нет прогнозов для PR-кривой
        </text>
      )}

      {/* подпись максимума recall */}
      {points.length > 0 && maxRecall < 0.999 && (
        <text
          x={Math.min(PAD_L + PW - 4, cx(maxRecall) + 4)}
          y={PAD_T + PH - 6}
          textAnchor={cx(maxRecall) > PAD_L + PW - 110 ? 'end' : 'start'}
          fontSize={9.5}
          fill="#8a91a6"
        >
          max Recall = {fmt(maxRecall, 2)}
        </text>
      )}
    </svg>
  )
}
