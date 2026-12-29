import { useEffect, useRef } from 'react'
import { clamp, referenceBinary, type DecodedObject, type DecodedResult, type PhotoResult } from './photoMath'

export type ViewMode = 'instances' | 'classes' | 'compare'

export type CanvasLayer = {
  idx: number
  category: number
  name: string
  label: string
  score: number
  box: [number, number, number, number]
  binary: Uint8Array
  color: string
}

export type ClassLayer = {
  category: number
  name: string
  count: number
  mask: Uint8Array
  color: string
}

export type DrawInput = {
  width: number
  height: number
  image: HTMLImageElement
  /** Видимые экземпляры, отсортированные по score ↓. */
  layers: CanvasLayer[]
  selected: number | null
  mode: ViewMode
  opacity: number
  showBoxes: boolean
  classUnion: ClassLayer[]
  compare: { union: Uint8Array; reference: Uint8Array; category: number } | null
}

/* ---------- Декодирование ответа сервера ---------- */

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.decoding = 'async'
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('Не удалось загрузить изображение.'))
    img.src = src
  })
}

/** Рисует PNG-маску в canvas размером width × height и возвращает красный канал (0..255). */
async function decodeChannel(src: string, width: number, height: number): Promise<Uint8Array> {
  const img = await loadImage(src)
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('Браузер не поддерживает Canvas 2D.')
  ctx.drawImage(img, 0, 0, width, height)
  const data = ctx.getImageData(0, 0, width, height).data
  const out = new Uint8Array(width * height)
  for (let i = 0, p = 0; i < out.length; i++, p += 4) out[i] = data[p]
  return out
}

/** Декодирует image и все маски результата в массивы width × height. */
export async function decodePhotoResult(result: PhotoResult): Promise<DecodedResult> {
  const image = await loadImage(result.image)
  const rw = Number.isFinite(result.width) && result.width > 0 ? Math.round(result.width) : image.naturalWidth
  const rh = Number.isFinite(result.height) && result.height > 0 ? Math.round(result.height) : image.naturalHeight
  const width = Math.max(1, rw || 1)
  const height = Math.max(1, rh || 1)
  /* Декодируем маски небольшими пачками, чтобы не держать 20 полных canvas в памяти одновременно. */
  const list = result.objects ?? []
  const objects: DecodedObject[] = new Array(list.length)
  const batch = 4
  for (let start = 0; start < list.length; start += batch) {
    await Promise.all(
      list.slice(start, start + batch).map(async (obj, k) => {
        objects[start + k] = { ...obj, conf: await decodeChannel(obj.mask, width, height) }
      }),
    )
  }
  let referenceMask: Uint8Array | null = null
  if (result.reference) {
    const gray = await decodeChannel(result.reference.mask, width, height)
    referenceMask = referenceBinary(gray)
  }
  return { result, image, width, height, objects, referenceMask }
}

/* ---------- Отрисовка ---------- */

const TP_COLOR: [number, number, number] = [22, 163, 74]
const FP_COLOR: [number, number, number] = [249, 115, 22]
const FN_COLOR: [number, number, number] = [37, 99, 235]

function hexToRgb(hex: string): [number, number, number] {
  const raw = (hex || '#6847ee').replace('#', '')
  const full = raw.length === 3 ? raw.split('').map((c) => c + c).join('') : raw.padEnd(6, '0').slice(0, 6)
  const n = Number.parseInt(full, 16)
  if (!Number.isFinite(n)) return [104, 71, 238]
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** Обычное alpha-наложение src поверх dst в массиве RGBA (p — смещение пикселя). */
function blend(data: Uint8ClampedArray, p: number, r: number, g: number, b: number, a: number): void {
  if (a <= 0) return
  const da = data[p + 3] / 255
  const oa = a + da * (1 - a)
  if (oa <= 0) {
    data[p] = 0
    data[p + 1] = 0
    data[p + 2] = 0
    data[p + 3] = 0
    return
  }
  const dw = da * (1 - a)
  data[p] = (r * a + data[p] * dw) / oa
  data[p + 1] = (g * a + data[p + 1] * dw) / oa
  data[p + 2] = (b * a + data[p + 2] * dw) / oa
  data[p + 3] = oa * 255
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  const rr = Math.max(0, Math.min(r, w / 2, h / 2))
  ctx.beginPath()
  ctx.moveTo(x + rr, y)
  ctx.lineTo(x + w - rr, y)
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr)
  ctx.lineTo(x + w, y + h - rr)
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h)
  ctx.lineTo(x + rr, y + h)
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr)
  ctx.lineTo(x, y + rr)
  ctx.quadraticCurveTo(x, y, x + rr, y)
  ctx.closePath()
}

/**
 * Рисует фото и текущий слой визуализации в canvas размером width × height.
 * Используется и для показа, и для скачивания наложения.
 */
export function drawPhoto(canvas: HTMLCanvasElement, input: DrawInput): void {
  const { width, height, image, layers, selected, mode, opacity, showBoxes } = input
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return
  ctx.clearRect(0, 0, width, height)
  ctx.drawImage(image, 0, 0, width, height)

  const base = ctx.getImageData(0, 0, width, height)
  const data = base.data
  const n = width * height
  const op = clamp(opacity, 0, 1)
  const activeMode: ViewMode = mode === 'compare' && input.compare ? 'compare' : mode
  const classColorOf = (category: number) => input.classUnion.find((g) => g.category === category)?.color ?? '#6847ee'

  /* Цветные заливки масок */
  if (activeMode === 'compare' && input.compare) {
    const { union, reference } = input.compare
    const len = Math.min(n, union.length, reference.length)
    for (let i = 0, p = 0; i < len; i++, p += 4) {
      const u = union[i]
      const r = reference[i]
      if (!u && !r) continue
      if (u && r) blend(data, p, TP_COLOR[0], TP_COLOR[1], TP_COLOR[2], op)
      else if (u) blend(data, p, FP_COLOR[0], FP_COLOR[1], FP_COLOR[2], op)
      else blend(data, p, FN_COLOR[0], FN_COLOR[1], FN_COLOR[2], op)
    }
  } else if (activeMode === 'classes') {
    for (const group of input.classUnion) {
      const [r, g, b] = hexToRgb(group.color)
      const mask = group.mask
      const len = Math.min(n, mask.length)
      for (let i = 0, p = 0; i < len; i++, p += 4) {
        if (mask[i]) blend(data, p, r, g, b, op)
      }
    }
  } else {
    for (const layer of layers) {
      const alpha = selected !== null && layer.idx !== selected ? op * 0.36 : op
      if (alpha <= 0) continue
      const [r, g, b] = hexToRgb(layer.color)
      const mask = layer.binary
      const len = Math.min(n, mask.length)
      for (let i = 0, p = 0; i < len; i++, p += 4) {
        if (mask[i]) blend(data, p, r, g, b, alpha)
      }
    }
  }

  /* Белый контур выбранного экземпляра (по его готовой бинарной маске) */
  if (selected !== null) {
    const layer = layers.find((l) => l.idx === selected)
    const outlineHidden =
      activeMode === 'compare' && !!input.compare && layer !== undefined && layer.category !== input.compare.category
    if (layer && !outlineHidden) {
      const m = layer.binary
      for (let y = 0; y < height; y++) {
        const row = y * width
        for (let x = 0; x < width; x++) {
          const i = row + x
          if (!m[i]) continue
          const edge =
            x === 0 ||
            x === width - 1 ||
            y === 0 ||
            y === height - 1 ||
            !m[i - 1] ||
            !m[i + 1] ||
            !m[i - width] ||
            !m[i + width]
          if (edge) blend(data, i * 4, 255, 255, 255, 0.92)
        }
      }
    }
  }

  ctx.putImageData(base, 0, 0)

  /* Рамки и подписи */
  if (!showBoxes || layers.length === 0) return
  const scale = clamp(width / 720, 0.75, 2)
  const fontSize = Math.max(11, Math.round(12.5 * scale))
  const chipH = fontSize + Math.round(7 * scale)
  const chipPad = Math.round(6 * scale)
  ctx.font = `650 ${fontSize}px 'Onest Variable', Arial, sans-serif`
  ctx.textBaseline = 'middle'
  ctx.lineJoin = 'round'

  const ordered = [...layers].sort(
    (a, b) => (a.idx === selected ? 1 : 0) - (b.idx === selected ? 1 : 0),
  )
  for (const o of ordered) {
    const rawX1 = Math.min(o.box[0], o.box[2])
    const rawX2 = Math.max(o.box[0], o.box[2])
    const rawY1 = Math.min(o.box[1], o.box[3])
    const rawY2 = Math.max(o.box[1], o.box[3])
    const x1 = clamp(rawX1, 0, width)
    const x2 = clamp(rawX2, 0, width)
    const y1 = clamp(rawY1, 0, height)
    const y2 = clamp(rawY2, 0, height)
    const bw = x2 - x1
    const bh = y2 - y1
    if (bw <= 0.5 || bh <= 0.5) continue

    const isSel = selected === o.idx
    const color = activeMode === 'compare' ? '#ffffff' : activeMode === 'classes' ? classColorOf(o.category) : o.color
    const lw = 2 * scale + (isSel ? 1.4 * scale : 0)

    ctx.strokeStyle = 'rgba(10, 14, 25, 0.62)'
    ctx.lineWidth = lw + 2 * scale
    ctx.strokeRect(x1, y1, bw, bh)
    ctx.strokeStyle = color
    ctx.lineWidth = lw
    ctx.strokeRect(x1, y1, bw, bh)

    /* Подпись с именем класса и score */
    const text = `${o.name} ${o.score.toFixed(2)}`
    const textW = ctx.measureText(text).width
    const chipW = Math.min(width, textW + chipPad * 2)
    const chipX = clamp(x1, 0, Math.max(0, width - chipW))
    const above = y1 - chipH - 2 >= 0
    const chipY = above ? y1 - chipH - 2 : clamp(y1 + 2, 0, Math.max(0, height - chipH))
    let bg = 'rgba(15, 23, 42, 0.86)'
    let fg = '#ffffff'
    if (activeMode !== 'compare') {
      const [r, g, b] = hexToRgb(color)
      bg = color
      fg = (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.62 ? '#141828' : '#ffffff'
    }
    ctx.fillStyle = bg
    roundRect(ctx, chipX, chipY, chipW, chipH, 4 * scale)
    ctx.fill()
    if (isSel) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)'
      ctx.lineWidth = Math.max(1, 1.25 * scale)
      roundRect(ctx, chipX + 0.5, chipY + 0.5, chipW - 1, chipH - 1, 4 * scale)
      ctx.stroke()
    }
    ctx.fillStyle = fg
    ctx.fillText(text, chipX + chipPad, chipY + chipH / 2 + 0.5)
  }
}

type PhotoCanvasProps = DrawInput & {
  onPick: (x: number, y: number) => void
  ariaLabel: string
}

/** Canvas с фото, масками и рамками. Клик возвращает координаты в пикселях изображения результата. */
export default function PhotoCanvas(props: PhotoCanvasProps) {
  const { width, height, image, layers, selected, mode, opacity, showBoxes, classUnion, compare, onPick, ariaLabel } =
    props
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const inputRef = useRef<DrawInput>(props)
  inputRef.current = props

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const raf = requestAnimationFrame(() => {
      if (canvasRef.current === canvas) drawPhoto(canvas, inputRef.current)
    })
    return () => cancelAnimationFrame(raf)
  }, [width, height, image, layers, selected, mode, opacity, showBoxes, classUnion, compare])

  return (
    <canvas
      ref={canvasRef}
      className="photo11-canvas"
      style={{
        aspectRatio: `${width} / ${height}`,
        width: width >= height ? '100%' : 'auto',
        maxHeight: width >= height ? 'none' : undefined,
      }}
      aria-label={ariaLabel}
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect()
        if (!rect.width || !rect.height) return
        const x = ((e.clientX - rect.left) / rect.width) * width
        const y = ((e.clientY - rect.top) / rect.height) * height
        onPick(x, y)
      }}
    />
  )
}
