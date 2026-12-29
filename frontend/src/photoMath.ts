/* L11 — «Фото»: чистые помощники для масок, объединений, метрик и ч/б PNG.
   Здесь нет DOM-зависимостей (кроме типов), поэтому функции можно проверять в Node. */

export type L11Sample = { id: number; title: string; url: string; source: string }
export type L11Busy = { href: string; title: string }
export type L11State = { ready: boolean; reason: string; busy: L11Busy | null; samples: L11Sample[] }

export type PhotoObject = {
  label: string
  name: string
  category: number
  score: number
  /** Рамка XYXY в пикселях изображения результата. */
  box: [number, number, number, number]
  /** data URL PNG 8-bit grayscale: R/255 — уверенность пикселя. */
  mask: string
}

export type PhotoReference = {
  label: string
  name: string
  category: number
  count: number
  /** data URL PNG 8-bit grayscale, бинарная 0/255. */
  mask: string
}

export type PhotoResult = {
  width: number
  height: number
  /** data URL изображения правильной ориентации, max сторона 960 px. */
  image: string
  device: string
  objects: PhotoObject[]
  reference: PhotoReference | null
}

export type CodeResponse = { code: string }

export type DecodedObject = PhotoObject & { conf: Uint8Array }
export type DecodedResult = {
  result: PhotoResult
  image: HTMLImageElement
  width: number
  height: number
  objects: DecodedObject[]
  /** Бинарная эталонная маска (0/1), либо null. */
  referenceMask: Uint8Array | null
}

export type MaskCompare = {
  pixels: number
  tp: number
  fp: number
  fn: number
  tn: number
  intersection: number
  union: number
  iou: number
  dice: number
}

export const CONF_MIN = 0.1
export const CONF_MAX = 1
export const PIXEL_MIN = 0.05
export const PIXEL_MAX = 1
export const DEFAULT_SCORE = 0.5
export const DEFAULT_PIXEL = 0.5
export const DEFAULT_OPACITY = 0.55
export const MAX_FILE_BYTES = 10 * 1024 * 1024
export const MAX_FILE_PIXELS = 24_000_000
export const EPS = 1e-9

export const DEFAULT_SAMPLE_ID = 448263
export const FALLBACK_SAMPLES: L11Sample[] = [
  { id: 448263, title: 'Бейсбол', url: '/api/l11/photos/448263', source: 'COCO' },
  { id: 60855, title: 'Фрукты', url: '/api/l11/photos/60855', source: 'COCO' },
  { id: 435206, title: 'Берег', url: '/api/l11/photos/435206', source: 'COCO' },
]

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp', 'image/jpg']
const ACCEPTED_EXT = ['jpg', 'jpeg', 'png', 'webp']

/** Проверка типа файла до отправки. Пустой MIME (бывает на Windows) сверяем с расширением. */
export function fileTypeError(file: { name: string; type: string }): string {
  const type = (file.type || '').toLowerCase()
  if (type && ACCEPTED_TYPES.includes(type)) return ''
  if (!type) {
    const ext = file.name.toLowerCase().split('.').pop() ?? ''
    if (ACCEPTED_EXT.includes(ext)) return ''
  }
  return 'Поддерживаются только JPEG, PNG и WebP.'
}

/**
 * Бинаризация маски уверенности: пиксель активен, если R/255 >= threshold.
 * R — красный канал grayscale-PNG (0..255), threshold — порог пикселей (0.05..1).
 */
export function binarize(conf: Uint8Array, threshold: number): Uint8Array {
  const out = new Uint8Array(conf.length)
  const limit = threshold - EPS
  for (let i = 0; i < conf.length; i++) {
    if (conf[i] / 255 >= limit) out[i] = 1
  }
  return out
}

/** Пиксели эталонной бинарной маски (0/255): активен R >= 128. */
export function referenceBinary(gray: Uint8Array): Uint8Array {
  const out = new Uint8Array(gray.length)
  for (let i = 0; i < gray.length; i++) {
    if (gray[i] >= 128) out[i] = 1
  }
  return out
}

export function countOnes(mask: Uint8Array): number {
  let n = 0
  for (let i = 0; i < mask.length; i++) n += mask[i] ? 1 : 0
  return n
}

/** target |= source (OR пиксельных масок). */
export function orInto(target: Uint8Array, source: Uint8Array): void {
  const n = Math.min(target.length, source.length)
  for (let i = 0; i < n; i++) {
    if (source[i]) target[i] = 1
  }
}

export function unionInto(target: Uint8Array, masks: Uint8Array[]): void {
  for (const mask of masks) orInto(target, mask)
}

/** Объединение масок (OR) в новую бинарную маску. */
export function unionMasks(masks: Uint8Array[], size?: number): Uint8Array {
  const n = size ?? masks.reduce((m, x) => Math.max(m, x.length), 0)
  const out = new Uint8Array(n)
  unionInto(out, masks)
  return out
}

/**
 * Пиксельное сравнение прогноза (объединение масок класса) с эталоном.
 * IoU = TP / (TP + FP + FN); Dice = 2TP / (2TP + FP + FN).
 * Если оба множества пусты, сходство считаем равным 1 (полное совпадение пустых масок).
 */
export function compareMasks(pred: Uint8Array, ref: Uint8Array): MaskCompare {
  const pixels = Math.min(pred.length, ref.length)
  let tp = 0
  let fp = 0
  let fn = 0
  let tn = 0
  for (let i = 0; i < pixels; i++) {
    const p = pred[i] ? 1 : 0
    const r = ref[i] ? 1 : 0
    if (p) {
      if (r) tp++
      else fp++
    } else if (r) fn++
    else tn++
  }
  const intersection = tp
  const union = tp + fp + fn
  const iou = union === 0 ? 1 : intersection / union
  const denom = 2 * tp + fp + fn
  const dice = denom === 0 ? 1 : (2 * tp) / denom
  return { pixels, tp, fp, fn, tn, intersection, union, iou, dice }
}

/**
 * Выбор экземпляра по готовым бинарным маскам (не SAM и не новый инференс).
 * layers отсортированы по score ↓. Если под курсором несколько масок, выбор
 * переходит к следующей после уже выбранной (циклически).
 */
export function hitTest(
  layers: { idx: number; mask: Uint8Array }[],
  x: number,
  y: number,
  width: number,
  height: number,
  selected: number | null,
): number | null {
  if (!(width > 0) || !(height > 0)) return null
  const px = Math.floor(x)
  const py = Math.floor(y)
  if (px < 0 || py < 0 || px >= width || py >= height) return null
  const pos = py * width + px
  const hits: number[] = []
  for (const layer of layers) {
    if (layer.mask[pos]) hits.push(layer.idx)
  }
  if (hits.length === 0) return null
  if (hits.length === 1) return hits[0]
  const at = selected === null ? -1 : hits.indexOf(selected)
  return at >= 0 ? hits[(at + 1) % hits.length] : hits[0]
}

/** Бинарная маска (0/1) → 8-битная grayscale-картинка (0/255). */
export function maskToGray(mask: Uint8Array): Uint8Array {
  const out = new Uint8Array(mask.length)
  for (let i = 0; i < mask.length; i++) out[i] = mask[i] ? 255 : 0
  return out
}

/* ---------- Минимальный PNG-энкодер: 8-bit grayscale, filter 0 ---------- */

const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    table[n] = c >>> 0
  }
  return table
})()

export function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

function concatBytes(parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  let total = 0
  for (const p of parts) total += p.length
  const out = new Uint8Array(total)
  let at = 0
  for (const p of parts) {
    out.set(p, at)
    at += p.length
  }
  return out
}

function pngChunk(type: string, data: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(12 + data.length)
  const view = new DataView(out.buffer)
  view.setUint32(0, data.length, false)
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
  out.set(data, 8)
  const crc = crc32(out.subarray(4, 8 + data.length))
  view.setUint32(8 + data.length, crc, false)
  return out
}

async function zlibDeflate(raw: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
  const stream = new CompressionStream('deflate')
  const writer = stream.writable.getWriter()
  const writing = (async () => {
    await writer.write(raw as unknown as BufferSource)
    await writer.close()
  })()
  const reader = stream.readable.getReader()
  const chunks: Uint8Array[] = []
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) chunks.push(value)
  }
  await writing
  return concatBytes(chunks)
}

/**
 * Кодирует 8-битную grayscale-картинку (ширина × высота) в настоящий PNG:
 * color type 0, bit depth 8, без палитры и альфы. IDAT сжимается zlib (deflate).
 */
export async function encodeGrayPng(gray: Uint8Array, width: number, height: number): Promise<Uint8Array<ArrayBuffer>> {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error('Некорректный размер PNG.')
  }
  if (gray.length !== width * height) throw new Error('Размер буфера не совпадает с width × height.')
  const stride = width + 1
  const raw = new Uint8Array(stride * height)
  for (let y = 0; y < height; y++) {
    raw[y * stride] = 0
    raw.set(gray.subarray(y * width, (y + 1) * width), y * stride + 1)
  }
  const ihdr = new Uint8Array(13)
  const hv = new DataView(ihdr.buffer)
  hv.setUint32(0, width, false)
  hv.setUint32(4, height, false)
  ihdr[8] = 8 // bit depth
  ihdr[9] = 0 // grayscale
  ihdr[10] = 0 // compression
  ihdr[11] = 0 // filter
  ihdr[12] = 0 // interlace
  const idat = await zlibDeflate(raw)
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])
  return concatBytes([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', new Uint8Array(0)),
  ])
}
