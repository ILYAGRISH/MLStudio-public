export type Grid = number[][]
export type PoolMode = 'max' | 'avg'

export const KERNEL_SIZE = 3

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** Размер выхода Conv2d: floor((n + 2p - k) / s) + 1, не меньше нуля. */
export function outSize(n: number, stride: number, padding: number, k = KERNEL_SIZE) {
  return Math.max(0, Math.floor((n + 2 * padding - k) / stride) + 1)
}

/** Дополняет матрицу нулями со всех сторон. */
export function padGrid(input: Grid, padding: number): Grid {
  const h = input.length
  const w = input[0]?.length ?? 0
  if (padding <= 0) return input.map((row) => [...row])
  const out = Array.from({ length: h + 2 * padding }, () => Array<number>(w + 2 * padding).fill(0))
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) out[r + padding][c + padding] = input[r][c]
  return out
}

/**
 * Кросс-корреляция как torch.nn.functional.conv2d (без переворота ядра).
 * before — значения до ReLU, after — после ReLU (или те же, если relu = false).
 */
export function convolve(input: Grid, kernel: Grid, stride: number, padding: number, relu: boolean) {
  const h = input.length
  const w = input[0]?.length ?? 0
  const padded = padGrid(input, padding)
  const rows = outSize(h, stride, padding)
  const cols = outSize(w, stride, padding)
  const before: Grid = []
  const after: Grid = []
  for (let r = 0; r < rows; r++) {
    const lineBefore: number[] = []
    const lineAfter: number[] = []
    for (let c = 0; c < cols; c++) {
      let sum = 0
      for (let i = 0; i < KERNEL_SIZE; i++) {
        for (let j = 0; j < KERNEL_SIZE; j++) {
          sum += (padded[r * stride + i]?.[c * stride + j] ?? 0) * (kernel[i]?.[j] ?? 0)
        }
      }
      lineBefore.push(sum)
      lineAfter.push(relu ? Math.max(0, sum) : sum)
    }
    before.push(lineBefore)
    after.push(lineAfter)
  }
  return { before, after, rows, cols, padded }
}

/** Размер выхода pooling 2×2 со страйдом 2: только полные окна. */
export const poolSize = (n: number) => Math.floor(n / 2)

/** Max/Avg pooling 2×2 со страйдом 2. Если карта меньше 2×2, результат пустой (0×0). */
export function poolMap(map: Grid, mode: PoolMode): Grid {
  const rows = poolSize(map.length)
  const cols = poolSize(map[0]?.length ?? 0)
  const out: Grid = []
  for (let r = 0; r < rows; r++) {
    const line: number[] = []
    for (let c = 0; c < cols; c++) {
      const a = map[2 * r][2 * c]
      const b = map[2 * r][2 * c + 1]
      const d = map[2 * r + 1][2 * c]
      const e = map[2 * r + 1][2 * c + 1]
      line.push(mode === 'max' ? Math.max(a, b, d, e) : (a + b + d + e) / 4)
    }
    out.push(line)
  }
  return out
}

/** Окно с наибольшей суммой пикселей; при равенстве — ближайшее к центру изображения. */
export function interestingWindow(input: Grid, stride: number, padding: number, rows: number, cols: number) {
  if (rows <= 0 || cols <= 0) return { row: 0, col: 0 }
  const h = input.length
  const w = input[0]?.length ?? 0
  let best = { row: 0, col: 0 }
  let bestSum = -Infinity
  let bestDist = Infinity
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let sum = 0
      for (let i = 0; i < KERNEL_SIZE; i++) {
        for (let j = 0; j < KERNEL_SIZE; j++) {
          const rr = r * stride + i - padding
          const cc = c * stride + j - padding
          if (rr >= 0 && rr < h && cc >= 0 && cc < w) sum += input[rr][cc]
        }
      }
      const cy = r * stride - padding + (KERNEL_SIZE - 1) / 2
      const cx = c * stride - padding + (KERNEL_SIZE - 1) / 2
      const dist = (cy - (h - 1) / 2) ** 2 + (cx - (w - 1) / 2) ** 2
      if (sum > bestSum + 1e-9 || (Math.abs(sum - bestSum) <= 1e-9 && dist < bestDist)) {
        best = { row: r, col: c }
        bestSum = sum
        bestDist = dist
      }
    }
  }
  return best
}
