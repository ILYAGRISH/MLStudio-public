/* L11 — «Сегментация»: математика upsampling без зависимостей от React.
   Вход 8×8 → MaxPool 2×2 (stride 2) → карта 4×4 + индексы → четыре способа поднять до 8×8.
   Индексация везде с нуля, как в PyTorch. */

export type Grid = number[][]
export type KernelSize = 2 | 4
export type MethodId = 'nearest' | 'bilinear' | 'unpool' | 'convtranspose'

export const SIDE = 8
export const POOLED_SIDE = 4
export const POOL_KERNEL = 2
export const STRIDE = 2

export type Cell = { row: number; col: number }

export type InputExample = { id: string; name: string; hint: string; grid: Grid }

export const INPUT_EXAMPLES: InputExample[] = [
  {
    id: 'edge',
    name: 'Граница',
    hint: 'Слева тёмная область, справа светлая: видно, как bilinear сглаживает переход, а MaxUnpool оставляет редкие точки.',
    grid: [
      [0, 1, 2, 3, 6, 8, 7, 9],
      [1, 0, 3, 2, 7, 9, 8, 6],
      [0, 2, 1, 3, 5, 7, 9, 8],
      [2, 1, 0, 2, 8, 6, 7, 9],
      [1, 2, 3, 2, 7, 9, 8, 7],
      [0, 1, 2, 4, 6, 8, 9, 8],
      [2, 0, 1, 3, 9, 7, 8, 9],
      [1, 2, 0, 2, 8, 9, 7, 6],
    ],
  },
  {
    id: 'peak',
    name: 'Пик',
    hint: 'Один яркий пик 9 и слабый ореол: хорошо видно, что каждый способ делает с одиночным максимумом.',
    grid: [
      [0, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 1, 2, 1, 0, 0, 0],
      [0, 0, 2, 9, 2, 0, 0, 0],
      [0, 0, 1, 2, 1, 0, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0, 0, 0],
    ],
  },
  {
    id: 'diagonal',
    name: 'Диагональ',
    hint: 'Диагональные пики 9 на фоне слабых значений: максимумы окон 2×2 стоят в разных углах, индексы MaxUnpool хорошо различимы.',
    grid: [
      [9, 1, 0, 2, 8, 0, 1, 7],
      [1, 6, 2, 0, 1, 8, 0, 2],
      [0, 2, 7, 1, 0, 2, 9, 1],
      [2, 0, 1, 8, 3, 0, 1, 6],
      [7, 1, 0, 3, 9, 1, 0, 2],
      [0, 8, 2, 0, 1, 7, 2, 0],
      [1, 0, 9, 2, 0, 2, 8, 1],
      [6, 2, 1, 7, 2, 0, 1, 9],
    ],
  },
]

export const DEFAULT_INPUT_ID = INPUT_EXAMPLES[0].id
export const DEFAULT_SELECTION: Cell = { row: 2, col: 3 }
export const DEFAULT_KERNEL_SIZE: KernelSize = 4

export const DEFAULT_KERNELS: Record<KernelSize, Grid> = {
  2: [
    [0.5, 1],
    [1, 0.5],
  ],
  4: [
    [0, 0.25, 0.25, 0],
    [0.25, 0.5, 0.5, 0.25],
    [0.25, 0.5, 0.5, 0.25],
    [0, 0.25, 0.25, 0],
  ],
}

export const KERNEL_SIZES: KernelSize[] = [2, 4]

export const METHOD_ORDER: MethodId[] = ['nearest', 'bilinear', 'unpool', 'convtranspose']

export const METHOD_META: Record<MethodId, { short: string; title: string; code: string }> = {
  nearest: {
    short: 'Nearest',
    title: 'Nearest · ближайший сосед',
    code: 'nn.Upsample(scale_factor=2, mode="nearest")',
  },
  bilinear: {
    short: 'Bilinear',
    title: 'Bilinear · билинейная',
    code: 'F.interpolate(…, scale_factor=2, mode="bilinear", align_corners=False)',
  },
  unpool: {
    short: 'MaxUnpool',
    title: 'MaxUnpool2d · по индексам MaxPool',
    code: 'F.max_unpool2d(p, indices, kernel_size=2, stride=2)',
  },
  convtranspose: {
    short: 'ConvTranspose',
    title: 'ConvTranspose2d · обучаемое ядро',
    code: 'nn.ConvTranspose2d(1, 1, kernel_size=k, stride=2, padding=pad, bias=False)',
  },
}

/* ---------- Форматирование ---------- */

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v))
}

/** Число без хвостовых нулей, с минусом-тире. */
export function fmtNum(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return '0'
  const fixed = v.toFixed(digits)
  const trimmed = digits > 0 ? fixed.replace(/\.?0+$/, '') : fixed
  const safe = trimmed === '' || trimmed === '-' || trimmed === '−' ? '0' : trimmed
  const clean = Number(safe) === 0 ? safe.replace('-', '') : safe
  return clean.replace('-', '−')
}

/** Число с фиксированным числом знаков, с минусом-тире. */
export function fmtFixed(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return (0).toFixed(digits).replace('-', '−')
  const fixed = v.toFixed(digits)
  const clean = Number(fixed) === 0 ? (0).toFixed(digits) : fixed
  return clean.replace('-', '−')
}

/** Короткая запись для клетки теплокарты. */
export function fmtCell(v: number): string {
  if (!Number.isFinite(v)) return '0'
  if (Math.abs(v - Math.round(v)) < 1e-9) return String(Math.round(v)).replace('-', '−')
  return fmtNum(v, 2)
}

/** Русское склонение: plural(2, 'вклад', 'вклада', 'вкладов') → '2 вклада'. */
export function plural(n: number, one: string, few: string, many: string): string {
  const a = Math.abs(n) % 100
  const b = a % 10
  if (a > 10 && a < 20) return `${n} ${many}`
  if (b > 1 && b < 5) return `${n} ${few}`
  if (b === 1) return `${n} ${one}`
  return `${n} ${many}`
}

/* ---------- Копирование и диапазоны ---------- */

export const cloneGrid = (g: Grid): Grid => g.map((line) => [...line])

export const cloneKernels = (k: Record<KernelSize, Grid>): Record<KernelSize, Grid> => ({
  2: cloneGrid(k[2]),
  4: cloneGrid(k[4]),
})

export type HeatBounds = { lo: number; hi: number; diverging: boolean }

export function gridRange(...grids: Grid[]): { min: number; max: number } {
  let min = Infinity
  let max = -Infinity
  for (const grid of grids) {
    for (const line of grid) {
      for (const v of line) {
        if (!Number.isFinite(v)) continue
        if (v < min) min = v
        if (v > max) max = v
      }
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1 }
  return { min, max }
}

export function heatBounds(minV: number, maxV: number): HeatBounds {
  if (minV < 0) {
    const m = Math.max(-minV, maxV, 1e-9)
    return { lo: -m, hi: m, diverging: true }
  }
  return { lo: 0, hi: Math.max(maxV, 1e-9), diverging: false }
}

/* ---------- MaxPool 2×2 ---------- */

export type PoolResult = {
  pooled: Grid
  indices: number[][]
  maxRows: number[][]
  maxCols: number[][]
}

/** MaxPool2d(kernel_size=2, stride=2, return_indices=True). При равенстве берётся первый элемент окна. */
export function maxPool2x2(input: Grid): PoolResult {
  const h = input.length
  const w = input[0]?.length ?? 0
  const ph = Math.floor(h / POOL_KERNEL)
  const pw = Math.floor(w / POOL_KERNEL)
  const pooled: Grid = []
  const indices: number[][] = []
  const maxRows: number[][] = []
  const maxCols: number[][] = []
  for (let i = 0; i < ph; i++) {
    const prow: number[] = []
    const irow: number[] = []
    const rrow: number[] = []
    const crow: number[] = []
    for (let j = 0; j < pw; j++) {
      let best = -Infinity
      let br = 2 * i
      let bc = 2 * j
      for (let di = 0; di < POOL_KERNEL; di++) {
        for (let dj = 0; dj < POOL_KERNEL; dj++) {
          const r = POOL_KERNEL * i + di
          const c = POOL_KERNEL * j + dj
          const v = input[r][c]
          if (v > best) {
            best = v
            br = r
            bc = c
          }
        }
      }
      prow.push(best)
      rrow.push(br)
      crow.push(bc)
      irow.push(br * w + bc)
    }
    pooled.push(prow)
    indices.push(irow)
    maxRows.push(rrow)
    maxCols.push(crow)
  }
  return { pooled, indices, maxRows, maxCols }
}

/* ---------- Nearest ---------- */

/** nn.Upsample(scale_factor=2, mode='nearest'): src = floor(dst * in / out) = floor(dst / 2). */
export function nearestUpsample(pooled: Grid): Grid {
  const ph = pooled.length
  const pw = pooled[0]?.length ?? 0
  const outH = ph * STRIDE
  const outW = pw * STRIDE
  return Array.from({ length: outH }, (_, r) =>
    Array.from({ length: outW }, (_, c) => pooled[Math.floor((r * ph) / outH)][Math.floor((c * pw) / outW)]),
  )
}

/* ---------- Bilinear, align_corners=False ---------- */

export type AxisMap = {
  /** выходная координата */
  o: number
  /** scale*(o+0.5)-0.5 до обрезки */
  raw: number
  /** max(0, raw) — как в PyTorch при align_corners=False */
  src: number
  i0: number
  i1: number
  /** дробная доля λ = src - i0 */
  lam: number
  /** веса соседей i0 и i1: (1-λ) и λ */
  w0: number
  w1: number
}

/** Координата и веса по одной оси: scale*(o+0.5)-0.5, отрицательные значения обрезаются нулём. */
export function bilinearAxis(o: number, inSize: number, outSize: number): AxisMap {
  const raw = ((o + 0.5) * inSize) / outSize - 0.5
  const src = Math.max(0, raw)
  const i0 = Math.min(Math.floor(src), inSize - 1)
  const i1 = Math.min(i0 + 1, inSize - 1)
  const lam = src - i0
  return { o, raw, src, i0, i1, lam, w0: 1 - lam, w1: lam }
}

export type WeightedTerm = { i: number; j: number; w: number }

export type BilinearCell = {
  row: AxisMap
  col: AxisMap
  /** Объединённые по одинаковым входам слагаемые w·p[i,j] (веса в сумме дают 1). */
  terms: WeightedTerm[]
  value: number
}

export function bilinearCell(pooled: Grid, row: number, col: number): BilinearCell {
  const h = pooled.length
  const w = pooled[0]?.length ?? 0
  const rowMap = bilinearAxis(row, h, h * STRIDE)
  const colMap = bilinearAxis(col, w, w * STRIDE)
  const acc = new Map<string, WeightedTerm>()
  const add = (i: number, j: number, weight: number) => {
    if (Math.abs(weight) < 1e-15) return
    const key = `${i},${j}`
    const cur = acc.get(key)
    if (cur) cur.w += weight
    else acc.set(key, { i, j, w: weight })
  }
  add(rowMap.i0, colMap.i0, rowMap.w0 * colMap.w0)
  add(rowMap.i0, colMap.i1, rowMap.w0 * colMap.w1)
  add(rowMap.i1, colMap.i0, rowMap.w1 * colMap.w0)
  add(rowMap.i1, colMap.i1, rowMap.w1 * colMap.w1)
  const terms = [...acc.values()]
  const value = terms.reduce((s, t) => s + t.w * pooled[t.i][t.j], 0)
  return { row: rowMap, col: colMap, terms, value }
}

export function bilinearUpsample(pooled: Grid): Grid {
  const ph = pooled.length
  const pw = pooled[0]?.length ?? 0
  const outH = ph * STRIDE
  const outW = pw * STRIDE
  return Array.from({ length: outH }, (_, r) =>
    Array.from({ length: outW }, (_, c) => bilinearCell(pooled, r, c).value),
  )
}

/* ---------- MaxUnpool ---------- */

/** MaxUnpool2d(kernel_size=2, stride=2): p[i,j] кладётся по сохранённому индексу, остальное — нули. */
export function maxUnpool(pooled: Grid, indices: number[][], outH: number, outW: number): Grid {
  const out: Grid = Array.from({ length: outH }, () => Array<number>(outW).fill(0))
  for (let i = 0; i < pooled.length; i++) {
    for (let j = 0; j < pooled[0].length; j++) {
      const idx = indices[i][j]
      const r = Math.floor(idx / outW)
      const c = idx % outW
      out[r][c] += pooled[i][j]
    }
  }
  return out
}

export function countNonZero(grid: Grid): number {
  let n = 0
  for (const line of grid) for (const v of line) if (Math.abs(v) > 1e-12) n++
  return n
}

/* ---------- ConvTranspose2d, stride=2 ---------- */

/** Ядро кратно stride: 2×2 → padding 0, 4×4 → padding 1; обе дают ровно ×2 (8×8 из 4×4). */
export function padFor(kernel: number): number {
  return kernel === 2 ? 0 : 1
}

export function convTransposeOutputSize(inSide: number, kernelSize: KernelSize, pad = padFor(kernelSize)): number {
  return (inSide - 1) * STRIDE - 2 * pad + kernelSize
}

export type ConvTerm = {
  i: number
  j: number
  a: number
  b: number
  input: number
  weight: number
  contrib: number
}

/** Вклады в выходной пиксель: y[r,c] = Σ p[i,j]·K[a,b], где r = 2i - pad + a, c = 2j - pad + b. */
export function convTransposeTerms(pooled: Grid, kernel: Grid, row: number, col: number): ConvTerm[] {
  const k = kernel.length
  const pad = padFor(k)
  const terms: ConvTerm[] = []
  for (let i = 0; i < pooled.length; i++) {
    for (let j = 0; j < pooled[0].length; j++) {
      const a = row - STRIDE * i + pad
      const b = col - STRIDE * j + pad
      if (a >= 0 && a < k && b >= 0 && b < k) {
        const input = pooled[i][j]
        const weight = kernel[a][b]
        terms.push({ i, j, a, b, input, weight, contrib: input * weight })
      }
    }
  }
  return terms
}

/** Полная карта ConvTranspose2d: каждый вход раскладывает ядро со сдвигом stride=2, перекрытия складываются. */
export function convTranspose(pooled: Grid, kernel: Grid): Grid {
  const k = kernel.length
  const pad = padFor(k)
  const ph = pooled.length
  const pw = pooled[0]?.length ?? 0
  const outH = convTransposeOutputSize(ph, k as KernelSize, pad)
  const outW = convTransposeOutputSize(pw, k as KernelSize, pad)
  const out: Grid = Array.from({ length: outH }, () => Array<number>(outW).fill(0))
  for (let i = 0; i < ph; i++) {
    for (let j = 0; j < pw; j++) {
      for (let a = 0; a < k; a++) {
        for (let b = 0; b < k; b++) {
          const r = STRIDE * i - pad + a
          const c = STRIDE * j - pad + b
          if (r >= 0 && r < outH && c >= 0 && c < outW) {
            out[r][c] += pooled[i][j] * kernel[a][b]
          }
        }
      }
    }
  }
  return out
}

/* ---------- Полный расчёт ---------- */

export type UpsampleResult = {
  input: Grid
  pooled: Grid
  indices: number[][]
  maxRows: number[][]
  maxCols: number[][]
  kernelSize: KernelSize
  kernel: Grid
  pad: number
  outputs: Record<MethodId, Grid>
  bounds: HeatBounds
  poolBounds: HeatBounds
  kernelBounds: HeatBounds
  nonzeroUnpool: number
  inputCount: number
  pooledCount: number
}

export function runUpsampling(input: Grid, kernelSize: KernelSize, kernel: Grid): UpsampleResult {
  const { pooled, indices, maxRows, maxCols } = maxPool2x2(input)
  const ph = pooled.length
  const pw = pooled[0]?.length ?? 0
  const outH = ph * STRIDE
  const outW = pw * STRIDE
  const pad = padFor(kernelSize)
  const nearest = nearestUpsample(pooled)
  const bilinear = bilinearUpsample(pooled)
  const unpool = maxUnpool(pooled, indices, outH, outW)
  const conv = convTranspose(pooled, kernel)
  const outputs: Record<MethodId, Grid> = {
    nearest,
    bilinear,
    unpool,
    convtranspose: conv,
  }
  const all = gridRange(nearest, bilinear, unpool, conv)
  const poolRange = gridRange(pooled)
  const kernelRange = gridRange(kernel)
  return {
    input,
    pooled,
    indices,
    maxRows,
    maxCols,
    kernelSize,
    kernel,
    pad,
    outputs,
    bounds: heatBounds(all.min, all.max),
    poolBounds: heatBounds(poolRange.min, poolRange.max),
    kernelBounds: heatBounds(kernelRange.min, kernelRange.max),
    nonzeroUnpool: countNonZero(unpool),
    inputCount: input.length * (input[0]?.length ?? 0),
    pooledCount: ph * pw,
  }
}

export type SelectionInfo = {
  row: number
  col: number
  nearest: { i: number; j: number; value: number }
  bilinear: BilinearCell
  unpool: {
    i: number
    j: number
    savedIndex: number
    argRow: number
    argCol: number
    blockRow: number
    blockCol: number
    hit: boolean
    value: number
  }
  conv: { terms: ConvTerm[]; value: number }
  values: Record<MethodId, number>
}

export function inspectSelection(res: UpsampleResult, row: number, col: number): SelectionInfo {
  const i = Math.floor(row / STRIDE)
  const j = Math.floor(col / STRIDE)
  const bil = bilinearCell(res.pooled, row, col)
  const savedIndex = res.indices[i][j]
  const argRow = res.maxRows[i][j]
  const argCol = res.maxCols[i][j]
  const hit = argRow === row && argCol === col
  const unpoolValue = hit ? res.pooled[i][j] : 0
  const terms = convTransposeTerms(res.pooled, res.kernel, row, col)
  const convValue = terms.reduce((s, t) => s + t.contrib, 0)
  const nearestValue = res.pooled[Math.floor((row * res.pooled.length) / (res.pooled.length * STRIDE))][
    Math.floor((col * res.pooled[0].length) / (res.pooled[0].length * STRIDE))
  ]
  const values: Record<MethodId, number> = {
    nearest: nearestValue,
    bilinear: bil.value,
    unpool: unpoolValue,
    convtranspose: convValue,
  }
  return {
    row,
    col,
    nearest: {
      i: Math.floor((row * res.pooled.length) / (res.pooled.length * STRIDE)),
      j: Math.floor((col * res.pooled[0].length) / (res.pooled[0].length * STRIDE)),
      value: nearestValue,
    },
    bilinear: bil,
    unpool: {
      i,
      j,
      savedIndex,
      argRow,
      argCol,
      blockRow: argRow - 2 * i,
      blockCol: argCol - 2 * j,
      hit,
      value: unpoolValue,
    },
    conv: { terms, value: convValue },
    values,
  }
}

/* ---------- Автономный скрипт PyTorch ---------- */

function pyNum(v: number): string {
  const r = Number(v.toFixed(4))
  return String(Object.is(r, -0) ? 0 : r)
}

function pyGrid(grid: Grid, pad = '    '): string {
  return grid.map((line) => `${pad}[${line.map(pyNum).join(', ')}],`).join('\n')
}

export function buildPython(res: UpsampleResult, row: number, col: number): string {
  const k = res.kernelSize
  const pad = res.pad
  const padLabel = `${k}×${k}, padding=${pad}`
  return `# Upsampling 8×8 → MaxPool 2×2 → 4×4 → четыре способа поднять до 8×8.
# nearest, bilinear (align_corners=False), MaxUnpool2d (индексы MaxPool2d)
# и ConvTranspose2d (stride=2, ядро ${k}×${k}, padding=${pad}).
# Запуск из папки ML Studio: .venv-nn\\Scripts\\python.exe L11-upsampling.py
import torch
import torch.nn.functional as F

# Вход 8×8 — карта энкодера (значения 0..9).
INPUT = [
${pyGrid(res.input)}
]
x = torch.tensor(INPUT, dtype=torch.float32)[None, None]  # (1, 1, 8, 8)

# 1. MaxPool2d 2×2 со stride 2: карта 4×4 и индексы максимумов.
pooled, indices = F.max_pool2d(x, kernel_size=2, stride=2, return_indices=True)
print("MaxPool2d:", tuple(pooled.shape))

# Ручная проверка MaxPool: первый максимум в окне 2×2 (как в PyTorch).
pooled_ref = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
indices_ref = torch.zeros((1, 1, 4, 4), dtype=torch.long)
for i in range(4):
    for j in range(4):
        best, best_idx = -1e9, 0
        for di in range(2):
            for dj in range(2):
                r, c = 2 * i + di, 2 * j + dj
                if INPUT[r][c] > best:
                    best, best_idx = INPUT[r][c], r * 8 + c
        pooled_ref[0, 0, i, j] = best
        indices_ref[0, 0, i, j] = best_idx
assert torch.equal(pooled, pooled_ref) and torch.equal(indices, indices_ref)

# 2. Nearest: nn.Upsample(scale_factor=2, mode="nearest").
nearest_t = F.interpolate(pooled, scale_factor=2, mode="nearest")
nearest_ref = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
for r in range(8):
    for c in range(8):
        nearest_ref[0, 0, r, c] = pooled[0, 0, r // 2, c // 2]
assert torch.equal(nearest_t, nearest_ref)

# 3. Bilinear, align_corners=False: s = max(0, (4/8)*(o + 0.5) - 0.5).
bilinear_t = F.interpolate(pooled, scale_factor=2, mode="bilinear", align_corners=False)


def axis(o, in_size, out_size):
    src = max(0.0, (in_size / out_size) * (o + 0.5) - 0.5)
    i0 = min(int(src), in_size - 1)
    i1 = min(i0 + 1, in_size - 1)
    return i0, i1, src - i0


bilinear_ref = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
for r in range(8):
    r0, r1, lr = axis(r, 4, 8)
    for c in range(8):
        c0, c1, lc = axis(c, 4, 8)
        v00 = pooled[0, 0, r0, c0]
        v01 = pooled[0, 0, r0, c1]
        v10 = pooled[0, 0, r1, c0]
        v11 = pooled[0, 0, r1, c1]
        bilinear_ref[0, 0, r, c] = (
            (1 - lr) * (1 - lc) * v00
            + (1 - lr) * lc * v01
            + lr * (1 - lc) * v10
            + lr * lc * v11
        )
assert torch.allclose(bilinear_t, bilinear_ref, atol=1e-6)

# 4. MaxUnpool2d: возвращает p[i,j] на место сохранённого максимума, остальное — нули.
unpool_t = F.max_unpool2d(pooled, indices, kernel_size=2, stride=2)
unpool_ref = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
for i in range(4):
    for j in range(4):
        idx = int(indices[0, 0, i, j])
        unpool_ref[0, 0, idx // 8, idx % 8] = pooled[0, 0, i, j]
assert torch.equal(unpool_t, unpool_ref)

# 5. ConvTranspose2d: stride=2, ядро ${k}×${k}, padding=${pad}.
KERNEL = [
${pyGrid(res.kernel)}
]
kernel = torch.tensor(KERNEL, dtype=torch.float32)
conv = torch.nn.ConvTranspose2d(1, 1, kernel_size=${k}, stride=2, padding=${pad}, bias=False)
with torch.no_grad():
    conv.weight.copy_(kernel[None, None])
    conv_t = conv(pooled)
conv_ref = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
for i in range(4):
    for j in range(4):
        for a in range(${k}):
            for b in range(${k}):
                r = 2 * i - ${pad} + a
                c = 2 * j - ${pad} + b
                if 0 <= r < 8 and 0 <= c < 8:
                    conv_ref[0, 0, r, c] += pooled[0, 0, i, j] * kernel[a, b]
assert torch.allclose(conv_t, conv_ref, atol=1e-6)


def show(title, t):
    print(f"\\n{title} · форма {tuple(t.shape)}:")
    for line in t[0, 0].tolist():
        print("  " + " ".join(f"{v:7.4f}" for v in line))


show("pooled (4×4)", pooled)
show("nearest (8×8)", nearest_t)
show("bilinear align_corners=False (8×8)", bilinear_t)
show(f"max_unpool (8×8), ненулевых: {int((unpool_t != 0).sum())}", unpool_t)
show("conv_transpose ${padLabel} (8×8)", conv_t)

ROW, COL = ${row}, ${col}  # выбранный выходной пиксель (0-индексация, как в коде)
print(f"\\nВыбранный пиксель y[{ROW}, {COL}]:")
print(f"  nearest        = {nearest_t[0, 0, ROW, COL].item():.4f}")
print(f"  bilinear       = {bilinear_t[0, 0, ROW, COL].item():.4f}")
print(f"  max_unpool     = {unpool_t[0, 0, ROW, COL].item():.4f}")
print(f"  conv_transpose = {conv_t[0, 0, ROW, COL].item():.4f}")

idx = int(indices[0, 0, ROW // 2, COL // 2])
print(
    f"  MaxPool: окно ({ROW // 2}, {COL // 2}) → индекс {idx} "
    f"(строка {idx // 8}, столбец {idx % 8}), p = {pooled[0, 0, ROW // 2, COL // 2].item():.4f}"
)
print("Все проверки с PyTorch пройдены.")
`
}
