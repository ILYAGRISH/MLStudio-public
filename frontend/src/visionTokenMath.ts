/*
 * L10 «Трансформеры» · Vision Transformer: учебная математика.
 *
 * Здесь только детерминированная демонстрация одного слоя самовнимания:
 * изображение 28×28 → патчи P×P → распрямление → линейная проекция →
 * [CLS] + позиционное кодирование → Q, K, V → softmax → контекст.
 * Это НЕ обученный классификатор: веса заданы формулами и seed = 42.
 *
 * Те же формулы повторены в buildPython() для PyTorch (float64), чтобы
 * экспортированный скрипт печатал те же числа, что и страница.
 */

export type PatchSize = 4 | 7 | 14
export type QueryMode = 'cls' | 'patch'
export type PresetId = 'zero' | 'one' | 'three' | 'four' | 'seven' | 'nine'

export const PATCH_SIZES: PatchSize[] = [4, 7, 14]
export const IMAGE_SIZE = 28
export const DIM = 8
export const HEAD_DIM = 8
export const SEED = 42
export const PE_SCALE = 0.35
export const PIXEL_COUNT = IMAGE_SIZE * IMAGE_SIZE
export const PIXEL_LEVELS = 15
export const DEFAULT_PATCH_SIZE: PatchSize = 7
export const DEFAULT_PATCHES: Record<PatchSize, number> = { 4: 24, 7: 6, 14: 1 }
export const DEFAULT_PRESET: PresetId = 'three'

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/* ---------- Форматирование ---------- */

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return (0).toFixed(digits)
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

export const fmtInt = (v: number) =>
  Number.isFinite(v) ? Math.round(v).toLocaleString('ru-RU') : '—'

export const fmtHex = (v: number) => clamp(Math.round(v), 0, 15).toString(16).toUpperCase()

export function patchWord(count: number): string {
  const lastTwo = count % 100
  const last = count % 10
  if (last === 1 && lastTwo !== 11) return 'патч'
  if (last >= 2 && last <= 4 && (lastTwo < 12 || lastTwo > 14)) return 'патча'
  return 'патчей'
}

/* ---------- Детерминированный генератор и округление ---------- */

export function lcg(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return ((state >>> 8) / 16777216) * 2 - 1
  }
}

export function roundTo(v: number, digits: number): number {
  const m = 10 ** digits
  const r = (Math.sign(v) * Math.floor(Math.abs(v) * m + 0.5)) / m
  return Object.is(r, -0) ? 0 : r
}

/* ---------- Собственные готовые примеры цифр 28×28 ---------- */

type Pt = [number, number]

function arc(cx: number, cy: number, rx: number, ry: number, a0: number, a1: number, n = 36): Pt[] {
  const pts: Pt[] = []
  for (let i = 0; i <= n; i++) {
    const a = ((a0 + ((a1 - a0) * i) / n) * Math.PI) / 180
    pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)])
  }
  return pts
}

const seg = (x1: number, y1: number, x2: number, y2: number): Pt[] => [
  [x1, y1],
  [x2, y2],
]

const GLYPHS: { id: PresetId; label: string; strokes: Pt[][] }[] = [
  { id: 'zero', label: '0', strokes: [arc(14, 14, 7.8, 10.6, 0, 360)] },
  {
    id: 'one',
    label: '1',
    strokes: [seg(9.5, 8.5, 14, 4.5), seg(14, 4.5, 14, 23), seg(8.5, 23, 19.5, 23)],
  },
  {
    id: 'three',
    label: '3',
    strokes: [arc(13.5, 9.3, 7.2, 5.3, 200, 440), arc(13.5, 18.2, 8.0, 6.0, -72, 170)],
  },
  {
    id: 'four',
    label: '4',
    strokes: [seg(17.5, 4.5, 6.5, 18.5), seg(6.5, 18.5, 23, 18.5), seg(17.5, 4.5, 17.5, 24)],
  },
  { id: 'seven', label: '7', strokes: [seg(5.5, 6.0, 22.5, 6.0), seg(22.5, 6.0, 11.5, 24.0)] },
  {
    id: 'nine',
    label: '9',
    strokes: [arc(14, 10.4, 7.2, 6.2, 0, 360), arc(21.0, 14.0, 4.6, 8.0, -55, 115)],
  },
]

/** Рисует цифру собственными штрихами в сетке 28×28; значения — целые 0…15. */
function renderGlyph(strokes: Pt[][], core = 1.75, soft = 1.15): number[] {
  const out = new Array<number>(PIXEL_COUNT).fill(0)
  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const px = x + 0.5
      const py = y + 0.5
      let best = 0
      for (const pts of strokes) {
        for (let i = 0; i < pts.length - 1; i++) {
          const [x1, y1] = pts[i]
          const [x2, y2] = pts[i + 1]
          const dx = x2 - x1
          const dy = y2 - y1
          const l2 = dx * dx + dy * dy
          const t = l2 === 0 ? 0 : clamp(((px - x1) * dx + (py - y1) * dy) / l2, 0, 1)
          const d = Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
          const v = clamp((core + soft - d) / soft, 0, 1)
          if (v > best) best = v
        }
      }
      out[y * IMAGE_SIZE + x] = Math.round(best * PIXEL_LEVELS)
    }
  }
  return out
}

export const DIGIT_PRESETS: { id: PresetId; label: string; pixels: number[] }[] = GLYPHS.map((g) => ({
  id: g.id,
  label: g.label,
  pixels: renderGlyph(g.strokes),
}))

export const presetPixels = (id: PresetId): number[] => {
  const found = DIGIT_PRESETS.find((p) => p.id === id) ?? DIGIT_PRESETS[0]
  return found.pixels.slice()
}

/* ---------- Детерминированные веса слоя ---------- */

export type DemoWeights = {
  patchW: number[][]
  patchB: number[]
  cls: number[]
  pos: number[][]
  wq: number[][]
  bq: number[]
  wk: number[][]
  bk: number[]
  wv: number[][]
  bv: number[]
}

const CLS_BASE = [0.85, -0.03, 0.03, 0.08, 0, 0, 0, 0]
const GAIN_QK = [2.0, 1.2, 1.2, 1.3, 1.0, 1.0, 1.2, 1.2]
const GAIN_V = [0.9, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2]

/**
 * Веса учебного слоя для конкретного P. Формулы совпадают с build_weights() в Python.
 * Проекция патча: 8 «фильтров» (средний тон, вертикальный/горизонтальный перепад,
 * центр-фон, половины, диагонали) с малой детерминированной поправкой.
 * Q/K/V: почти диагональные матрицы с малым детерминированным смешиванием.
 */
export function buildWeights(patchSize: PatchSize, seed = SEED): DemoWeights {
  const g = IMAGE_SIZE / patchSize
  const m = g * g
  const n = m + 1
  const p2 = patchSize * patchSize
  const rnd = lcg(seed + patchSize * 101 + 7)

  const raw: number[][] = Array.from({ length: DIM }, () => new Array<number>(p2).fill(0))
  for (let a = 0; a < patchSize; a++) {
    for (let b = 0; b < patchSize; b++) {
      const k = a * patchSize + b
      const u = (b + 0.5) / patchSize - 0.5
      const v = (a + 0.5) / patchSize - 0.5
      const rad = Math.hypot(u, v)
      raw[0][k] = 1
      raw[1][k] = v
      raw[2][k] = u
      raw[3][k] = 0.22 - rad
      raw[4][k] = v < 0 ? 1 : -1
      raw[5][k] = u < 0 ? 1 : -1
      raw[6][k] = 4 * u * v
      raw[7][k] = 4 * (u * u - v * v)
    }
  }
  const patchW = raw.map((row) => {
    const l1 = row.reduce((s, x) => s + Math.abs(x), 0)
    return row.map((x) => roundTo((x / l1) * (1 + 0.18 * rnd()), 5))
  })
  const patchB = new Array<number>(DIM).fill(0)
  const cls = CLS_BASE.slice()

  const pos: number[][] = Array.from({ length: n }, () => new Array<number>(DIM).fill(0))
  for (let p = 0; p < n; p++) {
    for (let i = 0; i < DIM / 2; i++) {
      const ang = p / Math.pow(10000, (2 * i) / DIM)
      pos[p][2 * i] = PE_SCALE * Math.sin(ang)
      pos[p][2 * i + 1] = PE_SCALE * Math.cos(ang)
    }
  }

  const mkQkv = (gains: number[], mix: number, stream: number): [number[][], number[]] => {
    const r = lcg(seed + patchSize * 101 + stream)
    const w = Array.from({ length: DIM }, (_, i) =>
      Array.from({ length: DIM }, (_, j) => roundTo((i === j ? gains[i] : 0) + mix * r(), 4)),
    )
    const b = Array.from({ length: DIM }, () => roundTo(0.02 * r(), 4))
    return [w, b]
  }
  const [wq, bq] = mkQkv(GAIN_QK, 0.045, 1001)
  const [wk, bk] = mkQkv(GAIN_QK, 0.045, 2002)
  const [wv, bv] = mkQkv(GAIN_V, 0.04, 3003)

  return { patchW, patchB, cls, pos, wq, bq, wk, bk, wv, bv }
}

/* ---------- Прямой проход учебного слоя ---------- */

export type PatchData = {
  index: number
  row: number
  col: number
  pixelsInt: number[]
  flat: number[]
  flatHex: string
  proj: number[]
  pos: number[]
  token: number[]
}

export type VisionDemo = {
  patchSize: PatchSize
  grid: number
  patchCount: number
  tokenCount: number
  dim: number
  headDim: number
  pixelsInt: number[]
  patches: PatchData[]
  posEmbed: number[][]
  tokens: number[][]
  q: number[][]
  k: number[][]
  v: number[][]
  scores: number[][]
  attn: number[][]
  context: number[][]
  weights: DemoWeights
}

const linear = (x: number[], w: number[][], b: number[]): number[] => {
  const out = new Array<number>(DIM).fill(0)
  for (let i = 0; i < DIM; i++) {
    let s = b[i]
    const row = w[i]
    for (let j = 0; j < DIM; j++) s += row[j] * x[j]
    out[i] = s
  }
  return out
}

const softmaxRow = (row: number[]): number[] => {
  let mx = -Infinity
  for (const v of row) if (v > mx) mx = v
  const ex = row.map((v) => Math.exp(v - mx))
  let s = 0
  for (const v of ex) s += v
  return ex.map((v) => v / s)
}

/**
 * Полный детерминированный расчёт для текущей картинки (целые 0…15) и размера патча.
 * Пиксели переводим в [0, 1] делением на 15 — так же, как в Python-скрипте.
 */
export function runVisionDemo(
  pixelsInt: ArrayLike<number>,
  patchSize: PatchSize,
  seed = SEED,
): VisionDemo {
  const g = IMAGE_SIZE / patchSize
  const m = g * g
  const n = m + 1
  const p = patchSize
  const src = Array.from({ length: PIXEL_COUNT }, (_, i) => clamp(Math.round(pixelsInt[i] ?? 0), 0, PIXEL_LEVELS))
  const weights = buildWeights(patchSize, seed)

  const patches: PatchData[] = []
  for (let pr = 0; pr < g; pr++) {
    for (let pc = 0; pc < g; pc++) {
      const index = pr * g + pc
      const flatInt: number[] = []
      const flat: number[] = []
      for (let a = 0; a < p; a++) {
        for (let b = 0; b < p; b++) {
          const v = src[(pr * p + a) * IMAGE_SIZE + (pc * p + b)]
          flatInt.push(v)
          flat.push(v / PIXEL_LEVELS)
        }
      }
      const proj = new Array<number>(DIM).fill(0)
      for (let d = 0; d < DIM; d++) {
        let s = weights.patchB[d]
        const row = weights.patchW[d]
        for (let k = 0; k < flat.length; k++) s += row[k] * flat[k]
        proj[d] = s
      }
      const pos = weights.pos[index + 1].slice()
      const token = proj.map((v, d) => v + pos[d])
      patches.push({
        index,
        row: pr,
        col: pc,
        pixelsInt: flatInt,
        flat,
        flatHex: flatInt.map(fmtHex).join(''),
        proj,
        pos,
        token,
      })
    }
  }

  const tokens: number[][] = new Array(n)
  tokens[0] = weights.cls.map((v, d) => v + weights.pos[0][d])
  for (let i = 0; i < m; i++) tokens[i + 1] = patches[i].token.slice()

  const q = tokens.map((t) => linear(t, weights.wq, weights.bq))
  const k = tokens.map((t) => linear(t, weights.wk, weights.bk))
  const v = tokens.map((t) => linear(t, weights.wv, weights.bv))

  const scale = 1 / Math.sqrt(HEAD_DIM)
  const scores: number[][] = []
  const attn: number[][] = []
  const context: number[][] = []
  for (let i = 0; i < n; i++) {
    const rowScores = new Array<number>(n).fill(0)
    for (let j = 0; j < n; j++) {
      let dot = 0
      for (let d = 0; d < HEAD_DIM; d++) dot += q[i][d] * k[j][d]
      rowScores[j] = dot * scale
    }
    const rowAttn = softmaxRow(rowScores)
    scores.push(rowScores)
    attn.push(rowAttn)
    const ctx = new Array<number>(DIM).fill(0)
    for (let j = 0; j < n; j++) {
      const a = rowAttn[j]
      for (let d = 0; d < DIM; d++) ctx[d] += a * v[j][d]
    }
    context.push(ctx)
  }

  return {
    patchSize,
    grid: g,
    patchCount: m,
    tokenCount: n,
    dim: DIM,
    headDim: HEAD_DIM,
    pixelsInt: src,
    patches,
    posEmbed: weights.pos,
    tokens,
    q,
    k,
    v,
    scores,
    attn,
    context,
    weights,
  }
}

/* ---------- Вспомогательные функции внимания ---------- */

export const queryIndexFor = (mode: QueryMode, selectedPatch: number) =>
  mode === 'cls' ? 0 : selectedPatch + 1

export const tokenLabel = (tokenIndex: number) =>
  tokenIndex === 0 ? '[CLS]' : `патч #${tokenIndex - 1}`

export const tokenShort = (tokenIndex: number) => (tokenIndex === 0 ? '[CLS]' : `#${tokenIndex - 1}`)

export const topTokens = (row: number[], count: number): number[] =>
  row
    .map((w, i) => ({ w, i }))
    .sort((a, b) => b.w - a.w || a.i - b.i)
    .slice(0, count)
    .map((x) => x.i)

export const patchCoords = (patchSize: PatchSize, index: number) => {
  const g = IMAGE_SIZE / patchSize
  return { row: Math.floor(index / g), col: index % g, grid: g }
}

/* ---------- Количество токенов и цена N² ---------- */

export type TokenStats = {
  patchSize: PatchSize
  grid: number
  patchCount: number
  tokenCount: number
  pairs: number
  qk: number
  av: number
  qkv: number
  proj: number
  total: number
  pixelPairs: number
  ratio: number
}

export function tokenStats(patchSize: PatchSize): TokenStats {
  const grid = IMAGE_SIZE / patchSize
  const patchCount = grid * grid
  const tokenCount = patchCount + 1
  const pairs = tokenCount * tokenCount
  const qk = pairs * DIM
  const av = pairs * DIM
  const qkv = 3 * tokenCount * DIM * DIM
  const proj = patchCount * patchSize * patchSize * DIM
  const pixelPairs = PIXEL_COUNT * PIXEL_COUNT
  return {
    patchSize,
    grid,
    patchCount,
    tokenCount,
    pairs,
    qk,
    av,
    qkv,
    proj,
    total: proj + qkv + qk + av,
    pixelPairs,
    ratio: pixelPairs / pairs,
  }
}

export const ALL_TOKEN_STATS: Record<PatchSize, TokenStats> = {
  4: tokenStats(4),
  7: tokenStats(7),
  14: tokenStats(14),
}

/* ---------- Экспорт PyTorch-скрипта, повторяющего текущие значения ---------- */

export type PythonOptions = {
  pixelsInt: ArrayLike<number>
  patchSize: PatchSize
  queryMode: QueryMode
  selectedPatch: number
  seed?: number
}

export function buildPython({
  pixelsInt,
  patchSize,
  queryMode,
  selectedPatch,
  seed = SEED,
}: PythonOptions): string {
  const rows: string[] = []
  for (let r = 0; r < IMAGE_SIZE; r++) {
    let line = ''
    for (let c = 0; c < IMAGE_SIZE; c++) {
      line += fmtHex(clamp(Math.round(pixelsInt[r * IMAGE_SIZE + c] ?? 0), 0, PIXEL_LEVELS))
    }
    rows.push(`    "${line}",`)
  }
  const hexBlock = rows.join('\n')

  return `"""L10 «Трансформеры» · Vision Transformer: патчи, токены и один слой внимания.

Учебная демонстрация, НЕ обученный классификатор: веса заданы детерминированно,
класс цифры не предсказывается. Скрипт повторяет текущее состояние страницы:
картинку 28x28, размер патча, выбранный патч и запрос внимания.

Запуск из папки ML Studio:
    .venv-nn/Scripts/python.exe -X utf8 L10-vision-tokens.py
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

torch.set_default_dtype(torch.float64)  # чтобы значения совпали со страницей

SEED = ${seed}
IMG = ${IMAGE_SIZE}
DIM = ${DIM}
HEAD_DIM = ${HEAD_DIM}
PATCH_SIZE = ${patchSize}
QUERY = "${queryMode}"      # "cls" — внимание из [CLS]; "patch" — из выбранного патча
PATCH_INDEX = ${selectedPatch}       # выбранный патч (с 0, слева направо, сверху вниз)
PIXELS_HEX = [
${hexBlock}
]


def fmt(x, nd=3):
    s = f"{float(x):.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def fmt_vec(values, nd=3):
    return "[" + ", ".join(fmt(v, nd) for v in values) + "]"


def lcg(seed):
    state = seed & 0xFFFFFFFF

    def nxt():
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return ((state >> 8) / 16777216.0) * 2.0 - 1.0

    return nxt


def round_to(x, nd):
    m = 10 ** nd
    r = math.copysign(math.floor(abs(x) * m + 0.5) / m, x)
    return 0.0 if r == 0 else r


def build_weights(patch_size, seed=SEED):
    """Те же детерминированные веса, что на странице."""
    g = IMG // patch_size
    m = g * g
    n = m + 1
    p2 = patch_size * patch_size

    rnd = lcg(seed + patch_size * 101 + 7)
    raw = [[0.0] * p2 for _ in range(DIM)]
    for a in range(patch_size):
        for b in range(patch_size):
            k = a * patch_size + b
            u = (b + 0.5) / patch_size - 0.5
            v = (a + 0.5) / patch_size - 0.5
            rad = math.hypot(u, v)
            raw[0][k] = 1.0
            raw[1][k] = v
            raw[2][k] = u
            raw[3][k] = 0.22 - rad
            raw[4][k] = 1.0 if v < 0 else -1.0
            raw[5][k] = 1.0 if u < 0 else -1.0
            raw[6][k] = 4.0 * u * v
            raw[7][k] = 4.0 * (u * u - v * v)
    patch_w = []
    for d in range(DIM):
        l1 = sum(abs(x) for x in raw[d])
        patch_w.append([round_to(raw[d][k] / l1 * (1.0 + 0.18 * rnd()), 5) for k in range(p2)])
    patch_b = [0.0] * DIM
    cls = [0.85, -0.03, 0.03, 0.08, 0.0, 0.0, 0.0, 0.0]

    pos = [[0.0] * DIM for _ in range(n)]
    for p in range(n):
        for i in range(DIM // 2):
            ang = p / (10000.0 ** (2 * i / DIM))
            pos[p][2 * i] = 0.35 * math.sin(ang)
            pos[p][2 * i + 1] = 0.35 * math.cos(ang)

    def qkv(gains, mix, stream):
        r = lcg(seed + patch_size * 101 + stream)
        w = [[round_to((gains[i] if i == j else 0.0) + mix * r(), 4) for j in range(DIM)] for i in range(DIM)]
        b = [round_to(0.02 * r(), 4) for _ in range(DIM)]
        return w, b

    gain_qk = [2.0, 1.2, 1.2, 1.3, 1.0, 1.0, 1.2, 1.2]
    gain_v = [0.9, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2]
    wq, bq = qkv(gain_qk, 0.045, 1001)
    wk, bk = qkv(gain_qk, 0.045, 2002)
    wv, bv = qkv(gain_v, 0.04, 3003)
    return dict(patch_w=patch_w, patch_b=patch_b, cls=cls, pos=pos,
                wq=wq, bq=bq, wk=wk, bk=bk, wv=wv, bv=bv)


class TinyViTAttention(nn.Module):
    """Один слой ViT: патчи -> проекция -> [CLS] + позиции -> Q, K, V -> softmax."""

    def __init__(self, patch_size, num_patches, dim=DIM):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.patch_proj = nn.Linear(patch_size * patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

    def forward(self, image):
        # image: (1, 1, 28, 28), значения пикселей в [0, 1]
        p = self.patch_size
        g = IMG // p
        # 1) Реальное разбиение на патчи и распрямление: (1, 1, 28, 28) -> (1, M, P*P)
        patches = image.unfold(2, p, p).unfold(3, p, p)   # (1, 1, g, g, P, P)
        patches = patches.reshape(1, g * g, p * p)        # каждый патч — строка длины P*P
        tokens = self.patch_proj(patches)                 # линейная проекция: (1, M, dim)
        cls = self.cls_token.expand(1, -1, -1)            # (1, 1, dim)
        x = torch.cat([cls, tokens], dim=1)               # [CLS] + патчи: (1, N, dim)
        x = x + self.pos_embed                            # позиционное кодирование
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(HEAD_DIM)   # (1, N, N)
        attn = F.softmax(scores, dim=-1)                  # строки — запросы, столбцы — ключи
        context = attn @ v                                # (1, N, dim)
        return dict(patches=patches, tokens=tokens, x=x, q=q, k=k, v=v,
                    scores=scores, attn=attn, context=context)


def load_layer(patch_size, seed=SEED):
    g = IMG // patch_size
    m = g * g
    w = build_weights(patch_size, seed)
    layer = TinyViTAttention(patch_size, m, DIM)
    with torch.no_grad():
        layer.patch_proj.weight.copy_(torch.tensor(w["patch_w"]))
        layer.patch_proj.bias.copy_(torch.tensor(w["patch_b"]))
        layer.cls_token.copy_(torch.tensor(w["cls"]).view(1, 1, DIM))
        layer.pos_embed.copy_(torch.tensor(w["pos"]).view(1, -1, DIM))
        layer.q_proj.weight.copy_(torch.tensor(w["wq"]))
        layer.q_proj.bias.copy_(torch.tensor(w["bq"]))
        layer.k_proj.weight.copy_(torch.tensor(w["wk"]))
        layer.k_proj.bias.copy_(torch.tensor(w["bk"]))
        layer.v_proj.weight.copy_(torch.tensor(w["wv"]))
        layer.v_proj.bias.copy_(torch.tensor(w["bv"]))
    layer.eval()
    layer.requires_grad_(False)
    return layer


def decode_pixels():
    assert len(PIXELS_HEX) == IMG, "нужно 28 строк"
    rows = []
    for row in PIXELS_HEX:
        assert len(row) == IMG, "в строке 28 hex-пикселей"
        rows.append([int(ch, 16) / 15.0 for ch in row])
    return torch.tensor(rows)


def print_number_grid(values, width):
    for r in range(0, len(values), width):
        chunk = values[r:r + width]
        print("  " + " ".join(fmt(v) for v in chunk))


def main():
    torch.manual_seed(SEED)
    g = IMG // PATCH_SIZE
    m = g * g
    n = m + 1
    layer = load_layer(PATCH_SIZE, SEED)
    image = decode_pixels().view(1, 1, IMG, IMG)
    with torch.no_grad():
        out = layer(image)

    attn = out["attn"][0]          # (N, N)
    patches = out["patches"][0]    # (M, P*P)
    x_tokens = out["x"][0]         # (N, DIM)

    # 1. Разбиение, количество токенов и цена N^2
    print(f"P = {PATCH_SIZE}: сетка {g}x{g} = {m} патчей; токенов N = 1 + {m} = {n}")
    print(f"N^2 = {n * n} пар (матрица внимания {n}x{n}); N^2 * d = {n * n * DIM} умножений в QK^T при d = {DIM}")
    print(f"2 * N^2 * d = {2 * n * n * DIM}; 3 * N * d^2 = {3 * n * DIM * DIM}; проекция патчей = {m * PATCH_SIZE * PATCH_SIZE * DIM}")
    total = m * PATCH_SIZE * PATCH_SIZE * DIM + 3 * n * DIM * DIM + 2 * n * n * DIM
    print(f"Всего умножений-сложений на слой: {total}")

    # 2. Выбранный патч: распрямление, проекция, позиционное кодирование
    r0, c0 = divmod(PATCH_INDEX, g)
    flat = patches[PATCH_INDEX]
    proj = flat @ layer.patch_proj.weight.T + layer.patch_proj.bias
    pos = layer.pos_embed[0, PATCH_INDEX + 1]
    print(f"\\nВыбранный патч #{PATCH_INDEX}: строка {r0 + 1}, столбец {c0 + 1} (P={PATCH_SIZE}, P^2={PATCH_SIZE * PATCH_SIZE})")
    print("Распрямлённый патч x_p (значения пикселей / 15, строка за строкой):")
    print_number_grid(flat, PATCH_SIZE)
    print("Проекция E = W_patch * x_p + b_patch:", fmt_vec(proj))
    print("Позиционное кодирование PE:", fmt_vec(pos))
    print("Токен z = E + PE:", fmt_vec(x_tokens[PATCH_INDEX + 1]))
    print("Токен [CLS]:", fmt_vec(x_tokens[0]))

    # 3. Внимание выбранного запроса
    qi = 0 if QUERY == "cls" else PATCH_INDEX + 1
    q_label = "[CLS]" if qi == 0 else f"патч #{PATCH_INDEX}"
    row = attn[qi]
    print(f"\\nЗапрос: {q_label} (токен {qi}); q = W_Q * z + b_Q:", fmt_vec(out["q"][0, qi]))
    print("Оценки s = q * K^T / sqrt(d) и веса alpha = softmax(s):")
    order = sorted(range(n), key=lambda j: (-float(row[j]), j))
    for j in order:
        name = "[CLS]" if j == 0 else f"патч #{j - 1}"
        print(f"  {name:>9s} (токен {j:2d}): s = {fmt(out['scores'][0, qi, j]):>7s}   alpha = {fmt(row[j])}")
    print(f"Сумма весов alpha: {fmt(row.sum(), 4)}")
    print(f"[CLS] в строке запроса: alpha = {fmt(row[0])}")
    print("Карта внимания по патчам (строки — строки сетки):")
    for r in range(g):
        print("  " + " ".join(fmt(row[1 + r * g + c]) for c in range(g)))
    top = ", ".join(("[CLS]" if j == 0 else f"#{j - 1}") + " " + fmt(row[j]) for j in order[:5])
    print("Топ-5 токенов:", top)
    print("Контекст C = sum_j alpha_j * v_j:", fmt_vec(out["context"][0, qi]))
    print("\\nЭто учебная демонстрация одного слоя внимания, а не обученный классификатор:")
    print("веса заданы детерминированно, класс цифры не предсказывается.")


if __name__ == "__main__":
    main()
`
}
