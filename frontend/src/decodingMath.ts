/* L10: декодирование последовательностей на учебном дереве условных вероятностей.
   Дерево придумано для урока (это не обученная языковая модель):
   жадный выбор первого слова заводит в менее вероятную ветку, а beam search находит ветку получше. */

export const EOS = 'EOS'
export const MAX_TOKENS = 10
export const MAX_BEAM = 5
export const MAX_TOP_K = 4
export const MIN_TEMPERATURE = 0.1
export const MAX_TEMPERATURE = 2
export const MIN_TOP_P = 0.1
export const SEED_LIMIT = 9999

export type Dist = [string, number][]

/** Префикс (слова через пробел, "" — начало фразы) → отсортированные по убыванию p варианты продолжения.
    Если префикса нет в таблице, единственное продолжение — EOS с вероятностью 1. */
export const TREE: Record<string, Dist> = {
  '': [
    ['Старый', 0.42],
    ['Рыжий', 0.31],
    ['Мой', 0.22],
    [EOS, 0.05],
  ],
  'Старый': [
    ['пёс', 0.46],
    ['кот', 0.30],
    ['дом', 0.16],
    [EOS, 0.08],
  ],
  'Рыжий': [
    ['кот', 0.72],
    ['пёс', 0.18],
    [EOS, 0.10],
  ],
  'Мой': [
    ['кот', 0.52],
    ['брат', 0.30],
    [EOS, 0.18],
  ],

  'Старый пёс': [
    ['спит', 0.44],
    ['лежит', 0.28],
    ['грызёт', 0.20],
    [EOS, 0.08],
  ],
  'Старый кот': [
    ['спит', 0.50],
    ['лежит', 0.30],
    [EOS, 0.20],
  ],
  'Старый дом': [
    ['стоит', 0.64],
    [EOS, 0.36],
  ],
  'Рыжий кот': [
    ['спит', 0.58],
    ['сидит', 0.24],
    ['лежит', 0.12],
    [EOS, 0.06],
  ],
  'Рыжий пёс': [
    ['спит', 0.40],
    ['лежит', 0.36],
    [EOS, 0.24],
  ],
  'Мой кот': [
    ['спит', 0.48],
    ['сидит', 0.30],
    ['лежит', 0.12],
    [EOS, 0.10],
  ],
  'Мой брат': [
    ['читает', 0.44],
    ['спит', 0.38],
    [EOS, 0.18],
  ],

  'Старый пёс спит': [
    ['на', 0.54],
    [EOS, 0.24],
    ['крепко', 0.14],
    ['рядом', 0.08],
  ],
  'Старый пёс лежит': [
    [EOS, 0.50],
    ['на', 0.38],
    ['тихо', 0.12],
  ],
  'Старый пёс грызёт': [
    ['кость', 0.48],
    [EOS, 0.30],
    ['тапки', 0.22],
  ],
  'Старый кот спит': [
    ['на', 0.56],
    [EOS, 0.22],
    ['крепко', 0.14],
    ['рядом', 0.08],
  ],
  'Старый кот лежит': [
    [EOS, 0.48],
    ['на', 0.40],
    ['тихо', 0.12],
  ],
  'Старый дом стоит': [
    ['у', 0.48],
    [EOS, 0.28],
    ['один', 0.24],
  ],
  'Рыжий кот спит': [
    ['на', 0.66],
    [EOS, 0.18],
    ['крепко', 0.10],
    ['рядом', 0.06],
  ],
  'Рыжий кот сидит': [
    [EOS, 0.52],
    ['на', 0.36],
    ['тихо', 0.12],
  ],
  'Рыжий кот лежит': [
    [EOS, 0.46],
    ['на', 0.42],
    ['тихо', 0.12],
  ],
  'Рыжий пёс спит': [
    ['на', 0.50],
    [EOS, 0.28],
    ['крепко', 0.14],
    ['рядом', 0.08],
  ],
  'Рыжий пёс лежит': [
    [EOS, 0.50],
    ['на', 0.38],
    ['тихо', 0.12],
  ],
  'Мой кот спит': [
    ['на', 0.60],
    [EOS, 0.22],
    ['крепко', 0.12],
    ['рядом', 0.06],
  ],
  'Мой кот сидит': [
    [EOS, 0.50],
    ['на', 0.38],
    ['тихо', 0.12],
  ],
  'Мой кот лежит': [
    [EOS, 0.48],
    ['на', 0.40],
    ['тихо', 0.12],
  ],
  'Мой брат читает': [
    ['книгу', 0.52],
    [EOS, 0.28],
    ['газету', 0.20],
  ],
  'Мой брат спит': [
    ['на', 0.56],
    [EOS, 0.26],
    ['крепко', 0.12],
    ['рядом', 0.06],
  ],

  'Старый пёс спит на': [
    ['коврике', 0.52],
    ['полу', 0.30],
    ['диване', 0.18],
  ],
  'Старый пёс лежит на': [
    ['полу', 0.44],
    ['коврике', 0.36],
    ['диване', 0.20],
  ],
  'Старый кот спит на': [
    ['диване', 0.46],
    ['коврике', 0.30],
    ['подоконнике', 0.24],
  ],
  'Старый кот лежит на': [
    ['диване', 0.42],
    ['коврике', 0.34],
    ['полу', 0.24],
  ],
  'Рыжий кот спит на': [
    ['подоконнике', 0.64],
    ['диване', 0.22],
    ['коврике', 0.14],
  ],
  'Рыжий кот сидит на': [
    ['подоконнике', 0.46],
    ['стуле', 0.30],
    ['диване', 0.24],
  ],
  'Рыжий кот лежит на': [
    ['диване', 0.46],
    ['подоконнике', 0.34],
    ['коврике', 0.20],
  ],
  'Рыжий пёс спит на': [
    ['коврике', 0.54],
    ['полу', 0.30],
    ['диване', 0.16],
  ],
  'Рыжий пёс лежит на': [
    ['полу', 0.42],
    ['коврике', 0.38],
    ['диване', 0.20],
  ],
  'Мой кот спит на': [
    ['подоконнике', 0.50],
    ['диване', 0.34],
    ['коврике', 0.16],
  ],
  'Мой кот сидит на': [
    ['подоконнике', 0.40],
    ['стуле', 0.36],
    ['диване', 0.24],
  ],
  'Мой кот лежит на': [
    ['диване', 0.46],
    ['подоконнике', 0.30],
    ['коврике', 0.24],
  ],
  'Мой брат спит на': [
    ['диване', 0.44],
    ['полу', 0.32],
    ['коврике', 0.24],
  ],
  'Старый дом стоит у': [
    ['реки', 0.54],
    ['дороги', 0.46],
  ],
}

export const TREE_CONTEXTS = Object.keys(TREE).length

export function keyOf(prefix: string[]): string {
  return prefix.join(' ')
}

export function dist(prefix: string[]): Dist {
  const row = TREE[keyOf(prefix)]
  if (!row) return [[EOS, 1]]
  return row.map(([token, prob]) => [token, prob] as [string, number])
}

export function isBranch(prefix: string[]): boolean {
  return Object.prototype.hasOwnProperty.call(TREE, keyOf(prefix))
}

/* ---------- Форматирование (как в Python-скрипте) ---------- */

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v))
}

/** 3 знака, минус «−», без −0.000. */
export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return (0).toFixed(digits)
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

/** Короткая запись без хвостовых нулей: 0.9, 1, 0.85. */
export function num(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return '0'
  const r = Number(v.toFixed(digits))
  return String(Object.is(r, -0) ? 0 : r).replace('-', '−')
}

/** Вероятность с 4 знаками после запятой. */
export function fmtP(p: number): string {
  return fmt(p, 4)
}

/** Процент: 0.42 → «42.0%». */
export function pct(v: number, digits = 1): string {
  return `${(100 * v).toFixed(digits)}%`
}

export function phrase(tokens: string[]): string {
  return tokens.length ? tokens.join(' ') : '∅'
}

export function wordsOnly(tokens: string[]): string {
  const w = tokens.filter((t) => t !== EOS)
  return w.length ? w.join(' ') : '(пусто)'
}

export function prefixLabel(tokens: string[]): string {
  return tokens.length ? tokens.join(' ') : '⟨BOS⟩'
}

export function signed(v: number, digits = 3): string {
  const s = fmt(v, digits)
  return v > 0 ? `+${s}` : s
}

/* ---------- Генератор PRNG mulberry32 (тот же в Python) ---------- */

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), a) >>> 0
    t = ((t + Math.imul(t ^ (t >>> 7), (t | 61) >>> 0)) >>> 0) ^ t
    t = t >>> 0
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/* ---------- Жадный поиск ---------- */

export type Option = { token: string; prob: number; logp: number }

export type GreedyStep = {
  index: number
  prefix: string[]
  options: Option[]
  chosen: Option
  chosenIndex: number
  logp: number
  total: number
  finished: boolean
}

export type GreedyRun = {
  steps: GreedyStep[]
  tokens: string[]
  total: number
  prob: number
  finished: boolean
}

export function runGreedy(): GreedyRun {
  let prefix: string[] = []
  let total = 0
  const steps: GreedyStep[] = []
  for (let t = 0; t < MAX_TOKENS; t++) {
    const options = dist(prefix).map(([token, prob]) => ({ token, prob, logp: Math.log(prob) }))
    let chosenIndex = 0
    for (let i = 1; i < options.length; i++) {
      if (options[i].prob > options[chosenIndex].prob) chosenIndex = i
    }
    const chosen = options[chosenIndex]
    total += chosen.logp
    prefix = [...prefix, chosen.token]
    steps.push({
      index: t,
      prefix: prefix.slice(0, -1),
      options,
      chosen,
      chosenIndex,
      logp: chosen.logp,
      total,
      finished: chosen.token === EOS,
    })
    if (chosen.token === EOS) break
  }
  return {
    steps,
    tokens: prefix,
    total,
    prob: Math.exp(total),
    finished: prefix[prefix.length - 1] === EOS,
  }
}

/* ---------- Beam search ---------- */

export type BeamHyp = {
  tokens: string[]
  logp: number
  finished: boolean
}

export type BeamRow = {
  parentRank: number
  parent: string[]
  parentLogp: number
  token: string | null // null — готовая гипотеза перенесена без раскрытия
  prob: number | null
  logp: number | null
  total: number
  carried: boolean
  kept: boolean
  rank: number | null
}

export type BeamStep = {
  index: number
  beamIn: BeamHyp[]
  rows: BeamRow[]
  kept: BeamHyp[]
}

export type BeamRun = {
  width: number
  steps: BeamStep[]
  tokens: string[]
  total: number
  prob: number
  finished: boolean
}

export function runBeam(width: number): BeamRun {
  const B = clamp(Math.round(width), 1, MAX_BEAM)
  let beam: BeamHyp[] = [{ tokens: [], logp: 0, finished: false }]
  const steps: BeamStep[] = []
  for (let t = 0; t < MAX_TOKENS; t++) {
    const beamIn = beam.map((h) => ({ tokens: [...h.tokens], logp: h.logp, finished: h.finished }))
    const raw: BeamRow[] = []
    beam.forEach((hyp, hi) => {
      if (hyp.finished) {
        raw.push({
          parentRank: hi + 1,
          parent: [...hyp.tokens],
          parentLogp: hyp.logp,
          token: null,
          prob: null,
          logp: null,
          total: hyp.logp,
          carried: true,
          kept: false,
          rank: null,
        })
      } else {
        for (const [token, prob] of dist(hyp.tokens)) {
          const lp = Math.log(prob)
          raw.push({
            parentRank: hi + 1,
            parent: [...hyp.tokens],
            parentLogp: hyp.logp,
            token,
            prob,
            logp: lp,
            total: hyp.logp + lp,
            carried: false,
            kept: false,
            rank: null,
          })
        }
      }
    })
    const order = raw.map((row, i) => ({ row, i })).sort((a, b) => b.row.total - a.row.total || a.i - b.i)
    const rows = order.map((x) => x.row)
    rows.forEach((row, i) => {
      row.kept = i < B
      row.rank = i < B ? i + 1 : null
    })
    const kept: BeamHyp[] = rows.slice(0, B).map((row) => ({
      tokens: row.token === null ? [...row.parent] : [...row.parent, row.token],
      logp: row.total,
      finished: row.carried || row.token === EOS,
    }))
    steps.push({ index: t, beamIn, rows, kept })
    beam = kept
    if (beam.every((h) => h.finished)) break
  }
  let best: BeamHyp | null = null
  for (const h of beam) {
    if (h.finished && (best === null || h.logp > best.logp)) best = h
  }
  if (best === null) best = beam[0]
  const tokens = best ? [...best.tokens] : []
  const total = best ? best.logp : 0
  return {
    width: B,
    steps,
    tokens,
    total,
    prob: Math.exp(total),
    finished: tokens[tokens.length - 1] === EOS,
  }
}

/* ---------- Сэмплирование: temperature, top-k, top-p, seed ---------- */

export type SampleOption = {
  token: string
  prob: number
  logp: number
  tempered: number // q после температуры (по всем вариантам)
  passK: boolean
  afterK: number // вероятность после top-k (0, если отсечён)
  passP: boolean
  final: number // итоговая вероятность после top-p (0, если отсечён)
  cumulative: number // накопленная итоговая вероятность (0, если отсечён)
}

export type SampleStep = {
  index: number
  prefix: string[]
  options: SampleOption[]
  topK: number // сколько реально осталось после top-k
  kept: string[] // токены после top-k и top-p
  u: number | null // бросок PRNG; null — остался один вариант
  chosen: SampleOption
  chosenIndex: number
  logp: number
  total: number
  finished: boolean
}

export type SampleParams = {
  temperature: number
  topK: number
  topP: number
  seed: number
}

export type SampleRun = {
  params: SampleParams
  steps: SampleStep[]
  tokens: string[]
  total: number
  prob: number
  finished: boolean
  draws: number
}

export function runSample(params: SampleParams): SampleRun {
  const T = clamp(params.temperature, MIN_TEMPERATURE, MAX_TEMPERATURE)
  const K = clamp(Math.round(params.topK), 1, MAX_TOP_K)
  const P = clamp(params.topP, MIN_TOP_P, 1)
  const seed = ((Math.round(params.seed) % (SEED_LIMIT + 1)) + SEED_LIMIT + 1) % (SEED_LIMIT + 1)
  const rng = mulberry32(seed)
  let prefix: string[] = []
  let total = 0
  let draws = 0
  const steps: SampleStep[] = []
  for (let t = 0; t < MAX_TOKENS; t++) {
    const base = dist(prefix)
    const n = base.length
    // 1. Temperature: q_i ∝ p_i^(1/T) = exp(ln p_i / T)
    const tempRaw = base.map(([, p]) => Math.exp(Math.log(p) / T))
    const sumTemp = tempRaw.reduce((a, b) => a + b, 0)
    const q = tempRaw.map((v) => v / sumTemp)
    // 2. Top-k: оставляем k вариантов с наибольшим q (варианты уже отсортированы по убыванию p)
    const kk = Math.min(K, n)
    const sumK = q.slice(0, kk).reduce((a, b) => a + b, 0)
    const afterK = q.map((v, i) => (i < kk ? v / sumK : 0))
    // 3. Top-p (nucleus): минимальный префикс, чья нормированная сумма ≥ P
    let acc = 0
    let keptCount = 0
    for (let i = 0; i < kk; i++) {
      acc += afterK[i]
      keptCount++
      if (acc >= P - 1e-12) break
    }
    const sumP = afterK.slice(0, keptCount).reduce((a, b) => a + b, 0)
    const final = afterK.map((v, i) => (i < keptCount ? v / sumP : 0))
    let running = 0
    const cumulative = final.map((v, i) => {
      if (i >= keptCount) return 0
      running += v
      return running
    })
    // 4. Бросок u ~ U[0,1); если вариант один — он выбирается без броска
    let u: number | null = null
    let chosenIndex = 0
    if (keptCount > 1) {
      u = rng()
      draws++
      chosenIndex = keptCount - 1
      let c = 0
      for (let i = 0; i < keptCount; i++) {
        c += final[i]
        if (u < c) {
          chosenIndex = i
          break
        }
      }
    }
    const options: SampleOption[] = base.map(([token, prob], i) => {
      const tempered = q[i]
      const passK = i < kk
      const ak = afterK[i]
      const passP = i < keptCount
      return {
        token,
        prob,
        logp: Math.log(prob),
        tempered,
        passK,
        afterK: ak,
        passP,
        final: final[i],
        cumulative: cumulative[i],
      }
    })
    const chosen = options[chosenIndex]
    total += chosen.logp
    prefix = [...prefix, chosen.token]
    steps.push({
      index: t,
      prefix: prefix.slice(0, -1),
      options,
      topK: kk,
      kept: options.filter((o) => o.passP).map((o) => o.token),
      u,
      chosen,
      chosenIndex,
      logp: chosen.logp,
      total,
      finished: chosen.token === EOS,
    })
    if (chosen.token === EOS) break
  }
  return {
    params: { temperature: T, topK: K, topP: P, seed },
    steps,
    tokens: prefix,
    total,
    prob: Math.exp(total),
    finished: prefix[prefix.length - 1] === EOS,
    draws,
  }
}

/* ---------- Дерево для визуального обозревателя ---------- */

export type TreeNode = {
  token: string
  prefix: string[]
  prob: number
  children: TreeNode[]
}

export function buildTree(): TreeNode {
  const root: TreeNode = { token: '⟨BOS⟩', prefix: [], prob: 1, children: [] }
  const grow = (node: TreeNode) => {
    if (node.token === EOS) return
    for (const [token, prob] of dist(node.prefix)) {
      const child: TreeNode = { token, prefix: [...node.prefix, token], prob, children: [] }
      node.children.push(child)
      grow(child)
    }
  }
  grow(root)
  return root
}

export function isPrefixOf(prefix: string[], tokens: string[]): boolean {
  if (prefix.length === 0 || prefix.length > tokens.length) return false
  for (let i = 0; i < prefix.length; i++) {
    if (prefix[i] !== tokens[i]) return false
  }
  return true
}

/* ---------- Автономный Python-скрипт с теми же результатами ---------- */

export type PySettings = {
  view: 'greedy' | 'beam' | 'sample'
  beamWidth: number
  temperature: number
  topK: number
  topP: number
  seed: number
  step: number // 1-based
}

const pyNumber = (v: number): string => {
  const r = Number(v.toFixed(6))
  return String(Object.is(r, -0) ? 0 : r)
}

function pyTree(): string {
  return Object.entries(TREE)
    .map(([key, options]) => {
      const words = key === '' ? [] : key.split(' ')
      const k = '(' + words.map((w) => `"${w}"`).join(', ') + (words.length === 1 ? ',' : '') + ')'
      const opts = options.map(([tok, p]) => `("${tok}", ${pyNumber(p)})`).join(', ')
      return `    ${k}: [${opts}],`
    })
    .join('\n')
}

export function buildPython(settings: PySettings): string {
  const { view, beamWidth, temperature, topK, topP, seed, step } = settings
  return `# L10. Декодирование: жадный поиск, beam search и сэмплирование (temperature, top-k, top-p).
# Учебное дерево условных вероятностей: это НЕ обученная языковая модель, а маленький ручной пример.
# Настройки совпадают с текущими настройками страницы #lab/l10/generation.
# Запуск из папки ML Studio: .venv\\Scripts\\python.exe L10-decoding.py
# Нужен только стандартный Python 3 (math, sys).
import math
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EOS = "EOS"
MAX_TOKENS = ${MAX_TOKENS}

# Учебное дерево: префикс (кортеж слов) -> [(следующий токен, p(токен | префикс)), ...].
# Варианты отсортированы по убыванию вероятности. Для префикса, которого нет в TREE,
# единственное продолжение — EOS с вероятностью 1.
TREE = {
${pyTree()}
}

# --- Настройки страницы ---
VIEW = "${view}"            # "greedy" | "beam" | "sample"
BEAM_WIDTH = ${beamWidth}
TEMPERATURE = ${pyNumber(temperature)}
TOP_K = ${topK}
TOP_P = ${pyNumber(topP)}
SEED = ${seed}
STEP = ${step}              # выбранный шаг (1..N) для подробной таблицы


def dist(prefix):
    row = TREE.get(tuple(prefix))
    if row is None:
        return [(EOS, 1.0)]
    return list(row)


def phrase(tokens):
    return " ".join(tokens)


def prefix_str(tokens):
    return " ".join(tokens) if tokens else "⟨BOS⟩"


def f3(v):
    s = f"{float(v):.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-", "−")


# --- Жадный поиск: w_t = argmax_w p(w | w_<t) ---
def run_greedy():
    prefix, total, steps = [], 0.0, []
    for t in range(MAX_TOKENS):
        opts = dist(prefix)
        best_i = 0
        for i in range(1, len(opts)):
            if opts[i][1] > opts[best_i][1]:
                best_i = i
        tok, p = opts[best_i]
        lp = math.log(p)
        total += lp
        steps.append({
            "prefix": list(prefix), "options": opts, "chosen_i": best_i, "chosen": tok,
            "logp": lp, "total": total,
        })
        prefix = prefix + [tok]
        if tok == EOS:
            break
    return {"steps": steps, "tokens": prefix, "total": total, "prob": math.exp(total)}


# --- Beam search: score(w_1..t) = Σ ln p(w_j | w_<j); готовые гипотезы остаются в луче ---
def run_beam(width):
    beam = [{"tokens": [], "logp": 0.0, "finished": False}]
    steps = []
    for t in range(MAX_TOKENS):
        rows = []
        for hi, hyp in enumerate(beam):
            if hyp["finished"]:
                rows.append({
                    "parent_rank": hi + 1, "parent": hyp["tokens"], "parent_logp": hyp["logp"],
                    "token": None, "prob": None, "logp": None, "total": hyp["logp"],
                    "carried": True, "kept": False, "rank": None,
                })
            else:
                for tok, p in dist(hyp["tokens"]):
                    lp = math.log(p)
                    rows.append({
                        "parent_rank": hi + 1, "parent": hyp["tokens"], "parent_logp": hyp["logp"],
                        "token": tok, "prob": p, "logp": lp, "total": hyp["logp"] + lp,
                        "carried": False, "kept": False, "rank": None,
                    })
        # Сортировка устойчивая: при равных оценках порядок как при порождении кандидатов.
        rows = sorted(rows, key=lambda row: -row["total"])
        for i, row in enumerate(rows):
            row["kept"] = i < width
            row["rank"] = i + 1 if i < width else None
        kept = []
        for row in rows[:width]:
            if row["carried"]:
                kept.append({"tokens": list(row["parent"]), "logp": row["total"], "finished": True})
            else:
                kept.append({
                    "tokens": row["parent"] + [row["token"]], "logp": row["total"],
                    "finished": row["token"] == EOS,
                })
        steps.append({"beam_in": beam, "rows": rows, "kept": kept})
        beam = kept
        if all(h["finished"] for h in beam):
            break
    best = None
    for h in beam:
        if h["finished"] and (best is None or h["logp"] > best["logp"]):
            best = h
    if best is None:
        best = beam[0]
    return {"steps": steps, "tokens": list(best["tokens"]), "total": best["logp"], "prob": math.exp(best["logp"])}


# --- PRNG mulberry32: тот же поток u ~ U[0,1), что и на странице ---
def mulberry32(seed):
    state = seed & 0xFFFFFFFF

    def rng():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * state) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rng


# --- Сэмплирование: temperature -> top-k -> top-p -> бросок u ---
def run_sample(temperature, top_k, top_p, seed):
    rng = mulberry32(seed)
    prefix, total, steps = [], 0.0, []
    for t in range(MAX_TOKENS):
        opts = dist(prefix)
        n = len(opts)
        # 1. Temperature: q_i ∝ p_i^(1/T) = exp(ln p_i / T)
        temp_raw = [math.exp(math.log(p) / temperature) for _, p in opts]
        sum_temp = sum(temp_raw)
        q = [v / sum_temp for v in temp_raw]
        # 2. Top-k: оставляем k вариантов с наибольшим q
        kk = min(top_k, n)
        sum_k = sum(q[:kk])
        after_k = [q[i] / sum_k if i < kk else 0.0 for i in range(n)]
        # 3. Top-p (nucleus): минимальный префикс, чья нормированная сумма ≥ top_p
        acc = 0.0
        kept_count = 0
        for i in range(kk):
            acc += after_k[i]
            kept_count += 1
            if acc >= top_p - 1e-12:
                break
        sum_p = sum(after_k[:kept_count])
        final = [after_k[i] / sum_p if i < kept_count else 0.0 for i in range(n)]
        cumulative = []
        running = 0.0
        for i in range(n):
            if i < kept_count:
                running += final[i]
                cumulative.append(running)
            else:
                cumulative.append(0.0)
        # 4. Бросок u ~ U[0,1); если вариант один — он выбирается без броска
        u = None
        chosen_i = 0
        if kept_count > 1:
            u = rng()
            chosen_i = kept_count - 1
            c = 0.0
            for i in range(kept_count):
                c += final[i]
                if u < c:
                    chosen_i = i
                    break
        chosen_tok, chosen_p = opts[chosen_i]
        lp = math.log(chosen_p)
        total += lp
        steps.append({
            "prefix": list(prefix), "options": opts, "q": q, "kk": kk, "after_k": after_k,
            "kept_count": kept_count, "final": final, "cumulative": cumulative,
            "u": u, "chosen_i": chosen_i, "chosen": chosen_tok, "logp": lp, "total": total,
        })
        prefix = prefix + [chosen_tok]
        if chosen_tok == EOS:
            break
    return {"steps": steps, "tokens": prefix, "total": total, "prob": math.exp(total)}


# --- Печать подробностей выбранного шага (те же таблицы, что на странице) ---
def print_greedy(g):
    n = len(g["steps"])
    st = g["steps"][min(max(STEP, 1), n) - 1]
    print(f"\\n=== Жадный поиск · шаг {min(max(STEP, 1), n)} из {n} ===")
    print(f"Префикс: {prefix_str(st['prefix'])}")
    print("  токен        |     p |    ln p |  Σ ln p, если выбрать | статус")
    for i, (tok, p) in enumerate(st["options"]):
        chosen = i == st["chosen_i"]
        lp = math.log(p)
        total_col = f3(st["total"] - st["logp"] + lp)
        status = "выбран (argmax)" if chosen else "альтернатива"
        print(f"  {tok:<12} | {f3(p):>5} | {f3(lp):>7} | {total_col:>21} | {status}")
    print(f"Выбрано: {st['chosen']} · ln p = {f3(st['logp'])} · Σ ln p = {f3(st['total'])}")


def print_beam(b):
    n = len(b["steps"])
    st = b["steps"][min(max(STEP, 1), n) - 1]
    print(f"\\n=== Beam search (B={BEAM_WIDTH}) · шаг {min(max(STEP, 1), n)} из {n} ===")
    print("Луч до шага:")
    for i, h in enumerate(st["beam_in"], 1):
        mark = " · готово" if h["finished"] else ""
        print(f"  {i}) {prefix_str(h['tokens'])} · Σ ln p = {f3(h['logp'])}{mark}")
    print("Кандидаты шага:")
    print("  № | из луча | префикс до шага             | токен        |     p |    ln p |  Σ ln p | статус")
    for j, row in enumerate(st["rows"], 1):
        status = f"в луче · ранг {row['rank']}" if row["kept"] else "отброшен"
        if row["carried"]:
            tok_col, p_col, lp_col = "— (готово)", "—", "—"
        else:
            tok_col, p_col, lp_col = row["token"], f3(row["prob"]), f3(row["logp"])
        print(
            f"  {j:>2} | {row['parent_rank']:>7} | {prefix_str(row['parent']):<27} | {tok_col:<12} | "
            f"{p_col:>5} | {lp_col:>7} | {f3(row['total']):>7} | {status}"
        )
    kept = "; ".join(f"{prefix_str(h['tokens'])} [{f3(h['logp'])}]" for h in st["kept"])
    print(f"Луч после шага (B={BEAM_WIDTH}): {kept}")


def print_sample(s):
    n = len(s["steps"])
    st = s["steps"][min(max(STEP, 1), n) - 1]
    print(
        f"\\n=== Выборка (T={TEMPERATURE:g}, k={TOP_K}, p={TOP_P:g}, seed={SEED}) · "
        f"шаг {min(max(STEP, 1), n)} из {n} ==="
    )
    print(f"Префикс: {prefix_str(st['prefix'])}")
    print("  токен        |     p |  q(T) | после k | после p |     cum | статус")
    kk, kc = st["kk"], st["kept_count"]
    for i, (tok, p) in enumerate(st["options"]):
        if i == st["chosen_i"]:
            status = "выбран"
        elif i >= kk:
            status = "не прошёл top-k"
        elif i >= kc:
            status = "не прошёл top-p"
        else:
            status = "альтернатива"
        after_k = f3(st["after_k"][i]) if i < kk else "—"
        after_p = f3(st["final"][i]) if i < kc else "—"
        cum = f3(st["cumulative"][i]) if i < kc else "—"
        print(
            f"  {tok:<12} | {f3(p):>5} | {f3(st['q'][i]):>5} | {after_k:>7} | {after_p:>7} | "
            f"{cum:>7} | {status}"
        )
    if st["u"] is None:
        print("Бросок не нужен: после фильтров остался один вариант.")
    else:
        print(f"u = {st['u']:.6f} (mulberry32, seed={SEED}) → выбран «{st['chosen']}»")
    kept_k = ", ".join(t for t, _ in st["options"][:kk])
    kept_p_tokens = ", ".join(t for t, _ in st["options"][:kc])
    print(f"После top-k={TOP_K}: {kept_k}")
    print(f"После top-p={TOP_P:g}: {kept_p_tokens}")
    print(f"Выбрано: {st['chosen']} · ln p = {f3(st['logp'])} · Σ ln p = {f3(st['total'])}")


def main():
    g = run_greedy()
    b = run_beam(BEAM_WIDTH)
    s = run_sample(TEMPERATURE, TOP_K, TOP_P, SEED)
    delta = b["total"] - g["total"]
    print("=== Сводка: результаты на учебном дереве ===")
    print(f"Жадный: {phrase(g['tokens'])} | Σ ln p = {f3(g['total'])} | P = {g['prob']:.4f}")
    print(f"Beam (B={BEAM_WIDTH}): {phrase(b['tokens'])} | Σ ln p = {f3(b['total'])} | P = {b['prob']:.4f}")
    print(
        f"Выборка (T={TEMPERATURE:g}, k={TOP_K}, p={TOP_P:g}, seed={SEED}): "
        f"{phrase(s['tokens'])} | Σ ln p = {f3(s['total'])} | P = {s['prob']:.4f}"
    )
    print(f"Beam минус жадный: Δ = {f3(delta)} нат; e^Δ = {math.exp(delta):.3f}")
    if VIEW == "greedy":
        print_greedy(g)
    elif VIEW == "beam":
        print_beam(b)
    else:
        print_sample(s)
    print("\\nГотово. Числа должны совпадать со страницей #lab/l10/generation.")


if __name__ == "__main__":
    main()
`
}
