/* L12: metric learning на учебных 2D-эмбеддингах.
   Точки — готовые векторы (не выход обученной сети). Считаем расстояния L2 / cos,
   triplet loss = max(0, d(A,P) − d(A,N) + margin) и её градиент по A, P, N.
   В нуле d(x,y)=0 берём субградиент нормы 0; для cos при нулевом векторе cos = 0. */

export type Metric = 'l2' | 'cos'
export type Role = 'a' | 'p' | 'n'
export type Pt = { cls: number; x: number; y: number; name: string }
export type Triplet = { a: number; p: number; n: number }
export type ClassMeta = { name: string; short: string; color: string; light: string }
export type RoleMeta = { letter: string; name: string; ru: string; color: string; bg: string }

export const EPS = 1e-12
export const X_LIM = 4.8
export const Y_LIM = 3.4
export const X_MIN = -5
export const X_MAX = 5
export const Y_MIN = -3.6
export const Y_MAX = 3.6
export const DEFAULT_PRESET = 'trap'

export const CLASSES: ClassMeta[] = [
  { name: 'Коты', short: 'кот', color: '#6847ee', light: '#f0edff' },
  { name: 'Псы', short: 'пёс', color: '#0f9b73', light: '#e7f8f2' },
  { name: 'Птицы', short: 'птица', color: '#d97706', light: '#fff6e6' },
]

export const ROLES: Record<Role, RoleMeta> = {
  a: { letter: 'A', name: 'Anchor', ru: 'якорь', color: '#2563eb', bg: '#edf3ff' },
  p: { letter: 'P', name: 'Positive', ru: 'свой', color: '#16a34a', bg: '#eefbf3' },
  n: { letter: 'N', name: 'Negative', ru: 'чужой', color: '#dc2626', bg: '#fff0ee' },
}
export const ROLE_KEYS: Role[] = ['a', 'p', 'n']

export type Preset = {
  id: string
  name: string
  hint: string
  points: Pt[]
  triplet: Triplet
  margin: number
  lr: number
  metric: Metric
}

function mk(rows: [number, number, number][]): Pt[] {
  const count = [0, 0, 0]
  return rows.map(([cls, x, y]) => {
    count[cls] += 1
    return { cls, x, y, name: `${CLASSES[cls].short}-${count[cls]}` }
  })
}

const DOGS: [number, number, number][] = [
  [1, 2.0, 1.7], [1, 2.9, 0.6], [1, 1.2, 2.4], [1, 2.4, 2.9],
]

export const PRESETS: Preset[] = [
  {
    id: 'trap',
    name: 'Ловушка',
    hint: 'Чужая птица ближе к якорю, чем свой кот: loss > 0, есть куда учиться.',
    points: mk([
      [0, -2.5, 0.4], [0, -1.4, 1.6], [0, -0.2, -0.3], [0, -3.1, -1.3],
      ...DOGS,
      [2, -0.8, 0.9], [2, 0.3, -1.8], [2, 1.2, 0.2], [2, -1.8, -2.4],
    ]),
    triplet: { a: 0, p: 2, n: 8 },
    margin: 1,
    lr: 0.08,
    metric: 'l2',
  },
  {
    id: 'zero',
    name: 'Нулевое d',
    hint: 'A и P совпали: d(A,P) = 0. Субградиент в нуле равен 0, поэтому сначала расходятся A и N.',
    points: mk([
      [0, -2.2, 0.4], [0, -1.2, 1.8], [0, -2.2, 0.4], [0, -3.2, -1.0],
      ...DOGS,
      [2, -1.5, 0.7], [2, 0.3, -1.8], [2, 1.2, 0.2], [2, -1.8, -2.4],
    ]),
    triplet: { a: 0, p: 2, n: 8 },
    margin: 1,
    lr: 0.08,
    metric: 'l2',
  },
  {
    id: 'split',
    name: 'Разделено',
    hint: 'Кластеры уже разнесены: зазор больше отступа, loss = 0 и градиент нулевой.',
    points: mk([
      [0, -3.0, 1.9], [0, -3.8, 1.0], [0, -2.2, 1.2], [0, -3.3, 0.7],
      [1, 3.0, 1.8], [1, 3.8, 1.0], [1, 2.3, 1.1], [1, 3.3, 2.6],
      [2, 0.0, -2.0], [2, -1.2, -2.6], [2, 1.0, -1.4], [2, 0.2, -3.1],
    ]),
    triplet: { a: 0, p: 2, n: 8 },
    margin: 1,
    lr: 0.08,
    metric: 'l2',
  },
]

export function getPreset(id: string): Preset {
  return PRESETS.find((p) => p.id === id) ?? PRESETS[0]
}

export const clonePoints = (points: Pt[]): Pt[] => points.map((p) => ({ ...p }))

/* ---------- Форматирование ---------- */

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

/* ---------- Расстояния и градиенты ---------- */

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

/** Косинусная близость; для нулевого вектора по соглашению cos = 0. */
export function cosSim(p: Pt, q: Pt): number {
  const np = Math.hypot(p.x, p.y)
  const nq = Math.hypot(q.x, q.y)
  if (np <= EPS || nq <= EPS) return 0
  return clamp((p.x * q.x + p.y * q.y) / (np * nq), -1, 1)
}

/** d_L2 = ‖p − q‖₂; d_cos = 1 − cos(p, q) ∈ [0, 2]. */
export function dist(p: Pt, q: Pt, metric: Metric): number {
  if (metric === 'l2') return Math.hypot(p.x - q.x, p.y - q.y)
  return 1 - cosSim(p, q)
}

/** (d, ∂d/∂x, ∂d/∂y) для пары x,y; в нуле L2 и при нулевом векторе — нулевой градиент. */
function pairGrad(x: Pt, y: Pt, metric: Metric): [number, number[], number[]] {
  if (metric === 'l2') {
    const dx = x.x - y.x
    const dy = x.y - y.y
    const d = Math.hypot(dx, dy)
    if (d <= EPS) return [d, [0, 0], [0, 0]]
    const gx = [dx / d, dy / d]
    return [d, gx, [-gx[0], -gx[1]]]
  }
  const c = cosSim(x, y)
  const d = 1 - c
  const nx = Math.hypot(x.x, x.y)
  const ny = Math.hypot(y.x, y.y)
  if (nx <= EPS || ny <= EPS) return [d, [0, 0], [0, 0]]
  // d_cos = 1 − (x·y)/(|x||y|): производная по x равна c·x/|x|² − y/(|x||y|).
  const gx = [c * x.x / (nx * nx) - y.x / (nx * ny), c * x.y / (nx * nx) - y.y / (nx * ny)]
  const gy = [c * y.x / (ny * ny) - x.x / (nx * ny), c * y.y / (ny * ny) - x.y / (nx * ny)]
  return [d, gx, gy]
}

export type GradResult = {
  dap: number
  dan: number
  loss: number
  ga: number[]
  gp: number[]
  gn: number[]
}

/** Loss = max(0, d(A,P) − d(A,N) + margin) и её градиент по координатам A, P, N. */
export function tripletGrad(points: Pt[], tri: Triplet, metric: Metric, margin: number): GradResult {
  const a = points[tri.a]
  const p = points[tri.p]
  const n = points[tri.n]
  const [dap, gAap, gPap] = pairGrad(a, p, metric)
  const [dan, gAan, gNan] = pairGrad(a, n, metric)
  const raw = dap - dan + margin
  if (raw <= 0) return { dap, dan, loss: 0, ga: [0, 0], gp: [0, 0], gn: [0, 0] }
  return {
    dap,
    dan,
    loss: raw,
    ga: [gAap[0] - gAan[0], gAap[1] - gAan[1]],
    gp: gPap,
    gn: [-gNan[0], -gNan[1]],
  }
}

/** Один шаг градиентного спуска по A, P, N; остальные точки неподвижны. */
export function applyGradientStep(points: Pt[], tri: Triplet, metric: Metric, margin: number, lr: number): Pt[] {
  const g = tripletGrad(points, tri, metric, margin)
  if (g.loss <= 0 || lr <= 0) return points
  return points.map((q, i) => {
    if (i === tri.a) return { ...q, x: q.x - lr * g.ga[0], y: q.y - lr * g.ga[1] }
    if (i === tri.p) return { ...q, x: q.x - lr * g.gp[0], y: q.y - lr * g.gp[1] }
    if (i === tri.n) return { ...q, x: q.x - lr * g.gn[0], y: q.y - lr * g.gn[1] }
    return q
  })
}

/* ---------- Выбор тройки, mining и соседи ---------- */

export function movePoint(points: Pt[], index: number, x: number, y: number): Pt[] {
  const nx = clamp(x, -X_LIM, X_LIM)
  const ny = clamp(y, -Y_LIM, Y_LIM)
  if (points[index].x === nx && points[index].y === ny) return points
  return points.map((p, i) => (i === index ? { ...p, x: nx, y: ny } : p))
}

function byNeed(points: Pt[], a: number, wantSame: boolean, metric: Metric): number {
  let best = -1
  let bestD = Infinity
  points.forEach((q, i) => {
    if (i === a || (q.cls === points[a].cls) !== wantSame) return
    const d = dist(points[a], q, metric)
    if (d < bestD) {
      bestD = d
      best = i
    }
  })
  return best
}

/** Сменить anchor: старые P/N остаются, если подходят по классу, иначе берём ближайшие подходящие. */
export function anchorTriplet(points: Pt[], tri: Triplet, a: number, metric: Metric = 'l2'): Triplet {
  const cls = points[a].cls
  const p = tri.p !== a && points[tri.p]?.cls === cls ? tri.p : byNeed(points, a, true, metric)
  const n = points[tri.n] && points[tri.n].cls !== cls ? tri.n : byNeed(points, a, false, metric)
  return { a, p, n }
}

/** Hard mining: самый далёкий «свой» (argmax d(A,p)) и самый близкий «чужой» (argmin d(A,n)). */
export function mineHard(points: Pt[], a: number, metric: Metric): { p: number; n: number } {
  const cls = points[a].cls
  let p = -1
  let n = -1
  let far = -1
  let near = Infinity
  points.forEach((q, i) => {
    if (i === a) return
    const d = dist(points[a], q, metric)
    if (q.cls === cls && d > far) {
      far = d
      p = i
    } else if (q.cls !== cls && d < near) {
      near = d
      n = i
    }
  })
  return { p, n }
}

export type Neighbor = { index: number; dist: number; same: boolean }

/** Все соседи anchor, отсортированные по расстоянию (выбранной метрике). */
export function rankNeighbors(points: Pt[], a: number, metric: Metric): Neighbor[] {
  return points
    .map((q, i) => ({ index: i, dist: dist(points[a], q, metric), same: q.cls === points[a].cls }))
    .filter((x) => x.index !== a)
    .sort((x, y) => x.dist - y.dist || x.index - y.index)
}

export function knnHits(neighbors: Neighbor[], k: number): number {
  return neighbors.slice(0, k).filter((x) => x.same).length
}

/* ---------- Автономный Python для текущего снимка ---------- */

const py = (v: number, digits = 8): string => {
  if (!Number.isFinite(v)) return '0.0'
  const r = Number(v.toFixed(digits))
  return Object.is(r, -0) ? '0.0' : String(r)
}

export function buildPython(points: Pt[], tri: Triplet, metric: Metric, margin: number, lr: number): string {
  const coords = points.map((p) => `    (${py(p.x)}, ${py(p.y)}),`).join('\n')
  const labels = points.map((p) => p.cls).join(', ')
  return `# L12 metric learning: current snapshot exported from ML Studio.
# Standalone script, Python standard library only.
# Run: python L12-metric-learning.py
from math import hypot

POINTS = [
${coords}
]
LABELS = [${labels}]  # 0 = cats, 1 = dogs, 2 = birds
METRIC = "${metric}"  # "l2" or "cos"
A, P, N = ${tri.a}, ${tri.p}, ${tri.n}
MARGIN = ${py(margin, 4)}
LR = ${py(lr, 4)}
EPS = 1e-12


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def cos_sim(x, y):
    nx, ny = hypot(x[0], x[1]), hypot(y[0], y[1])
    if nx <= EPS or ny <= EPS:
        return 0.0  # zero vector: use cos = 0 by convention
    return max(-1.0, min(1.0, dot(x, y) / (nx * ny)))


def pair_dist_grad(x, y, metric):
    """Return (distance, d distance / dx, d distance / dy)."""
    if metric == "l2":
        dx, dy = x[0] - y[0], x[1] - y[1]
        d = hypot(dx, dy)
        if d <= EPS:
            return d, (0.0, 0.0), (0.0, 0.0)  # subgradient of ||x - y|| at zero
        gx = (dx / d, dy / d)
        return d, gx, (-gx[0], -gx[1])
    c = cos_sim(x, y)
    d = 1.0 - c
    nx, ny = hypot(x[0], x[1]), hypot(y[0], y[1])
    if nx <= EPS or ny <= EPS:
        return d, (0.0, 0.0), (0.0, 0.0)
    gx = (c * x[0] / (nx * nx) - y[0] / (nx * ny),
          c * x[1] / (nx * nx) - y[1] / (nx * ny))
    gy = (c * y[0] / (ny * ny) - x[0] / (nx * ny),
          c * y[1] / (ny * ny) - x[1] / (nx * ny))
    return d, gx, gy


def triplet_grad(points, metric, margin):
    a, p, n = points[A], points[P], points[N]
    dap, g_ap_a, g_ap_p = pair_dist_grad(a, p, metric)
    dan, g_an_a, g_an_n = pair_dist_grad(a, n, metric)
    raw = dap - dan + margin
    if raw <= 0.0:
        z = (0.0, 0.0)
        return dap, dan, 0.0, z, z, z  # max(0, .) is inactive
    ga = (g_ap_a[0] - g_an_a[0], g_ap_a[1] - g_an_a[1])
    gp = g_ap_p
    gn = (-g_an_n[0], -g_an_n[1])
    return dap, dan, raw, ga, gp, gn


def loss_at(points):
    dap = pair_dist_grad(points[A], points[P], METRIC)[0]
    dan = pair_dist_grad(points[A], points[N], METRIC)[0]
    return max(0.0, dap - dan + MARGIN)


def show(v):
    return f"({v[0]:.6f}, {v[1]:.6f})"


dap, dan, loss, ga, gp, gn = triplet_grad(POINTS, METRIC, MARGIN)
print(f"metric={METRIC}  margin={MARGIN}  lr={LR}")
for role, i in (("A", A), ("P", P), ("N", N)):
    print(f"{role} #{i}  class={LABELS[i]}  point={show(POINTS[i])}")
print(f"cos(A,P) = {cos_sim(POINTS[A], POINTS[P]):.6f}")
print(f"cos(A,N) = {cos_sim(POINTS[A], POINTS[N]):.6f}")
print(f"L2(A,P)  = {pair_dist_grad(POINTS[A], POINTS[P], 'l2')[0]:.6f}")
print(f"L2(A,N)  = {pair_dist_grad(POINTS[A], POINTS[N], 'l2')[0]:.6f}")
print(f"d(A,P)   = {dap:.6f}")
print(f"d(A,N)   = {dan:.6f}")
print(f"loss     = max(0, {dap:.6f} - {dan:.6f} + {MARGIN}) = {loss:.6f}")
print(f"grad A   = {show(ga)}")
print(f"grad P   = {show(gp)}")
print(f"grad N   = {show(gn)}")

zero_vector = METRIC == "cos" and any(hypot(POINTS[i][0], POINTS[i][1]) <= EPS for i in (A, P, N))
if loss <= 1e-6:
    print("grad check = skipped: loss is zero (inactive triplet, gradient is 0)")
elif zero_vector:
    print("grad check = skipped: zero vector under cos (cos=0 and gradient=0 by convention)")
else:
    h = 1e-6
    worst = 0.0
    for idx, analytic in ((A, ga), (P, gp), (N, gn)):
        for axis in (0, 1):
            plus = [list(q) for q in POINTS]
            minus = [list(q) for q in POINTS]
            plus[idx][axis] += h
            minus[idx][axis] -= h
            numeric = (loss_at(plus) - loss_at(minus)) / (2.0 * h)
            worst = max(worst, abs(numeric - analytic[axis]))
    print(f"grad check = max |analytic - numeric| = {worst:.2e}")

nxt = [list(q) for q in POINTS]
for idx, g in ((A, ga), (P, gp), (N, gn)):
    nxt[idx][0] -= LR * g[0]
    nxt[idx][1] -= LR * g[1]
print(f"after 1 step: A={show(nxt[A])} P={show(nxt[P])} N={show(nxt[N])}")
print(f"loss after 1 step = {loss_at(nxt):.6f}")
`
}
