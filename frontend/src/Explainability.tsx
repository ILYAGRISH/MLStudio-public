import { useEffect, useId, useMemo, useRef, useState } from 'react'
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Dices,
  Image as ImageIcon,
  Info,
  LoaderCircle,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Target,
} from 'lucide-react'
import { api } from './api'
import './explainability.css'

/* ───────────────────────── helpers ───────────────────────── */

const errorText = (e: unknown) =>
  e instanceof Error && e.message ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'

const finite = (v: unknown, fallback = 0) =>
  typeof v === 'number' && Number.isFinite(v) ? v : fallback

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

function fmt(n: number | null | undefined, digits = 3): string {
  if (n == null || !Number.isFinite(n)) return '—'
  const abs = Math.abs(n)
  if (abs !== 0 && (abs < 1e-4 || abs >= 1e6)) return n.toExponential(2).replace('.', ',')
  return n.toLocaleString('ru-RU', { maximumFractionDigits: digits })
}

function signed(n: number | null | undefined, digits = 3): string {
  if (n == null || !Number.isFinite(n)) return '—'
  if (n === 0) return '0'
  return (n > 0 ? '+' : '−') + fmt(Math.abs(n), digits)
}

function short(s: string, max: number): string {
  return s.length > max ? s.slice(0, max - 1) + '…' : s
}

/** Russian labels for the ten Diabetes features returned by the server. */
const FEATURE_RU: Record<string, string> = {
  age: 'Возраст',
  sex: 'Пол',
  bmi: 'Индекс массы тела (ИМТ)',
  bp: 'Среднее артериальное давление',
  s1: 'S1 · общий холестерин',
  s2: 'S2 · ЛПНП',
  s3: 'S3 · ЛПВП',
  s4: 'S4 · общий холестерин / ЛПВП',
  s5: 'S5 · логарифм триглицеридов',
  s6: 'S6 · глюкоза крови',
}
const featureLabel = (name: string) => FEATURE_RU[name] ?? name

/** Domain [lo, hi] with padding; expands tiny spans so charts never collapse. */
function padRange(lo: number, hi: number, pad = 0.08, minSpan = 0): [number, number] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1]
  let a = Math.min(lo, hi)
  let b = Math.max(lo, hi)
  if (b - a < minSpan) {
    const mid = (a + b) / 2
    a = mid - minSpan / 2
    b = mid + minSpan / 2
  }
  if (b === a) {
    a -= 0.5
    b += 0.5
  }
  const p = (b - a) * pad
  return [a - p, b + p]
}

/** Human-friendly axis ticks inside [lo, hi]. */
function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return [lo]
  const raw = (hi - lo) / Math.max(1, count - 1)
  const mag = Math.pow(10, Math.floor(Math.log10(raw)))
  const norm = raw / mag
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag
  const start = Math.ceil(lo / step - 1e-9) * step
  const ticks: number[] = []
  for (let v = start; v <= hi + step * 1e-6 && ticks.length < 20; v += step) {
    ticks.push(Number(v.toFixed(10)))
  }
  return ticks
}

/** Diverging colour for p in [0, 1]: blue → light grey → orange. */
function probColor(p: number): string {
  const t = clamp(Number.isFinite(p) ? p : 0.5, 0, 1)
  const a: [number, [number, number, number]] = t <= 0.5 ? [0, [42, 111, 219]] : [0.5, [216, 220, 234]]
  const b: [number, [number, number, number]] = t <= 0.5 ? [0.5, [216, 220, 234]] : [1, [224, 122, 47]]
  const k = (t - a[0]) / (b[0] - a[0])
  const c = a[1].map((v, i) => Math.round(v + (b[1][i] - v) * k))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}

/** Clip the line c0*x + c1*y + b = level to an axis-aligned rectangle. */
function clipLine(
  c0: number,
  c1: number,
  b: number,
  level: number,
  rect: { x0: number; x1: number; y0: number; y1: number },
): [[number, number], [number, number]] | null {
  const eps = 1e-9
  const pts: [number, number][] = []
  if (Math.abs(c1) > eps) {
    for (const x of [rect.x0, rect.x1]) {
      const y = (level - b - c0 * x) / c1
      if (y >= rect.y0 - 1e-9 && y <= rect.y1 + 1e-9) pts.push([x, clamp(y, rect.y0, rect.y1)])
    }
  }
  if (Math.abs(c0) > eps) {
    for (const y of [rect.y0, rect.y1]) {
      const x = (level - b - c1 * y) / c0
      if (x >= rect.x0 - 1e-9 && x <= rect.x1 + 1e-9) pts.push([clamp(x, rect.x0, rect.x1), y])
    }
  }
  const unique: [number, number][] = []
  for (const p of pts) {
    if (!unique.some((q) => Math.abs(q[0] - p[0]) < 1e-6 && Math.abs(q[1] - p[1]) < 1e-6)) unique.push(p)
  }
  if (unique.length < 2) return null
  let a = unique[0]
  let bpt = unique[1]
  let best = -1
  for (let i = 0; i < unique.length; i++) {
    for (let j = i + 1; j < unique.length; j++) {
      const d = (unique[i][0] - unique[j][0]) ** 2 + (unique[i][1] - unique[j][1]) ** 2
      if (d > best) {
        best = d
        a = unique[i]
        bpt = unique[j]
      }
    }
  }
  return [a, bpt]
}

/* ───────────────────────── shared UI ───────────────────────── */

function Spinner() {
  return <LoaderCircle className="xai-spin" size={18} aria-hidden="true" />
}

function Loading({ label }: { label: string }) {
  return (
    <div className="xai-loading" role="status" aria-live="polite">
      <Spinner /> {label}
    </div>
  )
}

function ErrorAlert({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="xai-alert" role="alert">
      <span>{message}</span>
      {onRetry && (
        <button type="button" className="secondary" onClick={onRetry}>
          <RotateCcw size={16} aria-hidden="true" /> Повторить
        </button>
      )}
    </div>
  )
}

type BarTone = 'pos' | 'neg' | 'brand'

function Bar({
  label,
  value,
  maxAbs,
  signedScale,
  tone,
  digits = 4,
}: {
  label: string
  value: number
  maxAbs: number
  signedScale: boolean
  tone?: BarTone
  digits?: number
}) {
  const ratio = maxAbs > 0 ? Math.min(1, Math.abs(value) / maxAbs) : 0
  const width = signedScale ? ratio * 50 : ratio * 100
  const left = signedScale ? (value >= 0 ? 50 : 50 - ratio * 50) : 0
  const cls = tone ?? (signedScale && value < 0 ? 'neg' : 'pos')
  return (
    <div className="xai-bar-row">
      <span className="xai-bar-name" title={label}>
        {label}
      </span>
      <div className="xai-track" aria-hidden="true">
        {signedScale && <span className="xai-zero" />}
        <span className={`xai-fill ${cls}`} style={{ left: `${left}%`, width: `${width}%` }} />
      </div>
      <b className="xai-bar-val">{fmt(value, digits)}</b>
    </div>
  )
}

function CellValue({
  value,
  maxAbs,
  signedScale,
  digits = 4,
}: {
  value: number
  maxAbs: number
  signedScale: boolean
  digits?: number
}) {
  const ratio = maxAbs > 0 ? Math.min(1, Math.abs(value) / maxAbs) : 0
  const width = signedScale ? ratio * 50 : ratio * 100
  const left = signedScale ? (value >= 0 ? 50 : 50 - ratio * 50) : 0
  const cls = signedScale && value < 0 ? 'neg' : 'pos'
  return (
    <div className="xai-cell">
      <span>{fmt(value, digits)}</span>
      <span className="xai-mini" aria-hidden="true">
        {signedScale && <i className="xai-mini-zero" />}
        <i className={`xai-mini-fill ${cls}`} style={{ left: `${left}%`, width: `${width}%` }} />
      </span>
    </div>
  )
}

/* ───────────────────────── tabular page ───────────────────────── */

type FeatureRow = {
  name: string
  coefficient: number
  impurity: number
  permutation: number
  shap: number
}
type TabExample = {
  id: string | number
  values: number[]
  prediction: number
  base: number
  shap: number[]
}
type TabularResponse = {
  features: FeatureRow[]
  score: { linear: number; forest: number }
  examples: TabExample[]
}

const metricDefs = [
  {
    key: 'coefficient',
    short: 'β линейной модели',
    title: 'Коэффициент линейной модели',
    unit: 'единицы прогноза на 1 стандартное отклонение признака',
    digits: 2,
    signed: true,
    note: 'Коэффициент линейной регрессии: на сколько единиц меняется прогноз при росте признака на одно стандартное отклонение, если остальные признаки зафиксированы. Знак показывает направление связи, модуль — её величину при прочих равных.',
  },
  {
    key: 'impurity',
    short: 'Примеси (MDI)',
    title: 'Уменьшение примеси в случайном лесу',
    unit: 'доля от суммы, безразмерная (сумма = 1)',
    digits: 3,
    signed: false,
    note: 'Среднее уменьшение дисперсии в узлах деревьев леса, где используется признак. Доли нормированы на сумму 1; направление связи мера не показывает, а признаки с большим числом порогов могут выглядеть важнее.',
  },
  {
    key: 'permutation',
    short: 'Перестановка (ΔR²)',
    title: 'Перестановочная важность',
    unit: 'ΔR² на отложенной выборке, доли единицы',
    digits: 4,
    signed: true,
    note: 'На сколько падает R² леса, если случайно перемешать значения признака. Величина может быть отрицательной: перемешивание случайно не ухудшило, а иногда даже улучшило качество на проверке.',
  },
  {
    key: 'shap',
    short: '|SHAP|',
    title: 'Средний модуль SHAP',
    unit: 'единицы прогноза — средний |φ| (SHAP)',
    digits: 2,
    signed: false,
    note: 'Средний по отложенной выборке модуль SHAP-вклада признака. Он измеряется в единицах прогнозируемой величины; знак вклада у разных строк бывает разным.',
  },
] as const
type MetricKey = (typeof metricDefs)[number]['key']

const NO_FEATURES: FeatureRow[] = []
const NO_EXAMPLES: TabExample[] = []

function Waterfall({ features, example }: { features: FeatureRow[]; example: TabExample }) {
  const n = Math.min(features.length, Array.isArray(example.shap) ? example.shap.length : 0)
  const base = finite(example.base)
  const prediction = finite(example.prediction)
  const steps: { name: string; from: number; to: number; delta: number }[] = []
  let cum = base
  for (let i = 0; i < n; i++) {
    const delta = finite(example.shap[i])
    steps.push({
      name: featureLabel(features[i]?.name ?? `Признак ${i + 1}`),
      from: cum,
      to: cum + delta,
      delta,
    })
    cum += delta
  }
  const total = cum
  const W = 720
  const left = 206
  const right = 92
  const top = 16
  const rowH = 32
  const axisH = 34
  const plotW = W - left - right
  const rows = steps.length + 2
  const H = top + rows * rowH + axisH
  const plotBottom = top + rows * rowH
  const values = [base, prediction, ...steps.flatMap((s) => [s.from, s.to])]
  const [lo, hi] = padRange(Math.min(...values), Math.max(...values), 0.08)
  const X = (v: number) => left + ((v - lo) / (hi - lo)) * plotW
  const ticks = niceTicks(lo, hi, 5)
  const cy = (r: number) => top + r * rowH + rowH / 2
  const valX = W - 10
  const gap = Math.abs(total - prediction) > 1e-4 * Math.max(1, Math.abs(prediction), Math.abs(total))
  const topStep = [...steps].sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))[0]
  const label =
    `Водопад вкладов SHAP для строки ${String(example.id)}: база ${fmt(base)}, прогноз ${fmt(prediction)}` +
    (topStep ? `, наибольший вклад — ${topStep.name}, ${signed(topStep.delta)}.` : '.')
  return (
    <>
      <div className="xai-scroll" tabIndex={0} role="region" aria-label="Диаграмма водопада SHAP">
        <svg className="xai-svg xai-svg-wide" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={X(t)} x2={X(t)} y1={top} y2={plotBottom} stroke="#e8eaf3" />
              <text x={X(t)} y={plotBottom + 21} textAnchor="middle" fontSize="12" fill="#68728b">
                {fmt(t, 3)}
              </text>
            </g>
          ))}
          {/* base */}
          <text x={left - 10} y={cy(0) + 4} textAnchor="end" fontSize="13" fill="#33394e">
            Базовое значение TreeSHAP
          </text>
          <rect x={X(lo)} y={cy(0) - 8} width={Math.max(1, X(base) - X(lo))} height="16" rx="4" fill="#d9d6f6" />
          <line x1={X(base)} x2={X(base)} y1={cy(0) - 11} y2={cy(0) + 11} stroke="#6847ee" strokeWidth="2.5" />
          <text x={valX} y={cy(0) + 4} textAnchor="end" fontSize="13" fontWeight="600" fill="#272b48">
            {fmt(base, 3)}
          </text>
          {steps.length > 0 && (
            <line
              x1={X(base)}
              x2={X(base)}
              y1={cy(0) + 8}
              y2={cy(1) - 8}
              stroke="#aab0c5"
              strokeDasharray="3 3"
            />
          )}
          {steps.map((s, i) => {
            const r = i + 1
            const x1 = X(Math.min(s.from, s.to))
            const x2 = X(Math.max(s.from, s.to))
            const last = i === steps.length - 1
            return (
              <g key={i}>
                <text x={left - 10} y={cy(r) + 4} textAnchor="end" fontSize="13" fill="#33394e">
                  <title>{s.name}</title>
                  {short(s.name, 25)}
                </text>
                <rect
                  x={x1}
                  y={cy(r) - 8}
                  width={Math.max(2, x2 - x1)}
                  height="16"
                  rx="4"
                  fill={s.delta < 0 ? '#e07a2f' : '#6847ee'}
                />
                {last ? (
                  <line
                    x1={X(s.to)}
                    x2={X(prediction)}
                    y1={cy(r) + 8}
                    y2={cy(r + 1) - 8}
                    stroke="#aab0c5"
                    strokeDasharray="3 3"
                  />
                ) : (
                  <line
                    x1={X(s.to)}
                    x2={X(s.to)}
                    y1={cy(r) + 8}
                    y2={cy(r + 1) - 8}
                    stroke="#aab0c5"
                    strokeDasharray="3 3"
                  />
                )}
                <text
                  x={valX}
                  y={cy(r) + 4}
                  textAnchor="end"
                  fontSize="13"
                  fontWeight="600"
                  fill={s.delta < 0 ? '#b35a18' : '#4c2fc9'}
                >
                  {signed(s.delta, 3)}
                </text>
              </g>
            )
          })}
          {/* prediction */}
          <text x={left - 10} y={cy(rows - 1) + 4} textAnchor="end" fontSize="13" fontWeight="700" fill="#1c2033">
            Прогноз модели
          </text>
          <rect
            x={X(lo)}
            y={cy(rows - 1) - 8}
            width={Math.max(1, X(prediction) - X(lo))}
            height="16"
            rx="4"
            fill="#34305e"
          />
          <circle cx={X(prediction)} cy={cy(rows - 1)} r="4.5" fill="#fff" stroke="#34305e" strokeWidth="2.5" />
          <text x={valX} y={cy(rows - 1) + 4} textAnchor="end" fontSize="13" fontWeight="700" fill="#1c2033">
            {fmt(prediction, 3)}
          </text>
        </svg>
      </div>
      <div className="xai-legend">
        <span className="xai-key">
          <i style={{ background: '#6847ee' }} /> увеличивает прогноз
        </span>
        <span className="xai-key">
          <i style={{ background: '#e07a2f' }} /> уменьшает прогноз
        </span>
        <span className="xai-key">
          <i style={{ background: '#34305e' }} /> итоговый прогноз
        </span>
        <span>Слева — признак, справа — величина вклада.</span>
      </div>
      {gap && (
        <small>
          Сумма базы и вкладов ({fmt(total, 3)}) отличается от прогноза ({fmt(prediction, 3)}) на{' '}
          {signed(prediction - total, 3)}. Возможно округление или неполный набор признаков.
        </small>
      )}
    </>
  )
}

function TabularPage() {
  const [reload, setReload] = useState(0)
  const [state, setState] = useState<{ loading: boolean; error: string; data?: TabularResponse }>({
    loading: true,
    error: '',
  })
  useEffect(() => {
    let cancelled = false
    setState({ loading: true, error: '' })
    api<TabularResponse>('explainability/tabular')
      .then((data) => {
        if (!cancelled) setState({ loading: false, error: '', data })
      })
      .catch((e) => {
        if (!cancelled) setState({ loading: false, error: errorText(e) })
      })
    return () => {
      cancelled = true
    }
  }, [reload])

  const [metric, setMetric] = useState<MetricKey>('shap')
  const [exampleIndex, setExampleIndex] = useState(0)
  const exId = useId()

  const data = state.data
  const features = data?.features ?? NO_FEATURES
  const examples = data?.examples ?? NO_EXAMPLES
  const safeIndex = examples.length ? Math.min(Math.max(exampleIndex, 0), examples.length - 1) : 0
  const example = examples[safeIndex]

  useEffect(() => {
    setExampleIndex((i) => Math.max(0, Math.min(i, examples.length - 1)))
  }, [examples.length])

  const stats = useMemo(() => {
    const out = {} as Record<MetricKey, { maxAbs: number; signed: boolean }>
    for (const m of metricDefs) {
      const values = features.map((f) => finite(f[m.key]))
      out[m.key] = { maxAbs: Math.max(0, ...values.map(Math.abs)), signed: m.signed }
    }
    return out
  }, [features])

  const sorted = useMemo(
    () =>
      [...features].sort((a, b) => {
        const va = finite(a[metric])
        const vb = finite(b[metric])
        return Math.abs(vb) - Math.abs(va) || vb - va || a.name.localeCompare(b.name, 'ru')
      }),
    [features, metric],
  )

  if (state.loading && !data) {
    return (
      <div className="panel xai-panel">
        <Loading label="Загружаем важность признаков и примеры…" />
      </div>
    )
  }
  if (state.error && !data) {
    return (
      <div className="panel xai-panel">
        <ErrorAlert message={state.error} onRetry={() => setReload((r) => r + 1)} />
      </div>
    )
  }
  if (!data || !features.length) {
    return (
      <div className="panel xai-panel">
        <div className="xai-empty">
          <Info size={28} aria-hidden="true" />
          <h3>Нет данных для объяснения</h3>
          <p>Сервер не вернул признаки. Попробуйте обновить страницу позже.</p>
          {state.error && <ErrorAlert message={state.error} onRetry={() => setReload((r) => r + 1)} />}
        </div>
      </div>
    )
  }

  const activeMetric = metricDefs.find((m) => m.key === metric) ?? metricDefs[3]
  const activeStats = stats[metric]

  return (
    <div className="xai-layout">
      <section className="panel xai-panel" aria-label="Модели и пример">
        <h2>
          <SlidersHorizontal size={18} aria-hidden="true" /> Модели и строка
        </h2>
        <div className="xai-scores">
          <div className="xai-score">
            <small>Линейная регрессия · R²</small>
            <b>{fmt(data.score?.linear, 3)}</b>
          </div>
          <div className="xai-score">
            <small>Случайный лес · R²</small>
            <b>{fmt(data.score?.forest, 3)}</b>
          </div>
        </div>
        <p className="xai-sub">
          Обе модели прогнозируют показатель прогрессирования диабета через год по 10 признакам.
          R² вычислено на отложенной выборке из {examples.length} строк: 1 — идеальные прогнозы,
          0 — уровень прогноза средним по выборке.
        </p>

        <div className="xai-field">
          <label htmlFor={exId}>Строка отложенной выборки</label>
          <div className="xai-example-nav">
            <button
              type="button"
              className="xai-iconbtn"
              aria-label="Предыдущая строка"
              disabled={examples.length < 2}
              onClick={() => setExampleIndex((safeIndex - 1 + examples.length) % examples.length)}
            >
              <ChevronLeft size={18} aria-hidden="true" />
            </button>
            <select
              id={exId}
              value={String(safeIndex)}
              disabled={!examples.length}
              onChange={(e) => setExampleIndex(+e.target.value)}
            >
              {examples.map((ex, i) => (
                <option key={i} value={String(i)}>
                  Строка {String(ex.id)}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="xai-iconbtn"
              aria-label="Следующая строка"
              disabled={examples.length < 2}
              onClick={() => setExampleIndex((safeIndex + 1) % examples.length)}
            >
              <ChevronRight size={18} aria-hidden="true" />
            </button>
          </div>
        </div>

        {example ? (
          <>
            <div className="xai-scores">
              <div className="xai-score">
                <small>Базовое значение TreeSHAP</small>
                <b>{fmt(example.base, 3)}</b>
              </div>
              <div className="xai-score">
                <small>Прогноз леса</small>
                <b>{fmt(example.prediction, 3)}</b>
              </div>
            </div>
            <h3 className="xai-subhead">Значения признаков строки</h3>
            <div
              className="xai-values"
              tabIndex={0}
              role="group"
              aria-label={`Значения признаков строки ${String(example.id)}`}
            >
              {(example.values ?? []).map((v, i) => (
                <div className="xai-value-row" key={i}>
                  <span>{featureLabel(features[i]?.name ?? `Признак ${i + 1}`)}</span>
                  <b>{fmt(v, 3)}</b>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="xai-sub">В ответе сервера нет строк для разбора.</p>
        )}
      </section>

      <div className="xai-stack">
        <section className="panel xai-panel" aria-label="Разбор одного прогноза">
          <div className="xai-row xai-between">
            <h2>
              <Target size={18} aria-hidden="true" /> Разбор строки {example ? String(example.id) : ''}
            </h2>
            {example && (
              <span className="xai-tag">
                база {fmt(example.base, 3)} → прогноз {fmt(example.prediction, 3)}
              </span>
            )}
          </div>
          <p className="xai-lead">
            SHAP раскладывает прогноз леса на подписанные вклады: стартуем от базового уровня и по
            очереди прибавляем вклад каждого признака. Положительный вклад (фиолетовый) повышает
            прогноз, отрицательный (оранжевый) — понижает; база и сумма всех вкладов дают прогноз
            модели.
          </p>
          {example ? (
            <Waterfall features={features} example={example} />
          ) : (
            <div className="xai-empty">
              <Info size={26} aria-hidden="true" />
              <h3>Выберите строку</h3>
              <p>В ответе сервера нет строк для локального разбора.</p>
            </div>
          )}
        </section>

        <section className="panel xai-panel" aria-label="Сравнение важности признаков">
          <h2>
            <SlidersHorizontal size={18} aria-hidden="true" /> Важность признаков: четыре взгляда
          </h2>
          <p className="xai-lead">
            Методы измеряют важность в разных единицах, поэтому сравнивать их числа напрямую нельзя:
            у каждой меры своя шкала, и столбцы внутри неё нормированы на максимум. Выберите меру —
            график и порядок строк обновятся, а в таблице останутся все четыре столбца со своими
            единицами.
          </p>
          <div className="xai-chips" role="group" aria-label="Мера важности">
            {metricDefs.map((m) => (
              <button
                key={m.key}
                type="button"
                className="xai-chip"
                aria-pressed={metric === m.key}
                onClick={() => setMetric(m.key)}
              >
                {m.short}
              </button>
            ))}
          </div>
          <div className="xai-note">
            <b>{activeMetric.title}.</b> {activeMetric.note}
          </div>

          <div className="xai-chart">
            <div className="xai-chart-head">
              <h3>{activeMetric.title}</h3>
              <small>сортировка по модулю значения</small>
            </div>
            <p className="xai-unit">
              <b>Единицы измерения:</b> {activeMetric.unit}
            </p>
            <div className="xai-bars">
              {sorted.slice(0, 12).map((f, i) => (
                <Bar
                  key={`${f.name}:${i}`}
                  label={featureLabel(f.name)}
                  value={finite(f[metric])}
                  maxAbs={activeStats.maxAbs}
                  signedScale={activeStats.signed}
                  digits={activeMetric.digits}
                />
              ))}
            </div>
            <div className="xai-legend">
              {activeStats.signed ? (
                <>
                  <span className="xai-key">
                    <i style={{ background: '#6847ee' }} /> положительное значение
                  </span>
                  <span className="xai-key">
                    <i style={{ background: '#e07a2f' }} /> отрицательное значение
                  </span>
                </>
              ) : (
                <span className="xai-key">
                  <i style={{ background: '#6847ee' }} /> чем длиннее столбец, тем больше важность
                </span>
              )}
              <span>
                {activeStats.signed
                  ? 'Столбцы внутри этой меры нормированы на максимальный модуль; числа справа — в её единицах.'
                  : 'Столбцы нормированы на максимум этой меры; числа справа — в её единицах.'}
              </span>
            </div>
          </div>

          <div
            className="xai-table-wrap"
            tabIndex={0}
            role="region"
            aria-label="Таблица важности признаков по четырём мерам с единицами измерения"
          >
            <table className="xai-table">
              <thead>
                <tr>
                  <th scope="col">Признак</th>
                  {metricDefs.map((m) => (
                    <th
                      key={m.key}
                      scope="col"
                      aria-sort={metric === m.key ? 'descending' : 'none'}
                      className={metric === m.key ? 'is-active' : undefined}
                    >
                      <button
                        type="button"
                        className="xai-th-btn"
                        title={`Сортировать по мере «${m.short}»: ${m.unit}`}
                        onClick={() => setMetric(m.key)}
                      >
                        <span className="xai-th-name">
                          {m.short}
                          {metric === m.key ? ' ↓' : ''}
                        </span>
                        <small className="xai-th-unit">{m.unit}</small>
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sorted.map((f, i) => (
                  <tr key={`${f.name}:${i}`}>
                    <th scope="row" title={f.name}>
                      {featureLabel(f.name)}
                    </th>
                    {metricDefs.map((m) => (
                      <td key={m.key} className={metric === m.key ? 'is-active' : undefined}>
                        <CellValue
                          value={finite(f[m.key])}
                          maxAbs={stats[m.key].maxAbs}
                          signedScale={stats[m.key].signed}
                          digits={m.digits}
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            В таблице — все признаки и все четыре меры; столбцы не сравниваются по длине полосок между
            мерами, потому что у каждой свои единицы. Нажмите на заголовок столбца, чтобы сменить меру.
          </small>
        </section>
      </div>
    </div>
  )
}

/* ───────────────────────── LIME / perturbation page ───────────────────────── */

type Sample = { x: number; y: number; p: number; weight: number }
type PerturbationResponse = {
  samples: Sample[]
  point: { x: number; y: number; p: number; local: number }
  coefficients: number[]
  intercept: number
  fidelity: number
}

const LIME_DEFAULTS = { x: 0.3, y: 0.3, width: 0.5, seed: 42 }

function Scatter({ data }: { data: PerturbationResponse }) {
  const samples = (data.samples ?? []).filter((s) =>
    [s?.x, s?.y, s?.p, s?.weight].every((v) => typeof v === 'number' && Number.isFinite(v)),
  )
  const px = finite(data.point?.x)
  const py = finite(data.point?.y)
  const pp = finite(data.point?.p, 0.5)
  const xs = [...samples.map((s) => s.x), px]
  const ys = [...samples.map((s) => s.y), py]
  const [x0, x1] = padRange(Math.min(...xs), Math.max(...xs), 0.08, 0.9)
  const [y0, y1] = padRange(Math.min(...ys), Math.max(...ys), 0.08, 0.9)
  const W = 660
  const H = 480
  const left = 56
  const right = 20
  const top = 22
  const bottom = 48
  const pw = W - left - right
  const ph = H - top - bottom
  const X = (v: number) => left + ((v - x0) / (x1 - x0)) * pw
  const Y = (v: number) => top + ph - ((v - y0) / (y1 - y0)) * ph
  const xt = niceTicks(x0, x1, 5)
  const yt = niceTicks(y0, y1, 5)
  const coefs = (data.coefficients ?? []).map((v) => finite(v))
  const line = clipLine(coefs[0] ?? 0, coefs[1] ?? 0, finite(data.intercept), 0.5, { x0, x1, y0, y1 })
  const ordered = [...samples].sort((a, b) => a.weight - b.weight)
  const label =
    `Диаграмма рассеяния окрестности: ${samples.length} точек, объясняемая точка в (${fmt(px, 2)}; ${fmt(py, 2)}), p модели ${fmt(pp, 3)}. ` +
    'Цвет точек показывает p, размер и прозрачность — вес.' +
    (line ? ' Пунктирная линия — уровень p = 0,5 локальной линейной модели.' : '')
  return (
    <div className="xai-scroll" tabIndex={0} role="region" aria-label="Диаграмма окрестности LIME">
      <svg className="xai-svg xai-svg-wide" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
        <rect x={left} y={top} width={pw} height={ph} rx="10" fill="#fbfcff" stroke="#e8eaf3" />
        {xt.map((t) => (
          <g key={`x${t}`}>
            <line
              x1={X(t)}
              x2={X(t)}
              y1={top}
              y2={top + ph}
              stroke={Math.abs(t) < 1e-9 ? '#c9cfe0' : '#e8eaf3'}
            />
            <text x={X(t)} y={top + ph + 22} textAnchor="middle" fontSize="12" fill="#68728b">
              {fmt(t, 2)}
            </text>
          </g>
        ))}
        {yt.map((t) => (
          <g key={`y${t}`}>
            <line
              x1={left}
              x2={left + pw}
              y1={Y(t)}
              y2={Y(t)}
              stroke={Math.abs(t) < 1e-9 ? '#c9cfe0' : '#e8eaf3'}
            />
            <text x={left - 9} y={Y(t) + 4} textAnchor="end" fontSize="12" fill="#68728b">
              {fmt(t, 2)}
            </text>
          </g>
        ))}
        <text x={left + pw} y={H - 8} textAnchor="end" fontSize="13" fill="#3f4860" fontWeight="600">
          x
        </text>
        <text x={12} y={top - 7} fontSize="13" fill="#3f4860" fontWeight="600">
          y
        </text>
        {line && (
          <line
            x1={X(line[0][0])}
            y1={Y(line[0][1])}
            x2={X(line[1][0])}
            y2={Y(line[1][1])}
            stroke="#1c2033"
            strokeWidth="2.2"
            strokeDasharray="7 5"
          />
        )}
        {ordered.map((s, i) => {
          const w = clamp(s.weight, 0, 1)
          return (
            <circle
              key={i}
              cx={X(s.x)}
              cy={Y(s.y)}
              r={3 + 5 * Math.sqrt(w)}
              fill={probColor(s.p)}
              fillOpacity={0.28 + 0.62 * w}
              stroke="#fff"
              strokeWidth="0.8"
            >
              <title>{`x = ${fmt(s.x, 3)}, y = ${fmt(s.y, 3)} · p = ${fmt(s.p, 3)} · вес = ${fmt(s.weight, 3)}`}</title>
            </circle>
          )
        })}
        <line
          x1={X(px)}
          x2={X(px)}
          y1={Y(py)}
          y2={top + ph}
          stroke="#1c2033"
          strokeOpacity="0.35"
          strokeDasharray="3 4"
        />
        <line
          x1={left}
          x2={X(px)}
          y1={Y(py)}
          y2={Y(py)}
          stroke="#1c2033"
          strokeOpacity="0.35"
          strokeDasharray="3 4"
        />
        <circle cx={X(px)} cy={Y(py)} r="10" fill="#fff" stroke="#1c2033" strokeWidth="3" />
        <circle cx={X(px)} cy={Y(py)} r="4.5" fill={probColor(pp)} stroke="#1c2033" strokeWidth="1" />
      </svg>
    </div>
  )
}

function PerturbationPage() {
  const [x, setX] = useState(LIME_DEFAULTS.x)
  const [y, setY] = useState(LIME_DEFAULTS.y)
  const [width, setWidth] = useState(LIME_DEFAULTS.width)
  const [seed, setSeed] = useState(LIME_DEFAULTS.seed)
  const [state, setState] = useState<{ pending: boolean; error: string; data?: PerturbationResponse }>({
    pending: true,
    error: '',
  })
  const [ran, setRan] = useState<{ x: number; y: number; width: number; seed: number } | null>(null)
  const seq = useRef(0)

  function run(params: { x: number; y: number; width: number; seed: number }) {
    const id = ++seq.current
    const body = {
      x: clamp(finite(params.x), -2, 2),
      y: clamp(finite(params.y), -2, 2),
      width: clamp(finite(params.width), 0.15, 2),
      seed: clamp(Math.trunc(finite(params.seed)), 0, 1_000_000),
    }
    setState({ pending: true, error: '' })
    api<PerturbationResponse>('explainability/perturbation', body)
      .then((data) => {
        if (seq.current === id) {
          setState({ pending: false, error: '', data })
          setRan(body)
        }
      })
      .catch((e) => {
        if (seq.current === id) setState({ pending: false, error: errorText(e) })
      })
  }

  useEffect(() => {
    run(LIME_DEFAULTS)
    return () => {
      seq.current++
    }
  }, [])

  const data = state.data
  const samples = (data?.samples ?? []).filter((s) =>
    [s?.x, s?.y, s?.p, s?.weight].every((v) => typeof v === 'number' && Number.isFinite(v)),
  )
  const topSamples = [...samples].sort((a, b) => b.weight - a.weight).slice(0, 40)
  const intercept = finite(data?.intercept)
  const c0 = finite(data?.coefficients?.[0])
  const c1 = finite(data?.coefficients?.[1])
  const coefMax = Math.max(Math.abs(intercept), Math.abs(c0), Math.abs(c1))
  const hasLine = Math.hypot(c0, c1) > 1e-9
  const point = data?.point
  const pModel = finite(point?.p)
  const pLocal = finite(point?.local)
  const localOut = Number.isFinite(point?.local) && (pLocal < 0 || pLocal > 1)
  const fidelityValue = data?.fidelity
  const hasFidelity = typeof fidelityValue === 'number' && Number.isFinite(fidelityValue)
  const fidelityNegative = hasFidelity && fidelityValue < 0
  const fidelityWeak = hasFidelity && fidelityValue >= 0 && fidelityValue < 0.3
  const dirty =
    !!data &&
    !!ran &&
    (Math.abs(ran.x - x) > 1e-9 ||
      Math.abs(ran.y - y) > 1e-9 ||
      Math.abs(ran.width - width) > 1e-9 ||
      ran.seed !== seed)

  return (
    <div className="xai-layout">
      <section className="panel xai-panel" aria-label="Параметры локального объяснения">
        <h2>
          <SlidersHorizontal size={18} aria-hidden="true" /> Окрестность точки
        </h2>
        <p className="xai-lead">
          Чёрный ящик — случайный лес на синтетическом наборе «луны». Выберите точку в координатах
          (x, y): сервер сгенерирует соседей рядом с ней, получит вероятности леса и обучит взвешенную
          линейную модель.
        </p>
        <form
          className="xai-form"
          onSubmit={(e) => {
            e.preventDefault()
            run({ x, y, width, seed })
          }}
        >
          <fieldset className="xai-fields" disabled={state.pending}>
            <legend className="xai-sr">Параметры LIME</legend>
            <label className="xai-field">
              <span className="xai-field-head">
                Координата x <output>{fmt(x, 2)}</output>
              </span>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.01}
                value={x}
                onChange={(e) => setX(+e.target.value)}
              />
            </label>
            <label className="xai-field">
              <span className="xai-field-head">
                Координата y <output>{fmt(y, 2)}</output>
              </span>
              <input
                type="range"
                min={-2}
                max={2}
                step={0.01}
                value={y}
                onChange={(e) => setY(+e.target.value)}
              />
            </label>
            <label className="xai-field">
              <span className="xai-field-head">
                Ширина окрестности <output>{fmt(width, 2)}</output>
              </span>
              <input
                type="range"
                min={0.15}
                max={2}
                step={0.01}
                value={width}
                onChange={(e) => setWidth(+e.target.value)}
              />
            </label>
            <label className="xai-field">
              <span className="xai-field-head">Seed генератора</span>
              <input
                type="number"
                inputMode="numeric"
                min={0}
                max={1000000}
                step={1}
                value={seed}
                onChange={(e) =>
                  setSeed(clamp(Math.trunc(Number(e.target.value) || 0), 0, 1_000_000))
                }
              />
            </label>
          </fieldset>
          <div className="xai-actions">
            <button type="submit" className="primary" disabled={state.pending}>
              {state.pending ? (
                <>
                  <Spinner /> Считаем…
                </>
              ) : (
                <>
                  <Play size={17} aria-hidden="true" /> Объяснить точку
                </>
              )}
            </button>
            <button
              type="button"
              className="secondary"
              disabled={state.pending}
              onClick={() => {
                const next = seed >= 1_000_000 ? 0 : seed + 1
                setSeed(next)
                run({ x, y, width, seed: next })
              }}
            >
              <Dices size={17} aria-hidden="true" /> Другой seed
            </button>
          </div>
        </form>
        <p className="xai-sub">
          x и y — от −2 до 2, ширина окрестности — от 0,15 до 2, seed — от 0 до 1 000 000.
        </p>
        <div className="xai-method-note">
          <b>Как строится объяснение.</b> Вокруг выбранной точки генерируются соседи; чем ближе сосед к
          центру, тем больше его вес при обучении линейной модели. Затем сравниваем вероятность леса и
          прогноз локальной модели в самой точке.
        </div>
        <div className="xai-caveat">
          <b>Границы метода.</b> Линейная модель верна только в небольшой окрестности выбранной точки. За
          её пределами выводы LIME могут не выполняться; seed и ширина окрестности влияют на результат.
        </div>
      </section>

      <section
        className="panel xai-panel"
        aria-label="Результат локального объяснения"
        aria-busy={state.pending}
      >
        <div className="xai-row xai-between">
          <h2>
            <Target size={18} aria-hidden="true" /> Локальное объяснение
          </h2>
          {data && !dirty && (
            <span className="xai-tag">
              точка ({fmt(ran?.x, 2)}; {fmt(ran?.y, 2)})
            </span>
          )}
          {data && dirty && <span className="xai-tag is-stale">Параметры изменены</span>}
        </div>

        {dirty && !state.pending && (
          <div className="xai-warn" role="status">
            <b>Показан предыдущий расчёт.</b> Вы изменили x, y, ширину окрестности или seed. Нажмите
            «Объяснить точку», чтобы пересчитать локальную модель для новых параметров.
          </div>
        )}
        {state.error && <ErrorAlert message={state.error} onRetry={() => run({ x, y, width, seed })} />}
        {state.pending && !data && <Loading label="Генерируем окрестность и обучаем локальную модель…" />}
        {!state.pending && !data && !state.error && (
          <div className="xai-empty">
            <Info size={28} aria-hidden="true" />
            <h3>Задайте точку и запустите объяснение</h3>
            <p>Выберите координаты, ширину окрестности и seed, затем нажмите «Объяснить точку».</p>
          </div>
        )}

        {data && (
          <>
            <div className="xai-stats">
              <div className="xai-stat">
                <small>Чёрный ящик · p в точке</small>
                <b>{fmt(pModel, 4)}</b>
              </div>
              <div className={`xai-stat${localOut ? ' is-warn' : ''}`}>
                <small>Локальный суррогат · p в точке</small>
                <b>{fmt(pLocal, 4)}</b>
              </div>
              <div className="xai-stat">
                <small>Разница: суррогат − ящик</small>
                <b>{signed(pLocal - pModel, 4)}</b>
              </div>
              <div
                className={`xai-stat${fidelityNegative ? ' is-bad' : fidelityWeak ? ' is-warn' : ''}`}
              >
                <small>Fidelity · R² на независимой проверке</small>
                <b>{fmt(data.fidelity, 4)}</b>
              </div>
            </div>
            <p className="xai-sub">
              Fidelity — это R² локальной линейной модели на отдельной проверочной выборке соседей,
              которая не участвует в обучении суррогата. Величина может быть отрицательной: значит, на
              проверке суррогат ошибается сильнее, чем простое предсказание среднего.
            </p>
            {localOut && (
              <div className="xai-warn" role="status">
                <b>Локальная оценка вне [0, 1]: p = {fmt(pLocal, 4)}.</b> Линейная модель
                экстраполирует за пределы вероятностной шкалы. Для этой точки p чёрного ящика равна{' '}
                {fmt(pModel, 4)}; знак и относительную силу вкладов суррогата использовать можно, но
                само число — не калиброванная вероятность.
              </div>
            )}
            {fidelityNegative && (
              <div className="xai-warn is-bad" role="status">
                <b>Fidelity отрицательная: R² = {fmt(data.fidelity, 4)}.</b> На независимой проверке
                суррогат хуже среднего уровня, поэтому линейное объяснение в этой окрестности
                ненадёжно. Измените ширину окрестности, координаты точки или seed и пересчитайте.
              </div>
            )}
            {fidelityWeak && (
              <div className="xai-warn" role="status">
                <b>Fidelity низкая: R² = {fmt(data.fidelity, 4)}.</b> Локальная модель объясняет
                проверочных соседей заметно хуже, чем обучающих; попробуйте другую ширину окрестности
                или seed.
              </div>
            )}

            <div className="xai-chart">
              <div className="xai-chart-head">
                <h3>Окрестность точки и локальная модель</h3>
                <small>
                  {samples.length} соседей · цвет — p леса, размер и прозрачность — вес
                </small>
              </div>
              <Scatter data={data} />
              <div className="xai-legend">
                <span className="xai-key">
                  <span className="xai-gradient" aria-hidden="true" /> p леса: 0 → 1
                </span>
                <span className="xai-key">
                  <span
                    className="xai-key-dot"
                    aria-hidden="true"
                    style={{ width: 7, height: 7, opacity: 0.45 }}
                  />{' '}
                  малый вес
                </span>
                <span className="xai-key">
                  <span
                    className="xai-key-dot"
                    aria-hidden="true"
                    style={{ width: 13, height: 13 }}
                  />{' '}
                  большой вес
                </span>
                {hasLine && (
                  <span className="xai-key">
                    <span className="xai-key-line" aria-hidden="true" /> локальная модель, уровень p = 0,5
                  </span>
                )}
                <span className="xai-key">
                  <span className="xai-key-ring" aria-hidden="true" /> объясняемая точка
                </span>
              </div>
            </div>

            <div className="xai-chart">
              <div className="xai-chart-head">
                <h3>Коэффициенты локальной линейной модели</h3>
                <small>общая шкала · p ≈ b + w₁·x + w₂·y</small>
              </div>
              <div className="xai-formula">
                p(x, y) ≈ {fmt(intercept, 3)} {c0 >= 0 ? '+' : '−'} {fmt(Math.abs(c0), 3)}·x{' '}
                {c1 >= 0 ? '+' : '−'} {fmt(Math.abs(c1), 3)}·y
              </div>
              <div className="xai-bars">
                <Bar label="b · свободный член" value={intercept} maxAbs={coefMax} signedScale />
                <Bar label="w₁ · при x" value={c0} maxAbs={coefMax} signedScale />
                <Bar label="w₂ · при y" value={c1} maxAbs={coefMax} signedScale />
              </div>
              <small>
                Коэффициенты задают наклон локальной модели: как меняется p при сдвиге x или y на единицу
                при фиксированном втором признаке. Они относятся только к выбранной окрестности.
              </small>
            </div>

            <details className="xai-details">
              <summary>Окрестность: {samples.length} точек · показать таблицу</summary>
              {samples.length ? (
                <>
                  <div
                    className="xai-table-wrap xai-table-samples"
                    tabIndex={0}
                    role="region"
                    aria-label="Таблица сэмплов окрестности"
                  >
                    <table className="xai-table xai-table-compact">
                      <thead>
                        <tr>
                          <th scope="col">x</th>
                          <th scope="col">y</th>
                          <th scope="col">p модели</th>
                          <th scope="col">вес</th>
                        </tr>
                      </thead>
                      <tbody>
                        {topSamples.map((s, i) => (
                          <tr key={i}>
                            <td>{fmt(s.x, 3)}</td>
                            <td>{fmt(s.y, 3)}</td>
                            <td>{fmt(s.p, 3)}</td>
                            <td>{fmt(s.weight, 3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {samples.length > topSamples.length && (
                    <small className="xai-details-note">
                      Показаны {topSamples.length} из {samples.length} точек — с наибольшим весом.
                    </small>
                  )}
                </>
              ) : (
                <small className="xai-details-note">Сервер не вернул сэмплы окрестности.</small>
              )}
            </details>
          </>
        )}
      </section>
    </div>
  )
}

/* ───────────────────────── gradients page ───────────────────────── */

type GradExample = { id: string | number; title: string; url: string }
type GradExamplesResponse = { examples: GradExample[]; ready: boolean; reason: string }
type GradTarget = { id: number; label: string; probability: number }
type GradResponse = {
  original: string
  overlay: string
  targets: GradTarget[]
  target: number
  convergence?: number | null
}

const methodDefs = [
  {
    key: 'saliency',
    label: 'Saliency',
    full: 'Vanilla Gradient',
    note: 'Vanilla Gradient: модуль градиента выхода выбранного класса по пикселям. Показывает, какие пиксели сильнее всего меняют выход; подвержен насыщению, когда градиент близок к нулю.',
  },
  {
    key: 'smoothgrad',
    label: 'SmoothGrad',
    full: 'SmoothGrad',
    note: 'SmoothGrad усредняет карты Vanilla Gradient по копиям изображения с добавленным гауссовым шумом. Число копий задаёт steps (по умолчанию 24): карта устойчивее, но требуется несколько обратных проходов.',
  },
  {
    key: 'ig',
    label: 'Integrated Gradients',
    full: 'Integrated Gradients',
    note: 'Integrated Gradients усредняет градиенты на пути от опорного (чёрного) изображения к исходному. Больше шагов — точнее приближение интеграла и дольше расчёт; по умолчанию 50 шагов.',
  },
  {
    key: 'cam',
    label: 'Grad-CAM',
    full: 'Grad-CAM',
    note: 'Grad-CAM взвешивает карты активаций последнего свёрточного слоя градиентами выбранного класса. Тепловая карта грубая и показывает область, а не отдельные пиксели.',
  },
  {
    key: 'campp',
    label: 'Grad-CAM++',
    full: 'Grad-CAM++',
    note: 'Grad-CAM++ уточняет веса каналов с учётом градиента в каждой точке. Здесь старшие производные приближаются степенями первого градиента. Карта остаётся грубой.',
  },
] as const
type GradMethod = (typeof methodDefs)[number]['key']

const NO_GRAD_EXAMPLES: GradExample[] = []

function probText(p: number): string {
  if (!Number.isFinite(p)) return '—'
  if (p >= 0 && p <= 1) {
    return `${(p * 100).toLocaleString('ru-RU', { maximumFractionDigits: 1 })}%`
  }
  return fmt(p, 4)
}

function CompareImage({
  src,
  alt,
  caption,
  note,
}: {
  src: string
  alt: string
  caption: string
  note?: string
}) {
  const [failed, setFailed] = useState(false)
  useEffect(() => setFailed(false), [src])
  return (
    <figure className="xai-figure">
      <div className="xai-imgbox">
        {src && !failed ? (
          <img src={src} alt={alt} onError={() => setFailed(true)} />
        ) : (
          <span className="xai-imgfallback">
            <ImageIcon size={26} aria-hidden="true" /> Изображение недоступно
          </span>
        )}
      </div>
      <figcaption>
        {caption}
        {note && <small>{note}</small>}
      </figcaption>
    </figure>
  )
}

function ExampleThumb({ url, title }: { url: string; title: string }) {
  const [failed, setFailed] = useState(false)
  useEffect(() => setFailed(false), [url])
  if (!url || failed) return null
  return (
    <figure className="xai-example-preview">
      <img src={url} alt={`Пример: ${title}`} onError={() => setFailed(true)} />
    </figure>
  )
}

function GradientsPage() {
  const [reload, setReload] = useState(0)
  const [exState, setExState] = useState<{
    loading: boolean
    error: string
    data?: GradExamplesResponse
  }>({ loading: true, error: '' })
  const [exampleIndex, setExampleIndex] = useState(0)
  const [method, setMethod] = useState<GradMethod>('saliency')
  const [target, setTarget] = useState<number | null>(null)
  const [steps, setSteps] = useState<Record<'smoothgrad' | 'ig', number>>({ smoothgrad: 24, ig: 50 })
  const [nonce, setNonce] = useState(0)
  const [run, setRun] = useState<{
    pending: boolean
    error: string
    result?: GradResponse & { key: string }
  }>({ pending: false, error: '' })
  const [targets, setTargets] = useState<GradTarget[]>([])
  const seq = useRef(0)

  useEffect(() => {
    let cancelled = false
    setExState({ loading: true, error: '' })
    api<GradExamplesResponse>('explainability/gradients/examples')
      .then((data) => {
        if (!cancelled) setExState({ loading: false, error: '', data })
      })
      .catch((e) => {
        if (!cancelled) setExState({ loading: false, error: errorText(e) })
      })
    return () => {
      cancelled = true
    }
  }, [reload])

  const examples = exState.data?.examples ?? NO_GRAD_EXAMPLES
  const ready = !!exState.data?.ready
  const safeIdx = examples.length ? Math.min(Math.max(exampleIndex, 0), examples.length - 1) : 0
  const example = examples[safeIdx]
  const methodInfo = methodDefs.find((m) => m.key === method) ?? methodDefs[0]
  const stepKey = method === 'smoothgrad' || method === 'ig' ? method : null
  const activeSteps = stepKey ? steps[stepKey] : null
  const requestKey = example
    ? `${safeIdx}|${method}|${target ?? 'auto'}|${activeSteps ?? ''}|${nonce}`
    : ''

  useEffect(() => {
    if (!ready || !example) return
    const id = ++seq.current
    setRun({ pending: true, error: '' })
    const body: Record<string, unknown> = { example: example.id, method }
    if (target !== null) body.target = target
    if (stepKey && activeSteps !== null) body.steps = activeSteps
    api<GradResponse>('explainability/gradients', body)
      .then((res) => {
        if (seq.current !== id) return
        setRun({ pending: false, error: '', result: { ...res, key: requestKey } })
        if (Array.isArray(res.targets) && res.targets.length) setTargets(res.targets)
      })
      .catch((e) => {
        if (seq.current !== id) return
        setRun({ pending: false, error: errorText(e) })
      })
    // requestKey encodes example, method, target, steps and nonce
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestKey, ready])

  const fresh = run.result && run.result.key === requestKey ? run.result : undefined
  const busy = run.pending || (ready && !!example && !fresh && !run.error)
  const shownTargets = targets.length ? targets : fresh?.targets ?? []
  const effectiveTarget = target ?? fresh?.target ?? null
  const effectiveTargetObj = shownTargets.find((t) => t.id === effectiveTarget)
  const exSelectId = useId()
  const targetSelectId = useId()
  const stepsSelectId = useId()

  function pickExample(i: number) {
    setExampleIndex(i)
    setTarget(null)
    setTargets([])
    setRun({ pending: false, error: '' })
  }
  function reloadExamples() {
    setRun({ pending: false, error: '' })
    setTargets([])
    setExampleIndex(0)
    setTarget(null)
    setReload((r) => r + 1)
  }
  function resetAll() {
    setMethod('saliency')
    setTarget(null)
    setSteps({ smoothgrad: 24, ig: 50 })
    setTargets([])
    setRun({ pending: false, error: '' })
    setExampleIndex(0)
    setNonce((n) => n + 1)
  }

  return (
    <div className="xai-layout">
      <section className="panel xai-panel" aria-label="Условия градиентного объяснения">
        <h2>
          <SlidersHorizontal size={18} aria-hidden="true" /> Условия эксперимента
        </h2>
        <p className="xai-lead">
          Модель — предварительно обученная ResNet-18 (веса ImageNet-1K). Для выбранной фотографии
          доступны пять методов объяснения и цель среди топ-5 классов по softmax; по умолчанию
          объясняется самый вероятный класс.
        </p>
        {exState.loading && !exState.data && <Loading label="Загружаем примеры и проверяем модель…" />}
        {exState.error && !exState.data && (
          <ErrorAlert message={exState.error} onRetry={reloadExamples} />
        )}
        {exState.data && !ready && (
          <div className="xai-alert" role="alert">
            <span>
              {exState.data.reason ||
                'Градиентные объяснения сейчас недоступны: модель не готова или отсутствуют веса.'}
            </span>
            <button type="button" className="secondary" onClick={reloadExamples}>
              <RotateCcw size={16} aria-hidden="true" /> Проверить снова
            </button>
          </div>
        )}
        {exState.data && ready && !examples.length && (
          <div className="xai-empty">
            <Info size={26} aria-hidden="true" />
            <h3>Нет примеров для объяснения</h3>
            <p>{exState.data.reason || 'Сервер не вернул ни одного примера изображения.'}</p>
          </div>
        )}

        {exState.data && ready && example && (
          <form
            className="xai-form"
            onSubmit={(e) => {
              e.preventDefault()
              setNonce((n) => n + 1)
            }}
          >
            <div className="xai-field">
              <label htmlFor={exSelectId}>Изображение</label>
              <select
                id={exSelectId}
                value={String(safeIdx)}
                disabled={busy}
                onChange={(e) => pickExample(+e.target.value)}
              >
                {examples.map((ex, i) => (
                  <option key={i} value={String(i)}>
                    {ex.title}
                  </option>
                ))}
              </select>
            </div>
            <ExampleThumb url={example.url} title={example.title} />

            <fieldset className="xai-fields" disabled={busy}>
              <legend className="xai-field-legend">Метод объяснения</legend>
              <div className="xai-methods" role="group" aria-label="Метод объяснения">
                {methodDefs.map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    className="xai-chip"
                    aria-pressed={method === m.key}
                    onClick={() => setMethod(m.key)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </fieldset>
            <div className="xai-method-note">
              <b>{methodInfo.full}.</b> {methodInfo.note}
            </div>

            <fieldset className="xai-fields" disabled={busy}>
              <legend className="xai-field-legend">Цель и точность</legend>
              <div className="xai-field">
                <label htmlFor={targetSelectId}>Целевой класс</label>
                <select
                  id={targetSelectId}
                  value={target === null ? '' : String(target)}
                  disabled={!shownTargets.length}
                  onChange={(e) => setTarget(e.target.value === '' ? null : +e.target.value)}
                >
                  <option value="">Авто · самый вероятный</option>
                  {shownTargets.map((t) => (
                    <option key={String(t.id)} value={String(t.id)}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </div>
              {stepKey && (
                <div className="xai-field">
                  <label htmlFor={stepsSelectId}>
                    {stepKey === 'smoothgrad' ? 'Копий с шумом (steps)' : 'Шагов интегрирования (steps)'}
                  </label>
                  <select
                    id={stepsSelectId}
                    value={String(activeSteps)}
                    onChange={(e) => setSteps((s) => ({ ...s, [stepKey]: +e.target.value }))}
                  >
                    {(stepKey === 'smoothgrad'
                      ? [8, 16, 24, 32, 48, 64]
                      : [8, 16, 32, 50, 64, 100, 150]
                    ).map((n) => (
                      <option key={n} value={String(n)}>
                        {n}
                      </option>
                    ))}
                  </select>
                  <small className="xai-field-hint">
                    {stepKey === 'smoothgrad'
                      ? 'Число зашумлённых копий (5–300): больше копий — устойчивее карта и дольше расчёт. По умолчанию 24.'
                      : 'Число шагов приближения интеграла (5–300): больше шагов — точнее полнота и дольше расчёт. По умолчанию 50.'}
                  </small>
                </div>
              )}
            </fieldset>

            <div className="xai-actions">
              <button type="submit" className="primary" disabled={busy}>
                {busy ? (
                  <>
                    <Spinner /> Считаем…
                  </>
                ) : (
                  <>
                    <Play size={17} aria-hidden="true" /> Объяснить
                  </>
                )}
              </button>
              <button type="button" className="secondary" disabled={busy} onClick={resetAll}>
                <RotateCcw size={17} aria-hidden="true" /> Сброс
              </button>
            </div>
          </form>
        )}
      </section>

      <section className="panel xai-panel" aria-label="Результат градиентного объяснения" aria-busy={busy}>
        <div className="xai-row xai-between">
          <h2>
            <Target size={18} aria-hidden="true" /> Карта важности
          </h2>
          {fresh && <span className="xai-tag">{methodInfo.full}</span>}
        </div>

        {run.error && <ErrorAlert message={run.error} onRetry={() => setNonce((n) => n + 1)} />}
        {busy && !fresh && <Loading label="Строим карту важности для выбранного класса…" />}

        {!run.error && !fresh && !busy && exState.data && !ready && (
          <div className="xai-empty">
            <Info size={28} aria-hidden="true" />
            <h3>Градиентные методы недоступны</h3>
            <p>
              {exState.data.reason ||
                'Сервер сообщил, что модель для объяснений не готова. Проверьте веса и повторите попытку.'}
            </p>
          </div>
        )}
        {!run.error && !fresh && !busy && exState.data && ready && !examples.length && (
          <div className="xai-empty">
            <Info size={28} aria-hidden="true" />
            <h3>Нет примеров</h3>
            <p>Добавьте изображения для объяснения или обновите список.</p>
          </div>
        )}

        {fresh && (
          <>
            <div className="xai-compare">
              <CompareImage
                src={fresh.original}
                alt={`Исходное изображение: ${example?.title ?? 'пример'}`}
                caption="Исходное изображение"
                note={example?.title}
              />
              <CompareImage
                src={fresh.overlay}
                alt={`${methodInfo.full}: карта важности для класса «${effectiveTargetObj?.label ?? `#${fresh.target}`}» поверх исходного изображения`}
                caption={`${methodInfo.full} · наложение на изображение`}
                note={
                  effectiveTargetObj
                    ? `цель: ${effectiveTargetObj.label} · p = ${probText(effectiveTargetObj.probability)}`
                    : `целевой класс #${fresh.target}`
                }
              />
            </div>

            <div className="xai-stats">
              <div className="xai-stat">
                <small>Метод</small>
                <b>{methodInfo.full}</b>
              </div>
              <div className="xai-stat">
                <small>Целевой класс</small>
                <b>{effectiveTargetObj?.label ?? `#${fresh.target}`}</b>
              </div>
              <div className="xai-stat">
                <small>Вероятность цели</small>
                <b>{effectiveTargetObj ? probText(effectiveTargetObj.probability) : '—'}</b>
              </div>
              {fresh.convergence != null && Number.isFinite(fresh.convergence) && (
                <div
                  className={`xai-stat${Math.abs(fresh.convergence) > 0.01 ? ' is-warn' : ''}`}
                >
                  <small>Невязка полноты IG · логиты</small>
                  <b>{fmt(fresh.convergence, 5)}</b>
                </div>
              )}
            </div>
            {fresh.convergence != null && Number.isFinite(fresh.convergence) && (
              <p className="xai-sub">
                Невязка полноты |Σ A − (f(x) − f(x₀))| в единицах логита целевого класса показывает,
                насколько сумма атрибуций Integrated Gradients расходится с изменением выхода модели
                между чёрным опорным и исходным изображением. Чем ближе значение к нулю, тем точнее
                приближение интеграла; если невязка больше 0,01, увеличьте число шагов.
              </p>
            )}

            {shownTargets.length > 0 && (
              <div className="xai-targets-block">
                <div className="xai-chart-head">
                  <h3>Классы модели</h3>
                  <small>нажмите на класс, чтобы выбрать цель</small>
                </div>
                <div className="xai-targets" role="group" aria-label="Целевые классы и вероятности">
                  {shownTargets.map((t) => {
                    const active = effectiveTarget === t.id
                    const prob = finite(t.probability)
                    return (
                      <button
                        key={String(t.id)}
                        type="button"
                        className="xai-target"
                        aria-pressed={active}
                        disabled={busy}
                        title={`Выбрать целью: ${t.label}`}
                        onClick={() => setTarget(t.id)}
                      >
                        <span className="xai-target-name">{t.label}</span>
                        <span className="xai-target-bar" aria-hidden="true">
                          <span style={{ width: `${clamp(prob, 0, 1) * 100}%` }} />
                        </span>
                        <b className="xai-target-val">{probText(prob)}</b>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}
            <p className="xai-sub">
              Сравните исходное изображение и наложение: подсветка показывает, какие области сильнее
              всего связаны с выходом выбранного класса. Это не разметка объектов и не гарантия того, что
              модель использует именно эти признаки.
            </p>
          </>
        )}

        <div className="xai-caveat">
          <b>Как читать карты важности.</b>
          <span>
            Карта показывает связь пикселей с выходом выбранного класса, но не доказывает, что модель
            «рассуждает» как человек. Визуально убедительные карты могут сохраняться при случайных весах
            (Sanity Checks for Saliency Maps, Adebayo et al., 2018), а небольшие возмущения изображения
            меняют объяснение (Interpretation of Neural Networks is Fragile, Ghorbani et al., 2019).
          </span>
          <span>
            Vanilla Gradient подвержен насыщению: признаки с почти нулевым градиентом могут быть важны.
            SmoothGrad усредняет карты по зашумлённым копиям и зависит от числа копий; Integrated
            Gradients зависит от опорного изображения и числа шагов. Grad-CAM и Grad-CAM++ дают
            грубую тепловую карту по последнему свёрточному слою.
          </span>
        </div>
      </section>
    </div>
  )
}

/* ───────────────────────── page shell ───────────────────────── */

const pages = [
  {
    key: '',
    tab: 'Табличные модели',
    badge: 'L14 · Explainability',
    intro:
      'Модель можно объяснять по-разному: коэффициенты линейной модели, важность признаков в дереве, перестановки и SHAP отвечают на разные вопросы. Сравните четыре взгляда на одни и те же признаки и разберите один прогноз по шагам.',
  },
  {
    key: 'perturbation',
    tab: 'LIME · локальный суррогат',
    badge: 'L14 · LIME',
    intro:
      'LIME объясняет один объект: рядом с ним генерируются точки, для них запрашиваются прогнозы «чёрного ящика», а затем взвешенная линейная модель показывает, какие признаки и насколько изменили прогноз в этой окрестности.',
  },
  {
    key: 'gradients',
    tab: 'Градиентные методы',
    badge: 'L14 · Градиентные методы',
    intro:
      'ResNet-18 с весами ImageNet-1K объясняет фотографию по-разному: Saliency, SmoothGrad, Integrated Gradients, Grad-CAM и Grad-CAM++ подсвечивают участки, связанные с выбранным классом. Сравните методы и цели на одном изображении — и помните, что карта важности остаётся гипотезой, а не доказательством.',
  },
] as const

export default function Explainability({ page }: { page: string }) {
  const current = pages.find((p) => p.key === page) ?? pages[0]
  return (
    <section className="xai">
      <div className="xai-head">
        <div>
          <h1>
            Объяснимость моделей <span className="badge">{current.badge}</span>
          </h1>
          <p>{current.intro}</p>
        </div>
        <div className="xai-tabs" role="navigation" aria-label="Разделы лаборатории L14">
          {pages.map((p) => (
            <a
              key={p.key}
              className={p.key === current.key ? 'primary' : 'secondary'}
              aria-current={p.key === current.key ? 'page' : undefined}
              href={'#lab/l14' + (p.key ? '/' + p.key : '')}
            >
              {p.tab}
            </a>
          ))}
          <a className="secondary" href="#course/13/0">
            <BookOpen size={17} aria-hidden="true" /> Лекция L14
          </a>
          <a className="secondary" href="#course/exercises/l14">
            Упражнения L14
          </a>
        </div>
      </div>
      {current.key === 'perturbation' ? (
        <PerturbationPage />
      ) : current.key === 'gradients' ? (
        <GradientsPage />
      ) : (
        <TabularPage />
      )}
    </section>
  )
}
