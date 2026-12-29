import { useEffect, useState } from 'react'
import {
  Activity,
  ArrowLeft,
  BookOpen,
  ChartScatter,
  Code2,
  Download,
  Layers,
  LoaderCircle,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Target,
  Upload,
} from 'lucide-react'
import { api, download, number, percent, type Dataset } from './api'
import { ticks } from './Chart'
import { TermHelp } from './glossary/TermHelp'
import './exploration.css'

const methods = {
  kmeans: {
    title: 'K-Means',
    dataset: 'blobs',
    chapter: 1,
    hint: 'Ромбы — центры кластеров. Попробуйте две луны и два центра: алгоритм делит точки по расстоянию до центра.',
  },
  dbscan: {
    title: 'DBSCAN',
    dataset: 'moons04',
    chapter: 1,
    hint: 'Уменьшите радиус ε: редкие точки станут шумом. Слишком большой радиус соединит две луны в один кластер.',
  },
  isolation: {
    title: 'Аномалии',
    dataset: 'outliers',
    chapter: 0,
    hint: 'Isolation Forest быстрее изолирует нетипичные точки. Чем выше заданная доля аномалий, тем больше срабатываний.',
  },
  balance: {
    title: 'Баланс классов',
    dataset: 'wine_skew',
    chapter: 0,
    hint: 'Сравните полноту редкого класса и F1 macro. Меняем только обучение. Взвешивание меняет штраф за ошибки, а не число строк.',
  },
  selection: {
    title: 'Признаки',
    dataset: 'wine',
    chapter: 5,
    hint: 'Чем выше F, тем сильнее разделены средние классов относительно разброса внутри них. Отбор по одному признаку может пропустить взаимодействия.',
  },
  pca: {
    title: 'PCA',
    dataset: 'digits',
    chapter: 6,
    hint: 'Первые две компоненты показывают направления наибольшего разброса. Сумма их долей дисперсии показывает, сколько вариативности видно на плоскости.',
  },
  tsne: {
    title: 't-SNE',
    dataset: 'digits',
    chapter: 6,
    hint: 'Перплексия задаёт масштаб локального соседства. Сравните соседние точки: расстояния между далёкими группами могут искажаться.',
  },
  umap: {
    title: 'UMAP',
    dataset: 'digits',
    chapter: 6,
    hint: 'Больше соседей — шире контекст каждой точки. Меньше min_dist — плотнее могут располагаться точки на карте.',
  },
}
type Method = keyof typeof methods
type Point = [number, number, string, number]
type Scatter = { points: Point[]; centers: [number, number][]; axes: string[] }
type Balance = {
  label: string
  before: number
  after: number
  test: number
  recall_before: number
  recall_after: number
}
type Feature = { label: string; score: number | null; selected: boolean }
export type Report = { metrics: Record<string, number | null>; used: number; code: string } & (
  | Scatter
  | { rows: Balance[] | Feature[]; train: number; test: number }
)

const palette = [
  '#7654eb',
  '#0aa990',
  '#f7883a',
  '#458af5',
  '#df5089',
  '#a56a3a',
  '#839935',
  '#484d76',
  '#b144c5',
  '#00a9ce',
  '#ccad13',
  '#d64c40',
]
function axis(points: Point[], index: 0 | 1) {
  const values = points.map((p) => p[index])
  const low = Math.min(...values),
    high = Math.max(...values)
  const margin = (high - low || 1) * 0.07
  const min = low - margin,
    max = high + margin
  return {
    ticks: ticks(min, max, 6),
    pos: (n: number) => (100 * (index ? max - n : n - min)) / (max - min) + '%',
  }
}
export function Cloud({ data }: { data: Scatter }) {
  const [focus, setFocus] = useState('')
  const [point, inspect] = useState<Point>()
  if (!data.points.length)
    return (
      <div className="plot-wrap">
        <div className="panel empty">Нет точек для отображения.</div>
      </div>
    )
  const x = axis(data.points, 0),
    y = axis(data.points, 1)
  const counts = new Map<string, number>()
  for (const [, , label] of data.points) counts.set(label, (counts.get(label) ?? 0) + 1)
  const labels = [...counts.keys()].sort((a, b) => a.localeCompare(b, 'ru', { numeric: true }))
  const colors = new Map(
    labels.map((label, i) => [
      label,
      label === 'Шум' || label === 'Обучение'
        ? '#98a1b6'
        : label === 'Аномалия'
          ? '#e65235'
          : (palette[i] ?? `hsl(${(i * 137) % 360} 62% 45%)`),
    ]),
  )
  return (
    <div className="plot-wrap">
      <div className="legend">
        {labels.map((label) => (
          <button
            key={label}
            aria-pressed={focus === label}
            onClick={() => setFocus(focus === label ? '' : label)}
          >
            <i style={{ background: colors.get(label) }} />
            {label} <small>{counts.get(label)}</small>
          </button>
        ))}
      </div>
      <div className="plot">
        <div className="axis-y">{data.axes[1]}</div>
        <div className="axis-x">{data.axes[0]}</div>
        {x.ticks.map((n) => (
          <div className="v-grid" key={n} style={{ left: x.pos(n) }}>
            <span>{number(n)}</span>
          </div>
        ))}
        {y.ticks.map((n) => (
          <div className="h-grid" key={n} style={{ top: y.pos(n) }}>
            <span>{number(n)}</span>
          </div>
        ))}
        <svg
          role="img"
          aria-label={`Диаграмма: ${data.axes.join(', ')}`}
          onMouseLeave={() => inspect(undefined)}
        >
          {data.points.map((p) => (
            <circle
              key={p[3]}
              cx={x.pos(p[0])}
              cy={y.pos(p[1])}
              r={data.points.length > 900 ? 3.2 : 4.5}
              fill={colors.get(p[2])}
              opacity={focus && focus !== p[2] ? 0.09 : 0.83}
              stroke="white"
              strokeWidth=".6"
              onPointerEnter={() => inspect(p)}
            />
          ))}
          {data.centers.map(([a, b], i) => (
            <svg key={i} x={x.pos(a)} y={y.pos(b)} overflow="visible" width="1" height="1">
              <path d="M0 -10 L10 0 0 10 -10 0 Z" fill="#202238" stroke="white" strokeWidth="2.5" />
            </svg>
          ))}
        </svg>
      </div>
      <div className="plot-hint">
        {point
          ? `Строка ${point[3]} · ${point[2]} · (${number(point[0])}; ${number(point[1])})`
          : 'Наведите на точку или выделите группу в легенде'}
      </div>
    </div>
  )
}

export function Findings({ rows }: { rows: Balance[] | Feature[] }) {
  if (!rows.length)
    return (
      <div className="l04-table">
        <p>Нет строк для отображения.</p>
      </div>
    )
  if ('before' in rows[0]) {
    const groups = rows as Balance[]
    const max = Math.max(...groups.map((r) => r.before))
    return (
      <div className="l04-table">
        <h3>Строк в обучающей выборке</h3>
        <small>Фиолетовый — до балансировки, зелёный — после.</small>
        {groups.map((r) => (
          <div className="l04-group" key={r.label}>
            <b>{r.label}</b>
            <div>
              {[r.before, r.after].map((v, i) => (
                <div key={i}>
                  <i style={{ width: `${(v / max) * 100}%` }} />
                  {v}
                </div>
              ))}
            </div>
          </div>
        ))}
        <h3>Полнота на тесте</h3>
        <table>
          <thead>
            <tr>
              <th>Класс</th>
              <th>Строк</th>
              <th>До</th>
              <th>После</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((r) => (
              <tr key={r.label}>
                <td>{r.label}</td>
                <td>{r.test}</td>
                <td>{r.test ? percent(r.recall_before) : '—'}</td>
                <td>{r.test ? percent(r.recall_after) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )
  }
  const features = rows as Feature[]
  const max = features[0].score || 1
  return (
    <div className="l04-table">
      <h3>
        Отобрано {features.filter((r) => r.selected).length} из {features.length}
      </h3>
      <small>F-статистика на обучении. Зелёным отмечены признаки второй модели.</small>
      {features.map((r) => (
        <div key={r.label} className="bar-row">
          <span title={r.label}>
            {r.selected ? '✓ ' : ''}
            {r.label}
          </span>
          <div>
            <i
              style={{
                width: `${Math.min(1, (r.score ?? max) / max) * 100}%`,
                background: r.selected ? '#0aa990' : '#b7aedf',
              }}
            />
          </div>
          <b>{number(r.score)}</b>
        </div>
      ))}
    </div>
  )
}

function Output({
  data,
  method,
  fields,
  total,
}: {
  data: Report
  method: Method
  fields: number
  total: number
}) {
  const [code, show] = useState(false)
  return (
    <>
      <section className="panel chart">
        <div className="tabs">
          <button className={!code ? 'active' : ''} onClick={() => show(false)}>
            <ChartScatter size={17} />
            Результат
          </button>
          <button className={code ? 'active' : ''} onClick={() => show(true)}>
            <Code2 size={17} />
            Python
          </button>
          <button className="link" onClick={() => download(new Blob([data.code]), `L04-${method}.py`)}>
            <Download size={15} />
            Скачать .py
          </button>
        </div>
        {code ? (
          <div className="chart-scroll">
            <pre>{data.code}</pre>
          </div>
        ) : 'points' in data ? (
          <Cloud data={data} />
        ) : (
          <div className="chart-scroll">
            <Findings rows={data.rows} />
          </div>
        )}
      </section>
      <div className="scores">
        {Object.entries(data.metrics).map(([name, value], i) => {
          const Icon = [Layers, Target, Activity][i]
          return (
            <div className="panel score" key={name}>
              <span>
                <Icon />
              </span>
              <div>
                <small>{name}</small>
                <strong>{number(value)}</strong>
              </div>
            </div>
          )
        })}
      </div>
      <small>
        {'points' in data
          ? `${data.used === total ? 'Строк' : 'Случайная выборка'}: ${data.used} из ${total} · Признаков: ${fields}. ` +
            (methods[method].chapter === 6
              ? 'Цвет не участвует в расчёте.'
              : 'На осях — первые два признака, в расчёте — все выбранные.')
          : `Логистическая регрессия · Обучение: ${data.train} · Общий тест: ${data.test} · Без цели исключено: ${total - data.used}. Стандартизация по обучению.`}
      </small>
    </>
  )
}

const STORAGE_PREFIX = 'ml-studio:lab-l04:v1:'

function isProjection(method: Method) {
  return methods[method].chapter === 6
}
function isCompare(method: Method) {
  return method === 'balance' || method === 'selection'
}
function productPairs(count: number) {
  const n = Math.min(6, count)
  return (n * (n - 1)) / 2
}
function isAvailableDataset(ds: Dataset) {
  return ds.available !== false
}
function validTargetColumns(ds: Dataset) {
  return ds.columns.filter((column, i) => {
    if (ds.counts[i] < 2 || ds.counts[i] > 12) return false
    const others = ds.numeric.filter((name) => name !== column).length
    return others >= 2
  })
}
function preferredTarget(ds: Dataset) {
  return ds.id === 'digits' ? 'target' : ds.target
}
function defaultTarget(ds: Dataset, method: Method) {
  if (!isCompare(method) && !isProjection(method)) return ''
  const targets = validTargetColumns(ds)
  if (!targets.length) return ''
  const preferred = preferredTarget(ds)
  if (preferred && targets.includes(preferred)) return preferred
  if (isCompare(method) && !ds.target && targets.length === 1) return targets[0]
  return ''
}
function isUploadedDataset(ds: Dataset) {
  return /^[0-9a-f]{32}\./i.test(ds.id) || ds.id.includes('.')
}
function canUseDatasetWithMethod(ds: Dataset, method: Method) {
  if (!isAvailableDataset(ds) || ds.numeric.length < 2 || ds.rows < 5) return false
  if (isCompare(method)) return validTargetColumns(ds).length > 0
  return true
}
function exerciseHref(method: Method) {
  return (
    '#course/exercises/' +
    (method === 'isolation'
      ? 'outliers'
      : method === 'balance'
        ? 'balance'
        : isProjection(method)
          ? 'pca'
          : method === 'selection'
            ? 'l04'
            : 'moons')
  )
}
function theoryHref(method: Method, generate: boolean) {
  return '#course/3/' + (method === 'selection' && generate ? 4 : methods[method].chapter)
}

function defaults(ds: Dataset, method: Method) {
  const preferred = preferredTarget(ds)
  const target = defaultTarget(ds, method)
  const limit = method === 'balance' && ds.id === 'wine_skew' ? 2 : 128
  const features = ds.numeric
    .filter((c) => c !== preferred && c !== target && !/^(id|passengerid)$/i.test(c))
    .slice(0, limit)
  return {
    dataset: ds.id,
    method,
    features,
    target,
    clusters: ds.id === 'moons04' || ds.id === 'circles' ? 2 : 3,
    eps: ds.id === 'blobs' ? 0.5 : 0.15,
    minimum: 5,
    contamination: 5,
    scale: !['blobs', 'circles', 'moons04', 'moons', 'outliers', 'digits'].includes(ds.id),
    sampling: 'over',
    generate: method === 'selection' && ds.id === 'wine_quality',
    keep: Math.min(3, features.length) || 1,
    perplexity: 30,
    neighbors: 15,
    distance: 0.1,
  }
}
type Config = ReturnType<typeof defaults>

function configProblem(ds: Dataset, method: Method, cfg: Config): string {
  if (cfg.dataset !== ds.id) return 'Настройки относятся к другому набору данных.'
  if (cfg.method !== method) return 'Настройки относятся к другому методу.'
  if (ds.rows < 5) return 'Для расчёта нужно не менее 5 строк.'
  if (!Array.isArray(cfg.features) || cfg.features.length < 2)
    return 'Нужны два числовых признака.'
  if (cfg.features.length > 128) return 'Можно выбрать не более 128 признаков.'
  if (cfg.features.some((f) => typeof f !== 'string')) return 'Некорректный список признаков.'
  if (new Set(cfg.features).size !== cfg.features.length) return 'Признаки не должны повторяться.'
  if (cfg.features.some((f) => !ds.numeric.includes(f)))
    return 'Выбранные признаки должны быть числовыми столбцами этого набора.'
  if (typeof cfg.target !== 'string') return 'Некорректный целевой столбец.'
  const compare = isCompare(method)
  const projection = isProjection(method)
  if (compare) {
    if (!cfg.target)
      return validTargetColumns(ds).length
        ? 'Выберите цель для обучения с учителем.'
        : 'В наборе нет столбца с 2–12 классами для цели обучения с учителем.'
    if (!ds.columns.includes(cfg.target)) return 'Целевой столбец отсутствует в наборе данных.'
    if (cfg.features.includes(cfg.target)) return 'Цель не должна входить в число признаков.'
    if (!validTargetColumns(ds).includes(cfg.target)) return 'Для цели нужен столбец с 2–12 классами.'
  } else if (projection) {
    if (cfg.target) {
      if (!ds.columns.includes(cfg.target)) return 'Столбец для цвета отсутствует в наборе данных.'
      if (cfg.features.includes(cfg.target)) return 'Столбец для цвета не должен входить в признаки.'
      if (!validTargetColumns(ds).includes(cfg.target))
        return 'Для цвета нужен столбец с 2–12 классами.'
    }
  } else if (cfg.target !== '') {
    return 'Для этого метода цель не используется.'
  }
  if (!Number.isInteger(cfg.clusters) || cfg.clusters < 2 || cfg.clusters > 12)
    return 'Число кластеров должно быть целым от 2 до 12.'
  if (!Number.isFinite(cfg.eps) || cfg.eps < 0.01 || cfg.eps > 20)
    return 'Радиус ε должен быть от 0,01 до 20.'
  if (!Number.isInteger(cfg.minimum) || cfg.minimum < 2 || cfg.minimum > 100)
    return 'Минимум точек в радиусе должен быть целым от 2 до 100.'
  if (!Number.isInteger(cfg.contamination) || cfg.contamination < 1 || cfg.contamination > 40)
    return 'Доля аномалий должна быть целой от 1 до 40%.'
  if (!['over', 'under', 'weights'].includes(cfg.sampling)) return 'Неизвестный способ балансировки.'
  if (!Number.isInteger(cfg.keep) || cfg.keep < 1 || cfg.keep > 143)
    return 'Число оставляемых признаков вне допустимого диапазона.'
  if (method === 'selection') {
    const maximum = cfg.features.length + (cfg.generate ? productPairs(cfg.features.length) : 0)
    if (cfg.keep > maximum) return 'Нельзя оставить больше признаков, чем получится после преобразования.'
  }
  if (!Number.isInteger(cfg.perplexity) || cfg.perplexity < 2 || cfg.perplexity > 100)
    return 'Перплексия должна быть целой от 2 до 100.'
  if (!Number.isInteger(cfg.neighbors) || cfg.neighbors < 2 || cfg.neighbors > 100)
    return 'Число соседей должно быть целым от 2 до 100.'
  if (!Number.isFinite(cfg.distance) || cfg.distance < 0 || cfg.distance > 1)
    return 'Минимальная дистанция должна быть от 0 до 1.'
  if (typeof cfg.scale !== 'boolean' || typeof cfg.generate !== 'boolean')
    return 'Некорректные переключатели настроек.'
  return ''
}

function storedConfig(value: unknown, ds: Dataset, method: Method): Config | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const c = value as Record<string, unknown>
  if (c.dataset !== ds.id || c.method !== method) return undefined
  if (!Array.isArray(c.features) || typeof c.target !== 'string') return undefined
  const config: Config = {
    dataset: ds.id,
    method,
    features: [...(c.features as unknown[])] as string[],
    target: c.target,
    clusters: c.clusters as number,
    eps: c.eps as number,
    minimum: c.minimum as number,
    contamination: c.contamination as number,
    scale: c.scale as boolean,
    sampling: c.sampling as string,
    generate: c.generate as boolean,
    keep: c.keep as number,
    perplexity: c.perplexity as number,
    neighbors: c.neighbors as number,
    distance: c.distance as number,
  }
  return configProblem(ds, method, config) ? undefined : config
}
function sameConfig(a: Config, b: Config) {
  return (
    a.dataset === b.dataset &&
    a.method === b.method &&
    a.target === b.target &&
    a.clusters === b.clusters &&
    a.eps === b.eps &&
    a.minimum === b.minimum &&
    a.contamination === b.contamination &&
    a.scale === b.scale &&
    a.sampling === b.sampling &&
    a.generate === b.generate &&
    a.keep === b.keep &&
    a.perplexity === b.perplexity &&
    a.neighbors === b.neighbors &&
    a.distance === b.distance &&
    a.features.length === b.features.length &&
    a.features.every((f, i) => f === b.features[i])
  )
}
function storageKey(method: Method, dataset: string) {
  return `${STORAGE_PREFIX}${method}:${encodeURIComponent(dataset)}`
}
function readStoredConfig(ds: Dataset, method: Method): Config | undefined {
  try {
    const raw = sessionStorage.getItem(storageKey(method, ds.id))
    if (!raw) return undefined
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return undefined
    const record = parsed as Record<string, unknown>
    if (record.version !== 1 || record.method !== method || record.dataset !== ds.id)
      return undefined
    return storedConfig(record.config, ds, method)
  } catch {
    return undefined
  }
}
function writeStoredConfig(ds: Dataset, method: Method, cfg: Config) {
  try {
    sessionStorage.setItem(
      storageKey(method, ds.id),
      JSON.stringify({
        version: 1,
        method,
        dataset: ds.id,
        config: {
          dataset: cfg.dataset,
          method: cfg.method,
          features: [...cfg.features],
          target: cfg.target,
          clusters: cfg.clusters,
          eps: cfg.eps,
          minimum: cfg.minimum,
          contamination: cfg.contamination,
          scale: cfg.scale,
          sampling: cfg.sampling,
          generate: cfg.generate,
          keep: cfg.keep,
          perplexity: cfg.perplexity,
          neighbors: cfg.neighbors,
          distance: cfg.distance,
        },
      }),
    )
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

function UnavailableL04({
  route,
  method,
  title,
  message,
  upload,
  explicitId,
}: {
  route: string
  method: Method
  title: string
  message: string
  upload: () => void
  explicitId?: string
}) {
  const kept = explicitId !== undefined ? '/' + encodeURIComponent(explicitId) : ''
  return (
    <div className="l04">
      <div className="headline">
        <div>
          <a className="link" href="#lab">
            <ArrowLeft size={14} /> Лаборатория
          </a>
          <h1>
            Анализ данных <span className="badge">L04</span>
          </h1>
        </div>
        <div className="row">
          <a className="secondary" href={exerciseHref(method)}>
            Упражнения
          </a>
          <a className="secondary" href={theoryHref(method, false)}>
            <BookOpen />
            Теория
          </a>
        </div>
      </div>
      <div className="l04-methods">
        {(Object.keys(methods) as Method[]).map((m) => (
          <a
            key={m}
            href={m === method ? '#' + route : `#lab/l04/${m}${kept}`}
            aria-current={method === m ? 'page' : undefined}
          >
            {methods[m].title}
          </a>
        ))}
      </div>
      <section className="panel empty l04-missing" role="alert">
        <h2>{title}</h2>
        <p>{message}</p>
        <div className="row l04-missing-actions">
          <button className="primary" onClick={upload}>
            <Upload size={15} />
            Загрузить таблицу
          </button>
          <a className="secondary" href="#datasets">
            К датасетам
          </a>
          {explicitId !== undefined && (
            <a className="secondary" href={`#lab/l04/${method}`}>
              Выбрать пример «{methods[method].title}»
            </a>
          )}
        </div>
      </section>
    </div>
  )
}

function ExplorationLab({
  route,
  ds,
  datasets,
  method,
  explicitId,
  upload,
}: {
  route: string
  ds: Dataset
  datasets: Dataset[]
  method: Method
  explicitId?: string
  upload: () => void
}) {
  const meta = methods[method]
  const compare = isCompare(method)
  const projection = isProjection(method)
  const uploaded = isUploadedDataset(ds)
  const autoRunAllowed = explicitId === undefined && !uploaded
  const [initial] = useState(() => {
    const base = defaults(ds, method)
    const stored = readStoredConfig(ds, method)
    return {
      cfg: stored ?? base,
      changed: stored !== undefined && !sameConfig(stored, base),
    }
  })
  const [cfg, set] = useState(initial.cfg)
  const [restoredChanged, setRestoredChanged] = useState(initial.changed)
  const [radius, setRadius] = useState(String(initial.cfg.eps))
  const invalidRadius = method === 'dbscan' && !(+radius >= 0.01 && +radius <= 20)
  const [result, save] = useState<{ settings: Config; data: Report }>()
  const [busy, working] = useState(false)
  const [error, fail] = useState('')
  const problem = configProblem(ds, method, cfg)
  const available = ds.numeric.filter((c) => c !== cfg.target)
  const count = cfg.features.length
  const combinations = productPairs(count)
  const targets = validTargetColumns(ds)
  const datasetOptions = datasets.filter(
    (d) => isAvailableDataset(d) && d.numeric.length >= 2 && d.rows >= 5,
  )
  function update(change: Partial<Config>) {
    const next = { ...cfg, ...change }
    const n = Math.min(next.features.length, 6)
    next.keep = Math.max(
      1,
      Math.min(next.keep, next.features.length + (next.generate ? (n * (n - 1)) / 2 : 0)),
    )
    set(next)
    fail('')
  }
  async function run(settings: Config) {
    const issue = configProblem(ds, method, settings)
    if (issue) {
      fail(issue)
      return
    }
    working(true)
    fail('')
    try {
      const data = await api<Report>('explore', settings)
      save({ data, settings })
    } catch (e) {
      fail((e as Error).message)
    } finally {
      working(false)
    }
  }
  useEffect(() => {
    if (!autoRunAllowed || initial.changed) return
    if (configProblem(ds, method, cfg)) return
    void run(cfg)
    // Old author demos on default examples may run once on mount.
    // Changed settings, uploaded tables and explicit dataset URLs always wait for the button.
  }, [])
  useEffect(() => {
    writeStoredConfig(ds, method, cfg)
  }, [cfg, ds, method])
  const slider = (
    name: 'clusters' | 'minimum' | 'eps' | 'contamination' | 'keep' | 'perplexity' | 'neighbors' | 'distance',
    title: string,
    min: number,
    max: number,
    step = 1,
  ) => (
    <label className="slider">
      <span className="row spread">
        {title}
        <b>
          {number(cfg[name])}
          {name === 'contamination' ? '%' : ''}
        </b>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={cfg[name]}
        onChange={(e) => {
          if (name === 'eps') setRadius(e.target.value)
          update({ [name]: +e.target.value })
        }}
      />
    </label>
  )
  const dirty = result && !sameConfig(result.settings, cfg)
  const startLead =
    (restoredChanged ? 'Настройки восстановлены. ' : '') +
    `Проверьте признаки${compare ? ' и цель' : ''} и нажмите «Рассчитать».`
  const practiceNote = projection
    ? `В практикум откроется исходная таблица «${ds.name}», а не вычисленная проекция.`
    : `В практикум откроется исходная таблица «${ds.name}»; результаты L04 не переносятся.`
  return (
    <div className="l04">
      <div className="headline">
        <div>
          <a className="link" href="#lab">
            <ArrowLeft size={14} /> Лаборатория
          </a>
          <h1>
            Анализ данных <span className="badge">L04</span>
          </h1>
        </div>
        <div className="row">
          <a className="secondary" href={exerciseHref(method)}>
            Упражнения
          </a>
          <a className="secondary" href={theoryHref(method, cfg.generate)}>
            <BookOpen />
            Теория
          </a>
          <a
            className="secondary"
            href={'#practice/' + encodeURIComponent(ds.id)}
            title={`Откроется исходная таблица «${ds.name}» в практикуме`}
          >
            В практикум
          </a>
        </div>
      </div>
      <p className="l04-practice-note">{practiceNote}</p>
      <div className="l04-methods">
        {(Object.keys(methods) as Method[]).map((m) => {
          const kept = explicitId !== undefined ? '/' + encodeURIComponent(ds.id) : ''
          const compatible = explicitId === undefined || canUseDatasetWithMethod(ds, m)
          return (
            <a
              key={m}
              href={m === method ? '#' + route : `#lab/l04/${m}${kept}`}
              aria-current={method === m ? 'page' : undefined}
              title={
                compatible
                  ? undefined
                  : `Таблица «${ds.name}» останется выбранной; метод «${methods[m].title}» объяснит несовместимость и предложит выбрать пример отдельно.`
              }
            >
              {methods[m].title}
            </a>
          )
        })}
      </div>
      <div className="lab">
        <fieldset disabled={busy} className="panel controls">
          <div className="panel-head">
            <SlidersHorizontal size={18} />
            <h2>Параметры</h2>
            <button
              title="Сбросить параметры"
              className="icon"
              onClick={() => {
                const next = defaults(ds, method)
                set(next)
                setRadius(String(next.eps))
                setRestoredChanged(false)
                fail('')
                if (autoRunAllowed) void run(next)
              }}
            >
              <RotateCcw size={17} />
            </button>
          </div>
          <div className="fields">
            <div>
              <div className="row spread field-title">
                Датасет
                <button className="link" onClick={upload}>
                  <Upload size={14} />
                  Загрузить
                </button>
              </div>
              <select
                aria-label="Датасет"
                value={ds.id}
                onChange={(e) =>
                  (location.hash = `lab/l04/${method}/${encodeURIComponent(e.target.value)}`)
                }
              >
                {datasetOptions.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.rows}
                  </option>
                ))}
              </select>
            </div>
            {(compare || projection) && (
              <label>
                {compare ? 'Цель' : 'Цвет по столбцу'}
                <select
                  value={cfg.target}
                  onChange={(e) => {
                    const target = e.target.value
                    update({ target, features: cfg.features.filter((c) => c !== target) })
                  }}
                >
                  <option value="">{compare ? 'Выбрать класс' : 'Без меток'}</option>
                  {targets.map((c) => (
                    <option key={c}>{c}</option>
                  ))}
                </select>
              </label>
            )}
            <details className="l04-columns">
              <summary>Числовые признаки · {count}</summary>
              <div className="row spread">
                <button className="link" onClick={() => update({ features: available.slice(0, 128) })}>
                  Все (до 128)
                </button>
                <button className="link" onClick={() => update({ features: [] })}>
                  Снять все
                </button>
              </div>
              <div>
                {available.map((c) => {
                  const selected = cfg.features.includes(c)
                  return (
                    <label key={c}>
                      <input
                        type="checkbox"
                        checked={selected}
                        disabled={!selected && count >= 128}
                        onChange={() =>
                          update({
                            features: selected ? cfg.features.filter((f) => f !== c) : [...cfg.features, c],
                          })
                        }
                      />
                      {c}
                    </label>
                  )
                })}
              </div>
            </details>
            {method === 'kmeans' && slider('clusters', 'Число кластеров', 2, 12)}
            {method === 'dbscan' && (
              <>
                {slider('eps', 'Радиус ε', 0.01, Math.max(1, Math.ceil(cfg.eps)), 0.01)}
                <label className="row">
                  ε вручную{' '}
                  <input
                    type="number"
                    aria-label="Радиус вручную"
                    min=".01"
                    max="20"
                    step=".01"
                    value={radius}
                    aria-invalid={invalidRadius}
                    onChange={(e) => {
                      const value = e.target.value
                      setRadius(value)
                      if (+value >= 0.01 && +value <= 20) update({ eps: +value })
                    }}
                  />
                </label>
                {invalidRadius && <small>Введите радиус от 0,01 до 20.</small>}
                {slider('minimum', 'Минимум точек в радиусе', 2, 100)}
              </>
            )}
            {method === 'isolation' && slider('contamination', 'Доля аномалий', 1, 40)}
            {method === 'balance' && (
              <label>
                Способ балансировки
                <select value={cfg.sampling} onChange={(e) => update({ sampling: e.target.value })}>
                  <option value="over">Увеличить редкие классы</option>
                  <option value="under">Сократить частые классы</option>
                  <option value="weights">Взвесить классы</option>
                </select>
              </label>
            )}
            {method === 'selection' && (
              <>
                <label>
                  <input
                    type="checkbox"
                    checked={cfg.generate}
                    onChange={() => update({ generate: !cfg.generate })}
                  />
                  Добавить произведения (+{combinations})
                </label>
                <small>Попарно умножаем первые {Math.min(6, count)} выбранных признаков.</small>
                {slider(
                  'keep',
                  'Оставить признаков',
                  1,
                  Math.max(1, count + (cfg.generate ? combinations : 0)),
                )}
              </>
            )}
            {method === 'tsne' && slider('perplexity', 'Перплексия', 2, 100)}
            {method === 'umap' && (
              <>
                {slider('neighbors', 'Число соседей', 2, 100)}
                {slider('distance', 'Минимальная дистанция', 0, 1, 0.01)}
              </>
            )}
            {!compare && (
              <div className="row spread field-title">
                Стандартизация
                <button
                  role="switch"
                  aria-label="Стандартизация"
                  aria-checked={cfg.scale}
                  onClick={() => update({ scale: !cfg.scale })}
                >
                  <i />
                </button>
              </div>
            )}
            <div className="method-tip">
              <TermHelp id={method === 'balance' ? 'imbalance' : method} label={meta.title} />
              <br />
              {meta.hint}
              {ds.id === 'wine_quality' && <p>Как в L04: is_red = 0 — красное, 1 — белое.</p>}
              {method === 'isolation' && ds.id === 'outliers' && (
                <p>Обучение на 200 обычных точках. В тесте — 40 обычных и 20 выбросов.</p>
              )}
            </div>
            {problem && (
              <small className="l04-problem" role="alert">
                {problem}
              </small>
            )}
            <button
              className="primary train"
              disabled={invalidRadius || Boolean(problem)}
              onClick={() => run(cfg)}
            >
              {busy ? <LoaderCircle className="spin" /> : <Play size={16} fill="currentColor" />}
              {busy ? 'Расчёт…' : 'Рассчитать'}
            </button>
          </div>
        </fieldset>
        <div className="result" aria-busy={busy}>
          {error && (
            <div className="message error" role="alert">
              {error}
            </div>
          )}
          {busy ? (
            <div className="panel empty" role="status">
              Выполняем расчёт… {method === 'umap' && 'Первый запуск UMAP может занять около минуты.'}
            </div>
          ) : result ? (
            <>
              <Output
                data={result.data}
                method={method}
                fields={result.settings.features.length}
                total={ds.rows}
              />
              {dirty && (
                <div className="message">
                  Показан предыдущий результат. Нажмите «Рассчитать» для обновления.
                </div>
              )}
            </>
          ) : !error ? (
            <div className="panel empty l04-start" role="status">
              <p>{startLead}</p>
              {problem && <small>{problem}</small>}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}

export function Exploration({
  route,
  datasets,
  upload,
}: {
  route: string
  datasets: Dataset[]
  upload: () => void
}) {
  const path = route.split('?')[0]
  const parts = path.split('/')
  const key = parts[2]
  const method = Object.hasOwn(methods, key ?? '') ? (key as Method) : 'dbscan'
  const meta = methods[method]
  const rawId = parts[3]
  const explicit = rawId !== undefined
  let explicitId: string | undefined
  let invalidId = false
  if (explicit) {
    try {
      explicitId = decodeURIComponent(rawId)
    } catch {
      invalidId = true
    }
  }
  const suitable = datasets.filter(
    (d) => isAvailableDataset(d) && d.numeric.length >= 2 && d.rows >= 5,
  )
  let ds: Dataset | undefined
  let missing = ''
  let missingTitle = 'Набор данных недоступен'
  if (invalidId) {
    missing = 'Идентификатор набора данных в адресе повреждён.'
  } else if (explicit) {
    const found = datasets.find((d) => d.id === explicitId)
    if (!found)
      missing = `Набор данных «${explicitId}» не найден. Возможно, он ещё не загружен или ссылка устарела.`
    else if (!isAvailableDataset(found))
      missing = `Набор данных «${found.name}» недоступен: файл отмечен как отсутствующий. Загрузите таблицу заново или выберите другой набор.`
    else if (found.numeric.length < 2)
      missing = `Набор данных «${found.name}» не подходит для L04: нужно минимум два числовых столбца.`
    else if (found.rows < 5)
      missing = `Набор данных «${found.name}» не подходит для L04: нужно не менее 5 строк.`
    else ds = found
  } else {
    ds = suitable.find((d) => d.id === meta.dataset)
    if (!ds) {
      missingTitle = 'Нет авторского примера'
      missing = `Авторский пример «${meta.dataset}» для метода «${meta.title}» недоступен. Расчёт на другом наборе автоматически не запускается: выберите набор данных вручную или загрузите таблицу.`
    }
  }
  if (!ds)
    return (
      <UnavailableL04
        route={path}
        method={method}
        title={missingTitle}
        message={missing}
        upload={upload}
        explicitId={explicit ? explicitId : undefined}
      />
    )
  if (!canUseDatasetWithMethod(ds, method)) {
    const message = isCompare(method)
      ? `Для метода «${meta.title}» на таблице «${ds.name}» нет подходящей цели: нужен столбец с 2–12 классами и ещё как минимум два других числовых столбца для признаков. Таблица остаётся выбранной; авторский пример можно открыть отдельной ссылкой.`
      : `Набор данных «${ds.name}» не подходит для метода «${meta.title}». Таблица остаётся выбранной; авторский пример можно открыть отдельной ссылкой.`
    return (
      <UnavailableL04
        route={path}
        method={method}
        title="Набор данных не подходит для метода"
        message={message}
        upload={upload}
        explicitId={explicit ? explicitId : undefined}
      />
    )
  }
  return (
    <ExplorationLab
      key={`${method}:${ds.id}:${path}`}
      route={path}
      ds={ds}
      datasets={datasets}
      method={method}
      explicitId={explicit ? explicitId : undefined}
      upload={upload}
    />
  )
}
