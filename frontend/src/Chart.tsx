import { useEffect, useRef, useState } from 'react'
import {
  ChartScatter,
  Code2,
  Download,
  Grid3X3,
  Maximize2,
  Minimize2,
  MousePointerClick,
  X,
  GitFork,
  TrendingDown,
  Pause,
  Play,
  StepForward,
  RotateCcw,
} from 'lucide-react'
import {
  api,
  className,
  download,
  feature,
  number,
  percent,
  type Config,
  type Result,
  type Pair,
  type Classification,
  type Regression,
} from './api'

const colors = ['#7853ec', '#0eb496', '#ff8c40', '#478bfe', '#de568e', '#ab733a', '#7f9630', '#484d76']
const fills = ['#e8e0ff', '#d5f5ed', '#ffe8d5', '#dceaff', '#ffe3ed', '#f2e6db', '#eff1db', '#e3e5f3']

export function ticks(a: number, b: number, count: number) {
  const step = (b - a) / count
  const power = 10 ** Math.floor(Math.log10(step))
  const size = ([1, 2, 2.5, 5, 10].find((s) => s * power >= step) ?? 10) * power
  return Array.from({ length: count + 1 }, (_, i) =>
    Number(((Math.ceil(a / size) + i) * size).toPrecision(6)),
  ).filter((n) => n <= b)
}
type ChartProps<T = Result> = {
  data: T
  config: Config
  runId?: string
  modelId?: string
}
type Probe = { point: Pair; label: string; neighbors: Pair[]; path?: string[] }

function Plot({ data, config, runId, modelId }: ChartProps<Classification>) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [probe, setProbe] = useState<Probe>()
  const [error, setError] = useState('')
  const latest = useRef(0)
  const [[x0, y0], [x1, y1]] = data.bounds
  const px = (n: number) => (100 * (n - x0)) / (x1 - x0) + '%'
  const py = (n: number) => (100 * (y1 - n)) / (y1 - y0) + '%'
  const label = (s: string) => className(config.dataset, s)
  useEffect(() => {
    const c = canvas.current!
    c.width = data.width
    c.height = data.grid.length / data.width
    const ctx = c.getContext('2d')!
    const img = ctx.createImageData(c.width, c.height)
    const rgb = fills.map((c) => [
      parseInt(c.slice(1, 3), 16),
      parseInt(c.slice(3, 5), 16),
      parseInt(c.slice(5), 16),
      255,
    ])
    for (let i = 0; i < data.grid.length; i++) img.data.set(rgb[+data.grid[i]], 4 * i)
    ctx.putImageData(img, 0, 0)
  }, [data])
  async function inspect(e: React.MouseEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect()
    const point: Pair = [
      x0 + ((x1 - x0) * (e.clientX - box.left)) / box.width,
      y1 - ((y1 - y0) * (e.clientY - box.top)) / box.height,
    ]
    const id = ++latest.current
    if (data.nodes.length) {
      const path: string[] = []
      let node = data.nodes[0]
      while (node.left !== -1) {
        const left = Math.fround(point[node.axis]) <= node.cut
        path.push(`${node.axis === 0 ? 'X' : 'Y'} ${left ? '≤' : '>'} ${number(node.cut)}`)
        node = data.nodes[left ? node.left : node.right]
      }
      setProbe({ point, neighbors: [], path, label: data.labels[node.winner] })
      return
    }
    try {
      const params = new URLSearchParams()
      if (runId) params.set('run_id', runId)
      else if (modelId) params.set('model_id', modelId)
      const endpoint = params.toString() ? `query?${params.toString()}` : 'query'
      const result = await api<Probe>(endpoint, { point, config })
      if (id === latest.current) {
        setError('')
        setProbe({ ...result, point })
      }
    } catch (e) {
      setError((e as Error).message)
    }
  }
  return (
    <div className="plot-wrap">
      <div className="legend">
        {data.labels.map((s, i) => (
          <span key={s}>
            <i style={{ background: colors[i] }} />
            {label(s)}
          </span>
        ))}
      </div>
      <div className="plot">
        <canvas ref={canvas} />
        <div className="axis-y">{feature(config.dataset, config.y)}</div>
        <div className="axis-x">{feature(config.dataset, config.x)}</div>
        {ticks(x0, x1, 8).map((n) => (
          <div className="v-grid" key={n} style={{ left: px(n) }}>
            <span>{n}</span>
          </div>
        ))}
        {ticks(y0, y1, 7).map((n) => (
          <div className="h-grid" key={n} style={{ top: py(n) }}>
            <span>{n}</span>
          </div>
        ))}
        <svg
          width="100%"
          height="100%"
          onClick={inspect}
          role="img"
          aria-label="Области предсказания и реальные классы образцов"
        >
          {probe?.neighbors.map(([x, y], i) => (
            <line
              key={i}
              x1={px(probe.point[0])}
              y1={py(probe.point[1])}
              x2={px(x)}
              y2={py(y)}
              stroke="#37384c"
              strokeDasharray="4 3"
            />
          ))}
          {data.points.map(([x, y, c], i) => (
            <circle
              key={i}
              cx={px(x)}
              cy={py(y)}
              r={data.points.length > 500 ? 3.5 : 5.35}
              fill={colors[c]}
              strokeWidth="1.45"
              stroke="white"
            >
              <title>{`${label(data.labels[c])} · X: ${x}, Y: ${y}`}</title>
            </circle>
          ))}
          {probe?.neighbors.map(([x, y], i) => (
            <circle
              key={'n' + i}
              cx={px(x)}
              cy={py(y)}
              r="7"
              fill="none"
              stroke="#35384c"
              strokeWidth="1.6"
            />
          ))}
          {probe && (
            <circle
              cx={px(probe.point[0])}
              cy={py(probe.point[1])}
              r="7"
              fill="#242339"
              strokeWidth="2.4"
              stroke="white"
            />
          )}
        </svg>
      </div>
      <div className="plot-hint">
        <MousePointerClick size={17} />
        {error ||
          (probe ? (
            <>
              {probe.path && <span>{probe.path.join(' → ') || 'Нет разбиений'} → </span>}
              Прогноз: <strong>{label(probe.label)}</strong>
              {!probe.path && ` · X: ${probe.point[0].toFixed(2)}, Y: ${probe.point[1].toFixed(2)}`}
              <button className="icon" title="Убрать точку" onClick={() => setProbe(undefined)}>
                <X size={15} />
              </button>
            </>
          ) : (
            <>
              Нажмите на график, чтобы увидеть прогноз и{' '}
              {data.nodes.length ? 'путь по дереву' : 'ближайших соседей'}
            </>
          ))}
      </div>
    </div>
  )
}

function Tree({ data, config }: ChartProps<Classification>) {
  function branch(index: number, depth: number, sign = '') {
    const n = data.nodes[index]
    const name = className(config.dataset, data.labels[n.winner])
    if (n.left === -1)
      return (
        <div className="tree-leaf">
          <span>{sign}</span> <b style={{ color: colors[n.winner] }}>{name}</b> · строк: {n.count}
        </div>
      )
    const col = feature(config.dataset, n.axis === 0 ? config.x : config.y)
    return (
      <details open={depth < 2}>
        <summary>
          <span>{sign}</span> {col} ≤ {number(n.cut)}? <small> · строк: {n.count}</small>
        </summary>
        {branch(n.left, depth + 1, 'Да →')}
        {branch(n.right, depth + 1, 'Нет →')}
      </details>
    )
  }
  return (
    <div className="chart-scroll tree-panel">
      <h3>Правила классификации</h3>
      <p>
        Accuracy на обучении: <b>{percent(data.scores.train_accuracy)}</b> · на тесте:{' '}
        <b>{percent(data.scores.accuracy)}</b>
      </p>
      <p>В каждом узле указано число обучающих примеров. Нажмите на условие, чтобы раскрыть его ветви.</p>
      <div className="tree-root">{branch(0, 0)}</div>
    </div>
  )
}

function LinePlot({ data, config, mode }: { mode: string } & ChartProps<Regression>) {
  const end = data.history.length - 1
  const [step, setStep] = useState(end)
  const [playing, play] = useState(false)
  const [probe, setProbe] = useState<number>()
  useEffect(() => {
    if (!playing) return
    if (step >= end) {
      play(false)
      return
    }
    const timer = setTimeout(() => setStep(step + 1), Math.max(80, Math.min(450, 5000 / end)))
    return () => clearTimeout(timer)
  }, [step, end, playing])
  const [slope, bias, loss] = data.history[step] ?? [data.slope, data.bias, 0]
  const curve = mode === 'loss'
  const residuals = mode === 'residuals'
  const rows = curve
    ? data.history.map((r, i) => [i, r[2], 0])
    : residuals
      ? data.points.filter((p) => p[2] === 1).map(([x, y]) => [x, y - slope * x - bias, 1])
      : data.points
  function extent(ns: number[]): Pair {
    const lo = Math.min(...ns),
      hi = Math.max(...ns)
    const pad = (hi - lo) * 0.09 || 1
    return [lo - pad, hi + pad]
  }
  const [x0, x1] = extent(rows.map((p) => p[0]))
  const ys = rows.map((p) => p[1])
  if (curve || residuals) ys.push(0)
  else for (const [w, b] of [...data.history, [data.slope, data.bias]]) ys.push(w * x0 + b, w * x1 + b)
  const [y0, y1] = extent(ys)
  const px = (v: number) => ((v - x0) / (x1 - x0)) * 100
  const py = (v: number) => ((y1 - v) / (y1 - y0)) * 100
  const yhat = (x: number) => slope * x + bias
  return (
    <div className="plot-wrap line-plot">
      <div className="legend">
        {curve ? (
          <span>Средняя квадратичная ошибка на обучении</span>
        ) : residuals ? (
          <span>Остаток = факт − прогноз на тесте</span>
        ) : (
          <>
            <span>
              <i style={{ background: colors[0] }} />
              Обучение
            </span>
            <span>
              <i style={{ background: colors[1] }} />
              Тест
            </span>
            <b>
              ŷ = {number(slope)}x {bias >= 0 ? '+' : '−'} {number(Math.abs(bias))}
            </b>
          </>
        )}
      </div>
      <div className="plot">
        <div className="axis-y">
          {curve ? 'MSE' : residuals ? 'Остаток' : feature(config.dataset, config.target)}
        </div>
        <div className="axis-x">{curve ? 'Шаг' : feature(config.dataset, config.x)}</div>
        {ticks(x0, x1, 7)
          .filter((v) => !curve || Number.isInteger(v))
          .map((v) => (
            <div key={v} className="v-grid" style={{ left: px(v) + '%' }}>
              <span>{number(v)}</span>
            </div>
          ))}
        {ticks(y0, y1, 6).map((v) => (
          <div key={v} className="h-grid" style={{ top: py(v) + '%' }}>
            <span>{number(v)}</span>
          </div>
        ))}
        <svg
          role="img"
          aria-label={curve ? 'Изменение ошибки' : residuals ? 'Остатки на тесте' : 'Линия регрессии'}
          onClick={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            const x = x0 + ((x1 - x0) * (e.clientX - r.left)) / r.width
            if (curve) {
              play(false)
              setStep(Math.max(0, Math.min(end, Math.round(x))))
            } else if (!residuals) setProbe(x)
          }}
        >
          {curve ? (
            <svg viewBox="0 0 100 100" preserveAspectRatio="none">
              <polyline
                points={rows.map(([x, y]) => `${px(x)},${py(y)}`).join(' ')}
                vectorEffect="non-scaling-stroke"
                fill="none"
                stroke={colors[0]}
                strokeWidth="2.5"
              />
            </svg>
          ) : (
            <line
              x1="0"
              x2="100%"
              y1={py(residuals ? 0 : yhat(x0)) + '%'}
              y2={py(residuals ? 0 : yhat(x1)) + '%'}
              stroke="#42415e"
              strokeWidth="2.4"
            />
          )}
          {rows.map(([x, y, c], i) => (
            <circle
              key={i}
              cx={px(x) + '%'}
              cy={py(y) + '%'}
              r={rows.length > 250 ? 3 : 5.5}
              fill={curve && i === step ? colors[2] : colors[c]}
              stroke="#fff"
              strokeWidth={1.4}
            >
              <title>{`${number(x)} · ${number(y)}`}</title>
            </circle>
          ))}
          {curve && (
            <circle
              cx={px(step) + '%'}
              cy={py(loss) + '%'}
              r={9}
              stroke={colors[2]}
              strokeWidth={2}
              fill="none"
            />
          )}
          {!curve && !residuals && probe !== undefined && (
            <>
              <line
                x1={px(probe) + '%'}
                x2={px(probe) + '%'}
                y1="100%"
                y2={py(yhat(probe)) + '%'}
                stroke="#44445c"
                strokeDasharray="4 3"
              />
              <circle
                cx={px(probe) + '%'}
                cy={py(yhat(probe)) + '%'}
                r={7}
                stroke="#fff"
                strokeWidth="2"
                fill={colors[2]}
              />
            </>
          )}
        </svg>
      </div>
      {end >= 0 ? (
        <div className="replay">
          <div className="row spread">
            <b>
              Шаг {step} из {end}
            </b>
            <span>
              {!curve && probe !== undefined ? `X: ${number(probe)} → ŷ: ${number(yhat(probe))} · ` : ''}MSE:{' '}
              {number(loss)}
            </span>
          </div>
          <div className="row">
            <button
              className="icon"
              title="В начало"
              onClick={() => {
                play(false)
                setStep(0)
              }}
            >
              <RotateCcw size={16} />
            </button>
            <button
              className="primary"
              title={playing ? 'Пауза' : 'Воспроизвести шаги'}
              onClick={() => {
                if (step === end) setStep(0)
                play(!playing)
              }}
            >
              {playing ? <Pause /> : <Play />}
            </button>
            <input
              aria-label="Шаг обучения"
              type="range"
              min={0}
              max={end}
              value={step}
              onChange={(e) => {
                play(false)
                setStep(+e.target.value)
              }}
            />
            <button
              className="icon"
              title="Следующий шаг"
              disabled={step === end}
              onClick={() => {
                play(false)
                setStep(step + 1)
              }}
            >
              <StepForward size={17} />
            </button>
          </div>
          <small>Метрики на тесте относятся к последнему шагу.</small>
        </div>
      ) : (
        <div className="plot-hint">
          {residuals
            ? 'Чем ближе точки к нулю, тем меньше ошибка.'
            : probe === undefined
              ? 'Нажмите на график, чтобы получить прогноз'
              : `X: ${number(probe)} → Прогноз: ${number(yhat(probe))}`}
        </div>
      )}
    </div>
  )
}

export function Chart({
  data,
  config,
  initialTab = 'plot',
  runId,
  modelId,
}: ChartProps & { initialTab?: string }) {
  const [tab, setTab] = useState(initialTab)
  const tabs: [string, string, typeof ChartScatter][] = [['plot', 'График', ChartScatter]]
  if (data.kind === 'classification') {
    if (data.nodes.length) tabs.push(['tree', 'Дерево', GitFork])
    tabs.push(['matrix', data.nodes.length ? 'Ошибки' : 'Матрица ошибок', Grid3X3])
  } else if (data.history.length) tabs.push(['loss', 'Ошибка MSE', TrendingDown])
  else tabs.push(['residuals', 'Остатки', ChartScatter])
  tabs.push(['code', 'Код Python', Code2])
  const [large, setLarge] = useState(false)
  useEffect(() => {
    const exit = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLarge(false)
    }
    window.addEventListener('keydown', exit)
    return () => window.removeEventListener('keydown', exit)
  }, [])
  return (
    <section className={'panel chart ' + (large ? 'large' : '')}>
      <div className="tabs">
        {tabs.map(([i, title, Icon]) => (
          <button key={i} className={i === tab ? 'active' : ''} onClick={() => setTab(i)}>
            <Icon size={17} />
            {title}
          </button>
        ))}
        <button className="icon" title={large ? 'Свернуть' : 'Развернуть'} onClick={() => setLarge(!large)}>
          {large ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
        </button>
      </div>
      {data.kind === 'regression' && tab !== 'code' ? (
        <LinePlot key={JSON.stringify(config)} data={data} config={config} mode={tab} />
      ) : data.kind === 'classification' && tab === 'plot' ? (
        <Plot
          key={JSON.stringify(config)}
          data={data}
          config={config}
          runId={runId}
          modelId={modelId}
        />
      ) : data.kind === 'classification' && tab === 'tree' ? (
        <Tree key={JSON.stringify(config)} data={data} config={config} />
      ) : data.kind === 'classification' && tab === 'matrix' ? (
        <div className="chart-scroll">
          <div className="matrix">
            <p>Строки — истинный класс, столбцы — прогноз</p>
            <table>
              <thead>
                <tr>
                  <th />
                  {data.labels.map((s) => (
                    <th key={s}>{className(config.dataset, s)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.matrix.map((row, i) => (
                  <tr key={i}>
                    <th>{className(config.dataset, data.labels[i])}</th>
                    {row.map((n, j) => (
                      <td
                        key={j}
                        style={{
                          background: `rgba(110,81,236,${0.05 + (0.8 * n) / Math.max(...row, 1)})`,
                          color: n > Math.max(...row) / 2 ? 'white' : 'inherit',
                        }}
                      >
                        {n}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p>На диагонали — верные ответы на тестовой выборке.</p>
          </div>
        </div>
      ) : (
        <div className="chart-scroll">
          <div className="code-actions">
            <span>Python · scikit-learn</span>
            <button
              className="secondary"
              onClick={() => download(new Blob([data.code]), config.algorithm + '.py')}
            >
              <Download size={16} /> Скачать .py
            </button>
          </div>
          <pre>{data.code}</pre>
        </div>
      )}
    </section>
  )
}
