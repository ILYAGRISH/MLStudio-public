import { useEffect, useRef, useState } from 'react'
import { BookOpen, Code2, Download, History, Play, RotateCcw, SlidersHorizontal, Square, TestTube } from 'lucide-react'
import { api, download } from './api'
import LatentExplorer, { Digit } from './LatentExplorer'
import {
  RUN_TOOLS,
  RunNotFound,
  resolveRequestedRun,
  runHref,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './latentLab.css'

type Variant = 'ae' | 'vae' | 'cvae'
type Config = {
  architecture: 'latent'
  variant: Variant
  latent: number
  limit: number
  epochs: number
  rate: number
  seed: number
  beta: number
  noise: number
  device: string
}
type Metrics = { loss: number; bce: number; kl: number; mse: number }
type Point = Metrics & { epoch: number; validation: number }
type Report = {
  history: Point[]
  sizes: { train: number; validation: number; test: number }
  best_epoch: number
  device: string
  params: number
  validation: Metrics
  test: Metrics | null
  preview: { label: number; image: number[]; reconstruction: number[]; z: number[]; mse: number }[]
}
type Run = {
  id: string
  status: 'running' | 'testing' | 'done' | 'error' | 'cancelled'
  created: string
  error: string
  config: Config
  checkpoint: boolean
  result: Report | null
}
type State = { ready: boolean; reason: string; busy: { href: string; title: string } | null; runs: Run[] }
const titles = { ae: 'Автоэнкодер', vae: 'Вариационный автоэнкодер', cvae: 'Условный вариационный автоэнкодер' }
const descriptions = {
  ae: 'Сожмите 784 пикселя в короткий код и восстановите цифру. Уменьшите размер кода и проследите, какие детали исчезают первыми.',
  vae: 'Энкодер задаёт распределение, из которого выбирается код. Сравните качество восстановления и генерации при разных весах KL.',
  cvae: 'Декодер получает код и метку цифры. Зафиксируйте код и смените метку: сохранит ли сеть наклон и толщину штрихов?',
}
const status = { running: 'Обучение', testing: 'Проверка', done: 'Готово', error: 'Ошибка', cancelled: 'Остановлено' }
const active = (r: Run) => r.status === 'running' || r.status === 'testing'
const number = (v: number) => v.toLocaleString('ru-RU', { maximumFractionDigits: 5 })
const variants: Variant[] = ['ae', 'vae', 'cvae']

function LossChart({ result }: { result: Report }) {
  const points = result.history
  const [picked, pick] = useState<number>()
  const current = points[picked ?? points.length - 1] ?? points[points.length - 1]
  const values = points.flatMap(p => [p.loss, p.validation])
  const low = Math.min(...values)
  const high = Math.max(...values)
  const tick = Math.ceil(points.length / 10)
  const x = (epoch: number) => 62 + (epoch - 1) / Math.max(1, points.length - 1) * 550
  const y = (loss: number) => 122 - (loss - low) / (high - low || 1) * 100
  return <div className="latent-curve">
    <div className="latent-row">
      <b>Эпоха {current.epoch}</b>
      <span style={{color:'#6545e7'}}>Обучение {number(current.loss)}</span>
      <span style={{color:'#008377'}}>Валидация {number(current.validation)}</span>
    </div>
    <svg viewBox="0 0 640 148" role="img" aria-label="Потери на обучении и валидации по эпохам"
      onPointerMove={e => {
        const rect = e.currentTarget.getBoundingClientRect()
        const position = ((e.clientX - rect.left) / rect.width * 640 - 62) / 550
        pick(Math.round(Math.min(1, Math.max(0, position)) * (points.length - 1)))
      }} onPointerLeave={() => pick(undefined)}>
      {[high, (high + low) / 2, low].map((v, i) => <g key={i}>
        <path d={`M62 ${y(v)}h550`} stroke="#e9eaf3" />
        <text x="53" y={y(v)+4} textAnchor="end">{v.toFixed(3)}</text>
      </g>)}
      <path d={`M${x(result.best_epoch)} 12v117`} stroke="#8d97ab" strokeDasharray="4 3" />
      {(['loss','validation'] as const).map((k, i) => <g key={k} stroke={i ? '#008377' : '#6545e7'}>
        <polyline points={points.map(p => `${x(p.epoch)},${y(p[k])}`).join(' ')} fill="none" strokeWidth="2.5" />
        <circle cx={x(current.epoch)} cy={y(current[k])} r="4" fill="white" strokeWidth="2.5" />
      </g>)}
      {points.filter(p => p.epoch === points.length || ((p.epoch - 1) % tick === 0 && p.epoch <= points.length - tick)).map(p =>
        <text key={p.epoch} x={x(p.epoch)} y="144" textAnchor="middle">{p.epoch}</text>)}
    </svg>
  </div>
}

function Reconstruction({ result, cfg }: { result: Report; cfg: Config }) {
  const [digit, select] = useState(2)
  const selected = result.preview[digit]
  return <>
    <div className="latent-row latent-between">
      <h2>Как сеть восстановила цифры</h2>
      <span className="badge">Лучшая эпоха · {result.best_epoch}</span>
    </div>
    <p>Верхний ряд — оригиналы из валидации, нижний — выход декодера. Выберите пару, чтобы увидеть её код.</p>
    <div className="latent-preview">
      {result.preview.map((item, i) => <button type="button" key={item.label} onClick={() => select(i)}
        aria-pressed={i === digit} aria-label={'Сравнить цифру ' + item.label}>
        <Digit image={item.image} /><Digit image={item.reconstruction} />
      </button>)}
    </div>
    {selected && <div className="latent-vector">
      <b>{selected.label} → {cfg.variant === 'ae' ? 'z' : 'μ'}</b>
      {selected.z.map((v,i) => <span key={i} title={`Координата ${i+1}: ${number(v)}`}
        style={{background:v < 0 ? '#eae6ff' : '#dcf6f1'}}>{v.toFixed(2)}</span>)}
      <b>MSE {number(selected.mse)}</b>
    </div>}
    <LossChart result={result} />
    <div className="latent-scores">
      <b>Выборка</b><b>Потери</b><b>BCE</b><b>KL</b><b>MSE</b>
      {(['validation', 'test'] as const).map(k => {
        const metrics = result[k]
        return metrics && <div key={k}>
          <b>{k === 'test' ? 'Тест' : 'Валидация'}</b>
          {(['loss','bce','kl','mse'] as const).map(m =>
            <span key={m}>{m === 'kl' && cfg.variant === 'ae' ? '—' : number(metrics[m])}</span>)}
        </div>
      })}
    </div>
    <p>{cfg.variant === 'ae' ? 'Потери = BCE.' :
      `Потери = BCE + ${number(cfg.beta)} × KL. KL измеряет отличие распределения кода от стандартного нормального. При оценке используем μ без случайного шума.`}
      {' '}BCE и MSE усреднены по пикселям. Лучшую эпоху выбираем по минимуму потерь на чистой валидации.</p>
    <small>{result.device} · {number(result.params)} параметров · Обучение {number(result.sizes.train)} · Валидация {number(result.sizes.validation)} · Тест {number(result.sizes.test)}</small>
  </>
}

type Arithmetic = {
  originals: number[][]
  codes: number[][]
  scales: number[]
  decoded: number[][][]
  slopes: number[][]
}

function VectorArithmetic({ run, disabled, onBusy }: { run: Run; disabled: boolean; onBusy: (v: boolean) => void }) {
  const [data, load] = useState<Arithmetic>()
  const [target, choose] = useState(9)
  const [index, step] = useState(8)
  const [busy, working] = useState(false)
  const [error, fail] = useState('')
  async function calculate() {
    working(true)
    onBusy(true)
    fail('')
    try {
      load(await api<Arithmetic>(`latent/${run.id}/predict`, {task: 'arithmetic'}))
    } catch (e) { fail((e as Error).message) }
    finally { working(false); onBusy(false) }
  }
  const scale = data?.scales[index] ?? 1
  const code = run.config.variant === 'ae' ? 'z' : 'μ'
  return <section className="panel latent-arithmetic">
    <div className="latent-row latent-between">
      <h2>Векторная арифметика: перенос наклона</h2>
      <a href="#course/11/3">Пример из L12 →</a>
    </div>
    <p>Вычтем код прямой единицы из кода наклонной и добавим разность к коду другой цифры.
      Получится ли изменить наклон, сохранив саму цифру?</p>
    {!data && <button className="primary" onClick={calculate} disabled={disabled || busy}>
      <Play /> {busy ? 'Декодируем…' : 'Перенести наклон'}
    </button>}
    {error && <div className="latent-alert" role="alert">{error}</div>}
    {data && <>
      <div className="latent-row">
        <label>Цифра <select value={target} onChange={e => choose(+e.target.value)}>
          {Array.from({ length: 10 }, (_, n) => <option key={n}>{n}</option>)}
        </select></label>
        <strong>{code}({target}) + α × [{code}(1 с наклоном) − {code}(1 без наклона)]</strong>
      </div>
      <div className="latent-compare">
        {[
          [data.originals[target], 'Оригинал'],
          [data.originals[10], 'С наклоном'],
          [data.originals[1], 'Без наклона'],
          [data.decoded[target][data.scales.indexOf(0)], 'Без переноса'],
          [data.decoded[target][index], `α = ${number(scale)}`],
        ].map(([image, title], i) => <figure key={i}>
          <Digit image={image as number[]} /><figcaption>{String(title)}</figcaption>
        </figure>)}
      </div>
      <label className="latent-amount">Сила переноса α = {number(scale)}
        <input type="range" aria-label="Сила переноса" min={0} max={data.scales.length-1} step={1}
          value={index} onChange={e => step(+e.target.value)} />
      </label>
      <div className="latent-frames">
        {data.scales.map((v, i) => <button key={i} aria-pressed={i === index} onClick={() => step(i)}>
          <Digit image={data.decoded[target][i]} />{number(v)}
        </button>)}
      </div>
      <p>Оценка наклона после декодирования: <b>{number(data.slopes[target][index])}</b>. Положительное значение
        означает, что верх штриха смещён вправо. При α = 0 видна обычная реконструкция, при α = 1 добавлена
        вся разность. Сравните с отрицательным α. Вместе с наклоном могут измениться толщина и форма штриха.</p>
      <details>
        <summary>Как подобраны примеры и рассчитан новый код</summary>
        <p>Для каждого класса берём первые 100 примеров валидации. Измеряем наклон линейной регрессией
          горизонтальной координаты пикселя по высоте, учитывая яркость как вес. Выбираем наклоны,
          ближайшие к 0 и 0,45. Для CVAE метка всегда равна выбранной цифре.</p>
        <div className="latent-vector">{data.codes[target].map((v,i) => <span key={i}>
          {i+1}: {number(v)} + {number(scale)} × ({number(data.codes[10][i])} − {number(data.codes[1][i])})
          {' = '}{number(v + scale * (data.codes[10][i] - data.codes[1][i]))}
        </span>)}</div>
      </details>
    </>}
  </section>
}

export default function LatentLab({ variant }: { variant: Variant; route?: string }) {
  const [cfg, setCfg] = useState<Config>({ architecture: 'latent', variant, latent: variant === 'cvae' ? 8 : 16,
    limit: 10000, epochs: 5, rate: .002, seed: 42, beta: { ae: 0, vae: .001, cvae: .005 }[variant], noise: 0, device: 'auto' })
  const [state, setState] = useState<State>()
  const [id, select] = useState('')
  const [pending, setPending] = useState(false)
  const [inferring, setInferring] = useState(false)
  const [error, fail] = useState('')
  const [code, setCode] = useState('')
  const [confirmTest, setConfirmTest] = useState(false)
  const request = useRef(0)
  const codeBox = useRef<HTMLDivElement>(null)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(
    variant === 'ae' ? RUN_TOOLS.l12ae : variant === 'vae' ? RUN_TOOLS.l12vae : RUN_TOOLS.l12cvae,
  )
  useEffect(() => { if (code) codeBox.current?.scrollIntoView({block:'nearest'}) }, [code])
  const runs = state?.runs.filter(r => r.config.variant === variant) ?? []
  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const run = explicitRun
    ? (requestedRun ?? null)
    : (runs.find(r => r.id === id) ?? runs[0])
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const loadFailed = !state && Boolean(error)
  const result = run?.result
  const running = state?.runs.find(active)
  const locked = !!running || !!state?.busy || pending || inferring || !state?.ready

  useEffect(() => {
    if (pending || inferring) return
    let cancel = false
    let timer: number
    async function refresh() {
      try {
        const data = await api<State>('latent')
        if (cancel) return
        setState(data)
        if (data.busy || data.runs.some(active)) timer = window.setTimeout(refresh, 1100)
      } catch (e) {
        if (!cancel) fail((e as Error).message)
      }
    }
    refresh()
    const focus = () => { window.clearTimeout(timer); refresh() }
    window.addEventListener('focus', focus)
    return () => { cancel = true; window.clearTimeout(timer); window.removeEventListener('focus', focus) }
  }, [pending, inferring])

  function update(change: Partial<Config>) {
    request.current++
    setCode('')
    setCfg(c => ({ ...c, ...change }))
  }
  async function showCode() {
    if (code) return setCode('')
    const n = ++request.current
    try {
      const text = await api<{code:string}>('neural/code', cfg)
      if (request.current === n) setCode(text.code)
    } catch (e) { fail((e as Error).message) }
  }
  async function action(mode: 'new' | 'cancel' | 'resume' | 'test') {
    setPending(true)
    fail('')
    setConfirmTest(false)
    try {
      const next = await api<Run>(mode === 'new' ? 'neural' : `neural/${run!.id}/${mode}`, mode === 'new' ? cfg : {})
      setState(s => s && ({ ...s, runs: [next, ...s.runs.filter(r => r.id !== next.id)] }))
      select(next.id)
      runNav.selectRun(next.id)
    } catch (e) { fail((e as Error).message) }
    finally { setPending(false) }
  }
  function options<K extends 'limit' | 'latent' | 'epochs' | 'rate' | 'beta' | 'noise'>(key: K, label: string, values: number[]) {
    return <label>{label}<select value={cfg[key]} onChange={e => update({ [key]: Number(e.target.value) })}>
      {[...new Set([...values, cfg[key]])].sort((a,b)=>a-b).map(v => <option value={v} key={v}>{number(v)}</option>)}
    </select></label>
  }
  return <section className="latent-lab">
    <div>
      <h1>{titles[variant]} <span className="badge">L12 · MNIST</span></h1>
      <p>{descriptions[variant]}</p>
      <div className="latent-row">
        {variants.map(v => <a key={v} href={'#lab/l12/' + v} className={v === variant ? 'primary' : 'secondary'}>{v.toUpperCase()}</a>)}
        <a className="secondary" href="#lab/l12">Поиск по сходству</a>
        <a className="secondary" href="#lab/l12/clip">CLIP</a>
        <a className="secondary" href={'#course/11/' + (variants.indexOf(variant) + 2)}><BookOpen />Лекция</a>
        <a className="secondary" href="#course/exercises/l12">Упражнения</a>
      </div>
    </div>
    {(error || state?.reason) && <div className="latent-alert" role="alert">{error || state?.reason}</div>}
    {state?.busy && <a className="latent-alert" href={state.busy.href}>Выполняется {state.busy.title} →</a>}
    {running && running.id !== run?.id && <a className="latent-alert"
      href={runHref('lab/l12/' + running.config.variant, running.id)}
      onClick={() => select(running.id)}>Активный запуск: {running.config.variant.toUpperCase()} →</a>}
    <div className="latent-columns">
      <div className="panel latent-settings">
        <h2><SlidersHorizontal size={18} /> Новое обучение</h2>
        <div className="latent-fields">
          {options('latent', 'Размер кода', [2,8,16,32])}
          {options('limit', 'Примеров', [1000,5000,10000,25000,50000])}
          {options('epochs', 'Эпох', [1,2,5,10,15,20,30])}
          {options('rate', 'Шаг Adam', [.0001,.0005,.001,.002,.005,.01])}
          {options('noise', 'Шум σ', [0,.1,.2,.3,.5,.8])}
          {variant !== 'ae' && options('beta', 'Вес KL · β', [0,.0001,.0005,.001,.005,.01,.05])}
          <label>Seed<input type="number" value={cfg.seed} min={0} max={1000000}
            onChange={e => update({seed: Math.min(1000000, Math.max(0, Math.trunc(+e.target.value)))})} /></label>
          <label>Устройство<select value={cfg.device} onChange={e => update({device:e.target.value})}>
            <option value="auto">Авто</option><option value="cpu">CPU</option><option value="cuda">CUDA</option>
          </select></label>
        </div>
        <p>Обучаем с нуля. Шум добавляется только на входе сети. Цель — чистая цифра.</p>
        <button className="primary" onClick={() => action('new')} disabled={locked}><Play /> Обучить {variant.toUpperCase()}</button>
        <button className="secondary" onClick={showCode}><Code2 /> {code ? 'Скрыть Python' : 'Код обучения'}</button>
        <h2><History size={18} /> Запуски {variant.toUpperCase()}</h2>
        {!missingRun && <div className="latent-history">
          {runs.length === 0 && <small>{state ? 'Здесь появятся сохранённые модели.' : 'Загрузка…'}</small>}
          {runs.map(r => <button key={r.id} aria-pressed={run?.id === r.id} disabled={pending || inferring}
            onClick={() => {select(r.id);runNav.selectRun(r.id);setConfirmTest(false);update(r.config);fail('')}}>
            <b>{new Date(r.created).toLocaleString('ru-RU')}</b>
            <span>{r.result?.test ? 'Тест выполнен' : status[r.status]} · эпох: {r.result?.history.length ?? 0} · z: {r.config.latent}
              {variant !== 'ae' && ` · β: ${number(r.config.beta)}`}</span>
          </button>)}
        </div>}
      </div>
      <div className="panel latent-results">
        {missingRun ? (
          <RunNotFound
            runId={runNav.requestedId}
            journalHref={journalHref}
            labHref={runNav.labHref}
          />
        ) : loadFailed ? (
          <RunNotFound
            kind="error"
            runId={runNav.requestedId}
            error={error}
            journalHref={journalHref}
            labHref={runNav.labHref}
          />
        ) : run ? <>
          <div className="latent-row latent-between">
            <b>{variant.toUpperCase()} · {status[run.status]} · эпох: {result?.history.length ?? 0}</b>
            <small>Код {run.config.latent}{variant !== 'ae' && ` · β ${number(run.config.beta)}`} · шум {number(run.config.noise)} · шаг {number(run.config.rate)} · seed {run.config.seed}</small>
          </div>
          {run.error && <div className="latent-alert">{run.error}</div>}
          {result ? <Reconstruction key={run.id} result={result} cfg={run.config} /> :
            <p>{active(run) ? 'Загружаем MNIST. После первой эпохи здесь появятся реконструкции и график.' : 'Нет сохранённых эпох.'}</p>}
          <div className="latent-row">
            {active(run) ? <button className="secondary" disabled={pending} onClick={() => action('cancel')}><Square /> Остановить</button>
              : run.checkpoint && !result?.test && <>
                <button className="secondary" disabled={locked} onClick={() => action('resume')}>
                  <RotateCcw /> Продолжить · +{run.config.epochs}
                </button>
                <button className="secondary" disabled={locked} onClick={() => setConfirmTest(!confirmTest)}><TestTube /> Финальный тест</button>
              </>}
            <button className="secondary" onClick={() => update(run.config)}>Взять настройки</button>
          </div>
          {confirmTest && !result?.test && <div className="latent-alert">
            <p>После теста продолжить этот запуск или протестировать его повторно нельзя. Проверить лучшую эпоху на 10 000 цифрах?</p>
            <button className="primary" disabled={locked} onClick={() => action('test')}>Проверить один раз</button>
          </div>}
          {result?.test && <small>Тест выполнен. Модель доступна для применения.</small>}
        </> : <div className="latent-empty">
          <h2>От пикселей к коду и обратно</h2>
          <div className="latent-flow"><b>28 × 28</b> → Энкодер → <strong>{cfg.latent}</strong> → Декодер → <b>28 × 28</b></div>
          <p>Укажите размер кода и нажмите «Обучить {variant.toUpperCase()}». После первой эпохи сравните оригиналы и их реконструкции.</p>
        </div>}
      </div>
    </div>
    {code && <div className="panel latent-code" ref={codeBox}>
      <div className="latent-row latent-between"><h2>Python · параметры нового обучения</h2>
        <button className="secondary" onClick={() => download(new Blob([code], {type:'text/plain'}), `L12-${variant}.py`)}><Download /> Скачать .py</button>
      </div>
      <pre>{code}</pre>
    </div>}
    {run?.checkpoint && result && <VectorArithmetic key={`math-${run.id}-${result.best_epoch}`}
      run={run} disabled={locked} onBusy={setInferring} />}
    {run?.checkpoint && result && <LatentExplorer key={`${run.id}-${result.best_epoch}`} runId={run.id} variant={variant}
      latent={run.config.latent} preview={result.preview} disabled={locked} onBusy={setInferring} />}
  </section>
}
