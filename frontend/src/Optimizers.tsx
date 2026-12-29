import { useEffect, useMemo, useRef, useState } from 'react'
import {
  BookOpen,
  Brain,
  Code2,
  Download,
  Eye,
  EyeOff,
  ListChecks,
  LoaderCircle,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepBack,
  StepForward,
} from 'lucide-react'
import { api, download } from './api'
import {
  ALGORITHMS,
  ALG_BY_ID,
  ContourMap,
  LossChart,
  SURFACES,
  SURFACE_IDS,
  fmtCoord,
  fmtLoss,
  fmtRate,
  runState,
  type AlgorithmId,
  type OptimizerResponse,
  type RunStatus,
  type Surface,
} from './OptimizerCharts'
import './optimizers.css'

const DEFAULT_RATES: Record<AlgorithmId, number> = {
  sgd: 0.08,
  momentum: 0.045,
  nesterov: 0.04,
  adagrad: 0.4,
  rmsprop: 0.05,
  adam: 0.15,
}

const SHORT_SURFACE: Record<Surface, string> = { ravine: 'Овраг', bowl: 'Чаша', beale: 'Beale' }

type Preset = {
  id: string
  title: string
  hint: string
  surface: Surface
  x: number
  y: number
  steps: number
  momentum: number
  selected: AlgorithmId[]
  rates: Partial<Record<AlgorithmId, number>>
}

const PRESETS: Preset[] = [
  {
    id: 'ravine',
    title: 'Овраг',
    hint: 'Классика: SGD, Momentum и Adam в узком овраге',
    surface: 'ravine',
    x: -3,
    y: 2.5,
    steps: 80,
    momentum: 0.9,
    selected: ['sgd', 'momentum', 'adam'],
    rates: { sgd: 0.08, momentum: 0.045, adam: 0.15 },
  },
  {
    id: 'all',
    title: 'Все методы',
    hint: 'Шесть алгоритмов на одной функции',
    surface: 'ravine',
    x: -3,
    y: 2.5,
    steps: 80,
    momentum: 0.9,
    selected: ['sgd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam'],
    rates: { sgd: 0.08, momentum: 0.045, nesterov: 0.04, adagrad: 0.4, rmsprop: 0.05, adam: 0.15 },
  },
  {
    id: 'beale',
    title: 'Beale',
    hint: 'Извилистая долина функции Била',
    surface: 'beale',
    x: 0.5,
    y: 1.5,
    steps: 80,
    momentum: 0.9,
    selected: ['sgd', 'momentum', 'nesterov', 'adam'],
    rates: { sgd: 0.01, momentum: 0.003, nesterov: 0.003, adam: 0.15 },
  },
  {
    id: 'bowl',
    title: 'Чаша',
    hint: 'Хорошо обусловленная чаша',
    surface: 'bowl',
    x: -3,
    y: 2.5,
    steps: 80,
    momentum: 0.9,
    selected: ['sgd', 'momentum', 'adam'],
    rates: { sgd: 0.1, momentum: 0.05, adam: 0.2 },
  },
]
const DEFAULT_PRESET = PRESETS[0]

const EXPLAIN: Record<AlgorithmId, { tag: string; rule: string; text: string }> = {
  sgd: {
    tag: 'Базовый шаг',
    rule: 'w ← w − η · ∇f(w)',
    text: 'Обычный градиентный спуск. Предсказуем, но в овраге медленно движется вдоль пологой оси, а слишком большой η уводит траекторию за пределы.',
  },
  momentum: {
    tag: 'Инерция',
    rule: 'v ← β·v + ∇f(w);  w ← w − η·v',
    text: 'Накапливает скорость: гасит колебания поперёк оврага и разгоняется вдоль него. Большие β или η заставляют проскакивать минимум.',
  },
  nesterov: {
    tag: 'Инерция с прогнозом',
    rule: 'v ← β·v + g;  w ← w − η·(g + β·v)',
    text: 'Как Momentum, но шаг опирается на g + βv: метод «заглядывает вперёд», раньше замечает разворот рельефа и реже проскакивает минимум.',
  },
  adagrad: {
    tag: 'Адаптивный шаг',
    rule: 'G ← G + g²;  w ← w − η·g / (√G + ε)',
    text: 'Копит квадраты градиентов по каждой координате: редкие направления получают крупный шаг, частые — мелкий. Со временем шаг необратимо затухает.',
  },
  rmsprop: {
    tag: 'Скользящее среднее',
    rule: 'E ← 0,99·E + 0,01·g²;  w ← w − η·g / (√E + ε)',
    text: 'Заменяет сумму в Adagrad экспоненциальным средним квадратов градиента. Не даёт шагу угаснуть навсегда и подстраивается под масштаб осей.',
  },
  adam: {
    tag: 'Импульс + адаптация',
    rule: 'm ← 0,9·m + 0,1·g;  v ← 0,999·v + 0,001·g²',
    text: 'Совмещает сглаженный градиент (как Momentum) с адаптивным масштабом (как RMSprop) и поправкой на смещение. Быстро стартует, но у минимума может «рыскать».',
  },
}

const STATUS_BADGE: Record<RunStatus, string> = { ok: '', outside: 'вне графика', diverged: 'расходится' }
const STATUS_TITLE: Record<RunStatus, string> = {
  ok: '',
  outside: 'Точка вышла за пределы области x, y ∈ [−4,5; 4,5]',
  diverged: 'Метод расходится: следующая точка выходит за |x| или |y| > 1000, расчёт остановлен',
}

const clampRate = (v: number) => Math.min(1, Math.max(0.00001, v))

function track(value: number, min: number, max: number) {
  const percent = Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100))
  return { background: `linear-gradient(to right, var(--violet) ${percent}%, #e7e8f0 0)` }
}

function RateInput({
  value,
  onChange,
  disabled,
  label,
}: {
  value: number
  onChange: (v: number) => void
  disabled?: boolean
  label: string
}) {
  const [text, setText] = useState(fmtRate(value))
  const focused = useRef(false)
  const draft = useRef(text)
  useEffect(() => {
    if (focused.current) return
    draft.current = fmtRate(value)
    setText(draft.current)
  }, [value])
  const parse = (raw: string) => {
    const trimmed = raw.trim().replace(',', '.')
    const n = Number(trimmed)
    return trimmed !== '' && Number.isFinite(n) ? n : NaN
  }
  return (
    <input
      className="opt7-rate"
      type="text"
      inputMode="decimal"
      aria-label={label}
      disabled={disabled}
      value={text}
      onFocus={(e) => {
        focused.current = true
        e.currentTarget.select()
      }}
      onBlur={() => {
        focused.current = false
        const n = parse(draft.current)
        if (Number.isFinite(n)) {
          const next = clampRate(n)
          if (next !== value) onChange(next)
          draft.current = fmtRate(next)
          setText(draft.current)
        } else {
          draft.current = fmtRate(value)
          setText(draft.current)
        }
      }}
      onChange={(e) => {
        const raw = e.target.value
        draft.current = raw
        setText(raw)
        const n = parse(raw)
        if (Number.isFinite(n) && n >= 0.00001 && n <= 1) onChange(n)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') {
          draft.current = fmtRate(value)
          setText(draft.current)
          e.currentTarget.blur()
        }
      }}
    />
  )
}

export default function Optimizers() {
  const [preset, setPreset] = useState(DEFAULT_PRESET.id)
  const [surface, setSurface] = useState<Surface>(DEFAULT_PRESET.surface)
  const [start, setStart] = useState({ x: DEFAULT_PRESET.x, y: DEFAULT_PRESET.y })
  const [selected, setSelected] = useState<AlgorithmId[]>(DEFAULT_PRESET.selected)
  const [rateMap, setRateMap] = useState<Record<AlgorithmId, number>>({
    ...DEFAULT_RATES,
    ...DEFAULT_PRESET.rates,
  })
  const [common, setCommon] = useState(false)
  const [commonRate, setCommonRate] = useState(0.05)
  const [momentum, setMomentum] = useState(DEFAULT_PRESET.momentum)
  const [steps, setSteps] = useState(DEFAULT_PRESET.steps)
  const [iter, setIter] = useState(DEFAULT_PRESET.steps)
  const [playing, setPlaying] = useState(false)
  const [data, setData] = useState<OptimizerResponse>()
  const [pending, setPending] = useState(true)
  const [error, setError] = useState('')
  const [nonce, setNonce] = useState(0)
  const [showCode, setShowCode] = useState(false)
  const version = useRef(0)
  const firstRun = useRef(true)

  const hasMomentum = selected.includes('momentum') || selected.includes('nesterov')

  const rates = useMemo(() => {
    const out: Partial<Record<AlgorithmId, number>> = {}
    for (const a of ALGORITHMS) {
      if (selected.includes(a.id)) out[a.id] = clampRate(common ? commonRate : rateMap[a.id])
    }
    return out
  }, [selected, common, commonRate, rateMap])

  const requestKey = useMemo(
    () =>
      JSON.stringify({
        surface,
        x: start.x,
        y: start.y,
        steps,
        momentum: Math.min(0.99, Math.max(0.01, momentum)),
        rates,
      }),
    [surface, start.x, start.y, steps, momentum, rates],
  )

  useEffect(() => {
    let cancelled = false
    const v = ++version.current
    setPending(true)
    setError('')
    const delay = firstRun.current ? 0 : 170
    firstRun.current = false
    const timer = window.setTimeout(() => {
      api<OptimizerResponse>('optimizers', JSON.parse(requestKey))
        .then((response) => {
          if (cancelled || v !== version.current) return
          setData(response)
          setPending(false)
        })
        .catch((e: unknown) => {
          if (cancelled || v !== version.current) return
          setData(undefined)
          setError(e instanceof Error ? e.message : 'Не удалось выполнить расчёт.')
          setPending(false)
        })
    }, delay)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [requestKey, nonce])

  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => {
      setIter((i) => Math.min(steps, i + 1))
    }, 55)
    return () => window.clearInterval(timer)
  }, [playing, steps])

  useEffect(() => {
    if (playing && iter >= steps) setPlaying(false)
  }, [playing, iter, steps])

  function alter() {
    setPreset('')
    setPlaying(false)
    setIter(steps)
  }

  function applyPreset(p: Preset) {
    setPreset(p.id)
    setSurface(p.surface)
    setStart({ x: p.x, y: p.y })
    setSelected(p.selected)
    setRateMap({ ...DEFAULT_RATES, ...p.rates })
    setCommon(false)
    setCommonRate(0.05)
    setMomentum(p.momentum)
    setSteps(p.steps)
    setIter(p.steps)
    setPlaying(false)
  }

  function chooseSurface(next: Surface) {
    if (next === surface) return
    setSurface(next)
    alter()
  }

  function pickStart(x: number, y: number) {
    setStart({ x, y })
    alter()
  }

  function toggleAlgorithm(id: AlgorithmId) {
    const on = selected.includes(id)
    if (on && selected.length === 1) return
    const next = ALGORITHMS.map((a) => a.id).filter((a) => (a === id ? !on : selected.includes(a)))
    setSelected(next)
    alter()
  }

  function changeRate(id: AlgorithmId, value: number) {
    if (common) {
      setCommonRate(value)
    } else {
      setRateMap((m) => ({ ...m, [id]: value }))
    }
    alter()
  }

  function toggleCommon() {
    if (!common) {
      const first = ALGORITHMS.find((a) => selected.includes(a.id))
      setCommonRate(first ? rateMap[first.id] : 0.05)
    }
    setCommon(!common)
    alter()
  }

  function changeCommonRate(value: number) {
    setCommonRate(value)
    alter()
  }

  function changeSteps(value: number) {
    const next = Math.min(300, Math.max(10, Math.round(value)))
    setSteps(next)
    setIter(next)
    setPlaying(false)
    setPreset('')
  }

  function changeMomentum(value: number) {
    setMomentum(value)
    alter()
  }

  function togglePlay() {
    if (playing) {
      setPlaying(false)
      return
    }
    if (iter >= steps) setIter(0)
    setPlaying(true)
  }

  function stepBack() {
    setPlaying(false)
    setIter((i) => Math.max(0, i - 1))
  }

  function stepForward() {
    setPlaying(false)
    setIter((i) => Math.min(steps, i + 1))
  }

  function resetIter() {
    setPlaying(false)
    setIter(0)
  }

  function scrubIter(value: number) {
    setPlaying(false)
    setIter(Math.min(steps, Math.max(0, value)))
  }

  function downloadCode() {
    if (!data) return
    download(new Blob([data.code], { type: 'text/x-python;charset=utf-8' }), 'L07-optimizers.py')
  }

  const runs = data?.runs
  const currentIter = Math.min(iter, steps)

  return (
    <div className="opt7">
      <div className="headline opt7-head">
        <h1>
          Сравнение оптимизаторов <span className="badge">L07</span>
        </h1>
        <div className="row actions opt7-links">
          <a className="secondary" href="#course/6/7">
            <BookOpen />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l07">
            <ListChecks />
            Упражнения
          </a>
          <a className="secondary" href="#lab/l07/training">
            <Brain />
            Обучение MNIST
          </a>
        </div>
      </div>

      <div className="opt7-layout">
        <section className="panel opt7-controls">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Настройки</h2>
            <button
              className="icon"
              title="Сбросить всё к пресету «Овраг»"
              aria-label="Сбросить всё"
              onClick={() => applyPreset(DEFAULT_PRESET)}
            >
              <RotateCcw size={17} />
            </button>
          </div>
          <div className="opt7-fields">
            <div className="opt7-group">
              <span className="opt7-label">Функция</span>
              <div className="opt7-seg" role="group" aria-label="Функция потерь">
                {SURFACE_IDS.map((id) => (
                  <button
                    key={id}
                    type="button"
                    className={surface === id ? 'on' : ''}
                    aria-pressed={surface === id}
                    title={SURFACES[id].note}
                    onClick={() => chooseSurface(id)}
                  >
                    {SHORT_SURFACE[id]}
                  </button>
                ))}
              </div>
              <small className="opt7-formula">
                {SURFACES[surface].formula} · минимум {SURFACES[surface].minLabel}
              </small>
            </div>

            <div className="opt7-group">
              <span className="opt7-label">Пресеты</span>
              <div className="opt7-presets">
                {PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    className={'opt7-chip' + (preset === p.id ? ' on' : '')}
                    aria-pressed={preset === p.id}
                    title={p.hint}
                    onClick={() => applyPreset(p)}
                  >
                    {p.title}
                  </button>
                ))}
              </div>
            </div>

            <div className="rule" />

            <div className="opt7-group">
              <div className="opt7-row-between">
                <span className="opt7-label">Алгоритмы и шаг η</span>
                <label className="opt7-common-toggle" title="Один шаг обучения для всех отмеченных методов">
                  <input type="checkbox" checked={common} onChange={toggleCommon} />
                  общий шаг
                </label>
              </div>
              {common && (
                <div className="opt7-common">
                  <div className="opt7-row-between">
                    <span>Шаг для всех</span>
                    <RateInput
                      value={commonRate}
                      onChange={changeCommonRate}
                      label="Общий шаг обучения"
                    />
                  </div>
                  <input
                    type="range"
                    aria-label="Общий шаг обучения"
                    min={0.001}
                    max={0.3}
                    step={0.001}
                    value={Math.min(0.3, Math.max(0.001, commonRate))}
                    style={track(Math.min(0.3, Math.max(0.001, commonRate)), 0.001, 0.3)}
                    onChange={(e) => changeCommonRate(+e.target.value)}
                  />
                </div>
              )}
              <div className="opt7-methods">
                {ALGORITHMS.map((a) => {
                  const on = selected.includes(a.id)
                  const value = common ? commonRate : rateMap[a.id]
                  return (
                    <div key={a.id} className={'opt7-method' + (on ? ' on' : '')}>
                      <label className="opt7-check" title={on ? 'Отключить алгоритм' : 'Включить алгоритм'}>
                        <input
                          type="checkbox"
                          checked={on}
                          disabled={on && selected.length === 1}
                          onChange={() => toggleAlgorithm(a.id)}
                        />
                        <i style={{ background: a.color }} />
                        <span>{a.name}</span>
                      </label>
                      <span className="opt7-rate-wrap">
                        <span>lr</span>
                        <RateInput
                          value={value}
                          disabled={!on}
                          onChange={(v) => changeRate(a.id, v)}
                          label={`Шаг обучения ${a.name}`}
                        />
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>

            <div className={'opt7-group' + (hasMomentum ? '' : ' opt7-muted')}>
              <div className="opt7-row-between">
                <span className="opt7-label">
                  Инерция β <small>Momentum и Nesterov</small>
                </span>
                <b className="opt7-val">{Math.min(0.99, Math.max(0.01, momentum)).toFixed(2).replace('.', ',')}</b>
              </div>
              <input
                type="range"
                aria-label="Коэффициент инерции β"
                min={0.01}
                max={0.99}
                step={0.01}
                value={momentum}
                disabled={!hasMomentum}
                style={track(momentum, 0.01, 0.99)}
                onChange={(e) => changeMomentum(+e.target.value)}
              />
              {!hasMomentum && <small className="opt7-hint">Включите Momentum или Nesterov, чтобы менять β.</small>}
            </div>

            <div className="opt7-group">
              <div className="opt7-row-between">
                <span className="opt7-label">Количество шагов</span>
                <b className="opt7-val">{steps}</b>
              </div>
              <input
                type="range"
                aria-label="Количество шагов"
                min={10}
                max={300}
                step={5}
                value={steps}
                style={track(steps, 10, 300)}
                onChange={(e) => changeSteps(+e.target.value)}
              />
            </div>

            <div className="opt7-startbox">
              <span>
                Старт: <b>({fmtCoord(start.x)}; {fmtCoord(start.y)})</b>
                <br />
                <small>Кликните по карте, чтобы изменить общую начальную точку.</small>
              </span>
            </div>
          </div>
        </section>

        <div className="opt7-main">
          <div className="opt7-stage">
            <section className="panel opt7-figure">
              <div className="opt7-fig-head">
                <div>
                  <h2>
                    {SURFACES[surface].title} <small>· {SURFACES[surface].note}</small>
                  </h2>
                  <small className="opt7-formula">{SURFACES[surface].formula}</small>
                </div>
                <span className={'opt7-state' + (pending ? ' busy' : '')}>
                  {pending ? (
                    <>
                      <LoaderCircle className="spin" size={15} />
                      Считаем…
                    </>
                  ) : (
                    'клик по карте — старт'
                  )}
                </span>
              </div>
              {error && (
                <div className="message error opt7-error" role="alert">
                  <span>{error}</span>
                  <button type="button" onClick={() => setNonce((n) => n + 1)}>
                    Повторить
                  </button>
                </div>
              )}
              <div className="opt7-plotwrap">
                <ContourMap surface={surface} runs={runs} iter={currentIter} start={start} onPick={pickStart} />
              </div>
              <div className="opt7-legend" aria-label="Обозначения">
                {ALGORITHMS.filter((a) => selected.includes(a.id)).map((a) => (
                  <span key={a.id}>
                    <i className="opt7-swatch" style={{ background: a.color }} />
                    {a.name}
                    <small>lr {fmtRate(rates[a.id] ?? rateMap[a.id])}</small>
                  </span>
                ))}
                <span>
                  <i className="opt7-swatch opt7-swatch-start" />
                  старт
                </span>
                <span>
                  <i className="opt7-swatch opt7-swatch-min" />
                  минимум
                </span>
              </div>
              <div className="opt7-transport">
                <div className="opt7-transport-btns">
                  <button type="button" className="primary opt7-play" onClick={togglePlay}>
                    {playing ? <Pause size={15} /> : <Play size={15} />}
                    {playing ? 'Пауза' : 'Старт'}
                  </button>
                  <button
                    type="button"
                    className="opt7-stepbtn"
                    title="Шаг назад"
                    aria-label="Шаг назад"
                    onClick={stepBack}
                    disabled={currentIter <= 0}
                  >
                    <StepBack size={16} />
                  </button>
                  <button
                    type="button"
                    className="opt7-stepbtn"
                    title="Шаг вперёд"
                    aria-label="Шаг вперёд"
                    onClick={stepForward}
                    disabled={currentIter >= steps}
                  >
                    <StepForward size={16} />
                  </button>
                  <button
                    type="button"
                    className="opt7-stepbtn"
                    title="Сброс итерации в начало"
                    aria-label="Сброс итерации в начало"
                    onClick={resetIter}
                    disabled={currentIter <= 0}
                  >
                    <RotateCcw size={15} />
                  </button>
                </div>
                <input
                  type="range"
                  aria-label="Итерация"
                  min={0}
                  max={steps}
                  step={1}
                  value={currentIter}
                  style={track(currentIter, 0, steps)}
                  onChange={(e) => scrubIter(+e.target.value)}
                />
                <b className="opt7-iter">
                  {currentIter} / {steps}
                </b>
              </div>
            </section>

            <div className="opt7-side">
              <section className="panel opt7-panel opt7-loss">
                <div className="opt7-panel-head">
                  <h2>Потери по итерациям</h2>
                  <small>лог. шкала</small>
                </div>
                <div className="opt7-loss-body">
                  <LossChart runs={runs} iter={currentIter} steps={steps} />
                </div>
              </section>

              <section className="panel opt7-panel opt7-current">
                <div className="opt7-panel-head">
                  <h2>Текущие значения</h2>
                  <small>
                    итерация {currentIter} / {steps}
                  </small>
                </div>
                {!data ? (
                  <div className="opt7-placeholder">
                    {pending ? 'Считаем траектории…' : 'Нет данных расчёта'}
                  </div>
                ) : (
                  <>
                    <div className="opt7-stats">
                      {data.runs.map((run) => {
                        const meta = ALG_BY_ID[run.method]
                        const state = runState(run, currentIter)
                        const status = state.status
                        return (
                          <div key={run.method} className={'opt7-stat ' + status}>
                            <div className="opt7-stat-top">
                              <i style={{ background: meta.color }} />
                              <b>{meta.name}</b>
                              <small>lr {fmtRate(run.rate)}</small>
                              {status !== 'ok' && (
                                <span className={'opt7-badge ' + status} title={STATUS_TITLE[status]}>
                                  {STATUS_BADGE[status]}
                                </span>
                              )}
                            </div>
                            <div className="opt7-stat-grid">
                              <span>
                                loss
                                <b title={String(state.point.loss)}>{fmtLoss(state.point.loss)}</b>
                              </span>
                              <span>
                                x
                                <b title={String(state.point.x)}>{fmtCoord(state.point.x)}</b>
                              </span>
                              <span>
                                y
                                <b title={String(state.point.y)}>{fmtCoord(state.point.y)}</b>
                              </span>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                    {data.runs.some((run) => runState(run, currentIter).status !== 'ok') && (
                      <small className="opt7-footnote">
                        {
                          '«Расходится» — следующая точка выходит за |x| или |y| > 1000, расчёт остановлен. «Вне графика» — точка за пределами области ±4,5.'
                        }
                      </small>
                    )}
                  </>
                )}
              </section>
            </div>
          </div>

          <section className="panel opt7-panel opt7-about">
            <div className="opt7-panel-head">
              <h2>Как работают алгоритмы</h2>
              <small>полный градиент из одной точки старта</small>
            </div>
            <p className="opt7-intro">
              Все методы стартуют из одной точки и на каждой итерации видят полный градиент функции. Меняйте
              старт кликом по карте и сравнивайте, кто быстрее идёт по дну оврага, кто тормозит и кого уводит за
              пределы. Ползунок итерации и кнопки шага показывают траектории по шагам, без новых запросов.
            </p>
            <div className="opt7-cards">
              {ALGORITHMS.map((a) => {
                const info = EXPLAIN[a.id]
                return (
                  <article key={a.id} className="opt7-card">
                    <div className="opt7-card-head">
                      <i style={{ background: a.color }} />
                      <h3>{a.name}</h3>
                      <span>{info.tag}</span>
                    </div>
                    <code>{info.rule}</code>
                    <p>{info.text}</p>
                  </article>
                )
              })}
            </div>
          </section>

          <section className="panel opt7-panel opt7-code">
            <div className="opt7-code-head">
              <div>
                <Code2 size={18} />
                <h2>Код Python</h2>
                <small>torch.optim · полный градиент</small>
              </div>
              <div className="opt7-code-actions">
                <button
                  type="button"
                  className="secondary opt7-smallbtn"
                  disabled={!data}
                  aria-expanded={showCode}
                  onClick={() => setShowCode((s) => !s)}
                >
                  {showCode ? <EyeOff size={15} /> : <Eye size={15} />}
                  {showCode ? 'Скрыть' : 'Показать'}
                </button>
                <button type="button" className="primary opt7-smallbtn" disabled={!data} onClick={downloadCode}>
                  <Download size={15} />
                  Скачать .py
                </button>
              </div>
            </div>
            {showCode &&
              (data ? (
                <pre className="opt7-pre" tabIndex={0}>
                  {data.code}
                </pre>
              ) : (
                <div className="opt7-placeholder">Код появится после расчёта.</div>
              ))}
          </section>
        </div>
      </div>
    </div>
  )
}
