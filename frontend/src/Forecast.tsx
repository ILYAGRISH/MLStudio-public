import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  BookOpen,
  Check,
  CircleCheck,
  CircleHelp,
  Code,
  Copy,
  Dices,
  Download,
  FlaskConical,
  History,
  Info,
  Layers,
  LoaderCircle,
  Lock,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Square,
  TestTube,
  TrendingUp,
  TriangleAlert,
  X,
} from 'lucide-react'
import { api, download } from './api'
import {
  HistoryChart,
  MonthChart,
  type ChartBand,
  type ChartLine,
  type ForecastBusy,
  type ForecastCell,
  type ForecastConfig,
  type ForecastHidden,
  type ForecastResult,
  type ForecastRun,
  type ForecastState,
  type ForecastWindow,
  type HistoryPoint,
  type RunStatus,
  type TestResult,
  type ValidationResult,
} from './ForecastCharts'
import {
  RUN_TOOLS,
  RunNotFound,
  currentRunRequest,
  resolveRequestedRun,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './forecast.css'

const CELLS: ForecastCell[] = ['rnn', 'gru', 'lstm']
const HIDDEN_OPTIONS: ForecastHidden[] = [4, 8, 16, 32, 64]
const WINDOW_OPTIONS: ForecastWindow[] = [3, 6, 12, 18, 24]
const STATUSES: RunStatus[] = ['running', 'testing', 'done', 'error', 'cancelled']
const DEFAULT_CFG: ForecastConfig = {
  architecture: 'forecast',
  cell: 'rnn',
  hidden: 16,
  window: 12,
  epochs: 100,
  rate: 0.01,
  seed: 42,
  log: true,
  detrend: true,
}
const CELL_LABELS: Record<ForecastCell, string> = { rnn: 'RNN', gru: 'GRU', lstm: 'LSTM' }
const STATUS_LABELS: Record<RunStatus, string> = {
  running: 'Обучается',
  testing: 'Тестируется',
  done: 'Готово',
  error: 'Ошибка',
  cancelled: 'Остановлен',
}

type Visibility = { fact: boolean; forced: boolean; rolling: boolean; seasonal: boolean }
type VisKey = keyof Visibility
const LEGEND: { key: VisKey; label: string; color: string; dash?: string }[] = [
  { key: 'fact', label: 'Факт', color: '#1c2033' },
  { key: 'forced', label: 'Одношаговый (реальное прошлое)', color: '#6847ee', dash: '6 4' },
  { key: 'rolling', label: 'Рекурсивный (своё прошлое)', color: '#0e9f86' },
  { key: 'seasonal', label: 'Сезонный наивный', color: '#e08a2e', dash: '2 4' },
]

const failure = (e: unknown) =>
  e instanceof Error && e.message ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'
const idLabel = (id: string) => '#' + (id.length > 10 ? id.slice(0, 10) + '…' : id)
const formatInt = (value: number) => (Number.isFinite(value) ? Math.round(value).toLocaleString('ru-RU') : '—')
const formatRmse = (value: number | null | undefined) =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toLocaleString('ru-RU', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
    : '—'
const formatRate = (value: number) =>
  Number.isFinite(value) ? String(Number(value.toPrecision(4))).replace('.', ',') : '—'
const formatPct = (value: number) => value.toFixed(1).replace('.', ',')
function formatDate(iso: string) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
function configLine(c: ForecastConfig) {
  return [
    CELL_LABELS[c.cell] ?? c.cell,
    `скрытых ${c.hidden}`,
    `окно ${c.window}`,
    `${formatInt(c.epochs)} эпох`,
    `lr ${formatRate(c.rate)}`,
    `seed ${c.seed}`,
    c.log ? 'log1p' : 'без log1p',
    c.detrend ? 'тренд вычитается' : 'без вычитания тренда',
  ].join(' · ')
}
function compareLabel(rolling: number, seasonal: number) {
  if (!Number.isFinite(rolling) || !Number.isFinite(seasonal) || seasonal <= 0)
    return 'сравнение с сезонным недоступно'
  const pct = ((seasonal - rolling) / seasonal) * 100
  if (Math.abs(pct) < 0.05) return 'на уровне сезонного наивного'
  return pct > 0 ? `лучше сезонного на ${formatPct(pct)}%` : `хуже сезонного на ${formatPct(-pct)}%`
}

function numList(value: unknown): number[] {
  if (!Array.isArray(value)) return []
  return value.map((item) => (typeof item === 'number' && Number.isFinite(item) ? item : NaN))
}

function normalizeConfig(raw: Partial<ForecastConfig> | null | undefined): ForecastConfig {
  const c = raw ?? {}
  return {
    architecture: 'forecast',
    cell: CELLS.includes(c.cell as ForecastCell) ? (c.cell as ForecastCell) : DEFAULT_CFG.cell,
    hidden: HIDDEN_OPTIONS.includes(c.hidden as ForecastHidden) ? (c.hidden as ForecastHidden) : DEFAULT_CFG.hidden,
    window: WINDOW_OPTIONS.includes(c.window as ForecastWindow) ? (c.window as ForecastWindow) : DEFAULT_CFG.window,
    epochs: typeof c.epochs === 'number' && Number.isFinite(c.epochs) ? c.epochs : DEFAULT_CFG.epochs,
    rate: typeof c.rate === 'number' && Number.isFinite(c.rate) ? c.rate : DEFAULT_CFG.rate,
    seed: typeof c.seed === 'number' && Number.isFinite(c.seed) ? c.seed : DEFAULT_CFG.seed,
    log: typeof c.log === 'boolean' ? c.log : DEFAULT_CFG.log,
    detrend: typeof c.detrend === 'boolean' ? c.detrend : DEFAULT_CFG.detrend,
  }
}

function normalizeResult(raw: Partial<ForecastResult>): ForecastResult {
  const rv = (raw.validation && typeof raw.validation === 'object' ? raw.validation : {}) as Partial<ValidationResult>
  const rt = raw.test && typeof raw.test === 'object' ? (raw.test as Partial<TestResult>) : null
  const history: HistoryPoint[] = Array.isArray(raw.history)
    ? raw.history
        .filter((p): p is HistoryPoint => Boolean(p) && typeof p === 'object')
        .map((p) => ({
          epoch: typeof p.epoch === 'number' && Number.isFinite(p.epoch) ? p.epoch : 0,
          train_loss: typeof p.train_loss === 'number' ? p.train_loss : NaN,
          val_rmse: typeof p.val_rmse === 'number' ? p.val_rmse : NaN,
        }))
    : []
  return {
    device: 'cpu',
    history,
    best_epoch: typeof raw.best_epoch === 'number' && Number.isFinite(raw.best_epoch) ? raw.best_epoch : 0,
    params: typeof raw.params === 'number' && Number.isFinite(raw.params) ? raw.params : 0,
    validation: {
      actual: numList(rv.actual),
      forced: numList(rv.forced),
      rolling: numList(rv.rolling),
      seasonal: numList(rv.seasonal),
      forced_rmse: typeof rv.forced_rmse === 'number' ? rv.forced_rmse : NaN,
      rolling_rmse: typeof rv.rolling_rmse === 'number' ? rv.rolling_rmse : NaN,
      seasonal_rmse: typeof rv.seasonal_rmse === 'number' ? rv.seasonal_rmse : NaN,
    },
    test: rt
      ? {
          actual: numList(rt.actual),
          rolling: numList(rt.rolling),
          seasonal: numList(rt.seasonal),
          rolling_rmse: typeof rt.rolling_rmse === 'number' ? rt.rolling_rmse : NaN,
          seasonal_rmse: typeof rt.seasonal_rmse === 'number' ? rt.seasonal_rmse : NaN,
        }
      : null,
  }
}

function normalizeRun(raw: unknown): ForecastRun | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  const rawCfg = (r.config && typeof r.config === 'object' ? r.config : {}) as Partial<ForecastConfig> & {
    architecture?: string
  }
  if (rawCfg.architecture && rawCfg.architecture !== 'forecast') return null
  const id = typeof r.id === 'string' || typeof r.id === 'number' ? String(r.id) : ''
  if (!id) return null
  const status = STATUSES.includes(r.status as RunStatus) ? (r.status as RunStatus) : 'error'
  const rawResult = r.result && typeof r.result === 'object' ? (r.result as Partial<ForecastResult>) : null
  return {
    id,
    config: normalizeConfig(rawCfg),
    created: typeof r.created === 'string' ? r.created : '',
    status,
    error: typeof r.error === 'string' ? r.error : '',
    checkpoint: Boolean(r.checkpoint),
    result: rawResult ? normalizeResult(rawResult) : null,
  }
}

function normalizeState(raw: unknown): ForecastState {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const busyRaw = r.busy && typeof r.busy === 'object' ? (r.busy as Partial<ForecastBusy>) : null
  const busy =
    busyRaw && typeof busyRaw.href === 'string' && typeof busyRaw.title === 'string'
      ? { href: busyRaw.href, title: busyRaw.title }
      : null
  return {
    ready: Boolean(r.ready),
    reason: typeof r.reason === 'string' ? r.reason : '',
    series: numList(r.series),
    busy,
    runs: Array.isArray(r.runs) ? r.runs.map(normalizeRun).filter((run): run is ForecastRun => run !== null) : [],
  }
}

function validateConfig(c: ForecastConfig): string {
  if (!CELLS.includes(c.cell)) return 'Выберите тип ячейки: RNN, GRU или LSTM.'
  if (!HIDDEN_OPTIONS.includes(c.hidden)) return 'Число скрытых нейронов: 4, 8, 16, 32 или 64.'
  if (!WINDOW_OPTIONS.includes(c.window)) return 'Длина окна: 3, 6, 12, 18 или 24 месяца.'
  if (!Number.isInteger(c.epochs) || c.epochs < 1 || c.epochs > 500)
    return 'Число эпох должно быть целым от 1 до 500.'
  if (!Number.isFinite(c.rate) || c.rate < 0.0001 || c.rate > 0.1)
    return 'Скорость обучения должна быть числом от 0,0001 до 0,1.'
  if (!Number.isInteger(c.seed) || c.seed < 0 || c.seed > 1000000)
    return 'Seed должен быть целым числом от 0 до 1 000 000.'
  return ''
}

function StatusPill({ status }: { status: RunStatus }) {
  const spinning = status === 'running' || status === 'testing'
  const Icon = spinning ? LoaderCircle : status === 'done' ? CircleCheck : status === 'error' ? TriangleAlert : Square
  return (
    <span className={`fc9-status is-${status}`}>
      <Icon size={12} className={spinning ? 'spin' : undefined} />
      {STATUS_LABELS[status]}
    </span>
  )
}

function MetricCard({
  tone,
  label,
  value,
  hint,
  badge,
}: {
  tone: 'rolling' | 'forced' | 'seasonal'
  label: string
  value: string
  hint: string
  badge?: string
}) {
  return (
    <div className={`fc9-metric is-${tone}`}>
      <div className="fc9-metric-top">
        <span>{label}</span>
        {badge && <em>{badge}</em>}
      </div>
      <div className="fc9-metric-val">
        {value}
        {value !== '—' && <small>тыс.</small>}
      </div>
      <small className="fc9-metric-hint">{hint}</small>
    </div>
  )
}

export default function Forecast(_props: { route?: string } = {}) {
  const [state, setState] = useState<ForecastState | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [actionError, setActionError] = useState('')
  const [notice, setNotice] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [pending, setPending] = useState('')
  const [cfg, setCfg] = useState<ForecastConfig>(DEFAULT_CFG)
  const [visibility, setVisibility] = useState<Visibility>({ fact: true, forced: true, rolling: true, seasonal: true })
  const [sortMode, setSortMode] = useState<'new' | 'rmse'>('new')
  const [confirmRun, setConfirmRun] = useState<ForecastRun | null>(null)
  const [code, setCode] = useState('')
  const [codeOpen, setCodeOpen] = useState(false)
  const [copied, setCopied] = useState<'' | 'ok' | 'err'>('')
  const seq = useRef(0)
  const copyTimer = useRef<number | null>(null)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(RUN_TOOLS.l09forecast)

  const load = useCallback(async (silent = false) => {
    const ticket = ++seq.current
    try {
      const raw = await api<ForecastState>('forecast')
      if (ticket !== seq.current) return
      const next = normalizeState(raw)
      setState(next)
      setInitialError('')
      setSyncError('')
      const request = currentRunRequest()
      setSelectedId((current) => {
        if (request.hasRunParam) return resolveRequestedRun(next.runs, request.requestedId)?.id ?? null
        if (current && next.runs.some((run) => run.id === current)) return current
        const active = next.runs.find((run) => run.status === 'running' || run.status === 'testing')
        if (active) return active.id
        const best = next.runs
          .filter((run) => run.result && Number.isFinite(run.result.validation.rolling_rmse))
          .sort((a, b) => a.result!.validation.rolling_rmse - b.result!.validation.rolling_rmse)[0]
        return best?.id ?? next.runs[0]?.id ?? null
      })
    } catch (e) {
      if (ticket !== seq.current) return
      if (silent) setSyncError(failure(e))
      else setInitialError(failure(e))
    } finally {
      if (ticket === seq.current) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load(false)
    return () => {
      seq.current++
      if (copyTimer.current) window.clearTimeout(copyTimer.current)
    }
  }, [load])

  const activeRun = state?.runs.find((run) => run.status === 'running' || run.status === 'testing') ?? null
  const activeId = activeRun?.id ?? null
  const busyElsewhere = Boolean(state?.busy)

  useEffect(() => {
    if ((!activeId && !busyElsewhere) || pending) return
    const timer = window.setInterval(() => void load(true), activeId ? 1500 : 2500)
    return () => window.clearInterval(timer)
  }, [activeId, busyElsewhere, pending, load])

  useEffect(() => {
    if (!codeOpen && !confirmRun) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setCodeOpen(false)
        setConfirmRun(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [codeOpen, confirmRun])

  const runs = state?.runs ?? []
  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const selected = explicitRun
    ? (requestedRun ?? null)
    : (runs.find((run) => run.id === selectedId) ?? null)
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const series = state?.series ?? []
  const actual = series.slice(0, 120)
  const selectedResult = selected?.result ?? null
  const validation = selectedResult?.validation ?? null
  const test = selectedResult?.test ?? null

  let bestId: string | null = null
  let bestRmse = Infinity
  for (const run of runs) {
    const value = run.result?.validation.rolling_rmse
    if (typeof value === 'number' && Number.isFinite(value) && value < bestRmse) {
      bestRmse = value
      bestId = run.id
    }
  }

  const sortedRuns = [...runs].sort((a, b) => {
    if (sortMode === 'rmse') {
      const av = a.result?.validation.rolling_rmse
      const bv = b.result?.validation.rolling_rmse
      const aok = typeof av === 'number' && Number.isFinite(av)
      const bok = typeof bv === 'number' && Number.isFinite(bv)
      if (aok && bok && av !== bv) return av - bv
      if (aok !== bok) return aok ? -1 : 1
    }
    const at = Date.parse(a.created)
    const bt = Date.parse(b.created)
    if (Number.isFinite(at) && Number.isFinite(bt) && at !== bt) return bt - at
    return 0
  })

  const history = selectedResult?.history ?? []
  const ready = Boolean(state?.ready)
  const busy = pending !== ''
  const tested = Boolean(test)
  const isActiveSelected = selected?.status === 'running' || selected?.status === 'testing'
  const actionBlocked = busy || Boolean(activeRun) || busyElsewhere || !ready
  const startDisabled = actionBlocked
  const canResume = Boolean(selected && selected.checkpoint && !tested && !isActiveSelected)
  const canTest = Boolean(selected?.checkpoint && selectedResult && !tested && !isActiveSelected)
  const canCancel = Boolean(selected && isActiveSelected)

  let blockReason = ''
  if (!ready) blockReason = state?.reason ? `Обучение недоступно: ${state.reason}` : 'Обучение недоступно: сервер не готов.'
  else if (state?.busy) blockReason = `Сейчас занято: идёт запуск в ${state.busy.title}.`
  else if (activeRun)
    blockReason = `Идёт ${activeRun.status === 'testing' ? 'тестирование' : 'обучение'} запуска ${idLabel(activeRun.id)} — дождитесь завершения или отмените его.`
  else if (busy) blockReason = 'Выполняется запрос…'

  let lockHint = ''
  if (selected) {
    if (tested)
      lockHint = 'Финальный тест уже выполнен: продолжение обучения и повторный тест для этого запуска заблокированы.'
    else if (isActiveSelected) lockHint = 'Запуск выполняется: дождитесь завершения или отмените его.'
    else if (!selected.checkpoint || !selectedResult)
      lockHint = 'Для финального теста нужны сохранённые веса и результаты валидации.'
    else
      lockHint =
        'Продолжение добавит эпохи с последних сохранённых весов. Финальный тест выполняется один раз и блокирует обучение.'
  }

  const update = (patch: Partial<ForecastConfig>) => setCfg((current) => ({ ...current, ...patch }))
  const toggleVis = (key: VisKey) => setVisibility((current) => ({ ...current, [key]: !current[key] }))
  const selectRun = (id: string) => {
    setSelectedId(id)
    runNav.selectRun(id)
    setActionError('')
    setNotice('')
  }
  const randomSeed = () => update({ seed: Math.floor(Math.random() * 1000001) })

  async function act(kind: 'create' | 'resume' | 'test' | 'cancel', run?: ForecastRun) {
    if (pending) return
    if (kind === 'create') {
      const problem = validateConfig(cfg)
      if (problem) {
        setActionError(problem)
        return
      }
    }
    if (kind !== 'create' && !run) return
    seq.current++
    setPending(kind === 'create' ? 'create' : `${kind}:${run!.id}`)
    setActionError('')
    setNotice('')
    let label = run ? idLabel(run.id) : ''
    try {
      const result =
        kind === 'create'
          ? await api<ForecastRun>('neural', cfg)
          : await api<ForecastRun>(`neural/${encodeURIComponent(run!.id)}/${kind}`, {})
      const normalized = normalizeRun(result)
      if (normalized) {
        label = idLabel(normalized.id)
        setState((prev) => {
          if (!prev) return prev
          const exists = prev.runs.some((item) => item.id === normalized.id)
          const nextRuns =
            kind === 'create' && !exists
              ? [normalized, ...prev.runs]
              : prev.runs.map((item) => (item.id === normalized.id ? normalized : item))
          return { ...prev, runs: nextRuns }
        })
        setSelectedId(normalized.id)
        runNav.selectRun(normalized.id)
      }
      if (kind === 'create') setNotice(`Новый запуск ${label} создан и поставлен в обучение.`)
      else if (kind === 'resume') setNotice(`Обучение запуска ${label} продолжено с последних сохранённых весов.`)
      else if (kind === 'cancel') setNotice(`Запуск ${label} остановлен.`)
      else setNotice(`Финальный тест запуска ${label} запущен: 24 скрытых месяца 1959–1960.`)
      await load(true)
    } catch (e) {
      setActionError(failure(e))
      await load(true)
    } finally {
      setPending('')
    }
  }

  async function loadCode(mode: 'show' | 'download') {
    if (pending) return
    const problem = validateConfig(cfg)
    if (problem) {
      setActionError(problem)
      return
    }
    setPending(mode === 'show' ? 'code' : 'download')
    setActionError('')
    setNotice('')
    try {
      const response = await api<{ code: string }>('neural/code', cfg)
      if (!response || typeof response.code !== 'string') throw new Error('Сервер не вернул код модели.')
      if (mode === 'show') {
        setCode(response.code)
        setCopied('')
        setCodeOpen(true)
      } else {
        download(new Blob([response.code], { type: 'text/x-python;charset=utf-8' }), 'forecast.py')
        setNotice('Файл forecast.py скачан.')
      }
    } catch (e) {
      setActionError(failure(e))
    } finally {
      setPending('')
    }
  }

  async function copyCode() {
    try {
      await navigator.clipboard.writeText(code)
      setCopied('ok')
      if (copyTimer.current) window.clearTimeout(copyTimer.current)
      copyTimer.current = window.setTimeout(() => setCopied(''), 2000)
    } catch {
      setCopied('err')
    }
  }

  function confirmFinalTest() {
    const run = confirmRun
    setConfirmRun(null)
    if (run) void act('test', run)
  }

  const headline = (
    <div className="headline fc9-headline">
      <div>
        <h1>
          Прогноз пассажиропотока <span className="badge">L09 · AirPassengers</span>
        </h1>
        <p className="fc9-lead">
          Сравните RNN, GRU и LSTM на ежемесячных данных AirPassengers. Модель учится на 1949–1955 годах,
          проверяется на 1956–1958 годах. Данные 1959–1960 годов оставлены для финального теста.
        </p>
      </div>
      <div className="row actions fc9-links">
        <a className="secondary" href="#lab/l09">
          <FlaskConical />
          Ячейки RNN
        </a>
        <a className="secondary" href="#course/8/2">
          <BookOpen />
          Теория
        </a>
        <a className="secondary" href="#course/exercises/l09">
          <CircleCheck />
          Упражнения
        </a>
      </div>
    </div>
  )

  if (!state) {
    return (
      <div className="fc9-page">
        {headline}
        {initialError ? (
          <RunNotFound
            kind="error"
            runId={runNav.requestedId}
            error={initialError}
            journalHref={journalHref}
            labHref={runNav.labHref}
            onRetry={() => {
              setInitialError('')
              setLoading(true)
              void load(false)
            }}
          />
        ) : (
          <div className="panel fc9-loading">
            <LoaderCircle className="spin" size={22} />
            <span>Загружаем ряд AirPassengers…</span>
          </div>
        )}
      </div>
    )
  }

  /* ---------- линии графиков ---------- */
  const mainLines: ChartLine[] = []
  if (visibility.fact) {
    if (actual.length)
      mainLines.push({ key: 'actual', label: 'Факт', color: '#1c2033', width: 2.3, start: 0, values: actual, area: true })
    if (test && test.actual.length)
      mainLines.push({
        key: 'test-actual',
        label: 'Факт · тест',
        color: '#1c2033',
        width: 2.3,
        start: 120,
        values: test.actual,
      })
  }
  if (validation) {
    if (visibility.forced)
      mainLines.push({
        key: 'forced',
        label: 'Одношаговый',
        color: '#6847ee',
        width: 2.1,
        dash: '6 4',
        start: 84,
        values: validation.forced,
      })
    if (visibility.rolling)
      mainLines.push({
        key: 'rolling',
        label: 'Рекурсивный',
        color: '#0e9f86',
        width: 2.3,
        start: 84,
        values: validation.rolling,
      })
    if (visibility.seasonal)
      mainLines.push({
        key: 'seasonal',
        label: 'Сезонный наивный',
        color: '#e08a2e',
        width: 2,
        dash: '2 4',
        start: 84,
        values: validation.seasonal,
      })
  }
  if (test) {
    if (visibility.rolling && test.rolling.length)
      mainLines.push({
        key: 'test-rolling',
        label: 'Рекурсивный · тест',
        color: '#0e9f86',
        width: 2.3,
        start: 120,
        values: test.rolling,
      })
    if (visibility.seasonal && test.seasonal.length)
      mainLines.push({
        key: 'test-seasonal',
        label: 'Сезонный · тест',
        color: '#e08a2e',
        width: 2,
        dash: '2 4',
        start: 120,
        values: test.seasonal,
      })
  }

  const mainBands: ChartBand[] = [
    { from: 0, to: 84, label: 'Обучение', short: 'Обучение', sub: '84 мес · 1949–1955', tone: 'train' },
    { from: 84, to: 120, label: 'Валидация', short: 'Валид.', sub: '36 мес · 1956–1958', tone: 'val' },
    {
      from: 120,
      to: 144,
      label: test ? 'Тест' : 'Тест · 24 мес',
      short: 'Тест',
      sub: test ? '24 мес · 1959–1960' : 'скрыт до теста',
      tone: test ? 'test' : 'locked',
    },
  ]

  const mainNote = (month: number): string | null => {
    if (month >= 120) {
      if (!test) return 'Тест 1959–1960 скрыт до финального теста.'
      if (!visibility.rolling && !visibility.seasonal) return 'Прогнозы теста скрыты переключателями рядов.'
      return null
    }
    if (month >= 84 && !validation) return 'Прогноз появится после обучения модели.'
    return null
  }

  /* ---------- валидация ---------- */
  const valActual = validation && validation.actual.length ? validation.actual : actual.slice(84, 120)
  const valLines: ChartLine[] = []
  if (validation) {
    if (visibility.fact)
      valLines.push({ key: 'val-actual', label: 'Факт', color: '#1c2033', width: 2.3, start: 84, values: valActual, area: true })
    if (visibility.forced)
      valLines.push({
        key: 'val-forced',
        label: 'Одношаговый',
        color: '#6847ee',
        width: 2.1,
        dash: '6 4',
        start: 84,
        values: validation.forced,
      })
    if (visibility.rolling)
      valLines.push({
        key: 'val-rolling',
        label: 'Рекурсивный',
        color: '#0e9f86',
        width: 2.3,
        start: 84,
        values: validation.rolling,
      })
    if (visibility.seasonal)
      valLines.push({
        key: 'val-seasonal',
        label: 'Сезонный наивный',
        color: '#e08a2e',
        width: 2,
        dash: '2 4',
        start: 84,
        values: validation.seasonal,
      })
  }

  const testLines: ChartLine[] = []
  if (test) {
    if (visibility.fact)
      testLines.push({
        key: 'test-actual',
        label: 'Факт · тест',
        color: '#1c2033',
        width: 2.3,
        start: 120,
        values: test.actual,
        area: true,
      })
    if (visibility.rolling)
      testLines.push({
        key: 'test-rolling',
        label: 'Рекурсивный',
        color: '#0e9f86',
        width: 2.3,
        start: 120,
        values: test.rolling,
      })
    if (visibility.seasonal)
      testLines.push({
        key: 'test-seasonal',
        label: 'Сезонный наивный',
        color: '#e08a2e',
        width: 2,
        dash: '2 4',
        start: 120,
        values: test.seasonal,
      })
  }

  const maxEpoch = history.reduce((max, point) => Math.max(max, point.epoch), 0)
  const pResume = selected ? pending === `resume:${selected.id}` : false
  const pTest = selected ? pending === `test:${selected.id}` : false
  const pCancel = selected ? pending === `cancel:${selected.id}` : false
  const pActiveCancel = activeRun ? pending === `cancel:${activeRun.id}` : false
  const epochValue = Number.isFinite(cfg.epochs) ? Math.min(500, Math.max(1, Math.round(cfg.epochs))) : DEFAULT_CFG.epochs

  return (
    <div className="fc9-page">
      {headline}

      {syncError && (
        <div className="fc9-alert warning" role="status">
          <TriangleAlert size={17} />
          <div>
            <b>Не удалось обновить состояние</b>
            <small>{syncError}</small>
          </div>
          <button type="button" className="secondary fc9-btn-sm" onClick={() => void load(true)} disabled={busy}>
            <RefreshCw size={14} />
            Повторить
          </button>
        </div>
      )}
      {actionError && (
        <div className="fc9-alert error" role="alert">
          <TriangleAlert size={17} />
          <div>
            <b>Действие не выполнено</b>
            <small>{actionError}</small>
          </div>
          <button
            type="button"
            className="fc9-icon-btn fc9-alert-x"
            aria-label="Скрыть сообщение"
            onClick={() => setActionError('')}
          >
            <X size={15} />
          </button>
        </div>
      )}
      {notice && (
        <div className="fc9-alert success" role="status">
          <CircleCheck size={17} />
          <div>
            <small>{notice}</small>
          </div>
          <button
            type="button"
            className="fc9-icon-btn fc9-alert-x"
            aria-label="Скрыть уведомление"
            onClick={() => setNotice('')}
          >
            <X size={15} />
          </button>
        </div>
      )}
      {!ready && (
        <div className="fc9-alert warning" role="status">
          <TriangleAlert size={17} />
          <div>
            <b>Обучение пока недоступно</b>
            <small>{state.reason || 'Сервер не готов к запуску прогнозов.'}</small>
          </div>
        </div>
      )}
      {state.busy && (
        <div className="fc9-alert info" role="status">
          <Info size={17} />
          <div>
            <b>Сейчас идёт запуск в {state.busy.title}</b>
            <small>
              Одновременно может идти только один учебный запуск. Обучение, продолжение и тест здесь заблокированы;
              состояние обновляется автоматически.
            </small>
          </div>
          <a className="fc9-alert-link" href={state.busy.href}>
            Перейти в {state.busy.title} <ArrowRight size={14} />
          </a>
        </div>
      )}
      {activeRun && (
        <div className="fc9-alert progress" role="status">
          <LoaderCircle size={17} className="spin" />
          <div>
            <b>
              {activeRun.status === 'testing' ? 'Идёт финальное тестирование' : 'Идёт обучение'} запуска{' '}
              {idLabel(activeRun.id)}…
            </b>
            <small>
              {activeRun.status === 'testing'
                ? 'Выполняется рекурсивный прогноз на 24 скрытых месяца 1959–1960.'
                : `Эпохи: ${formatInt(activeRun.config.epochs)} · ${configLine(activeRun.config)}. Страница обновляется автоматически.`}
            </small>
          </div>
          <button
            type="button"
            className="secondary fc9-btn-sm"
            onClick={() => void act('cancel', activeRun)}
            disabled={busy}
          >
            {pActiveCancel ? <LoaderCircle size={14} className="spin" /> : <Square size={14} />}
            Отменить запуск
          </button>
        </div>
      )}

      {/* ---------- главный график ---------- */}
      <section className="panel fc9-chart-panel">
        <div className="fc9-panel-head">
          <div>
            <h2>
              <TrendingUp size={18} />
              Прогноз и факт <span className="fc9-unit">тыс. пассажиров</span>
            </h2>
            <div className="fc9-sub">
              {selected ? (
                <>
                  Выбранный запуск <b>{idLabel(selected.id)}</b> · {configLine(selected.config)}
                </>
              ) : (
                <>Выбранного запуска нет — показан только факт 1949–1958. Обучите модель или выберите запуск в журнале.</>
              )}
            </div>
          </div>
          <span className={`fc9-tag ${selected ? 'is-selected' : ''}`}>
            {selected ? <Check size={13} /> : <TrendingUp size={13} />}
            {selected ? 'Выбранный запуск' : 'Только факт'}
          </span>
        </div>
        <div className="fc9-legend" role="group" aria-label="Видимость рядов на графике">
          {LEGEND.map((item) => {
            const on = visibility[item.key]
            const available = item.key === 'fact' || Boolean(validation)
            return (
              <button
                key={item.key}
                type="button"
                className={`fc9-legend-btn ${on && available ? '' : 'is-off'}`}
                aria-pressed={on}
                disabled={!available}
                title={available ? 'Нажмите, чтобы скрыть или показать ряд' : 'Ряд появится после обучения модели'}
                onClick={() => toggleVis(item.key)}
              >
                <svg className="fc9-swatch" viewBox="0 0 26 8" aria-hidden="true">
                  <line
                    x1="1"
                    y1="4"
                    x2="25"
                    y2="4"
                    stroke={item.color}
                    strokeWidth="2.4"
                    strokeDasharray={item.dash}
                    strokeLinecap="round"
                  />
                </svg>
                {item.label}
              </button>
            )
          })}
        </div>
        <div className="fc9-chart-wrap">
          <MonthChart
            lines={mainLines}
            start={0}
            end={143}
            height={400}
            bands={mainBands}
            yLabel="тыс. пассажиров"
            note={mainNote}
            emptyText="Нет видимых рядов"
          />
        </div>
        <p className="fc9-chart-note">
          Наведите курсор или коснитесь графика, чтобы увидеть значения за месяц.{' '}
          {test ? 'За 1959–1960 годы показан результат финального теста.' : 'Данные 1959–1960 годов скрыты до финального теста.'}
        </p>
      </section>

      <div className="fc9-layout">
        {/* ---------- новый запуск ---------- */}
        <div className="fc9-side">
          <section className="panel fc9-form-panel">
            <div className="fc9-panel-head">
              <div>
                <h2>
                  <SlidersHorizontal size={18} />
                  Новый запуск
                </h2>
              </div>
              <div className="fc9-form-tools">
                <button
                  type="button"
                  className="fc9-reset"
                  onClick={() => {
                    setCfg(DEFAULT_CFG)
                    setActionError('')
                  }}
                >
                  <RotateCcw size={13} />
                  Сбросить
                </button>
              </div>
            </div>
            <form
              className="fc9-form"
              onSubmit={(e) => {
                e.preventDefault()
                void act('create')
              }}
            >
              <div className="fc9-field">
                <div className="fc9-label">
                  <span>Ячейка</span>
                  <small>однослойная</small>
                </div>
                <div className="fc9-seg" role="group" aria-label="Тип ячейки">
                  {CELLS.map((cell) => (
                    <button
                      key={cell}
                      type="button"
                      className={cfg.cell === cell ? 'is-active' : ''}
                      aria-pressed={cfg.cell === cell}
                      onClick={() => update({ cell })}
                    >
                      {CELL_LABELS[cell]}
                    </button>
                  ))}
                </div>
              </div>

              <div className="fc9-field">
                <div className="fc9-label">
                  <span>Скрытых нейронов</span>
                  <small>hidden</small>
                </div>
                <div className="fc9-seg" role="group" aria-label="Число скрытых нейронов">
                  {HIDDEN_OPTIONS.map((hidden) => (
                    <button
                      key={hidden}
                      type="button"
                      className={cfg.hidden === hidden ? 'is-active' : ''}
                      aria-pressed={cfg.hidden === hidden}
                      onClick={() => update({ hidden })}
                    >
                      {hidden}
                    </button>
                  ))}
                </div>
              </div>

              <div className="fc9-field">
                <div className="fc9-label">
                  <span>Окно прошлых месяцев</span>
                  <small>вход модели</small>
                </div>
                <div className="fc9-seg" role="group" aria-label="Длина окна">
                  {WINDOW_OPTIONS.map((w) => (
                    <button
                      key={w}
                      type="button"
                      className={cfg.window === w ? 'is-active' : ''}
                      aria-pressed={cfg.window === w}
                      onClick={() => update({ window: w })}
                    >
                      {w}
                    </button>
                  ))}
                </div>
              </div>

              <div className="fc9-field">
                <div className="fc9-epochs">
                  <label className="fc9-label" htmlFor="fc9-epochs-range">
                    <span>Эпохи обучения</span>
                    <small>1–500</small>
                  </label>
                  <div className="fc9-epochs-row">
                    <input
                      id="fc9-epochs-range"
                      type="range"
                      min={1}
                      max={500}
                      step={1}
                      value={epochValue}
                      onChange={(e) => update({ epochs: Number(e.target.value) })}
                    />
                    <input
                      className="fc9-input fc9-num"
                      type="number"
                      min={1}
                      max={500}
                      step={1}
                      value={Number.isFinite(cfg.epochs) ? String(cfg.epochs) : ''}
                      aria-label="Эпохи обучения, число"
                      onChange={(e) => update({ epochs: e.target.value === '' ? NaN : Number(e.target.value) })}
                      onBlur={() => {
                        if (!Number.isFinite(cfg.epochs)) update({ epochs: DEFAULT_CFG.epochs })
                      }}
                    />
                  </div>
                </div>
              </div>

              <div className="fc9-two">
                <label className="fc9-field">
                  <span className="fc9-label">
                    <span>Скорость обучения</span>
                    <small>0,0001–0,1</small>
                  </span>
                  <input
                    className="fc9-input"
                    type="number"
                    min={0.0001}
                    max={0.1}
                    step={0.0001}
                    value={Number.isFinite(cfg.rate) ? String(cfg.rate) : ''}
                    onChange={(e) => update({ rate: e.target.value === '' ? NaN : Number(e.target.value) })}
                    onBlur={() => {
                      if (!Number.isFinite(cfg.rate)) update({ rate: DEFAULT_CFG.rate })
                    }}
                  />
                </label>
                <div className="fc9-field">
                  <span className="fc9-label">
                    <span>Seed</span>
                    <small>0–1 000 000</small>
                  </span>
                  <div className="fc9-seed-row">
                    <input
                      className="fc9-input"
                      type="number"
                      min={0}
                      max={1000000}
                      step={1}
                      value={Number.isFinite(cfg.seed) ? String(cfg.seed) : ''}
                      aria-label="Seed"
                      onChange={(e) => update({ seed: e.target.value === '' ? NaN : Number(e.target.value) })}
                      onBlur={() => {
                        if (!Number.isFinite(cfg.seed)) update({ seed: DEFAULT_CFG.seed })
                      }}
                    />
                    <button
                      type="button"
                      className="secondary fc9-icon-btn"
                      onClick={randomSeed}
                      title="Случайный seed"
                      aria-label="Случайный seed"
                    >
                      <Dices size={16} />
                    </button>
                  </div>
                </div>
              </div>

              <div className="fc9-switches">
                <div className="fc9-switch-row">
                  <span>
                    <b>log1p</b>
                    <small>ln(1 + y) сглаживает рост дисперсии</small>
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={cfg.log}
                    aria-label="Логарифмирование log1p"
                    onClick={() => update({ log: !cfg.log })}
                  >
                    <i />
                  </button>
                </div>
                <div className="fc9-switch-row">
                  <span>
                    <b>Вычитание линейного тренда</b>
                    <small>вычитаем прямую, подобранную по обучающей части</small>
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={cfg.detrend}
                    aria-label="Вычитание линейного тренда"
                    onClick={() => update({ detrend: !cfg.detrend })}
                  >
                    <i />
                  </button>
                </div>
              </div>

              <div className="fc9-summary" aria-label="Параметры нового запуска">
                <span>{CELL_LABELS[cfg.cell]}</span>
                <span>скрытых {cfg.hidden}</span>
                <span>окно {cfg.window}</span>
                <span>{Number.isFinite(cfg.epochs) ? formatInt(cfg.epochs) : '—'} эпох</span>
                <span>lr {formatRate(cfg.rate)}</span>
                <span>seed {Number.isFinite(cfg.seed) ? cfg.seed : '—'}</span>
                <span>{cfg.log ? 'log1p' : 'без log1p'}</span>
                <span>{cfg.detrend ? 'тренд вычитается' : 'без вычитания тренда'}</span>
                <span className="fc9-chip-cpu">CPU</span>
              </div>

              <div className="fc9-form-actions">
                <button type="submit" className="primary fc9-start" disabled={startDisabled}>
                  {pending === 'create' ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
                  {pending === 'create' ? 'Обучение…' : 'Обучить новую модель'}
                </button>
                <div className="fc9-form-row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void loadCode('show')}
                    disabled={busy}
                  >
                    {pending === 'code' ? <LoaderCircle size={16} className="spin" /> : <Code size={16} />}
                    Код Python
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void loadCode('download')}
                    disabled={busy}
                  >
                    {pending === 'download' ? <LoaderCircle size={16} className="spin" /> : <Download size={16} />}
                    Скачать .py
                  </button>
                </div>
              </div>
              {blockReason && <p className="fc9-hint">{blockReason}</p>}
              <p className="fc9-hint">
                Модель обучается на CPU с оптимизатором Adam. Для продолжения прежнего запуска выберите его в журнале.
              </p>
            </form>
          </section>
        </div>

        {/* ---------- журнал, валидация, история ---------- */}
        <div className="fc9-content">
          <section className="panel fc9-journal">
            <div className="fc9-panel-head">
              <div>
                <h2>
                  <History size={18} />
                  Журнал запусков
                </h2>
                <div className="fc9-sub">
                  Выберите обученный запуск для просмотра и сравнения по валидационному RMSE. Строки сортируются по
                  дате или по качеству рекурсивного прогноза.
                </div>
              </div>
              <div className="fc9-head-tools">
                <div className="fc9-seg fc9-seg-sm" role="group" aria-label="Сортировка журнала">
                  <button
                    type="button"
                    className={sortMode === 'new' ? 'is-active' : ''}
                    onClick={() => setSortMode('new')}
                  >
                    Сначала новые
                  </button>
                  <button
                    type="button"
                    className={sortMode === 'rmse' ? 'is-active' : ''}
                    onClick={() => setSortMode('rmse')}
                  >
                    По RMSE
                  </button>
                </div>
                <button
                  type="button"
                  className="secondary fc9-btn-sm"
                  onClick={() => void load(true)}
                  disabled={loading || busy}
                >
                  <RefreshCw size={14} className={loading ? 'spin' : undefined} />
                  Обновить
                </button>
              </div>
            </div>

            {missingRun ? (
              <RunNotFound
                runId={runNav.requestedId}
                journalHref={journalHref}
                labHref={runNav.labHref}
              />
            ) : selected ? (
              <div className={`fc9-selected ${tested ? 'is-fixed' : ''}`}>
                <div className="fc9-selected-info">
                  <span className="fc9-tag is-selected">
                    <Check size={12} />
                    Выбранный запуск
                  </span>
                  <b className="fc9-selected-id">{idLabel(selected.id)}</b>
                  <StatusPill status={selected.status} />
                  {selected.id === bestId && <em className="fc9-best">минимум RMSE на валидации</em>}
                  {tested && (
                    <span className="fc9-tag is-locked">
                      <Lock size={12} />
                      Тест выполнен · обучение и тест заблокированы
                    </span>
                  )}
                  <small className="fc9-selected-cfg">{configLine(selected.config)}</small>
                </div>
                {selected.error && (
                  <div className="fc9-alert error fc9-inline-alert" role="alert">
                    <TriangleAlert size={16} />
                    <div>
                      <b>Ошибка запуска</b>
                      <small>{selected.error}</small>
                    </div>
                  </div>
                )}
                <div className="fc9-selected-actions">
                  {canCancel && (
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => void act('cancel', selected)}
                      disabled={busy}
                    >
                      {pCancel ? <LoaderCircle size={16} className="spin" /> : <Square size={16} />}
                      {pCancel ? 'Отмена…' : 'Отменить запуск'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void act('resume', selected)}
                    disabled={!canResume || actionBlocked}
                    title="Продолжить обучение с последних сохранённых весов (checkpoint)"
                  >
                    {pResume ? <LoaderCircle size={16} className="spin" /> : <Play size={16} />}
                    {pResume ? 'Продолжение…' : 'Продолжить обучение'}
                  </button>
                  <button
                    type="button"
                    className="primary"
                    onClick={() => setConfirmRun(selected)}
                    disabled={!canTest || actionBlocked}
                    title="Однократный финальный тест на 24 скрытых месяцах 1959–1960"
                  >
                    {pTest ? <LoaderCircle size={17} className="spin" /> : tested ? <Lock size={16} /> : <TestTube size={17} />}
                    {pTest ? 'Тест…' : tested ? 'Тест выполнен' : 'Финальный тест'}
                  </button>
                </div>
                {lockHint && <p className="fc9-hint fc9-lock-hint">{lockHint}</p>}
              </div>
            ) : (
              <div className="fc9-placeholder fc9-placeholder-top">
                <History size={22} />
                <div>
                  <b>Выбранного запуска пока нет</b>
                  <small>Обучите первую модель в панели «Новый запуск» — она появится в журнале и станет выбранной.</small>
                </div>
              </div>
            )}

            {!missingRun && (runs.length > 0 ? (
              <div className="fc9-runs">
                <div className="fc9-run fc9-run-head" aria-hidden="true">
                  <span>Запуск</span>
                  <span>Модель и параметры</span>
                  <span>Рекурсивный</span>
                  <span>Одношаговый</span>
                  <span>Сезонный</span>
                </div>
                <ul className="fc9-run-list">
                  {sortedRuns.map((run) => {
                    const rv = run.result?.validation
                    const isSel = run.id === selected?.id
                    const isBest = run.id === bestId
                    return (
                      <li key={run.id}>
                        <button
                          type="button"
                          className={`fc9-run ${isSel ? 'is-selected' : ''} ${isBest ? 'is-best' : ''}`}
                          aria-pressed={isSel}
                          title={run.error || undefined}
                          onClick={() => selectRun(run.id)}
                        >
                          <span className="fc9-run-id">
                            <span className="fc9-run-title">
                              <b>{idLabel(run.id)}</b>
                              {isSel && <em className="fc9-chosen">выбран</em>}
                              {isBest && <em className="fc9-best">лучший</em>}
                            </span>
                            <StatusPill status={run.status} />
                            <small>{formatDate(run.created)}</small>
                          </span>
                          <span className="fc9-run-cfg">{configLine(run.config)}</span>
                          <span className="fc9-run-num is-main" data-label="Рекурсивный">
                            {rv ? formatRmse(rv.rolling_rmse) : '—'}
                          </span>
                          <span className="fc9-run-num" data-label="Одношаговый">
                            {rv ? formatRmse(rv.forced_rmse) : '—'}
                          </span>
                          <span className="fc9-run-num" data-label="Сезонный">
                            {rv ? formatRmse(rv.seasonal_rmse) : '—'}
                          </span>
                        </button>
                      </li>
                    )
                  })}
                </ul>
                <p className="fc9-table-note">
                  RMSE — ошибка в тысячах пассажиров. Для прогноза на все 36 месяцев сравнивайте рекурсивный и
                  сезонный методы. Одношаговый прогноз каждый месяц получает новые наблюдения.
                </p>
              </div>
            ) : (
              <div className="fc9-placeholder">
                <History size={22} />
                <div>
                  <b>Запусков пока нет</b>
                  <small>Заполните параметры нового запуска и нажмите «Обучить новый запуск».</small>
                </div>
              </div>
            ))}
          </section>

          {/* ---------- валидация ---------- */}
          <section className="panel fc9-val-panel">
            <div className="fc9-panel-head">
              <div>
                <h2>
                  <TrendingUp size={18} />
                  Валидация 1956–1958 <span className="fc9-unit">36 месяцев</span>
                </h2>
                <div className="fc9-sub">
                  Отдельный увеличенный масштаб только для валидационной части: факт, одношаговый, рекурсивный и
                  сезонный наивный прогнозы.
                </div>
              </div>
              {selected && (
                <span className="fc9-tag is-selected">
                  <Check size={13} />
                  {idLabel(selected.id)}
                </span>
              )}
            </div>

            {validation ? (
              <>
                <div className="fc9-val-grid">
                  <div className="fc9-chart-wrap">
                    <MonthChart
                      lines={valLines}
                      start={84}
                      end={119}
                      height={286}
                      yLabel="тыс. пассажиров"
                      emptyText="Все ряды скрыты переключателями"
                    />
                  </div>
                  <div className="fc9-metrics">
                    <MetricCard
                      tone="rolling"
                      label="Рекурсивный · RMSE"
                      value={formatRmse(validation.rolling_rmse)}
                      badge={selected?.id === bestId ? 'минимум среди запусков' : undefined}
                      hint={`${compareLabel(validation.rolling_rmse, validation.seasonal_rmse)} · своё прошлое`}
                    />
                    <MetricCard
                      tone="forced"
                      label="Одношаговый · RMSE"
                      value={formatRmse(validation.forced_rmse)}
                      hint="на месяц вперёд с известным прошлым"
                    />
                    <MetricCard
                      tone="seasonal"
                      label="Сезонный наивный · RMSE"
                      value={formatRmse(validation.seasonal_rmse)}
                      hint="повтор последнего года обучения (1955) рекурсивно"
                    />
                    <div className="fc9-meta">
                      Лучшая эпоха: <b>{selectedResult?.best_epoch ?? '—'}</b> · параметров:{' '}
                      <b>{formatInt(selectedResult?.params ?? NaN)}</b> · эпох в истории:{' '}
                      <b>{history.length ? formatInt(maxEpoch) : '—'}</b> · устройство: <b>CPU</b>
                    </div>
                  </div>
                </div>

                {test ? (
                  <div className="fc9-test-block">
                    <div className="fc9-test-head">
                      <div>
                        <b>
                          <CircleCheck size={15} />
                          Финальный тест 1959–1960 · 24 месяца
                        </b>
                        <small>
                          Однократный рекурсивный прогноз из конца валидации с лучшими весами (эпоха{' '}
                          {selectedResult?.best_epoch ?? '—'}). Обучение и повторный тест для запуска заблокированы.
                        </small>
                      </div>
                      <span className="fc9-tag is-locked">
                        <Lock size={12} />
                        Запуск зафиксирован
                      </span>
                    </div>
                    <div className="fc9-val-grid">
                      <div className="fc9-chart-wrap">
                        <MonthChart
                          lines={testLines}
                          start={120}
                          end={143}
                          height={264}
                          yLabel="тыс. пассажиров"
                          emptyText="Все ряды скрыты переключателями"
                        />
                      </div>
                      <div className="fc9-metrics">
                        <MetricCard
                          tone="rolling"
                          label="Рекурсивный · test RMSE"
                          value={formatRmse(test.rolling_rmse)}
                          hint={`${compareLabel(test.rolling_rmse, test.seasonal_rmse)} · из конца валидации`}
                        />
                        <MetricCard
                          tone="seasonal"
                          label="Сезонный наивный · test RMSE"
                          value={formatRmse(test.seasonal_rmse)}
                          hint="повтор последнего известного года (1958) рекурсивно"
                        />
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="fc9-test-locked">
                    <Lock size={18} />
                    <div>
                      <b>Финальный тест · 24 месяца за 1959–1960 годы</b>
                      <small>
                        Для прогноза берутся веса с наименьшей ошибкой рекурсивного прогноза на валидации.
                        После теста продолжение обучения и повторный тест блокируются.
                      </small>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="fc9-placeholder">
                {isActiveSelected ? <LoaderCircle size={22} className="spin" /> : <TrendingUp size={22} />}
                <div>
                  <b>
                    {isActiveSelected
                      ? `Идёт ${selected?.status === 'testing' ? 'тестирование' : 'обучение'} запуска ${idLabel(selected?.id ?? '')}`
                      : selected?.status === 'error'
                        ? 'Запуск завершился с ошибкой'
                        : selected && !selectedResult
                          ? 'У выбранного запуска пока нет результата'
                          : 'Здесь появится масштаб валидации'}
                  </b>
                  <small>
                    {isActiveSelected
                      ? 'Метрики и прогнозы появятся после завершения; страница обновляется автоматически.'
                      : selected?.status === 'error'
                        ? selected.error || 'Проверьте параметры и создайте новый запуск.'
                        : 'Выберите обученный запуск в журнале или обучите новый — тогда здесь будут график валидации и RMSE.'}
                  </small>
                </div>
              </div>
            )}
          </section>

          {/* ---------- кривая валидации ---------- */}
          <section className="panel fc9-history-panel">
            <div className="fc9-panel-head">
              <div>
                <h2>
                  <Layers size={18} />
                  Кривая валидации по эпохам
                </h2>
                <div className="fc9-sub">
                  RMSE на валидации измеряется в тысячах пассажиров, MSE при обучении — в шкале
                  стандартизованного ряда. Отмечена эпоха с наименьшей ошибкой рекурсивного прогноза.
                </div>
              </div>
              {selected && (
                <span className="fc9-tag is-selected">
                  <Check size={13} />
                  {idLabel(selected.id)}
                </span>
              )}
            </div>
            {history.length > 0 ? (
              <div className="fc9-history-wrap">
                <HistoryChart history={history} bestEpoch={selectedResult?.best_epoch ?? 0} />
              </div>
            ) : (
              <div className="fc9-placeholder">
                <Layers size={22} />
                <div>
                  <b>История эпох пока пуста</b>
                  <small>После обучения выбранного запуска здесь появится кривая val RMSE и потерь обучения.</small>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>

      {/* ---------- объяснение ---------- */}
      <section className="panel fc9-explain">
        <div className="fc9-panel-head">
          <div>
            <h2>
              <CircleHelp size={18} />
              Как устроен прогноз
            </h2>
            <div className="fc9-sub">
              Как подготовить данные и сравнить прогнозы, не заглядывая в будущее.
            </div>
          </div>
        </div>
        <div className="fc9-explain-grid">
          <article>
            <span className="fc9-exp-ico">log1p</span>
            <h3>Логарифмирование log1p</h3>
            <p>
              К ряду применяется y′ = ln(1 + y): рост дисперсии с годами сглаживается, модель работает в более
              стабильном масштабе. Прогноз возвращается обратным преобразованием expm1.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">тренд</span>
            <h3>Вычитание линейного тренда</h3>
            <p>
              Из исходного или логарифмированного ряда вычитается тренд, оценённый по первой части ряда.
              Сеть учится предсказывать отклонения от тренда. При выводе прогноза тренд возвращается.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">train</span>
            <h3>Стандартизация по обучающей выборке</h3>
            <p>
              Среднее и стандартное отклонение считаются только по 84 обучающим месяцам. Валидация и тест в расчёте не
              участвуют, поэтому нет утечки будущих данных.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">окна</span>
            <h3>Окна предсказывают следующее значение</h3>
            <p>
              Из 84 месяцев при окне длиной 12 получается 72 примера. Первый: по январю–декабрю 1949 года
              предсказываем январь 1950-го. Для следующего примера сдвигаем окно на один месяц.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">CPU</span>
            <h3>Однослойная RNN, GRU или LSTM + Linear</h3>
            <p>
              Скрытый слой выбранного типа передаёт состояние по окну, линейный слой выдаёт одно число. Оптимизатор
              Adam, полный пакет, функция потерь MSE. Обучение всегда идёт на CPU.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">val</span>
            <h3>Одношаговый, рекурсивный и сезонный</h3>
            <p>
              Для января 1956 года обе модели видят одно и то же прошлое. Чтобы предсказать февраль,
              <b> одношаговый</b> метод добавляет в окно реальное значение января, а <b>рекурсивный</b> — свой прогноз.
              <b> Сезонный</b> метод повторяет значения 1955 года.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">тест</span>
            <h3>Финальный тест — один раз</h3>
            <p>
              Модель с наименьшим рекурсивным RMSE на валидации получает историю по декабрь 1958 года
              и прогнозирует следующие 24 месяца. После теста продолжение обучения и повторный тест блокируются.
            </p>
          </article>
          <article>
            <span className="fc9-exp-ico">resume</span>
            <h3>Продолжение с последних весов</h3>
            <p>
              «Продолжить обучение» запускает новые эпохи с последних сохранённых весов (checkpoint) того же запуска.
              Кривая валидации и лучшие веса обновляются, а история эпох дополняется.
            </p>
          </article>
        </div>
      </section>

      {/* ---------- модальное окно кода ---------- */}
      {codeOpen && (
        <div
          className="fc9-modal"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setCodeOpen(false)
          }}
        >
          <div className="fc9-modal-card is-wide" role="dialog" aria-modal="true" aria-label="Код Python нового запуска">
            <div className="fc9-modal-head">
              <h3>
                <Code size={18} />
                Код Python · новый запуск
              </h3>
              <button
                type="button"
                className="fc9-icon-btn"
                aria-label="Закрыть окно кода"
                onClick={() => setCodeOpen(false)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="fc9-modal-body">
              <p>
                Автономный скрипт повторяет преобразования и архитектуру выбранных параметров:{' '}
                <b>{configLine(cfg)}</b>.
              </p>
              <pre className="fc9-code" tabIndex={0}>
                <code>{code}</code>
              </pre>
              {copied === 'err' && <small className="fc9-copy-err">Не удалось скопировать — выделите код вручную.</small>}
            </div>
            <div className="fc9-modal-actions">
              <button type="button" className="secondary" onClick={() => void copyCode()}>
                {copied === 'ok' ? <Check size={16} /> : <Copy size={16} />}
                {copied === 'ok' ? 'Скопировано' : 'Копировать'}
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  download(new Blob([code], { type: 'text/x-python;charset=utf-8' }), 'forecast.py')
                  setNotice('Файл forecast.py скачан.')
                }}
              >
                <Download size={16} />
                Скачать .py
              </button>
              <button type="button" className="primary" onClick={() => setCodeOpen(false)}>
                Закрыть
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ---------- подтверждение финального теста ---------- */}
      {confirmRun && (
        <div
          className="fc9-modal"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setConfirmRun(null)
          }}
        >
          <div className="fc9-modal-card" role="alertdialog" aria-modal="true" aria-label="Подтверждение финального теста">
            <div className="fc9-modal-head">
              <h3>
                <TestTube size={18} />
                Финальный тест {idLabel(confirmRun.id)}
              </h3>
              <button
                type="button"
                className="fc9-icon-btn"
                aria-label="Закрыть подтверждение"
                onClick={() => setConfirmRun(null)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="fc9-modal-body">
              <p>
                Будут открыты и оценены <b>24 скрытых месяца 1959–1960</b>. Тест выполнится один раз: только
                рекурсивный прогноз с весами, давшими наименьший RMSE на валидации
                {confirmRun.result ? ` (эпоха ${confirmRun.result.best_epoch})` : ''}.
              </p>
              <div className="fc9-warning-box">
                <Lock size={16} />
                <span>
                  После запуска теста продолжение обучения и повторный тест для этого запуска будут заблокированы.
                  Убедитесь, что результат валидации вас устраивает.
                </span>
              </div>
              <p>
                Модель: <b>{configLine(confirmRun.config)}</b>.
              </p>
            </div>
            <div className="fc9-modal-actions">
              <button type="button" className="secondary" onClick={() => setConfirmRun(null)}>
                Отмена
              </button>
              <button type="button" className="primary" onClick={confirmFinalTest}>
                <TestTube size={17} />
                Запустить финальный тест
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
