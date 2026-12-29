import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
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
  Sparkles,
  Square,
  TestTube,
  TrendingUp,
  TriangleAlert,
  X,
} from 'lucide-react'
import { api, download } from './api'
import {
  ConfusionMatrix,
  HistoryChart,
  classRu,
  type HistoryPoint,
  type Metrics,
} from './NewsCharts'
import {
  RUN_TOOLS,
  RunNotFound,
  currentRunRequest,
  resolveRequestedRun,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './newslab.css'

type HiddenSize = 32 | 64
type Heads = 2 | 4
type MaxLen = 32 | 64 | 96
type RunStatus = 'running' | 'testing' | 'cancelled' | 'done' | 'error'

type NewsConfig = {
  architecture: 'news'
  hidden: HiddenSize
  heads: Heads
  length: MaxLen
  epochs: number
  rate: number
  seed: number
  positions: boolean
}
type Report = { transformer: Metrics; tfidf: Metrics }
type NewsResult = {
  history: HistoryPoint[]
  params: number
  best_epoch: number
  vocab_size: number
  classes: string[]
  sizes: { train: number; validation: number; test: number }
  validation: Report
  test: Report | null
}
type NewsRun = {
  id: string
  created: string
  status: RunStatus
  config: NewsConfig
  error: string
  checkpoint: boolean
  result: NewsResult | null
}
type NewsBusy = { href: string; title: string }
type NewsState = { ready: boolean; reason: string; busy: NewsBusy | null; runs: NewsRun[] }
type PredictResponse = {
  tokens: string[]
  total: number
  known: number
  transformer: number[]
  tfidf: number[]
  attention: number[][]
}
type Prediction = {
  runId: string
  text: string
  tokens: string[]
  total: number
  known: number
  transformer: number[]
  tfidf: number[]
  attention: number[][]
}

const HIDDEN_OPTIONS: HiddenSize[] = [32, 64]
const HEADS_OPTIONS: Heads[] = [2, 4]
const LENGTH_OPTIONS: MaxLen[] = [32, 64, 96]
const STATUSES: RunStatus[] = ['running', 'testing', 'cancelled', 'done', 'error']
const DEFAULT_CLASSES = ['business', 'entertainment', 'politics', 'sport', 'tech']
const DEFAULTS: NewsConfig = {
  architecture: 'news',
  hidden: 32,
  heads: 4,
  length: 64,
  epochs: 10,
  rate: 0.003,
  seed: 42,
  positions: true,
}
const STATUS_LABELS: Record<RunStatus, string> = {
  running: 'Обучается',
  testing: 'Тестируется',
  done: 'Готово',
  error: 'Ошибка',
  cancelled: 'Остановлен',
}

const EXAMPLES: { label: string; text: string }[] = [
  {
    label: 'Бизнес',
    text: 'The central bank raised interest rates again on Thursday, saying inflation remains too high. Investors sold shares, and the market closed lower.',
  },
  {
    label: 'Развлечения',
    text: 'The film festival opened with a new comedy about two musicians. Critics praised the actors, and tickets for the premiere sold out quickly.',
  },
  {
    label: 'Политика',
    text: 'Parliament approved the new budget after a long debate. The opposition voted against the plan and demanded more money for public schools.',
  },
  {
    label: 'Спорт',
    text: 'The home team scored twice in the final ten minutes to win the cup. Fans celebrated in the stadium while the coach praised his players.',
  },
  {
    label: 'Технологии',
    text: 'The company introduced a new smartphone with a faster chip and a brighter screen. Software updates will arrive next month, the maker said.',
  },
]

const failure = (e: unknown) =>
  e instanceof Error && e.message ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
const idLabel = (id: string) => '#' + (id.length > 10 ? id.slice(0, 10) + '…' : id)
const finiteOrNaN = (value: unknown) =>
  typeof value === 'number' && Number.isFinite(value) ? value : NaN
const formatInt = (value: number) =>
  Number.isFinite(value) ? Math.round(value).toLocaleString('ru-RU') : '—'
const formatRate = (value: number) =>
  Number.isFinite(value) ? String(Number(value.toPrecision(4))).replace('.', ',') : '—'
const formatPct = (value: number) =>
  Number.isFinite(value) ? (100 * clamp(value, 0, 1)).toFixed(1).replace('.', ',') + '%' : '—'
const formatPp = (diff: number) => {
  if (!Number.isFinite(diff)) return '—'
  const pp = diff * 100
  const abs = Math.abs(pp).toFixed(1).replace('.', ',')
  if (abs === '0,0') return '0,0'
  return (pp > 0 ? '+' : '−') + abs
}
const formatSim = (value: number) => {
  if (!Number.isFinite(value)) return '—'
  const abs = Math.abs(value).toFixed(3)
  if (abs === '0.000') return '0,000'
  return (value > 0 ? '+' : '−') + abs.replace('.', ',')
}
function formatDate(iso: string) {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
function configLine(c: NewsConfig) {
  return [
    `hidden ${c.hidden}`,
    `голов ${c.heads}`,
    `${c.length} слов`,
    `${formatInt(c.epochs)} эпох`,
    `lr ${formatRate(c.rate)}`,
    `seed ${c.seed}`,
    c.positions ? 'позиции вкл' : 'без позиций',
  ].join(' · ')
}

function normalizeConfig(raw: unknown): NewsConfig {
  const c = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  return {
    architecture: 'news',
    hidden: HIDDEN_OPTIONS.includes(c.hidden as HiddenSize) ? (c.hidden as HiddenSize) : DEFAULTS.hidden,
    heads: HEADS_OPTIONS.includes(c.heads as Heads) ? (c.heads as Heads) : DEFAULTS.heads,
    length: LENGTH_OPTIONS.includes(c.length as MaxLen) ? (c.length as MaxLen) : DEFAULTS.length,
    epochs: typeof c.epochs === 'number' && Number.isFinite(c.epochs) ? c.epochs : DEFAULTS.epochs,
    rate: typeof c.rate === 'number' && Number.isFinite(c.rate) ? c.rate : DEFAULTS.rate,
    seed: typeof c.seed === 'number' && Number.isFinite(c.seed) ? c.seed : DEFAULTS.seed,
    positions: typeof c.positions === 'boolean' ? c.positions : DEFAULTS.positions,
  }
}

function normalizeMetrics(raw: unknown): Metrics {
  const m = raw && typeof raw === 'object' ? (raw as Partial<Metrics>) : {}
  const confusion = Array.isArray(m.confusion)
    ? m.confusion.map((row) =>
        Array.isArray(row) ? row.map((v) => (typeof v === 'number' && Number.isFinite(v) ? v : 0)) : [],
      )
    : []
  return { accuracy: finiteOrNaN(m.accuracy), macro_f1: finiteOrNaN(m.macro_f1), confusion }
}

function normalizeReport(raw: unknown): Report {
  const r = raw && typeof raw === 'object' ? (raw as Partial<Report>) : {}
  return { transformer: normalizeMetrics(r.transformer), tfidf: normalizeMetrics(r.tfidf) }
}

function normalizeResult(raw: unknown): NewsResult | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  const historyRaw = Array.isArray(r.history) ? r.history : []
  const history: HistoryPoint[] = historyRaw
    .filter((p): p is Record<string, unknown> => Boolean(p) && typeof p === 'object')
    .map((p) => ({
      epoch: typeof p.epoch === 'number' && Number.isFinite(p.epoch) ? p.epoch : 0,
      loss: finiteOrNaN(p.loss),
      accuracy: finiteOrNaN(p.accuracy),
      macro_f1: finiteOrNaN(p.macro_f1),
    }))
  const rawClasses = Array.isArray(r.classes)
    ? r.classes.filter((c): c is string => typeof c === 'string' && c.length > 0)
    : []
  const sizesRaw = r.sizes && typeof r.sizes === 'object' ? (r.sizes as Record<string, unknown>) : {}
  const size = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? Math.round(v) : 0)
  return {
    history,
    params: typeof r.params === 'number' && Number.isFinite(r.params) ? r.params : 0,
    best_epoch: typeof r.best_epoch === 'number' && Number.isFinite(r.best_epoch) ? r.best_epoch : 0,
    vocab_size: typeof r.vocab_size === 'number' && Number.isFinite(r.vocab_size) ? r.vocab_size : 0,
    classes: rawClasses.length ? rawClasses : [...DEFAULT_CLASSES],
    sizes: { train: size(sizesRaw.train), validation: size(sizesRaw.validation), test: size(sizesRaw.test) },
    validation: normalizeReport(r.validation),
    test: r.test && typeof r.test === 'object' ? normalizeReport(r.test) : null,
  }
}

function normalizeRun(raw: unknown): NewsRun | null {
  if (!raw || typeof raw !== 'object') return null
  const r = raw as Record<string, unknown>
  const rawCfg = (r.config && typeof r.config === 'object' ? r.config : {}) as Record<string, unknown>
  if (rawCfg.architecture !== undefined && rawCfg.architecture !== 'news') return null
  const id = typeof r.id === 'string' || typeof r.id === 'number' ? String(r.id) : ''
  if (!id) return null
  const status = STATUSES.includes(r.status as RunStatus) ? (r.status as RunStatus) : 'error'
  return {
    id,
    created: typeof r.created === 'string' ? r.created : '',
    status,
    config: normalizeConfig(rawCfg),
    error: typeof r.error === 'string' ? r.error : '',
    checkpoint: Boolean(r.checkpoint),
    result: r.result && typeof r.result === 'object' ? normalizeResult(r.result) : null,
  }
}

function normalizeState(raw: unknown): NewsState {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const busyRaw = r.busy && typeof r.busy === 'object' ? (r.busy as Record<string, unknown>) : null
  const busy =
    busyRaw && typeof busyRaw.href === 'string' && typeof busyRaw.title === 'string'
      ? { href: busyRaw.href, title: busyRaw.title }
      : null
  const runsRaw = Array.isArray(r.runs) ? r.runs : []
  return {
    ready: Boolean(r.ready),
    reason: typeof r.reason === 'string' ? r.reason : '',
    busy,
    runs: runsRaw.map(normalizeRun).filter((run): run is NewsRun => run !== null),
  }
}

function normalizePrediction(raw: unknown): Omit<Prediction, 'runId' | 'text'> {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const tokens = Array.isArray(r.tokens) ? r.tokens.map((t) => (typeof t === 'string' ? t : String(t ?? ''))) : []
  const numbers = (value: unknown) =>
    Array.isArray(value) ? value.map((x) => (typeof x === 'number' && Number.isFinite(x) ? x : NaN)) : []
  const attention = Array.isArray(r.attention)
    ? r.attention
        .filter((row): row is unknown[] => Array.isArray(row))
        .map((row) => row.map((x) => (typeof x === 'number' && Number.isFinite(x) ? x : 0)))
    : []
  const total =
    typeof r.total === 'number' && Number.isFinite(r.total) ? Math.max(0, Math.round(r.total)) : tokens.length
  const known =
    typeof r.known === 'number' && Number.isFinite(r.known) ? Math.max(0, Math.round(r.known)) : tokens.length
  return {
    tokens,
    total,
    known,
    transformer: numbers(r.transformer),
    tfidf: numbers(r.tfidf),
    attention,
  }
}

function validateConfig(c: NewsConfig): string {
  if (!HIDDEN_OPTIONS.includes(c.hidden)) return 'Скрытый слой: выберите 32 или 64.'
  if (!HEADS_OPTIONS.includes(c.heads)) return 'Число голов внимания: выберите 2 или 4.'
  if (!LENGTH_OPTIONS.includes(c.length)) return 'Лимит слов: выберите 32, 64 или 96.'
  if (!Number.isInteger(c.epochs) || c.epochs < 1 || c.epochs > 25)
    return 'Число эпох должно быть целым от 1 до 25.'
  if (!Number.isFinite(c.rate) || c.rate < 0.0001 || c.rate > 0.02)
    return 'Скорость обучения должна быть числом от 0,0001 до 0,02.'
  if (!Number.isInteger(c.seed) || c.seed < 0 || c.seed > 1000000)
    return 'Seed должен быть целым числом от 0 до 1 000 000.'
  return ''
}

function textProblem(value: string): string {
  const trimmed = value.trim()
  if (!trimmed) return 'Введите английский текст новости — от 1 до 10 000 символов.'
  if (Array.from(value).length > 10000) return 'Текст длиннее 10 000 символов — сократите его.'
  if (!/[A-Za-z]/.test(value)) return 'Нужен английский текст: в нём нет латинских букв.'
  return ''
}

function argmax(values: number[]): number {
  let index = -1
  let best = -Infinity
  values.forEach((value, i) => {
    if (Number.isFinite(value) && value > best) {
      best = value
      index = i
    }
  })
  return index
}

function predictionClasses(base: string[], transformer: number[], tfidf: number[]): string[] {
  const classes = [...base]
  const total = Math.max(classes.length, transformer.length, tfidf.length)
  while (classes.length < total) classes.push(`Класс ${classes.length + 1}`)
  return classes
}

function verdictLine(split: string, report: Report | null): string {
  if (!report) return ''
  const t = report.transformer
  const f = report.tfidf
  const dF1 = t.macro_f1 - f.macro_f1
  const dAcc = t.accuracy - f.accuracy
  if (!Number.isFinite(dF1) || !Number.isFinite(dAcc)) return ''
  const gap = (diff: number) => (100 * Math.abs(diff)).toFixed(1).replace('.', ',') + ' п.п.'
  const leader = (diff: number) => (diff > 0 ? 'Transformer' : 'TF-IDF')
  const close = (diff: number) => Math.abs(diff) < 0.0005
  if (!close(dF1) && !close(dAcc) && Math.sign(dF1) === Math.sign(dAcc)) {
    return `${split}: ${leader(dF1)} опережает ${leader(-dF1)} по macro-F1 на ${gap(dF1)}, по accuracy — на ${gap(dAcc)}`
  }
  const compare = (diff: number) => close(diff) ? 'почти равны' : `${leader(diff)} впереди на ${gap(diff)}`
  return `${split}: по macro-F1 ${compare(dF1)}, по accuracy ${compare(dAcc)}`
}

function StatusPill({ status }: { status: RunStatus }) {
  const spinning = status === 'running' || status === 'testing'
  const Icon = spinning ? LoaderCircle : status === 'done' ? CircleCheck : status === 'error' ? TriangleAlert : Square
  return (
    <span className={`news10-status is-${status}`}>
      <Icon size={12} className={spinning ? 'spin' : undefined} />
      {STATUS_LABELS[status]}
    </span>
  )
}

function Segmented<T extends number>({
  label,
  value,
  options,
  onChange,
  disabled,
}: {
  label: string
  value: T
  options: readonly T[]
  onChange: (value: T) => void
  disabled?: boolean
}) {
  return (
    <div className="news10-seg" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option}
          type="button"
          className={option === value ? 'is-active' : ''}
          aria-pressed={option === value}
          disabled={disabled}
          onClick={() => onChange(option)}
        >
          {option}
        </button>
      ))}
    </div>
  )
}

function CompareCard({
  kind,
  title,
  subtitle,
  validation,
  test,
  delta,
}: {
  kind: 'transformer' | 'tfidf'
  title: string
  subtitle: string
  validation: Metrics | null
  test: Metrics | null
  delta?: { valAcc: number; valF1: number; testAcc: number; testF1: number }
}) {
  const showDelta = Boolean(delta)
  const renderRow = (label: string, value: number, diff: number | undefined) => {
    const has = typeof diff === 'number' && Number.isFinite(diff)
    const pp = has ? (diff as number) * 100 : NaN
    return (
      <div className={`news10-cmp-row${showDelta ? ' has-delta' : ''}`}>
        <span>{label}</span>
        <b>{formatPct(value)}</b>
        {showDelta && (
          <em className={has && pp > 0.05 ? 'is-pos' : has && pp < -0.05 ? 'is-neg' : 'is-flat'}>
            {has ? formatPp(diff as number) + ' п.п.' : '—'}
          </em>
        )}
      </div>
    )
  }
  return (
    <div className={`news10-cmp-card is-${kind}`}>
      <div className="news10-cmp-card-head">
        <b>{title}</b>
        <small>{subtitle}</small>
      </div>
      <div className="news10-cmp-group">
        <span className="news10-cmp-split">Валидация</span>
        {renderRow('Accuracy', validation ? validation.accuracy : NaN, delta ? delta.valAcc : undefined)}
        {renderRow('Macro-F1', validation ? validation.macro_f1 : NaN, delta ? delta.valF1 : undefined)}
      </div>
      <div className="news10-cmp-group is-test">
        <span className="news10-cmp-split">Тест{test ? '' : ' · не проводился'}</span>
        {renderRow('Accuracy', test ? test.accuracy : NaN, delta ? delta.testAcc : undefined)}
        {renderRow('Macro-F1', test ? test.macro_f1 : NaN, delta ? delta.testF1 : undefined)}
      </div>
    </div>
  )
}

export default function NewsLab(_props: { route?: string } = {}) {
  const [state, setState] = useState<NewsState | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [actionError, setActionError] = useState('')
  const [notice, setNotice] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [pending, setPending] = useState('')
  const [cfg, setCfg] = useState<NewsConfig>({ ...DEFAULTS })

  const [text, setText] = useState('')
  const [predicting, setPredicting] = useState(false)
  const [predictError, setPredictError] = useState('')
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [head, setHead] = useState(0)

  const [confirmRun, setConfirmRun] = useState<NewsRun | null>(null)
  const [code, setCode] = useState('')
  const [codeOpen, setCodeOpen] = useState(false)
  const [copied, setCopied] = useState<'' | 'ok' | 'err'>('')

  const seq = useRef(0)
  const predictSeq = useRef(0)
  const copyTimer = useRef<number | null>(null)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(RUN_TOOLS.l10news)

  const load = useCallback(async (silent = false) => {
    const ticket = ++seq.current
    try {
      const raw = await api<NewsState>('news')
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
          .filter((run) => run.result && Number.isFinite(run.result.validation.transformer.macro_f1))
          .sort(
            (a, b) =>
              b.result!.validation.transformer.macro_f1 - a.result!.validation.transformer.macro_f1,
          )[0]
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
      predictSeq.current++
      if (copyTimer.current) window.clearTimeout(copyTimer.current)
    }
  }, [load])

  const runs = state?.runs ?? []
  const activeRun = runs.find((run) => run.status === 'running' || run.status === 'testing') ?? null
  const activeId = activeRun?.id ?? null
  const busyElsewhere = Boolean(state?.busy)
  const actionBusy = pending !== ''
  const anyBusy = actionBusy || predicting

  useEffect(() => {
    if ((!activeId && !busyElsewhere) || anyBusy) return
    const timer = window.setInterval(() => void load(true), activeId ? 1500 : 2500)
    return () => window.clearInterval(timer)
  }, [activeId, busyElsewhere, anyBusy, load])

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

  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const selected = explicitRun
    ? (requestedRun ?? null)
    : (runs.find((run) => run.id === selectedId) ?? null)
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const selectedResult = selected?.result ?? null
  const validation = selectedResult?.validation ?? null
  const test = selectedResult?.test ?? null
  const classes = selectedResult?.classes ?? [...DEFAULT_CLASSES]
  const history = selectedResult?.history ?? []
  const ready = Boolean(state?.ready)
  const tested = Boolean(test)
  const isActiveSelected = selected?.status === 'running' || selected?.status === 'testing'

  const selectedKey = selected
    ? `${selected.id}:${selected.status}:${selected.checkpoint ? 1 : 0}:${test ? 't' : 'n'}`
    : 'none'

  useEffect(() => {
    predictSeq.current++
    setPredicting(false)
    setPredictError('')
    setPrediction(null)
  }, [selectedKey])

  useEffect(() => {
    setHead(0)
  }, [selected?.id])

  let bestId: string | null = null
  let bestScore = -Infinity
  for (const run of runs) {
    const value = run.result?.validation.transformer.macro_f1
    if (typeof value === 'number' && Number.isFinite(value) && value > bestScore) {
      bestScore = value
      bestId = run.id
    }
  }

  const sortedRuns = [...runs].sort((a, b) => {
    const at = Date.parse(a.created)
    const bt = Date.parse(b.created)
    if (Number.isFinite(at) && Number.isFinite(bt) && at !== bt) return bt - at
    return 0
  })

  const actionBlocked = actionBusy || predicting || Boolean(activeRun) || busyElsewhere || !ready
  const startDisabled = actionBlocked
  const canResume = Boolean(selected && selected.checkpoint && !tested && !isActiveSelected)
  const canTest = Boolean(selected?.checkpoint && selectedResult && !tested && !isActiveSelected)
  const canCancel = Boolean(selected && isActiveSelected)

  const modelBase = Boolean(selected && selected.checkpoint && selected.result && !isActiveSelected)
  const canPredict =
    modelBase && ready && !busyElsewhere && !activeRun && !actionBusy && !predicting && Boolean(selected)

  let blockReason = ''
  if (!ready) blockReason = state?.reason ? `Обучение недоступно: ${state.reason}` : 'Обучение недоступно: сервер не готов.'
  else if (state?.busy) blockReason = `Сейчас занято: идёт запуск в ${state.busy.title}.`
  else if (activeRun)
    blockReason = `Идёт ${activeRun.status === 'testing' ? 'тестирование' : 'обучение'} запуска ${idLabel(activeRun.id)} — дождитесь завершения или отмените его.`
  else if (actionBusy) blockReason = 'Выполняется запрос…'
  else if (predicting) blockReason = 'Идёт классификация текста…'

  let lockHint = ''
  if (selected) {
    if (tested)
      lockHint =
        'Финальный тест уже выполнен: продолжение обучения и повторный тест для этого запуска заблокированы.'
    else if (isActiveSelected) lockHint = 'Запуск выполняется: дождитесь завершения или отмените его.'
    else if (!selected.checkpoint || !selectedResult)
      lockHint = 'Для финального теста нужны сохранённые веса и результаты валидации.'
    else
      lockHint =
        'Продолжение добавит эпохи с последних сохранённых весов. Финальный тест выполняется один раз и блокирует обучение.'
  }

  let predictBlock = ''
  if (!ready) predictBlock = 'Сервер не готов к классификации.'
  else if (busyElsewhere)
    predictBlock = `Сейчас занято: идёт запуск в ${state?.busy?.title ?? 'другой лаборатории'}.`
  else if (!selected)
    predictBlock = 'Обучите модель в панели «Новый запуск» — классификатор заработает по сохранённым весам.'
  else if (isActiveSelected)
    predictBlock = 'Выбранная модель ещё обучается — классификация станет доступна после завершения.'
  else if (!modelBase) predictBlock = 'У выбранного запуска нет сохранённых весов и результата обучения.'
  else if (activeRun) predictBlock = 'В лаборатории идёт обучение — дождитесь завершения или отмените его.'

  const update = (patch: Partial<NewsConfig>) => setCfg((current) => ({ ...current, ...patch }))
  const selectRun = (id: string) => {
    if (anyBusy) return
    setSelectedId(id)
    runNav.selectRun(id)
    setActionError('')
    setNotice('')
    setPredictError('')
  }

  async function act(kind: 'create' | 'resume' | 'test' | 'cancel', run?: NewsRun) {
    if (anyBusy) return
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
      const payload: NewsConfig = {
        architecture: 'news',
        hidden: cfg.hidden,
        heads: cfg.heads,
        length: cfg.length,
        epochs: Math.round(cfg.epochs),
        rate: cfg.rate,
        seed: Math.round(cfg.seed),
        positions: cfg.positions,
      }
      const raw =
        kind === 'create'
          ? await api<NewsRun>('neural', payload)
          : await api<NewsRun>(`neural/${encodeURIComponent(run!.id)}/${kind}`, {})
      const normalized = normalizeRun(raw)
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
      else {
        const count = run?.result?.sizes.test ?? 0
        setNotice(
          `Финальный тест запуска ${label} запущен: ${count > 0 ? formatInt(count) + ' примеров' : 'отложенная'} тестовой выборки.`,
        )
      }
      await load(true)
    } catch (e) {
      setActionError(failure(e))
      await load(true)
    } finally {
      setPending('')
    }
  }

  async function loadCode(mode: 'show' | 'download') {
    if (anyBusy) return
    const problem = validateConfig(cfg)
    if (problem) {
      setActionError(problem)
      return
    }
    seq.current++
    setPending(mode === 'show' ? 'code' : 'download')
    setActionError('')
    setNotice('')
    try {
      const payload: NewsConfig = {
        architecture: 'news',
        hidden: cfg.hidden,
        heads: cfg.heads,
        length: cfg.length,
        epochs: Math.round(cfg.epochs),
        rate: cfg.rate,
        seed: Math.round(cfg.seed),
        positions: cfg.positions,
      }
      const response = await api<{ code: string }>('neural/code', payload)
      if (!response || typeof response.code !== 'string') throw new Error('Сервер не вернул код модели.')
      if (mode === 'show') {
        setCode(response.code)
        setCopied('')
        setCodeOpen(true)
      } else {
        download(new Blob([response.code], { type: 'text/x-python;charset=utf-8' }), 'news.py')
        setNotice('Файл news.py скачан.')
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

  async function classify() {
    if (!selected || !canPredict) return
    const problem = textProblem(text)
    if (problem) {
      setPredictError(problem)
      return
    }
    const runId = selected.id
    const snapshot = text
    const ticket = ++predictSeq.current
    setPredicting(true)
    setPredictError('')
    try {
      const raw = await api<PredictResponse>(`news/${encodeURIComponent(runId)}/predict`, { text: snapshot })
      if (ticket !== predictSeq.current) return
      setPrediction({ runId, text: snapshot, ...normalizePrediction(raw) })
    } catch (e) {
      if (ticket === predictSeq.current) setPredictError(failure(e))
    } finally {
      if (ticket === predictSeq.current) setPredicting(false)
    }
  }

  function confirmFinalTest() {
    const run = confirmRun
    setConfirmRun(null)
    if (run) void act('test', run)
  }

  const headline = (
    <div className="headline news10-headline">
      <div className="news10-headline-main">
        <h1>
          Классификация новостей <span className="badge">L10 · BBC News</span>
        </h1>
        <p className="news10-lead">
          Как отличить новости бизнеса от политики, технологий, спорта и развлечений? Сравните
          однослойный Transformer с TF-IDF на статьях BBC, затем проверьте оба метода на своём тексте.
        </p>
      </div>
      <div className="row actions news10-links">
        <a className="secondary" href="#lab/l10">
          <FlaskConical />
          Лаборатория L10
        </a>
        <a className="secondary" href="#course/9/3">
          <BookOpen />
          Теория
        </a>
        <a className="secondary" href="#course/exercises/l10">
          <CircleCheck />
          Упражнения
        </a>
      </div>
    </div>
  )

  if (!state) {
    return (
      <div className="news10-page">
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
          <div className="panel news10-loading">
            <LoaderCircle className="spin" size={22} />
            <span>Загружаем журнал запусков…</span>
          </div>
        )}
      </div>
    )
  }

  /* ---------- производные значения для разметки ---------- */
  const deltaVal =
    validation && Number.isFinite(validation.transformer.accuracy) && Number.isFinite(validation.tfidf.accuracy)
      ? {
          valAcc: validation.transformer.accuracy - validation.tfidf.accuracy,
          valF1: validation.transformer.macro_f1 - validation.tfidf.macro_f1,
          testAcc: test ? test.transformer.accuracy - test.tfidf.accuracy : NaN,
          testF1: test ? test.transformer.macro_f1 - test.tfidf.macro_f1 : NaN,
        }
      : undefined
  const verdicts = [verdictLine('Валидация', validation), verdictLine('Тест', test)].filter(Boolean)
  const cmpTag = selectedResult ? idLabel(selected?.id ?? '') : isActiveSelected ? 'идёт обучение' : 'нет результатов'

  const sizes = selectedResult?.sizes ?? null
  const splitChips =
    sizes && (sizes.train || sizes.validation || sizes.test)
      ? [
          `70/15/15: обучение ${formatInt(sizes.train)} · валидация ${formatInt(sizes.validation)} · тест ${formatInt(sizes.test)}`,
          `словарь: ${selectedResult?.vocab_size ? formatInt(selectedResult.vocab_size) : '≤ 8 000'} токенов`,
          `лимит ${selected?.config.length ?? cfg.length} слов для обеих моделей`,
        ]
      : [
          'стратифицированное разбиение 70 / 15 / 15',
          'словарь до 8 000 токенов',
          `одинаковый лимит слов: ${(selected?.config ?? cfg).length}`,
        ]

  const limitWords = (selected?.config ?? cfg).length
  const textLen = Array.from(text).length
  const textIssue = text.trim() ? textProblem(text) : ''
  const activePrediction = prediction && selected && prediction.runId === selected.id ? prediction : null
  const formLocked = anyBusy
  const disabledCls = formLocked ? ' is-disabled' : ''

  const pResume = selected ? pending === `resume:${selected.id}` : false
  const pTest = selected ? pending === `test:${selected.id}` : false
  const pCancel = selected ? pending === `cancel:${selected.id}` : false
  const pActiveCancel = activeRun ? pending === `cancel:${activeRun.id}` : false
  const epochValue = Number.isFinite(cfg.epochs) ? Math.min(25, Math.max(1, Math.round(cfg.epochs))) : DEFAULTS.epochs
  const epochPercent = ((epochValue - 1) / 24) * 100
  const lastEpoch = history.length ? Math.max(...history.map((p) => p.epoch)) : 0
  const testCount = confirmRun?.result?.sizes.test ?? 0

  function renderPrediction(pred: Prediction) {
    const tVals = pred.transformer
    const fVals = pred.tfidf
    const allClasses = predictionClasses(selected?.result?.classes ?? DEFAULT_CLASSES, tVals, fVals)
    const tPred = pred.known ? argmax(tVals) : -1
    const fPred = pred.known ? argmax(fVals) : -1
    const tName = tPred >= 0 ? classRu(allClasses[tPred] ?? `Класс ${tPred + 1}`) : '—'
    const fName = fPred >= 0 ? classRu(allClasses[fPred] ?? `Класс ${fPred + 1}`) : '—'
    const agree =
      tPred >= 0 && fPred >= 0
        ? tPred === fPred
          ? `Оба метода выбирают «${tName}».`
          : `Мнения расходятся: Transformer — «${tName}», TF-IDF — «${fName}».`
        : ''
    const dirty = pred.text !== text
    const shown = pred.tokens.length
    const total = Math.max(pred.total, shown)
    const known = Math.min(shown, Math.max(0, pred.known))
    const unknown = Math.max(0, shown - known)
    const headRows = pred.attention
    const headCount = Math.max(1, headRows.length)
    const safeHead = Math.min(Math.max(0, head), headCount - 1)
    const row = headRows[safeHead] ?? []
    const hasAttn = row.length > 0
    let maxW = 0
    for (let i = 0; i < shown; i++) {
      const w = row[i]
      if (typeof w === 'number' && Number.isFinite(w) && w > maxW) maxW = w
    }
    let topIdx = -1
    if (maxW > 0) {
      for (let i = 0; i < shown; i++) {
        if (row[i] === maxW) {
          topIdx = i
          break
        }
      }
    }
    const maxSim = fVals.reduce((m, v) => (Number.isFinite(v) && v > m ? v : m), 0)

    return (
      <div className="news10-pred">
        <div className="news10-pred-head">
          <div>
            <b>
              <Sparkles size={15} />
              Результат классификации
            </b>
            <small>
              {known ? agree : 'Определить тему нельзя: среди видимых слов нет знакомых модели.'}
            </small>
          </div>
          <span className="news10-tag is-selected">{idLabel(pred.runId)}</span>
        </div>
        {dirty && (
          <div className="news10-note" role="status">
            Показан результат для предыдущего текста. Изменённый текст применится при следующем нажатии
            «Классифицировать».
          </div>
        )}

        <div className="news10-attn">
          <div className="news10-attn-head">
            <div>
              <b>Внимание выбранной головы</b>
              <small>
                Среднее по запросам внимание к словам текста. Насыщенность — вес внимания выбранной головы
                (относительно максимума); это не важность слова для предсказания.
              </small>
            </div>
            {headRows.length > 1 && (
              <div className="news10-heads" role="group" aria-label="Выбор головы внимания">
                <span>Голова</span>
                {headRows.map((_, i) => (
                  <button
                    key={i}
                    type="button"
                    className={i === safeHead ? 'is-active' : ''}
                    aria-pressed={i === safeHead}
                    onClick={() => setHead(i)}
                  >
                    {i + 1}
                  </button>
                ))}
              </div>
            )}
          </div>
          {shown > 0 ? (
            <div
              className="news10-words"
              aria-label="Слова текста, подсвеченные по весу внимания выбранной головы"
            >
              {pred.tokens.map((token, i) => {
                const w = row[i]
                const weight = typeof w === 'number' && Number.isFinite(w) ? Math.max(0, w) : 0
                const heat = hasAttn && maxW > 0 ? Math.min(1, weight / maxW) : 0
                const bg = hasAttn
                  ? `rgba(104, 71, 238, ${(0.07 + 0.68 * heat).toFixed(3)})`
                  : 'rgba(104, 71, 238, 0.07)'
                const fg = heat > 0.62 ? '#ffffff' : '#241c55'
                return (
                  <span
                    key={i}
                    className="news10-word"
                    style={{ background: bg, color: fg }}
                    title={hasAttn ? `Вес внимания: ${weight.toFixed(4).replace('.', ',')}` : 'Вес внимания недоступен'}
                  >
                    {token || '∅'}
                  </span>
                )
              })}
            </div>
          ) : (
            <div className="news10-words-empty">Сервер не вернул токены текста.</div>
          )}
          <div className="news10-tokens-meta">
            Слов: {formatInt(shown)}
            {total > shown ? ` из ${formatInt(total)}` : ''} · в словаре: {formatInt(known)} · неизвестных:{' '}
            {formatInt(unknown)}
          </div>
          {shown > 0 && !hasAttn && (
            <small className="news10-hint">Веса внимания не пришли — слова показаны без подсветки.</small>
          )}
          {hasAttn && topIdx >= 0 && maxW > 0 && (
            <small className="news10-attn-peak">
              Максимальный вес у слова «{pred.tokens[topIdx] || '∅'}» — {maxW.toFixed(3).replace('.', ',')} (голова{' '}
              {safeHead + 1}).
            </small>
          )}
          {total > shown && (
            <div className="news10-pred-note is-info">
              <Info size={15} />
              <span>
                Текст обрезан: модель видит первые {formatInt(shown)} слов из {formatInt(total)} — лимит выбранной
                модели.
              </span>
            </div>
          )}
          {unknown > 0 && (
            <div className="news10-pred-note is-warn">
              <TriangleAlert size={15} />
              <span>
                Неизвестных слов: {formatInt(unknown)} из {formatInt(shown)}. Transformer заменяет их
                общим токеном <code>&lt;unk&gt;</code>, а TF-IDF пропускает.
                {!known && ' Добавьте английские слова по теме новости в начало текста.'}
              </span>
            </div>
          )}
        </div>

        {known > 0 && <div className="news10-pred-grid">
          <div className="news10-probs is-transformer">
            <div className="news10-probs-head">
              <div>
                <b>Transformer</b>
                <small>вероятности · softmax</small>
              </div>
              {tPred >= 0 && <em className="news10-pred-pick">прогноз: {tName}</em>}
            </div>
            <div className="news10-bars" role="list">
              {allClasses.map((name, i) => {
                const v = tVals[i]
                const width = Number.isFinite(v) ? clamp(v, 0, 1) * 100 : 0
                return (
                  <div className={`news10-bar-row${i === tPred ? ' is-top' : ''}`} role="listitem" key={i}>
                    <span className="news10-bar-name">{classRu(name)}</span>
                    <div className="news10-bar-track" aria-hidden="true">
                      <i style={{ width: `${width.toFixed(1)}%` }} />
                    </div>
                    <span className="news10-bar-val">{formatPct(v)}</span>
                  </div>
                )
              })}
            </div>
            <small className="news10-bars-note">
              Вероятности softmax по рубрикам: сумма по классам равна 100%.
            </small>
          </div>
          <div className="news10-probs is-tfidf">
            <div className="news10-probs-head">
              <div>
                <b>TF-IDF</b>
                <small>косинус с центроидом · не вероятность</small>
              </div>
              {fPred >= 0 && <em className="news10-pred-pick">макс. сходство: {fName}</em>}
            </div>
            <div className="news10-bars" role="list">
              {allClasses.map((name, i) => {
                const v = fVals[i]
                const width = maxSim > 0 && Number.isFinite(v) && v > 0 ? (v / maxSim) * 100 : 0
                return (
                  <div className={`news10-bar-row${i === fPred ? ' is-top' : ''}`} role="listitem" key={i}>
                    <span className="news10-bar-name">{classRu(name)}</span>
                    <div className="news10-bar-track" aria-hidden="true">
                      <i style={{ width: `${Math.min(100, width).toFixed(1)}%` }} />
                    </div>
                    <span className="news10-bar-val">{formatSim(v)}</span>
                  </div>
                )
              })}
            </div>
            <small className="news10-bars-note">
              Здесь сходство лежит в диапазоне от 0 до 1. Самая длинная полоса соответствует наибольшему сходству.
            </small>
          </div>
        </div>}
      </div>
    )
  }

  return (
    <div className="news10-page">
      {headline}

      {syncError && (
        <div className="news10-alert is-warning" role="status">
          <TriangleAlert size={17} />
          <div>
            <b>Не удалось обновить состояние</b>
            <small>{syncError}</small>
          </div>
          <button
            type="button"
            className="secondary news10-btn-sm"
            onClick={() => void load(true)}
            disabled={anyBusy}
          >
            <RefreshCw size={14} />
            Повторить
          </button>
        </div>
      )}
      {actionError && (
        <div className="news10-alert is-error" role="alert">
          <TriangleAlert size={17} />
          <div>
            <b>Действие не выполнено</b>
            <small>{actionError}</small>
          </div>
          <button
            type="button"
            className="news10-icon-btn news10-alert-x"
            aria-label="Скрыть сообщение"
            onClick={() => setActionError('')}
          >
            <X size={15} />
          </button>
        </div>
      )}
      {notice && (
        <div className="news10-alert is-success" role="status">
          <CircleCheck size={17} />
          <div>
            <small>{notice}</small>
          </div>
          <button
            type="button"
            className="news10-icon-btn news10-alert-x"
            aria-label="Скрыть уведомление"
            onClick={() => setNotice('')}
          >
            <X size={15} />
          </button>
        </div>
      )}
      {!ready && (
        <div className="news10-alert is-warning" role="status">
          <TriangleAlert size={17} />
          <div>
            <b>Обучение пока недоступно</b>
            <small>{state.reason || 'Сервер не готов к запуску классификации новостей.'}</small>
          </div>
        </div>
      )}
      {state.busy && (
        <div className="news10-alert is-info" role="status">
          <Info size={17} />
          <div>
            <b>Сейчас идёт запуск в {state.busy.title}</b>
            <small>
              Одновременно может идти только один учебный запуск. Обучение, продолжение, тест и классификация здесь
              заблокированы; состояние обновляется автоматически.
            </small>
          </div>
          <a className="news10-alert-link" href={state.busy.href}>
            Перейти в {state.busy.title} <ArrowRight size={14} />
          </a>
        </div>
      )}
      {activeRun && (
        <div className="news10-alert is-progress" role="status">
          <LoaderCircle size={17} className="spin" />
          <div>
            <b>
              {activeRun.status === 'testing' ? 'Идёт финальное тестирование' : 'Идёт обучение'} запуска{' '}
              {idLabel(activeRun.id)}…
            </b>
            <small>
              {activeRun.status === 'testing'
                ? 'Модель с весами лучшей эпохи валидации оценивается на отложенной тестовой выборке.'
                : `Эпохи: ${formatInt(activeRun.config.epochs)} · ${configLine(activeRun.config)}. Страница обновляется автоматически.`}
            </small>
          </div>
          <button
            type="button"
            className="secondary news10-btn-sm"
            onClick={() => void act('cancel', activeRun)}
            disabled={anyBusy}
          >
            {pActiveCancel ? <LoaderCircle size={14} className="spin" /> : <Square size={14} />}
            Отменить запуск
          </button>
        </div>
      )}

      {/* ---------- первый экран: сравнение и классификатор ---------- */}
      <div className="news10-top">
        <section className="panel news10-panel news10-compare" aria-label="Сравнение Transformer и TF-IDF">
          <div className="news10-panel-head">
            <div>
              <h2>
                <TrendingUp size={18} />
                Сравнение Transformer и TF-IDF
              </h2>
              <div className="news10-sub">
                В карточке Transformer показана разница с TF-IDF в процентных пунктах.
              </div>
            </div>
            <span className={`news10-tag ${selectedResult ? 'is-selected' : ''}`}>
              {selectedResult ? <Check size={13} /> : <TrendingUp size={13} />}
              {cmpTag}
            </span>
          </div>
          <div className="news10-cmp-body">
            <div className="news10-cmp-models">
              <CompareCard
                kind="transformer"
                title="Transformer"
                subtitle="1 слой self-attention + FFN"
                validation={validation?.transformer ?? null}
                test={test?.transformer ?? null}
                delta={deltaVal}
              />
              <CompareCard
                kind="tfidf"
                title="TF-IDF"
                subtitle="сходство с центроидами классов"
                validation={validation?.tfidf ?? null}
                test={test?.tfidf ?? null}
              />
            </div>
            {selectedResult ? (
              verdicts.length > 0 ? (
                <div className="news10-verdict">
                  {verdicts.map((line, i) => (
                    <p key={i}>
                      <Check size={15} />
                      <span>{line}</span>
                    </p>
                  ))}
                </div>
              ) : null
            ) : (
              <p className="news10-cmp-note">
                Обучите первую модель в панели «Новый запуск» — карточки заполнятся метриками валидации, а после
                финального теста и метриками теста. Сравнение всегда идёт на одних и тех же примерах.
              </p>
            )}
            <div className="news10-chips">
              <span title="2225 английских новостей BBC; после удаления дублей по первым 32 токенам остаётся 2102">
                BBC News · 2 225 → 2 102 без дублей
              </span>
              {splitChips.map((chip) => (
                <span key={chip}>{chip}</span>
              ))}
            </div>
            <small className="news10-cmp-foot">
              Совпадение первых 32 токенов считаем признаком дубля. Доли рубрик в выборках сохраняются.
              Общий словарь строится только по обучающим текстам.
            </small>
          </div>
        </section>

        <section className="panel news10-panel news10-classifier" aria-label="Классификация нового текста">
          <div className="news10-panel-head">
            <div>
              <h2>
                <Sparkles size={18} />
                Классифицировать новость
              </h2>
              <div className="news10-sub">
                {selected ? (
                  <>
                    Модель <b>{idLabel(selected.id)}</b> · {configLine(selected.config)}
                  </>
                ) : (
                  'Введите английский текст — сохранённая модель покажет вероятности рубрик, косинусы TF-IDF и внимание.'
                )}
              </div>
            </div>
            <span className={`news10-tag ${canPredict ? 'is-selected' : ''}`}>
              {canPredict ? <Sparkles size={13} /> : <Lock size={13} />}
              {canPredict ? 'модель готова' : modelBase ? 'ожидает' : 'нет модели'}
            </span>
          </div>
          <div className="news10-clf-body">
            <div className="news10-examples" role="group" aria-label="Готовые примеры текстов">
              <span className="news10-examples-label">Примеры:</span>
              {EXAMPLES.map((example) => (
                <button
                  key={example.label}
                  type="button"
                  className={`news10-example${text === example.text ? ' is-active' : ''}`}
                  disabled={anyBusy}
                  title={example.text}
                  onClick={() => {
                    setText(example.text)
                    setPredictError('')
                  }}
                >
                  {example.label}
                </button>
              ))}
            </div>
            <label className="news10-sr-only" htmlFor="news10-text">
              Английский текст новости для классификации
            </label>
            <textarea
              id="news10-text"
              className="news10-textarea"
              rows={3}
              maxLength={10000}
              spellCheck={false}
              value={text}
              disabled={anyBusy}
              placeholder="Введите английский текст новости (1–10 000 символов)…"
              onChange={(e) => {
                setText(e.target.value)
                setPredictError('')
              }}
            />
            <div className="news10-text-meta">
              <span className={textLen > 10000 || Boolean(textIssue) ? 'news10-bad' : 'news10-good'}>
                {formatInt(textLen)} / 10 000 символов
              </span>
              <span>лимит модели: первые {limitWords} слов</span>
              <span>английский текст</span>
            </div>
            {textIssue && <small className="news10-err">{textIssue}</small>}
            <div className="news10-clf-actions">
              <button
                type="button"
                className="primary news10-clf-btn"
                disabled={!canPredict || Boolean(textProblem(text))}
                onClick={() => void classify()}
              >
                {predicting ? <LoaderCircle size={17} className="spin" /> : <Sparkles size={17} />}
                {predicting ? 'Классифицируем…' : 'Классифицировать'}
              </button>
              <small className="news10-hint">
                {!canPredict && predictBlock
                  ? predictBlock
                  : 'Для прогноза используются веса лучшей эпохи по macro-F1 на валидации.'}
              </small>
            </div>
            {predictError && (
              <div className="news10-alert is-error news10-inline-alert" role="alert">
                <TriangleAlert size={16} />
                <div>
                  <b>Классификация не выполнена</b>
                  <small>{predictError}</small>
                </div>
              </div>
            )}
            {predicting ? (
              <div className="news10-waiting" role="status">
                <LoaderCircle className="spin" size={20} />
                <div>
                  <b>Классифицируем текст…</b>
                  <small>
                    Считаем вероятности рубрик, сходство с центроидами и веса внимания.
                  </small>
                </div>
              </div>
            ) : activePrediction ? (
              renderPrediction(activePrediction)
            ) : (
              <p className="news10-clf-empty">
                Выберите пример или введите английский текст. После классификации переключайте головы внимания
                и сравнивайте подсветку слов.
              </p>
            )}
          </div>
        </section>
      </div>

      {/* ---------- обучение, сохранённые модели, выбранный запуск ---------- */}
      <div className="news10-layout">
        <aside className="news10-side">
          <section className="panel news10-panel news10-form-panel">
            <div className="news10-panel-head">
              <div>
                <h2>
                  <SlidersHorizontal size={18} />
                  Новый запуск
                </h2>
                <div className="news10-sub">Энкодер с нуля · Adam на CPU</div>
              </div>
              <button
                type="button"
                className="news10-reset"
                disabled={formLocked}
                onClick={() => {
                  setCfg({ ...DEFAULTS })
                  setActionError('')
                }}
              >
                <RotateCcw size={13} />
                Сбросить
              </button>
            </div>
            {selected && (
              <button
                type="button"
                className="secondary"
                disabled={formLocked}
                title={`Взять параметры ${idLabel(selected.id)} для обучения или экспорта Python`}
                onClick={() => {
                  setCfg({ ...selected.config })
                  setActionError('')
                  setNotice(`Параметры ${idLabel(selected.id)} перенесены в «Новый запуск». Можно изменить их или скачать код.`)
                }}
              >
                <Copy size={15} /> Взять настройки выбранной модели
              </button>
            )}
            <form
              className={`news10-form${disabledCls}`}
              onSubmit={(e) => {
                e.preventDefault()
                void act('create')
              }}
            >
              <div className="news10-pair">
                <div className="news10-field">
                  <div className="news10-label">
                    <span>Скрытый слой</span>
                    <small>hidden</small>
                  </div>
                  <Segmented
                    label="Число скрытых нейронов"
                    value={cfg.hidden}
                    options={HIDDEN_OPTIONS}
                    disabled={formLocked}
                    onChange={(hidden) => update({ hidden })}
                  />
                </div>
                <div className="news10-field">
                  <div className="news10-label">
                    <span>Головы внимания</span>
                    <small>heads</small>
                  </div>
                  <Segmented
                    label="Число голов внимания"
                    value={cfg.heads}
                    options={HEADS_OPTIONS}
                    disabled={formLocked}
                    onChange={(heads) => update({ heads })}
                  />
                </div>
              </div>

              <div className="news10-field">
                <div className="news10-label">
                  <span>Лимит слов</span>
                  <small>одинаков для Transformer и TF-IDF</small>
                </div>
                <Segmented
                  label="Лимит слов"
                  value={cfg.length}
                  options={LENGTH_OPTIONS}
                  disabled={formLocked}
                  onChange={(length) => update({ length })}
                />
              </div>

              <div className="news10-field">
                <div className="news10-label">
                  <span>Эпохи обучения</span>
                  <small>1–25</small>
                </div>
                <div className="news10-range-row">
                  <input
                    type="range"
                    min={1}
                    max={25}
                    step={1}
                    value={epochValue}
                    disabled={formLocked}
                    aria-label="Эпохи обучения"
                    onChange={(e) => update({ epochs: Number(e.target.value) })}
                    style={{
                      background: `linear-gradient(to right, var(--violet) ${epochPercent}%, #e7e8f0 ${epochPercent}%)`,
                    }}
                  />
                  <input
                    className="news10-input news10-num"
                    type="number"
                    min={1}
                    max={25}
                    step={1}
                    value={Number.isFinite(cfg.epochs) ? String(cfg.epochs) : ''}
                    disabled={formLocked}
                    aria-label="Эпохи обучения, число"
                    onChange={(e) => update({ epochs: e.target.value === '' ? NaN : Number(e.target.value) })}
                    onBlur={() => {
                      if (!Number.isFinite(cfg.epochs)) update({ epochs: DEFAULTS.epochs })
                    }}
                  />
                </div>
              </div>

              <div className="news10-pair">
                <label className="news10-field">
                  <span className="news10-label">
                    <span>Скорость обучения</span>
                    <small>0,0001–0,02</small>
                  </span>
                  <input
                    className="news10-input"
                    type="number"
                    inputMode="decimal"
                    step="any"
                    min={0.0001}
                    max={0.02}
                    value={Number.isFinite(cfg.rate) ? String(cfg.rate) : ''}
                    disabled={formLocked}
                    onChange={(e) => update({ rate: e.target.value === '' ? NaN : Number(e.target.value) })}
                    onBlur={() => {
                      if (!Number.isFinite(cfg.rate)) update({ rate: DEFAULTS.rate })
                    }}
                  />
                </label>
                <div className="news10-field">
                  <span className="news10-label">
                    <span>Seed</span>
                    <small>0–1 000 000</small>
                  </span>
                  <div className="news10-seed-row">
                    <input
                      className="news10-input"
                      type="number"
                      inputMode="numeric"
                      min={0}
                      max={1000000}
                      step={1}
                      value={Number.isFinite(cfg.seed) ? String(cfg.seed) : ''}
                      disabled={formLocked}
                      aria-label="Seed"
                      onChange={(e) => update({ seed: e.target.value === '' ? NaN : Number(e.target.value) })}
                      onBlur={() => {
                        update({
                          seed: Number.isFinite(cfg.seed) ? clamp(Math.round(cfg.seed), 0, 1000000) : DEFAULTS.seed,
                        })
                      }}
                    />
                    <button
                      type="button"
                      className="secondary news10-icon-btn"
                      disabled={formLocked}
                      title="Случайный seed"
                      aria-label="Случайный seed"
                      onClick={() => update({ seed: Math.floor(Math.random() * 1000001) })}
                    >
                      <Dices size={16} />
                    </button>
                  </div>
                </div>
              </div>

              <div className="news10-switches">
                <div className="news10-switch-row">
                  <span>
                    <b>Позиционные эмбеддинги</b>
                    <small>вкл — модель различает порядок слов; выкл — порядок не передаётся</small>
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={cfg.positions}
                    aria-label="Позиционные эмбеддинги"
                    disabled={formLocked}
                    onClick={() => update({ positions: !cfg.positions })}
                  >
                    <i />
                  </button>
                </div>
              </div>

              <div className="news10-summary" aria-label="Параметры нового запуска">
                <span>hidden {cfg.hidden}</span>
                <span>голов {cfg.heads}</span>
                <span>{cfg.length} слов</span>
                <span>{Number.isFinite(cfg.epochs) ? formatInt(cfg.epochs) : '—'} эпох</span>
                <span>lr {formatRate(cfg.rate)}</span>
                <span>seed {Number.isFinite(cfg.seed) ? cfg.seed : '—'}</span>
                <span>{cfg.positions ? 'позиции вкл' : 'без позиций'}</span>
                <span className="news10-chip-cpu">CPU</span>
              </div>

              <div className="news10-form-actions">
                <button type="submit" className="primary news10-start" disabled={startDisabled}>
                  {pending === 'create' ? <LoaderCircle size={17} className="spin" /> : <Play size={17} />}
                  {pending === 'create' ? 'Запускаем…' : 'Обучить новую модель'}
                </button>
                <div className="news10-form-row">
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void loadCode('show')}
                    disabled={formLocked}
                  >
                    {pending === 'code' ? <LoaderCircle size={16} className="spin" /> : <Code size={16} />}
                    Код Python
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => void loadCode('download')}
                    disabled={formLocked}
                  >
                    {pending === 'download' ? <LoaderCircle size={16} className="spin" /> : <Download size={16} />}
                    Скачать .py
                  </button>
                </div>
              </div>
              {blockReason && <p className="news10-hint">{blockReason}</p>}
              <p className="news10-hint">
                Код Python использует настройки этой формы. Скрипт обучает модель с нуля и выводит
                результаты валидации без финального теста.
              </p>
            </form>
          </section>

          <section className="panel news10-panel news10-journal" aria-label="Сохранённые модели">
            <div className="news10-panel-head">
              <div>
                <h2>
                  <History size={18} />
                  Сохранённые модели
                </h2>
              </div>
              <span className="news10-count">{runs.length}</span>
            </div>
            {!missingRun && (sortedRuns.length === 0 ? (
              <div className="news10-placeholder">
                <History size={22} />
                <div>
                  <b>Запусков пока нет</b>
                  <small>Настройте параметры и нажмите «Обучить новую модель» — запуск появится здесь.</small>
                </div>
              </div>
            ) : (
              <div className="news10-runs">
                {sortedRuns.map((run) => {
                  const rv = run.result?.validation
                  const rt = run.result?.test
                  const isSel = run.id === selected?.id
                  const isBest = run.id === bestId
                  return (
                    <button
                      key={run.id}
                      type="button"
                      className={`news10-run${isSel ? ' is-selected' : ''}${isBest ? ' is-best' : ''}`}
                      aria-pressed={isSel}
                      disabled={anyBusy}
                      title={run.error || undefined}
                      onClick={() => selectRun(run.id)}
                    >
                      <span className="news10-run-top">
                        <b>Запуск {idLabel(run.id)}</b>
                        {isBest && <em className="news10-best">лучший</em>}
                        <StatusPill status={run.status} />
                      </span>
                      <small className="news10-run-date">
                        {formatDate(run.created)} · {run.checkpoint ? 'веса сохранены' : 'веса не сохранены'}
                      </small>
                      <span className="news10-run-cfg">{configLine(run.config)}</span>
                      {rv ? (
                        <>
                          <small className="news10-run-metrics">
                            Валидация · Transformer: acc {formatPct(rv.transformer.accuracy)} · F1{' '}
                            {formatPct(rv.transformer.macro_f1)}
                          </small>
                          <small className="news10-run-metrics">
                            Валидация · TF-IDF: acc {formatPct(rv.tfidf.accuracy)} · F1 {formatPct(rv.tfidf.macro_f1)}
                          </small>
                          {rt && (
                            <small className="news10-run-metrics is-test">
                              Тест · Transformer: acc {formatPct(rt.transformer.accuracy)} · F1{' '}
                              {formatPct(rt.transformer.macro_f1)} · TF-IDF: acc {formatPct(rt.tfidf.accuracy)} · F1{' '}
                              {formatPct(rt.tfidf.macro_f1)}
                            </small>
                          )}
                        </>
                      ) : (
                        <small className="news10-run-metrics">
                          {run.status === 'running' || run.status === 'testing'
                            ? 'Результат появится после завершения…'
                            : 'Результата валидации пока нет'}
                        </small>
                      )}
                    </button>
                  )
                })}
              </div>
            ))}
          </section>
        </aside>

        <div className="news10-content">
          <section className="panel news10-panel news10-selected-panel" aria-label="Выбранный запуск">
            <div className="news10-panel-head">
              <div>
                <h2>
                  <Activity size={18} />
                  Выбранный запуск
                </h2>
                <div className="news10-sub">
                  Метрики, матрицы ошибок и управление обучением: отмена, продолжение с последних весов и однократный
                  финальный тест по лучшей эпохе валидации.
                </div>
              </div>
              {selected && <StatusPill status={selected.status} />}
            </div>

            {missingRun ? (
              <RunNotFound
                runId={runNav.requestedId}
                journalHref={journalHref}
                labHref={runNav.labHref}
              />
            ) : selected ? (
              <>
                <div className={`news10-selected${tested ? ' is-fixed' : ''}`}>
                  <div className="news10-selected-info">
                    <span className="news10-tag is-selected">
                      <Check size={12} />
                      Выбранный запуск
                    </span>
                    <b className="news10-selected-id">{idLabel(selected.id)}</b>
                    <StatusPill status={selected.status} />
                    {selected.id === bestId && <em className="news10-best">лучший по macro-F1 на валидации</em>}
                    {tested && (
                      <span className="news10-tag is-locked">
                        <Lock size={12} />
                        Тест выполнен · обучение и тест заблокированы
                      </span>
                    )}
                    <small className="news10-selected-cfg">
                      {configLine(selected.config)} · создан {formatDate(selected.created)}
                    </small>
                  </div>
                  {selected.error && (
                    <div className="news10-alert is-error news10-inline-alert" role="alert">
                      <TriangleAlert size={16} />
                      <div>
                        <b>{selected.status === 'cancelled' ? 'Запуск остановлен' : 'Ошибка запуска'}</b>
                        <small>{selected.error}</small>
                      </div>
                    </div>
                  )}
                  {selectedResult && (
                    <div className="news10-selected-meta">
                      Лучшая эпоха: <b>{selectedResult.best_epoch || '—'}</b> · параметров:{' '}
                      <b>{formatInt(selectedResult.params)}</b> · словарь: <b>{formatInt(selectedResult.vocab_size)}</b>{' '}
                      · классов: <b>{classes.length}</b> · эпох в истории: <b>{lastEpoch || '—'}</b> · устройство:{' '}
                      <b>CPU</b>
                    </div>
                  )}
                  <div className="news10-selected-actions">
                    {canCancel && (
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => void act('cancel', selected)}
                        disabled={anyBusy}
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
                      title="Однократный финальный тест на отложенной тестовой выборке"
                    >
                      {pTest ? (
                        <LoaderCircle size={17} className="spin" />
                      ) : tested ? (
                        <Lock size={16} />
                      ) : (
                        <TestTube size={17} />
                      )}
                      {pTest ? 'Тест…' : tested ? 'Тест выполнен' : 'Финальный тест'}
                    </button>
                  </div>
                  {lockHint && <p className="news10-hint news10-lock-hint">{lockHint}</p>}
                </div>

                {selectedResult ? (
                  <div className="news10-matrices">
                    <div className="news10-matrix-block">
                      <div className="news10-matrix-head">
                        <b>
                          <Layers size={15} />
                          Валидация · {formatInt(selectedResult.sizes.validation)} примеров
                        </b>
                        <small>
                          Матрицы ошибок: строки — факт, столбцы — прогноз. Зелёная диагональ — верные ответы,
                          красные ячейки — ошибки.
                        </small>
                      </div>
                      <div className="news10-matrix-grid">
                        <ConfusionMatrix
                          metrics={selectedResult.validation.transformer}
                          classes={classes}
                          model="transformer"
                        />
                        <ConfusionMatrix metrics={selectedResult.validation.tfidf} classes={classes} model="tfidf" />
                      </div>
                    </div>

                    {test ? (
                      <div className="news10-matrix-block is-test">
                        <div className="news10-matrix-head">
                          <div>
                            <b>
                              <CircleCheck size={15} />
                              Финальный тест · {formatInt(selectedResult.sizes.test)} примеров
                            </b>
                            <small>
                              Однократная оценка на отложенной тестовой выборке с весами лучшей эпохи валидации
                              (эпоха {selectedResult.best_epoch || '—'}). Обучение и повторный тест заблокированы.
                            </small>
                          </div>
                          <span className="news10-tag is-locked">
                            <Lock size={12} />
                            Запуск зафиксирован
                          </span>
                        </div>
                        <div className="news10-matrix-grid">
                          <ConfusionMatrix metrics={test.transformer} classes={classes} model="transformer" />
                          <ConfusionMatrix metrics={test.tfidf} classes={classes} model="tfidf" />
                        </div>
                      </div>
                    ) : (
                      <div className="news10-test-locked">
                        <Lock size={17} />
                        <div>
                          <b>
                            Финальный тест · {formatInt(selectedResult.sizes.test)} примеров отложенной выборки
                          </b>
                          <small>
                            Тест выполняется один раз с весами лучшей эпохи валидации (эпоха{' '}
                            {selectedResult.best_epoch || '—'}). После него продолжение обучения и повторный тест
                            блокируются.
                          </small>
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="news10-placeholder">
                    {isActiveSelected ? <LoaderCircle size={22} className="spin" /> : <Layers size={22} />}
                    <div>
                      <b>
                        {isActiveSelected
                          ? `Идёт ${selected.status === 'testing' ? 'тестирование' : 'обучение'} запуска ${idLabel(selected.id)}`
                          : selected.status === 'error'
                            ? 'Запуск завершился с ошибкой'
                            : 'У выбранного запуска пока нет результата'}
                      </b>
                      <small>
                        {isActiveSelected
                          ? 'Метрики, матрицы ошибок и график появятся после завершения; страница обновляется автоматически.'
                          : selected.status === 'error'
                            ? selected.error || 'Проверьте параметры и создайте новый запуск.'
                            : 'Выберите обученный запуск или обучите новый — тогда здесь появятся матрицы ошибок.'}
                      </small>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="news10-placeholder news10-placeholder-top">
                <Activity size={22} />
                <div>
                  <b>Выбранного запуска пока нет</b>
                  <small>Обучите первую модель в панели «Новый запуск» — она появится в журнале и станет выбранной.</small>
                </div>
              </div>
            )}
          </section>

          <section className="panel news10-panel news10-history-panel" aria-label="История обучения">
            <div className="news10-panel-head">
              <div>
                <h2>
                  <Layers size={18} />
                  История обучения по эпохам
                </h2>
                <div className="news10-sub">
                  Loss, accuracy и macro-F1 из истории выбранного запуска. Оранжевая линия — лучшая эпоха по
                  валидации{selectedResult?.best_epoch ? ` (${selectedResult.best_epoch})` : ''}.
                </div>
              </div>
              {selected && (
                <span className="news10-tag is-selected">
                  <Check size={13} />
                  {idLabel(selected.id)}
                </span>
              )}
            </div>
            {history.length > 0 ? (
              <div className="news10-history-wrap">
                <HistoryChart key={selected?.id ?? 'none'} history={history} bestEpoch={selectedResult?.best_epoch ?? 0} />
              </div>
            ) : (
              <div className="news10-placeholder">
                <Layers size={22} />
                <div>
                  <b>История эпох пока пуста</b>
                  <small>
                    После обучения выбранного запуска здесь появится график loss, accuracy и macro-F1 с отметкой
                    лучшей эпохи валидации.
                  </small>
                </div>
              </div>
            )}
          </section>
        </div>
      </div>

      {/* ---------- объяснение ---------- */}
      <section className="panel news10-panel news10-explain">
        <div className="news10-panel-head">
          <div>
            <h2>
              <CircleHelp size={18} />
              Как устроено сравнение
            </h2>
            <div className="news10-sub">
              Что именно обучается с нуля, как считается TF-IDF и что показывает подсветка слов.
            </div>
          </div>
        </div>
        <div className="news10-explain-grid">
          <article>
            <span className="news10-exp-ico">данные</span>
            <h3>BBC News: 2225 → 2102</h3>
            <p>
              В корпусе 2225 английских новостей пяти рубрик: business, entertainment, politics, sport, tech. Дубли
              удаляются по первым 32 токенам, остаётся 2102 текста. Разбиение 70/15/15 стратифицированное и
              фиксированное. В словаре до 8 000 токенов, включая два служебных: <code>&lt;pad&gt;</code> и <code>&lt;unk&gt;</code>.
            </p>
          </article>
          <article>
            <span className="news10-exp-ico">энкодер</span>
            <h3>Transformer с нуля, не BERT</h3>
            <p>
              Эмбеддинги слов складываются с позиционными эмбеддингами (если позиции включены), затем один слой
              self-attention с 2 или 4 головами, FFN, masked mean по реальным словам и линейный слой с softmax.
              Обучение — Adam на CPU, без предобученных весов.
            </p>
          </article>
          <article>
            <span className="news10-exp-ico">TF-IDF</span>
            <h3>Сходство с центроидами классов</h3>
            <p>
              Для каждой рубрики усредняем нормированные векторы TF-IDF обучающих статей.
              Получаем центроид — типичный профиль рубрики. Выбираем рубрику, с которой у нового текста
              максимальное косинусное сходство. Это мера сходства, а не вероятность.
            </p>
          </article>
          <article>
            <span className="news10-exp-ico">внимание</span>
            <h3>Подсветка слов по вниманию</h3>
            <p>
              Для выбранной головы веса внимания усредняются по всем запросам (словам текста). Чем насыщеннее цвет
              слова, тем больше средний вес внимания к нему. Это не важность слова для решения и не объяснение
              причины прогноза.
            </p>
          </article>
          <article>
            <span className="news10-exp-ico">обучение</span>
            <h3>Отмена, продолжение и один тест</h3>
            <p>
              Во время обучения сохраняются веса (checkpoint): запуск можно отменить и продолжить с последних весов,
              добавив новые эпохи. Финальный тест выполняется один раз с весами лучшей эпохи валидации; после него
              продолжение и повторный тест блокируются.
            </p>
          </article>
          <article>
            <span className="news10-exp-ico">текст</span>
            <h3>Классификация нового текста</h3>
            <p>
              Новый английский текст переводится в слова тем же словарём и обрезается до лимита слов выбранного
              запуска. Transformer заменяет слова вне словаря токеном <code>&lt;unk&gt;</code>, а TF-IDF пропускает их.
              Число таких слов показано под текстом.
            </p>
          </article>
        </div>
      </section>

      {/* ---------- модальное окно кода ---------- */}
      {codeOpen && (
        <div
          className="news10-modal"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setCodeOpen(false)
          }}
        >
          <div className="news10-modal-card is-wide" role="dialog" aria-modal="true" aria-label="Код Python нового запуска">
            <div className="news10-modal-head">
              <h3>
                <Code size={18} />
                Код Python · news.py
              </h3>
              <button
                type="button"
                className="news10-icon-btn"
                aria-label="Закрыть окно кода"
                onClick={() => setCodeOpen(false)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="news10-modal-body">
              <p>
                Автономный скрипт повторяет подготовку BBC News, архитектуру энкодера и сравнение с TF-IDF для
                параметров: <b>{configLine(cfg)}</b>.
              </p>
              <pre className="news10-code" tabIndex={0}>
                <code>{code}</code>
              </pre>
              {copied === 'err' && (
                <small className="news10-copy-err">Не удалось скопировать — выделите код вручную.</small>
              )}
            </div>
            <div className="news10-modal-actions">
              <button type="button" className="secondary" onClick={() => void copyCode()}>
                {copied === 'ok' ? <Check size={16} /> : <Copy size={16} />}
                {copied === 'ok' ? 'Скопировано' : 'Копировать'}
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  download(new Blob([code], { type: 'text/x-python;charset=utf-8' }), 'news.py')
                  setNotice('Файл news.py скачан.')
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
          className="news10-modal"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setConfirmRun(null)
          }}
        >
          <div className="news10-modal-card" role="alertdialog" aria-modal="true" aria-label="Подтверждение финального теста">
            <div className="news10-modal-head">
              <h3>
                <TestTube size={18} />
                Финальный тест {idLabel(confirmRun.id)}
              </h3>
              <button
                type="button"
                className="news10-icon-btn"
                aria-label="Закрыть подтверждение"
                onClick={() => setConfirmRun(null)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="news10-modal-body">
              <p>
                Будут оценены <b>{testCount > 0 ? formatInt(testCount) + ' примеров' : 'примеры'}</b> отложенной
                тестовой выборки. Тест выполнится один раз: с весами лучшей эпохи валидации
                {confirmRun.result ? ` (эпоха ${confirmRun.result.best_epoch || '—'})` : ''}.
              </p>
              <div className="news10-warning-box">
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
            <div className="news10-modal-actions">
              <button type="button" className="secondary" onClick={() => setConfirmRun(null)}>
                Отмена
              </button>
              <button type="button" className="primary" onClick={confirmFinalTest} disabled={anyBusy}>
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
