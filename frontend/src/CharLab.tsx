import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import {
  Activity,
  ArrowRight,
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Dices,
  Download,
  FlaskConical,
  History,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  TriangleAlert,
  X,
} from 'lucide-react'
import { api, download } from './api'
import { DEMO_TEXT } from './charDemo'
import {
  RUN_TOOLS,
  RunNotFound,
  currentRunRequest,
  resolveRequestedRun,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './charlab.css'

type ContextSize = 8 | 16 | 32
type HiddenSize = 32 | 64 | 128
type CharConfig = {
  architecture: 'char'
  text: string
  context: ContextSize
  hidden: HiddenSize
  epochs: number
  rate: number
  seed: number
}
type RunStatus = 'running' | 'done' | 'error' | 'cancelled'
type HistoryPoint = { epoch: number; loss: number }
type CharResult = {
  device: 'cpu'
  history: HistoryPoint[]
  params: number
  alphabet: string
  example: string
}
type Run = {
  id: string
  config: CharConfig
  created: string
  status: RunStatus
  error: string
  checkpoint: boolean
  result: CharResult | null
}
type Busy = { href: string; title: string }
type CharState = { ready: boolean; reason: string; busy: Busy | null; runs: Run[] }
type TopChar = { char: string; prob: number }
type GenerateResponse = { continuation: string; top: TopChar[] }
type Generation = {
  runId: string
  kind: 'example' | 'generated'
  prompt: string
  length: number
  temperature: number
  seed: number
  text: string
  top: TopChar[]
}

const CONTEXTS: ContextSize[] = [8, 16, 32]
const HIDDENS: HiddenSize[] = [32, 64, 128]
const STATUSES: RunStatus[] = ['running', 'done', 'error', 'cancelled']
const STATUS_LABELS: Record<RunStatus, string> = {
  running: 'Обучается',
  done: 'Готова',
  error: 'Ошибка',
  cancelled: 'Остановлена',
}
const DEFAULTS: CharConfig = {
  architecture: 'char',
  text: DEMO_TEXT,
  context: 16,
  hidden: 64,
  epochs: 50,
  rate: 0.01,
  seed: 42,
}
const GEN_DEFAULTS = { length: 120, temperature: 0.8, seed: 42 }

const failure = (e: unknown) =>
  e instanceof Error ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))
const formatInt = (value: number) =>
  Number.isFinite(value) ? Math.round(value).toLocaleString('ru-RU') : '—'
const formatRate = (value: number) =>
  Number.isFinite(value) ? value.toLocaleString('ru-RU', { maximumSignificantDigits: 4 }) : '—'
const formatTemp = (value: number) =>
  Number.isFinite(value) ? String(Number(value.toFixed(2))).replace('.', ',') : '—'
const formatLoss = (value: number) =>
  Number.isFinite(value) ? value.toFixed(4).replace('.', ',') : '—'
const formatPercent = (value: number) =>
  Number.isFinite(value) ? (100 * clamp(value, 0, 1)).toFixed(1).replace('.', ',') + '%' : '—'
const formatDate = (iso: string) => {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso || '—'
  return date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
const idLabel = (id: string) => '#' + (id.length > 8 ? id.slice(0, 8) : id)
const chars = (text: string) => Array.from(text)

function charLabel(ch: string, short = false) {
  if (ch === ' ') return short ? '␣' : '␣ пробел'
  if (ch === '\n') return short ? '↵' : '↵ перенос строки'
  if (ch === '\t') return short ? '⇥' : '⇥ табуляция'
  if (ch === '\r') return short ? '␍' : '␍ возврат каретки'
  return ch
}
const isGlyph = (ch: string) => ch !== ' ' && ch !== '\n' && ch !== '\t' && ch !== '\r'

function normalizeRun(raw: Run): Run {
  const cfg = raw?.config ?? ({} as Partial<CharConfig>)
  const result = raw?.result ?? null
  const rawHistory = result && Array.isArray(result.history) ? result.history : []
  return {
    id: String(raw?.id ?? ''),
    created: typeof raw?.created === 'string' ? raw.created : '',
    status: STATUSES.includes(raw?.status) ? raw.status : 'error',
    error: typeof raw?.error === 'string' ? raw.error : '',
    checkpoint: Boolean(raw?.checkpoint),
    config: {
      architecture: 'char',
      text: typeof cfg.text === 'string' ? cfg.text : '',
      context: (CONTEXTS.includes(cfg.context as ContextSize) ? cfg.context : 16) as ContextSize,
      hidden: (HIDDENS.includes(cfg.hidden as HiddenSize) ? cfg.hidden : 64) as HiddenSize,
      epochs: Number.isFinite(cfg.epochs) ? Number(cfg.epochs) : 50,
      rate: Number.isFinite(cfg.rate) ? Number(cfg.rate) : 0.01,
      seed: Number.isFinite(cfg.seed) ? Number(cfg.seed) : 42,
    },
    result: result
      ? {
          device: 'cpu',
          history: rawHistory
            .filter((point) => point && Number.isFinite(point.loss))
            .map((point) => ({ epoch: Number(point.epoch), loss: Number(point.loss) })),
          params: Number.isFinite(result.params) ? Number(result.params) : 0,
          alphabet: typeof result.alphabet === 'string' ? result.alphabet : '',
          example: typeof result.example === 'string' ? result.example : '',
        }
      : null,
  }
}

function normalizeState(raw: Partial<CharState> | null | undefined): CharState {
  const busy = raw?.busy
  return {
    ready: Boolean(raw?.ready),
    reason: typeof raw?.reason === 'string' ? raw.reason : '',
    busy:
      busy && typeof busy === 'object'
        ? {
            href: typeof busy.href === 'string' && busy.href ? busy.href : '#lab/l09/text',
            title: typeof busy.title === 'string' && busy.title ? busy.title : 'Другой запуск',
          }
        : null,
    runs: Array.isArray(raw?.runs)
      ? raw.runs
          .filter((run) => run && run.config?.architecture === 'char')
          .map((run) => normalizeRun(run))
      : [],
  }
}

const textProblem = (text: string) => {
  const length = chars(text).length
  if (length < 80 || length > 6000)
    return `Учебный текст: нужно от 80 до 6000 символов (сейчас ${formatInt(length)}).`
  const unique = new Set(chars(text)).size
  if (unique < 2 || unique > 128)
    return `В учебном тексте должно быть от 2 до 128 уникальных символов (сейчас ${unique}).`
  return ''
}

function validateConfig(cfg: CharConfig) {
  const problem = textProblem(cfg.text)
  if (problem) return problem
  if (!CONTEXTS.includes(cfg.context)) return 'Контекст: выберите 8, 16 или 32 последних символа.'
  if (!HIDDENS.includes(cfg.hidden)) return 'Скрытый слой GRU: выберите 32, 64 или 128.'
  if (!Number.isInteger(cfg.epochs) || cfg.epochs < 1 || cfg.epochs > 150)
    return 'Число эпох должно быть целым от 1 до 150.'
  if (!Number.isFinite(cfg.rate) || cfg.rate < 0.0001 || cfg.rate > 0.05)
    return 'Скорость обучения должна быть числом от 0,0001 до 0,05.'
  if (!Number.isInteger(cfg.seed) || cfg.seed < 0 || cfg.seed > 1000000)
    return 'Seed должен быть целым числом от 0 до 1 000 000.'
  return ''
}

function promptProblem(value: string, alphabet: string) {
  const list = chars(value)
  if (!list.length) return 'Введите начало текста — от 1 до 100 символов.'
  if (list.length > 100) return `Начало текста: не больше 100 символов (сейчас ${list.length}).`
  if (alphabet) {
    const missing = Array.from(new Set(list.filter((ch) => !alphabet.includes(ch))))
    if (missing.length)
      return `Нет в алфавите модели: ${missing
        .slice(0, 6)
        .map((ch) => '«' + charLabel(ch) + '»')
        .join(', ')}${missing.length > 6 ? ' и другие' : ''}.`
  }
  return ''
}

function promptForRun(run: Run | null) {
  if (!run) return chars(DEMO_TEXT.split('\n')[0]).slice(0, 40).join('')
  const alphabet = run.result?.alphabet ?? ''
  const text = run.config.text || DEMO_TEXT
  const firstLine = text.split('\n').find((line) => line.trim().length > 0)?.trim() ?? ''
  let candidate = chars(firstLine || text).slice(0, run.config.context).join('')
  if (alphabet) candidate = chars(candidate).filter((ch) => alphabet.includes(ch)).join('')
  if (!candidate)
    candidate = chars(text).find((ch) => !alphabet || alphabet.includes(ch)) ?? ''
  return chars(candidate).slice(0, 100).join('')
}

function randomSeed(current: number) {
  const next = Math.floor(Math.random() * 1000001)
  return next === current ? (next + 1) % 1000001 : next
}

function StatusBadge({ status }: { status: RunStatus }) {
  const Icon =
    status === 'running'
      ? LoaderCircle
      : status === 'done'
        ? CircleCheck
        : status === 'error'
          ? TriangleAlert
          : Square
  return (
    <span className={`char9-status is-${status}`}>
      <Icon size={12} className={status === 'running' ? 'spin' : undefined} />
      {STATUS_LABELS[status]}
    </span>
  )
}

function Segmented<T extends string | number>({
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
    <div className="char9-seg" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={String(option)}
          type="button"
          className={option === value ? 'active' : ''}
          aria-pressed={option === value}
          disabled={disabled}
          onClick={() => onChange(option)}
        >
          {String(option)}
        </button>
      ))}
    </div>
  )
}

function RangeControl({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
  disabled,
  hint,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  format: (value: number) => string
  onChange: (value: number) => void
  disabled?: boolean
  hint?: string
}) {
  const safe = Number.isFinite(value) ? clamp(value, min, max) : min
  const percent = max === min ? 0 : ((safe - min) / (max - min)) * 100
  return (
    <label className="char9-range">
      <span className="char9-range-head">
        <span>{label}</span>
        <b>{Number.isFinite(value) ? format(value) : '—'}</b>
      </span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={safe}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{
          background: `linear-gradient(to right, var(--violet) ${percent}%, #e7e8f0 ${percent}%)`,
        }}
      />
      <span className="char9-range-ends" aria-hidden="true">
        <span>
          {min}
          {hint ?? ''}
        </span>
        <span>
          {max}
          {hint ?? ''}
        </span>
      </span>
    </label>
  )
}

function LossChart({ history }: { history: HistoryPoint[] }) {
  const [hover, setHover] = useState<number | null>(null)
  const W = 560
  const H = 224
  const PL = 48
  const PR = 16
  const PT = 16
  const PB = 32
  const plotW = W - PL - PR
  const plotH = H - PT - PB
  const n = history.length
  const xAt = (index: number) => (n <= 1 ? PL + plotW / 2 : PL + (index / (n - 1)) * plotW)
  const valueOf = (point: HistoryPoint) => (Number.isFinite(point.loss) ? Math.max(0, point.loss) : 0)
  const losses = history.map(valueOf)
  const maxLoss = losses.length ? Math.max(...losses) : 0
  const yMax = maxLoss > 0 ? maxLoss * 1.12 : 1
  const yAt = (value: number) => PT + plotH - (clamp(value, 0, yMax) / yMax) * plotH
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((part) => yMax * part)
  const digits = yMax >= 5 ? 1 : yMax >= 1 ? 2 : yMax >= 0.1 ? 3 : 4
  const tickLabel = (value: number) => value.toFixed(digits).replace('.', ',')
  const stepX = Math.max(1, Math.ceil(n / 7))
  const xTicks: number[] = []
  for (let i = 0; i < n; i += stepX) xTicks.push(i)
  if (n > 0 && xTicks[xTicks.length - 1] !== n - 1) {
    if (xTicks.length > 1 && n - 1 - xTicks[xTicks.length - 1] < Math.max(1, Math.floor(stepX / 2)))
      xTicks.pop()
    xTicks.push(n - 1)
  }
  const active = hover !== null && hover >= 0 && hover < n ? hover : n - 1
  const shown = n > 0 ? history[active] : null
  const line = history
    .map((point, index) => `${index === 0 ? 'M' : 'L'}${xAt(index).toFixed(1)},${yAt(valueOf(point)).toFixed(1)}`)
    .join(' ')
  const area =
    n > 1
      ? `${line} L${xAt(n - 1).toFixed(1)},${(PT + plotH).toFixed(1)} L${xAt(0).toFixed(1)},${(PT + plotH).toFixed(1)} Z`
      : ''
  const best = losses.length ? Math.min(...losses) : NaN

  function move(e: ReactPointerEvent<SVGRectElement>) {
    const svg = e.currentTarget.ownerSVGElement
    if (!svg || !n) return
    const rect = svg.getBoundingClientRect()
    if (!rect.width) return
    const x = ((e.clientX - rect.left) / rect.width) * W
    const raw = n <= 1 ? 0 : ((x - PL) / plotW) * (n - 1)
    setHover(clamp(Math.round(raw), 0, n - 1))
  }

  return (
    <div className="char9-chart">
      <div className="char9-chart-head">
        <div>
          <b>Кривая потерь</b>
          <small>кросс-энтропия на всём учебном тексте после каждой эпохи</small>
        </div>
        {Number.isFinite(best) && <span className="char9-chart-best">мин. loss: {formatLoss(best)}</span>}
      </div>
      {n === 0 ? (
        <div className="char9-chart-empty">График появится после первой эпохи.</div>
      ) : (
        <>
          <svg
            className="char9-chart-svg"
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label="График потерь по эпохам обучения"
          >
            <defs>
              <linearGradient id="char9-loss-fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#6847ee" stopOpacity="0.24" />
                <stop offset="100%" stopColor="#6847ee" stopOpacity="0.02" />
              </linearGradient>
              <clipPath id="char9-loss-clip">
                <rect x={PL} y={PT} width={plotW} height={plotH} />
              </clipPath>
            </defs>
            {yTicks.map((tick, index) => {
              const y = yAt(tick)
              return (
                <g key={index}>
                  <line
                    x1={PL}
                    x2={W - PR}
                    y1={y}
                    y2={y}
                    stroke="#e8eaf3"
                    strokeWidth={1}
                    strokeDasharray={index === 0 ? undefined : '3 4'}
                  />
                  <text x={PL - 8} y={y + 4} textAnchor="end">
                    {tickLabel(tick)}
                  </text>
                </g>
              )
            })}
            {xTicks.map((index) => (
              <g key={index}>
                <line x1={xAt(index)} x2={xAt(index)} y1={PT} y2={PT + plotH} stroke="#f1f2f8" strokeWidth={1} />
                <text x={xAt(index)} y={H - 9} textAnchor="middle">
                  {history[index].epoch}
                </text>
              </g>
            ))}
            {area && <path d={area} fill="url(#char9-loss-fill)" clipPath="url(#char9-loss-clip)" />}
            <path
              d={line}
              fill="none"
              stroke="#6847ee"
              strokeWidth={2.4}
              strokeLinecap="round"
              strokeLinejoin="round"
              clipPath="url(#char9-loss-clip)"
            />
            {hover !== null && hover >= 0 && hover < n && (
              <line
                x1={xAt(hover)}
                x2={xAt(hover)}
                y1={PT}
                y2={PT + plotH}
                stroke="#c9c3e8"
                strokeWidth={1.2}
                strokeDasharray="3 3"
              />
            )}
            {n <= 80 &&
              history.map((point, index) => {
                const focused = hover !== null && index === active
                return (
                  <circle
                    key={index}
                    cx={xAt(index)}
                    cy={yAt(valueOf(point))}
                    r={focused ? 4.4 : n > 40 ? 2.2 : 3}
                    fill={focused ? '#6847ee' : '#fff'}
                    stroke="#6847ee"
                    strokeWidth={focused ? 2 : 1.7}
                  />
                )
              })}
            {(hover !== null || n === 1) && shown && (
              <circle
                cx={xAt(active)}
                cy={yAt(valueOf(shown))}
                r={4.8}
                fill="#6847ee"
                stroke="#fff"
                strokeWidth={2}
              />
            )}
            <rect
              x={PL}
              y={PT}
              width={plotW}
              height={plotH}
              fill="transparent"
              pointerEvents="all"
              onPointerMove={move}
              onPointerLeave={() => setHover(null)}
            />
          </svg>
          <div className="char9-chart-foot">
            {shown ? (
              <>
                <b>Эпоха {shown.epoch}</b>
                <span className="char9-chart-dot" />
                <span>loss: {formatLoss(shown.loss)}</span>
                <span className="char9-chart-foot-hint">наведите на график, чтобы посмотреть значение</span>
              </>
            ) : (
              <span>Наведите на график, чтобы посмотреть значения эпохи.</span>
            )}
          </div>
        </>
      )}
    </div>
  )
}

export default function CharLab(_props: { route?: string } = {}) {
  const [state, setState] = useState<CharState | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [actionError, setActionError] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [pending, setPending] = useState('')
  const [cfg, setCfg] = useState<CharConfig>({ ...DEFAULTS })

  const [prompt, setPrompt] = useState('')
  const [genLength, setGenLength] = useState(GEN_DEFAULTS.length)
  const [genTemp, setGenTemp] = useState(GEN_DEFAULTS.temperature)
  const [genSeed, setGenSeed] = useState(GEN_DEFAULTS.seed)
  const [generating, setGenerating] = useState(false)
  const [genError, setGenError] = useState('')
  const [generation, setGeneration] = useState<Generation | null>(null)

  const codeDialog = useRef<HTMLDialogElement>(null)
  const [code, setCode] = useState('')
  const [codeError, setCodeError] = useState('')
  const [codeLoading, setCodeLoading] = useState(false)

  const seq = useRef(0)
  const genSeq = useRef(0)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(RUN_TOOLS.l09char)

  const load = useCallback(async (silent = false) => {
    const ticket = ++seq.current
    try {
      const raw = await api<CharState>('char')
      if (ticket !== seq.current) return
      const next = normalizeState(raw)
      setState(next)
      setInitialError('')
      setSyncError('')
      const request = currentRunRequest()
      setSelectedId((current) => {
        if (request.hasRunParam) return resolveRequestedRun(next.runs, request.requestedId)?.id ?? null
        if (current && next.runs.some((run) => run.id === current)) return current
        return (next.runs.find((run) => run.status === 'done' && run.result?.example) ?? next.runs[0])?.id ?? null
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
      genSeq.current++
    }
  }, [load])

  const runs = state?.runs ?? []
  const activeRun = runs.find((run) => run.status === 'running') ?? null
  const activeId = activeRun?.id ?? null
  const externalBusy = Boolean(state?.busy)

  useEffect(() => {
    if ((!activeId && !externalBusy) || pending) return
    const timer = window.setInterval(() => {
      void load(true)
    }, 1600)
    return () => window.clearInterval(timer)
  }, [activeId, externalBusy, pending, load])

  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const selectedRun = explicitRun
    ? (requestedRun ?? null)
    : (runs.find((run) => run.id === selectedId) ?? runs[0] ?? null)
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const alphabet = selectedRun?.result?.alphabet ?? ''
  const canGenerate = Boolean(
    selectedRun &&
      selectedRun.result &&
      selectedRun.checkpoint && state?.ready && !externalBusy && !activeRun &&
      (selectedRun.status === 'done' || selectedRun.status === 'cancelled') &&
      alphabet.length > 0,
  )
  const selectedKey = selectedRun
    ? `${selectedRun.id}:${selectedRun.status}:${selectedRun.result?.example ? 'e' : ''}:${alphabet ? 'a' : ''}`
    : 'none'

  useEffect(() => {
    genSeq.current++
    setGenerating(false)
    setGenError('')
    if (!selectedRun) {
      setPrompt('')
      setGeneration(null)
      return
    }
    const nextPrompt = promptForRun(selectedRun)
    setPrompt(nextPrompt)
    const example = selectedRun.result?.example ?? ''
    if (selectedRun.status !== 'running' && selectedRun.result && example) {
      setGeneration({
        runId: selectedRun.id,
        kind: 'example',
        prompt: chars(selectedRun.config.text)[0],
        length: GEN_DEFAULTS.length,
        temperature: GEN_DEFAULTS.temperature,
        seed: GEN_DEFAULTS.seed,
        text: example,
        top: [],
      })
    } else {
      setGeneration(null)
    }
    // Сбрасываем генератор только при смене выбранного запуска или его статуса.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedKey])

  const update = (changes: Partial<CharConfig>) => setCfg((current) => ({ ...current, ...changes }))
  const updateGen = (changes: Partial<{ length: number; temperature: number; seed: number }>) => {
    if ('length' in changes) setGenLength(changes.length ?? GEN_DEFAULTS.length)
    if ('temperature' in changes) setGenTemp(changes.temperature ?? GEN_DEFAULTS.temperature)
    if ('seed' in changes) setGenSeed(changes.seed ?? GEN_DEFAULTS.seed)
  }
  const selectRun = (id: string) => {
    setSelectedId(id)
    runNav.selectRun(id)
    setActionError('')
    setGenError('')
  }
  const resetConfig = () => {
    setCfg({ ...DEFAULTS })
    setActionError('')
  }

  async function act(kind: 'create' | 'resume' | 'cancel', run?: Run) {
    if (pending) return
    if (kind === 'create') {
      const problem = validateConfig(cfg)
      if (problem) {
        setActionError(problem)
        return
      }
    }
    if (!run && kind !== 'create') return
    seq.current++
    setPending(kind === 'create' ? 'create' : `${kind}:${run!.id}`)
    setActionError('')
    try {
      const payload: CharConfig = {
        architecture: 'char',
        text: cfg.text,
        context: cfg.context,
        hidden: cfg.hidden,
        epochs: Math.round(cfg.epochs),
        rate: cfg.rate,
        seed: Math.round(cfg.seed),
      }
      const result = normalizeRun(
        kind === 'create'
          ? await api<Run>('neural', payload)
          : await api<Run>(`neural/${encodeURIComponent(run!.id)}/${kind}`, {}),
      )
      if (result.id) {
        setState((prev) => {
          if (!prev) return prev
          const exists = prev.runs.some((item) => item.id === result.id)
          const nextRuns =
            kind === 'create' && !exists
              ? [result, ...prev.runs]
              : prev.runs.map((item) => (item.id === result.id ? result : item))
          return { ...prev, runs: nextRuns }
        })
        setSelectedId(result.id)
        runNav.selectRun(result.id)
      }
      await load(true)
    } catch (e) {
      setActionError(failure(e))
      await load(true)
    } finally {
      setPending('')
    }
  }

  async function generate() {
    if (!selectedRun || generating || pending) return
    if (!canGenerate) return
    const problem = promptProblem(prompt, alphabet)
    if (problem) return
    if (!Number.isInteger(genLength) || genLength < 1 || genLength > 300) {
      setGenError('Длина продолжения должна быть целой от 1 до 300 символов.')
      return
    }
    if (!Number.isFinite(genTemp) || genTemp < 0.1 || genTemp > 2) {
      setGenError('Температура должна быть числом от 0,1 до 2.')
      return
    }
    if (!Number.isInteger(genSeed) || genSeed < 0 || genSeed > 1000000) {
      setGenError('Seed должен быть целым числом от 0 до 1 000 000.')
      return
    }
    const runId = selectedRun.id
    const snapshot = {
      runId,
      kind: 'generated' as const,
      prompt,
      length: genLength,
      temperature: genTemp,
      seed: genSeed,
    }
    const ticket = ++genSeq.current
    setGenerating(true)
    setGenError('')
    try {
      const res = await api<GenerateResponse>(`char/${encodeURIComponent(runId)}/generate`, {
        prompt: snapshot.prompt,
        temperature: snapshot.temperature,
        length: snapshot.length,
        seed: snapshot.seed,
      })
      if (ticket !== genSeq.current) return
      const top = Array.isArray(res?.top)
        ? res.top
            .filter((item) => item && typeof item.char === 'string')
            .map((item) => ({ char: item.char, prob: Number(item.prob) }))
            .filter((item) => Number.isFinite(item.prob))
            .slice(0, 8)
        : []
      setGeneration({
        ...snapshot,
        text: typeof res?.continuation === 'string' ? res.continuation : '',
        top,
      })
    } catch (e) {
      if (ticket === genSeq.current) setGenError(failure(e))
    } finally {
      if (ticket === genSeq.current) setGenerating(false)
    }
  }

  async function openCode() {
    setCode('')
    setCodeError('')
    codeDialog.current?.showModal()
    const problem = validateConfig(cfg)
    if (problem) {
      setCodeError(problem)
      return
    }
    setCodeLoading(true)
    try {
      const payload: CharConfig = {
        architecture: 'char',
        text: cfg.text,
        context: cfg.context,
        hidden: cfg.hidden,
        epochs: Math.round(cfg.epochs),
        rate: cfg.rate,
        seed: Math.round(cfg.seed),
      }
      const res = await api<{ code: string }>('neural/code', payload)
      setCode(typeof res?.code === 'string' ? res.code : '')
    } catch (e) {
      setCodeError(failure(e))
    } finally {
      setCodeLoading(false)
    }
  }

  const textLength = chars(cfg.text).length
  const uniqueCount = new Set(chars(cfg.text)).size
  const textOk = textLength >= 80 && textLength <= 6000
  const uniqueOk = uniqueCount >= 2 && uniqueCount <= 128
  const textError = textOk && uniqueOk ? '' : textProblem(cfg.text)
  const promptError = canGenerate ? promptProblem(prompt, alphabet) : ''
  const promptLength = chars(prompt).length
  const epochsValid = Number.isInteger(cfg.epochs) && cfg.epochs >= 1 && cfg.epochs <= 150
  const rateValid = Number.isFinite(cfg.rate) && cfg.rate >= 0.0001 && cfg.rate <= 0.05
  const trainSeedValid = Number.isInteger(cfg.seed) && cfg.seed >= 0 && cfg.seed <= 1000000
  const busy = pending !== '' || generating
  const startDisabled = !state?.ready || busy || Boolean(state?.busy) || Boolean(activeRun)
  const canResume = Boolean(
    selectedRun && selectedRun.checkpoint && !startDisabled,
  )

  const currentGeneration = generation && selectedRun && generation.runId === selectedRun.id ? generation : null
  const generationDirty =
    currentGeneration?.kind === 'generated' &&
    (currentGeneration.prompt !== prompt ||
      currentGeneration.length !== genLength ||
      currentGeneration.temperature !== genTemp ||
      currentGeneration.seed !== genSeed)

  const alphabetChars = Array.from(new Set(chars(alphabet)))
  const genSeedValid = Number.isInteger(genSeed) && genSeed >= 0 && genSeed <= 1000000

  function renderOutput(gen: Generation) {
    const prefix = gen.prompt
    const rest = gen.kind === 'example' ? gen.text.slice(prefix.length) : gen.text
    return (
      <div className="char9-output" aria-live="polite">
        {prefix && (
          <span className="char9-prefix" title="Исходное начало текста (prompt)">
            {prefix}
          </span>
        )}
        <span className="char9-generated">{rest}</span>
      </div>
    )
  }

  return (
    <div className="char9-page">
      <div className="headline char9-headline">
        <div className="char9-headline-main">
          <h1>
            Посимвольная генерация <span className="badge">L09 · GRU</span>
          </h1>
          <p className="char9-lead">
            Учебная посимвольная модель продолжает ваш текст. Обучите её на демо-корпусе или на своём
            фрагменте, а затем смотрите, как GRU выбирает следующий символ.
          </p>
        </div>
        <div className="row actions char9-links">
          <a className="secondary" href="#lab/l09">
            <FlaskConical />
            Ячейки RNN
          </a>
          <a className="secondary" href="#course/8/4">
            <BookOpen />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l09">
            <CircleCheck />
            Упражнения
          </a>
        </div>
      </div>

      {state && !state.ready && (
        <div className="message error char9-alert" role="alert">
          <TriangleAlert size={19} />
          <div>
            <b>Обучение сейчас недоступно</b>
            <p>{state.reason || 'Сервер не готов запускать посимвольную модель.'}</p>
          </div>
        </div>
      )}
      {actionError && (
        <div className="message error char9-alert" role="alert">
          <TriangleAlert size={18} />
          <span>{actionError}</span>
        </div>
      )}
      {syncError && (
        <div className="char9-sync" role="status">
          <RefreshCw size={16} />
          <span>Не удалось обновить состояние: {syncError}</span>
          <button type="button" className="link char9-retry" onClick={() => void load(true)}>
            Повторить
          </button>
        </div>
      )}
      {state && (state.busy || activeRun) && (
        <div className="char9-busy" role="status">
          <Activity size={18} />
          <div className="char9-busy-text">
            <b>{state.busy ? `Сейчас выполняется запуск: ${state.busy.title}.` : 'Идёт обучение GRU.'}</b>
            <small>
              Обучение и генерация текста станут доступны после завершения текущего задания.
            </small>
          </div>
          {activeRun && (
            <button
              type="button"
              className="secondary char9-danger char9-busy-cancel"
              disabled={busy}
              onClick={() => void act('cancel', activeRun)}
            >
              {pending === `cancel:${activeRun.id}` ? (
                <LoaderCircle className="spin" size={16} />
              ) : (
                <Square size={14} />
              )}
              Отменить
            </button>
          )}
          {state.busy && <a className="link char9-busy-link" href={state.busy.href}>
            Перейти <ArrowRight size={14} />
          </a>}
        </div>
      )}

      {loading && !state ? (
        <div className="panel empty">
          <LoaderCircle className="spin" size={28} />
          <span>Загружаем журнал запусков…</span>
        </div>
      ) : !state ? (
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
        <div className="char9-layout">
          <aside className="char9-side">
            <section className="panel char9-panel char9-controls" aria-label="Параметры нового обучения">
              <div className="panel-head">
                <SlidersHorizontal size={19} />
                <h2>Новое обучение</h2>
                <button
                  type="button"
                  className="icon"
                  title="Сбросить параметры и вернуть демо-текст"
                  aria-label="Сбросить параметры и вернуть демо-текст"
                  disabled={busy}
                  onClick={resetConfig}
                >
                  <RotateCcw size={17} />
                </button>
              </div>
              <div className="char9-form">
                <div className="char9-section">
                  <div className="char9-section-head">
                    <b>Учебный текст</b>
                    <button
                      type="button"
                      className="link"
                      disabled={busy}
                      title="Вставить оригинальный демо-корпус о звёздах, лесе и погоде"
                      onClick={() => update({ text: DEMO_TEXT })}
                    >
                      <Sparkles size={14} />
                      Демо-текст
                    </button>
                  </div>
                  <textarea
                    className="char9-corpus-input"
                    aria-label="Учебный текст корпуса"
                    spellCheck={false}
                    value={cfg.text}
                    disabled={busy}
                    onChange={(e) => update({ text: e.target.value })}
                  />
                  <div className="char9-corpus-meta">
                    <span className={textOk ? 'char9-good' : 'char9-bad'}>
                      {formatInt(textLength)} / 6000 символов
                    </span>
                    <span className={uniqueOk ? 'char9-good' : 'char9-bad'}>
                      {uniqueCount} уник. симв.
                    </span>
                  </div>
                  {textError ? (
                    <small className="char9-err">{textError}</small>
                  ) : (
                    <small className="char9-hint">
                      80–6000 символов, 2–128 уникальных. Модель учится на всём тексте без тестовой
                      выборки.
                    </small>
                  )}
                </div>

                <div className="char9-section">
                  <div className="char9-section-head">
                    <b>Архитектура и обучение</b>
                    <small>Embedding 16 · GRU · Linear</small>
                  </div>
                  <div className="char9-field">
                    <span className="char9-label">Длина контекста в символах</span>
                    <Segmented
                      label="Контекст"
                      value={cfg.context}
                      options={CONTEXTS}
                      disabled={busy}
                      onChange={(context) => update({ context })}
                    />
                  </div>
                  <div className="char9-field">
                    <span className="char9-label">Скрытый слой GRU</span>
                    <Segmented
                      label="Скрытый слой GRU"
                      value={cfg.hidden}
                      options={HIDDENS}
                      disabled={busy}
                      onChange={(hidden) => update({ hidden })}
                    />
                  </div>
                  <RangeControl
                    label="Эпох за запуск"
                    value={cfg.epochs}
                    min={1}
                    max={150}
                    step={1}
                    disabled={busy}
                    format={(value) => String(Math.round(value))}
                    onChange={(epochs) => update({ epochs })}
                  />
                  <div className="char9-pair">
                    <label className="char9-field">
                      <span className="char9-label">Скорость обучения (rate)</span>
                      <input
                        className="char9-input"
                        type="number"
                        inputMode="decimal"
                        min={0.0001}
                        max={0.05}
                        step={0.001}
                        value={Number.isFinite(cfg.rate) ? cfg.rate : ''}
                        aria-invalid={!rateValid}
                        aria-label="Скорость обучения"
                        disabled={busy}
                        onChange={(e) =>
                          update({ rate: e.target.value === '' ? Number.NaN : Number(e.target.value) })
                        }
                      />
                      <small className={rateValid ? 'char9-hint' : 'char9-err'}>
                        Adam · от 0,0001 до 0,05
                      </small>
                    </label>
                    <label className="char9-field">
                      <span className="char9-label">Seed обучения</span>
                      <div className="char9-seed-row">
                        <input
                          className="char9-input"
                          type="number"
                          inputMode="numeric"
                          min={0}
                          max={1000000}
                          step={1}
                          value={Number.isFinite(cfg.seed) ? cfg.seed : ''}
                          aria-invalid={!trainSeedValid}
                          aria-label="Seed обучения"
                          disabled={busy}
                          onChange={(e) =>
                            update({ seed: e.target.value === '' ? Number.NaN : Number(e.target.value) })
                          }
                          onBlur={() =>
                            update({
                              seed: Number.isFinite(cfg.seed)
                                ? clamp(Math.round(cfg.seed), 0, 1000000)
                                : DEFAULTS.seed,
                            })
                          }
                        />
                        <button
                          type="button"
                          className="secondary char9-dice"
                          title="Случайный seed обучения"
                          aria-label="Случайный seed обучения"
                          disabled={busy}
                          onClick={() => update({ seed: randomSeed(Number.isFinite(cfg.seed) ? cfg.seed : -1) })}
                        >
                          <Dices size={17} />
                        </button>
                      </div>
                      <small className={trainSeedValid ? 'char9-hint' : 'char9-err'}>
                        целое 0…1 000 000
                      </small>
                    </label>
                  </div>
                </div>

                <div className="char9-section">
                  <button
                    type="button"
                    className="primary char9-train"
                    disabled={startDisabled}
                    onClick={() => void act('create')}
                  >
                    {pending === 'create' || activeRun ? (
                      <LoaderCircle className="spin" size={18} />
                    ) : (
                      <Play size={17} fill="currentColor" />
                    )}
                    {pending === 'create'
                      ? 'Запускаем…'
                      : activeRun
                        ? 'Идёт обучение…'
                        : 'Обучить новую модель'}
                  </button>
                  <button type="button" className="secondary char9-code-btn" onClick={() => void openCode()}>
                    <Code2 size={16} />
                    Python-код · char_gru.py
                  </button>
                  {activeRun && (
                    <small className="char9-hint">
                      Активный запуск {idLabel(activeRun.id)} идёт сейчас. Дождитесь завершения или
                      отмените его, чтобы начать новый.
                    </small>
                  )}
                  {!state.ready && (
                    <small className="char9-hint">Запуск станет доступен, когда сервер будет готов.</small>
                  )}
                </div>
              </div>
            </section>
          </aside>

          <div className="char9-main">
            {missingRun ? (
              <RunNotFound
                runId={runNav.requestedId}
                journalHref={journalHref}
                labHref={runNav.labHref}
              />
            ) : (
              <>
            <section className="panel char9-panel char9-generator" aria-label="Генератор текста">
              <div className="panel-head">
                <Sparkles size={19} />
                <h2>Генератор по сохранённой модели</h2>
                {selectedRun && <StatusBadge status={selectedRun.status} />}
              </div>
              <div className="char9-gen-body">
                <div className="char9-model-row">
                  <label className="char9-model-pick">
                    <span className="char9-label">Сохранённая модель</span>
                    <div className="char9-select-wrap">
                      <select
                        className="char9-select"
                        aria-label="Сохранённая модель"
                        value={selectedRun?.id ?? ''}
                        disabled={!runs.length || generating}
                        onChange={(e) => selectRun(e.target.value)}
                      >
                        {!runs.length && <option value="">Сохранённых моделей пока нет</option>}
                        {runs.map((run) => (
                          <option key={run.id} value={run.id}>
                            Запуск {idLabel(run.id)} · {STATUS_LABELS[run.status]} · {formatDate(run.created)}
                          </option>
                        ))}
                      </select>
                      <ChevronDown size={16} />
                    </div>
                  </label>
                  {selectedRun && (
                    <div className="char9-model-facts">
                      <span>контекст {selectedRun.config.context}</span>
                      <span>GRU {selectedRun.config.hidden}</span>
                      <span>rate {formatRate(selectedRun.config.rate)}</span>
                      <span>seed {selectedRun.config.seed}</span>
                    </div>
                  )}
                </div>

                <div className="char9-prompt-block">
                  <div className="char9-prompt-head">
                    <label className="char9-label" htmlFor="char9-prompt">
                      Начало текста (prompt)
                    </label>
                    <div className="char9-prompt-tools">
                      <small className={promptError && canGenerate ? 'char9-bad' : 'char9-hint'}>
                        {promptLength} / 100
                      </small>
                      <button
                        type="button"
                        className="link"
                        title="Подставить начало корпуса выбранной модели"
                        disabled={!selectedRun || generating}
                        onClick={() => {
                          setPrompt(promptForRun(selectedRun))
                          setGenError('')
                        }}
                      >
                        <RotateCcw size={14} />
                        Начало из текста
                      </button>
                    </div>
                  </div>
                  <textarea
                    id="char9-prompt"
                    className="char9-prompt-input"
                    rows={2}
                    spellCheck={false}
                    value={prompt}
                    disabled={!selectedRun || !canGenerate || generating}
                    placeholder={
                      selectedRun ? 'Введите 1–100 символов из алфавита модели…' : 'Сначала обучите модель'
                    }
                    onChange={(e) => setPrompt(e.target.value)}
                  />
                  {promptError && canGenerate ? (
                    <small className="char9-err">{promptError}</small>
                  ) : (
                    <small className="char9-hint">
                      {selectedRun && alphabetChars.length
                        ? `Только символы алфавита выбранной модели · ${alphabetChars.length} симв.`
                        : 'Начало текста должно состоять из символов алфавита выбранной модели.'}
                    </small>
                  )}
                </div>

                <div className="char9-gen-controls">
                  <RangeControl
                    label="Длина продолжения"
                    value={genLength}
                    min={1}
                    max={300}
                    step={1}
                    disabled={!canGenerate || generating}
                    format={(value) => Math.round(value) + ' симв.'}
                    onChange={(length) => updateGen({ length })}
                  />
                  <RangeControl
                    label="Температура"
                    value={genTemp}
                    min={0.1}
                    max={2}
                    step={0.05}
                    disabled={!canGenerate || generating}
                    format={formatTemp}
                    onChange={(temperature) => updateGen({ temperature })}
                  />
                  <label className="char9-field">
                    <span className="char9-label">Seed генерации</span>
                    <div className="char9-seed-row">
                      <input
                        className="char9-input"
                        type="number"
                        inputMode="numeric"
                        min={0}
                        max={1000000}
                        step={1}
                        value={Number.isFinite(genSeed) ? genSeed : ''}
                        aria-invalid={!genSeedValid}
                        aria-label="Seed генерации"
                        disabled={!canGenerate || generating}
                        onChange={(e) =>
                          setGenSeed(e.target.value === '' ? Number.NaN : Number(e.target.value))
                        }
                        onBlur={() =>
                          setGenSeed(
                            Number.isFinite(genSeed)
                              ? clamp(Math.round(genSeed), 0, 1000000)
                              : GEN_DEFAULTS.seed,
                          )
                        }
                      />
                      <button
                        type="button"
                        className="secondary char9-seed-btn"
                        title="Сменить seed генерации"
                        disabled={!canGenerate || generating}
                        onClick={() => setGenSeed(randomSeed(Number.isFinite(genSeed) ? genSeed : -1))}
                      >
                        <Dices size={16} />
                        Сменить seed
                      </button>
                    </div>
                    <small className={genSeedValid ? 'char9-hint' : 'char9-err'}>
                      целое 0…1 000 000 · одинаковый seed повторяет результат
                    </small>
                  </label>
                </div>
                <small className="char9-hint">
                  Температура: ниже 1 — осторожнее и ближе к частым продолжениям, выше 1 — разнообразнее и
                  рискованнее. Обычно генерация занимает около 1–2 секунд.
                </small>

                <div className="char9-gen-actions">
                  <button
                    type="button"
                    className="primary char9-generate"
                    disabled={!canGenerate || generating || Boolean(promptError)}
                    onClick={() => void generate()}
                  >
                    {generating ? (
                      <LoaderCircle className="spin" size={18} />
                    ) : (
                      <Play size={17} fill="currentColor" />
                    )}
                    {generating ? 'Генерируем…' : 'Продолжить текст'}
                  </button>
                  {selectedRun && (
                    <small className="char9-hint">
                      {canGenerate
                        ? 'Результат остаётся на экране, пока вы меняете настройки следующего запуска.'
                        : selectedRun.status === 'running'
                          ? 'Модель ещё обучается — генератор станет доступен после завершения.'
                          : 'Для этого запуска нет сохранённой модели.'}
                    </small>
                  )}
                </div>

                {genError && (
                  <div className="message error char9-alert" role="alert">
                    <TriangleAlert size={17} />
                    <span>{genError}</span>
                  </div>
                )}

                {generating ? (
                  <div className="char9-waiting" role="status">
                    <LoaderCircle className="spin" size={22} />
                    <div>
                      <b>Модель продолжает текст…</b>
                      <small>
                        Начало: «{clampText(prompt, 80)}» · длина {Number.isFinite(genLength) ? genLength : '—'} ·
                        температура {formatTemp(genTemp)} · seed {Number.isFinite(genSeed) ? genSeed : '—'}
                      </small>
                    </div>
                  </div>
                ) : currentGeneration ? (
                  <div className="char9-result-box">
                    <div className="char9-result-head">
                      <span
                        className={
                          'char9-result-kind' + (currentGeneration.kind === 'generated' ? ' is-generated' : '')
                        }
                      >
                        {currentGeneration.kind === 'generated' ? (
                          <>
                            <Sparkles size={13} /> Результат генерации
                          </>
                        ) : (
                          <>
                            <History size={13} /> Пример сохранённой модели
                          </>
                        )}
                      </span>
                      <small className="char9-result-meta">
                        {currentGeneration.kind === 'generated'
                          ? `начало: «${clampText(currentGeneration.prompt, 60)}» · длина ${currentGeneration.length} · температура ${formatTemp(currentGeneration.temperature)} · seed ${currentGeneration.seed}`
                          : 'Пример с первого символа обучающего текста. Задайте своё начало и нажмите «Продолжить текст».'}
                      </small>
                    </div>
                    {renderOutput(currentGeneration)}
                    {generationDirty && (
                      <div className="char9-note" role="status">
                        Показан предыдущий результат генерации. Изменённые настройки применятся при
                        следующем нажатии «Продолжить текст».
                      </div>
                    )}
                    {currentGeneration.kind === 'generated' ? (
                      currentGeneration.top.length > 0 ? (
                        <div className="char9-top">
                          <div className="char9-top-head">
                            <b>Вероятности сразу после начала</b>
                            <small>топ-8 символов-кандидатов на следующую позицию</small>
                          </div>
                          <div className="char9-top-list" role="list">
                            {currentGeneration.top.map((item, index) => {
                              const prob = clamp(Number.isFinite(item.prob) ? item.prob : 0, 0, 1)
                              return (
                                <div className="char9-top-row" role="listitem" key={index}>
                                  <span
                                    className={'char9-top-char' + (isGlyph(item.char) ? ' is-glyph' : '')}
                                    title={charLabel(item.char)}
                                  >
                                    {charLabel(item.char)}
                                  </span>
                                  <div className="char9-top-track" aria-hidden="true">
                                    <i style={{ width: `${prob * 100}%` }} />
                                  </div>
                                  <span className="char9-top-value">{formatPercent(prob)}</span>
                                </div>
                              )
                            })}
                          </div>
                        </div>
                      ) : (
                        <small className="char9-hint">
                          Распределение вероятностей для этого результата не пришло.
                        </small>
                      )
                    ) : (
                      <small className="char9-hint">
                        Топ-8 вероятностей следующих символов появится здесь после вашей генерации.
                      </small>
                    )}
                  </div>
                ) : (
                  <div className="char9-waiting is-quiet">
                    {selectedRun?.status === 'running' ? (
                      <LoaderCircle className="spin" size={22} />
                    ) : (
                      <Sparkles size={22} />
                    )}
                    <div>
                      <b>
                        {!selectedRun
                          ? 'Сохранённых моделей пока нет'
                          : selectedRun.status === 'running'
                            ? 'Модель обучается…'
                            : 'Нет примера для показа'}
                      </b>
                      <small>
                        {!selectedRun
                          ? 'Обучите первую модель в панели «Новое обучение» — здесь сразу появится её пример и генератор.'
                          : selectedRun.status === 'running'
                            ? 'Как только обучение завершится, здесь появится сохранённый пример, а генератор станет доступен.'
                            : 'Нажмите «Продолжить текст», чтобы получить результат по сохранённой модели.'}
                      </small>
                    </div>
                  </div>
                )}
              </div>
            </section>

            <section className="panel char9-panel" aria-label="Выбранный запуск">
              <div className="panel-head">
                <History size={19} />
                <h2>Выбранный запуск</h2>
                {selectedRun && <StatusBadge status={selectedRun.status} />}
              </div>
              {!selectedRun ? (
                <div className="char9-run-body">
                  <p className="char9-hint">
                    Запусков пока нет. Настройте текст и параметры слева и нажмите «Обучить новую модель».
                  </p>
                </div>
              ) : (
                <div className="char9-run-body">
                  <div className="char9-run-head">
                    <div className="char9-run-title">
                      <b>Запуск {idLabel(selectedRun.id)}</b>
                      <small>
                        {formatDate(selectedRun.created)} · корпус {formatInt(chars(selectedRun.config.text).length)}{' '}
                        симв. · {new Set(chars(selectedRun.config.text)).size} уник.
                      </small>
                    </div>
                    <div className="char9-run-actions">
                      {selectedRun.status === 'running' && (
                        <button
                          type="button"
                          className="secondary char9-danger"
                          disabled={busy}
                          onClick={() => void act('cancel', selectedRun)}
                        >
                          {pending === `cancel:${selectedRun.id}` ? (
                            <LoaderCircle className="spin" size={16} />
                          ) : (
                            <Square size={14} />
                          )}
                          {pending === `cancel:${selectedRun.id}` ? 'Останавливаем…' : 'Отменить обучение'}
                        </button>
                      )}
                      {selectedRun.checkpoint && selectedRun.status !== 'running' && (
                        <button
                          type="button"
                          className="secondary"
                          disabled={!canResume}
                          title={
                            state.busy
                              ? 'Дождитесь завершения активного запуска или отмените его.'
                              : 'Продолжить обучение с сохранённой контрольной точки'
                          }
                          onClick={() => void act('resume', selectedRun)}
                        >
                          {pending === `resume:${selectedRun.id}` ? (
                            <LoaderCircle className="spin" size={16} />
                          ) : (
                            <Play size={16} fill="currentColor" />
                          )}
                          {pending === `resume:${selectedRun.id}` ? 'Продолжаем…' : 'Продолжить обучение'}
                        </button>
                      )}
                    </div>
                  </div>

                  {selectedRun.error && (
                    <div
                      className={
                        selectedRun.status === 'error'
                          ? 'message error char9-alert'
                          : 'char9-run-note'
                      }
                      role={selectedRun.status === 'error' ? 'alert' : 'status'}
                    >
                      {selectedRun.status === 'error' && <TriangleAlert size={17} />}
                      <span>{selectedRun.error}</span>
                    </div>
                  )}
                  {selectedRun.checkpoint && selectedRun.status !== 'running' && state.busy && (
                    <small className="char9-hint">
                      Продолжение станет доступно, когда завершится активный запуск.
                    </small>
                  )}

                  <div className="char9-stats">
                    <div className="char9-stat">
                      <small>Эпох в истории</small>
                      <b>
                        {selectedRun.result?.history?.length
                          ? selectedRun.result.history[selectedRun.result.history.length - 1].epoch
                          : selectedRun.status === 'running'
                            ? '…'
                            : '0'}
                      </b>
                    </div>
                    <div className="char9-stat">
                      <small>Последний loss</small>
                      <b>
                        {selectedRun.result?.history?.length
                          ? formatLoss(selectedRun.result.history[selectedRun.result.history.length - 1].loss)
                          : '—'}
                      </b>
                    </div>
                    <div className="char9-stat">
                      <small>Параметров</small>
                      <b>{selectedRun.result ? formatInt(selectedRun.result.params) : '—'}</b>
                    </div>
                    <div className="char9-stat">
                      <small>Алфавит</small>
                      <b>{alphabetChars.length ? `${alphabetChars.length} симв.` : '—'}</b>
                    </div>
                    <div className="char9-stat">
                      <small>Контекст</small>
                      <b>{selectedRun.config.context} симв.</b>
                    </div>
                    <div className="char9-stat">
                      <small>Скрытый слой</small>
                      <b>GRU {selectedRun.config.hidden}</b>
                    </div>
                    <div className="char9-stat">
                      <small>Скорость (Adam)</small>
                      <b>{formatRate(selectedRun.config.rate)}</b>
                    </div>
                    <div className="char9-stat">
                      <small>Seed · эпох за запуск</small>
                      <b>
                        {selectedRun.config.seed} · {selectedRun.config.epochs}
                      </b>
                    </div>
                  </div>

                  {alphabetChars.length > 0 && (
                    <details className="char9-alpha">
                      <summary>Алфавит модели · {alphabetChars.length} символов</summary>
                      <div className="char9-alpha-chips">
                        {alphabetChars.map((ch, index) => (
                          <span key={index} title={charLabel(ch)}>
                            {charLabel(ch, true)}
                          </span>
                        ))}
                      </div>
                    </details>
                  )}

                  <LossChart key={selectedRun.id} history={selectedRun.result?.history ?? []} />

                  <details className="char9-corpus" key={selectedRun.id} open>
                    <summary>
                      Корпус выбранной модели · {formatInt(chars(selectedRun.config.text).length)} символов,{' '}
                      {new Set(chars(selectedRun.config.text)).size} уникальных
                    </summary>
                    <pre tabIndex={0}>{selectedRun.config.text}</pre>
                  </details>
                </div>
              )}
            </section>
              </>
            )}

            {!missingRun && <section className="panel char9-panel" aria-label="Сохранённые запуски">
              <div className="panel-head">
                <History size={19} />
                <h2>Сохранённые запуски</h2>
                <span className="char9-count">{runs.length}</span>
              </div>
              {!runs.length ? (
                <div className="char9-run-body">
                  <p className="char9-hint">
                    Сохранённых запусков пока нет. Первая обученная модель появится здесь, и её можно будет
                    выбрать для продолжения или новой генерации.
                  </p>
                </div>
              ) : (
                <div className="char9-runs-list">
                  {runs.map((run) => {
                    const history = run.result?.history ?? []
                    const lastLoss = history.length ? history[history.length - 1].loss : Number.NaN
                    const selected = run.id === selectedRun?.id
                    const preview = (run.config.text.split('\n').find((line) => line.trim()) ?? '').trim()
                    return (
                      <button
                        key={run.id}
                        type="button"
                        className={'char9-run-item' + (selected ? ' selected' : '')}
                        aria-pressed={selected}
                        onClick={() => selectRun(run.id)}
                      >
                        <span className="char9-run-item-main">
                          <span className="char9-run-item-top">
                            <b>Запуск {idLabel(run.id)}</b>
                            <StatusBadge status={run.status} />
                          </span>
                          <small className="char9-run-item-meta">
                            {formatDate(run.created)} · история {history.length ? `до эпохи ${history[history.length - 1].epoch}` : 'пуста'} ·
                            контекст {run.config.context} · GRU {run.config.hidden} · rate{' '}
                            {formatRate(run.config.rate)} · seed {run.config.seed}
                          </small>
                          <small className="char9-run-item-sub">
                            {Number.isFinite(lastLoss) ? `loss ${formatLoss(lastLoss)} · ` : ''}
                            {formatInt(chars(run.config.text).length)} симв. · корпус: «{clampText(preview, 54)}»
                          </small>
                        </span>
                      </button>
                    )
                  })}
                </div>
              )}
            </section>}

            <section className="panel char9-panel char9-explain" aria-label="Как устроена модель">
              <div className="panel-head">
                <BookOpen size={19} />
                <h2>Как это работает</h2>
              </div>
              <div className="char9-explain-body">
                <div className="char9-flow" role="img" aria-label="Схема: Embedding 16, один слой GRU, Linear, вероятности символов">
                  <div className="char9-flow-node">
                    <b>Символ</b>
                    <small>вход</small>
                  </div>
                  <span className="char9-flow-arrow">→</span>
                  <div className="char9-flow-node">
                    <b>Embedding 16</b>
                    <small>вектор символа</small>
                  </div>
                  <span className="char9-flow-arrow">→</span>
                  <div className="char9-flow-node">
                    <b>GRU · 1 слой</b>
                    <small>скрытое состояние</small>
                  </div>
                  <span className="char9-flow-arrow">→</span>
                  <div className="char9-flow-node">
                    <b>Linear</b>
                    <small>логиты → softmax</small>
                  </div>
                  <span className="char9-flow-arrow">→</span>
                  <div className="char9-flow-node is-accent">
                    <b>Следующий символ</b>
                    <small>вероятности</small>
                  </div>
                </div>
                <ul className="char9-facts">
                  <li>
                    <b>Архитектура.</b> Embedding 16 превращает каждый символ в вектор длины 16, один слой
                    GRU обрабатывает последовательность, а Linear выдаёт оценки для каждого символа.
                    После деления на температуру softmax превращает их в вероятности.
                  </li>
                  <li>
                    <b>Контекст.</b> При генерации модель видит только конец текста. Размер окна в символах:{' '}
                    <b>{selectedRun?.config.context ?? cfg.context}</b>. После каждого нового символа окно сдвигается.
                  </li>
                  <li>
                    <b>Обучение.</b> Adam и кросс-энтропия на всём учебном тексте: модель учится предсказывать
                    каждый следующий символ. Тестовой выборки нет, поэтому модель может запоминать корпус —
                    это учебный опыт, а не оценка качества.
                  </li>
                  <li>
                    <b>Температура.</b> Делит логиты перед softmax: меньше 1 — распределение острее, текст
                    осторожнее и ближе к частым продолжениям; около 1 — как в корпусе; больше 1 — мягче,
                    разнообразнее и рискованнее. При 0,1 модель почти всегда берёт самый вероятный символ, при
                    2 сильно перемешивает варианты.
                  </li>
                  <li>
                    <b>Seed и пример.</b> Seed задаёт случайность обучения и сэмплирования: одинаковые начало,
                    температура, длина и seed дают воспроизводимый результат. Сохранённый example из запуска
                    показывается сразу при открытии, а топ-8 вероятностей — сразу после вашего начала текста.
                  </li>
                  <li>
                    <b>Продолжение и отмена.</b> Во время обучения сохраняется контрольная точка: запуск можно
                    отменить без потери сохранённых эпох, а затем продолжить с неё. Одновременно может идти
                    только одно обучение — общее для всех лабораторий.
                  </li>
                </ul>
              </div>
            </section>
          </div>
        </div>
      )}

      <dialog ref={codeDialog} className="char9-dialog" aria-label="Обучение посимвольной GRU на Python">
        <div className="row spread char9-dialog-head">
          <h2>Python · char_gru.py</h2>
          <button
            type="button"
            className="icon"
            aria-label="Закрыть"
            onClick={() => codeDialog.current?.close()}
          >
            <X size={18} />
          </button>
        </div>
        {codeError ? (
          <p className="message error">{codeError}</p>
        ) : code ? (
          <>
            <p>
              Скрипт обучает посимвольную GRU с текущими настройками панели «Новое обучение»: Embedding 16,
              один слой GRU, Linear, Adam и кросс-энтропия на всём введённом тексте. Сохранённая модель не
              используется. Запустите файл из папки ML Studio в окружении .venv-nn.
            </p>
            <pre tabIndex={0}>{code}</pre>
            <button
              type="button"
              className="secondary"
              onClick={() => download(new Blob([code]), 'char_gru.py')}
            >
              <Download size={16} /> Скачать char_gru.py
            </button>
          </>
        ) : (
          <p className="char9-code-loading" role="status">
            <LoaderCircle className="spin" size={18} />
            {codeLoading ? 'Готовим пример…' : 'Загрузка…'}
          </p>
        )}
      </dialog>
    </div>
  )
}

function clampText(text: string, limit: number) {
  const list = chars(text)
  return list.length > limit ? list.slice(0, limit).join('') + '…' : text
}
