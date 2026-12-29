import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  CircleCheck,
  Dices,
  FlaskConical,
  History,
  Layers,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Square,
  TestTube,
  TriangleAlert,
  X,
} from 'lucide-react'
import { api } from './api'
import {
  BATCH_OPTIONS,
  DEVICE_LABELS,
  DEVICE_OPTIONS,
  LAB_LINKS,
  OPTIMIZER_LABELS,
  OPTIMIZER_OPTIONS,
  OPTIMIZER_RATES,
  SCHEDULE_LABELS,
  SCHEDULE_OPTIONS,
  PythonExample,
  RangeField,
  Segmented,
  STATUS_LABELS,
  VISION_FAMILIES,
  VISION_FAMILY_LABELS,
  VISION_WIDTHS,
  architectureOf,
  deviceLabel,
  epochsWord,
  failure,
  formatDate,
  formatDecimal,
  formatInt,
  formatLoss,
  formatLr,
  formatMacs,
  formatRate,
  formatRatio,
  formatSeconds,
  idLabel,
  imageSrc,
  labHref,
  normalize,
  type Architecture,
  type HistoryPoint,
  type MetricKey,
  type NeuralConfig,
  type NeuralState,
  type Optimizer,
  type Run,
  type RunStatus,
  type Sample,
  type VisionFamily,
  type VisionProp,
} from './VisionShared'
import { VisionCompare, VisionIntro, VisionSettings, validateVisionConfig, visionDefaults } from './Vision'
import {
  RUN_TOOLS,
  RunNotFound,
  currentRunRequest,
  resolveRequestedRun,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './neural.css'
import './study.css'

const MLP_DEFAULTS: NeuralConfig = {
  epochs: 3,
  hidden: 512,
  rate: 0.1,
  batch: 128,
  seed: 42,
  device: 'auto',
  limit: 50000,
}
const CNN_DEFAULTS: NeuralConfig = {
  epochs: 3,
  hidden: 64,
  rate: 0.05,
  batch: 128,
  seed: 42,
  device: 'auto',
  limit: 50000,
  architecture: 'cnn',
}
const STUDY_DEFAULTS: NeuralConfig = {
  epochs: 5,
  hidden: 128,
  rate: 0.001,
  batch: 128,
  seed: 42,
  device: 'auto',
  limit: 10000,
  architecture: 'study',
  optimizer: 'adam',
  momentum: 0.9,
  dropout: 0.2,
  batchnorm: false,
  weight_decay: 0,
  schedule: 'step',
  step_size: 2,
  gamma: 0.5,
  patience: 0,
}
const SERIES: Record<MetricKey, { label: string; color: string }> = {
  train_loss: { label: 'Обучение', color: '#6847ee' },
  val_loss: { label: 'Валидация', color: '#0e9f86' },
  train_accuracy: { label: 'Обучение', color: '#6847ee' },
  val_accuracy: { label: 'Валидация', color: '#0e9f86' },
}
const LOSS_KEYS: [MetricKey, MetricKey] = ['train_loss', 'val_loss']
const ACCURACY_KEYS: [MetricKey, MetricKey] = ['train_accuracy', 'val_accuracy']

function validateConfig(cfg: NeuralConfig, mode: Architecture): string {
  if (mode === 'vision') return validateVisionConfig(cfg)
  if (!Number.isInteger(cfg.epochs) || cfg.epochs < 1 || cfg.epochs > 15)
    return 'Число эпох должно быть целым от 1 до 15.'
  if (!Number.isInteger(cfg.hidden) || cfg.hidden < 16 || cfg.hidden > 512)
    return 'Число нейронов скрытого слоя должно быть целым от 16 до 512.'
  const minRate = mode === 'study' ? 0.00001 : 0.001
  if (!Number.isFinite(cfg.rate) || cfg.rate < minRate || cfg.rate > 1)
    return mode === 'study'
      ? 'Скорость обучения должна быть числом от 0,00001 до 1.'
      : 'Скорость обучения должна быть от 0,001 до 1.'
  if (!BATCH_OPTIONS.includes(cfg.batch)) return 'Размер мини-батча: 32, 64, 128 или 256.'
  if (!Number.isInteger(cfg.seed) || cfg.seed < 0 || cfg.seed > 1000000)
    return 'Seed должен быть целым числом от 0 до 1 000 000.'
  if (!DEVICE_OPTIONS.includes(cfg.device)) return 'Выберите устройство: авто, CPU или CUDA.'
  if (!Number.isInteger(cfg.limit) || cfg.limit < 1000 || cfg.limit > 50000)
    return 'Число обучающих примеров должно быть целым от 1 000 до 50 000.'
  if (mode === 'study') {
    const optimizer = cfg.optimizer
    if (!optimizer || !OPTIMIZER_OPTIONS.includes(optimizer))
      return 'Выберите оптимизатор: SGD, Momentum, Nesterov, Adagrad, RMSprop или Adam.'
    if (optimizer === 'momentum' || optimizer === 'nesterov') {
      if (!Number.isFinite(cfg.momentum) || (cfg.momentum as number) < 0.01 || (cfg.momentum as number) > 0.99)
        return 'Momentum должен быть числом от 0,01 до 0,99.'
    }
    if (!Number.isFinite(cfg.dropout) || (cfg.dropout as number) < 0 || (cfg.dropout as number) > 0.8)
      return 'Dropout должен быть числом от 0 до 0,8.'
    if (typeof cfg.batchnorm !== 'boolean') return 'Укажите, использовать ли BatchNorm.'
    if (!Number.isFinite(cfg.weight_decay) || (cfg.weight_decay as number) < 0 || (cfg.weight_decay as number) > 0.1)
      return 'Weight decay должен быть числом от 0 до 0,1.'
    if (!cfg.schedule || !SCHEDULE_OPTIONS.includes(cfg.schedule))
      return 'Выберите расписание скорости обучения: постоянная или шаг.'
    if (!Number.isInteger(cfg.step_size) || (cfg.step_size as number) < 1 || (cfg.step_size as number) > 10)
      return 'Шаг расписания должен быть целым от 1 до 10 эпох.'
    if (!Number.isFinite(cfg.gamma) || (cfg.gamma as number) < 0.1 || (cfg.gamma as number) > 0.9)
      return 'Множитель gamma должен быть числом от 0,1 до 0,9.'
    if (!Number.isInteger(cfg.patience) || (cfg.patience as number) < 0 || (cfg.patience as number) > 10)
      return 'Patience должен быть целым от 0 до 10 (0 — без ранней остановки).'
  }
  return ''
}

function StatusBadge({ status }: { status: RunStatus }) {
  const spinning = status === 'running' || status === 'testing'
  const Icon =
    spinning
      ? LoaderCircle
      : status === 'done'
        ? CircleCheck
        : status === 'error'
          ? TriangleAlert
          : Square
  return (
    <span className={`neural-status is-${status}`}>
      <Icon size={12} className={spinning ? 'spin' : undefined} />
      {STATUS_LABELS[status]}
    </span>
  )
}

const safeValue = (point: HistoryPoint, key: MetricKey) => {
  const value = point[key]
  return Number.isFinite(value) ? value : 0
}
const formatMetric = (key: MetricKey, value: number) =>
  key.endsWith('accuracy') ? formatRatio(value, 2) : formatLoss(value)

function MetricChart({
  kind,
  title,
  subtitle,
  history,
  keys,
}: {
  kind: 'loss' | 'accuracy'
  title: string
  subtitle: string
  history: HistoryPoint[]
  keys: [MetricKey, MetricKey]
}) {
  const [hover, setHover] = useState<number | null>(null)
  const W = 540
  const H = 224
  const PL = 48
  const PR = 16
  const PT = 16
  const PB = 32
  const plotW = W - PL - PR
  const plotH = H - PT - PB
  const n = history.length
  const clipId = 'neural-clip-' + kind
  const xAt = (index: number) => (n <= 1 ? PL + plotW / 2 : PL + (index / (n - 1)) * plotW)

  const values = history.flatMap((point) => keys.map((key) => safeValue(point, key)))
  // Leave enough room to see changes when both series are already close to 100%.
  const yMin = kind === 'accuracy' ? Math.max(0, Math.floor(Math.min(1, ...values) * 5 - 0.01) / 5) : 0
  let yMax = 1
  if (kind === 'loss') {
    const max = Math.max(0, ...values)
    yMax = max > 0 ? max * 1.1 : 1
  } else {
    yMax = Math.max(1, ...values)
  }
  const yAt = (value: number) => {
    const ratio = (Math.min(yMax, Math.max(yMin, value)) - yMin) / (yMax - yMin)
    return PT + plotH - ratio * plotH
  }
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((part) => yMin + (yMax - yMin) * part)
  const lossDigits = yMax >= 5 ? 1 : yMax >= 1 ? 2 : yMax >= 0.1 ? 3 : 4
  const formatTick = (value: number) =>
    kind === 'accuracy'
      ? Math.round(value * 100) + '%'
      : value.toFixed(lossDigits).replace('.', ',')

  const stepX = Math.max(1, Math.ceil(n / 7))
  const xTicks: number[] = []
  for (let i = 0; i < n; i += stepX) {
    if (n - 1 - i >= Math.max(1, Math.floor(stepX / 2)) || i === n - 1) xTicks.push(i)
  }
  if (n > 0 && !xTicks.includes(n - 1)) {
    const lastGap = Math.max(1, Math.floor(stepX / 2))
    if (xTicks.length && n - 1 - xTicks[xTicks.length - 1] < lastGap) xTicks.pop()
    xTicks.push(n - 1)
  }

  const activeIndex = hover !== null && hover >= 0 && hover < n ? hover : n - 1
  const shown = n > 0 ? history[activeIndex] : null
  const pathFor = (key: MetricKey) =>
    history
      .map((point, index) => `${index === 0 ? 'M' : 'L'}${xAt(index).toFixed(1)},${yAt(safeValue(point, key)).toFixed(1)}`)
      .join(' ')

  function handleMove(e: ReactPointerEvent<SVGRectElement>) {
    const svg = e.currentTarget.ownerSVGElement
    if (!svg || !n) return
    const rect = svg.getBoundingClientRect()
    if (!rect.width) return
    const x = ((e.clientX - rect.left) / rect.width) * W
    const raw = n <= 1 ? 0 : ((x - PL) / plotW) * (n - 1)
    setHover(Math.max(0, Math.min(n - 1, Math.round(raw))))
  }

  return (
    <div className="neural-chart-card">
      <div className="neural-chart-head">
        <div>
          <h3>{title}</h3>
          <small>{subtitle}</small>
        </div>
        <div className="neural-chart-legend">
          {keys.map((key) => (
            <span key={key}>
              <i className="dot" style={{ background: SERIES[key].color }} />
              {SERIES[key].label}
            </span>
          ))}
        </div>
      </div>
      {n === 0 ? (
        <div className="neural-chart-empty">График появится после первой эпохи.</div>
      ) : (
        <>
          <svg
            className="neural-chart-svg"
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label={`${title}: ${SERIES[keys[0]].label} и ${SERIES[keys[1]].label} по эпохам`}
          >
            <defs>
              <clipPath id={clipId}>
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
                    {formatTick(tick)}
                  </text>
                </g>
              )
            })}
            {xTicks.map((index) => (
              <g key={index}>
                <line
                  x1={xAt(index)}
                  x2={xAt(index)}
                  y1={PT}
                  y2={PT + plotH}
                  stroke="#f1f2f8"
                  strokeWidth={1}
                />
                <text x={xAt(index)} y={H - 9} textAnchor="middle">
                  {history[index].epoch}
                </text>
              </g>
            ))}
            {keys.map((key) => (
              <path
                key={key}
                d={pathFor(key)}
                fill="none"
                stroke={SERIES[key].color}
                strokeWidth={2.4}
                strokeLinecap="round"
                strokeLinejoin="round"
                clipPath={`url(#${clipId})`}
              />
            ))}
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
            {keys.map((key) =>
              history.map((point, index) => (
                <circle
                  key={`${key}-${index}`}
                  cx={xAt(index)}
                  cy={yAt(safeValue(point, key))}
                  r={hover === index ? 4.4 : 2.6}
                  fill={hover === index ? SERIES[key].color : '#fff'}
                  stroke={SERIES[key].color}
                  strokeWidth={hover === index ? 2 : 1.7}
                />
              )),
            )}
            <rect
              x={PL}
              y={PT}
              width={plotW}
              height={plotH}
              fill="transparent"
              pointerEvents="all"
              onPointerMove={handleMove}
              onPointerLeave={() => setHover(null)}
            />
          </svg>
          <div className="neural-chart-foot">
            {shown ? (
              <>
                <b>Эпоха {shown.epoch}</b>
                {keys.map((key) => (
                  <span key={key}>
                    <i className="dot" style={{ background: SERIES[key].color }} />
                    {SERIES[key].label}: {formatMetric(key, safeValue(shown, key))}
                  </span>
                ))}
                {Number.isFinite(shown.lr) && (
                  <span className="study-lr">lr: {formatLr(shown.lr)}</span>
                )}
                {Number.isFinite(shown.seconds) && (
                  <span className="seconds">{formatSeconds(shown.seconds)}</span>
                )}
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

function SplitBlock({
  limit,
  hidden,
  cnn = false,
  study = false,
  visionFamily,
  optimizer = 'adam',
  dropout = 0.2,
  batchnorm = false,
}: {
  limit: number
  hidden: number
  cnn?: boolean
  study?: boolean
  visionFamily?: VisionFamily
  optimizer?: Optimizer
  dropout?: number
  batchnorm?: boolean
}) {
  const hiddenLabel = Number.isFinite(hidden) ? hidden : '…'
  const validationOnly = study || Boolean(visionFamily)
  return (
    <div className="neural-split">
      <div className="neural-split-head">
        <b>Разбиение данных</b>
        <small>MNIST · 70 000</small>
      </div>
      <div className="neural-split-bar" aria-hidden="true">
        <span className="neural-train" />
        <span className="neural-val" />
        <span className="neural-test" />
      </div>
      <ul className="neural-split-legend">
        <li>
          <i className="neural-train" />
          <span>
            <b>50 000</b> — обучение
            <small>
              выбрано примеров: {formatInt(limit)}
              {study ? ' (лимит только обучающей выборки)' : ''}
            </small>
          </span>
        </li>
        <li>
          <i className="neural-val" />
          <span>
            <b>10 000</b> — валидация
            <small>
              {validationOnly
                ? 'потери и точность после каждой эпохи; сравнение запусков — только здесь'
                : 'потери и точность после каждой эпохи'}
            </small>
          </span>
        </li>
        <li>
          <i className="neural-test" />
          <span>
            <b>10 000</b> — тест
            <small>
              {validationOnly
                ? 'только по кнопке «Финальный тест», один раз; не для подбора настроек'
                : 'только по кнопке «Финальный тест», один раз'}
            </small>
          </span>
        </li>
      </ul>
      <p className="neural-method">
        {visionFamily ? (
          <>
            <b>Adam</b> + <b>CrossEntropyLoss</b> ·{' '}
            {`${VISION_FAMILY_LABELS[visionFamily]} · ширина C = ${hiddenLabel}: 1×28×28 → Conv 3×3 + BN + ReLU → блоки C → GAP → Linear ${hiddenLabel} → 10`}
          </>
        ) : study ? (
          <>
            <b>{OPTIMIZER_LABELS[optimizer]}</b> + <b>CrossEntropyLoss</b> ·{' '}
            {`784 → Linear ${hiddenLabel}${batchnorm ? ' → BatchNorm1d' : ''} → ReLU → Dropout ${
              Number.isFinite(dropout) ? formatDecimal(dropout) : '…'
            } → Linear 10`}
          </>
        ) : (
          <>
            <b>SGD</b> + <b>CrossEntropyLoss</b> ·{' '}
            {cnn
              ? `LeNet 28×28: Conv 8 → 16 · Linear ${hiddenLabel} → 10`
              : `сеть 784 → ${hiddenLabel} → 10`}
          </>
        )}
      </p>
    </div>
  )
}

const GLYPH = [
  '0011110',
  '0000110',
  '0001100',
  '0011110',
  '0000011',
  '0000011',
  '0111110',
]

function Intro({ cfg }: { cfg: NeuralConfig }) {
  const hidden = Number.isFinite(cfg.hidden) ? cfg.hidden : MLP_DEFAULTS.hidden
  const limit = Number.isFinite(cfg.limit) ? cfg.limit : MLP_DEFAULTS.limit
  const batch = Number.isFinite(cfg.batch) ? cfg.batch : MLP_DEFAULTS.batch
  const rate = Number.isFinite(cfg.rate) ? cfg.rate : MLP_DEFAULTS.rate
  const outputDigits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  return (
    <section className="panel neural-intro">
      <div className="neural-intro-head">
        <h2>Сеть для распознавания цифр</h2>
        <p>
          Полносвязная сеть (MLP) с одним скрытым слоем. Обучите её на MNIST, следите за loss и accuracy
          и проверьте на отложенных примерах.
        </p>
      </div>
      <div className="neural-intro-body">
        <div className="neural-diagram">
          <svg
            className="neural-diagram-svg"
            viewBox="0 0 680 204"
            role="img"
            aria-label={`Схема сети MLP: 784 входа, скрытый слой из ${hidden} нейронов с ReLU, 10 выходов`}
          >
            <defs>
              <marker
                id="neural-diagram-arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="7"
                markerHeight="7"
                orient="auto-start-reverse"
              >
                <path d="M0,0 L10,5 L0,10 z" fill="#9d8fe6" />
              </marker>
            </defs>
            <text className="neural-diagram-title" x="104" y="26" textAnchor="middle">
              Вход
            </text>
            <text className="neural-diagram-title" x="340" y="26" textAnchor="middle">
              Скрытый слой
            </text>
            <text className="neural-diagram-title" x="600" y="26" textAnchor="middle">
              Выход
            </text>

            {GLYPH.flatMap((row, r) =>
              row.split('').map((cell, c) => (
                <rect
                  key={`pixel-${r}-${c}`}
                  x={66 + c * 11}
                  y={48 + r * 11}
                  width="9"
                  height="9"
                  rx="1.6"
                  fill={cell === '1' ? '#6847ee' : '#ece9fb'}
                  opacity={cell === '1' ? 0.9 : 1}
                />
              )),
            )}
            <text className="neural-diagram-label" x="104" y="170" textAnchor="middle">
              784 входа
            </text>
            <text className="neural-diagram-sub" x="104" y="188" textAnchor="middle">
              28×28 пикселей, 0…1
            </text>

            {[320, 360].flatMap((x) =>
              [62, 88, 114, 140].map((y) => (
                <g key={`hidden-${x}-${y}`}>
                  <circle cx={x} cy={y} r="7.5" fill="#fff" stroke="#b3a7f1" strokeWidth="1.8" />
                  <circle cx={x} cy={y} r="2.8" fill="#6847ee" />
                </g>
              )),
            )}
            <text className="neural-diagram-label" x="340" y="170" textAnchor="middle">
              {hidden} нейронов
            </text>
            <text className="neural-diagram-sub" x="340" y="188" textAnchor="middle">
              ReLU: max(0, z)
            </text>

            {outputDigits.map((digit) => {
              const col = digit % 5
              const row = Math.floor(digit / 5)
              const x = 556 + col * 24
              const y = 88 + row * 36
              const chosen = digit === 7
              return (
                <g key={`out-${digit}`}>
                  <circle
                    cx={x}
                    cy={y}
                    r="11"
                    fill={chosen ? '#6847ee' : '#f1eeff'}
                    stroke={chosen ? '#6847ee' : '#cfc6f6'}
                    strokeWidth="1.5"
                  />
                  <text
                    className="neural-diagram-digit"
                    x={x}
                    y={y + 4}
                    textAnchor="middle"
                    fill={chosen ? '#fff' : '#4d4694'}
                  >
                    {digit}
                  </text>
                </g>
              )
            })}
            <text className="neural-diagram-label" x="600" y="170" textAnchor="middle">
              10 классов
            </text>
            <text className="neural-diagram-sub" x="600" y="188" textAnchor="middle">
              softmax → вероятности
            </text>

            <line className="neural-diagram-arrow" x1="160" y1="102" x2="294" y2="102" markerEnd="url(#neural-diagram-arrow)" />
            <line className="neural-diagram-arrow" x1="386" y1="102" x2="532" y2="102" markerEnd="url(#neural-diagram-arrow)" />
            <text className="neural-diagram-weight" x="227" y="88" textAnchor="middle">
              W₁
            </text>
            <text className="neural-diagram-weight" x="459" y="88" textAnchor="middle">
              W₂
            </text>
          </svg>
          <p className="neural-diagram-caption">
            Кружки скрытого слоя показаны условно: при текущих настройках в слое {hidden} нейронов с активацией
            ReLU.
          </p>
        </div>

        <ol className="neural-steps">
          <li>
            <b>Данные.</b> 60 000 обучающих цифр 28×28 делятся на 50 000 для обучения и 10 000 для
            валидации. Для обучения из 50 000 берётся {formatInt(limit)} примеров, а 10 000
            тестовых ждут финальной проверки.
          </li>
          <li>
            <b>Прямой проход.</b> 784 пикселя → скрытый слой ({hidden} нейронов, ReLU) → 10 логитов →
            softmax.
          </li>
          <li>
            <b>Ошибка.</b> CrossEntropyLoss принимает оценки классов (логиты) и метку правильной цифры.
          </li>
          <li>
            <b>Шаг SGD.</b> Мини-батч из {batch} примеров, скорость обучения {formatRate(rate)}; веса
            сдвигаются в сторону меньшей ошибки.
          </li>
          <li>
            <b>Эпоха.</b> После прохода по обучающей выборке считаем loss и accuracy на обучении и
            валидации — они появятся на графиках.
          </li>
          <li>
            <b>Финал.</b> Когда качество устроит, запустите однократный финальный тест на 10 000
            примерах. Обучение можно продолжить с контрольной точки или отменить.
          </li>
        </ol>
        <p className="neural-intro-cta">
          <Play size={15} fill="currentColor" />
          Настройте параметры слева и нажмите «Обучить сеть» — здесь появятся графики, примеры и финальный
          тест.
        </p>
      </div>
    </section>
  )
}

const CNN_GLYPHS = {
  input: [
    0, 0.75, 0.95, 0.75, 0,
    0.75, 0, 0.08, 0, 0.75,
    0.95, 0.08, 0.08, 0.08, 0.95,
    0.75, 0, 0.08, 0, 0.75,
    0, 0.75, 0.95, 0.75, 0,
  ],
  conv1: [
    0, 0.9, 0.2, 0.85, 0,
    0.1, 0.75, 0.1, 0.9, 0.1,
    0.15, 0.8, 0.2, 0.7, 0.2,
    0.1, 0.9, 0.1, 0.8, 0.1,
    0, 0.85, 0.2, 0.9, 0,
  ],
  pool1: [
    0.15, 0.6, 0.3, 0.55, 0.05,
    0.2, 0.7, 0.1, 0.6, 0.2,
    0.25, 0.5, 0.35, 0.45, 0.15,
    0.1, 0.65, 0.15, 0.55, 0.1,
    0.05, 0.6, 0.2, 0.7, 0.1,
  ],
  conv2: [
    0, 0.25, 0.8, 0.25, 0,
    0.2, 0.7, 0.35, 0.75, 0.2,
    0.65, 0.35, 0.9, 0.3, 0.6,
    0.2, 0.8, 0.3, 0.7, 0.2,
    0, 0.3, 0.85, 0.25, 0,
  ],
  pool2: [
    0.1, 0.35, 0.55, 0.25, 0,
    0.25, 0.6, 0.3, 0.5, 0.15,
    0.4, 0.3, 0.7, 0.2, 0.35,
    0.15, 0.5, 0.25, 0.45, 0.1,
    0, 0.2, 0.55, 0.15, 0,
  ],
  flat: [
    0.2, 0.55, 0.8, 0.3,
    0.45, 0.7, 0.9, 0.5,
    0.3, 0.65, 0.85, 0.4,
    0.15, 0.4, 0.6, 0.2,
  ],
  hidden: [
    0.85, 0.2, 0.6, 0.15,
    0.3, 0.9, 0.45, 0.75,
    0.7, 0.25, 0.95, 0.4,
    0.1, 0.55, 0.35, 0.8,
  ],
  out: [0.95, 0.15, 0.8, 0.2, 0.7, 0.3, 0.9, 0.25, 0.85, 0.4],
}

function TensorGlyph({
  values,
  cols,
  tone,
}: {
  values: number[]
  cols: number
  tone: string
}) {
  return (
    <div
      className={`neural-cnn-glyph is-${tone}`}
      aria-hidden="true"
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
    >
      {values.map((value, index) => (
        <i key={index} style={{ opacity: 0.12 + value * 0.88 }} />
      ))}
    </div>
  )
}

function CnnIntro({ cfg }: { cfg: NeuralConfig }) {
  const hidden = Number.isFinite(cfg.hidden) ? Math.round(cfg.hidden) : CNN_DEFAULTS.hidden
  const limit = Number.isFinite(cfg.limit) ? cfg.limit : CNN_DEFAULTS.limit
  const batch = Number.isFinite(cfg.batch) ? cfg.batch : CNN_DEFAULTS.batch
  const rate = Number.isFinite(cfg.rate) ? cfg.rate : CNN_DEFAULTS.rate
  const stages = [
    {
      tone: 'input',
      kicker: 'Вход',
      title: '1×28×28',
      sub: 'цифра MNIST',
      cols: 5,
      values: CNN_GLYPHS.input,
    },
    {
      tone: 'conv',
      kicker: 'Conv2d(1, 8, 3) + ReLU',
      title: '8×26×26',
      sub: '3×3, без padding',
      cols: 5,
      values: CNN_GLYPHS.conv1,
    },
    {
      tone: 'pool',
      kicker: 'MaxPool2d(2)',
      title: '8×13×13',
      sub: 'окно 2×2, шаг 2',
      cols: 5,
      values: CNN_GLYPHS.pool1,
    },
    {
      tone: 'conv',
      kicker: 'Conv2d(8, 16, 3) + ReLU',
      title: '16×11×11',
      sub: '3×3, без padding',
      cols: 5,
      values: CNN_GLYPHS.conv2,
    },
    {
      tone: 'pool',
      kicker: 'MaxPool2d(2)',
      title: '16×5×5',
      sub: 'окно 2×2, шаг 2',
      cols: 5,
      values: CNN_GLYPHS.pool2,
    },
    {
      tone: 'linear',
      kicker: 'Flatten',
      title: '400',
      sub: '16 × 5 × 5',
      cols: 4,
      values: CNN_GLYPHS.flat,
    },
    {
      tone: 'linear',
      kicker: `Linear(400, ${hidden}) + ReLU`,
      title: String(hidden),
      sub: 'скрытый слой',
      cols: 4,
      values: CNN_GLYPHS.hidden,
    },
    {
      tone: 'out',
      kicker: `Linear(${hidden}, 10)`,
      title: '10',
      sub: 'логиты → softmax',
      cols: 5,
      values: CNN_GLYPHS.out,
    },
  ]
  return (
    <section className="panel neural-intro neural-cnn-intro">
      <div className="neural-intro-head">
        <h2>Свёрточная сеть для распознавания цифр</h2>
        <p>
          Адаптированная под 28×28 LeNet: фильтры 3×3 скользят по изображению и находят штрихи и края,
          pooling сжимает карты признаков, а линейный слой выносит решение по 10 классам.
        </p>
      </div>
      <div className="neural-intro-body">
        <div className="neural-cnn-diagram">
          <div
            className="neural-cnn-flow"
            role="img"
            aria-label={`Схема свёрточной сети: вход 1×28×28, Conv2d(1, 8, 3) и ReLU дают 8×26×26, MaxPool2d(2) — 8×13×13, Conv2d(8, 16, 3) и ReLU — 16×11×11, MaxPool2d(2) — 16×5×5, Flatten — 400, Linear(400, ${hidden}) и ReLU — ${hidden}, Linear(${hidden}, 10) — 10 классов`}
          >
            {stages.map((stage, index) => (
              <div className="neural-cnn-flow-item" key={stage.kicker + stage.title}>
                {index > 0 && (
                  <span className="neural-cnn-flow-arrow" aria-hidden="true">
                    →
                  </span>
                )}
                <div className={`neural-cnn-stage is-${stage.tone}`}>
                  <TensorGlyph values={stage.values} cols={stage.cols} tone={stage.tone} />
                  <div className="neural-cnn-stage-text">
                    <b>{stage.title}</b>
                    <span>{stage.kicker}</span>
                    <small>{stage.sub}</small>
                  </div>
                </div>
              </div>
            ))}
          </div>
          <p className="neural-cnn-diagram-caption">
            Числа — размеры тензоров: C×H×W для карт и длина вектора для линейных слоёв. Свёртка 3×3 без
            padding уменьшает сторону на 2, MaxPool2d(2) делит её пополам: 28 → 26 → 13 → 11 → 5 → 400.
          </p>
        </div>

        <ol className="neural-steps">
          <li>
            <b>Данные.</b> 60 000 обучающих цифр 28×28 делятся на 50 000 для обучения и 10 000 для
            валидации. Для обучения берётся {formatInt(limit)} примеров, а 10 000 тестовых ждут
            финальной проверки.
          </li>
          <li>
            <b>Первая свёртка.</b> Conv2d(1, 8, 3) — восемь фильтров 3×3 без padding скользят по
            цифре 28×28 и дают 8 карт 26×26. ReLU обнуляет отрицательные отклики: на картах ниже
            чёрный цвет = 0.
          </li>
          <li>
            <b>Сжатие.</b> MaxPool2d(2) берёт максимум в окне 2×2: 8×26×26 → 8×13×13. Вторая свёртка
            Conv2d(8, 16, 3) с ReLU собирает штрихи в 16 карт 11×11, второй MaxPool2d(2) сжимает их
            до 16×5×5.
          </li>
          <li>
            <b>Классификатор.</b> Flatten превращает 16×5×5 в вектор из 400 чисел. Далее
            Linear(16*5*5, {hidden}) → ReLU → Linear({hidden}, 10) → softmax: {hidden} нейронов
            скрытого слоя и 10 логитов классов.
          </li>
          <li>
            <b>Обучение.</b> CrossEntropyLoss вычисляет потери по логитам и метке цифры, SGD
            обновляет веса мини-батчами по {batch} примеров со скоростью {formatRate(rate)}; за
            запуск {cfg.epochs} {epochsWord(cfg.epochs)}. После каждой эпохи считаем loss и accuracy
            на обучении и валидации.
          </li>
          <li>
            <b>Карты фильтров.</b> В примерах под выбранной цифрой показаны 8 откликов первого слоя
            после ReLU (26×26, до pooling): чем ярче пиксель, тем сильнее отклик фильтра, чёрный = 0.
            Шкала яркости общая для всех 8 карт одной цифры.
          </li>
        </ol>
        <p className="neural-intro-cta">
          <Play size={15} fill="currentColor" />
          Настройте параметры слева и нажмите «Обучить сеть» — здесь появятся графики, примеры с
          картами фильтров и финальный тест.
        </p>
      </div>
    </section>
  )
}

function RunsList({
  runs,
  selectedId,
  onSelect,
}: {
  runs: Run[]
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  return (
    <section className="panel neural-runs">
      <div className="panel-head">
        <History size={19} />
        <h2>Запуски</h2>
        <span className="neural-count">{runs.length}</span>
      </div>
      <div className="neural-run-list">
        {runs.map((run) => {
          const test = run.result?.test ?? null
          const selected = run.id === selectedId
          const arch = architectureOf(run)
          const vision = arch === 'vision'
          return (
            <button
              key={run.id}
              type="button"
              className={'neural-run-item' + (selected ? ' selected' : '')}
              aria-pressed={selected}
              onClick={() => onSelect(run.id)}
            >
              <span className={`neural-run-dot is-${run.status}`} />
              <span className="neural-run-item-main">
                <span className="neural-run-item-top">
                  <b>Запуск {idLabel(run.id)}</b>
                  <StatusBadge status={run.status} />
                </span>
                <small>
                  {formatDate(run.created)} · {run.result?.history.length ?? 0} эп. ·{' '}
                  {arch === 'cnn'
                    ? 'CNN · '
                    : arch === 'study'
                      ? `Study · ${OPTIMIZER_LABELS[run.config.optimizer ?? 'adam']} · `
                      : vision
                        ? `Vision · ${VISION_FAMILY_LABELS[run.config.family ?? 'vgg']} · `
                        : ''}
                  {vision ? `C = ${run.config.hidden}` : `${run.config.hidden} нейронов`} · lr{' '}
                  {arch === 'study' || vision ? formatLr(run.config.rate) : formatRate(run.config.rate)}{' '}
                  · batch {run.config.batch}
                </small>
                <small>
                  {formatInt(run.config.limit)} примеров · {deviceLabel(run)}{' '}
                  · seed {run.config.seed}
                  {vision ? ' · Adam' : ''}
                  {!vision && test ? ` · тест ${formatRatio(test.accuracy, 2)}` : ''}
                </small>
              </span>
            </button>
          )
        })}
      </div>
    </section>
  )
}

function Samples({
  samples,
  active,
  mapsKind,
}: {
  samples: Sample[]
  active: boolean
  mapsKind?: 'cnn' | 'vision'
}) {
  const cnn = mapsKind === 'cnn'
  const vision = mapsKind === 'vision'
  const [selected, setSelected] = useState(0)
  if (!samples.length) {
    return (
      <div className="neural-samples">
        <div className="neural-block-head">
          <h3>Примеры распознавания</h3>
          <small>10 изображений рукописных цифр с вероятностями по классам</small>
        </div>
        <div className="neural-placeholder-inline">
          {active ? (
            <>
              <LoaderCircle className="spin" size={20} />
              <span>Примеры появятся после обучения.</span>
            </>
          ) : (
            <span>Для этого запуска примеры не сохранены.</span>
          )}
        </div>
      </div>
    )
  }
  const index = Math.min(selected, samples.length - 1)
  const sample = samples[index]
  const correct = sample.actual === sample.predicted
  const probabilities = Array.from({ length: 10 }, (_, digit) => {
    const raw = sample.probabilities?.[digit]
    return Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0
  })
  const maps = Array.isArray(sample.maps)
    ? sample.maps.filter((item): item is string => typeof item === 'string' && item.length > 0).slice(0, 8)
    : []
  return (
    <div className="neural-samples">
      <div className="neural-block-head">
        <h3>Примеры распознавания</h3>
        <small>
          {vision
            ? 'Выберите изображение — покажем ответ сети, вероятности классов и карты фильтров stem'
            : cnn
              ? 'Выберите изображение — покажем ответ сети, вероятности классов и карты фильтров'
              : 'Выберите изображение — покажем вероятности сети по каждому классу'}
        </small>
      </div>
      <div className="neural-samples-layout">
        <div className="neural-sample-grid" role="group" aria-label="Изображения рукописных цифр">
          {samples.map((item, i) => {
            const ok = item.actual === item.predicted
            const chosen = i === index
            return (
              <button
                key={i}
                type="button"
                className={
                  'neural-sample' + (chosen ? ' selected' : '') + (ok ? ' ok' : ' wrong')
                }
                aria-pressed={chosen}
                title={`Истина: ${item.actual}, ответ сети: ${item.predicted}`}
                onClick={() => setSelected(i)}
              >
                <img
                  src={'data:image/png;base64,' + item.pixels}
                  alt={`Рукописная цифра ${item.actual}`}
                  draggable={false}
                />
                <span className="neural-sample-tag">
                  {ok ? <Check size={11} /> : <X size={11} />}
                  {item.predicted}
                </span>
              </button>
            )
          })}
        </div>
        <div className="neural-sample-detail">
          <div className="neural-sample-summary">
            <div className="neural-sample-big">
              <img
                src={'data:image/png;base64,' + sample.pixels}
                alt={`Увеличенная рукописная цифра ${sample.actual}`}
                draggable={false}
              />
            </div>
            <div className="neural-sample-info">
              <div className="neural-sample-verdict">
                <b>Истина: {sample.actual}</b>
                <span>Ответ сети: {sample.predicted}</span>
              </div>
              <span className={'neural-verdict ' + (correct ? 'ok' : 'wrong')}>
                {correct ? <Check size={13} /> : <X size={13} />}
                {correct ? 'Верно' : 'Ошибка'}
              </span>
              <small>
                {correct
                  ? 'Сеть выбрала правильный класс.'
                  : `Сеть ошиблась: выбрала ${sample.predicted} вместо ${sample.actual}.`}
              </small>
            </div>
          </div>
          <div className="neural-probs">
            <div className="neural-probs-title">
              <span>Вероятности классов 0–9</span>
              <small>зелёный — истина, фиолетовый — ответ сети</small>
            </div>
            {probabilities.map((probability, digit) => (
              <div
                key={digit}
                className={
                  'neural-prob-row' +
                  (digit === sample.actual ? ' is-actual' : '') +
                  (digit === sample.predicted ? ' is-predicted' : '')
                }
              >
                <span className="neural-prob-digit">{digit}</span>
                <div className="neural-prob-track">
                  <i style={{ width: `${probability * 100}%` }} />
                </div>
                <span className="neural-prob-value">{formatRatio(probability, 1)}</span>
              </div>
            ))}
          </div>
          {(cnn || vision) && (
            <div className="neural-cnn-maps">
              <div className="neural-cnn-maps-head">
                <div>
                  <b>{vision ? '8 реакций stem' : '8 реакций первого слоя'}</b>
                  <small>
                    {vision
                      ? `цифра ${sample.actual} · карты 28×28 после ReLU stem`
                      : `цифра ${sample.actual} · карты 26×26 после ReLU, до pooling`}
                  </small>
                </div>
                {maps.length > 0 && (
                  <div className="neural-cnn-scale" aria-hidden="true">
                    <span>0</span>
                    <i />
                    <span>макс.</span>
                  </div>
                )}
              </div>
              {maps.length > 0 ? (
                <>
                  <div
                    className="neural-cnn-maps-grid"
                    role="group"
                    aria-label={
                      vision
                        ? `Реакции 8 фильтров stem на цифру ${sample.actual}`
                        : `Реакции 8 фильтров первого слоя на цифру ${sample.actual}`
                    }
                  >
                    {maps.map((map, i) => (
                      <figure className="neural-cnn-map" key={i}>
                        <img
                          src={imageSrc(map)}
                          alt={`Фильтр ${i + 1}: реакция на цифру ${sample.actual}`}
                          draggable={false}
                        />
                        <figcaption>Фильтр {i + 1}</figcaption>
                      </figure>
                    ))}
                  </div>
                  <p className="neural-cnn-maps-note">
                    {vision
                      ? 'Что каждый из 8 фильтров stem 3×3 «увидел» на этой цифре. Яркость — сила отклика после ReLU: чёрный = 0, белый — максимум. Шкала яркости общая для всех 8 карт 28×28.'
                      : 'Что каждый из 8 фильтров 3×3 «увидел» на этой цифре. Яркость — сила отклика: чёрный = 0, белый — максимум. Шкала яркости общая для всех 8 карт этой цифры.'}
                  </p>
                </>
              ) : (
                <p className="neural-cnn-maps-empty">
                  {vision
                    ? 'Для этого запуска карты фильтров stem не сохранены.'
                    : 'Для этого запуска карты фильтров не сохранены.'}
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function StudyIntro({ cfg }: { cfg: NeuralConfig }) {
  const hidden = Number.isFinite(cfg.hidden) ? cfg.hidden : STUDY_DEFAULTS.hidden
  const limit = Number.isFinite(cfg.limit) ? cfg.limit : STUDY_DEFAULTS.limit
  const batch = Number.isFinite(cfg.batch) ? cfg.batch : STUDY_DEFAULTS.batch
  const rate = Number.isFinite(cfg.rate) ? cfg.rate : STUDY_DEFAULTS.rate
  const optimizer = cfg.optimizer ?? 'adam'
  const momentum = cfg.momentum ?? 0.9
  const dropout = cfg.dropout ?? 0.2
  const batchnorm = Boolean(cfg.batchnorm)
  const weightDecay = cfg.weight_decay ?? 0
  const schedule = cfg.schedule ?? 'step'
  const stepSize = cfg.step_size ?? 2
  const gamma = cfg.gamma ?? 0.5
  const patience = cfg.patience ?? 0
  const momentumOn = optimizer === 'momentum' || optimizer === 'nesterov'
  const stages: { tone: string; title: string; kicker: string; sub: string }[] = [
    { tone: 'input', title: '784', kicker: 'Вход', sub: '28×28 пикселей, 0…1' },
    { tone: 'linear', title: String(hidden), kicker: `Linear(784, ${hidden})`, sub: 'первый линейный слой' },
    ...(batchnorm
      ? [
          {
            tone: 'norm',
            title: String(hidden),
            kicker: `BatchNorm1d(${hidden})`,
            sub: 'после первого Linear, перед ReLU',
          },
        ]
      : []),
    { tone: 'act', title: String(hidden), kicker: 'ReLU', sub: batchnorm ? 'после BatchNorm' : 'после Linear' },
    { tone: 'drop', title: String(hidden), kicker: `Dropout(${formatDecimal(dropout)})`, sub: 'после ReLU' },
    { tone: 'out', title: '10', kicker: `Linear(${hidden}, 10)`, sub: 'логиты → softmax' },
  ]
  const scheduleText =
    schedule === 'step'
      ? `StepLR: каждые ${stepSize} ${epochsWord(stepSize)} lr умножается на ${formatLr(gamma)}`
      : 'постоянная скорость обучения'
  return (
    <section className="panel neural-intro study-intro">
      <div className="neural-intro-head">
        <h2>Режимы обучения: оптимизатор, регуляризация и расписание</h2>
        <p>
          Та же полносвязная сеть MLP, что в L05, но с выбором оптимизатора, нормализацией, Dropout,
          расписанием скорости обучения и ранней остановкой. Сравнивайте запуски по метрикам на валидации;
          финальный тест — только однократная итоговая проверка.
        </p>
      </div>
      <div className="neural-intro-body">
        <div className="study-flow" role="img" aria-label={`Схема сети: вход 784, Linear(784, ${hidden})${batchnorm ? `, BatchNorm1d(${hidden})` : ''}, ReLU, Dropout(${formatDecimal(dropout)}), Linear(${hidden}, 10), 10 классов`}>
          {stages.map((stage, index) => (
            <div className="study-flow-item" key={stage.kicker + stage.title}>
              {index > 0 && (
                <span className="study-flow-arrow" aria-hidden="true">
                  →
                </span>
              )}
              <div className={`study-flow-stage is-${stage.tone}`}>
                <b>{stage.title}</b>
                <span>{stage.kicker}</span>
                <small>{stage.sub}</small>
              </div>
            </div>
          ))}
        </div>
        <p className="study-flow-caption">
          Модель повторяет L05 MLP: 784 → Linear({hidden}) →{' '}
          {batchnorm ? `BatchNorm1d(${hidden}) → ` : 'BatchNorm выключен → '}ReLU → Dropout(
          {formatDecimal(dropout)}) → Linear(10). BatchNorm включается после первого Linear перед ReLU,
          Dropout — после ReLU; при оценке на валидации и тесте Dropout отключён.
        </p>
        <ol className="neural-steps">
          <li>
            <b>Данные и лимит.</b> 50 000 обучающих цифр и 10 000 валидационных; для обучения берётся{' '}
            {formatInt(limit)} примеров. Ещё 10 000 тестовых примеров ждут однократного финального теста.
          </li>
          <li>
            <b>Оптимизатор.</b> {OPTIMIZER_LABELS[optimizer]}, стартовая скорость lr {formatLr(rate)};{' '}
            {momentumOn ? `momentum ${formatDecimal(momentum)}; ` : ''}
            weight decay {formatDecimal(weightDecay)}. Мини-батч из {batch} примеров, CrossEntropyLoss.
          </li>
          <li>
            <b>Регуляризация.</b> Dropout {formatDecimal(dropout)} после ReLU, BatchNorm1d{' '}
            {batchnorm ? 'включён после первого Linear перед ReLU' : 'выключен'}. На каждой эпохе считаются
            loss и accuracy на обучении и валидации, а lr записывается в историю.
          </li>
          <li>
            <b>Расписание.</b>{' '}
            {schedule === 'step'
              ? `Шаг ${stepSize} ${epochsWord(stepSize)}: начиная с эпохи ${stepSize + 1} скорость умножается на gamma = ${formatLr(gamma)}.`
              : 'Скорость обучения остаётся постоянной на всех эпохах.'}
          </li>
          <li>
            <b>Ранняя остановка.</b>{' '}
            {patience === 0
              ? 'Patience = 0 — выключена; обучение идёт все эпохи запуска.'
              : `Если val_loss не улучшается ${patience} ${epochsWord(patience)} подряд, обучение прекращается. Остаются веса последней эпохи; продолжать нельзя, финальный тест доступен один раз.`}
          </li>
          <li>
            <b>Сравнение и тест.</b> Настройки сравнивайте только по val_loss и val_accuracy на валидации.
            Не подбирайте параметры по тесту: тест выполняется один раз после выбора режима.
          </li>
        </ol>
        <p className="neural-intro-cta">
          <Play size={15} fill="currentColor" />
          Настройте параметры слева и нажмите «Обучить сеть» — здесь появятся история с lr, графики
          обучения и валидации, сравнение запусков и финальный тест.
        </p>
      </div>
    </section>
  )
}

function StudySettings({
  cfg,
  update,
  activeRun,
  crossTarget,
  ready,
  pending,
  busy,
  onStart,
}: {
  cfg: NeuralConfig
  update: (changes: Partial<NeuralConfig>) => void
  activeRun: Run | null
  crossTarget: Architecture | null
  ready: boolean
  pending: string
  busy: boolean
  onStart: () => void
}) {
  const optimizer = cfg.optimizer ?? 'adam'
  const recommended = OPTIMIZER_RATES[optimizer]
  const momentumOn = optimizer === 'momentum' || optimizer === 'nesterov'
  const schedule = cfg.schedule ?? 'step'
  const stepSize = cfg.step_size ?? 2
  const gamma = cfg.gamma ?? 0.5
  const patience = cfg.patience ?? 0
  const rate = cfg.rate
  const rateValid = Number.isFinite(rate) && rate >= 0.00001 && rate <= 1
  const seedValid =
    Number.isFinite(cfg.seed) && Number.isInteger(cfg.seed) && cfg.seed >= 0 && cfg.seed <= 1000000
  const weightDecay = cfg.weight_decay ?? 0
  const weightDecayValid = Number.isFinite(weightDecay) && weightDecay >= 0 && weightDecay <= 0.1
  const scheduleNextLr = Number.isFinite(rate) ? rate * gamma : Number.NaN

  function chooseOptimizer(next: Optimizer) {
    update({ optimizer: next, rate: OPTIMIZER_RATES[next] })
  }
  function randomSeed() {
    update({ seed: Math.floor(Math.random() * 1000001) })
  }
  function clampSeed() {
    update({
      seed: Number.isFinite(cfg.seed)
        ? Math.min(1000000, Math.max(0, Math.round(cfg.seed)))
        : STUDY_DEFAULTS.seed,
    })
  }

  return (
    <div className="study-form">
      <div className="study-group">
        <div className="study-group-head">
          <b>Данные и обучение</b>
          <small>лимит — только обучающая выборка</small>
        </div>
        <div className="study-grid-2">
          <RangeField
            label="Эпох за запуск"
            value={cfg.epochs}
            min={1}
            max={15}
            step={1}
            format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
            onChange={(epochs) => update({ epochs })}
          />
          <RangeField
            label="Нейронов скрытого слоя"
            value={cfg.hidden}
            min={16}
            max={512}
            step={16}
            format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
            onChange={(hidden) => update({ hidden })}
          />
        </div>
        <div className="neural-field">
          <span className="neural-field-title">Размер мини-батча</span>
          <Segmented
            label="Размер мини-батча"
            value={cfg.batch}
            options={BATCH_OPTIONS}
            onChange={(batch) => update({ batch })}
          />
        </div>
        <RangeField
          label="Примеров для обучения (limit)"
          value={cfg.limit}
          min={1000}
          max={50000}
          step={1000}
          format={formatInt}
          onChange={(limit) => update({ limit })}
        />
        <div className="study-grid-2">
          <label className="neural-field">
            <span className="neural-field-title">Seed</span>
            <div className="neural-seed-row">
              <input
                type="number"
                inputMode="numeric"
                min={0}
                max={1000000}
                step={1}
                value={Number.isFinite(cfg.seed) ? cfg.seed : ''}
                aria-invalid={!seedValid}
                aria-label="Seed"
                onChange={(e) =>
                  update({ seed: e.target.value === '' ? Number.NaN : Number(e.target.value) })
                }
                onBlur={clampSeed}
              />
              <button
                type="button"
                className="secondary"
                title="Случайный seed"
                aria-label="Случайный seed"
                onClick={randomSeed}
              >
                <Dices size={17} />
              </button>
            </div>
          </label>
          <div className="neural-field">
            <span className="neural-field-title">Устройство</span>
            <Segmented
              label="Устройство"
              value={cfg.device}
              options={DEVICE_OPTIONS}
              labels={DEVICE_LABELS}
              onChange={(device) => update({ device })}
            />
          </div>
        </div>
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Оптимизатор</b>
          <small>скорость обучения задаётся числом</small>
        </div>
        <label className="neural-field">
          <span className="neural-field-title">Метод</span>
          <select
            className="study-select"
            aria-label="Оптимизатор"
            value={optimizer}
            onChange={(e) => chooseOptimizer(e.target.value as Optimizer)}
          >
            {OPTIMIZER_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {OPTIMIZER_LABELS[option]}
              </option>
            ))}
          </select>
        </label>
        <label className="neural-field">
          <span className="neural-field-title">Скорость обучения (lr)</span>
          <div className="study-rate-row">
            <input
              type="number"
              className="study-number"
              inputMode="decimal"
              min={0.00001}
              max={1}
              step={0.00001}
              value={Number.isFinite(rate) ? rate : ''}
              aria-invalid={!rateValid}
              aria-label="Скорость обучения (lr)"
              onChange={(e) =>
                update({ rate: e.target.value === '' ? Number.NaN : Number(e.target.value) })
              }
            />
            <span className="study-hint">от 0,00001 до 1</span>
          </div>
          <small className="study-hint">
            Рекомендуемая для {OPTIMIZER_LABELS[optimizer]}: <b>{formatLr(recommended)}</b>
            {Math.abs(rate - recommended) > 1e-12 && (
              <>
                {' · '}
                <button
                  type="button"
                  className="link"
                  onClick={() => update({ rate: recommended })}
                >
                  Подставить
                </button>
              </>
            )}
          </small>
        </label>
        {momentumOn && (
          <RangeField
            label="Momentum (β)"
            value={cfg.momentum ?? 0.9}
            min={0.01}
            max={0.99}
            step={0.01}
            format={formatDecimal}
            onChange={(momentum) => update({ momentum })}
          />
        )}
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Регуляризация</b>
          <small>Dropout после ReLU · BatchNorm перед ReLU</small>
        </div>
        <RangeField
          label="Dropout"
          value={cfg.dropout ?? 0.2}
          min={0}
          max={0.8}
          step={0.05}
          format={(value) => (Number.isFinite(value) ? formatRatio(value, 0) : '—')}
          onChange={(dropout) => update({ dropout })}
        />
        <div className="study-switch-row">
          <span>
            <b>BatchNorm1d</b>
            <small>после первого Linear, перед ReLU</small>
          </span>
          <button
            type="button"
            role="switch"
            aria-checked={Boolean(cfg.batchnorm)}
            aria-label="BatchNorm1d"
            className={'study-switch' + (cfg.batchnorm ? ' is-on' : '')}
            onClick={() => update({ batchnorm: !cfg.batchnorm })}
          >
            <i />
          </button>
        </div>
        <label className="neural-field">
          <span className="neural-field-title">Weight decay (L2)</span>
          <div className="study-rate-row">
            <input
              type="number"
              className="study-number"
              inputMode="decimal"
              min={0}
              max={0.1}
              step={0.0001}
              value={Number.isFinite(weightDecay) ? weightDecay : ''}
              aria-invalid={!weightDecayValid}
              aria-label="Weight decay"
              onChange={(e) =>
                update({ weight_decay: e.target.value === '' ? Number.NaN : Number(e.target.value) })
              }
            />
            <span className="study-hint">0 — без L2 · до 0,1</span>
          </div>
        </label>
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Расписание скорости</b>
          <small>шаг после каждых step_size эпох</small>
        </div>
        <div className="neural-field">
          <span className="neural-field-title">Режим расписания</span>
          <Segmented
            label="Расписание скорости обучения"
            value={schedule}
            options={SCHEDULE_OPTIONS}
            labels={SCHEDULE_LABELS}
            onChange={(next) => update({ schedule: next })}
          />
        </div>
        {schedule === 'step' && (
          <div className="study-grid-2">
            <RangeField
              label="Шаг (эпох)"
              value={stepSize}
              min={1}
              max={10}
              step={1}
              format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
              onChange={(next) => update({ step_size: Math.round(next) })}
            />
            <RangeField
              label="Множитель gamma"
              value={gamma}
              min={0.1}
              max={0.9}
              step={0.05}
              format={formatDecimal}
              onChange={(next) => update({ gamma: next })}
            />
          </div>
        )}
        <small className="study-hint">
          {schedule === 'step'
            ? `Каждые ${stepSize} ${epochsWord(stepSize)} lr умножается на gamma = ${formatLr(gamma)}. Эпоха 1: lr = ${formatLr(rate)}; эпоха ${stepSize + 1}: lr = ${formatLr(scheduleNextLr)}.`
            : 'Скорость обучения не меняется на протяжении всего запуска.'}
        </small>
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Ранняя остановка</b>
          <small>по потерям на валидации</small>
        </div>
        <RangeField
          label="Patience (эпох без улучшения)"
          value={patience}
          min={0}
          max={10}
          step={1}
          format={(value) =>
            Number.isFinite(value)
              ? Math.round(value) === 0
                ? 'выкл.'
                : String(Math.round(value))
              : '—'
          }
          onChange={(next) => update({ patience: Math.round(next) })}
        />
        <small className="study-hint">
          {patience === 0
            ? 'Patience = 0 — ранняя остановка выключена.'
            : `Если val_loss не улучшается ${patience} ${epochsWord(patience)} подряд, обучение прекращается. Остаются веса последней эпохи; продолжать нельзя, финальный тест — один раз.`}
        </small>
      </div>

      <button
        type="button"
        className="primary neural-start study-start"
        disabled={!ready || busy || Boolean(activeRun)}
        onClick={onStart}
      >
        {pending === 'create' || activeRun ? (
          <LoaderCircle className="spin" size={18} />
        ) : (
          <Play size={17} fill="currentColor" />
        )}
        {pending === 'create'
          ? 'Запускаем…'
          : activeRun
            ? activeRun.status === 'testing'
              ? 'Идёт тест…'
              : 'Идёт обучение…'
            : 'Обучить сеть'}
      </button>
      <PythonExample config={cfg} label="Код с этими настройками" />
      {activeRun && (
        <small className="neural-form-note study-form-note">
          {crossTarget
            ? `Сейчас активен запуск в ${LAB_LINKS[crossTarget].title} — новый запуск недоступен.`
            : 'Дождитесь завершения или отмените активный запуск.'}
        </small>
      )}
      {!ready && (
        <small className="neural-form-note study-form-note">
          Запуск станет доступен, когда сервер будет готов.
        </small>
      )}
    </div>
  )
}

function StudyHistoryTable({ history }: { history: HistoryPoint[] }) {
  if (!history.length) return null
  let bestIndex = 0
  for (let i = 1; i < history.length; i++) {
    if (history[i].val_loss < history[bestIndex].val_loss) bestIndex = i
  }
  return (
    <div className="study-history">
      <div className="neural-block-head">
        <h3>История по эпохам</h3>
        <small>скорость обучения lr и метрики обучения и валидации</small>
      </div>
      <div className="study-table-wrap">
        <table className="study-table study-history-table">
          <thead>
            <tr>
              <th>Эпоха</th>
              <th>lr</th>
              <th>Loss обуч.</th>
              <th>Loss вал.</th>
              <th>Acc обуч.</th>
              <th>Acc вал.</th>
              <th>Время</th>
            </tr>
          </thead>
          <tbody>
            {history.map((point, index) => (
              <tr key={point.epoch} className={index === bestIndex ? 'is-best' : ''}>
                <td>
                  {point.epoch}
                  {index === bestIndex && <small className="study-best-tag">лучший val_loss</small>}
                </td>
                <td>{formatLr(point.lr)}</td>
                <td>{formatLoss(point.train_loss)}</td>
                <td>
                  <b>{formatLoss(point.val_loss)}</b>
                </td>
                <td>{formatRatio(point.train_accuracy, 2)}</td>
                <td>
                  <b>{formatRatio(point.val_accuracy, 2)}</b>
                </td>
                <td>{formatSeconds(point.seconds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <small className="study-hint">
        Отмечена эпоха с минимальными потерями на валидации. Для финального теста используются веса
        последней завершённой эпохи.
      </small>
    </div>
  )
}

function studyParams(cfg: NeuralConfig): string[] {
  const optimizer = cfg.optimizer ?? 'adam'
  const schedule = cfg.schedule ?? 'step'
  const parts = [
    `опт. ${OPTIMIZER_LABELS[optimizer]}`,
    `lr ${formatLr(cfg.rate)}`,
    `batch ${cfg.batch}`,
    `hidden ${cfg.hidden}`,
    `dropout ${formatDecimal(cfg.dropout ?? 0.2)}`,
    `BN ${cfg.batchnorm ? 'да' : 'нет'}`,
    `WD ${formatDecimal(cfg.weight_decay ?? 0)}`,
    schedule === 'step'
      ? `шаг ${cfg.step_size ?? 2} · γ ${formatLr(cfg.gamma ?? 0.5)}`
      : 'постоянный lr',
    `patience ${cfg.patience ?? 0}`,
    `seed ${cfg.seed}`,
    `устр. ${DEVICE_LABELS[cfg.device]}`,
  ]
  if (optimizer === 'momentum' || optimizer === 'nesterov') {
    parts.splice(2, 0, `mom ${formatDecimal(cfg.momentum ?? 0.9)}`)
  }
  return parts
}

function StudyCompare({
  runs,
  selectedId,
  onSelect,
}: {
  runs: Run[]
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  return (
    <section className="panel study-compare">
      <div className="panel-head">
        <Activity size={19} />
        <h2>Сравнение запусков по валидации</h2>
        <span className="neural-count">{runs.length}</span>
      </div>
      <div className="study-compare-body">
        <p className="study-note">
          Сравнивайте результаты и параметры только по потерям и точности на валидации (10 000
          примеров). Лимит обучающих примеров указан для каждого запуска. Финальный тест (10 000
          отложенных примеров) выполняется один раз и не должен использоваться для подбора настроек.
        </p>
        <div className="study-table-wrap">
          <table className="study-table study-compare-table">
            <thead>
              <tr>
                <th>Запуск</th>
                <th>Вал. loss (мин.)</th>
                <th>Вал. accuracy (макс.)</th>
                <th>Эпох</th>
                <th>Лимит обучения</th>
                <th>Параметры</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => {
                const history = run.result?.history ?? []
                const last = history.length ? history[history.length - 1] : null
                let bestLoss: HistoryPoint | null = null
                let bestAcc: HistoryPoint | null = null
                for (const point of history) {
                  if (!bestLoss || point.val_loss < bestLoss.val_loss) bestLoss = point
                  if (!bestAcc || point.val_accuracy > bestAcc.val_accuracy) bestAcc = point
                }
                const early = Boolean(run.result?.early_stopped)
                const selected = run.id === selectedId
                const params = studyParams(run.config)
                return (
                  <tr
                    key={run.id}
                    className={selected ? 'is-selected' : ''}
                    onClick={() => onSelect(run.id)}
                  >
                    <td>
                      <button
                        type="button"
                        className="link study-run-link"
                        onClick={(e) => {
                          e.stopPropagation()
                          onSelect(run.id)
                        }}
                      >
                        Запуск {idLabel(run.id)}
                      </button>
                      <small>
                        {STATUS_LABELS[run.status]}
                        {early ? ' · ранняя остановка' : ''}
                      </small>
                    </td>
                    <td>
                      {bestLoss ? <b>{formatLoss(bestLoss.val_loss)}</b> : '—'}
                      {bestLoss && <small>эпоха {bestLoss.epoch}</small>}
                    </td>
                    <td>
                      {bestAcc ? <b>{formatRatio(bestAcc.val_accuracy, 2)}</b> : '—'}
                      {bestAcc && <small>эпоха {bestAcc.epoch}</small>}
                    </td>
                    <td>
                      {history.length}
                      {last && <small>lr {formatLr(last.lr)}</small>}
                    </td>
                    <td>
                      {formatInt(run.config.limit)}
                      <small>из 50 000</small>
                    </td>
                    <td>
                      <div className="study-params">
                        {params.map((part) => (
                          <span key={part}>{part}</span>
                        ))}
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  )
}

function RunView({
  run,
  ready,
  active,
  pending,
  onResume,
  onTest,
  onCancel,
  onOpenActive,
}: {
  run: Run
  ready: boolean
  active: Run | null
  pending: string
  onResume: (run: Run) => void
  onTest: (run: Run) => void
  onCancel: (run: Run) => void
  onOpenActive: (id: string) => void
}) {
  const [confirmTest, setConfirmTest] = useState(false)
  const cfg = run.config
  const arch = architectureOf(run)
  const studyMode = arch === 'study'
  const visionMode = arch === 'vision'
  const family: VisionFamily = cfg.family && VISION_FAMILIES.includes(cfg.family) ? cfg.family : 'vgg'
  const history = run.result?.history ?? []
  const samples = run.result?.samples ?? []
  const test = run.result?.test ?? null
  const earlyStopped = studyMode && Boolean(run.result?.early_stopped)
  const running = run.status === 'running'
  const testing = run.status === 'testing'
  const isActive = running || testing
  const otherActive = active && active.id !== run.id ? active : null
  const blocked = !ready || Boolean(active) || pending !== ''
  const canResume = !test && run.checkpoint && !isActive && !blocked && !earlyStopped
  const canTest = !test && run.checkpoint && !isActive && !blocked
  const pendingResume = pending === `resume:${run.id}`
  const pendingTest = pending === `test:${run.id}`
  const pendingCancel = pending === `cancel:${run.id}`
  const bestEpoch = history.length ? history.reduce((a, b) => (b.val_accuracy > a.val_accuracy ? b : a)) : null
  const bestLossEpoch = history.length
    ? history.reduce((a, b) => (b.val_loss < a.val_loss ? b : a))
    : null
  const lastPoint = history.length ? history[history.length - 1] : null
  const patience = cfg.patience ?? 0
  const optimizer = cfg.optimizer ?? 'adam'
  const schedule = cfg.schedule ?? 'step'
  const otherArch = otherActive ? architectureOf(otherActive) : null
  const otherLab = otherArch !== null && otherArch !== arch

  return (
    <section className="panel neural-run">
      <div className="neural-run-head">
        <div className="neural-run-title-row">
          <div className="neural-run-title">
            <h2>
              {arch === 'study'
                ? `MNIST · L07 · 784 → ${cfg.hidden} → 10`
                : arch === 'cnn'
                  ? 'MNIST · Свёрточная сеть'
                  : visionMode
                    ? `MNIST · L08 · ${VISION_FAMILY_LABELS[family]} · C = ${cfg.hidden}`
                    : `MNIST · 784 → ${cfg.hidden} → 10`}
            </h2>
            <StatusBadge status={run.status} />
          </div>
          <small className="neural-run-date">{formatDate(run.created)}</small>
        </div>
        <div className="neural-run-meta">
          <span>
            Эпох за запуск: <b>{cfg.epochs}</b>
          </span>
          <span>
            {visionMode ? 'Ширина каналов (C)' : 'Скрытый слой'}: <b>{cfg.hidden}</b>
          </span>
          <span>
            Скорость: <b>{studyMode || visionMode ? formatLr(cfg.rate) : formatRate(cfg.rate)}</b>
          </span>
          <span>
            Батч: <b>{cfg.batch}</b>
          </span>
          <span>
            Seed: <b>{cfg.seed}</b>
          </span>
          <span>
            Устройство: <b>{deviceLabel(run)}</b>
          </span>
          <span>
            Примеров: <b>{formatInt(cfg.limit)}</b>
          </span>
          {visionMode && (
            <>
              <span>
                Семейство: <b>{VISION_FAMILY_LABELS[family]}</b>
              </span>
              <span>
                Оптимизатор: <b>Adam</b>
              </span>
              {run.result?.params !== undefined && (
                <span>
                  Параметров: <b>{formatInt(run.result.params)}</b>
                </span>
              )}
              {run.result?.macs !== undefined && (
                <span>
                  MAC:{' '}
                  <b title={formatInt(run.result.macs)}>{formatMacs(run.result.macs)}</b>
                </span>
              )}
            </>
          )}
          {studyMode && (
            <>
              <span>
                Оптимизатор: <b>{OPTIMIZER_LABELS[optimizer]}</b>
              </span>
              {(optimizer === 'momentum' || optimizer === 'nesterov') && (
                <span>
                  Momentum: <b>{formatDecimal(cfg.momentum ?? 0.9)}</b>
                </span>
              )}
              <span>
                Weight decay: <b>{formatDecimal(cfg.weight_decay ?? 0)}</b>
              </span>
              <span>
                Dropout: <b>{formatRatio(cfg.dropout ?? 0.2, 0)}</b>
              </span>
              <span>
                BatchNorm: <b>{cfg.batchnorm ? 'да' : 'нет'}</b>
              </span>
              <span>
                Расписание: <b>{SCHEDULE_LABELS[schedule]}</b>
              </span>
              {schedule === 'step' && (
                <>
                  <span>
                    Шаг: <b>{cfg.step_size ?? 2} эп.</b>
                  </span>
                  <span>
                    Gamma: <b>{formatLr(cfg.gamma ?? 0.5)}</b>
                  </span>
                </>
              )}
              <span>
                Patience: <b>{patience === 0 ? 'выкл.' : patience}</b>
              </span>
            </>
          )}
        </div>

        {isActive && (
          <div className="neural-run-actions">
            <button
              type="button"
              className="secondary neural-cancel"
              disabled={pending !== ''}
              onClick={() => onCancel(run)}
            >
              {pendingCancel ? (
                <LoaderCircle className="spin" size={15} />
              ) : (
                <Square size={13} fill="currentColor" />
              )}
              {pendingCancel ? 'Останавливаем…' : testing ? 'Отменить тест' : 'Отменить обучение'}
            </button>
          </div>
        )}

        {!isActive && (
          <div className="neural-run-actions">
            <button
              type="button"
              className="primary"
              disabled={!canResume || pending !== ''}
              title={
                test
                  ? 'После финального теста продолжать обучение нельзя'
                  : earlyStopped
                    ? 'Сработала ранняя остановка: продолжать обучение нельзя, доступен только однократный финальный тест'
                    : !run.checkpoint
                      ? 'Контрольная точка не сохранена'
                      : undefined
              }
              onClick={() => onResume(run)}
            >
              {pendingResume ? (
                <LoaderCircle className="spin" size={15} />
              ) : (
                <Play size={15} fill="currentColor" />
              )}
              {pendingResume
                ? 'Продолжаем…'
                : `Продолжить обучение (+${cfg.epochs} ${epochsWord(cfg.epochs)})`}
            </button>
            <button
              type="button"
              className="secondary neural-test-button"
              disabled={!canTest || pending !== ''}
              title={
                test
                  ? 'Финальный тест уже выполнен'
                  : !run.checkpoint
                    ? 'Контрольная точка не сохранена'
                    : undefined
              }
              onClick={() => setConfirmTest(true)}
            >
              {pendingTest ? <LoaderCircle className="spin" size={15} /> : <TestTube size={15} />}
              {pendingTest ? 'Запускаем тест…' : 'Финальный тест · 10 000'}
            </button>
            <PythonExample config={cfg} />
          </div>
        )}

        {confirmTest && !test && !isActive && !otherActive && ready && pending === '' && (
          <div className="neural-confirm">
            <span>
              Финальный тест выполняется один раз на 10 000 отложенных примерах.
              {earlyStopped ? ' Используются веса последней эпохи (ранняя остановка).' : ''} После него
              продолжить обучение и повторить тест будет нельзя.
            </span>
            <button
              type="button"
              className="primary"
              onClick={() => {
                setConfirmTest(false)
                onTest(run)
              }}
            >
              <TestTube size={15} />
              Запустить тест
            </button>
            <button type="button" className="secondary" onClick={() => setConfirmTest(false)}>
              Отмена
            </button>
          </div>
        )}

        {!isActive && (
          <small className="neural-action-note">
            {test
              ? earlyStopped
                ? 'Ранняя остановка и финальный тест уже выполнены: повторный тест и продолжение обучения недоступны.'
                : 'Финальный тест уже выполнен: повторный тест и продолжение обучения недоступны.'
              : earlyStopped
                ? 'Ранняя остановка: сохранены веса последней эпохи. Продолжать обучение нельзя; можно один раз выполнить финальный тест.'
                : !run.checkpoint
                  ? 'Контрольная точка не сохранена — продолжить обучение и запустить финальный тест нельзя.'
                  : otherActive
                    ? 'Пока идёт другой запуск, продолжение и финальный тест недоступны.'
                    : 'Обучение продолжится с последней сохранённой эпохи и исходными настройками.'}
          </small>
        )}
      </div>

      <div className="neural-run-body">
        {(run.error || run.status === 'error') && (
          <div className="message error neural-run-error" role="alert">
            <TriangleAlert size={17} />
            <span>
              {run.error ||
                'Запуск завершился с ошибкой. Если контрольная точка сохранена, обучение можно продолжить.'}
            </span>
          </div>
        )}

        {otherActive && otherArch && (
          <div className="neural-progress info">
            <Activity size={18} />
            <div>
              <b>
                {otherLab
                  ? `Сейчас идёт запуск в ${LAB_LINKS[otherArch].title} — ${idLabel(otherActive.id)}`
                  : `Сейчас идёт другой запуск — ${idLabel(otherActive.id)}`}
              </b>
              <small>
                {otherLab
                  ? 'В L05–L12 может идти только один запуск. Пока он не завершится, новый запуск, продолжение и финальный тест недоступны.'
                  : 'Пока он не завершится, новый запуск, продолжение и финальный тест недоступны.'}
              </small>
            </div>
            {otherLab ? (
              <a
                className="link neural-cnn-cross-link"
                href={labHref(otherArch, otherActive)}
              >
                Перейти в {LAB_LINKS[otherArch].title} <ArrowRight size={14} />
              </a>
            ) : (
              <button type="button" className="link" onClick={() => onOpenActive(otherActive.id)}>
                Открыть <ArrowRight size={14} />
              </button>
            )}
          </div>
        )}

        {running && (
          <div className="neural-progress">
            <LoaderCircle className="spin" size={18} />
            <div>
              <b>Идёт обучение</b>
              <small>
                Графики и метрики обновляются каждые 2 секунды. Обучение можно отменить.
              </small>
            </div>
          </div>
        )}

        {testing && (
          <div className="neural-progress">
            <LoaderCircle className="spin" size={18} />
            <div>
              <b>Идёт финальный тест</b>
              <small>Проверяем сеть на 10 000 отложенных примерах. Это можно сделать только один раз.</small>
            </div>
          </div>
        )}

        {earlyStopped && (
          <div className="neural-progress study-early" role="status">
            <TriangleAlert size={18} />
            <div>
              <b>
                Ранняя остановка{lastPoint ? ` на эпохе ${lastPoint.epoch}` : ''}
              </b>
              <small>
                Потери на валидации (val_loss) не улучшались {patience} {epochsWord(patience)} подряд
                (patience = {patience}). Обучение прекращено, сохранены веса последней эпохи.
                Продолжать обучение нельзя; финальный тест на 10 000 примерах доступен один раз.
              </small>
            </div>
          </div>
        )}

        {test && (
          <div className="neural-test-result">
            <div className="neural-test-head">
              <h3>
                <TestTube size={17} />
                Финальный тест
              </h3>
              <small>Отложенная выборка · {formatInt(test.total)} примеров</small>
            </div>
            <div className="neural-test-grid">
              <div className="neural-test-tile">
                <small>Accuracy</small>
                <b>{formatRatio(test.accuracy, 2)}</b>
              </div>
              <div className="neural-test-tile">
                <small>Loss</small>
                <b>{formatLoss(test.loss)}</b>
              </div>
              <div className="neural-test-tile">
                <small>Примеров</small>
                <b>{formatInt(test.total)}</b>
              </div>
            </div>
            <p className="neural-test-note">
              Тест выполнен один раз{run.result?.device ? ` · устройство: ${run.result.device}` : ''}.
              {earlyStopped ? ' Оценены веса последней эпохи (ранняя остановка).' : ''} Повторный тест и
              продолжение обучения недоступны.
            </p>
          </div>
        )}

        {history.length > 0 && lastPoint && (
          <div className="neural-summary">
            <div>
              <small>Последняя эпоха</small>
              <b>{lastPoint.epoch}</b>
            </div>
            {studyMode && (
              <div>
                <small>lr последней эпохи</small>
                <b>{formatLr(lastPoint.lr)}</b>
              </div>
            )}
            <div>
              <small>Потери на валидации</small>
              <b>{formatLoss(lastPoint.val_loss)}</b>
            </div>
            <div>
              <small>Точность на валидации</small>
              <b>{formatRatio(lastPoint.val_accuracy, 2)}</b>
            </div>
            {studyMode && bestLossEpoch && (
              <div>
                <small>Лучший val_loss</small>
                <b>
                  {formatLoss(bestLossEpoch.val_loss)}{' '}
                  <em>· эпоха {bestLossEpoch.epoch}</em>
                </b>
              </div>
            )}
            {bestEpoch && (
              <div>
                <small>Лучшая точность</small>
                <b>
                  {formatRatio(bestEpoch.val_accuracy, 2)}{' '}
                  <em>· эпоха {bestEpoch.epoch}</em>
                </b>
              </div>
            )}
          </div>
        )}

        <div className="neural-charts">
          <MetricChart
            kind="loss"
            title="Потери · Loss"
            subtitle="Кросс-энтропия · меньше — лучше"
            history={history}
            keys={LOSS_KEYS}
          />
          <MetricChart
            kind="accuracy"
            title="Точность · Accuracy"
            subtitle="Доля верных ответов · больше — лучше"
            history={history}
            keys={ACCURACY_KEYS}
          />
        </div>
        {studyMode && <StudyHistoryTable history={history} />}
        <Samples
          samples={samples}
          active={isActive}
          mapsKind={arch === 'cnn' ? 'cnn' : arch === 'vision' ? 'vision' : undefined}
        />
      </div>
    </section>
  )
}

function CrossLabNotice({ target, run }: { target: Architecture; run: Run }) {
  const link = LAB_LINKS[target]
  return (
    <div className="neural-progress info neural-cnn-cross-notice">
      <Activity size={18} />
      <div>
        <b>Сейчас идёт запуск в {link.title}</b>
        <small>
          В L05–L12 одновременно может идти только один запуск. Дождитесь его завершения
          или отмените его в {link.title}.
        </small>
      </div>
      <a className="link neural-cnn-cross-link" href={labHref(target, run)}>
        Перейти в {link.title} <ArrowRight size={14} />
      </a>
    </div>
  )
}

export default function Neural({
  cnn = false,
  study = false,
  vision,
}: {
  cnn?: boolean
  study?: boolean
  vision?: VisionProp
  route?: string
}) {
  const mode: Architecture = vision ? 'vision' : study ? 'study' : cnn ? 'cnn' : 'mlp'
  const defaults = vision
    ? visionDefaults(vision.family, vision.width)
    : study
      ? STUDY_DEFAULTS
      : cnn
        ? CNN_DEFAULTS
        : MLP_DEFAULTS
  const [state, setState] = useState<NeuralState | null>(null)
  const [loading, setLoading] = useState(true)
  const [initialError, setInitialError] = useState('')
  const [syncError, setSyncError] = useState('')
  const [actionError, setActionError] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [pending, setPending] = useState('')
  const [cfg, setCfg] = useState<NeuralConfig>(defaults)
  const seq = useRef(0)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(
    mode === 'mlp'
      ? RUN_TOOLS.l05mlp
      : mode === 'cnn'
        ? RUN_TOOLS.l06cnn
        : mode === 'study'
          ? RUN_TOOLS.l07study
          : RUN_TOOLS.l08vision,
  )

  const load = useCallback(async (silent = false) => {
    const ticket = ++seq.current
    try {
      const raw = await api<NeuralState>('neural')
      if (ticket !== seq.current) return
      const next = normalize(raw)
      setState(next)
      setInitialError('')
      setSyncError('')
      const visible = next.runs.filter((run) => architectureOf(run) === mode)
      const matching = vision && visible.find((run) =>
        run.config.family === vision.family && run.config.hidden === vision.width)
      const request = currentRunRequest()
      setSelectedId((current) => {
        if (request.hasRunParam) return resolveRequestedRun(visible, request.requestedId)?.id ?? null
        return current && visible.some((run) => run.id === current)
          ? current
          : (matching?.id ?? visible[0]?.id ?? null)
      })
    } catch (e) {
      if (ticket !== seq.current) return
      if (silent) setSyncError(failure(e))
      else setInitialError(failure(e))
    } finally {
      if (ticket === seq.current) setLoading(false)
    }
  }, [mode, vision?.family, vision?.width])

  useEffect(() => {
    void load(false)
    return () => {
      seq.current++
    }
  }, [load])

  const activeRun =
    state?.runs.find((run) => run.status === 'running' || run.status === 'testing') ?? null
  const activeId = activeRun?.id ?? state?.busy?.href ?? null

  useEffect(() => {
    if (!activeId || pending) return
    const timer = window.setInterval(() => {
      void load(true)
    }, 2000)
    return () => window.clearInterval(timer)
  }, [activeId, pending, load])

  const update = (changes: Partial<NeuralConfig>) => setCfg((current) => ({ ...current, ...changes }))

  function retryInitial() {
    setInitialError('')
    setLoading(true)
    void load(false)
  }
  function selectRun(id: string) {
    setSelectedId(id)
    runNav.selectRun(id)
    setActionError('')
  }
  function resetConfig() {
    setCfg(defaults)
  }
  function randomSeed() {
    update({ seed: Math.floor(Math.random() * 1000001) })
  }
  function clampSeed() {
    update({
      seed: Number.isFinite(cfg.seed)
        ? Math.min(1000000, Math.max(0, Math.round(cfg.seed)))
        : defaults.seed,
    })
  }

  async function act(kind: 'create' | 'resume' | 'test' | 'cancel', run?: Run) {
    if (pending) return
    if (kind === 'create') {
      const problem = validateConfig(cfg, mode)
      if (problem) {
        setActionError(problem)
        return
      }
    }
    seq.current++
    setPending(kind === 'create' ? 'create' : `${kind}:${run!.id}`)
    setActionError('')
    try {
      const result =
        kind === 'create'
          ? await api<Run>('neural', cfg)
          : await api<Run>(`neural/${encodeURIComponent(run!.id)}/${kind}`, {})
      setState((prev) => {
        if (!prev) return prev
        const exists = prev.runs.some((item) => item.id === result.id)
        const runs =
          kind === 'create' && !exists
            ? [result, ...prev.runs]
            : prev.runs.map((item) => (item.id === result.id ? result : item))
        return { ...prev, runs }
      })
      setSelectedId(result.id)
      runNav.selectRun(result.id)
      await load(true)
    } catch (e) {
      setActionError(failure(e))
      await load(true)
    } finally {
      setPending('')
    }
  }

  const runs = (state?.runs ?? []).filter((run) => architectureOf(run) === mode)
  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const selectedRun = explicitRun
    ? (requestedRun ?? null)
    : (runs.find((run) => run.id === selectedId) ?? runs[0] ?? null)
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const activeArch = activeRun ? architectureOf(activeRun) : null
  const crossTarget: Architecture | null =
    activeRun && activeArch && activeArch !== mode ? activeArch : null
  const busy = pending !== ''
  const ready = Boolean(state?.ready && !state.busy)
  const startDisabled = !ready || busy || Boolean(activeRun)
  const seedValid = Number.isFinite(cfg.seed) && Number.isInteger(cfg.seed) && cfg.seed >= 0 && cfg.seed <= 1000000

  return (
    <div className="neural-page">
      <div className="headline neural-headline">
        {mode === 'vision' ? (
          <div>
            <h1>
              Свёрточные архитектуры <span className="badge">L08 · MNIST</span>
            </h1>
            <p className="neural-lead">
              VGG, ResNet, ResNeXt и Inception на MNIST 28×28 в учебном масштабе: ширина каналов
              C = 16, 32 или 64, оптимизатор только Adam и сравнение запусков по валидации.
            </p>
          </div>
        ) : mode === 'study' ? (
          <div>
            <h1>
              Режимы обучения <span className="badge">L07 · MNIST</span>
            </h1>
            <p className="neural-lead">
              Оптимизаторы, BatchNorm, Dropout, расписание скорости обучения и ранняя остановка на MNIST:
              сравните настройки MLP из L05 на одной валидационной выборке.
            </p>
          </div>
        ) : mode === 'cnn' ? (
          <div>
            <h1>
              Свёрточная сеть <span className="badge">L06 · CNN</span>
            </h1>
            <p className="neural-lead">
              Распознавание цифр MNIST адаптированной под 28×28 LeNet: свёртки 3×3 находят локальные
              признаки, pooling сжимает карты, линейный слой выбирает один из 10 классов.
            </p>
          </div>
        ) : (
          <div>
            <h1>
              Нейронная сеть <span className="badge">L05 · MLP</span>
            </h1>
            <p className="neural-lead">
              Распознавание рукописных цифр MNIST: 784 пикселя → скрытый слой с ReLU → 10 классов.
            </p>
          </div>
        )}
        <div className="row actions neural-links">
          {mode === 'vision' ? (
            <>
              <a className="secondary" href="#lab/l08">
                <FlaskConical />
                Схемы CNN
              </a>
              <a className="secondary" href="#course/7/8">
                <BookOpen />
                Теория L08
              </a>
              <a className="secondary" href="#course/exercises/l08">
                <CircleCheck />
                Упражнения
              </a>
            </>
          ) : mode === 'study' ? (
            <>
              <a className="secondary" href="#lab/l07">
                <FlaskConical />
                Оптимизаторы
              </a>
              <a className="secondary" href="#course/6/8">
                <BookOpen />
                Теория
              </a>
              <a className="secondary" href="#course/exercises/l07">
                <CircleCheck />
                Упражнения
              </a>
            </>
          ) : mode === 'cnn' ? (
            <>
              <a className="secondary" href="#lab/l06">
                <FlaskConical />
                Свёртка по шагам
              </a>
              <a className="secondary" href="#course/5/2">
                <BookOpen />
                Теория L06
              </a>
              <a className="secondary" href="#course/exercises/l06">
                <CircleCheck />
                Упражнения
              </a>
              <a className="secondary" href="#lab/l05">
                <ArrowLeft />
                L05 · MLP
              </a>
            </>
          ) : (
            <>
              <a className="secondary" href="#lab/l05">
                <FlaskConical />
                Лаборатория
              </a>
              <a className="secondary" href="#lab/l06">
                <Layers />
                Свёрточная сеть L06
              </a>
              <a className="secondary" href="#course/4/3">
                <BookOpen />
                Теория L05
              </a>
              <a className="secondary" href="#course/exercises/l05">
                <CircleCheck />
                Упражнения
              </a>
            </>
          )}
        </div>
      </div>

      {state?.busy && (
        <div className="message neural-alert warning" role="status">
          Сейчас выполняется задание в <a href={state.busy.href}>{state.busy.title}</a>.
        </div>
      )}
      {state && !state.ready && (
        <div className="message error neural-ready" role="alert">
          <TriangleAlert size={19} />
          <div>
            <b>Обучение сейчас недоступно</b>
            <p>{state.reason || 'Сервер не готов запускать нейронную сеть.'}</p>
          </div>
        </div>
      )}
      {actionError && (
        <div className="message error neural-alert" role="alert">
          <TriangleAlert size={18} />
          <span>{actionError}</span>
        </div>
      )}
      {syncError && (
        <div className="message neural-alert warning" role="status">
          <RefreshCw size={17} />
          <span>Не удалось обновить состояние: {syncError} Попробуем ещё раз автоматически.</span>
        </div>
      )}

      <div className="neural-layout">
        <section className="panel neural-controls" aria-label="Параметры обучения">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Параметры обучения</h2>
            <button
              type="button"
              className="icon"
              title="Сбросить параметры"
              aria-label="Сбросить параметры"
              disabled={busy}
              onClick={resetConfig}
            >
              <RotateCcw size={17} />
            </button>
          </div>
          {mode === 'vision' ? (
            <VisionSettings
              cfg={cfg}
              update={update}
              activeRun={activeRun}
              crossTarget={crossTarget}
              ready={ready}
              pending={pending}
              busy={busy}
              onStart={() => void act('create')}
            />
          ) : mode === 'study' ? (
            <StudySettings
              cfg={cfg}
              update={update}
              activeRun={activeRun}
              crossTarget={crossTarget}
              ready={ready}
              pending={pending}
              busy={busy}
              onStart={() => void act('create')}
            />
          ) : (
            <div className="neural-form">
              <RangeField
                label="Эпох за запуск"
                value={cfg.epochs}
                min={1}
                max={15}
                step={1}
                format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
                onChange={(epochs) => update({ epochs })}
              />
              <RangeField
                label="Нейронов скрытого слоя"
                value={cfg.hidden}
                min={16}
                max={512}
                step={16}
                format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
                onChange={(hidden) => update({ hidden })}
              />
              <RangeField
                label="Скорость обучения (lr)"
                value={cfg.rate}
                min={0.001}
                max={1}
                step={0.001}
                format={formatRate}
                onChange={(rate) => update({ rate })}
              />
              <div className="neural-field">
                <span className="neural-field-title">Размер мини-батча</span>
                <Segmented
                  label="Размер мини-батча"
                  value={cfg.batch}
                  options={BATCH_OPTIONS}
                  onChange={(batch) => update({ batch })}
                />
              </div>
              <label className="neural-field">
                <span className="neural-field-title">Seed (зерно случайности)</span>
                <div className="neural-seed-row">
                  <input
                    type="number"
                    inputMode="numeric"
                    min={0}
                    max={1000000}
                    step={1}
                    value={Number.isFinite(cfg.seed) ? cfg.seed : ''}
                    aria-invalid={!seedValid}
                    aria-label="Seed"
                    onChange={(e) =>
                      update({ seed: e.target.value === '' ? Number.NaN : Number(e.target.value) })
                    }
                    onBlur={clampSeed}
                  />
                  <button
                    type="button"
                    className="secondary"
                    title="Случайный seed"
                    aria-label="Случайный seed"
                    onClick={randomSeed}
                  >
                    <Dices size={17} />
                  </button>
                </div>
              </label>
              <div className="neural-field">
                <span className="neural-field-title">Устройство</span>
                <Segmented
                  label="Устройство"
                  value={cfg.device}
                  options={DEVICE_OPTIONS}
                  labels={DEVICE_LABELS}
                  onChange={(device) => update({ device })}
                />
              </div>
              <RangeField
                label="Примеров для обучения"
                value={cfg.limit}
                min={1000}
                max={50000}
                step={1000}
                format={formatInt}
                onChange={(limit) => update({ limit })}
              />
              <button
                type="button"
                className="primary neural-start"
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
                    ? activeRun.status === 'testing' ? 'Идёт тест…' : 'Идёт обучение…'
                    : 'Обучить сеть'}
              </button>
              <PythonExample config={cfg} label="Код с этими настройками" />
              {activeRun && (
                <small className="neural-form-note">
                  {crossTarget
                    ? `Сейчас активен запуск в ${LAB_LINKS[crossTarget].title} — новый запуск недоступен.`
                    : 'Дождитесь завершения или отмените активный запуск.'}
                </small>
              )}
              {!state?.ready && state && (
                <small className="neural-form-note">Запуск станет доступен, когда сервер будет готов.</small>
              )}
            </div>
          )}
          <SplitBlock
            limit={cfg.limit}
            hidden={cfg.hidden}
            cnn={mode === 'cnn'}
            study={mode === 'study'}
            visionFamily={
              mode === 'vision' && cfg.family && VISION_FAMILIES.includes(cfg.family)
                ? cfg.family
                : undefined
            }
            optimizer={cfg.optimizer}
            dropout={cfg.dropout}
            batchnorm={cfg.batchnorm}
          />
        </section>

        <div className="neural-main">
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
              onRetry={retryInitial}
            />
          ) : (
            <>
              {!missingRun && mode !== 'vision' && runs.length > 1 && (
                <RunsList runs={runs} selectedId={selectedRun?.id ?? null} onSelect={selectRun} />
              )}
              {!missingRun && mode === 'study' && runs.length > 1 && (
                <StudyCompare
                  runs={runs}
                  selectedId={selectedRun?.id ?? null}
                  onSelect={selectRun}
                />
              )}
              {!missingRun && mode === 'vision' && runs.length > 1 && (
                <VisionCompare
                  runs={runs}
                  selectedId={selectedRun?.id ?? null}
                  onSelect={selectRun}
                />
              )}
              {missingRun ? (
                <RunNotFound
                  runId={runNav.requestedId}
                  journalHref={journalHref}
                  labHref={runNav.labHref}
                />
              ) : selectedRun ? (
                <RunView
                  key={selectedRun.id}
                  run={selectedRun}
                  ready={ready}
                  active={activeRun}
                  pending={pending}
                  onResume={(run) => void act('resume', run)}
                  onTest={(run) => void act('test', run)}
                  onCancel={(run) => void act('cancel', run)}
                  onOpenActive={selectRun}
                />
              ) : (
                <>
                  {crossTarget && activeRun && (
                    <CrossLabNotice target={crossTarget} run={activeRun} />
                  )}
                  {mode === 'vision' ? (
                    <VisionIntro cfg={cfg} />
                  ) : mode === 'study' ? (
                    <StudyIntro cfg={cfg} />
                  ) : mode === 'cnn' ? (
                    <CnnIntro cfg={cfg} />
                  ) : (
                    <Intro cfg={cfg} />
                  )}
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  )
}


