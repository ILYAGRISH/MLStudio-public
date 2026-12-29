import { useRef, useState } from 'react'
import { Code2, Download, X } from 'lucide-react'
import { api, download } from './api'
import { runHref } from './runNavigation'

export type Device = 'auto' | 'cpu' | 'cuda'
export type Architecture = 'mlp' | 'cnn' | 'study' | 'vision'
export type Optimizer = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam'
export type Schedule = 'constant' | 'step'
export type VisionFamily = 'vgg' | 'inception' | 'resnet' | 'resnext'
export type VisionWidth = 16 | 32 | 64
export type VisionProp = { family: VisionFamily; width: VisionWidth }
export type NeuralConfig = {
  epochs: number
  hidden: number
  rate: number
  batch: number
  seed: number
  device: Device
  limit: number
  architecture?: Architecture
  family?: VisionFamily
  optimizer?: Optimizer
  momentum?: number
  dropout?: number
  batchnorm?: boolean
  weight_decay?: number
  schedule?: Schedule
  step_size?: number
  gamma?: number
  patience?: number
}
export type HistoryPoint = {
  epoch: number
  train_loss: number
  val_loss: number
  train_accuracy: number
  val_accuracy: number
  seconds: number
  lr?: number
}
export type Sample = {
  pixels: string
  actual: number
  predicted: number
  probabilities: number[]
  maps?: string[]
}
export type TestResult = { accuracy: number; loss: number; total: number }
export type RunResult = {
  device?: string
  history: HistoryPoint[]
  samples: Sample[]
  test: TestResult | null
  early_stopped?: boolean
  params?: number
  macs?: number
}
export type RunStatus = 'running' | 'testing' | 'done' | 'cancelled' | 'error'
export type Run = {
  id: string
  created: string
  config: NeuralConfig
  status: RunStatus
  error: string
  checkpoint: boolean
  result: RunResult | null
}
export type NeuralState = {
  ready: boolean
  reason: string
  runs: Run[]
  busy?: { title: string; href: string } | null
}
export type MetricKey = 'train_loss' | 'val_loss' | 'train_accuracy' | 'val_accuracy'

export const VISION_FAMILIES: VisionFamily[] = ['vgg', 'resnet', 'resnext', 'inception']
export const VISION_WIDTHS: VisionWidth[] = [16, 32, 64]
export const VISION_FAMILY_LABELS: Record<VisionFamily, string> = {
  vgg: 'VGG',
  resnet: 'ResNet',
  resnext: 'ResNeXt',
  inception: 'Inception',
}
export const OPTIMIZER_OPTIONS: Optimizer[] = ['sgd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam']
export const OPTIMIZER_LABELS: Record<Optimizer, string> = {
  sgd: 'SGD',
  momentum: 'SGD + Momentum',
  nesterov: 'SGD + Nesterov',
  adagrad: 'Adagrad',
  rmsprop: 'RMSprop',
  adam: 'Adam',
}
export const OPTIMIZER_RATES: Record<Optimizer, number> = {
  sgd: 0.1,
  momentum: 0.01,
  nesterov: 0.01,
  adagrad: 0.01,
  rmsprop: 0.001,
  adam: 0.001,
}
export const SCHEDULE_OPTIONS: Schedule[] = ['constant', 'step']
export const SCHEDULE_LABELS: Record<Schedule, string> = { constant: 'Постоянная', step: 'Шаг' }
export const BATCH_OPTIONS = [32, 64, 128, 256]
export const DEVICE_OPTIONS: Device[] = ['auto', 'cpu', 'cuda']
export const DEVICE_LABELS: Record<Device, string> = { auto: 'Авто', cpu: 'CPU', cuda: 'CUDA' }
export const STATUS_LABELS: Record<RunStatus, string> = {
  running: 'Обучается',
  testing: 'Тестируется',
  done: 'Готово',
  cancelled: 'Остановлен',
  error: 'Ошибка',
}
export const LAB_LINKS: Record<Architecture, { href: string; title: string; short: string }> = {
  mlp: { href: '#lab/l05', title: 'L05 · MLP', short: 'L05' },
  cnn: { href: '#lab/l06/cnn', title: 'L06 «Свёрточная сеть»', short: 'L06' },
  study: { href: '#lab/l07/training', title: 'L07 «Режимы обучения»', short: 'L07' },
  vision: { href: '#lab/l08/training', title: 'L08 «Обучение CNN»', short: 'L08' },
}

export const architectureOf = (run: Run): Architecture =>
  run.config?.architecture === 'study'
    ? 'study'
    : run.config?.architecture === 'cnn'
      ? 'cnn'
      : run.config?.architecture === 'vision'
        ? 'vision'
        : 'mlp'
export const visionRunRoute = (run: Run) => {
  const family = VISION_FAMILIES.includes(run.config.family as VisionFamily) ? run.config.family : 'vgg'
  const width = VISION_WIDTHS.includes(run.config.hidden as VisionWidth) ? run.config.hidden : 32
  return `#lab/l08/training/${family}/${width}`
}
export const labHref = (arch: Architecture, run?: Run | null) => {
  if (arch === 'vision' && run) {
    const family = VISION_FAMILIES.includes(run.config.family as VisionFamily) ? run.config.family : 'resnet'
    const width = VISION_WIDTHS.includes(run.config.hidden as VisionWidth) ? run.config.hidden : 16
    return runHref(`lab/l08/training/${family}/${width}`, run.id)
  }
  return LAB_LINKS[arch].href
}
export const deviceLabel = (run: Run) => run.result?.device?.toUpperCase() ?? DEVICE_LABELS[run.config.device]
export const imageSrc = (value: string) => (value.startsWith('data:') ? value : 'data:image/png;base64,' + value)
export const failure = (e: unknown) =>
  e instanceof Error ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'
export const normalize = (raw: NeuralState): NeuralState => ({
  ready: Boolean(raw?.ready),
  busy: raw?.busy,
  reason: typeof raw?.reason === 'string' ? raw.reason : '',
  runs: Array.isArray(raw?.runs) ? raw.runs : [],
})
export const formatInt = (value: number) =>
  Number.isFinite(value) ? Math.round(value).toLocaleString('ru-RU') : '—'
export const formatRate = (value: number) => {
  if (!Number.isFinite(value)) return '—'
  return String(Math.round(value * 1000) / 1000).replace('.', ',')
}
export const formatLr = (value: number | undefined) => {
  if (value === undefined || !Number.isFinite(value)) return '—'
  if (value === 0) return '0'
  return value.toLocaleString('ru-RU', { maximumSignificantDigits: 3 })
}
export const formatDecimal = (value: number | undefined) => {
  if (value === undefined || !Number.isFinite(value)) return '—'
  return String(Number(value.toPrecision(6))).replace('.', ',')
}
export const formatRatio = (value: number, digits = 2) =>
  Number.isFinite(value) ? (100 * value).toFixed(digits).replace('.', ',') + '%' : '—'
export const formatLoss = (value: number) =>
  Number.isFinite(value) ? value.toFixed(4).replace('.', ',') : '—'
export const formatSeconds = (value: number) =>
  Number.isFinite(value) ? value.toFixed(1).replace('.', ',') + ' с' : '—'
export const formatMacs = (value: number | undefined) =>
  value === undefined || !Number.isFinite(value) ? '—' : formatInt(value)
export const formatDate = (iso: string) => {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString('ru-RU', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}
export const idLabel = (id: string) => '#' + (id.length > 10 ? id.slice(0, 10) + '…' : id)
export function epochsWord(count: number) {
  const lastTwo = count % 100
  const last = count % 10
  if (last === 1 && lastTwo !== 11) return 'эпоха'
  if (last >= 2 && last <= 4 && (lastTwo < 12 || lastTwo > 14)) return 'эпохи'
  return 'эпох'
}

export function RangeField({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  format: (value: number) => string
  onChange: (value: number) => void
}) {
  const clamped = Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : min
  const percent = max === min ? 0 : ((clamped - min) / (max - min)) * 100
  return (
    <label className="neural-range">
      <span className="neural-range-head">
        <span>{label}</span>
        <b>{format(value)}</b>
      </span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={clamped}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{
          background: `linear-gradient(to right, var(--violet) ${percent}%, #e7e8f0 ${percent}%)`,
        }}
      />
      <span className="neural-range-ends" aria-hidden="true">
        <span>{format(min)}</span>
        <span>{format(max)}</span>
      </span>
    </label>
  )
}

export function Segmented<T extends string | number>({
  value,
  options,
  labels,
  onChange,
  label,
  className = '',
}: {
  value: T
  options: readonly T[]
  labels?: Partial<Record<T, string>>
  onChange: (value: T) => void
  label: string
  className?: string
}) {
  return (
    <div className={'neural-seg' + (className ? ' ' + className : '')} role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={String(option)}
          type="button"
          className={option === value ? 'active' : ''}
          aria-pressed={option === value}
          onClick={() => onChange(option)}
        >
          {labels?.[option] ?? String(option)}
        </button>
      ))}
    </div>
  )
}

export function PythonExample({ config, label = 'Python' }: { config: NeuralConfig; label?: string }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [code, setCode] = useState('')
  const [error, setError] = useState('')
  const cnn = config.architecture === 'cnn'
  const study = config.architecture === 'study'
  const vision = config.architecture === 'vision'
  const familyLabel = VISION_FAMILY_LABELS[config.family ?? 'vgg']
  async function open() {
    setError('')
    setCode('')
    dialog.current?.showModal()
    try {
      setCode((await api<{ code: string }>('neural/code', config)).code)
    } catch (e) {
      setError(failure(e))
    }
  }
  return (
    <>
      <button type="button" className="link" onClick={open}>
        <Code2 size={16} /> {label}
      </button>
      <dialog
        ref={dialog}
        className="neural-python"
        aria-label={
          study
            ? 'Обучение сети с режимами обучения MNIST на Python'
            : vision
              ? `Обучение архитектуры ${familyLabel} MNIST на Python`
              : cnn
                ? 'Обучение свёрточной сети MNIST на Python'
                : 'Обучение MNIST на Python'
        }
      >
        <div className="row spread">
          <h2>
            {study
              ? 'MNIST · режимы обучения · Python'
              : vision
                ? `MNIST · ${familyLabel} · Python`
                : cnn
                  ? 'MNIST · свёрточная сеть · Python'
                  : 'MNIST · Python'}
          </h2>
          <button className="icon" aria-label="Закрыть" onClick={() => dialog.current?.close()}><X /></button>
        </div>
        <p>
          Скрипт обучает новую {cnn || vision ? 'свёрточную ' : ''}сеть
          {vision ? ` ${familyLabel} (C = ${config.hidden})` : ''} с этими настройками. Число эпох:{' '}
          {config.epochs}. Запустите его из папки ML Studio в окружении .venv-nn. Сохранённая модель и
          тестовые данные не используются.
        </p>
        {code ? (
          <>
            <pre tabIndex={0}>{code}</pre>
            <button
              className="secondary"
              onClick={() =>
                download(
                  new Blob([code]),
                  study
                    ? 'mnist_study_training.py'
                    : vision
                      ? 'mnist_vision_training.py'
                      : cnn
                        ? 'mnist_cnn_training.py'
                        : 'mnist_training.py',
                )
              }
            >
              <Download size={16} /> Скачать .py
            </button>
          </>
        ) : <p role="status">{error || 'Готовим пример…'}</p>}
      </dialog>
    </>
  )
}
