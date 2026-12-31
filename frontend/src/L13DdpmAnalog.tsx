import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { api } from './api'

export type L13DdpmChoice = 'author' | 'reserve'

export type L13DdpmStatus = {
  available: boolean
  reserve_ready: boolean
  reason: string | null
  steps: number
  epochs: number
  seed: number
  loss_first: number | null
  loss_last: number | null
  lr_first: number | null
  lr_last: number | null
  sample_sha256: string
  metrics_sha256: string
  reserve_dir: string
  author_output_dir: string
}

export type L13DdpmTemplates = {
  codes: {
    '332': string
    '333': string
    '335': string
  }
}

type Series = { steps: number; loss: number[]; lr: number[] }

export const L13_DDPM_CELLS = [332, 333, 335] as const
export const L13_DDPM_ACTION = 'l13:reserve'
export const L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE =
  'Учебный аналог ML Studio L13 недоступен: файлы комплекта отсутствуют или не прошли проверку SHA-256. Авторский код не подменяется и сеть автоматически не запускается; выберите авторский архив.'

const CHOICE_KEY = 'mlstudio:L13:ddpm-choice'
let choiceFallback: L13DdpmChoice = 'author'

export function isL13DdpmCell(cellId: number) {
  return (L13_DDPM_CELLS as readonly number[]).includes(cellId)
}

export function readL13DdpmChoice(): L13DdpmChoice {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const stored = window.sessionStorage.getItem(CHOICE_KEY)
      if (stored === 'reserve' || stored === 'author') {
        choiceFallback = stored
        return stored
      }
    }
  } catch { /* sessionStorage can be unavailable */ }
  return choiceFallback
}

export function writeL13DdpmChoice(choice: L13DdpmChoice) {
  choiceFallback = choice
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) window.sessionStorage.setItem(CHOICE_KEY, choice)
  } catch { /* sessionStorage can be unavailable */ }
}

function finiteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

export function parseL13DdpmStatus(value: unknown): L13DdpmStatus | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  if (typeof v.available !== 'boolean' || typeof v.reserve_ready !== 'boolean') return null
  const optNumber = (item: unknown) => item === null || item === undefined || finiteNumber(item)
  if (!optNumber(v.loss_first) || !optNumber(v.loss_last) || !optNumber(v.lr_first) || !optNumber(v.lr_last)) return null
  return {
    available: v.available,
    reserve_ready: v.reserve_ready,
    reason: typeof v.reason === 'string' && v.reason ? v.reason : null,
    steps: finiteNumber(v.steps) ? v.steps : 4690,
    epochs: finiteNumber(v.epochs) ? v.epochs : 10,
    seed: finiteNumber(v.seed) ? v.seed : 42,
    loss_first: finiteNumber(v.loss_first) ? v.loss_first : null,
    loss_last: finiteNumber(v.loss_last) ? v.loss_last : null,
    lr_first: finiteNumber(v.lr_first) ? v.lr_first : null,
    lr_last: finiteNumber(v.lr_last) ? v.lr_last : null,
    sample_sha256: typeof v.sample_sha256 === 'string' ? v.sample_sha256 : '',
    metrics_sha256: typeof v.metrics_sha256 === 'string' ? v.metrics_sha256 : '',
    reserve_dir: typeof v.reserve_dir === 'string' && v.reserve_dir ? v.reserve_dir : 'mlstudio_ddpm_analog/ddpm-fmnist-28',
    author_output_dir: typeof v.author_output_dir === 'string' && v.author_output_dir ? v.author_output_dir : 'ddpm-fmnist-28',
  }
}

export function parseL13DdpmTemplates(value: unknown): L13DdpmTemplates | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const raw = value as { codes?: unknown }
  if (!raw.codes || typeof raw.codes !== 'object' || Array.isArray(raw.codes)) return null
  const codes = raw.codes as Record<string, unknown>
  for (const id of ['332', '333', '335']) {
    if (typeof codes[id] !== 'string' || !(codes[id] as string).trim()) return null
  }
  return { codes: { '332': codes['332'] as string, '333': codes['333'] as string, '335': codes['335'] as string } }
}

export function parseL13DdpmCells(value: unknown): { status: L13DdpmStatus | null; templates: L13DdpmTemplates | null } | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const v = value as Record<string, unknown>
  const status = parseL13DdpmStatus(v.status)
  const templates = parseL13DdpmTemplates(v.templates)
  if (!status && !templates) return null
  return { status, templates }
}

const lossFmt = new Intl.NumberFormat('ru-RU', { maximumSignificantDigits: 5 })
function formatLoss(value: number) {
  return lossFmt.format(value)
}
function formatLr(value: number) {
  return value.toExponential(3).replace('.', ',')
}

function Chart({
  title, yLabel, values, color, log = false, formatValue, formatTick,
}: {
  title: string
  yLabel: string
  values: number[]
  color: string
  log?: boolean
  formatValue: (value: number) => string
  formatTick: (value: number) => string
}) {
  const W = 720, H = 250, PL = 78, PR = 18, PT = 22, PB = 42
  const n = values.length
  const [hover, setHover] = useState<number | null>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const titleId = useId()

  const geom = useMemo(() => {
    const t = (v: number) => log ? Math.log10(Math.max(v, 1e-12)) : v
    let lo = Infinity, hi = -Infinity
    for (const v of values) { const tv = t(v); if (tv < lo) lo = tv; if (tv > hi) hi = tv }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = 0; hi = 1 }
    if (hi === lo) { hi += 1; lo -= 1 }
    const pad = (hi - lo) * 0.07
    lo -= pad; hi += pad
    const x = (i: number) => PL + (n <= 1 ? 0 : (i / (n - 1)) * (W - PL - PR))
    const y = (v: number) => PT + (1 - (t(v) - lo) / (hi - lo)) * (H - PT - PB)
    let points = ''
    for (let i = 0; i < n; i++) points += `${i === 0 ? '' : ' '}${x(i).toFixed(2)},${y(values[i]).toFixed(2)}`
    const yTicks: { pos: number; label: string }[] = []
    for (let k = 0; k < 5; k++) {
      const tv = lo + (hi - lo) * (k / 4)
      const val = log ? 10 ** tv : tv
      yTicks.push({ pos: PT + (1 - k / 4) * (H - PT - PB), label: formatTick(val) })
    }
    const xTicks = [0, 1000, 2000, 3000, 4000, Math.max(0, n - 1)]
      .filter((v, i, arr) => i === 0 || v !== arr[i - 1])
      .map(v => ({ x: x(v), label: String(v) }))
    return { points, x, y, yTicks, xTicks }
  }, [values, log, n, formatTick])

  const pick = useCallback((clientX: number) => {
    const svg = svgRef.current
    if (!svg || n <= 1) return
    const rect = svg.getBoundingClientRect()
    const vx = ((clientX - rect.left) / Math.max(1, rect.width)) * W
    const ratio = Math.min(1, Math.max(0, (vx - PL) / (W - PL - PR)))
    setHover(Math.round(ratio * (n - 1)))
  }, [n])

  const point = hover != null && hover >= 0 && hover < n ? { x: geom.x(hover), y: geom.y(values[hover]), value: values[hover] } : null
  const tooltipX = point ? Math.min(W - PR - 168, Math.max(PL, point.x - 84)) : 0
  return <div className="l13-ddpm-chart">
    <div className="l13-ddpm-chart-head">
      <b id={titleId}>{title}</b>
      <span>{yLabel} · шагов: {n}</span>
    </div>
    <svg ref={svgRef} className="l13-ddpm-svg" viewBox={`0 0 ${W} ${H}`} role="group" aria-labelledby={titleId}
      tabIndex={0}
      onPointerMove={e => pick(e.clientX)}
      onPointerDown={e => pick(e.clientX)}
      onPointerLeave={() => setHover(h => h == null ? h : null)}
      onKeyDown={e => {
        if (e.key === 'ArrowLeft') { e.preventDefault(); setHover(h => Math.max(0, (h ?? n - 1) - (e.shiftKey ? 100 : 10))) }
        else if (e.key === 'ArrowRight') { e.preventDefault(); setHover(h => Math.min(n - 1, (h ?? 0) + (e.shiftKey ? 100 : 10))) }
        else if (e.key === 'Home') { e.preventDefault(); setHover(0) }
        else if (e.key === 'End') { e.preventDefault(); setHover(n - 1) }
      }}>
      {geom.yTicks.map((tick, i) => <g key={`y-${i}`}>
        <line x1={PL} x2={W - PR} y1={tick.pos} y2={tick.pos} className="l13-ddpm-grid"/>
        <text x={PL - 8} y={tick.pos + 4} textAnchor="end" className="l13-ddpm-axis-label">{tick.label}</text>
      </g>)}
      <line x1={PL} x2={PL} y1={PT} y2={H - PB} className="l13-ddpm-axis"/>
      <line x1={PL} x2={W - PR} y1={H - PB} y2={H - PB} className="l13-ddpm-axis"/>
      {geom.xTicks.map((tick, i) => <g key={`x-${i}`}>
        <line x1={tick.x} x2={tick.x} y1={H - PB} y2={H - PB + 4} className="l13-ddpm-axis"/>
        <text x={tick.x} y={H - PB + 17} textAnchor="middle" className="l13-ddpm-axis-label">{tick.label}</text>
      </g>)}
      <text x={(PL + W - PR) / 2} y={H - 6} textAnchor="middle" className="l13-ddpm-axis-title">Шаг обучения (iter)</text>
      <text x={15} y={(PT + H - PB) / 2} textAnchor="middle" transform={`rotate(-90 15 ${(PT + H - PB) / 2})`} className="l13-ddpm-axis-title">{yLabel}</text>
      <polyline points={geom.points} fill="none" stroke={color} strokeWidth={1.8} vectorEffect="non-scaling-stroke" strokeLinejoin="round"/>
      {point && <>
        <line x1={point.x} x2={point.x} y1={PT} y2={H - PB} className="l13-ddpm-cursor"/>
        <circle cx={point.x} cy={point.y} r={4} fill={color} stroke="#fff" strokeWidth={1.5}/>
        <g transform={`translate(${tooltipX}, ${PT + 6})`}>
          <rect width={168} height={38} rx={6} className="l13-ddpm-tooltip-bg"/>
          <text x={8} y={15} className="l13-ddpm-tooltip-text">шаг {hover}</text>
          <text x={8} y={30} className="l13-ddpm-tooltip-text">{formatValue(point.value)}</text>
        </g>
      </>}
    </svg>
    <output className="l13-ddpm-readout" aria-live="polite">
      {point ? `Шаг ${hover}: ${formatValue(point.value)}` : 'Наведите курсор или нажмите стрелки ←/→ на графике, чтобы увидеть точное значение шага.'}
    </output>
  </div>
}

function L13DdpmBrowser({ status }: { status: L13DdpmStatus }) {
  const [open, setOpen] = useState(false)
  const [series, setSeries] = useState<Series | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [logLoss, setLogLoss] = useState(true)

  useEffect(() => {
    if (!open || series || loading || error || !status.available) return
    let alive = true
    setLoading(true); setError('')
    api<Series>('live/12/ddpm-analog/series')
      .then(data => {
        if (!alive) return
        if (!data || data.steps !== 4690 || !Array.isArray(data.loss) || !Array.isArray(data.lr) ||
            data.loss.length !== 4690 || data.lr.length !== 4690 ||
            !data.loss.every(Number.isFinite) || !data.lr.every(Number.isFinite)) {
          throw new Error('Сервер вернул неполные ряды loss/lr.')
        }
        setSeries({ steps: data.steps, loss: data.loss, lr: data.lr })
      })
      .catch((e: unknown) => { if (alive) setError(e instanceof Error ? e.message : 'Не удалось загрузить ряды loss/lr.') })
      .finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [open, series, error, status.available])

  if (!status.available) {
    return <div className="l13-ddpm-alert" role="alert"><b>Учебный аналог ML Studio недоступен.</b> {status.reason || L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE}</div>
  }
  return <div className="l13-ddpm-browser">
    <p className="l13-ddpm-facts">
      <b>Учебный аналог ML Studio (не оригинальный архив МГУ):</b> DDPM обучен с нуля 10 эпох на Fashion-MNIST
      (4690 шагов, seed 42). В облегчённый комплект входят только 100 настоящих сгенерированных изображений
      (PNG 280×280) и реальные пошаговые ряды loss/lr; весов, архива и tfevents здесь нет.
      Авторский путь: <code>ddpm-fmnist_28.zip</code> → <code>ddpm-fmnist-28/</code> (№332, требует сети/подготовки и не заменяется).
    </p>
    <p className={`l13-ddpm-prep-status ${status.reserve_ready ? 'is-ready' : 'is-missing'}`} role="status">
      {status.reserve_ready
        ? <>Резерв подготовлен локально: <code>{status.reserve_dir}</code> (отдельно от авторского <code>{status.author_output_dir}</code>).</>
        : <>Для ячеек №333/335 резерв ещё не подготовлен. Нажмите «Установить» → «Подготовить резерв ML Studio»; просмотр ниже уже доступен и ничего не запускает.</>}
    </p>
    <details className="l13-ddpm-preview" onToggle={e => {
      const isOpen = (e.currentTarget as HTMLDetailsElement).open
      setOpen(isOpen)
      if (!isOpen) setError('')
    }}>
      <summary>Показать 100 сгенерированных изображений и графики loss / lr (офлайн, вручную)</summary>
      <div className="l13-ddpm-preview-body">
        <figure className="l13-ddpm-figure">
          <a href="/api/live/12/ddpm-analog/sample" target="_blank" rel="noopener noreferrer" title="Открыть PNG 280×280 в новой вкладке">
            <img className="l13-ddpm-sample" src="/api/live/12/ddpm-analog/sample" width={280} height={280}
              alt="Учебный аналог ML Studio: 100 сгенерированных DDPM изображений Fashion-MNIST, сетка 10 на 10" />
          </a>
          <figcaption>
            100 сгенерированных изображений · 10×10 · 280×280 · 10 эпох / 4690 шагов · seed 42
            <br/><span>Это вывод обученной модели, а не пример из обучающей выборки и не сохранённый вывод автора.</span>
          </figcaption>
        </figure>
        {loading && <p className="l13-ddpm-loading" role="status">Загружаем проверенные ряды loss/lr…</p>}
        {error && <div className="l13-ddpm-alert" role="alert">{error}</div>}
        {series && <>
          <div className="l13-ddpm-chart-tools">
            <span>Реальные значения из логов обучения: {series.steps} шагов.</span>
            <button type="button" className="secondary" onClick={() => setLogLoss(v => !v)}>
              Шкала loss: {logLoss ? 'логарифмическая' : 'линейная'} · переключить
            </button>
          </div>
          <Chart title="Ошибка обучения (loss, MSE шума)" yLabel={logLoss ? 'loss (log)' : 'loss'} values={series.loss}
            color="#6d4ce0" log={logLoss} formatValue={formatLoss} formatTick={v => v >= 0.1 ? v.toFixed(2) : v.toFixed(3)} />
          <Chart title="Скорость обучения (lr)" yLabel="lr" values={series.lr} color="#c26a18"
            formatValue={formatLr} formatTick={v => v.toExponential(1).replace('.', ',')} />
        </>}
      </div>
    </details>
  </div>
}

export function L13DdpmCellPanel({
  status, selected, onSelect, onOpenSetup, editedCells, templatesAvailable,
}: {
  status: L13DdpmStatus | null
  selected: L13DdpmChoice
  onSelect: (choice: L13DdpmChoice) => void
  onOpenSetup: () => void
  editedCells: number[]
  templatesAvailable: boolean
}) {
  const available = Boolean(status?.available)
  const reserveReady = Boolean(status?.reserve_ready)
  return <section className="l13-ddpm l13-ddpm-cell-panel" aria-label="Источник для №332–335">
    <div className="l13-ddpm-head">
      <b>L13 · источник для связанной группы №331–335</b>
      <span>
        Авторский путь — <code>ddpm_fmnist_28.zip</code> и папка <code>ddpm-fmnist-28</code> (№332, требует сети/подготовки).
        Учебный аналог ML Studio уже обучен локально: 10 эпох, 4690 шагов, 100 сгенерированных изображений и реальные
        графики loss/lr. Это <b>не оригинальный архив МГУ</b>; выбор ничего не запускает и не скачивает.
      </span>
    </div>
    <div className="l13-ddpm-options" role="group" aria-label="Источник L13 №332–335">
      <button type="button" className={`secondary l13-ddpm-option${selected === 'author' ? ' is-active' : ''}`}
        aria-pressed={selected === 'author'} onClick={() => onSelect('author')}>
        Авторский архив (ddpm_fmnist_28.zip)
      </button>
      <button type="button" className={`secondary l13-ddpm-option${selected === 'reserve' ? ' is-active' : ''}`}
        aria-pressed={selected === 'reserve'} disabled={!available}
        title={!available ? 'Учебный аналог ML Studio недоступен или не прошёл проверку' : undefined}
        onClick={() => onSelect('reserve')}>
        Учебный аналог ML Studio (офлайн)
      </button>
    </div>
    {selected === 'reserve' && <>
      {!available && <div className="l13-ddpm-alert" role="alert"><b>Резерв ML Studio L13 недоступен.</b> {status?.reason || L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE} Авторский код не подменяется и сеть не запускается.</div>}
      {available && !reserveReady && <p className="l13-ddpm-prep-status is-missing">
        Файлы для №333/335 ещё не подготовлены в <code>{status?.reserve_dir}</code>.{' '}
        <button type="button" className="secondary l13-ddpm-inline-setup" aria-haspopup="dialog" title="Выбрать библиотеки и материалы для установки" onClick={onOpenSetup}>Установить</button>
        <small className="live-setup-venv-compact">Библиотеки — в <code>.venv-live</code>; системный Python не меняется.</small>
      </p>}
      {available && reserveReady && <p className="l13-ddpm-prep-status is-ready" role="status">
        Резерв ML Studio L13 подготовлен локально в <code>{status?.reserve_dir}</code>; авторский <code>ddpm-fmnist-28</code> не изменяется.
      </p>}
      {selected === 'reserve' && available && templatesAvailable && status && <L13DdpmBrowser status={status}/>}
      {selected === 'reserve' && available && !templatesAvailable && <div className="l13-ddpm-alert" role="alert">
        Не удалось построить локальные адаптации №332/333/335: исходные ячейки лекции отличаются от ожидаемых. Авторский код не подменяется.
      </div>}
      {editedCells.length > 0 && <p className="l13-ddpm-edits">Ваши правки в №{editedCells.join(', №')} сохраняются при переключении и остаются в приоритете.</p>}
    </>}
  </section>
}

export function L13DdpmChoice({
  status, selected, onSelect, install, editedCells,
}: {
  status: L13DdpmStatus | null
  selected: L13DdpmChoice
  onSelect: (choice: L13DdpmChoice) => void
  install: { busy: boolean; action: string | null; message: string; error: boolean; available: boolean; start: (action: string) => void }
  editedCells: number[]
}) {
  const available = Boolean(status?.available)
  const ready = Boolean(status?.reserve_ready)
  const busy = install.busy && install.action === L13_DDPM_ACTION
  return <section className="l13-ddpm l13-ddpm-dialog-choice" aria-label="Источник L13 для №332–335">
    <div className="l13-ddpm-head">
      <b>Источник для №332–335: авторский архив или учебный аналог ML Studio</b>
      <span>
        Учебный аналог ML Studio — самостоятельная модель ML Studio (не оригинал МГУ): 10 эпох, 4690 шагов,
        100 сгенерированных изображений, реальные loss/lr. В комплект входят только PNG и ряды метрик; весов,
        архива и tfevents нет. Авторский <code>ddpm_fmnist_28.zip</code> не заменяется и требует сети/подготовки.
      </span>
    </div>
    <div className="l13-ddpm-options" role="group" aria-label="Источник L13 №332–335">
      <button type="button" className={`secondary l13-ddpm-option${selected === 'author' ? ' is-active' : ''}`}
        aria-pressed={selected === 'author'} onClick={() => onSelect('author')}>
        Авторский архив (ddpm_fmnist_28.zip)
      </button>
      <button type="button" className={`secondary l13-ddpm-option${selected === 'reserve' ? ' is-active' : ''}`}
        aria-pressed={selected === 'reserve'} disabled={!available}
        title={!available ? 'Учебный аналог ML Studio недоступен' : undefined}
        onClick={() => onSelect('reserve')}>
        Учебный аналог ML Studio (офлайн)
      </button>
    </div>
    {selected === 'reserve' && available && <>
      <div className="l13-ddpm-prep-row">
        <button type="button" className="secondary l13-ddpm-prepare" disabled={busy || !install.available}
          title={!install.available ? 'Автоматическая подготовка недоступна' : undefined}
          onClick={() => install.start(L13_DDPM_ACTION)}>
          {busy ? 'Подготовка резерва…' : 'Подготовить резерв ML Studio'}
        </button>
        <span className={ready ? 'l13-ddpm-status-ok' : 'l13-ddpm-prep-status is-missing'} role="status">
          {ready
            ? <>Готово: файлы №333/335 лежат в <code>{status?.reserve_dir}</code>; авторский <code>ddpm-fmnist-28</code> не изменяется. Повторная подготовка безопасна.</>
            : <>Файлы будут помещены в <code>{status?.reserve_dir}</code> (изолированно от авторского <code>ddpm-fmnist-28</code>). Подготовка локальная, без сети.</>}
        </span>
      </div>
      {install.error && install.message && <div className="l13-ddpm-alert" role="alert">{install.message}</div>}
    </>}
    {selected === 'reserve' && !available && <div className="l13-ddpm-alert" role="alert">
      <b>Учебный аналог ML Studio недоступен.</b> {status?.reason || L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE}
    </div>}
    {editedCells.length > 0 && <p className="l13-ddpm-edits">
      Ваши правки в №{editedCells.join(', №')} сохраняются при переключении и остаются в приоритете.
    </p>}
  </section>
}
