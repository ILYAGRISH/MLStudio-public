import { useEffect, useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import {
  Activity,
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Download,
  Layers,
  Lightbulb,
  Pause,
  Play,
  RotateCcw,
  Sigma,
  SlidersHorizontal,
  Sparkles,
  StepBack,
  StepForward,
  Workflow,
} from 'lucide-react'
import { download } from './api'
import { CellDiagram, C as DC, MODEL_COLOR } from './RecurrentDiagrams'
import {
  buildPython,
  clamp,
  coef,
  defaultParams,
  DEFAULT_PRESET,
  DEFAULT_STEP,
  fmt,
  INPUT_LIMIT,
  MAX_LEN,
  MIN_LEN,
  niceCeil,
  num,
  PARAM_LIMIT,
  paren,
  PRESETS,
  runAll,
  type CellKind,
  type GateField,
  type GruGate,
  type LstmGate,
  type PresetId,
  type RecParams,
  type RnnParams,
  type Traces,
} from './recurrentMath'
import './recurrent.css'

/* ---------- Справочные тексты ---------- */

const CELLS: { id: CellKind; short: string }[] = [
  { id: 'rnn', short: 'RNN' },
  { id: 'lstm', short: 'LSTM' },
  { id: 'gru', short: 'GRU' },
]

const CELL_META: Record<CellKind, { short: string; tagline: string; color: string; soft: string }> = {
  rnn: { short: 'RNN', tagline: 'одна память h · tanh', color: MODEL_COLOR.rnn.main, soft: MODEL_COLOR.rnn.soft },
  lstm: { short: 'LSTM', tagline: 'память c · вентили i, f, o · кандидат g', color: MODEL_COLOR.lstm.main, soft: MODEL_COLOR.lstm.soft },
  gru: { short: 'GRU', tagline: 'вентили r, z · кандидат n', color: MODEL_COLOR.gru.main, soft: MODEL_COLOR.gru.soft },
}

const IDEA: Record<CellKind, { title: string; text: string }> = {
  rnn: {
    title: 'Одна память — один tanh',
    text: 'RNN хранит прошлое только в h. Каждый шаг смешивает вход с прошлым и сжимает сумму через tanh. Отдельной долгой памяти и ворот нет, поэтому след затухает тем быстрее, чем меньше |W_hh|.',
  },
  lstm: {
    title: 'Долгая память c и три вентиля',
    text: 'Вентиль забывания f определяет, какую долю прежней памяти c сохранить. Входной вентиль i регулирует запись кандидата g, а выходной o — сколько от tanh(c) передать в h. Если f близок к 1, а i к 0, память почти не меняется.',
  },
  gru: {
    title: 'Два вентиля и одно состояние h',
    text: 'Вентиль сброса r регулирует влияние прошлого на кандидата n. Вентиль обновления z смешивает кандидата с прошлым h: z ≈ 1 — оставить прошлое, z ≈ 0 — заменить кандидатом. Отдельной памяти c нет.',
  },
}

const PARAM_TIP: Record<CellKind, string> = {
  rnn: 'W_hh — влияние прошлого на новое h: чем больше |W_hh|, тем медленнее затухает след (но tanh быстро насыщается). Смещения b_ih и b_hh сдвигают сумму до tanh.',
  lstm: 'Bias забывания — это b_ih и b_hh у ворот f (розовая карточка): чем они больше, тем ближе f к 1 и тем дольше живёт память c. W_hh у f — влияние прошлого h на забывание.',
  gru: 'Роль bias забывания играют b_ih и b_hh у ворот z: чем они больше, тем ближе z к 1 и тем сильнее удерживается прошлое h. W_hh у z — влияние прошлого на удержание.',
}

type GateMeta = { name: string; essence: string; color: string; soft: string }

const LSTM_META: Record<LstmGate, GateMeta & { act: 'σ' | 'tanh' }> = {
  i: { name: 'i — вход (input)', essence: 'что записать в память', color: DC.blue, soft: DC.blueSoft, act: 'σ' },
  f: { name: 'f — забывание (forget)', essence: 'какую долю прошлой памяти сохранить', color: DC.pink, soft: DC.pinkSoft, act: 'σ' },
  g: { name: 'g — кандидат (cell)', essence: 'новое содержимое — претендент в c', color: DC.amber, soft: DC.amberSoft, act: 'tanh' },
  o: { name: 'o — выход (output)', essence: 'что показать наружу в h', color: DC.violet, soft: DC.violetSoft, act: 'σ' },
}

const GRU_META: Record<GruGate, GateMeta> = {
  z: { name: 'z — обновление (update)', essence: 'доля прошлого h, которую оставляем', color: DC.pink, soft: DC.pinkSoft },
  r: { name: 'r — сброс (reset)', essence: 'доля прошлого, которую пускаем в кандидата', color: DC.blue, soft: DC.blueSoft },
  n: { name: 'n — кандидат (new)', essence: 'новая память-претендент', color: DC.amber, soft: DC.amberSoft },
}

const LSTM_EDIT: Record<LstmGate, { short: string; hint: string }> = {
  i: { short: 'i — вход', hint: 'что записать' },
  f: { short: 'f — забывание', hint: 'bias забывания ↓' },
  g: { short: 'g — кандидат', hint: 'что предложить' },
  o: { short: 'o — выход', hint: 'что показать' },
}

const GRU_EDIT: Record<GruGate, { short: string; hint: string }> = {
  z: { short: 'z — обновление', hint: 'bias прошлого ↓' },
  r: { short: 'r — сброс', hint: 'что пустить в n' },
  n: { short: 'n — кандидат', hint: 'tanh(a + r·b)' },
}

/* ---------- Мелкие компоненты ---------- */

function NumField({
  value,
  onChange,
  min,
  max,
  step = 0.1,
  label,
  tone,
  compact,
}: {
  value: number
  onChange: (v: number) => void
  min: number
  max: number
  step?: number
  label: string
  tone?: 'blue' | 'pink' | 'amber'
  compact?: boolean
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const shown = draft ?? num(value)
  return (
    <input
      className={`rec9-num${tone ? ` rec9-num-${tone}` : ''}${compact ? ' rec9-num-compact' : ''}`}
      type="text"
      inputMode="decimal"
      autoComplete="off"
      spellCheck={false}
      aria-label={label}
      title={label}
      value={shown}
      onFocus={() => setDraft(num(value))}
      onChange={(e) => {
        const raw = e.target.value.replace(',', '.').replace(/[^\d.+-]/g, '')
        setDraft(raw)
        const t = raw.trim()
        if (!t || t === '-' || t === '+' || t === '.' || t === '-.' || t === '+.') return
        const parsed = Number(t)
        if (Number.isFinite(parsed)) onChange(clamp(parsed, min, max))
      }}
      onBlur={() => setDraft(null)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault()
          const next = clamp(Number((value + (e.key === 'ArrowUp' ? step : -step)).toFixed(4)), min, max)
          onChange(next)
          setDraft(num(next))
        } else if (e.key === 'Enter') {
          const input = e.target as HTMLInputElement
          input.blur()
        }
      }}
    />
  )
}

function GateCard({
  letter,
  name,
  essence,
  color,
  soft,
  value,
  rows,
}: {
  letter: string
  name: string
  essence: string
  color: string
  soft: string
  value: number
  rows: ReactNode[]
}) {
  const style = { '--g': color, '--gs': soft } as CSSProperties
  return (
    <div className="rec9-gate" style={style}>
      <div className="rec9-gate-head">
        <span className="rec9-gate-letter">{letter}</span>
        <div className="rec9-gate-title">
          <b>{name}</b>
          <small>{essence}</small>
        </div>
        <span className="rec9-gate-val">{fmt(value)}</span>
      </div>
      <div className="rec9-gate-meter" aria-hidden="true">
        <i style={{ width: `${clamp(Math.abs(value), 0, 1) * 100}%` }} />
      </div>
      <div className="rec9-gate-math">
        {rows.map((row, idx) => (
          <div key={idx} className="rec9-mrow">
            {row}
          </div>
        ))}
      </div>
    </div>
  )
}

/* ---------- Редакторы весов ---------- */

function RnnEditor({ p, onChange }: { p: RnnParams; onChange: (field: GateField, v: number) => void }) {
  const style = { '--g': MODEL_COLOR.rnn.main, '--gs': MODEL_COLOR.rnn.soft } as CSSProperties
  return (
    <div className="rec9-pgroup" style={style}>
      <div className="rec9-pgroup-head">
        <span className="rec9-pgroup-dot" />
        <b>RNN</b>
        <small>W_hh — влияние прошлого</small>
      </div>
      <div className="rec9-pgrid">
        <label className="rec9-pfield" title="W_ih — вес входа x в h">
          <span>
            W<sub>ih</sub> · вход → h
          </span>
          <NumField value={p.wIh} onChange={(v) => onChange('wIh', v)} min={-PARAM_LIMIT} max={PARAM_LIMIT} label="RNN: W_ih, вес входа" />
        </label>
        <label className="rec9-pfield" title="W_hh — влияние прошлого h_пред на новое h">
          <span>
            W<sub>hh</sub> · прошлое
          </span>
          <NumField value={p.wHh} onChange={(v) => onChange('wHh', v)} min={-PARAM_LIMIT} max={PARAM_LIMIT} label="RNN: W_hh, влияние прошлого" />
        </label>
        <label className="rec9-pfield" title="b_ih — смещение входа">
          <span>
            b<sub>ih</sub> · сдвиг входа
          </span>
          <NumField value={p.bIh} onChange={(v) => onChange('bIh', v)} min={-PARAM_LIMIT} max={PARAM_LIMIT} label="RNN: b_ih, смещение входа" />
        </label>
        <label className="rec9-pfield" title="b_hh — смещение прошлого">
          <span>
            b<sub>hh</sub> · сдвиг h
          </span>
          <NumField value={p.bHh} onChange={(v) => onChange('bHh', v)} min={-PARAM_LIMIT} max={PARAM_LIMIT} label="RNN: b_hh, смещение прошлого" />
        </label>
      </div>
    </div>
  )
}

function LstmEditor({
  p,
  onChange,
}: {
  p: RecParams['lstm']
  onChange: (gate: LstmGate, field: GateField, v: number) => void
}) {
  return (
    <>
      {(['i', 'f', 'g', 'o'] as LstmGate[]).map((key) => {
        const meta = LSTM_META[key]
        const edit = LSTM_EDIT[key]
        const gp = p[key]
        const isForget = key === 'f'
        const style = { '--g': meta.color, '--gs': meta.soft } as CSSProperties
        return (
          <div key={key} className={`rec9-pgroup${isForget ? ' rec9-pgroup-key' : ''}`} style={style}>
            <div className="rec9-pgroup-head">
              <span className="rec9-pgroup-letter">{key}</span>
              <b>{edit.short}</b>
              <small>{edit.hint}</small>
            </div>
            <div className="rec9-pgrid">
              <label className="rec9-pfield" title={`LSTM, ворота ${key}: W_ih — вес входа x`}>
                <span>
                  W<sub>ih</sub> · вход
                </span>
                <NumField
                  value={gp.wIh}
                  onChange={(v) => onChange(key, 'wIh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={`LSTM, ворота ${key}: W_ih, вес входа`}
                  tone={isForget ? 'pink' : undefined}
                />
              </label>
              <label className="rec9-pfield" title={`LSTM, ворота ${key}: W_hh — влияние прошлого h`}>
                <span>
                  W<sub>hh</sub> · прошлое
                </span>
                <NumField
                  value={gp.wHh}
                  onChange={(v) => onChange(key, 'wHh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={`LSTM, ворота ${key}: W_hh, влияние прошлого`}
                  tone={isForget ? 'pink' : undefined}
                />
              </label>
              <label
                className="rec9-pfield"
                title={isForget ? 'b_ih ворот f — bias забывания: больше → дольше помнит' : `LSTM, ворота ${key}: b_ih — смещение входа`}
              >
                <span>
                  b<sub>ih</sub>
                  {isForget ? ' · забывание' : ' · сдвиг'}
                </span>
                <NumField
                  value={gp.bIh}
                  onChange={(v) => onChange(key, 'bIh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={isForget ? 'LSTM, ворота f: b_ih, bias забывания' : `LSTM, ворота ${key}: b_ih, смещение`}
                  tone={isForget ? 'pink' : undefined}
                />
              </label>
              <label
                className="rec9-pfield"
                title={isForget ? 'b_hh ворот f — bias забывания: больше → дольше помнит' : `LSTM, ворота ${key}: b_hh — смещение прошлого`}
              >
                <span>
                  b<sub>hh</sub>
                  {isForget ? ' · забывание' : ' · сдвиг'}
                </span>
                <NumField
                  value={gp.bHh}
                  onChange={(v) => onChange(key, 'bHh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={isForget ? 'LSTM, ворота f: b_hh, bias забывания' : `LSTM, ворота ${key}: b_hh, смещение`}
                  tone={isForget ? 'pink' : undefined}
                />
              </label>
            </div>
          </div>
        )
      })}
    </>
  )
}

function GruEditor({
  p,
  onChange,
}: {
  p: RecParams['gru']
  onChange: (gate: GruGate, field: GateField, v: number) => void
}) {
  return (
    <>
      {(['z', 'r', 'n'] as GruGate[]).map((key) => {
        const meta = GRU_META[key]
        const edit = GRU_EDIT[key]
        const gp = p[key]
        const isKeep = key === 'z'
        const style = { '--g': meta.color, '--gs': meta.soft } as CSSProperties
        return (
          <div key={key} className={`rec9-pgroup${isKeep ? ' rec9-pgroup-key' : ''}`} style={style}>
            <div className="rec9-pgroup-head">
              <span className="rec9-pgroup-letter">{key}</span>
              <b>{edit.short}</b>
              <small>{edit.hint}</small>
            </div>
            <div className="rec9-pgrid">
              <label className="rec9-pfield" title={`GRU, ворота ${key}: W_ih — вес входа x`}>
                <span>
                  W<sub>ih</sub> · вход
                </span>
                <NumField
                  value={gp.wIh}
                  onChange={(v) => onChange(key, 'wIh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={`GRU, ворота ${key}: W_ih, вес входа`}
                  tone={key === 'n' ? 'amber' : isKeep ? 'pink' : undefined}
                />
              </label>
              <label
                className="rec9-pfield"
                title={key === 'n' ? 'GRU, кандидат n: W_hh — вес прошлого h внутри b = W_hh·h + b_hh' : `GRU, ворота ${key}: W_hh — влияние прошлого h`}
              >
                <span>
                  W<sub>hh</sub> · прошлое
                </span>
                <NumField
                  value={gp.wHh}
                  onChange={(v) => onChange(key, 'wHh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={key === 'n' ? 'GRU, кандидат n: W_hh, вес прошлого' : `GRU, ворота ${key}: W_hh, влияние прошлого`}
                  tone={key === 'n' ? 'amber' : isKeep ? 'pink' : undefined}
                />
              </label>
              <label
                className="rec9-pfield"
                title={isKeep ? 'b_ih ворот z — bias прошлого: больше → сильнее удерживает h' : `GRU, ворота ${key}: b_ih — смещение`}
              >
                <span>
                  b<sub>ih</sub>
                  {isKeep ? ' · удержание' : key === 'n' ? ' · a' : ' · сдвиг'}
                </span>
                <NumField
                  value={gp.bIh}
                  onChange={(v) => onChange(key, 'bIh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={isKeep ? 'GRU, ворота z: b_ih, bias удержания прошлого' : `GRU, ворота ${key}: b_ih, смещение`}
                  tone={key === 'n' ? 'amber' : isKeep ? 'pink' : undefined}
                />
              </label>
              <label
                className="rec9-pfield"
                title={isKeep ? 'b_hh ворот z — bias прошлого: больше → сильнее удерживает h' : `GRU, ворота ${key}: b_hh — смещение прошлого`}
              >
                <span>
                  b<sub>hh</sub>
                  {isKeep ? ' · удержание' : key === 'n' ? ' · b' : ' · сдвиг'}
                </span>
                <NumField
                  value={gp.bHh}
                  onChange={(v) => onChange(key, 'bHh', v)}
                  min={-PARAM_LIMIT}
                  max={PARAM_LIMIT}
                  label={isKeep ? 'GRU, ворота z: b_hh, bias удержания прошлого' : `GRU, ворота ${key}: b_hh, смещение прошлого`}
                  tone={key === 'n' ? 'amber' : isKeep ? 'pink' : undefined}
                />
              </label>
            </div>
          </div>
        )
      })}
    </>
  )
}

/* ---------- График входа и памяти ---------- */

function MemoryChart({
  seq,
  traces,
  step,
  onPick,
}: {
  seq: number[]
  traces: Traces
  step: number
  onPick: (i: number) => void
}) {
  const n = seq.length
  const W = 720
  const H = 300
  const left = 48
  const right = 706
  const top = 18
  const bottom = 244
  const plotW = right - left
  const plotH = bottom - top
  const bw = plotW / n
  const xAt = (i: number) => left + (i + 0.5) * bw

  let maxAbs = 0
  for (const v of seq) maxAbs = Math.max(maxAbs, Math.abs(v))
  for (const s of traces.rnn) maxAbs = Math.max(maxAbs, Math.abs(s.h))
  for (const s of traces.lstm) maxAbs = Math.max(maxAbs, Math.abs(s.h), Math.abs(s.c))
  for (const s of traces.gru) maxAbs = Math.max(maxAbs, Math.abs(s.h))
  const R = niceCeil(maxAbs)
  const y = (v: number) => top + ((R - clamp(v, -R, R)) / (2 * R)) * plotH
  const y0 = y(0)
  const ticks = R === 1 ? [-1, -0.5, 0, 0.5, 1] : [-R, -R / 2, 0, R / 2, R]
  const barW = Math.min(22, bw * 0.34)

  const series = [
    { key: 'lstm-c', color: DC.teal, points: traces.lstm.map((s) => s.c), dash: '6 5' },
    { key: 'rnn', color: MODEL_COLOR.rnn.main, points: traces.rnn.map((s) => s.h), dash: undefined },
    { key: 'lstm', color: MODEL_COLOR.lstm.main, points: traces.lstm.map((s) => s.h), dash: undefined },
    { key: 'gru', color: MODEL_COLOR.gru.main, points: traces.gru.map((s) => s.h), dash: undefined },
  ]

  return (
    <svg className="rec9-chart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="График входа и скрытых состояний RNN, LSTM и GRU по шагам">
      {/* Подсветка выбранного шага */}
      <rect
        x={left + step * bw + 2}
        y={8}
        width={bw - 4}
        height={278}
        rx={10}
        fill="#6847ee"
        fillOpacity={0.075}
        stroke="#c9bdf8"
        strokeWidth={1.2}
      />
      <rect x={left} y={top} width={plotW} height={plotH} rx={8} fill="#fbfbfe" />

      {/* Сетка и ось Y */}
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={left}
            x2={right}
            y1={y(t)}
            y2={y(t)}
            stroke={t === 0 ? '#c2c9dd' : '#eceef6'}
            strokeWidth={t === 0 ? 1.6 : 1}
          />
          <text x={left - 8} y={y(t) + 4} textAnchor="end" className="rec9-chart-tick" fill="#676f85">
            {num(t, 2)}
          </text>
        </g>
      ))}

      {/* Столбцы входа x_t */}
      {seq.map((v, i) => {
        const cx = xAt(i)
        const yv = y(v)
        const h = Math.abs(yv - y0)
        const topY = Math.min(yv, y0)
        if (h < 0.8) {
          return <rect key={i} x={cx - barW / 2} y={y0 - 1.2} width={barW} height={2.4} rx={1.2} fill="#cfd8ef" />
        }
        return (
          <rect
            key={i}
            x={cx - barW / 2}
            y={topY}
            width={barW}
            height={h}
            rx={4}
            fill={i === step ? '#6847ee' : '#b3c7f4'}
            fillOpacity={i === step ? 0.9 : 0.85}
          />
        )
      })}

      {/* Линии h и c */}
      {series.map((sr) => (
        <polyline
          key={`line-${sr.key}`}
          points={sr.points.map((v, i) => `${xAt(i)},${y(v)}`).join(' ')}
          fill="none"
          stroke={sr.color}
          strokeWidth={sr.dash ? 2.4 : 2.9}
          strokeDasharray={sr.dash}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
      ))}

      {/* Точки на шагах */}
      {series.map((sr) =>
        sr.points.map((v, i) => {
          const selected = i === step
          return (
            <circle
              key={`dot-${sr.key}-${i}`}
              cx={xAt(i)}
              cy={y(v)}
              r={selected ? 6.4 : 3.2}
              fill={selected ? sr.color : '#ffffff'}
              stroke={selected ? '#ffffff' : sr.color}
              strokeWidth={selected ? 2.6 : 2.1}
            />
          )
        }),
      )}

      {/* Подписи шагов и входов */}
      {seq.map((v, i) => (
        <g key={`lab-${i}`}>
          <text
            x={xAt(i)}
            y={bottom + 20}
            textAnchor="middle"
            className={`rec9-chart-step${i === step ? ' rec9-chart-step-on' : ''}`}
          >
            {i + 1}
          </text>
          <text x={xAt(i)} y={bottom + 37} textAnchor="middle" className="rec9-chart-x" fill={i === step ? DC.blueInk : '#8a91a6'}>
            {num(v, 2)}
          </text>
        </g>
      ))}

      {/* Кликабельные столбцы шагов */}
      {seq.map((_, i) => (
        <rect
          key={`hit-${i}`}
          x={left + i * bw}
          y={top}
          width={bw}
          height={plotH + 44}
          fill="transparent"
          style={{ cursor: 'pointer' }}
          onClick={() => onPick(i)}
        >
          <title>
            {`Шаг ${i + 1}: x = ${fmt(seq[i])}, RNN h = ${fmt(traces.rnn[i].h)}, LSTM h = ${fmt(traces.lstm[i].h)} (c = ${fmt(
              traces.lstm[i].c,
            )}), GRU h = ${fmt(traces.gru[i].h)}`}
          </title>
        </rect>
      ))}
    </svg>
  )
}

/* ---------- Главная страница ---------- */

export default function Recurrent() {
  const [seq, setSeq] = useState<number[]>(() => [...PRESETS[0].values])
  const [preset, setPreset] = useState<PresetId | 'custom'>(DEFAULT_PRESET)
  const [params, setParams] = useState<RecParams>(defaultParams)
  const [cell, setCell] = useState<CellKind>('lstm')
  const [step, setStep] = useState(DEFAULT_STEP)
  const [playing, setPlaying] = useState(false)

  const n = seq.length
  const traces = useMemo(() => runAll(seq, params), [seq, params])
  const safeStep = clamp(step, 0, n - 1)
  const pyCode = useMemo(() => buildPython(seq, params, safeStep), [seq, params, safeStep])

  useEffect(() => {
    if (!playing) return
    if (step >= seq.length - 1) {
      setPlaying(false)
      return
    }
    const id = window.setTimeout(() => {
      setStep((s) => Math.min(seq.length - 1, s + 1))
    }, 850)
    return () => window.clearTimeout(id)
  }, [playing, step, seq.length])

  const applySeq = (next: number[]) => {
    setSeq(next)
    const match = PRESETS.find((p) => p.values.length === next.length && p.values.every((v, i) => Math.abs(v - next[i]) < 1e-9))
    setPreset(match ? match.id : 'custom')
    setPlaying(false)
    setStep((s) => clamp(s, 0, next.length - 1))
  }
  const setSeqAt = (i: number, v: number) => applySeq(seq.map((x, idx) => (idx === i ? v : x)))
  const addStep = (delta: number) => {
    if (delta > 0) {
      if (seq.length < MAX_LEN) applySeq([...seq, 0])
    } else if (seq.length > MIN_LEN) {
      applySeq(seq.slice(0, -1))
    }
  }
  const choosePreset = (id: PresetId) => {
    const p = PRESETS.find((item) => item.id === id)
    if (p) applySeq([...p.values])
  }

  const setRnn = (field: GateField, v: number) => setParams((p) => ({ ...p, rnn: { ...p.rnn, [field]: v } }))
  const setLstm = (gate: LstmGate, field: GateField, v: number) =>
    setParams((p) => ({ ...p, lstm: { ...p.lstm, [gate]: { ...p.lstm[gate], [field]: v } } }))
  const setGru = (gate: GruGate, field: GateField, v: number) =>
    setParams((p) => ({ ...p, gru: { ...p.gru, [gate]: { ...p.gru[gate], [field]: v } } }))

  const resetAll = () => {
    setSeq([...PRESETS[0].values])
    setPreset(DEFAULT_PRESET)
    setParams(defaultParams())
    setCell('lstm')
    setStep(DEFAULT_STEP)
    setPlaying(false)
  }
  const resetPlay = () => {
    setPlaying(false)
    setStep(0)
  }
  const stepBy = (delta: number) => {
    setPlaying(false)
    setStep((s) => clamp(s + delta, 0, n - 1))
  }
  const togglePlay = () => {
    if (playing) {
      setPlaying(false)
      return
    }
    if (step >= n - 1) setStep(0)
    setPlaying(true)
  }
  const pickStep = (i: number) => {
    setPlaying(false)
    setStep(clamp(i, 0, n - 1))
  }

  /* Данные выбранного шага */
  const sR = traces.rnn[safeStep]
  const sL = traces.lstm[safeStep]
  const sG = traces.gru[safeStep]
  const curX = cell === 'rnn' ? sR.x : cell === 'lstm' ? sL.x : sG.x
  const curHPrev = cell === 'rnn' ? sR.hPrev : cell === 'lstm' ? sL.hPrev : sG.hPrev

  /* Итог для баннера и карточек */
  const lastR = traces.rnn[n - 1]
  const lastL = traces.lstm[n - 1]
  const lastG = traces.gru[n - 1]
  const presetName = preset === 'custom' ? 'Своя последовательность' : PRESETS.find((p) => p.id === preset)?.name ?? ''
  // Смещения могут дать ненулевое h даже без импульса. Измеряем вклад первого ненулевого входа.
  const insightText = useMemo(() => {
    const first = seq.findIndex((x) => x !== 0)
    if (first < 0) return 'Все входы равны нулю. Меняйте смещения и наблюдайте, как они влияют на итоговое состояние h.'
    const without = runAll(seq.map((x, i) => i === first ? 0 : x), params)
    const changes = CELLS.map(({ id, short }) =>
      `${short} — ${fmt(Math.abs(traces[id][n - 1].h - without[id][n - 1].h))}`,
    )
    return `Если обнулить вход на шаге ${first + 1}, насколько изменится итоговое h? Разница по модулю: ${changes.join('; ')}.`
  }, [seq, params, traces, n])

  /* Текстовое объяснение шага */
  let story = ''
  if (cell === 'rnn') {
    story = `Вход x = ${fmt(sR.x)} после умножения на вес и добавления смещения даёт ${fmt(sR.inPart)}. ` +
      `Аналогичный вклад прошлого h = ${fmt(sR.hPrev)} равен ${fmt(sR.recPart)}. ` +
      `Применяем tanh к сумме ${fmt(sR.pre)} и получаем h = ${fmt(sR.h)}.`
  } else if (cell === 'lstm') {
    story = `f = ${fmt(sL.f.value)} оставляет ${Math.round(sL.f.value * 100)}% прошлой памяти c = ${fmt(sL.cPrev)}; i = ${fmt(
      sL.i.value,
    )} записывает кандидата g = ${fmt(sL.g.value)} с весом ${Math.round(sL.i.value * 100)}% → c = ${fmt(sL.fg)} + ${fmt(
      sL.ig,
    )} = ${fmt(sL.c)}. Выход o = ${fmt(sL.o.value)} показывает ${Math.round(sL.o.value * 100)}% от tanh(c) = ${fmt(sL.tanhC)} → h = ${fmt(sL.h)}.`
  } else {
    story = `z = ${fmt(sG.z.value)} оставляет ${Math.round(sG.z.value * 100)}% прошлого h = ${fmt(sG.hPrev)} напрямую (${fmt(
      sG.hKeep,
    )}), а (1 − z) = ${fmt(1 - sG.z.value)} добавляет ${fmt(sG.nKeep)} от кандидата n = ${fmt(sG.n.value)}. Сброс r = ${fmt(
      sG.r.value,
    )} пропустил ${Math.round(sG.r.value * 100)}% прошлого в кандидата: r·(W_hn·h + b_hn) = ${fmt(sG.n.recPart)}.`
  }

  const sliderPct = n > 1 ? (safeStep / (n - 1)) * 100 : 0

  return (
    <div className="rec9">
      <div className="rec9-head">
        <div>
          <h1>
            Память RNN, LSTM и GRU <span className="badge">L09 · Рекуррентные сети</span>
          </h1>
          <p className="rec9-lead">
            Меняйте входы и веса, проследите расчёт по шагам и сравните, как долго каждая сеть помнит первый импульс.
          </p>
          <div className="rec9-terms">
            <span>Термины:</span>
            <a href="#course/glossary/rnn">RNN</a>
            <a href="#course/glossary/lstm">LSTM</a>
            <a href="#course/glossary/gru">GRU</a>
          </div>
        </div>
        <div className="rec9-links">
          <a className="secondary" href="#lab/l09/forecast">
            <Activity size={16} />
            Прогноз пассажиропотока
          </a>
          <a className="secondary" href="#lab/l09/text">
            <Workflow size={16} />
            Генерация текста
          </a>
          <a className="secondary" href="#course/8/2">
            <BookOpen size={16} />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l09">
            <CircleCheck size={16} />
            Упражнения
          </a>
        </div>
      </div>

      {/* Мгновенный результат */}
      <section className="rec9-insight" aria-label="Главный результат">
        <div className="rec9-insight-lead">
          <span className="rec9-kicker">
            <Sparkles size={14} aria-hidden="true" />
            {presetName} · итог к шагу {n}
          </span>
          <p>{insightText}</p>
        </div>
        <div className="rec9-ins-cards">
          <button
            type="button"
            className="rec9-ins-card rec9-ins-rnn"
            aria-pressed={cell === 'rnn'}
            onClick={() => setCell('rnn')}
            title="Показать схему RNN"
          >
            <span className="rec9-ins-name">RNN</span>
            <b>{fmt(lastR.h)}</b>
            <small>одна память h</small>
          </button>
          <button
            type="button"
            className="rec9-ins-card rec9-ins-lstm"
            aria-pressed={cell === 'lstm'}
            onClick={() => setCell('lstm')}
            title="Показать схему LSTM"
          >
            <span className="rec9-ins-name">LSTM</span>
            <b>{fmt(lastL.h)}</b>
            <small>память c = {fmt(lastL.c)}</small>
          </button>
          <button
            type="button"
            className="rec9-ins-card rec9-ins-gru"
            aria-pressed={cell === 'gru'}
            onClick={() => setCell('gru')}
            title="Показать схему GRU"
          >
            <span className="rec9-ins-name">GRU</span>
            <b>{fmt(lastG.h)}</b>
            <small>вентили r, z</small>
          </button>
        </div>
      </section>

      <div className="rec9-grid">
        {/* Настройки */}
        <section className="panel rec9-card rec9-side" aria-label="Настройки ячейки и последовательности">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Настройки</h2>
            <button
              type="button"
              className="icon"
              title="Сбросить веса и последовательность"
              aria-label="Сбросить веса и последовательность"
              onClick={resetAll}
            >
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="rec9-sidebody">
            <section className="rec9-field">
              <span className="rec9-label">Ячейка</span>
              <div className="rec9-seg" role="group" aria-label="Тип ячейки">
                {CELLS.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    className={`rec9-seg-${c.id}`}
                    aria-pressed={cell === c.id}
                    onClick={() => setCell(c.id)}
                  >
                    {c.short}
                  </button>
                ))}
              </div>
              <small className="rec9-note">{CELL_META[cell].tagline}</small>
            </section>

            <section className="rec9-field">
              <div className="rec9-field-head">
                <span className="rec9-label">Последовательность</span>
                <span className="rec9-len">Шагов: {n}</span>
              </div>
              <div className="rec9-chips" role="group" aria-label="Пресеты последовательности">
                {PRESETS.map((p) => (
                  <button key={p.id} type="button" aria-pressed={preset === p.id} onClick={() => choosePreset(p.id)}>
                    {p.name}
                  </button>
                ))}
              </div>
              <small className="rec9-note">
                {preset === 'custom' ? 'Своя последовательность: меняйте x на любом шаге.' : PRESETS.find((p) => p.id === preset)?.hint}
              </small>
              <div className="rec9-seq">
                {seq.map((v, i) => (
                  <label key={i} className={`rec9-seqcell${i === safeStep ? ' rec9-seqcell-sel' : ''}`}>
                    <span>шаг {i + 1}</span>
                    <NumField
                      value={v}
                      onChange={(x) => setSeqAt(i, x)}
                      min={-INPUT_LIMIT}
                      max={INPUT_LIMIT}
                      step={0.25}
                      label={`Вход x на шаге ${i + 1}`}
                      tone="blue"
                      compact
                    />
                  </label>
                ))}
              </div>
              <div className="rec9-seq-actions">
                <button type="button" className="rec9-mini" onClick={() => addStep(-1)} disabled={n <= MIN_LEN}>
                  − шаг
                </button>
                <button type="button" className="rec9-mini" onClick={() => addStep(1)} disabled={n >= MAX_LEN}>
                  + шаг
                </button>
                <small className="rec9-note">
                  x ∈ [−{INPUT_LIMIT}; {INPUT_LIMIT}]
                </small>
              </div>
            </section>

            <section className="rec9-field">
              <div className="rec9-field-head">
                <span className="rec9-label">Веса и смещения · {CELL_META[cell].short}</span>
                <span className="rec9-len">∈ [−{PARAM_LIMIT}; {PARAM_LIMIT}]</span>
              </div>
              {cell === 'rnn' && <RnnEditor p={params.rnn} onChange={setRnn} />}
              {cell === 'lstm' && <LstmEditor p={params.lstm} onChange={setLstm} />}
              {cell === 'gru' && <GruEditor p={params.gru} onChange={setGru} />}
              <div className={`rec9-tip rec9-tip-${cell}`}>
                <Lightbulb size={14} aria-hidden="true" />
                <span>{PARAM_TIP[cell]}</span>
              </div>
            </section>
          </div>
        </section>

        {/* Схема ячейки */}
        <section className="panel rec9-card rec9-stage" aria-label="Схема ячейки">
          <div className="panel-head rec9-stage-head">
            <Layers size={19} />
            <h2>Схема ячейки</h2>
            <div className="rec9-tabs" role="tablist" aria-label="Тип ячейки">
              {CELLS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  role="tab"
                  aria-selected={cell === c.id}
                  className={`rec9-tab rec9-tab-${c.id}${cell === c.id ? ' rec9-tab-on' : ''}`}
                  onClick={() => setCell(c.id)}
                >
                  {c.short}
                </button>
              ))}
            </div>
            <span className="rec9-pill">
              шаг {safeStep + 1} из {n} · {CELL_META[cell].short}
            </span>
          </div>
          <div className={`rec9-stagebody rec9-cell-${cell}`}>
            <div className="rec9-svgwrap">
              <CellDiagram cell={cell} traces={traces} step={safeStep} />
            </div>

            <div className="rec9-play">
              <div className="rec9-play-btns">
                <button type="button" className="rec9-btn" onClick={() => stepBy(-1)} disabled={safeStep === 0}>
                  <StepBack aria-hidden="true" />
                  Назад
                </button>
                <button type="button" className="rec9-btn rec9-btn-accent" onClick={() => stepBy(1)} disabled={safeStep >= n - 1}>
                  Вперёд
                  <StepForward aria-hidden="true" />
                </button>
                <button type="button" className={`rec9-btn${playing ? ' rec9-btn-live' : ''}`} onClick={togglePlay}>
                  {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
                  {playing ? 'Пауза' : 'Проиграть'}
                </button>
                <button type="button" className="rec9-btn" onClick={resetPlay} title="Сброс к шагу 1">
                  <RotateCcw aria-hidden="true" />
                  Сброс
                </button>
              </div>
              <div className="rec9-slider-row">
                <span>Шаг</span>
                <input
                  className="rec9-slider"
                  type="range"
                  min={0}
                  max={n - 1}
                  step={1}
                  value={safeStep}
                  aria-label="Выбранный шаг"
                  style={{ '--p': `${sliderPct}%` } as CSSProperties}
                  onChange={(e) => pickStep(Number(e.target.value))}
                />
                <b>
                  {safeStep + 1} / {n}
                </b>
              </div>
            </div>

            <div className="rec9-idea">
              <div className="rec9-idea-title">
                <Lightbulb size={15} aria-hidden="true" />
                {IDEA[cell].title}
              </div>
              <p>{IDEA[cell].text}</p>
            </div>
          </div>
        </section>

        {/* График */}
        <section className="panel rec9-card rec9-chartcard" aria-label="График входа и памяти по шагам">
          <div className="panel-head">
            <Activity size={19} />
            <h2>Вход и память по шагам</h2>
            <span className="rec9-pill">
              шаг {safeStep + 1} из {n}
            </span>
          </div>
          <div className="rec9-chartbody">
            <div className="rec9-readouts">
              <div className="rec9-readout rec9-ro-input">
                <span className="rec9-ro-label">Вход x · шаг {safeStep + 1}</span>
                <b>{fmt(curX)}</b>
                <small>столбцы на графике</small>
              </div>
              <button
                type="button"
                className="rec9-readout rec9-ro rec9-ro-rnn"
                aria-pressed={cell === 'rnn'}
                onClick={() => setCell('rnn')}
                title="Показать схему RNN"
              >
                <span className="rec9-ro-label">
                  <i />
                  RNN h
                </span>
                <b>{fmt(sR.h)}</b>
                <small>одна память h</small>
              </button>
              <button
                type="button"
                className="rec9-readout rec9-ro rec9-ro-lstm"
                aria-pressed={cell === 'lstm'}
                onClick={() => setCell('lstm')}
                title="Показать схему LSTM"
              >
                <span className="rec9-ro-label">
                  <i />
                  LSTM h
                </span>
                <b>{fmt(sL.h)}</b>
                <small>c = {fmt(sL.c)}</small>
              </button>
              <button
                type="button"
                className="rec9-readout rec9-ro rec9-ro-gru"
                aria-pressed={cell === 'gru'}
                onClick={() => setCell('gru')}
                title="Показать схему GRU"
              >
                <span className="rec9-ro-label">
                  <i />
                  GRU h
                </span>
                <b>{fmt(sG.h)}</b>
                <small>вентили r, z</small>
              </button>
            </div>

            <div className="rec9-legend">
              <span>
                <i className="rec9-leg-bar" />
                вход x
              </span>
              <span>
                <i style={{ background: MODEL_COLOR.rnn.main }} />
                RNN h
              </span>
              <span>
                <i style={{ background: MODEL_COLOR.lstm.main }} />
                LSTM h
              </span>
              <span>
                <i className="rec9-leg-dash" />
                LSTM c (долгая память)
              </span>
              <span>
                <i style={{ background: MODEL_COLOR.gru.main }} />
                GRU h
              </span>
            </div>

            <div className="rec9-chartwrap">
              <MemoryChart seq={seq} traces={traces} step={safeStep} onPick={pickStep} />
            </div>
            <p className="rec9-note rec9-chart-note">
              Столбцы — вход xₜ, сплошные линии — скрытое состояние hₜ, пунктир — память cₜ у LSTM. Кликните по столбцу шага на графике, чтобы выбрать шаг; под числами шагов подписаны значения входа.
            </p>
          </div>
        </section>

        {/* Расчёт */}
        <section className="panel rec9-card rec9-calc" aria-label="Подробный расчёт по шагам">
          <div className="panel-head">
            <Sigma size={19} />
            <h2>Расчёт по шагам</h2>
            <span className="rec9-pill">
              шаг {safeStep + 1} из {n} · {CELL_META[cell].short}
            </span>
          </div>
          <div className="rec9-calcbody">
            <div className="rec9-known">
              <div className="rec9-known-item rec9-kn-blue">
                <span>
                  x<sub>t</sub> · вход
                </span>
                <b>{fmt(curX)}</b>
              </div>
              <div className="rec9-known-item rec9-kn-orange">
                <span>
                  h<sub>t−1</sub> · прошлое
                </span>
                <b>{fmt(curHPrev)}</b>
              </div>
              {cell === 'lstm' && (
                <div className="rec9-known-item rec9-kn-teal">
                  <span>
                    c<sub>t−1</sub> · память
                  </span>
                  <b>{fmt(sL.cPrev)}</b>
                </div>
              )}
              <div className="rec9-known-formula">
                <span>
                  {cell === 'rnn' && (
                    <>
                      Формула PyTorch: h<sub>t</sub> = tanh(W<sub>ih</sub>·x<sub>t</sub> + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>hh</sub>)
                    </>
                  )}
                  {cell === 'lstm' && (
                    <>
                      Формулы PyTorch: i, f, o = σ(W<sub>ih</sub>·x + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>hh</sub>), g = tanh(…);
                      c<sub>t</sub> = f·c<sub>t−1</sub> + i·g; h<sub>t</sub> = o·tanh(c<sub>t</sub>)
                    </>
                  )}
                  {cell === 'gru' && (
                    <>
                      Формулы PyTorch: r, z = σ(W<sub>ih</sub>·x + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>t−1</sub> + b<sub>hh</sub>); n = tanh(W<sub>in</sub>·x + b<sub>in</sub> +
                      r·(W<sub>hn</sub>·h<sub>t−1</sub> + b<sub>hn</sub>)); h<sub>t</sub> = (1 − z)·n + z·h<sub>t−1</sub>
                    </>
                  )}
                </span>
              </div>
            </div>

            {cell === 'rnn' && (
              <>
                <div className="rec9-gates">
                  <GateCard
                    letter="h"
                    name="h — скрытое состояние"
                    essence="единственная память RNN"
                    color={MODEL_COLOR.rnn.main}
                    soft={MODEL_COLOR.rnn.soft}
                    value={sR.h}
                    rows={[
                      <>
                        s = W<sub>ih</sub>·x + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>пред</sub> + b<sub>hh</sub> = {coef(params.rnn.wIh)}·{paren(sR.x)} +{' '}
                        {paren(params.rnn.bIh)} + {coef(params.rnn.wHh)}·{paren(sR.hPrev)} + {paren(params.rnn.bHh)} = {fmt(sR.pre)}
                      </>,
                      <>
                        h<sub>t</sub> = tanh(s) = tanh({fmt(sR.pre)}) = {fmt(sR.h)}
                      </>,
                    ]}
                  />
                </div>
                <div className="rec9-update">
                  <div className="rec9-update-title">
                    <Sparkles size={14} aria-hidden="true" />
                    Выход шага
                  </div>
                  <div className="rec9-uprow">
                    <div className="rec9-mrow">
                      h<sub>t</sub> = tanh(s) = tanh({fmt(sR.pre)}) = {fmt(sR.h)}
                    </div>
                    <span className="rec9-res rec9-res-rnn">
                      h<sub>t</sub> = {fmt(sR.h)}
                    </span>
                  </div>
                </div>
              </>
            )}

            {cell === 'lstm' && (
              <>
                <div className="rec9-gates">
                  {(['i', 'f', 'g', 'o'] as LstmGate[]).map((key) => {
                    const meta = LSTM_META[key]
                    const gp = params.lstm[key]
                    const gc = sL[key]
                    return (
                      <GateCard
                        key={key}
                        letter={key}
                        name={meta.name}
                        essence={meta.essence}
                        color={meta.color}
                        soft={meta.soft}
                        value={gc.value}
                        rows={[
                          <>
                            s<sub>{key}</sub> = W<sub>ih</sub>·x + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>пред</sub> + b<sub>hh</sub> = {coef(gp.wIh)}·
                            {paren(sL.x)} + {paren(gp.bIh)} + {coef(gp.wHh)}·{paren(sL.hPrev)} + {paren(gp.bHh)} = {fmt(gc.pre)}
                          </>,
                          <>
                            {key} = {meta.act}(s<sub>{key}</sub>) = {meta.act}({fmt(gc.pre)}) = {fmt(gc.value)}
                          </>,
                        ]}
                      />
                    )
                  })}
                </div>
                <div className="rec9-update">
                  <div className="rec9-update-title">
                    <Sparkles size={14} aria-hidden="true" />
                    Новая память и выход
                  </div>
                  <div className="rec9-uprow">
                    <div className="rec9-mrow">
                      c<sub>t</sub> = f<sub>t</sub>·c<sub>пред</sub> + i<sub>t</sub>·g<sub>t</sub> = {fmt(sL.f.value)}·{paren(sL.cPrev)} + {fmt(sL.i.value)}·
                      {paren(sL.g.value)} = {fmt(sL.fg)} + {paren(sL.ig)} = {fmt(sL.c)}
                    </div>
                    <span className="rec9-res rec9-res-teal">
                      c<sub>t</sub> = {fmt(sL.c)}
                    </span>
                  </div>
                  <div className="rec9-uprow">
                    <div className="rec9-mrow">
                      h<sub>t</sub> = o<sub>t</sub>·tanh(c<sub>t</sub>) = {fmt(sL.o.value)}·tanh({fmt(sL.c)}) = {fmt(sL.o.value)}·{paren(sL.tanhC)} = {fmt(sL.h)}
                    </div>
                    <span className="rec9-res rec9-res-lstm">
                      h<sub>t</sub> = {fmt(sL.h)}
                    </span>
                  </div>
                </div>
              </>
            )}

            {cell === 'gru' && (
              <>
                <div className="rec9-gates">
                  {(['z', 'r'] as const).map((key) => {
                    const meta = GRU_META[key]
                    const gp = params.gru[key]
                    const gc = sG[key]
                    return (
                      <GateCard
                        key={key}
                        letter={key}
                        name={meta.name}
                        essence={meta.essence}
                        color={meta.color}
                        soft={meta.soft}
                        value={gc.value}
                        rows={[
                          <>
                            s<sub>{key}</sub> = W<sub>ih</sub>·x + b<sub>ih</sub> + W<sub>hh</sub>·h<sub>пред</sub> + b<sub>hh</sub> = {coef(gp.wIh)}·
                            {paren(sG.x)} + {paren(gp.bIh)} + {coef(gp.wHh)}·{paren(sG.hPrev)} + {paren(gp.bHh)} = {fmt(gc.pre)}
                          </>,
                          <>
                            {key} = σ(s<sub>{key}</sub>) = σ({fmt(gc.pre)}) = {fmt(gc.value)}
                          </>,
                        ]}
                      />
                    )
                  })}
                  <GateCard
                    letter="n"
                    name={GRU_META.n.name}
                    essence={GRU_META.n.essence}
                    color={GRU_META.n.color}
                    soft={GRU_META.n.soft}
                    value={sG.n.value}
                    rows={[
                      <>
                        a = W<sub>in</sub>·x + b<sub>in</sub> = {coef(params.gru.n.wIh)}·{paren(sG.x)} + {paren(params.gru.n.bIh)} = {fmt(sG.n.inPart)}
                      </>,
                      <>
                        b = W<sub>hn</sub>·h<sub>пред</sub> + b<sub>hn</sub> = {coef(params.gru.n.wHh)}·{paren(sG.hPrev)} + {paren(params.gru.n.bHh)} ={' '}
                        {fmt(sG.n.hiddenPart)}
                      </>,
                      <>
                        s<sub>n</sub> = a + r·b = {fmt(sG.n.inPart)} + {fmt(sG.r.value)}·{paren(sG.n.hiddenPart)} = {fmt(sG.n.pre)}
                      </>,
                      <>
                        n = tanh(s<sub>n</sub>) = tanh({fmt(sG.n.pre)}) = {fmt(sG.n.value)}
                      </>,
                    ]}
                  />
                </div>
                <div className="rec9-update">
                  <div className="rec9-update-title">
                    <Sparkles size={14} aria-hidden="true" />
                    Новая память и выход
                  </div>
                  <div className="rec9-uprow">
                    <div className="rec9-mrow">
                      h<sub>t</sub> = (1 − z<sub>t</sub>)·n<sub>t</sub> + z<sub>t</sub>·h<sub>пред</sub> = (1 − {fmt(sG.z.value)})·{paren(sG.n.value)} +{' '}
                      {fmt(sG.z.value)}·{paren(sG.hPrev)} = {fmt(sG.nKeep)} + {paren(sG.hKeep)} = {fmt(sG.h)}
                    </div>
                    <span className="rec9-res rec9-res-gru">
                      h<sub>t</sub> = {fmt(sG.h)}
                    </span>
                  </div>
                </div>
              </>
            )}

            <p className="rec9-story">
              <Lightbulb size={15} aria-hidden="true" />
              <span>{story}</span>
            </p>
          </div>
        </section>

        {/* Python */}
        <details className="panel rec9-card rec9-code">
          <summary className="rec9-code-summary">
            <span className="rec9-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · torch.nn для текущих настроек
            </span>
            <button
              type="button"
              className="rec9-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L09-recurrent.py')
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="rec9-code-chevron" aria-hidden="true" />
          </summary>
          <div className="rec9-code-body">
            <p className="rec9-note">
              Скрипт создаёт настоящие <code>torch.nn.RNN</code>, <code>torch.nn.LSTM</code> и <code>torch.nn.GRU</code>, заполняет веса текущими значениями и
              печатает ту же таблицу и подстановку, что на странице. Запуск из папки ML Studio:{' '}
              <code>.venv-nn\Scripts\python.exe L09-recurrent.py</code>
            </p>
            <pre className="rec9-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
