import type { ReactNode } from 'react'
import { fmt, paren, type CellKind, type GruStep, type LstmStep, type RnnStep, type Traces } from './recurrentMath'

/* Цвета ячеек и ворот — общие для схем, графика и расчётов. */
export const MODEL_COLOR: Record<CellKind, { main: string; soft: string; line: string; ink: string }> = {
  rnn: { main: '#e8552d', soft: '#fff1eb', line: '#f6b79f', ink: '#b43d1b' },
  lstm: { main: '#6847ee', soft: '#f0edff', line: '#b9a8fb', ink: '#5636d6' },
  gru: { main: '#c94f84', soft: '#fcebf3', line: '#f1a9c6', ink: '#b23d72' },
}

export const C = {
  ink: '#1c2033',
  dim: '#676f85',
  violet: '#6847ee',
  violetSoft: '#f0edff',
  violetLine: '#b9a8fb',
  orange: '#e8552d',
  orangeSoft: '#fff1eb',
  orangeLine: '#f6b79f',
  orangeInk: '#b43d1b',
  blue: '#2b6ee6',
  blueSoft: '#eaf1ff',
  blueLine: '#a9c4f7',
  blueInk: '#1d4fb8',
  teal: '#128a86',
  tealSoft: '#e2f5f4',
  tealLine: '#93d6d2',
  tealInk: '#0b6b68',
  pink: '#c94f84',
  pinkSoft: '#fcebf3',
  pinkLine: '#f1a9c6',
  pinkInk: '#b23d72',
  amber: '#c97c12',
  amberSoft: '#fdf3e1',
  amberLine: '#f0c987',
  amberInk: '#a5640b',
} as const

const Sub = ({ children, size = '0.68em' }: { children: ReactNode; size?: string }) => (
  <tspan baselineShift="sub" fontSize={size}>
    {children}
  </tspan>
)

function ArrowDefs({ prefix, colors }: { prefix: string; colors: Record<string, string> }) {
  return (
    <defs>
      {Object.entries(colors).map(([key, color]) => (
        <marker
          key={key}
          id={`${prefix}-${key}`}
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="10"
          markerHeight="10"
          markerUnits="userSpaceOnUse"
          orient="auto"
        >
          <path d="M0 0.9 L10 5 L0 9.1 Z" fill={color} />
        </marker>
      ))}
    </defs>
  )
}

type DiagramProps = { traces: Traces; step: number }

const safeIndex = (step: number, len: number) => Math.min(Math.max(step, 0), Math.max(0, len - 1))

/* ======================= RNN ======================= */

export function RnnDiagram({ traces, step }: DiagramProps) {
  const s: RnnStep = traces.rnn[safeIndex(step, traces.rnn.length)]
  const p = 'rec9-m-rnn'
  return (
    <svg className="rec9-svg" viewBox="0 0 720 400" role="img" aria-label={`Схема RNN, шаг ${step + 1}: h = ${fmt(s.h)}`}>
      <ArrowDefs prefix={p} colors={{ orange: C.orange, blue: C.blue, violet: C.violet }} />

      {/* Возврат h_t на следующий шаг */}
      <path className="rec9-wire rec9-wire-dash" d="M643 158 V22 H94 V56" stroke={C.violet} markerEnd={`url(#${p}-violet)`} />
      <text x={366} y={42} textAnchor="middle" className="rec9-s-hint" fill={C.violet}>
        h<Sub>t</Sub> возвращается на следующий шаг как h<Sub>t−1</Sub>
      </text>

      {/* Прошлое */}
      <rect x={24} y={56} width={140} height={84} rx={14} fill={C.orangeSoft} stroke={C.orange} strokeWidth={1.8} />
      <text x={94} y={80} textAnchor="middle" className="rec9-s-title" fill={C.orangeInk}>
        h<Sub>t−1</Sub> · прошлое
      </text>
      <text x={94} y={122} textAnchor="middle" className="rec9-s-val" fill={C.ink}>
        {fmt(s.hPrev)}
      </text>

      {/* Вход */}
      <rect x={24} y={292} width={140} height={84} rx={14} fill={C.blueSoft} stroke={C.blue} strokeWidth={1.8} />
      <text x={94} y={316} textAnchor="middle" className="rec9-s-title" fill={C.blueInk}>
        x<Sub>t</Sub> · вход
      </text>
      <text x={94} y={358} textAnchor="middle" className="rec9-s-val" fill={C.ink}>
        {fmt(s.x)}
      </text>

      {/* Вклад прошлого */}
      <rect x={214} y={56} width={166} height={84} rx={14} fill="#fff9f5" stroke={C.orangeLine} strokeWidth={1.5} />
      <text x={297} y={80} textAnchor="middle" className="rec9-s-sub" fill={C.dim}>
        W<Sub>hh</Sub>·h<Sub>t−1</Sub> + b<Sub>hh</Sub>
      </text>
      <text x={297} y={122} textAnchor="middle" className="rec9-s-val" fill={C.orangeInk}>
        {fmt(s.recPart)}
      </text>

      {/* Вклад входа */}
      <rect x={214} y={292} width={166} height={84} rx={14} fill="#f5f9ff" stroke={C.blueLine} strokeWidth={1.5} />
      <text x={297} y={316} textAnchor="middle" className="rec9-s-sub" fill={C.dim}>
        W<Sub>ih</Sub>·x<Sub>t</Sub> + b<Sub>ih</Sub>
      </text>
      <text x={297} y={358} textAnchor="middle" className="rec9-s-val" fill={C.blueInk}>
        {fmt(s.inPart)}
      </text>

      {/* Сумма */}
      <rect x={420} y={168} width={128} height={96} rx={16} fill={C.violetSoft} stroke={C.violetLine} strokeWidth={1.8} />
      <text x={484} y={194} textAnchor="middle" className="rec9-s-title" fill={C.violet}>
        s — сумма
      </text>
      <text x={484} y={236} textAnchor="middle" className="rec9-s-val" fill={C.violet}>
        {fmt(s.pre)}
      </text>

      {/* Выход h_t */}
      <rect x={586} y={158} width={114} height={116} rx={16} fill={C.violet} />
      <text x={643} y={187} textAnchor="middle" className="rec9-s-title" fill="#e9e3ff">
        h<Sub>t</Sub> = tanh(s)
      </text>
      <text x={643} y={232} textAnchor="middle" className="rec9-s-big" fill="#ffffff">
        {fmt(s.h)}
      </text>
      <text x={643} y={256} textAnchor="middle" className="rec9-s-tag" fill="#ddd5ff">
        новая память
      </text>

      {/* Стрелки */}
      <path className="rec9-wire" d="M164 98 H214" stroke={C.orange} markerEnd={`url(#${p}-orange)`} />
      <path className="rec9-wire" d="M380 98 C398 98 397 190 420 200" stroke={C.orange} markerEnd={`url(#${p}-orange)`} />
      <path className="rec9-wire" d="M164 334 H214" stroke={C.blue} markerEnd={`url(#${p}-blue)`} />
      <path className="rec9-wire" d="M380 334 C398 334 397 242 420 232" stroke={C.blue} markerEnd={`url(#${p}-blue)`} />
      <path className="rec9-wire" d="M548 216 H586" stroke={C.violet} markerEnd={`url(#${p}-violet)`} />
      <text x={567} y={204} textAnchor="middle" className="rec9-s-tag" fill={C.violet}>
        tanh
      </text>
    </svg>
  )
}

/* ======================= LSTM ======================= */

export function LstmDiagram({ traces, step }: DiagramProps) {
  const s: LstmStep = traces.lstm[safeIndex(step, traces.lstm.length)]
  const p = 'rec9-m-lstm'
  const gates = [
    { key: 'i', letter: 'i', name: 'i — вход', calc: s.i, color: C.blue, ink: C.blueInk, soft: C.blueSoft, line: C.blueLine, act: 'σ', y: 24 },
    { key: 'f', letter: 'f', name: 'f — забывание', calc: s.f, color: C.pink, ink: C.pinkInk, soft: C.pinkSoft, line: C.pinkLine, act: 'σ', y: 102 },
    { key: 'g', letter: 'g', name: 'g — кандидат', calc: s.g, color: C.amber, ink: C.amberInk, soft: C.amberSoft, line: C.amberLine, act: 'tanh', y: 180 },
    { key: 'o', letter: 'o', name: 'o — выход', calc: s.o, color: C.violet, ink: C.violet, soft: C.violetSoft, line: C.violetLine, act: 'σ', y: 262 },
  ]

  return (
    <svg className="rec9-svg" viewBox="0 0 720 446" role="img" aria-label={`Схема LSTM, шаг ${step + 1}: c = ${fmt(s.c)}, h = ${fmt(s.h)}`}>
      <ArrowDefs
        prefix={p}
        colors={{ orange: C.orange, blue: C.blue, teal: C.teal, pink: C.pink, amber: C.amber, violet: C.violet }}
      />

      {/* Шины от h_{t-1} и x_t */}
      <path className="rec9-wire" d="M118 273 H126" stroke={C.blue} />
      <path className="rec9-wire" d="M126 71 V309" stroke={C.blue} />
      <path className="rec9-wire" d="M118 63 H138" stroke={C.orange} />
      <path className="rec9-wire" d="M138 47 V285" stroke={C.orange} />
      {gates.map((gt) => {
        const yc = gt.y + 35
        return (
          <path
            key={`or-${gt.key}`}
            className="rec9-wire"
            d={`M138 ${yc - 12} H172`}
            stroke={C.orange}
            markerEnd={`url(#${p}-orange)`}
          />
        )
      })}
      {gates.map((gt) => {
        const yc = gt.y + 35
        return (
          <g key={`bl-${gt.key}`}>
            <path className="rec9-wire rec9-halo" d={`M126 ${yc + 12} H172`} />
            <path
              className="rec9-wire"
              d={`M126 ${yc + 12} H172`}
              stroke={C.blue}
              markerEnd={`url(#${p}-blue)`}
            />
          </g>
        )
      })}

      {/* Входы слева */}
      <rect x={18} y={30} width={100} height={66} rx={13} fill={C.orangeSoft} stroke={C.orange} strokeWidth={1.8} />
      <text x={68} y={51} textAnchor="middle" className="rec9-s-title" fill={C.orangeInk}>
        h<Sub>t−1</Sub> · прошлое
      </text>
      <text x={68} y={82} textAnchor="middle" className="rec9-s-val-sm" fill={C.ink}>
        {fmt(s.hPrev)}
      </text>

      <rect x={18} y={240} width={100} height={66} rx={13} fill={C.blueSoft} stroke={C.blue} strokeWidth={1.8} />
      <text x={68} y={261} textAnchor="middle" className="rec9-s-title" fill={C.blueInk}>
        x<Sub>t</Sub> · вход
      </text>
      <text x={68} y={292} textAnchor="middle" className="rec9-s-val-sm" fill={C.ink}>
        {fmt(s.x)}
      </text>

      {/* Ворота */}
      {gates.map((gt) => {
        const yc = gt.y + 35
        return (
          <g key={`gate-${gt.key}`}>
            <rect x={172} y={gt.y} width={262} height={70} rx={14} fill={gt.soft} stroke={gt.line} strokeWidth={1.6} />
            <circle cx={198} cy={yc} r={16} fill={gt.color} />
            <text x={198} y={yc + 7} textAnchor="middle" className="rec9-s-letter" fill="#ffffff">
              {gt.letter}
            </text>
            <text x={222} y={yc - 7} className="rec9-s-title" fill={gt.ink}>
              {gt.name}
            </text>
            <text x={222} y={yc + 14} className="rec9-s-sub" fill={C.dim}>
              s = {fmt(gt.calc.pre)} → {gt.act}
            </text>
            <text x={422} y={yc + 9} textAnchor="end" className="rec9-s-val" fill={gt.ink}>
              {fmt(gt.calc.value)}
            </text>
          </g>
        )
      })}

      {/* Стрелки ворот к памяти c */}
      <path className="rec9-wire" d="M434 59 H446 V116 H460" stroke={C.blue} markerEnd={`url(#${p}-blue)`} />
      <path className="rec9-wire" d="M434 137 H450 V150 H460" stroke={C.pink} markerEnd={`url(#${p}-pink)`} />
      <path className="rec9-wire" d="M434 215 H446 V184 H460" stroke={C.amber} markerEnd={`url(#${p}-amber)`} />

      {/* Прошлая память c_{t-1} */}
      <rect x={560} y={16} width={140} height={58} rx={13} fill={C.tealSoft} stroke={C.teal} strokeWidth={1.8} />
      <text x={630} y={34} textAnchor="middle" className="rec9-s-title" fill={C.tealInk}>
        c<Sub>t−1</Sub> · память
      </text>
      <text x={630} y={63} textAnchor="middle" className="rec9-s-val" fill={C.tealInk}>
        {fmt(s.cPrev)}
      </text>
      <path className="rec9-wire" d="M630 74 V100" stroke={C.teal} markerEnd={`url(#${p}-teal)`} />
      <text x={638} y={92} className="rec9-s-tag" fill={C.pinkInk}>
        × f<Sub>t</Sub>
      </text>

      {/* Новая память c_t */}
      <rect x={460} y={100} width={240} height={100} rx={16} fill={C.tealSoft} stroke={C.teal} strokeWidth={2} />
      <text x={580} y={120} textAnchor="middle" className="rec9-s-title" fill={C.tealInk}>
        c<Sub>t</Sub> = f<Sub>t</Sub>·c<Sub>t−1</Sub> + i<Sub>t</Sub>·g<Sub>t</Sub>
      </text>
      <text x={580} y={158} textAnchor="middle" className="rec9-s-big" fill={C.tealInk}>
        {fmt(s.c)}
      </text>
      <text x={580} y={185} textAnchor="middle" className="rec9-s-sub" fill={C.dim}>
        {fmt(s.fg)} + {paren(s.ig)} = {fmt(s.c)}
      </text>

      {/* tanh(c_t) и умножение на o_t */}
      <path className="rec9-wire" d="M580 200 V211" stroke={C.teal} />
      <circle cx={580} cy={232} r={21} fill="#ffffff" stroke={C.teal} strokeWidth={2} />
      <text x={580} y={237} textAnchor="middle" className="rec9-s-tag" fill={C.tealInk}>
        tanh
      </text>
      <path className="rec9-wire" d="M580 253 V274" stroke={C.teal} markerEnd={`url(#${p}-teal)`} />
      <circle cx={580} cy={296} r={22} fill="#ffffff" stroke={C.violet} strokeWidth={2} />
      <text x={580} y={304} textAnchor="middle" className="rec9-s-times" fill={C.violet}>
        ×
      </text>
      <path className="rec9-wire" d="M434 297 H558" stroke={C.violet} markerEnd={`url(#${p}-violet)`} />
      <path className="rec9-wire" d="M580 318 V340" stroke={C.violet} markerEnd={`url(#${p}-violet)`} />

      {/* Выход h_t */}
      <rect x={470} y={340} width={220} height={92} rx={18} fill={C.violet} />
      <text x={580} y={366} textAnchor="middle" className="rec9-s-title" fill="#e9e3ff">
        h<Sub>t</Sub> = o<Sub>t</Sub> · tanh(c<Sub>t</Sub>)
      </text>
      <text x={580} y={410} textAnchor="middle" className="rec9-s-big" fill="#ffffff">
        {fmt(s.h)}
      </text>
    </svg>
  )
}

/* ======================= GRU ======================= */

export function GruDiagram({ traces, step }: DiagramProps) {
  const s: GruStep = traces.gru[safeIndex(step, traces.gru.length)]
  const p = 'rec9-m-gru'
  return (
    <svg className="rec9-svg" viewBox="0 0 720 390" role="img" aria-label={`Схема GRU, шаг ${step + 1}: h = ${fmt(s.h)}`}>
      <ArrowDefs prefix={p} colors={{ orange: C.orange, blue: C.blue, pink: C.pink, amber: C.amber, violet: C.violet }} />

      {/* h_{t-1} напрямую в смесь (1 - z)·n + z·h_{t-1} */}
      <path className="rec9-wire" d="M73 70 V16 H586 V52" stroke={C.orange} markerEnd={`url(#${p}-orange)`} />
      <text x={366} y={33} textAnchor="middle" className="rec9-s-hint" fill={C.orangeInk}>
        h<Sub>t−1</Sub> напрямую в смесь: z<Sub>t</Sub> · h<Sub>t−1</Sub>
      </text>

      {/* Шины */}
      <path className="rec9-wire" d="M128 105 H138" stroke={C.orange} />
      <path className="rec9-wire" d="M138 62 V146" stroke={C.orange} />
      <g>
        <path className="rec9-wire rec9-halo" d="M138 62 H172" />
        <path className="rec9-wire" d="M138 62 H172" stroke={C.orange} markerEnd={`url(#${p}-orange)`} />
        <path className="rec9-wire rec9-halo" d="M138 146 H172" />
        <path className="rec9-wire" d="M138 146 H172" stroke={C.orange} markerEnd={`url(#${p}-orange)`} />
      </g>
      <path className="rec9-wire" d="M128 305 H150" stroke={C.blue} />
      <path className="rec9-wire" d="M150 88 V274" stroke={C.blue} />
      {[88, 172, 274].map((y) => (
        <path key={y} className="rec9-wire" d={`M150 ${y} H172`} stroke={C.blue} markerEnd={`url(#${p}-blue)`} />
      ))}

      {/* Входы слева */}
      <rect x={18} y={70} width={110} height={70} rx={14} fill={C.orangeSoft} stroke={C.orange} strokeWidth={1.8} />
      <text x={73} y={92} textAnchor="middle" className="rec9-s-title" fill={C.orangeInk}>
        h<Sub>t−1</Sub> · прошлое
      </text>
      <text x={73} y={123} textAnchor="middle" className="rec9-s-val-sm" fill={C.ink}>
        {fmt(s.hPrev)}
      </text>

      <rect x={18} y={270} width={110} height={70} rx={14} fill={C.blueSoft} stroke={C.blue} strokeWidth={1.8} />
      <text x={73} y={292} textAnchor="middle" className="rec9-s-title" fill={C.blueInk}>
        x<Sub>t</Sub> · вход
      </text>
      <text x={73} y={323} textAnchor="middle" className="rec9-s-val-sm" fill={C.ink}>
        {fmt(s.x)}
      </text>

      {/* z — обновление */}
      <rect x={172} y={40} width={256} height={70} rx={14} fill={C.pinkSoft} stroke={C.pinkLine} strokeWidth={1.6} />
      <circle cx={198} cy={75} r={16} fill={C.pink} />
      <text x={198} y={82} textAnchor="middle" className="rec9-s-letter" fill="#ffffff">
        z
      </text>
      <text x={222} y={68} className="rec9-s-title" fill={C.pinkInk}>
        z — обновление
      </text>
      <text x={222} y={89} className="rec9-s-sub" fill={C.dim}>
        s = {fmt(s.z.pre)} → σ
      </text>
      <text x={418} y={84} textAnchor="end" className="rec9-s-val" fill={C.pinkInk}>
        {fmt(s.z.value)}
      </text>

      {/* r — сброс */}
      <rect x={172} y={124} width={256} height={70} rx={14} fill={C.blueSoft} stroke={C.blueLine} strokeWidth={1.6} />
      <circle cx={198} cy={159} r={16} fill={C.blue} />
      <text x={198} y={166} textAnchor="middle" className="rec9-s-letter" fill="#ffffff">
        r
      </text>
      <text x={222} y={152} className="rec9-s-title" fill={C.blueInk}>
        r — сброс (reset)
      </text>
      <text x={222} y={173} className="rec9-s-sub" fill={C.dim}>
        s = {fmt(s.r.pre)} → σ
      </text>
      <text x={418} y={168} textAnchor="end" className="rec9-s-val" fill={C.blueInk}>
        {fmt(s.r.value)}
      </text>

      {/* n — кандидат */}
      <rect x={172} y={244} width={256} height={128} rx={14} fill={C.amberSoft} stroke={C.amberLine} strokeWidth={1.6} />
      <circle cx={198} cy={276} r={16} fill={C.amber} />
      <text x={198} y={283} textAnchor="middle" className="rec9-s-letter" fill="#ffffff">
        n
      </text>
      <text x={222} y={272} className="rec9-s-title" fill={C.amberInk}>
        n — кандидат
      </text>
      <text x={418} y={286} textAnchor="end" className="rec9-s-big" fill={C.amberInk}>
        {fmt(s.n.value)}
      </text>
      <text x={186} y={306} className="rec9-s-sub" fill={C.dim}>
        a = W<Sub>in</Sub>·x + b<Sub>in</Sub> = {fmt(s.n.inPart)}
      </text>
      <text x={186} y={324} className="rec9-s-sub" fill={C.dim}>
        b = W<Sub>hn</Sub>·h<Sub>пред</Sub> + b<Sub>hn</Sub> = {fmt(s.n.hiddenPart)}
      </text>
      <text x={186} y={342} className="rec9-s-sub" fill={C.dim}>
        s<Sub>n</Sub> = a + r·b = {fmt(s.n.inPart)} + {fmt(s.n.recPart)} = {fmt(s.n.pre)}
      </text>
      <text x={186} y={360} className="rec9-s-sub" fill={C.dim}>
        n = tanh(s<Sub>n</Sub>) = tanh({fmt(s.n.pre)}) = {fmt(s.n.value)}
      </text>

      {/* Стрелки */}
      <path className="rec9-wire" d="M428 75 H450 V96 H470" stroke={C.pink} markerEnd={`url(#${p}-pink)`} />
      <text x={444} y={68} textAnchor="middle" className="rec9-s-tag" fill={C.pinkInk}>
        z
      </text>
      <path className="rec9-wire" d="M428 159 H444 V228 H330 V244" stroke={C.blue} markerEnd={`url(#${p}-blue)`} />
      <text x={330} y={238} textAnchor="middle" className="rec9-s-tag" fill={C.blueInk}>
        r
      </text>
      <path className="rec9-wire" d="M428 300 H456 V152 H470" stroke={C.amber} markerEnd={`url(#${p}-amber)`} />

      {/* Смесь h_t */}
      <rect x={470} y={52} width={232} height={146} rx={18} fill={C.violet} />
      <text x={586} y={78} textAnchor="middle" className="rec9-s-title" fill="#e9e3ff">
        h<Sub>t</Sub> = (1 − z<Sub>t</Sub>)·n<Sub>t</Sub> + z<Sub>t</Sub>·h<Sub>t−1</Sub>
      </text>
      <text x={586} y={134} textAnchor="middle" className="rec9-s-big" fill="#ffffff">
        {fmt(s.h)}
      </text>
      <text x={586} y={166} textAnchor="middle" className="rec9-s-sub" fill="#ded7ff">
        (1 − z)·n = {fmt(s.nKeep)}
      </text>
      <text x={586} y={186} textAnchor="middle" className="rec9-s-sub" fill="#ded7ff">
        z·h<Sub>пред</Sub> = {fmt(s.hKeep)}
      </text>
    </svg>
  )
}

export function CellDiagram({ cell, traces, step }: DiagramProps & { cell: CellKind }) {
  if (cell === 'rnn') return <RnnDiagram traces={traces} step={step} />
  if (cell === 'lstm') return <LstmDiagram traces={traces} step={step} />
  return <GruDiagram traces={traces} step={step} />
}
