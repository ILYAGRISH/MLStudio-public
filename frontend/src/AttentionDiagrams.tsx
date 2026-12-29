import type { CSSProperties } from 'react'
import { fmt, topKey, type AttentionResult } from './attentionMath'

const cut = (s: string, n: number) => (s.length > n ? s.slice(0, n - 1) + '…' : s)

function vecLines(v: number[], digits = 3, perLine = 2): string[] {
  const parts = v.map((x) => fmt(x, digits))
  if (parts.length <= perLine) return [`(${parts.join('; ')})`]
  const lines: string[] = []
  for (let i = 0; i < parts.length; i += perLine) {
    const chunk = parts.slice(i, i + perLine).join('; ')
    lines.push((i === 0 ? '(' : '') + chunk + (i + perLine >= parts.length ? ')' : ';'))
  }
  return lines
}

/** Полоса этапов вычисления: эмбеддинг → QKV → оценки → маска → softmax → выход. */
export function Pipeline({
  activeStep,
  causal,
  cross,
  onPick,
}: {
  activeStep: number
  causal: boolean
  cross: boolean
  onPick: (step: number) => void
}) {
  const steps = [
    {
      n: 1,
      label: 'эмбеддинг + PE',
      hint: 'x = e(слово) + PE(pos): учебный эмбеддинг слова (4 числа) плюс синусоидальная позиционная поправка, если она включена.',
    },
    {
      n: 2,
      label: 'Q, K, V',
      hint: 'Q = X·W_Qᵀ, K = X·W_Kᵀ, V = X·W_Vᵀ: каждый токен даёт вектор запроса, ключа и значения. У каждой головы свои блоки строк матриц W.',
    },
    {
      n: 3,
      label: 'QKᵀ/√d',
      hint: 's_ij = q_i·k_j / √d_head: скалярное произведение запроса i и ключа j, делённое на корень из размерности головы.',
    },
    {
      n: 4,
      label: causal ? 'маска будущего' : 'без маски',
      hint: cross
        ? 'Cross-attention: маски нет — запросы декодера видят все слова источника (энкодера).'
        : causal
          ? 'Маска будущего: при j > i оценка заменяется на −∞ до softmax, поэтому α_ij = 0. Запрос видит только себя и слова слева.'
          : 'Маска выключена: каждый запрос видит все слова, включая будущие.',
    },
    {
      n: 5,
      label: 'softmax',
      hint: 'α_ij = e^{s_ij} / Σ_k e^{s_ik}: доли внимания строки. Сумма по разрешённым ключам равна 1, запрещённые маской ключи получают ровно 0.',
    },
    {
      n: 6,
      label: 'Σ α·V',
      hint: 'head_h = Σ_j α_ij·v_j. При двух головах выходы склеиваются (concat) в вектор длины d_model = 4; выходной проекции W_O в демо нет.',
    },
  ]
  const current = steps.find((s) => s.n === activeStep) ?? steps[4]
  return (
    <div className="att10-pipe-wrap">
      <div className="att10-pipe" role="group" aria-label="Этапы вычисления внимания">
        {steps.map((s, i) => (
          <span key={s.n} className="att10-pipe-item">
            <button
              type="button"
              className={`att10-pipe-chip${activeStep === s.n ? ' att10-pipe-on' : ''}${s.n === 4 && (causal || cross) ? ' att10-pipe-mask' : ''}`}
              aria-pressed={activeStep === s.n}
              title={s.hint}
              onClick={() => onPick(s.n)}
            >
              <b>{s.n}</b>
              {s.label}
            </button>
            {i < steps.length - 1 && (
              <span className="att10-pipe-arrow" aria-hidden="true">
                →
              </span>
            )}
          </span>
        ))}
      </div>
      <p className="att10-pipe-note">
        <b>Шаг {current.n}.</b> {current.hint}
      </p>
    </div>
  )
}

/** Схема выбранной строки: запрос → оценки и веса ключей → взвешенная сумма V. */
export function RowFlow({
  res,
  headIndex,
  row,
  col,
  onPickCol,
  onStep,
}: {
  res: AttentionResult
  headIndex: number
  row: number
  col: number
  onPickCol: (j: number) => void
  onStep?: (step: number) => void
}) {
  const head = res.headList[headIndex]
  const nk = res.kvTokens.length
  const dh = head.dh
  const top = topKey(head, row)
  const W = 760
  const rowTop = (j: number) => 42 + j * 34
  const rowsBottom = 42 + nk * 34
  const concatLines = vecLines(res.concatOut[row], 3, 2)
  const concatLastY = 96 + dh * 26 + (concatLines.length - 1) * 15
  const alphaY = concatLastY + 17
  const H = Math.max(rowsBottom + 14, alphaY + 20)
  const cardH = H - 16
  const leftX = 6
  const leftW = 152
  const midX = 174
  const midW = 360
  const rightX = 556
  const rightW = 198
  const cardMidY = 8 + cardH / 2
  const outAnchorY = 58 + (dh * 26) / 2
  const maxOut = Math.max(1, ...head.out[row].map((x) => Math.abs(x)))
  const outScale = Math.max(2, Math.ceil(maxOut))
  const qLines = vecLines(head.Q[row], 3, 2)
  const weights = head.weights[row]
  const blocked = head.blocked[row]
  const qWord = res.qTokens[row]

  return (
    <svg
      className="att10-svg"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Схема строки запроса «${qWord}»: оценки и веса ключей, выход головы ${headIndex + 1}`}
    >
      <defs>
        <linearGradient id="att10-flow-bg" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#f7f5ff" />
          <stop offset="1" stopColor="#fbfcff" />
        </linearGradient>
      </defs>

      {/* связи запрос → ключи */}
      {res.kvTokens.map((_, j) => (
        <path
          key={`qa-${j}`}
          d={`M ${leftX + leftW} ${cardMidY} C ${leftX + leftW + 12} ${cardMidY}, ${midX - 12} ${rowTop(j) + 14}, ${midX} ${rowTop(j) + 14}`}
          fill="none"
          stroke={blocked[j] ? '#d9dce8' : j === col ? '#6847ee' : '#c3b7fa'}
          strokeWidth={j === col && !blocked[j] ? 2 : 1.5}
          strokeOpacity={blocked[j] ? 0.7 : 0.9}
          strokeDasharray={blocked[j] ? '4 4' : undefined}
        />
      ))}

      {/* связи ключи → выход (толщина ∝ весу α) */}
      {res.kvTokens.map((_, j) => {
        const w = weights[j]
        return (
          <path
            key={`ao-${j}`}
            d={`M ${midX + midW} ${rowTop(j) + 14} C ${midX + midW + 12} ${rowTop(j) + 14}, ${rightX - 12} ${outAnchorY}, ${rightX} ${outAnchorY}`}
            fill="none"
            stroke={blocked[j] ? '#d5d8e3' : j === col ? '#6847ee' : '#9d8fe6'}
            strokeWidth={blocked[j] ? 1 : 1.2 + w * 4.2}
            strokeOpacity={blocked[j] ? 0.55 : 0.25 + w * 0.65}
            strokeLinecap="round"
            strokeDasharray={blocked[j] ? '4 4' : undefined}
          />
        )
      })}

      {/* карточка запроса */}
      <rect x={leftX} y={8} width={leftW} height={cardH} rx={13} fill="#ffffff" stroke="#ddd7f7" />
      <rect x={leftX} y={8} width={leftW} height={4} rx={2} fill="#6847ee" />
      <text x={leftX + 14} y={31} className="att10-s-kicker" fill="#5b3fd6">
        ЗАПРОС · Q
      </text>
      <text x={leftX + 14} y={56} className="att10-s-word" fill="#1c2033">
        {cut(qWord, 11)}
      </text>
      <text x={leftX + 14} y={74} className="att10-s-sub" fill="#676f85">
        позиция {row + 1} · голова {headIndex + 1}
      </text>
      <line x1={leftX + 14} x2={leftX + leftW - 14} y1={86} y2={86} stroke="#eceaf7" />
      <text x={leftX + 14} y={104} className="att10-s-tag" fill="#3b6fd4">
        q = x·W<tspan dy="3" fontSize="8">Q</tspan>
        <tspan dy="-3">ᵀ</tspan>
      </text>
      {qLines.map((line, idx) => (
        <text key={idx} x={leftX + 14} y={122 + idx * 15} className="att10-s-num" fill="#272c44">
          {line}
        </text>
      ))}
      <text x={leftX + 14} y={H - 22} className="att10-s-hint" fill="#676f85">
        d_head = {dh}
      </text>

      {/* заголовок колонки ключей */}
      <text x={midX + 2} y={29} className="att10-s-kicker" fill="#676f85">
        КЛЮЧИ · оценка s → вес α (жирным — максимум)
      </text>

      {/* строки ключей */}
      {res.kvTokens.map((word, j) => {
        const y = rowTop(j)
        const w = weights[j]
        const isBlocked = blocked[j]
        const isSel = j === col
        const isTop = j === top && !isBlocked
        const barW = isBlocked ? 0 : Math.max(w > 0 ? 4 : 0, w * 100)
        return (
          <g
            key={j}
            style={{ cursor: 'pointer' }}
            onClick={() => {
              onPickCol(j)
              onStep?.(5)
            }}
          >
            <title>
              {isBlocked
                ? `«${word}» закрыт маской будущего: вес α = 0`
                : `«${qWord}» → «${word}»: оценка s = ${fmt(head.scores[row][j])}, вес α = ${fmt(w)}`}
            </title>
            <rect
              x={midX}
              y={y}
              width={midW}
              height={28}
              rx={9}
              fill={isSel ? '#f0edff' : '#ffffff'}
              stroke={isSel ? '#a996f8' : '#e8eaf3'}
              strokeWidth={isSel ? 1.6 : 1}
            />
            <text x={midX + 10} y={y + 18.5} className={`att10-s-key${isTop ? ' att10-s-key-top' : ''}`} fill={isBlocked ? '#a0a6b8' : isTop ? '#5b3fd6' : '#272c44'}>
              {cut(word, 11)}
            </text>
            {isBlocked ? (
              <>
                <text x={midX + 114} y={y + 18} className="att10-s-mask" fill="#8a91a6">
                  запрещено маской
                </text>
                <rect x={midX + 236} y={y + 10} width={66} height={8} rx={4} fill="none" stroke="#c9cddb" strokeDasharray="3 3" />
                <text x={midX + 312} y={y + 18} className="att10-s-alpha" fill="#9aa1b5">
                  0
                </text>
              </>
            ) : (
              <>
                <text x={midX + 114} y={y + 18} className="att10-s-score" fill="#2563eb">
                  s = {fmt(head.scores[row][j])}
                </text>
                <rect x={midX + 182} y={y + 10} width={100} height={8} rx={4} fill="#eceaf8" />
                <rect x={midX + 182} y={y + 10} width={barW} height={8} rx={4} fill={isTop ? '#6847ee' : '#9d8fe6'} />
                <text x={midX + 290} y={y + 18} className={`att10-s-alpha${isTop ? ' att10-s-alpha-top' : ''}`} fill={isTop ? '#5b3fd6' : '#4d546c'}>
                  α {fmt(w)}
                </text>
              </>
            )}
          </g>
        )
      })}

      {/* карточка выхода головы */}
      <rect x={rightX} y={8} width={rightW} height={cardH} rx={13} fill="#ffffff" stroke="#ddd7f7" />
      <rect x={rightX} y={8} width={rightW} height={4} rx={2} fill="#17a67a" />
      <text x={rightX + 14} y={31} className="att10-s-kicker" fill="#0f8a64">
        ВЫХОД ГОЛОВЫ {headIndex + 1}
      </text>
      {head.out[row].map((v, d) => {
        const y = 56 + d * 26
        const half = 38
        const bw = Math.max(1.5, (Math.abs(v) / outScale) * half)
        const neg = v < 0
        return (
          <g key={d}>
            <text x={rightX + 12} y={y + 8} className="att10-s-tag" fill="#676f85">
              o<tspan dy="3" fontSize="8">{d + 1}</tspan>
              <tspan dy="-3"> </tspan>
            </text>
            <rect x={rightX + 38} y={y} width={half * 2} height={9} rx={4.5} fill="#eef0f6" />
            <line x1={rightX + 38 + half} x2={rightX + 38 + half} y1={y - 2} y2={y + 11} stroke="#c2c7d6" strokeWidth={1.2} />
            <rect
              x={neg ? rightX + 38 + half - bw : rightX + 38 + half}
              y={y}
              width={bw}
              height={9}
              rx={4}
              fill={neg ? '#e8552d' : '#17a67a'}
            />
            <text x={rightX + rightW - 12} y={y + 8.5} textAnchor="end" className="att10-s-num" fill="#272c44">
              {fmt(v, 2)}
            </text>
          </g>
        )
      })}
      <line x1={rightX + 14} x2={rightX + rightW - 14} y1={64 + dh * 26} y2={64 + dh * 26} stroke="#eceaf7" />
      <text x={rightX + 14} y={80 + dh * 26} className="att10-s-tag" fill="#5b3fd6">
        {res.heads > 1 ? `Σ α·V; итог = склейка ${res.heads} голов:` : 'Σ α·V = итог (d = 4):'}
      </text>
      {concatLines.map((line, idx) => (
        <text key={idx} x={rightX + 14} y={96 + dh * 26 + idx * 15} className="att10-s-num" fill="#272c44">
          {line}
        </text>
      ))}
      <text x={rightX + 14} y={alphaY} className="att10-s-hint" fill="#676f85">
        Σ α = {fmt(weights.reduce((s, x) => s + x, 0), 3)}
      </text>
    </svg>
  )
}

/** Цвет ячейки матрицы: белый → фиолетовый по весу α ∈ [0; 1]. */
export function cellStyle(weight: number, blocked: boolean): CSSProperties {
  if (blocked) return {}
  const t = Math.pow(Math.min(1, Math.max(0, weight)), 0.85)
  const r = Math.round(247 - (247 - 88) * t)
  const g = Math.round(246 - (246 - 67) * t)
  const b = Math.round(255 - (255 - 226) * t)
  return {
    background: `rgb(${r}, ${g}, ${b})`,
    color: t > 0.52 ? '#ffffff' : '#272c44',
    '--a': weight,
  } as CSSProperties
}
