import { useState } from 'react'
import { Code2, FlaskConical, RotateCcw } from 'lucide-react'
import './transformerexercise.css'

export type TransformerReport =
  | {
      kind: 'transformer'
      task: 'attention-weights'
      tokens: string[]
      scores: number[]
      target: number
      code: string
    }
  | {
      kind: 'transformer'
      task: 'padding-mask'
      tokens: string[]
      scores: number[]
      mask: boolean[]
      target: number
      code: string
    }
  | {
      kind: 'transformer'
      task: 'nucleus'
      tokens: string[]
      probabilities: number[]
      top_p: number
      code: string
    }
  | {
      kind: 'transformer'
      task: 'patches'
      image_size: number
      patch_size: number
      cls: boolean
      code: string
    }

const ru = (value: number, digits = 2) =>
  Number.isFinite(value) ? value.toFixed(digits).replace('.', ',') : '—'

function barWidth(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return 0
  if (max === min) return 100
  return Math.max(6, Math.min(100, ((value - min) / (max - min)) * 100))
}

function AttentionView({
  report,
}: {
  report: Extract<TransformerReport, { task: 'attention-weights' }>
}) {
  const { tokens, scores, target } = report
  const [selected, pick] = useState(
    target >= 0 && target < tokens.length ? target : 0,
  )
  if (!tokens.length || !scores.length)
    return <p className="message">Логиты внимания не заданы.</p>
  const min = Math.min(...scores)
  const max = Math.max(...scores)
  const active = Math.min(Math.max(selected, 0), tokens.length - 1)
  const score = scores[active]
  const exp = Number.isFinite(score) ? Math.exp(score) : NaN
  return (
    <div className="trx-view">
      <div className="trx-formula">softmax(sᵢ) = eˢⁱ / Σⱼ eˢʲ · 100%</div>
      <div className="trx-tokens" role="group" aria-label="Токены и их логиты внимания">
        {tokens.map((token, index) => {
          const value = scores[index]
          const isTarget = index === target
          return (
            <button
              type="button"
              key={`${token}-${index}`}
              className={
                'trx-token' +
                (index === active ? ' trx-token-active' : '') +
                (isTarget ? ' trx-token-target' : '')
              }
              aria-pressed={index === active}
              onClick={() => pick(index)}
            >
              <span className="trx-token-badge">
                {isTarget ? 'цель' : `токен ${index + 1}`}
              </span>
              <b>{token}</b>
              <small>логит {ru(value, 1)}</small>
              <span className="trx-token-bar" aria-hidden="true">
                <i style={{ width: `${barWidth(value, min, max)}%` }} />
              </span>
            </button>
          )
        })}
      </div>
      <div className="trx-detail" aria-live="polite">
        <div>
          <small>Выбранный токен</small>
          <b>{tokens[active]}</b>
        </div>
        <div>
          <small>Логит s</small>
          <b>{ru(score, 2)}</b>
        </div>
        <div>
          <small>eˢ</small>
          <b>≈ {ru(exp, 3)}</b>
        </div>
        <div className="trx-detail-goal">
          <small>Нужный вес</small>
          <b>? %</b>
        </div>
      </div>
      <p className="trx-note">
        Нажмите на токен, чтобы рассмотреть его логит. Softmax считает экспоненту каждого логита и
        делит её на сумму экспонент всех токенов. Знаменатель общий для всей строки внимания: веса
        должны в сумме давать 100%.
      </p>
    </div>
  )
}

function PaddingView({
  report,
}: {
  report: Extract<TransformerReport, { task: 'padding-mask' }>
}) {
  const { tokens, scores, mask, target } = report
  const [masked, setMasked] = useState(true)
  if (!tokens.length || !scores.length)
    return <p className="message">Логиты внимания не заданы.</p>
  const active = tokens.map((_, index) => !masked || Boolean(mask[index]))
  const activeCount = active.filter(Boolean).length
  const paddedCount = active.length - activeCount
  const min = Math.min(...scores)
  const max = Math.max(...scores)
  const targetToken = target >= 0 && target < tokens.length ? tokens[target] : '—'
  return (
    <div className="trx-view">
      <div className="trx-switch" role="group" aria-label="Режим маски паддинга">
        <button
          type="button"
          aria-pressed={masked}
          onClick={() => setMasked(true)}
        >
          Маска включена
        </button>
        <button
          type="button"
          aria-pressed={!masked}
          onClick={() => setMasked(false)}
        >
          Без маски · сравнение
        </button>
      </div>
      <div className="trx-formula">
        softmax(sᵢ) = eˢⁱ / Σⱼ∈разрешённые eˢʲ
      </div>
      <div className="trx-tokens trx-tokens-mask" role="group" aria-label="Токены, логиты и маска">
        {tokens.map((token, index) => {
          const allowed = active[index]
          const isTarget = index === target
          const isPad = !mask[index]
          return (
            <div
              key={`${token}-${index}`}
              className={
                'trx-token trx-token-static' +
                (allowed ? '' : ' trx-token-muted') +
                (isTarget ? ' trx-token-target' : '') +
                (isPad ? ' trx-token-pad' : '')
              }
            >
              <span className="trx-token-badge">
                {isPad ? 'паддинг' : isTarget ? 'цель' : `токен ${index + 1}`}
              </span>
              <b>{token}</b>
              <small>логит {ru(scores[index], 1)}</small>
              <span className="trx-token-bar" aria-hidden="true">
                <i
                  style={{
                    width: allowed
                      ? `${barWidth(scores[index], min, max)}%`
                      : '0%',
                  }}
                />
              </span>
              <span className="trx-mask-state">
                {allowed ? 'в softmax' : 'исключён'}
              </span>
            </div>
          )
        })}
      </div>
      <div className="trx-detail" aria-live="polite">
        <div>
          <small>Реальных токенов</small>
          <b>{activeCount}</b>
        </div>
        <div>
          <small>Исключено маской</small>
          <b>{paddedCount}</b>
        </div>
        <div>
          <small>Целевой токен</small>
          <b>«{targetToken}»</b>
        </div>
        <div className="trx-detail-goal">
          <small>Его вес</small>
          <b>? %</b>
        </div>
      </div>
      <p className="trx-note">
        Паддинг-позиции не должны влиять на внимание: их логиты заменяются на −∞ или просто не
        попадают в знаменатель softmax. Переключите маску, чтобы увидеть, какие позиции участвуют
        в нормировке. Обратите внимание: без маски знаменатель стал бы больше.
      </p>
    </div>
  )
}

function NucleusView({
  report,
}: {
  report: Extract<TransformerReport, { task: 'nucleus' }>
}) {
  const { tokens, probabilities, top_p } = report
  const [picked, pick] = useState<number[]>([])
  if (!tokens.length || !probabilities.length)
    return <p className="message">Вероятности токенов не заданы.</p>
  const order = tokens
    .map((_, index) => index)
    .sort((a, b) => probabilities[b] - probabilities[a])
  const chosen = new Set(picked)
  const total = picked.reduce((sum, index) => sum + probabilities[index], 0)
  const reached = total >= top_p - 1e-12
  function toggle(index: number) {
    pick((current) =>
      current.includes(index)
        ? current.filter((item) => item !== index)
        : [...current, index],
    )
  }
  return (
    <div className="trx-view">
      <div className="trx-formula">Σ p(token) ≥ top-p = {ru(top_p, 2)}</div>
      <div className="trx-nucleus-head">
        <span>Токены по убыванию вероятности</span>
        <button
          type="button"
          className="trx-reset"
          disabled={!picked.length}
          onClick={() => pick([])}
        >
          <RotateCcw size={13} /> Сбросить выбор
        </button>
      </div>
      <div
        className="trx-probs"
        role="group"
        aria-label="Вероятности токенов по убыванию"
      >
        {order.map((index, rank) => {
          const isPicked = chosen.has(index)
          const p = probabilities[index]
          return (
            <button
              type="button"
              key={`${tokens[index]}-${index}`}
              className={
                'trx-prob' + (isPicked ? ' trx-prob-picked' : '')
              }
              aria-pressed={isPicked}
              onClick={() => toggle(index)}
            >
              <span className="trx-prob-rank">{rank + 1}</span>
              <b>{tokens[index]}</b>
              <span className="trx-prob-track" aria-hidden="true">
                <i
                  style={{
                    width: `${Math.max(4, Math.min(100, p * 100))}%`,
                  }}
                />
              </span>
              <strong>{ru(p * 100, 0)}%</strong>
              <span className="trx-prob-check">{isPicked ? '✓' : '+'}</span>
            </button>
          )
        })}
      </div>
      <div className="trx-cumulative" aria-live="polite">
        <div className="trx-cum-bar" aria-hidden="true">
          <i style={{ width: `${Math.min(100, total * 100)}%` }} />
          <span style={{ left: `${Math.min(100, top_p * 100)}%` }} />
        </div>
        <div className="trx-cum-labels">
          <span>
            Выбрано токенов: <b>{picked.length}</b>
          </span>
          <span>
            Накопленная масса: <b>{ru(total * 100, 0)}%</b> из{' '}
            {ru(top_p * 100, 0)}%
          </span>
          <span className={reached ? 'trx-ok' : undefined}>
            {reached ? 'Порог достигнут' : 'Порог ещё не достигнут'}
          </span>
        </div>
      </div>
      <p className="trx-note">
        Щёлкайте по токенам в порядке убывания вероятности, набирая минимальный набор. Как только
        накопленная масса впервые достигает top-p, набор можно остановить — все токены ниже уже
        отбрасываются. Цель задания — найти наименьшее число токенов, при котором порог достигнут.
      </p>
    </div>
  )
}

function PatchesView({
  report,
}: {
  report: Extract<TransformerReport, { task: 'patches' }>
}) {
  const { image_size: imageSize, patch_size: patchSize, cls } = report
  const [selected, pick] = useState(0)
  const grid = patchSize > 0 ? Math.floor(imageSize / patchSize) : 0
  if (grid <= 0)
    return <p className="message">Размер изображения меньше размера патча.</p>
  const count = grid * grid
  const active = Math.min(Math.max(selected, 0), count - 1)
  const row = Math.floor(active / grid) + 1
  const col = (active % grid) + 1
  return (
    <div className="trx-view">
      <div className="trx-formula">
        токены = (S / P)² + CLS = ({imageSize} / {patchSize})² + {cls ? 1 : 0}
      </div>
      <div className="trx-vit-layout">
        <div className="trx-patches-wrap">
          <div
            className="trx-patches"
            style={{ gridTemplateColumns: `repeat(${grid}, minmax(0, 1fr))` }}
            role="group"
            aria-label={`Сетка патчей ${grid} на ${grid}`}
          >
            {Array.from({ length: count }, (_, index) => (
              <button
                type="button"
                key={index}
                className={
                  'trx-patch' + (index === active ? ' trx-patch-active' : '')
                }
                aria-label={`Патч ${Math.floor(index / grid) + 1}, ${(index % grid) + 1}`}
                aria-pressed={index === active}
                onClick={() => pick(index)}
              >
                {index + 1}
              </button>
            ))}
          </div>
        </div>
        <div className="trx-vit-side">
          <div className="trx-cls-card">
            <small>{cls ? 'Дополнительный токен' : 'CLS не используется'}</small>
            <b>{cls ? '[CLS]' : '—'}</b>
            <span>{cls ? '1 токен · без патча' : '0 токенов'}</span>
          </div>
          <div className="trx-detail trx-detail-stack" aria-live="polite">
            <div>
              <small>Сетка патчей</small>
              <b>
                {grid} × {grid}
              </b>
            </div>
            <div>
              <small>Выбран патч</small>
              <b>
                №{active + 1} · ({row}; {col})
              </b>
            </div>
            <div>
              <small>Патчей всего</small>
              <b>{count}</b>
            </div>
            <div className="trx-detail-goal">
              <small>Токенов на входе</small>
              <b>?</b>
            </div>
          </div>
        </div>
      </div>
      <p className="trx-note">
        Каждый квадрат — отдельный патч {patchSize}×{patchSize} пикселей. Нажмите на патч, чтобы
        увидеть его координаты в сетке. Трансформер получает последовательность из всех патчей и
        добавляет к ней один обучаемый токен CLS для итогового представления изображения.
      </p>
    </div>
  )
}

function meta(report: TransformerReport) {
  if (report.task === 'attention-weights') {
    const token = report.tokens[report.target] ?? '—'
    return `Attention · токенов: ${report.tokens.length} · цель «${token}» · softmax в целых процентах`
  }
  if (report.task === 'padding-mask') {
    const pads = report.mask.filter((keep) => !keep).length
    const token = report.tokens[report.target] ?? '—'
    return `Self-attention · токенов: ${report.tokens.length} · паддинг-позиций: ${pads} · цель «${token}»`
  }
  if (report.task === 'nucleus')
    return `Генерация · nucleus sampling · токенов: ${report.tokens.length} · top-p = ${ru(report.top_p, 2)}`
  return `ViT · изображение ${report.image_size}×${report.image_size} · патч ${report.patch_size}×${report.patch_size} · ${report.cls ? 'с CLS' : 'без CLS'}`
}

function labLink(report: TransformerReport) {
  if (report.task === 'attention-weights' || report.task === 'padding-mask')
    return { href: '#lab/l10', label: 'Лаборатория L10' }
  if (report.task === 'nucleus')
    return { href: '#lab/l10/generation', label: 'L10 · генерация' }
  return { href: '#lab/l10/vit', label: 'L10 · ViT' }
}

export function TransformerExercise({
  run,
  report,
}: {
  run: { title: string }
  report: TransformerReport
}) {
  const [code, show] = useState(false)
  const link = labLink(report)
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-trx">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href={link.href}>
            <FlaskConical size={15} />
            {link.label}
          </a>
          <button
            type="button"
            className="link"
            aria-expanded={code}
            onClick={() => show(!code)}
          >
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{meta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'attention-weights' ? (
            <AttentionView report={report} />
          ) : report.task === 'padding-mask' ? (
            <PaddingView report={report} />
          ) : report.task === 'nucleus' ? (
            <NucleusView report={report} />
          ) : (
            <PatchesView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
