import { useState } from 'react'
import { Code2, FlaskConical } from 'lucide-react'

export type OptimizationPoint = { x: number; y: number; loss: number }
export type OptimizationEpoch = { epoch: number; rate: number }
export type OptimizationReport =
  | {
      kind: 'optimization'
      task: 'inertia'
      surface: string
      rate: number
      momentum: number
      steps: number
      points: OptimizationPoint[]
      code: string
    }
  | {
      kind: 'optimization'
      task: 'decay'
      rate: number
      gamma: number
      step_size: number
      epoch: number
      history: OptimizationEpoch[]
      code: string
    }
  | {
      kind: 'optimization'
      task: 'stopping'
      patience: number
      val_loss: number[]
      code: string
    }

const num = (value: number, digits = 3) =>
  Number.isFinite(value) ? value.toFixed(digits).replace('.', ',') : '—'
const short = (value: number) =>
  Number.isFinite(value) ? String(Number(value.toPrecision(6))).replace('.', ',') : '—'

function InertiaView({ report }: { report: Extract<OptimizationReport, { task: 'inertia' }> }) {
  const { points } = report
  const [picked, pick] = useState(0)
  if (!points.length) return <p className="message">Траектория пуста.</p>
  const active = Math.min(picked, points.length - 1)
  const current = points[active]
  const left = 48
  const right = 566
  const top = 20
  const bottom = 218
  const xs = points.map((point) => point.x)
  const low = Math.min(0, ...xs)
  const high = Math.max(0, ...xs)
  const pad = Math.max(.25, (high - low) * .08)
  const min = low - pad
  const max = high + pad
  const span = max - min || 1
  const X = (index: number) =>
    left + (points.length === 1 ? 0 : (index / (points.length - 1)) * (right - left))
  const Y = (value: number) => top + ((max - value) / span) * (bottom - top)
  const zero = Y(0)
  const line = points.map((point, index) => `${X(index).toFixed(1)},${Y(point.x).toFixed(1)}`).join(' ')
  const area = `${line} ${X(points.length - 1).toFixed(1)},${zero.toFixed(1)} ${X(0).toFixed(1)},${zero.toFixed(1)}`
  const ticks = [...new Set([high, 0, low])]
  return (
    <div className="opt-grid">
      <div className="opt-visual">
        <svg
          className="opt-chart"
          viewBox="0 0 600 260"
          role="img"
          aria-label={`График координаты x по шагам: ${points
            .map((point, index) => `шаг ${index}: ${num(point.x)}`)
            .join(', ')}`}
        >
          <defs>
            <linearGradient id="opt-inertia-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#6847ee" stopOpacity=".2" />
              <stop offset="100%" stopColor="#6847ee" stopOpacity=".02" />
            </linearGradient>
          </defs>
          {[top, (top + bottom) / 2, bottom].map((y) => (
            <line key={y} x1={left} x2={right} y1={y} y2={y} className="opt-grid-line" />
          ))}
          {ticks.map((value) => (
            <text key={value} x={left - 9} y={Y(value) + 3.5} textAnchor="end" className="opt-axis-text">
              {num(value, 2)}
            </text>
          ))}
          <polygon points={area} fill="url(#opt-inertia-fill)" />
          <line x1={left} x2={right} y1={zero} y2={zero} className="opt-zero-line" />
          <text x={right} y={zero - 6} textAnchor="end" className="opt-zero-label">
            минимум x = 0
          </text>
          <polyline points={line} className="opt-line" />
          {points.map((point, index) => (
            <g key={index}>
              <circle
                cx={X(index)}
                cy={Y(point.x)}
                r={index === active ? 6 : 3.6}
                className={index === active ? 'opt-dot active' : 'opt-dot'}
              />
              {index === 0 && (
                <text x={X(index)} y={Y(point.x) - 12} textAnchor="middle" className="opt-point-label">
                  старт
                </text>
              )}
              {index % 2 === 0 && (
                <text x={X(index)} y={bottom + 22} textAnchor="middle" className="opt-axis-text">
                  {index}
                </text>
              )}
              <rect
                x={X(index) - 16}
                y={top - 6}
                width={32}
                height={bottom - top + 12}
                className="opt-hit"
                onClick={() => pick(index)}
              />
            </g>
          ))}
          <text x={(left + right) / 2} y={256} textAnchor="middle" className="opt-axis-title">
            шаг оптимизации
          </text>
        </svg>
        <div className="opt-readout" aria-live="polite">
          <span className="opt-chip">Шаг {active}</span>
          <span>
            x = <b>{num(current.x)}</b>
          </span>
          <span>
            y = <b>{num(current.y)}</b>
          </span>
          <span>
            потери = <b>{num(current.loss, 4)}</b>
          </span>
        </div>
      </div>
      <div className="opt-table-wrap">
        <table className="opt-table" aria-label="Траектория momentum по шагам">
          <thead>
            <tr>
              <th scope="col">Шаг</th>
              <th scope="col">x</th>
              <th scope="col">y</th>
              <th scope="col">Потери</th>
            </tr>
          </thead>
          <tbody>
            {points.map((point, index) => (
              <tr
                key={index}
                className={index === active ? 'selected' : undefined}
                onClick={() => pick(index)}
              >
                <th scope="row">
                  <button
                    type="button"
                    className="opt-step-button"
                    aria-label={`Шаг ${index}`}
                    aria-pressed={index === active}
                    onClick={(event) => {
                      event.stopPropagation()
                      pick(index)
                    }}
                  >
                    {index}
                  </button>
                </th>
                <td>{num(point.x)}</td>
                <td>{num(point.y)}</td>
                <td>{num(point.loss, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function DecayView({ report }: { report: Extract<OptimizationReport, { task: 'decay' }> }) {
  const { history } = report
  const [picked, pick] = useState(report.epoch)
  if (!history.length) return <p className="message">История скоростей пуста.</p>
  const active = Math.min(Math.max(picked, history[0].epoch), history[history.length - 1].epoch)
  const current = history.find((row) => row.epoch === active) ?? history[0]
  const left = 48
  const right = 570
  const top = 22
  const bottom = 198
  const maxRate = Math.max(...history.map((row) => row.rate), 1e-12)
  const slot = (right - left) / history.length
  const barWidth = Math.min(30, slot * .58)
  const Y = (value: number) => bottom - (value / maxRate) * (bottom - top)
  return (
    <div className="opt-grid">
      <div className="opt-visual">
        <dl className="opt-facts">
          <div>
            <dt>Начальный lr</dt>
            <dd>{short(report.rate)}</dd>
          </div>
          <div>
            <dt>gamma</dt>
            <dd>{short(report.gamma)}</dd>
          </div>
          <div>
            <dt>step_size</dt>
            <dd>{report.step_size}</dd>
          </div>
          <div className="highlight">
            <dt>Нужная эпоха</dt>
            <dd>{report.epoch}</dd>
          </div>
        </dl>
        <div className="opt-formula">
          lr(epoch) = lr₀ · γ<sup>⌊(epoch − 1) / step_size⌋</sup>
        </div>
        <svg
          className="opt-chart"
          viewBox="0 0 600 236"
          role="img"
          aria-label={`Скорость обучения по эпохам: ${history
            .map((row) => `эпоха ${row.epoch}: ${short(row.rate)}`)
            .join(', ')}`}
        >
          {[top, (top + bottom) / 2, bottom].map((y) => (
            <line key={y} x1={left} x2={right} y1={y} y2={y} className="opt-grid-line" />
          ))}
          {[0, .5, 1].map((fraction) => (
            <text
              key={fraction}
              x={left - 9}
              y={Y(maxRate * fraction) + 3.5}
              textAnchor="end"
              className="opt-axis-text"
            >
              {short(maxRate * fraction)}
            </text>
          ))}
          {history.map((row, index) => {
            const cx = left + slot * (index + .5)
            const y = Y(row.rate)
            return (
              <g key={row.epoch} className="opt-bar-group" onClick={() => pick(row.epoch)}>
                <rect
                  x={cx - barWidth / 2}
                  y={y}
                  width={barWidth}
                  height={Math.max(0, bottom - y)}
                  rx={6}
                  className={row.epoch === active ? 'opt-bar active' : 'opt-bar'}
                />
                {row.epoch === active && (
                  <text x={cx} y={y - 7} textAnchor="middle" className="opt-bar-value">
                    {short(row.rate)}
                  </text>
                )}
                <text x={cx} y={bottom + 21} textAnchor="middle" className="opt-axis-text">
                  {row.epoch}
                </text>
                <rect
                  x={cx - slot / 2}
                  y={top - 6}
                  width={slot}
                  height={bottom - top + 12}
                  className="opt-hit"
                />
              </g>
            )
          })}
          <text x={(left + right) / 2} y={232} textAnchor="middle" className="opt-axis-title">
            эпоха
          </text>
        </svg>
        <div className="opt-readout" aria-live="polite">
          <span className="opt-chip">Эпоха {current.epoch}</span>
          <span>
            скорость обучения = <b>{short(current.rate)}</b>
          </span>
        </div>
      </div>
      <div className="opt-table-wrap">
        <table className="opt-table" aria-label="Скорость обучения по эпохам">
          <thead>
            <tr>
              <th scope="col">Эпоха</th>
              <th scope="col">Скорость обучения</th>
            </tr>
          </thead>
          <tbody>
            {history.map((row) => (
              <tr
                key={row.epoch}
                className={row.epoch === active ? 'selected' : undefined}
                onClick={() => pick(row.epoch)}
              >
                <th scope="row">
                  <button
                    type="button"
                    className="opt-step-button"
                    aria-label={`Эпоха ${row.epoch}`}
                    aria-pressed={row.epoch === active}
                    onClick={(event) => {
                      event.stopPropagation()
                      pick(row.epoch)
                    }}
                  >
                    {row.epoch}
                  </button>
                </th>
                <td>{row.epoch === report.epoch ? <b>{short(row.rate)}</b> : short(row.rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function StoppingView({ report }: { report: Extract<OptimizationReport, { task: 'stopping' }> }) {
  const { val_loss: losses } = report
  const [picked, pick] = useState(0)
  if (!losses.length) return <p className="message">Кривая валидации пуста.</p>
  const active = Math.min(picked, losses.length - 1)
  const left = 50
  const right = 566
  const top = 20
  const bottom = 212
  const low = Math.min(...losses)
  const high = Math.max(...losses)
  const pad = Math.max(.02, (high - low) * .12)
  const min = low - pad
  const max = high + pad
  const span = max - min || 1
  const X = (index: number) =>
    left + (losses.length === 1 ? 0 : (index / (losses.length - 1)) * (right - left))
  const Y = (value: number) => top + ((max - value) / span) * (bottom - top)
  const line = losses.map((value, index) => `${X(index).toFixed(1)},${Y(value).toFixed(1)}`).join(' ')
  const area = `${line} ${X(losses.length - 1).toFixed(1)},${bottom} ${X(0).toFixed(1)},${bottom}`
  const ticks = [high, low]
  return (
    <div className="opt-grid">
      <div className="opt-visual">
        <div className="opt-readout top" aria-live="polite">
          <span className="opt-chip">Эпоха {active + 1}</span>
          <span>
            val_loss = <b>{num(losses[active], 4)}</b>
          </span>
          <span className="opt-patience">patience = {report.patience}</span>
        </div>
        <svg
          className="opt-chart"
          viewBox="0 0 600 252"
          role="img"
          aria-label={`Кривая val_loss по эпохам: ${losses
            .map((value, index) => `эпоха ${index + 1}: ${num(value)}`)
            .join(', ')}`}
        >
          <defs>
            <linearGradient id="opt-loss-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#6847ee" stopOpacity=".18" />
              <stop offset="100%" stopColor="#6847ee" stopOpacity=".01" />
            </linearGradient>
          </defs>
          {[top, (top + bottom) / 2, bottom].map((y) => (
            <line key={y} x1={left} x2={right} y1={y} y2={y} className="opt-grid-line" />
          ))}
          {ticks.map((value) => (
            <text key={value} x={left - 9} y={Y(value) + 3.5} textAnchor="end" className="opt-axis-text">
              {num(value, 2)}
            </text>
          ))}
          <polygon points={area} fill="url(#opt-loss-fill)" />
          <polyline points={line} className="opt-line" />
          {losses.map((value, index) => (
            <g key={index}>
              <circle
                cx={X(index)}
                cy={Y(value)}
                r={index === active ? 6 : 3.6}
                className={index === active ? 'opt-dot active' : 'opt-dot'}
              />
              <text x={X(index)} y={bottom + 22} textAnchor="middle" className="opt-axis-text">
                {index + 1}
              </text>
              <rect
                x={X(index) - (losses.length > 10 ? 20 : 26)}
                y={top - 6}
                width={losses.length > 10 ? 40 : 52}
                height={bottom - top + 12}
                className="opt-hit"
                onClick={() => pick(index)}
              />
            </g>
          ))}
          <text x={(left + right) / 2} y={248} textAnchor="middle" className="opt-axis-title">
            эпоха
          </text>
        </svg>
      </div>
      <div className="opt-table-wrap">
        <table className="opt-table" aria-label="val_loss по эпохам">
          <thead>
            <tr>
              <th scope="col">Эпоха</th>
              <th scope="col">val_loss</th>
            </tr>
          </thead>
          <tbody>
            {losses.map((value, index) => (
              <tr
                key={index}
                className={index === active ? 'selected' : undefined}
                onClick={() => pick(index)}
              >
                <th scope="row">
                  <button
                    type="button"
                    className="opt-step-button"
                    aria-label={`Эпоха ${index + 1}`}
                    aria-pressed={index === active}
                    onClick={(event) => {
                      event.stopPropagation()
                      pick(index)
                    }}
                  >
                    {index + 1}
                  </button>
                </th>
                <td>{num(value, 4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function meta(report: OptimizationReport) {
  if (report.task === 'inertia')
    return `Чаша (x² + y²)/2 · momentum · lr = ${short(report.rate)} · momentum = ${short(report.momentum)} · ${report.steps} шагов`
  if (report.task === 'decay')
    return `StepLR · lr₀ = ${short(report.rate)} · gamma = ${short(report.gamma)} · step_size = ${report.step_size} · нужная эпоха ${report.epoch}`
  return `Ранняя остановка · val_loss по эпохам · patience = ${report.patience}`
}

export function OptimizationExercise({
  run,
  report,
}: {
  run: { title: string }
  report: OptimizationReport
}) {
  const [code, show] = useState(false)
  const inertia = report.task === 'inertia'
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-opt">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href={inertia ? '#lab/l07' : '#lab/l07/training'}>
            <FlaskConical size={15} />
            {inertia ? 'Лаборатория L07' : 'Режимы обучения L07'}
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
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
          {report.task === 'inertia' ? (
            <InertiaView report={report} />
          ) : report.task === 'decay' ? (
            <DecayView report={report} />
          ) : (
            <StoppingView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
