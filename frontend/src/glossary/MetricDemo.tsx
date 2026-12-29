import { useState } from 'react'
import { RotateCcw } from 'lucide-react'
import './metric-demo.css'

const classificationIds = ['accuracy', 'precision', 'recall', 'f1', 'confusion-matrix']
const regressionIds = ['mae', 'mse', 'rmse', 'r2']
const activeNames: Record<string, string> = {
  accuracy: 'Accuracy — доля верных ответов',
  precision: 'Precision — точность положительного класса',
  recall: 'Recall — полнота положительного класса',
  f1: 'F1 положительного класса',
  'confusion-matrix': 'Матрица ошибок 2×2',
  mae: 'MAE — средняя абсолютная ошибка',
  mse: 'MSE — средняя квадратная ошибка',
  rmse: 'RMSE — корень из MSE',
  r2: 'R² — коэффициент детерминации',
}

const countDefaults = { tp: '42', fp: '8', fn: '13', tn: '37' }
const facts = [10, 20, 30]
const forecastDefaults = ['12', '17', '33']

const fmt = (value: number, digits = 1) => value.toFixed(digits).replace('.', ',')
const percent = (value: number) => `${fmt(value * 100, 1)}%`
const signed = (value: number) => `${value > 0 ? '+' : ''}${fmt(value, 2).replace('-', '−')}`
function forecast(value: string) {
  if (!/^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)$/.test(value.trim())) return null
  const n = Number(value.replace(',', '.'))
  return Math.abs(n) <= 1e6 ? n : null
}

function Head({ title, id, reset }: { title: string; id: string; reset: () => void }) {
  return (
    <div className="metric-demo-head">
      <span className="metric-demo-title">
        <strong>{title}</strong>
        <small>{activeNames[id]}</small>
      </span>
      <button type="button" className="metric-demo-reset" onClick={reset} title="Вернуть пример по умолчанию">
        <RotateCcw size={14} /> Сбросить
      </button>
    </div>
  )
}

function CountCell({
  code,
  text,
  title,
  value,
  miss,
  change,
}: {
  code: string
  text: string
  title: string
  value: string
  miss?: boolean
  change: (value: string) => void
}) {
  return (
    <label className={`metric-demo-cell${miss ? ' is-miss' : ''}`} title={title}>
      <input
        value={value}
        inputMode="numeric"
        autoComplete="off"
        aria-label={title}
        onChange={(e) => {
          if (/^\d{0,3}$/.test(e.target.value)) change(e.target.value)
        }}
        onBlur={() => change(String(Number(value)))}
      />
      <span>
        <b>{code}</b> {text}
      </span>
    </label>
  )
}

function ClassificationDemo({ id }: { id: string }) {
  const [cells, setCells] = useState({ ...countDefaults })
  const tp = Number(cells.tp)
  const fp = Number(cells.fp)
  const fn = Number(cells.fn)
  const tn = Number(cells.tn)

  const total = tp + fp + fn + tn
  const accuracy = total > 0 ? (tp + tn) / total : null
  const precision = tp + fp > 0 ? tp / (tp + fp) : null
  const recall = tp + fn > 0 ? tp / (tp + fn) : null
  const f1 = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : null
  const negativeF1 = 2 * tn + fn + fp > 0 ? (2 * tn) / (2 * tn + fn + fp) : null
  const macro = f1 !== null && negativeF1 !== null ? (f1 + negativeF1) / 2 : null
  const macroNote =
    f1 === null
      ? 'F1 «+» не определён, поэтому macro тоже.'
      : 'F1 класса «−» не определён: нет ни фактических, ни предсказанных «−».'

  const metrics = [
    {
      key: 'accuracy',
      name: 'Accuracy',
      hint: 'доля верных',
      value: accuracy,
      formula: '(TP + TN) / N',
      note: 'Нет наблюдений: все четыре ячейки равны нулю.',
    },
    {
      key: 'precision',
      name: 'Precision',
      hint: 'точность «+»',
      value: precision,
      formula: 'TP / (TP + FP)',
      note: 'Нет предсказанных «+»: TP + FP = 0.',
    },
    {
      key: 'recall',
      name: 'Recall',
      hint: 'полнота «+»',
      value: recall,
      formula: 'TP / (TP + FN)',
      note: 'Нет фактических «+»: TP + FN = 0.',
    },
    {
      key: 'f1',
      name: 'F1 «+»',
      hint: 'положительный класс',
      value: f1,
      formula: '2·TP / (2·TP + FP + FN)',
      note: 'F1 не определён: TP + FP + FN = 0.',
    },
    {
      key: 'macro',
      name: 'F1 macro',
      hint: 'среднее по двум классам',
      value: macro,
      formula: '(F1 «+» + F1 «−») / 2',
      note: macroNote,
    },
  ]

  return (
    <div className="metric-demo">
      <Head title="Матрица ошибок и метрики" id={id} reset={() => setCells({ ...countDefaults })} />

      <div className={`metric-demo-matrix${id === 'confusion-matrix' ? ' is-active' : ''}`}>
        <span className="metric-demo-corner" aria-hidden="true" />
        <span className="metric-demo-axis metric-demo-axis-col">Прогноз «+»</span>
        <span className="metric-demo-axis metric-demo-axis-col">Прогноз «−»</span>

        <span className="metric-demo-axis">Факт «+»</span>
        <CountCell
          code="TP"
          text="верно «+»"
          title="TP: факт «+», прогноз «+» — верно найденный положительный"
          value={cells.tp}
          change={(v) => setCells((c) => ({ ...c, tp: v }))}
        />
        <CountCell
          code="FN"
          text="пропуск «+»"
          title="FN: факт «+», прогноз «−» — пропущенный положительный"
          value={cells.fn}
          miss
          change={(v) => setCells((c) => ({ ...c, fn: v }))}
        />

        <span className="metric-demo-axis">Факт «−»</span>
        <CountCell
          code="FP"
          text="ложный «+»"
          title="FP: факт «−», прогноз «+» — ложная тревога"
          value={cells.fp}
          miss
          change={(v) => setCells((c) => ({ ...c, fp: v }))}
        />
        <CountCell
          code="TN"
          text="верно «−»"
          title="TN: факт «−», прогноз «−» — верно найденный отрицательный"
          value={cells.tn}
          change={(v) => setCells((c) => ({ ...c, tn: v }))}
        />
      </div>

      <p className="metric-demo-legend">
        Меняйте числа от 0 до 999. Строки — факт, столбцы — прогноз. N — сумма всех четырёх чисел.
      </p>

      <div className="metric-demo-metrics" aria-live="polite">
        {metrics.map((m) => (
          <div className={`metric-demo-metric${m.key === id ? ' is-active' : ''}`} key={m.key}>
            <span className="metric-demo-name">
              {m.name}
              <small>{m.hint}</small>
            </span>
            <b className={`metric-demo-value${m.value === null ? ' is-empty' : ''}`}>
              {m.value === null ? '—' : percent(m.value)}
            </b>
            <small className="metric-demo-formula">{m.value === null ? m.note : m.formula}</small>
          </div>
        ))}
      </div>

      <p className="metric-demo-hint">
        <b>F1 «+»</b> оценивает только положительный класс. <b>F1 macro</b> — среднее F1 классов «+» и «−» с
        равными весами. Поэтому редкий класс влияет на итог так же сильно, как частый.
      </p>
    </div>
  )
}

function RegressionDemo({ id }: { id: string }) {
  const [forecasts, setForecasts] = useState([...forecastDefaults])
  const values = forecasts.map(forecast)
  const valid = values.every((v) => v !== null)
  const errors = facts.map((fact, i) => (values[i] ?? fact) - fact)
  const mae = errors.reduce((sum, e) => sum + Math.abs(e), 0) / facts.length
  const mse = errors.reduce((sum, e) => sum + e * e, 0) / facts.length
  const rmse = Math.sqrt(mse)
  const mean = facts.reduce((sum, fact) => sum + fact, 0) / facts.length
  const sst = facts.reduce((sum, fact) => sum + (fact - mean) ** 2, 0)
  const sse = errors.reduce((sum, e) => sum + e * e, 0)
  const r2 = sst > 0 ? 1 - sse / sst : null

  const metrics = [
    {
      key: 'mae',
      name: 'MAE',
      hint: 'средняя |ошибка|',
      value: mae,
      formula: 'Σ|y − ŷ| / n',
      note: '',
    },
    {
      key: 'mse',
      name: 'MSE',
      hint: 'средний квадрат',
      value: mse,
      formula: 'Σ(y − ŷ)² / n',
      note: '',
    },
    {
      key: 'rmse',
      name: 'RMSE',
      hint: 'корень из MSE',
      value: rmse,
      formula: '√MSE',
      note: '',
    },
    {
      key: 'r2',
      name: 'R²',
      hint: 'доля объяснённого разброса',
      value: r2,
      formula: '1 − SSE / SST',
      note: 'R² не определён: фактические значения не различаются (SST = 0).',
    },
  ]

  return (
    <div className="metric-demo">
      <Head title="Регрессия: три наблюдения" id={id} reset={() => setForecasts([...forecastDefaults])} />

      <div className="metric-demo-table">
        <div className="metric-demo-line metric-demo-line-head">
          <span>Факт</span>
          <span>Прогноз</span>
          <span>Ошибка</span>
        </div>
        {facts.map((fact, i) => (
          <div className="metric-demo-line" key={fact}>
            <span className="metric-demo-fact">{fact}</span>
            <input
              value={forecasts[i]}
              inputMode="decimal"
              autoComplete="off"
              aria-invalid={values[i] === null}
              aria-label={`Прогноз для фактического значения ${fact}`}
              onChange={(e) => setForecasts(forecasts.map((value, j) => (j === i ? e.target.value : value)))}
            />
            <span className="metric-demo-error">{values[i] === null ? '—' : signed(errors[i])}</span>
          </div>
        ))}
      </div>

      {!valid && (
        <p className="metric-demo-hint" role="alert">
          Введите прогнозы от −1 000 000 до 1 000 000. Для дробей подойдут запятая и точка.
        </p>
      )}
      <div className="metric-demo-metrics" aria-live="polite">
        {metrics.map((m) => (
          <div className={`metric-demo-metric${m.key === id ? ' is-active' : ''}`} key={m.key}>
            <span className="metric-demo-name">
              {m.name}
              <small>{m.hint}</small>
            </span>
            <b className={`metric-demo-value${!valid || m.value === null ? ' is-empty' : ''}`}>
              {!valid || m.value === null ? '—' : fmt(m.value, 3)}
            </b>
            <small className="metric-demo-formula">{m.value === null ? m.note : m.formula}</small>
          </div>
        ))}
      </div>

      <p className="metric-demo-hint">
        Ошибка — это «прогноз минус факт». MAE и RMSE измеряют её в единицах цели, MSE — в квадратных. R²
        сравнивает квадраты ошибок с разбросом фактов: 1 — идеально, 0 — уровень среднего, меньше 0 — хуже
        среднего.
      </p>
    </div>
  )
}

export function MetricDemo({ id }: { id: string }) {
  if (classificationIds.includes(id)) return <ClassificationDemo id={id} />
  if (regressionIds.includes(id)) return <RegressionDemo id={id} />
  return null
}
