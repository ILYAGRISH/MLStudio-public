import { useEffect, useMemo, useState } from 'react'
import { number } from './api'
import './predictionPreview.css'

type PreviewRow = {
  row: number
  actual: string | number
  prediction: string | number
}

type Props = {
  report: {
    scores: { total: number }
    preview: PreviewRow[]
  }
  classifier: boolean
  explain: (row: number) => void
}

const isError = (row: PreviewRow) => row.actual !== row.prediction
const absoluteError = (row: PreviewRow) => Math.abs(Number(row.actual) - Number(row.prediction))

export default function PredictionPreview({ report, classifier, explain }: Props) {
  const [onlyErrors, setOnlyErrors] = useState(false)
  const [sortByError, setSortByError] = useState(false)

  useEffect(() => {
    setOnlyErrors(false)
    setSortByError(false)
  }, [report])

  const errorCount = useMemo(() => report.preview.filter(isError).length, [report.preview])
  const rows = useMemo(() => {
    if (classifier && onlyErrors) return report.preview.filter(isError)
    if (!classifier && sortByError) {
      return [...report.preview].sort((a, b) => absoluteError(b) - absoluteError(a))
    }
    return report.preview
  }, [report.preview, classifier, onlyErrors, sortByError])

  const empty = classifier && onlyErrors && errorCount === 0
    ? 'Среди доступных строк ошибок нет.'
    : 'Нет строк для отображения.'
  const limited = report.preview.length < report.scores.total
  const filteredCaption = classifier && onlyErrors

  return (
    <div className="prediction-preview">
      <div className="prediction-preview-head">
        <p className="prediction-preview-note">
          {filteredCaption ? (
            <>
              Ошибок среди доступных строк: {errorCount} из {report.preview.length}. Всего в тесте:{' '}
              {report.scores.total}.
              {limited && ` Доступны первые ${report.preview.length} из ${report.scores.total} тестовых строк.`}{' '}
              Метрики рассчитаны на всём тесте.
            </>
          ) : (
            <>
              Показано {report.preview.length} из {report.scores.total} тестовых строк (доступно до 50). Метрики выше
              рассчитаны на всём тесте.
            </>
          )}
        </p>
        <div className="prediction-preview-controls">
          {classifier ? (
            <label className="prediction-preview-option">
              <input
                type="checkbox"
                checked={onlyErrors}
                onChange={(event) => setOnlyErrors(event.target.checked)}
              />
              <span>Только ошибки</span>
              <span className="prediction-preview-count">
                {errorCount} из {report.preview.length}
              </span>
            </label>
          ) : (
            <label className="prediction-preview-option">
              <input
                type="checkbox"
                checked={sortByError}
                onChange={(event) => setSortByError(event.target.checked)}
              />
              <span>По убыванию |Δ|</span>
            </label>
          )}
        </div>
      </div>
      {rows.length ? (
        <div className="scroll prediction-preview-scroll">
          <table>
            <thead>
              <tr>
                <th>№ записи</th>
                <th>Факт</th>
                <th>Прогноз</th>
                <th>{classifier ? 'Результат' : 'Ошибка |Δ|'}</th>
                <th>Разбор</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ row, actual, prediction }) => (
                <tr key={row}>
                  <td>{row}</td>
                  <td>{actual}</td>
                  <td>{classifier ? prediction : number(+prediction)}</td>
                  <td>
                    {classifier ? (
                      <span className={actual === prediction ? 'correct' : 'incorrect'}>
                        {actual === prediction ? 'Верно' : 'Ошибка'}
                      </span>
                    ) : (
                      number(Math.abs(+actual - +prediction))
                    )}
                  </td>
                  <td>
                    <button className="link" onClick={() => explain(row)}>
                      SHAP
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="prediction-preview-empty" role="status">{empty}</p>
      )}
    </div>
  )
}
