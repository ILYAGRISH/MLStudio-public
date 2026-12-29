import { Activity, CircleCheck, Target } from 'lucide-react'
import { number, percent, type Scores } from './api'
import { TermHelp } from './glossary/TermHelp'

export function Metrics({ scores }: { scores: Scores }) {
  if ('mae' in scores) {
    const { r2, mae, rmse } = scores
    return (
      <div className="scores">
        <div
          className="panel score"
          title="Доля объяснённой дисперсии на тесте. Не определена для постоянной цели."
        >
          <span>
            <Target />
          </span>
          <div>
            <small>
              <TermHelp id="r2" label="R²" />
            </small>
            <strong>{number(r2)}</strong>
          </div>
        </div>
        <div className="panel score" title="Средняя абсолютная ошибка на тесте">
          <span>
            <Activity />
          </span>
          <div>
            <small>
              <TermHelp id="mae" label="MAE" />
            </small>
            <strong>{number(mae)}</strong>
          </div>
        </div>
        <div className="panel score" title="Корень из средней квадратичной ошибки на тесте">
          <span>
            <CircleCheck />
          </span>
          <div>
            <small>
              <TermHelp id="rmse" label="RMSE" />
            </small>
            <strong>{number(rmse)}</strong>
          </div>
        </div>
      </div>
    )
  }
  const { accuracy, f1, correct, total } = scores
  return (
    <div className="scores">
      <div className="panel score">
        <span>
          <Target />
        </span>
        <div>
          <small>
            <TermHelp id="accuracy" label="Accuracy" />
          </small>
          <strong>{percent(accuracy)}</strong>
        </div>
      </div>
      <div className="panel score">
        <span>
          <Activity />
        </span>
        <div>
          <small>
            <TermHelp id="f1" label="F1 macro" />
          </small>
          <strong>{f1.toFixed(3).replace('.', ',')}</strong>
        </div>
      </div>
      <div className="panel score">
        <span>
          <CircleCheck />
        </span>
        <div>
          <small>Верных ответов</small>
          <strong>
            {correct} <i>/ {total}</i>
          </strong>
        </div>
      </div>
    </div>
  )
}
