import { useState } from 'react'
import { BarChart3, ChevronDown, Trophy } from 'lucide-react'
import { metricNames, number, tableName, type Estimator, type TableConfig } from './api'
import './comparison.css'

export type Comparison = {
  winner: Estimator
  ranking: {
    estimator: Estimator
    mean: number
    std: number
    values: number[]
    seconds: number
    params: Record<string, unknown>
  }[]
  importance: { name: string; value: number; std: number }[]
  sample: number
  seconds: number
  versions: Record<string, string>
  data_hash: string
}

const fixed = (n: number) => n.toFixed(3).replace('.', ',')

export function Ranking({
  data,
  cfg,
  train,
  test,
  configure,
}: {
  data: Comparison
  cfg: TableConfig
  train: number
  test: number
  configure?: (estimator: Estimator) => void
}) {
  const [expanded, expand] = useState<Estimator>()
  const options = cfg.comparison!
  const metric = metricNames[options.metric]
  const classification = cfg.task === 'classification'
  const format = (v: number) =>
    Math.abs(v) >= 1e6 || (v !== 0 && Math.abs(v) < 0.001)
      ? v.toExponential(2).replace('.', ',')
      : classification
        ? fixed(v)
        : number(v)
  const baseline = data.ranking.find((row) => row.estimator === 'baseline')!
  const gain = (data.ranking[0].mean - baseline.mean) * (classification ? 1 : -1)
  const ceiling = Math.max(...data.importance.map((r) => Math.abs(r.value)), 1e-12)
  const name = (estimator: Estimator) => tableName({ ...cfg, estimator })
  const explanations: Record<Estimator, string> = {
    baseline: classification
      ? 'Для всех строк выбирает самый частый класс в обучении.'
      : 'Для всех строк предсказывает среднее значение цели в обучении.',
    linear: classification
      ? 'Оценивает вероятность класса по взвешенной сумме признаков.'
      : 'Подбирает веса признаков так, чтобы уменьшить сумму квадратов ошибок.',
    tree: `Делит строки по порогам признаков. Глубина дерева ограничена: ${cfg.depth}.`,
    forest: `Объединяет прогнозы 100 деревьев, обученных на случайных выборках. Максимальная глубина: ${cfg.depth}.`,
    boost:
      'Последовательно строит деревья глубины до 3. На каждом из 100 шагов корректирует прогноз предыдущих шагов.',
  }
  return (
    <>
      <div className="comparison-grid">
        <section className="panel leaders">
          <div className="panel-head">
            <Trophy size={18} />
            <h2>Рейтинг моделей</h2>
            <span className="badge">
              {metric} {classification ? '↑' : '↓'}
            </span>
          </div>
          <p>
            Обучение: {train} строк · {options.folds} разбиений · {classification ? 'выше' : 'ниже'} — лучше
          </p>
          <div className="rank-line rank-titles">
            <span>Модель</span>
            <span>Среднее</span>
            <span>± σ</span>
            <span>Время</span>
          </div>
          {data.ranking.map((row, i) => (
            <div key={row.estimator}>
              <button
                className={'rank-line ' + (i === 0 ? 'winner' : '')}
                aria-expanded={expanded === row.estimator}
                onClick={() => expand(expanded === row.estimator ? undefined : row.estimator)}
              >
                <span>
                  <b>{i + 1}</b>
                  {name(row.estimator)} <ChevronDown size={13} />
                </span>
                <strong>{format(row.mean)}</strong>
                <span>± {format(row.std)}</span>
                <span>{number(+row.seconds.toFixed(2))} с</span>
              </button>
              {expanded === row.estimator && (
                <div className="fold-detail">
                  <p>{explanations[row.estimator]}</p>
                  <b>{metric} по разбиениям</b>
                  <div>
                    {row.values.map((v, j) => (
                      <span key={j}>
                        {j + 1}: {format(v)}
                      </span>
                    ))}
                  </div>
                  <details>
                    <summary>Параметры модели</summary>
                    <pre>{JSON.stringify(row.params, null, 2)}</pre>
                  </details>
                  {configure && (
                    <button className="link" onClick={() => configure(row.estimator)}>
                      Настроить отдельно →
                    </button>
                  )}
                </div>
              )}
            </div>
          ))}
          <div className="rank-note">
            {gain > 0 ? (
              <>
                По сравнению с базовой моделью «{name('baseline')}» средний {metric}{' '}
                {classification ? 'выше' : 'ниже'} на <b>{format(gain)}</b>.
              </>
            ) : (
              <>На этих разбиениях ни одна модель не превзошла базовую.</>
            )}{' '}
            σ показывает разброс между разбиениями. Нажмите на строку, чтобы увидеть все оценки.
          </div>
        </section>
        <section className="panel importance">
          <div className="panel-head">
            <BarChart3 size={19} />
            <h2>Важность признаков</h2>
          </div>
          <p>Ухудшение {metric} при перемешивании одного столбца</p>
          <div className="weights">
            {data.importance.map((row) => (
              <div
                className="weight"
                key={row.name}
                title={`${row.name}: ${format(row.value)} ± ${format(row.std)}`}
              >
                <div className="row spread">
                  <span>{row.name}</span>
                  <b>{format(row.value)}</b>
                </div>
                <div>
                  <i
                    className={row.value < 0 ? 'negative' : ''}
                    style={{ width: (Math.abs(row.value) / ceiling) * 100 + '%' }}
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="rank-note">
            После выбора модели: {data.sample} строк теста, 3 повтора. Отрицательное значение означает, что
            перемешивание улучшило результат.
          </div>
        </section>
      </div>
      <details className="panel run-info">
        <summary>
          Данные и воспроизводимость · seed {cfg.seed} · {number(+data.seconds.toFixed(2))} с
        </summary>
        <p>
          Цель: {cfg.target}. Признаки: {cfg.features.join(', ')}.
        </p>
        <p>
          {classification ? 'StratifiedKFold' : 'KFold'} · Общие разбиения для всех моделей. Подготовка
          признаков обучалась заново внутри каждого разбиения. Тест ({test} строк) не участвовал в выборе.
        </p>
        <p>
          {Object.entries(data.versions)
            .map(([k, v]) => `${k} ${v}`)
            .join(' · ')}
        </p>
        <p>SHA-256 таблицы: {data.data_hash}</p>
      </details>
    </>
  )
}
