import { useEffect, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  CircleCheck,
  Code2,
  FlaskConical,
  Lightbulb,
  ListChecks,
} from 'lucide-react'
import { api, number, percent, type Config, type Result } from './api'
import { Chart } from './Chart'
import { Cloud, Findings, type Report } from './Exploration'
import { OptimizationExercise, type OptimizationReport } from './OptimizationExercise'
import { ArchitectureExercise, type ArchitectureReport } from './ArchitectureExercise'
import { RecurrentExercise, type RecurrentReport } from './RecurrentExercise'
import { TransformerExercise, type TransformerReport } from './TransformerExercise'
import { SegmentationExercise, type SegmentationReport } from './SegmentationExercise'
import { RepresentationExercise, type RepresentationReport } from './RepresentationExercise'
import './exercises.css'

type Progress = { attempts: number; solved: boolean; answer: string }
type Item = { id: string; title: string; lecture: number; chapter: number; progress: Progress | null }
type Feedback = { correct: boolean; message: string; progress: Progress }
type MnistEpoch = {
  epoch: number
  train_loss: number
  val_loss: number
  train_accuracy: number
  val_accuracy: number
  seconds: number
}
type MnistReport = {
  kind: 'mnist'
  task: 'parameters' | 'validation' | 'digit'
  hidden: number
  history: MnistEpoch[]
  sample: { pixels: string; actual: number; probabilities: number[] }
  code: string
}
type ExerciseReport =
  | Report
  | Result
  | MnistReport
  | ConvolutionReport
  | OptimizationReport
  | ArchitectureReport
  | RecurrentReport
  | TransformerReport
  | SegmentationReport
  | RepresentationReport
  | {kind:'generative'; labels:string[]; values:number[]; code:string}
type ConvolutionWindow = { row: number; col: number; size: number }
type ConvolutionReport = {
  kind: 'convolution'
  task: 'convsum' | 'stride' | 'pooling'
  image: number[][]
  kernel: number[][] | null
  window: ConvolutionWindow | null
  stride: number
  padding: number
  code: string
}
type Exercise = Omit<Item, 'progress'> & {
  question: string
  options: string[]
  hint: string
  runs: { title: string; config: Config | { method: string; dataset?: string }; tab?: string }[]
  reports: ExerciseReport[]
  feedback: Feedback | null
}
const path = '#course/exercises/'
const lectureLabel = (n: number) => `L${String(n).padStart(2, '0')}`
const topics: Record<number, string> = {
  1: 'Метрики и k-NN',
  2: 'Линейные модели',
  3: 'Деревья решений',
  4: 'Анализ данных',
  5: 'Нейросети',
  6: 'Свёрточные сети',
  7: 'Оптимизация и режимы',
  8: 'Архитектуры CNN',
  9: 'Рекуррентные сети',
  10: 'Трансформеры',
  11: 'Сегментация и детекция',
  12: 'Обучение представлений',
  13: 'Генеративные модели',
  14: 'Объяснимость моделей',
  15: 'Обучение с подкреплением',
}
const unfinished = (items: Item[]) => items.find((item) => !item.progress?.solved)
const solved = (items: Item[]) => items.filter((item) => item.progress?.solved).length
const resume = (items: Item[]) => unfinished(items) ?? items[0]

function useExercises() {
  const [items, setItems] = useState<Item[]>([])
  const [error, fail] = useState('')
  useEffect(() => {
    api<Item[]>('exercises')
      .then(setItems)
      .catch((e) => fail(e.message))
  }, [])
  return { items, setItems, error }
}

function Meter({ items }: { items: Item[] }) {
  const done = solved(items)
  return (
    <div className="exercise-meter">
      <span>
        Решено: {done} из {items.length}
      </span>
      <progress aria-label="Решено упражнений" value={done} max={items.length} />
    </div>
  )
}

export function ExerciseLink() {
  const { items, error } = useExercises()
  if (error) return <p className="message error">Не удалось загрузить упражнения: {error}</p>
  if (!items.length) return null
  const next = unfinished(items)
  return (
    <a className="panel exercise-link" href={path + (next ?? items[0]).id}>
      <ListChecks size={23} />
      <div className="grow">
        <h3>Упражнения · L01–{lectureLabel(Math.max(...items.map(item => item.lecture)))}</h3>
        <small>{next ? `${lectureLabel(next.lecture)} · ${next.title}` : 'Все задания решены'}</small>
      </div>
      <Meter items={items} />
      <b>
        {!next ? 'Повторить' : items.some((i) => i.progress) ? 'Продолжить' : 'Начать'}{' '}
        <ArrowRight size={16} />
      </b>
    </a>
  )
}

function ExerciseNavigation({ items, lecture, active }: { items: Item[]; lecture: number; active?: string }) {
  const lectures = [...new Set(items.map((item) => item.lecture))]
  const current = items.filter((item) => item.lecture === lecture)
  return (
    <>
      <div role="navigation" className="exercise-lectures" aria-label="Упражнения по лекциям">
        {lectures.map((n) => {
          const group = items.filter((item) => item.lecture === n)
          return (
            <a key={n} href={path + resume(group).id} aria-current={lecture === n ? 'page' : undefined}>
              <b>{lectureLabel(n)}</b> <span>{topics[n]}</span>
              <small aria-label={`Решено ${solved(group)} из ${group.length}`}>
                {solved(group)}/{group.length}
              </small>
            </a>
          )
        })}
      </div>
      <div role="navigation" className="exercise-steps" aria-label="Задания лекции">
        {current.map((item, i) => (
          <a key={item.id} href={path + item.id} aria-current={active === item.id ? 'step' : undefined}>
            {item.progress?.solved ? <CircleCheck size={17} aria-label="Решено" /> : <b>{i + 1}</b>}
            {item.title}
          </a>
        ))}
      </div>
    </>
  )
}

function LabSummary({ report }: { report: Result }) {
  const scores = report.scores
  const metrics =
    'accuracy' in scores
      ? [
          ['Верно на тесте', `${scores.correct} из ${scores.total}`],
          ['Accuracy · обучение', percent(scores.train_accuracy)],
          ['Accuracy · тест', percent(scores.accuracy)],
        ]
      : [
          ['MAE · тест', number(scores.mae)],
          ['RMSE · тест', number(scores.rmse)],
          ['R² · тест', number(scores.r2)],
        ]
  return (
    <div className="exercise-metrics">
      {metrics.map(([label, value]) => (
        <div key={label}>
          <small>{label}</small>
          <b>{value}</b>
        </div>
      ))}
    </div>
  )
}

const isMnistReport = (report: ExerciseReport): report is MnistReport =>
  'kind' in report && report.kind === 'mnist'
const decimal = (value: number, digits: number) =>
  Number.isFinite(value) ? value.toFixed(digits).replace('.', ',') : '—'
const accuracy = (value: number) => (Number.isFinite(value) ? decimal(value * 100, 2) + '%' : '—')

function ParameterScheme({ hidden }: { hidden: number }) {
  return (
    <div className="mnist-parameters">
      <div
        className="mnist-flow"
        role="group"
        aria-label={`Схема сети: 784 входа, скрытый слой из ${hidden} нейронов с ReLU и 10 выходов`}
      >
        <div className="mnist-layer">
          <small>Вход</small>
          <strong>784</strong>
          <span>пикселя · 28×28</span>
        </div>
        <div className="mnist-arrow" aria-hidden="true">
          <ArrowRight size={19} />
          <span>веса</span>
        </div>
        <div className="mnist-layer mnist-hidden">
          <small>Скрытый слой</small>
          <strong>{hidden}</strong>
          <span>нейронов · ReLU</span>
        </div>
        <div className="mnist-arrow" aria-hidden="true">
          <ArrowRight size={19} />
          <span>веса</span>
        </div>
        <div className="mnist-layer">
          <small>Выход</small>
          <strong>10</strong>
          <span>оценок классов</span>
        </div>
      </div>
      <div className="mnist-bias">
        <b>Смещение (bias).</b> Каждый нейрон скрытого и выходного слоя умножает входы на свои веса,
        складывает результаты и прибавляет собственное смещение — bias. Это отдельный обучаемый параметр
        у каждого нейрона, поэтому кроме весов связей нужно учесть и смещения.
      </div>
    </div>
  )
}

function EpochHistory({ history }: { history: MnistEpoch[] }) {
  const [picked, pick] = useState(() => Math.max(0, history.length - 1))
  if (!history.length) return <p className="message">История обучения пуста.</p>
  const active = Math.min(picked, history.length - 1)
  const point = history[active]
  return (
    <div className="mnist-history">
      <p className="mnist-lead">Выберите эпоху в таблице, чтобы изучить её показатели.</p>
      <div className="mnist-table-wrap">
        <table className="mnist-table" aria-label="Метрики обучения и валидации по эпохам">
          <thead>
            <tr>
              <th scope="col">Эпоха</th>
              <th scope="col">Потеря · обучение</th>
              <th scope="col">Потеря · валидация</th>
              <th scope="col">Точность · обучение</th>
              <th scope="col">Точность · валидация</th>
            </tr>
          </thead>
          <tbody>
            {history.map((row, i) => (
              <tr
                key={row.epoch}
                className={i === active ? 'selected' : undefined}
                onClick={() => pick(i)}
              >
                <th scope="row">
                  <button
                    type="button"
                    className="mnist-epoch"
                    aria-label={`Эпоха ${row.epoch}`}
                    aria-pressed={i === active}
                    onClick={(event) => {
                      event.stopPropagation()
                      pick(i)
                    }}
                  >
                    {row.epoch}
                  </button>
                </th>
                <td>{decimal(row.train_loss, 4)}</td>
                <td>{decimal(row.val_loss, 4)}</td>
                <td>{accuracy(row.train_accuracy)}</td>
                <td>{accuracy(row.val_accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mnist-epoch-card" aria-live="polite">
        <div className="mnist-epoch-head">
          <b>Эпоха {point.epoch}</b>
          <small>Время: {decimal(point.seconds, 2)} с</small>
        </div>
        <dl className="mnist-metrics">
          <div>
            <dt>Потеря · обучение</dt>
            <dd>{decimal(point.train_loss, 4)}</dd>
          </div>
          <div>
            <dt>Потеря · валидация</dt>
            <dd>{decimal(point.val_loss, 4)}</dd>
          </div>
          <div>
            <dt>Точность · обучение</dt>
            <dd>{accuracy(point.train_accuracy)}</dd>
          </div>
          <div>
            <dt>Точность · валидация</dt>
            <dd>{accuracy(point.val_accuracy)}</dd>
          </div>
        </dl>
      </div>
    </div>
  )
}

function DigitSample({ sample }: { sample: MnistReport['sample'] }) {
  return (
    <div className="mnist-digit">
      <figure className="mnist-sample">
        <img
          src={`data:image/png;base64,${sample.pixels}`}
          alt="Рукописная цифра из MNIST"
          width={144}
          height={144}
        />
        <figcaption>Изображение 28×28 пикселей</figcaption>
      </figure>
      <div className="mnist-probs">
        <p className="mnist-lead">Вероятности, которые сеть приписала каждой цифре:</p>
        <div className="mnist-bars">
          {sample.probabilities.map((value, digit) => {
            const width = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0)) * 100
            return (
              <div className="mnist-bar-row" key={digit}>
                <span className="mnist-digit-label">{digit}</span>
                <div className="mnist-bar-track" aria-hidden="true">
                  <i style={{ width: `${width}%` }} />
                </div>
                <b>{percent(value)}</b>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}

function MnistExperiment({ run, report }: { run: Exercise['runs'][number]; report: MnistReport }) {
  const [code, show] = useState(false)
  return (
    <section className="panel exercise-experiment exercise-mnist">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href="#lab/l05">
            <FlaskConical size={15} />
            Лаборатория L05
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">
        Учебный запуск MNIST · 50 000 для обучения, 10 000 для валидации
      </p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'parameters' ? (
            <ParameterScheme hidden={report.hidden} />
          ) : report.task === 'validation' ? (
            <EpochHistory history={report.history} />
          ) : (
            <DigitSample sample={report.sample} />
          )}
        </div>
      )}
    </section>
  )
}

const isConvolutionReport = (report: ExerciseReport): report is ConvolutionReport =>
  'kind' in report && report.kind === 'convolution'

const isOptimizationReport = (report: ExerciseReport): report is OptimizationReport =>
  'kind' in report && report.kind === 'optimization'

const isArchitectureReport = (report: ExerciseReport): report is ArchitectureReport =>
  'kind' in report && report.kind === 'architecture'

const isRecurrentReport = (report: ExerciseReport): report is RecurrentReport =>
  'kind' in report && report.kind === 'recurrent'

const isTransformerReport = (report: ExerciseReport): report is TransformerReport =>
  'kind' in report && report.kind === 'transformer'

const isSegmentationReport = (report: ExerciseReport): report is SegmentationReport =>
  'kind' in report && report.kind === 'segmentation'

const isRepresentationReport = (report: ExerciseReport): report is RepresentationReport =>
  'kind' in report && report.kind === 'representation'

const inWindow = (mark: ConvolutionWindow, row: number, col: number) =>
  row >= mark.row && row < mark.row + mark.size && col >= mark.col && col < mark.col + mark.size

function ConvolutionMatrix({
  data,
  mark,
  label,
}: {
  data: number[][]
  mark?: ConvolutionWindow
  label: string
}) {
  return (
    <figure className="conv-figure">
      <table className="conv-matrix" aria-label={label}>
        <tbody>
          {data.map((line, r) => (
            <tr key={r}>
              {line.map((value, c) => (
                <td key={c} className={mark && inWindow(mark, r, c) ? 'marked' : undefined}>
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption>{label}</figcaption>
    </figure>
  )
}

const convolutionMeta = (report: ConvolutionReport) => {
  const height = report.image.length
  const width = report.image[0]?.length ?? 0
  if (report.task === 'convsum')
    return `Свёртка · область ${report.window?.size ?? 3}×${report.window?.size ?? 3} · шаг ${report.stride} · padding ${report.padding} · без разворота ядра`
  if (report.task === 'stride')
    return `Вход ${height}×${width} · ядро ${report.kernel?.length ?? 0}×${report.kernel?.[0]?.length ?? 0} · шаг ${report.stride} · padding ${report.padding}`
  return `Max-pooling · окно ${report.window?.size ?? 2}×${report.window?.size ?? 2} · шаг ${report.stride}`
}

function ConvolutionBody({ report }: { report: ConvolutionReport }) {
  const { image, kernel, window } = report
  const height = image.length
  const width = image[0]?.length ?? 0
  if (report.task === 'convsum') {
    const size = window?.size ?? 3
    return (
      <div className="conv-layout">
        <div className="conv-pair">
          <ConvolutionMatrix
            data={image}
            mark={window ?? undefined}
            label={`Матрица ${height}×${width}, выделена область ${size}×${size}`}
          />
          <span className="conv-op" aria-hidden="true">
            ∗
          </span>
          <ConvolutionMatrix
            data={kernel ?? []}
            label={`Ядро ${kernel?.length ?? size}×${kernel?.[0]?.length ?? size}`}
          />
        </div>
        <p className="mnist-lead">
          Перемножьте числа выделенной области и ядра попарно — верхний левый элемент с верхним левым, —
          затем сложите произведения. Так свёртка работает в PyTorch: ядро не разворачивается.
        </p>
      </div>
    )
  }
  if (report.task === 'stride') {
    return (
      <div className="conv-layout">
        <div className="conv-pair">
          <ConvolutionMatrix data={image} label={`Входная матрица ${height}×${width}`} />
          <ConvolutionMatrix
            data={kernel ?? []}
            label={`Ядро ${kernel?.length ?? 3}×${kernel?.[0]?.length ?? 3}`}
          />
        </div>
        <dl className="conv-params">
          <div>
            <dt>Ширина входа</dt>
            <dd>{width}</dd>
          </div>
          <div>
            <dt>Ядро</dt>
            <dd>{kernel?.[0]?.length ?? 3}</dd>
          </div>
          <div>
            <dt>Шаг</dt>
            <dd>{report.stride}</dd>
          </div>
          <div>
            <dt>Padding</dt>
            <dd>{report.padding}</dd>
          </div>
        </dl>
        <p className="mnist-lead">
          Ширина выхода: <code>⌊(W + 2·P − K) / S⌋ + 1</code>, где W — ширина входа, K — размер ядра,
          S — шаг, P — padding.
        </p>
      </div>
    )
  }
  const size = window?.size ?? 2
  return (
    <div className="conv-layout">
      <div className="conv-pair">
        <ConvolutionMatrix
          data={image}
          mark={window ?? undefined}
          label={`Матрица ${height}×${width}, выделено окно ${size}×${size}`}
        />
      </div>
      <p className="mnist-lead">
        Max-pooling оставляет в окне только наибольшее число, остальные значения отбрасываются.
      </p>
    </div>
  )
}

function ConvolutionExperiment({
  run,
  report,
}: {
  run: Exercise['runs'][number]
  report: ConvolutionReport
}) {
  const [code, show] = useState(false)
  return (
    <section className="panel exercise-experiment exercise-conv">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href="#lab/l06">
            <FlaskConical size={15} />
            Лаборатория L06
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{convolutionMeta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          <ConvolutionBody report={report} />
        </div>
      )}
    </section>
  )
}

function Experiment({ run, report }: { run: Exercise['runs'][number]; report: ExerciseReport }) {
  const [code, show] = useState(false)
  if (isMnistReport(report)) return <MnistExperiment run={run} report={report} />
  if (isConvolutionReport(report)) return <ConvolutionExperiment run={run} report={report} />
  if (isOptimizationReport(report)) return <OptimizationExercise run={run} report={report} />
  if (isArchitectureReport(report)) return <ArchitectureExercise run={run} report={report} />
  if (isRecurrentReport(report)) return <RecurrentExercise run={run} report={report} />
  if (isTransformerReport(report)) return <TransformerExercise run={run} report={report} />
  if (isSegmentationReport(report)) return <SegmentationExercise run={run} report={report} />
  if (isRepresentationReport(report)) return <RepresentationExercise run={run} report={report} />
  if ('kind' in report && report.kind === 'generative') return (
    <section className="panel exercise-experiment">
      <div className="row spread">
        <h3>{run.title}</h3>
        <button className="link" aria-expanded={code} onClick={() => show(!code)}>
          <Code2 size={15} />{code ? 'Данные' : 'Python'}
        </button>
      </div>
      {code ? <pre tabIndex={0}>{report.code}</pre> :
        <div className="exercise-metrics">
          {report.labels.map((label,i) => <div key={label}><small>{label}</small><b>{number(report.values[i])}</b></div>)}
        </div>}
    </section>
  )
  if ('kind' in report) {
    if (!('algorithm' in run.config)) return null
    return (
      <section className="panel exercise-lab">
        <h3>{run.title}</h3>
        <Chart data={report} config={run.config} initialTab={run.tab} />
        <LabSummary report={report} />
      </section>
    )
  }
  return (
    <section className="panel exercise-experiment">
      <div className="row spread">
        <h3>{run.title}</h3>
        <button className="link" aria-expanded={code} onClick={() => show(!code)}>
          <Code2 size={15} />
          {code ? 'Результат' : 'Python'}
        </button>
      </div>
      {code ? (
        <pre tabIndex={0}>{report.code}</pre>
      ) : 'points' in report ? (
        <Cloud data={report} />
      ) : (
        <Findings rows={report.rows} />
      )}
      <div className="exercise-metrics">
        {Object.entries(report.metrics).map(([title, value]) => (
          <div key={title}>
            <small>{title}</small>
            <b>{number(value)}</b>
          </div>
        ))}
      </div>
    </section>
  )
}

function Question({ data, items, update }: { data: Exercise; items: Item[]; update: (p: Progress) => void }) {
  const [answer, select] = useState(data.feedback?.progress.answer ?? '')
  const [feedback, show] = useState(data.feedback)
  const [busy, wait] = useState(false)
  const [error, fail] = useState('')
  const position = items.findIndex((i) => i.id === data.id)
  const progress = feedback?.progress ?? items[position].progress
  const next = items.slice(position + 1).find((i) => !i.progress?.solved) ?? unfinished(items)
  function change(value: string) {
    select(value)
    show(null)
    fail('')
  }
  async function check() {
    if (busy || feedback || !answer.trim()) return
    wait(true)
    fail('')
    try {
      const result = await api<Feedback>('exercises/' + data.id, { answer })
      show(result)
      update(result.progress)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  return (
    <>
      <div className="exercise-question">
        <div>
          <small>
            Задание {position + 1} из {items.length}
            {progress ? ` · Попыток: ${progress.attempts}` : ''}
          </small>
          <h2>{data.title}</h2>
        </div>
        <a className="link" href={`#course/${data.lecture - 1}/${data.chapter}`}>
          <BookOpen size={16} />К теории
        </a>
        <p>{data.question}</p>
      </div>
      <div className={data.runs.length === 1 ? 'exercise-single' : 'exercise-comparison'}>
        <div className={'exercise-runs' + (data.lecture === 4 ? ' l04' : '')}>
          {data.runs.map((run, i) => (
            <Experiment key={i} run={run} report={data.reports[i]} />
          ))}
        </div>
        <form
          className="panel exercise-answer"
          onSubmit={(e) => {
            e.preventDefault()
            check()
          }}
        >
          <fieldset disabled={busy || !!feedback?.correct}>
            <legend>Ваш ответ</legend>
            {data.options.length ? (
              data.options.map((label, i) => (
                <label className="exercise-option" key={i}>
                  <input
                    type="radio"
                    name="answer"
                    value={i}
                    checked={answer === String(i)}
                    onChange={(e) => change(e.target.value)}
                  />
                  {label}
                </label>
              ))
            ) : (
              <input
                type="text"
                aria-label="Ответ целым числом"
                inputMode="numeric"
                pattern="[0-9]+"
                maxLength={12}
                placeholder="Целое число"
                value={answer}
                onChange={(e) => change(e.target.value)}
              />
            )}
            {!feedback?.correct && (
              <button className="primary" disabled={!answer.trim() || !!feedback}>
                {busy ? 'Проверяем…' : 'Проверить ответ'}
              </button>
            )}
          </fieldset>
          {error && (
            <p className="message error" role="alert">
              {error}
            </p>
          )}
          {feedback && (
            <div className={feedback.correct ? 'exercise-success' : 'exercise-retry'} role="status">
              <b>
                {feedback.correct ? (
                  <>
                    <CircleCheck size={17} /> Верно!
                  </>
                ) : (
                  'Попробуйте ещё раз.'
                )}
              </b>{' '}
              {feedback.message}
            </div>
          )}
          {feedback?.correct ? (
            <div className="row spread">
              <button type="button" className="link" onClick={() => change('')}>
                Решить ещё раз
              </button>
              {next ? (
                <a href={path + next.id} className="primary">
                  {next.lecture === data.lecture ? 'Дальше' : `К заданиям ${lectureLabel(next.lecture)}`}{' '}
                  <ArrowRight />
                </a>
              ) : (
                <a href="#course" className="primary">
                  Все задания решены · К курсу <Check />
                </a>
              )}
            </div>
          ) : (
            <details>
              <summary>
                <Lightbulb size={16} /> Подсказка
              </summary>
              <p>{data.hint}</p>
            </details>
          )}
        </form>
      </div>
    </>
  )
}

export function Exercises({ id }: { id?: string }) {
  const { items, setItems, error } = useExercises()
  const [data, setData] = useState<Exercise>()
  const [problem, fail] = useState('')
  const group = id && /^l(0[1-9]|1[0-5])$/.test(id) ? Number(id.slice(1)) : 0
  const selected =
    data?.id ?? (group ? resume(items.filter((i) => i.lecture === group))?.id : id || resume(items)?.id)
  const lecture = items.find((i) => i.id === selected)?.lecture ?? group
  useEffect(() => {
    if (!selected || data) return
    let current = true
    api<Exercise>('exercises/' + encodeURIComponent(selected))
      .then((result) => {
        if (current) setData(result)
      })
      .catch((e) => {
        if (current) fail(e.message)
      })
    return () => {
      current = false
    }
  }, [selected, data])
  return (
    <div className="exercise-page">
      <div className="headline">
        <div>
          <a className="link" href="#course">
            <ArrowLeft size={15} /> Все лекции
          </a>
          <h1>Упражнения {!!lecture && <span className="badge">{lectureLabel(lecture)}</span>}</h1>
        </div>
        {!!items.length && <Meter items={items} />}
      </div>
      {!!items.length && <ExerciseNavigation items={items} lecture={lecture} active={selected} />}
      {error || problem ? (
        <p className="message error" role="alert">
          {error || problem}
        </p>
      ) : data && items.length ? (
        <Question
          data={data}
          items={items}
          update={(progress) =>
            setItems((list) => list.map((i) => (i.id === data.id ? { ...i, progress } : i)))
          }
        />
      ) : (
        <p className="message" role="status">
          Рассчитываем результаты эксперимента…
        </p>
      )}
    </div>
  )
}
