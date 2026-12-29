import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Check, LoaderCircle, Play, Square, X } from 'lucide-react'
import {
  api,
  number,
  metricNames,
  percent,
  tableName,
  type TableConfig,
  type Tuning,
  type Studio,
} from './api'
import { PracticeState } from './SavedRecord'
import { rememberedPracticeDataset } from './practiceContext'
import './tuning.css'

const methods = { grid: 'GridSearchCV', random: 'RandomizedSearchCV', optuna: 'Optuna · TPE' }
const statuses = {
  queued: 'В очереди',
  running: 'Подбор',
  ready: 'Подбор завершён',
  timeout: 'Лимит времени',
  cancelled: 'Остановлено',
  error: 'Ошибка',
  finalizing: 'Финальный тест',
  complete: 'Готово',
}
const running = (s: keyof typeof statuses) => ['queued', 'running', 'finalizing'].includes(s)
type Trial = { mean: number; std: number; seconds: number; params: Record<string, unknown>; values: number[] }
type Summary = {
  id: string
  date: string
  config: TableConfig
  status: keyof typeof statuses
  total: number
  completed: number
  error?: string
  task_id?: string
}
export type SearchResult = {
  selected: number
  trials: Trial[]
  seconds: number
  versions: Record<string, string>
  data_hash: string
}
export type Job = Omit<Summary, 'completed'> & Omit<SearchResult, 'selected'> & { train?: number; selected?: number }
const dataset = (studio: Studio, cfg: TableConfig) =>
  studio.datasets.find((d) => d.id === cfg.dataset)?.name ?? cfg.dataset
const params = (t: Trial) =>
  Object.entries(t.params)
    .map(([key, v]) => `${key.replace('model__', '')}=${v ?? 'None'}`)
    .join(' · ')

export function TuneOptions({ cfg, change }: { cfg: TableConfig; change: (t: Tuning) => void }) {
  const t = cfg.tuning!
  const size = { tree: 20, forest: 60, boost: 36, linear: 12, baseline: 0 }[cfg.estimator]
  return (
    <>
      <label>
        Метод поиска
        <select
          value={t.method}
          onChange={(e) => change({ ...t, method: e.target.value as Tuning['method'] })}
        >
          {Object.entries(methods).map(([k, v]) => (
            <option value={k} key={k}>
              {v}
            </option>
          ))}
        </select>
      </label>
      <div className="cv-options">
        <label>
          Попыток
          <select
            value={Math.min(size, t.trials)}
            onChange={(e) => change({ ...t, trials: +e.target.value })}
          >
            {[...new Set([3, 5, 10, 15, 20, 30, 40, 50, size])]
              .filter((v) => v <= size)
              .map((n) => (
                <option key={n}>{n}</option>
              ))}
          </select>
        </label>
        <label>
          Лимит, с
          <select value={t.timeout} onChange={(e) => change({ ...t, timeout: +e.target.value })}>
            {[10, 30, 60, 120, 300, 600, 1800, 3600].map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
      </div>
      <small>
        {
          {
            tree: 'Глубина и минимум строк в листе',
            forest: 'Число деревьев, глубина и минимум строк в листе',
            boost: 'Глубина, шаг и число деревьев',
            linear: 'Регуляризация C и веса классов',
            baseline: '',
          }[cfg.estimator]
        }{' '}
        · {size} сочетаний.{' '}
        {t.method === 'grid'
          ? 'При меньшем бюджете берём часть сетки.'
          : t.method === 'optuna'
            ? 'TPE опирается на предыдущие оценки.'
            : 'Случайная выборка без повторов.'}
      </small>
    </>
  )
}

export function History({ studio, taskId }: { studio: Studio; taskId?: string }) {
  const [list, set] = useState<Summary[]>([])
  const [error, fail] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    let active = true
    let timer: number
    async function refresh() {
      try {
        const url = taskId ? 'jobs?task_id=' + encodeURIComponent(taskId) : 'jobs'
        const data = await api<Summary[]>(url)
        if (active) {
          set(data)
          if (data.some((j) => running(j.status))) timer = window.setTimeout(refresh, 1500)
        }
      } catch (e) {
        if (active) fail((e as Error).message)
      }
    }
    refresh()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [attempt, taskId])
  const stored = rememberedPracticeDataset()
  const context = stored && studio.datasets.some((d) => d.id === stored) ? stored : undefined
  const backHref = taskId ? '#practice/task/' + encodeURIComponent(taskId) + '?mode=tune' : '#practice'
  const backLabel = taskId ? 'К задаче' : 'К практике'
  const newHref = taskId
    ? backHref
    : '#practice/tune' + (context ? '/' + encodeURIComponent(context) : '')
  if (error)
    return (
      <PracticeState
        title="Не удалось загрузить историю подбора"
        message={error}
        links={[
          { href: backHref, label: backLabel, primary: true },
          { href: '#models?source=job', label: 'В журнал экспериментов' },
        ]}
      >
        <button
          className="secondary"
          onClick={() => {
            fail('')
            retry((n) => n + 1)
          }}
        >
          Повторить
        </button>
      </PracticeState>
    )
  return (
    <>
      <div className="headline">
        <div>
          <a className="link" href={backHref}>
            <ArrowLeft size={15} />
            {backLabel}
          </a>
          <h1>История подбора</h1>
        </div>
        <div className="row pilot-header-actions">
          <a className="secondary" href="#models?source=job">
            В журнал экспериментов
          </a>
          <a className="primary" href={newHref}>
            {taskId ? 'К настройкам подбора' : 'Новый подбор'}
          </a>
        </div>
      </div>
      {taskId && (
        <p className="pilot-history-note">
          Показаны задания выбранной задачи. <a href="#practice/jobs">Вся история подбора</a>
        </p>
      )}
      <section className="panel list">
        {!list.length && <p>Здесь появятся попытки подбора и результаты финальных тестов.</p>}
        {list.map((j) => (
          <a key={j.id} href={'#practice/job/' + j.id}>
            <div className="grow">
              <h3>
                {dataset(studio, j.config)} · {tableName(j.config)}
              </h3>
              <small>
                {new Date(j.date).toLocaleString('ru')} · {methods[j.config.tuning!.method]} ·{' '}
                {metricNames[j.config.tuning!.metric]} · {j.completed}/{j.total}
              </small>
            </div>
            <span className="badge">{statuses[j.status]}</span>
          </a>
        ))}
      </section>
    </>
  )
}

export function Trials({
  cfg,
  trials,
  selected,
  choose,
}: {
  cfg: TableConfig
  trials: Trial[]
  selected?: number
  choose?: (i: number) => void
}) {
  const classification = cfg.task === 'classification'
  const rows = trials
    .map((t, i) => ({ ...t, i }))
    .sort((a, b) => (a.mean - b.mean) * (classification ? -1 : 1))
  return (
    <div className="scroll trial-list">
      <table>
        <thead>
          <tr>
            <th>№</th>
            <th>Параметры</th>
            <th>
              {metricNames[cfg.tuning!.metric]} {classification ? '↑' : '↓'}
            </th>
            <th>± σ</th>
            <th>Время</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((t, i) => (
            <tr key={t.i} className={selected === t.i ? 'picked' : ''}>
              <td>
                {choose ? (
                  <input
                    type="radio"
                    aria-label={'Попытка ' + (t.i + 1)}
                    checked={selected === t.i}
                    onChange={() => choose(t.i)}
                  />
                ) : selected === t.i ? (
                  <Check size={14} />
                ) : null}{' '}
                {t.i + 1}
              </td>
              <td>
                <details>
                  <summary>{params(t)}</summary>
                  <small>По разбиениям: {t.values.map(number).join(' · ')}</small>
                </details>
              </td>
              <td>
                <b>{number(t.mean)}</b>
                {!i && <span className="badge">Лидер</span>}
              </td>
              <td>{number(t.std)}</td>
              <td>{number(+t.seconds.toFixed(2))} с</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function SearchRun({
  id,
  studio,
  complete,
}: {
  id: string
  studio: Studio
  complete: (cfg: TableConfig, job?: Job) => void
}) {
  const [job, set] = useState<Job>()
  const [choice, choose] = useState<number>()
  const [error, fail] = useState('')
  const [log, show] = useState<string>()
  const [busy, work] = useState(false)
  const path = 'jobs/' + id
  useEffect(() => {
    if (busy || (job && !running(job.status))) return
    let active = true
    const timer = window.setTimeout(
      async () => {
        try {
          const data = await api<Job>(path)
          if (!active) return
          if (data.status === 'complete') complete(data.config, data)
          else set(data)
        } catch (e) {
          if (active) fail((e as Error).message)
        }
      },
      job ? 650 : 0,
    )
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [job, busy, path])
  async function act(action: string) {
    work(true)
    fail('')
    try {
      set(await api<Job>(path + '/' + action, {}))
    } catch (e) {
      fail((e as Error).message)
    } finally {
      work(false)
    }
  }
  if (!job) {
    if (error)
      return (
        <PracticeState
          title="Не удалось открыть задание"
          message={error}
          links={[
            { href: '#practice/jobs', label: 'К истории подбора', primary: true },
            { href: '#models', label: 'К экспериментам' },
          ]}
        />
      )
    return (
      <div className="practice-page">
        <p className="message">Открываем задание…</p>
      </div>
    )
  }
  const cfg = job.config
  const t = cfg.tuning!
  const best = job.trials.reduce(
    (a, b, i, all) => ((b.mean - all[a].mean) * (cfg.task === 'classification' ? 1 : -1) > 0 ? i : a),
    0,
  )
  const active = running(job.status)
  const index = job.selected ?? choice ?? best
  const selectable = !active && job.selected === undefined && job.trials.length > 0
  return (
    <div className="search-run">
      <a
        className="link"
        href={
          job.task_id
            ? '#practice/jobs?task=' + encodeURIComponent(job.task_id)
            : '#practice/jobs'
        }
      >
        <ArrowLeft size={16} />
        К истории подбора
      </a>
      <div className="headline">
        <div>
          {job.task_id && (
            <a
              className="link"
              href={'#practice/task/' + encodeURIComponent(job.task_id) + '?mode=tune'}
            >
              <ArrowLeft size={15} />
              К задаче
            </a>
          )}
          <h1>Подбор параметров</h1>
        </div>
        {active ? (
          <button className="secondary" disabled={busy} onClick={() => act('cancel')}>
            <Square size={14} />
            Остановить
          </button>
        ) : (
          <a
            href={
              job.task_id
                ? '#practice/task/' + encodeURIComponent(job.task_id) + '?mode=tune'
                : '#practice/tune/' + encodeURIComponent(cfg.dataset)
            }
            className="secondary"
          >
            Новый подбор
          </a>
        )}
      </div>
      <section className="panel job-summary">
        <div className="row spread">
          <h2>
            {dataset(studio, cfg)} · {tableName(cfg)}
          </h2>
          <span className="badge">
            {active && <LoaderCircle className="spin" size={14} />} {statuses[job.status]}
          </span>
        </div>
        <p>
          {methods[t.method]} · {metricNames[t.metric]} · разбиений: {t.folds} · тест {cfg.test}% · лимит{' '}
          {t.timeout} с
        </p>
        <progress value={job.trials.length} max={job.total} />
        <div className="row spread">
          <small>
            Завершено: {job.trials.length} из {job.total} · {number(+job.seconds.toFixed(1))} с
          </small>
          <button
            className="link"
            onClick={async () => {
              try {
                show(log === undefined ? (await api<{ text: string }>(path + '/log')).text : undefined)
              } catch (e) {
                fail((e as Error).message)
              }
            }}
          >
            Журнал ошибок
          </button>
        </div>
        {log !== undefined && <pre>{log || 'Ошибок нет.'}</pre>}
        {job.error || error ? <p className="message error">{job.error || error}</p> : null}
      </section>
      <section className="panel trial-panel">
        <div className="panel-head">
          <h2>Попытки</h2>
          {job.train && <small>Обучение: {job.train} строк</small>}
        </div>
        {!!job.trials.length && (
          <Trials trials={job.trials} cfg={cfg} selected={index} choose={selectable ? choose : undefined} />
        )}
        <div className="row spread trial-actions">
          <p>
            {job.selected !== undefined
              ? 'Выбрана попытка №' + (index + 1)
              : selectable
                ? 'Выберите попытку. Финальный тест можно выполнить один раз для этого задания.'
                : active
                  ? 'Тест отложен до выбора попытки. Можно уйти со страницы и вернуться через «Историю подбора».'
                  : 'Нет завершённых попыток.'}
          </p>
          {selectable && (
            <button className="primary" disabled={busy} onClick={() => act('select/' + index)}>
              <Play />
              Проверить №{index + 1} на тесте
            </button>
          )}
        </div>
      </section>
    </div>
  )
}

export function TunedSummary({ cfg, result }: { cfg: TableConfig; result: SearchResult }) {
  const t = cfg.tuning!
  const trial = result.trials[result.selected]
  return (
    <details className="panel tuned">
      <summary>
        {methods[t.method]} · №{result.selected + 1} · {metricNames[t.metric]} на {t.folds} разбиениях:{' '}
        <b>
          {number(trial.mean)} ± {number(trial.std)}
        </b>{' '}
        · Все попытки ({result.trials.length})
      </summary>
      <Trials cfg={cfg} trials={result.trials} selected={result.selected} />
      <small>
        Seed {cfg.seed} · {number(+result.seconds.toFixed(2))} с ·{' '}
        {Object.entries(result.versions)
          .map(([k, v]) => `${k} ${v}`)
          .join(' · ')}{' '}
        · SHA-256: {result.data_hash}
      </small>
    </details>
  )
}

type Explanation = {
  row: number
  label: string | number
  probability: boolean
  base: number
  output: number
  background: number
  factors: { name: string; value: string | null; effect: number }[]
}
export function Explain({
  row,
  model,
  job,
  run,
  close,
}: {
  row: number
  model?: string
  job?: string
  run?: string
  close: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const [data, set] = useState<Explanation>()
  const [error, fail] = useState('')
  useEffect(() => {
    ref.current?.showModal()
    api<Explanation>('explain', { row, model, job, run_id: run })
      .then(set)
      .catch((e) => fail(e.message))
  }, [])
  const format = data?.probability ? percent : number
  const max = Math.max(1e-9, ...(data?.factors.map((f) => Math.abs(f.effect)) ?? []))
  return (
    <dialog className="why" ref={ref} onCancel={close}>
      <div className="row spread">
        <h2>Разбор SHAP · запись №{row}</h2>
        <button className="icon" onClick={close} title="Закрыть">
          <X />
        </button>
      </div>
      {!data ? (
        <p>{error || 'Вычисляем вклад признаков…'}</p>
      ) : (
        <>
          <p>
            {data.probability ? `Вероятность предсказанного класса «${data.label}»` : 'Прогноз'}:{' '}
            <b>{format(data.output)}</b>. Базовое значение: {format(data.base)}.
          </p>
          <div className="factors">
            {data.factors.map((f) => (
              <div key={f.name} className="factor">
                <span>
                  {f.name} = {f.value ?? 'пропуск'}
                </span>
                <div>
                  <i
                    style={{
                      width: (Math.abs(f.effect) / max) * 50 + '%',
                      ...(f.effect < 0 ? { right: '50%', background: '#da7046' } : { left: '50%' }),
                    }}
                  />
                </div>
                <b>
                  {f.effect > 0 ? '+' : ''}
                  {data.probability ? number(100 * f.effect) + ' п. п.' : number(f.effect)}
                </b>
              </div>
            ))}
          </div>
          <small>
            База — средний прогноз на {data.background} примерах из обучения. Вклады прибавляются к базе.
            Оценка методом перестановок SHAP описывает модель, а не причинную связь.
          </small>
        </>
      )}
    </dialog>
  )
}
