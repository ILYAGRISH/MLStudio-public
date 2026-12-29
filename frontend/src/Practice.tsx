import { useEffect, useRef, useState, type ComponentType } from 'react'
import {
  ArrowLeft,
  BarChart3,
  Bookmark,
  Braces,
  ChevronDown,
  Database,
  Download,
  Info,
  ListChecks,
  LoaderCircle,
  Play,
  Search,
  Settings2,
} from 'lucide-react'
import {
  api,
  download,
  number,
  percent,
  tableName,
  metricNames,
  type ComparisonSettings,
  type Config,
  type Dataset,
  type Estimator,
  type Model,
  type Scores,
  type Studio,
  type TableConfig,
  type Tuning,
} from './api'
import { Ranking, type Comparison } from './Comparison'
import { Explain, History, SearchRun, TunedSummary, TuneOptions, type SearchResult, type Job } from './Tuning'
import PredictionPreview from './PredictionPreview'
import { PracticeState, SavedRecord, tableConfigRows, type PracticeLink } from './SavedRecord'
import { modelsBackHref } from './ExperimentShared'
import { NewPractice, PracticeHeader, TransferNotice } from './PracticeStart'
import { TaskList, TaskCopyView } from './TaskViews'
import {
  activeSlot,
  clearDraftTransfer,
  draftConflict,
  isTableConfigForDataset,
  latestDraft,
  loadDraft,
  sanitizeModes,
  saveDraft,
  setActiveSlot,
  type DraftModes,
  type DraftSlot,
} from './practiceDraft'
import {
  forgetRememberedTask,
  rememberPracticeDataset,
  rememberedPracticeDataset,
  rememberedPracticeSession,
  rememberPracticeSession,
} from './practiceContext'
import {
  clearCopyDraft,
  clearRunRef,
  clearTaskWork,
  jobTaskId,
  loadCopyDraft,
  loadTaskWork,
  readRunRef,
  rememberJobTask,
  rememberRunRef,
  runScopeKey,
  saveCopyDraft,
  saveTaskWork,
  type RunScope,
} from './taskStorage'
import {
  TaskHttpError,
  createTask,
  getRun,
  getTask,
  updateTask,
  type PracticeReport as Report,
  type Task,
} from './taskApi'
import {
  cleanComparison,
  cleanModes,
  cleanTuning,
  cloneTableConfig,
  comparisonDefaults,
  configSignature,
  metricFor,
  modeHash,
  modeLabel,
  modeOf,
  modesSignature,
  normalizeTable,
  plainMode,
  preset,
  taskHash,
  tuningDefaults,
  withMode,
  type FormMode,
} from './taskUtils'
import './practice.css'

type Props = {
  studio: Studio
  route: string
  upload: () => void
  onSaved: (model: Model) => void
  predict: (model: Model) => void
  Metrics: ComponentType<{ scores: Scores }>
}
const safeDecode = (value: string) => {
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}
const routeInfo = (route: string) => {
  const index = route.indexOf('?')
  const path = index === -1 ? route : route.slice(0, index)
  const query = new URLSearchParams(index === -1 ? '' : route.slice(index + 1))
  const [, rawMode, rawParam] = path.split('/')
  return {
    mode: rawMode ? safeDecode(rawMode) : rawMode,
    param: rawParam ? safeDecode(rawParam) : rawParam,
    query,
  }
}

type Step = 'data' | 'prep' | 'train' | 'results'
const STEPS: { id: Step; label: string }[] = [
  { id: 'data', label: 'Данные' },
  { id: 'prep', label: 'Подготовка' },
  { id: 'train', label: 'Обучение' },
  { id: 'results', label: 'Результаты' },
]
type FieldIssue = { field: string; step: Step; message: string }

const tuningMethodNames: Record<Tuning['method'], string> = {
  grid: 'GridSearchCV',
  random: 'RandomizedSearchCV',
  optuna: 'Optuna · TPE',
}

function missingTaskColumns(cfg: TableConfig, ds: Dataset) {
  const missing = new Set<string>()
  if (cfg.target && !ds.columns.includes(cfg.target)) missing.add(cfg.target)
  for (const column of cfg.features) if (!ds.columns.includes(column)) missing.add(column)
  for (const column of cfg.categorical) if (!ds.columns.includes(column)) missing.add(column)
  return [...missing]
}

function validateConfig(ds: Dataset, cfg: TableConfig): FieldIssue[] {
  const issues: FieldIssue[] = []
  const add = (field: string, step: Step, message: string) => issues.push({ field, step, message })
  if (cfg.dataset !== ds.id)
    add('dataset', 'data', `Настройки относятся к другой таблице (${cfg.dataset}).`)
  const targetIndex = ds.columns.indexOf(cfg.target)
  if (!cfg.target || targetIndex < 0) {
    add('target', 'data', 'Выберите целевой столбец из таблицы.')
  } else {
    const unique = ds.counts[targetIndex]
    const available = ds.rows - (ds.missing[targetIndex] ?? 0)
    if (available < 4) add('target', 'data', 'Слишком мало строк с известной целью: нужно минимум 4.')
    if (cfg.task === 'classification' && typeof unique === 'number' && unique < 2)
      add('target', 'data', 'Для классификации в целевом столбце нужно минимум два класса.')
    if (cfg.task === 'regression') {
      if (!ds.numeric.includes(cfg.target))
        add('target', 'data', 'Для регрессии целевой столбец должен быть числовым.')
      else if (typeof unique === 'number' && unique < 2)
        add('target', 'data', 'В целевом столбце регрессии должно быть минимум два различных значения.')
    }
  }
  if (!cfg.features.length) add('features', 'prep', 'Выберите хотя бы один признак.')
  if (cfg.features.includes(cfg.target))
    add('features', 'prep', 'Целевой столбец не должен входить в признаки.')
  if (new Set(cfg.features).size !== cfg.features.length)
    add('features', 'prep', 'Признаки не должны повторяться.')
  const absent = cfg.features.filter((column) => !ds.columns.includes(column))
  if (absent.length) add('features', 'prep', `В таблице нет столбцов: ${absent.join(', ')}.`)
  const notCategorical = cfg.features.filter(
    (column) =>
      ds.columns.includes(column) && !ds.numeric.includes(column) && !cfg.categorical.includes(column),
  )
  if (notCategorical.length)
    add('categorical', 'prep', `Отметьте категориями текстовые столбцы: ${notCategorical.join(', ')}.`)
  if (cfg.categorical.some((column) => !cfg.features.includes(column)))
    add('categorical', 'prep', 'Категориальные столбцы должны быть среди выбранных признаков.')
  if (new Set(cfg.categorical).size !== cfg.categorical.length)
    add('categorical', 'prep', 'Категориальные признаки не должны повторяться.')
  const numeric = cfg.features.filter(
    (column) => ds.columns.includes(column) && !cfg.categorical.includes(column),
  ).length
  if (cfg.interactions && numeric < 2)
    add('interactions', 'prep', 'Для парных произведений нужны минимум два числовых признака.')
  if (
    cfg.top_k !== undefined &&
    (!Number.isInteger(cfg.top_k) || cfg.top_k < 0 || cfg.top_k > 500)
  )
    add('top_k', 'prep', 'Отбор признаков должен быть целым числом от 0 до 500.')
  if (cfg.task === 'regression' && cfg.estimator === 'linear' && cfg.tuning)
    add('estimator', 'train', 'Подбор недоступен для линейной регрессии: выберите дерево, лес или бустинг.')
  if (cfg.estimator === 'baseline' && cfg.tuning)
    add('estimator', 'train', 'Подбор недоступен для базовой модели: выберите другой алгоритм.')
  if (!Number.isInteger(cfg.depth) || cfg.depth < 1 || cfg.depth > 30)
    add('depth', 'train', 'Максимальная глубина — целое число от 1 до 30.')
  if (!Number.isInteger(cfg.test) || cfg.test < 10 || cfg.test > 50)
    add('test', 'train', 'Доля тестовой выборки должна быть от 10% до 50%.')
  if (!Number.isInteger(cfg.seed) || cfg.seed < 0 || cfg.seed > 4294967295)
    add('seed', 'train', 'Seed — целое число от 0 до 4294967295.')
  if (cfg.comparison && cfg.tuning)
    add('mode', 'train', 'Одновременно выбраны сравнение и подбор; оставьте один режим.')
  const cv = cfg.tuning ?? cfg.comparison
  if (cv) {
    if (!metricFor(cfg.task, cv.metric))
      add('cv-metric', 'train', `Метрика ${cv.metric} не подходит для задачи «${cfg.task}».`)
    if (!Number.isInteger(cv.folds) || cv.folds < 2 || cv.folds > 10)
      add('cv-folds', 'train', 'Число разбиений должно быть от 2 до 10.')
  }
  if (cfg.tuning) {
    const t = cfg.tuning
    if (!['grid', 'random', 'optuna'].includes(t.method))
      add('tuning', 'train', 'Выберите метод поиска: GridSearchCV, RandomizedSearchCV или Optuna.')
    if (!Number.isInteger(t.trials) || t.trials < 1 || t.trials > 60)
      add('tuning', 'train', 'Число попыток подбора должно быть от 1 до 60.')
    if (!Number.isInteger(t.timeout) || t.timeout < 5 || t.timeout > 3600)
      add('tuning', 'train', 'Лимит времени должен быть от 5 до 3600 секунд.')
  }
  return issues
}

function Outcome({
  report,
  cfg,
  datasetName,
  edit,
  back,
  save,
  saved,
  predict,
  Metrics,
  busy,
  stale,
  returnSettings,
}: {
  report: Report
  cfg: TableConfig
  datasetName: string
  edit?: (estimator?: Estimator) => void
  back?: { href: string; label: string }
  save: () => void
  saved?: Model
  busy: boolean
  stale?: boolean
  returnSettings?: () => void
} & Pick<Props, 'Metrics' | 'predict'>) {
  const [code, setCode] = useState(false)
  const [why, explain] = useState<number>()
  const [ranking, showRanking] = useState(!!report.comparison)
  const [showStart, setShowStart] = useState(false)
  const result = report.comparison
  const classifier = cfg.task === 'classification'
  return (
    <>
      <div className="headline">
        <div>
          {back ? (
            <a className="link" href={back.href}>
              <ArrowLeft size={15} />
              {back.label}
            </a>
          ) : edit ? (
            <button className="link" disabled={busy} onClick={() => edit()}>
              <ArrowLeft size={15} />
              К настройкам
            </button>
          ) : (
            <a className="link" href={modelsBackHref()}>
              <ArrowLeft size={15} />
              К экспериментам
            </a>
          )}
          <h1>{result ? 'Сравнение моделей' : tableName(cfg)}</h1>
        </div>
        <div className="row">
          <button className="secondary" onClick={() => download(new Blob([report.code]), 'practice.py')}>
            <Download />
            Скачать .py
          </button>
          {saved ? (
            <button className="primary" onClick={() => predict(saved)}>
              <Download />
              Прогноз XLSX
            </button>
          ) : (
            <button className="primary" disabled={busy} onClick={save}>
              <Bookmark />
              {result ? 'Сохранить лучшую' : 'Сохранить модель'}
            </button>
          )}
        </div>
      </div>
      {stale && (
        <div className="pilot-run-stale" role="status">
          <div className="pilot-run-stale-head">
            <Info size={18} />
            <div className="grow">
              <b>Отчёт получен с другими настройками</b>
              <small>
                Текущие параметры задачи отличаются от параметров запуска. Отчёт ниже показывает
                результат выполненного запуска и не меняется вместе с формой.
              </small>
            </div>
            <div className="row pilot-run-stale-actions">
              <button
                className="secondary"
                aria-expanded={showStart}
                onClick={() => setShowStart((value) => !value)}
              >
                {showStart ? 'Скрыть параметры запуска' : 'Показать параметры запуска'}
              </button>
              {returnSettings && (
                <button className="secondary" onClick={returnSettings}>
                  Вернуть эти настройки
                </button>
              )}
            </div>
          </div>
          {showStart && (
            <dl className="saved-record-settings pilot-start-config">
              {tableConfigRows(cfg).map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      )}
      {result && (
        <div className="comparison-caption">
          <span>
            Финальный тест · <b>{tableName({ ...cfg, estimator: result.winner })}</b> · {datasetName}
          </span>
          <button className="link" onClick={() => showRanking(!ranking)}>
            {ranking ? (
              <>
                <ListChecks size={16} />
                Прогнозы и код
              </>
            ) : (
              <>
                <BarChart3 size={16} />К рейтингу
              </>
            )}
          </button>
        </div>
      )}
      <Metrics scores={report.scores} />
      {why !== undefined && (
        <Explain
          row={why}
          model={saved?.id}
          job={!saved && report.tuning ? report.run_id : undefined}
          run={report.run_id}
          close={() => explain(undefined)}
        />
      )}
      {report.tuning && <TunedSummary cfg={cfg} result={report.tuning} />}
      {result && ranking ? (
        <Ranking
          data={result}
          cfg={cfg}
          train={report.train}
          test={report.scores.total}
          configure={busy ? undefined : edit}
        />
      ) : (
        <div className="report-body">
          <section className="panel summary-box">
            <h2>{datasetName}</h2>
            <p>
              Цель: <b>{cfg.target}</b>
            </p>
            <div className="split">
              <i style={{ width: (report.train * 100) / report.used + '%' }} />
            </div>
            <div className="row spread">
              <small>Обучение: {report.train}</small>
              <small>Тест: {report.scores.total}</small>
            </div>
            <p>Без цели исключено: {report.excluded}</p>
            {'train_accuracy' in report.scores && (
              <p>
                Accuracy на обучении: <b>{percent(report.scores.train_accuracy)}</b>
              </p>
            )}
            <div className="rule" />
            <h3>
              Признаки: {cfg.features.length} → {cfg.top_k && report.prepared ? `${report.prepared} → ` : ''}
              {report.dimension}
            </h3>
            <p>{cfg.features.join(', ')}</p>
            {report.selected && (
              <details className="feature-summary">
                <summary>На входе модели · {report.dimension}</summary>
                {cfg.interactions && <small>Парные произведения обозначены через пробел.</small>}
                <ul>
                  {report.selected.map((name, i) => (
                    <li key={i}>{name}</li>
                  ))}
                </ul>
                {report.dimension > report.selected.length && <small>Показаны первые 500 столбцов.</small>}
              </details>
            )}
            <small>
              Столбцов после подготовки: {report.prepared ?? report.dimension}.
              {cfg.top_k ? ` После отбора: ${report.dimension}.` : ''} Статистики и категории определены
              только по обучающей выборке.
            </small>
            {saved && (
              <a className="link" href={modelsBackHref()}>
                Перейти к экспериментам →
              </a>
            )}
          </section>
          <section className="panel predictions">
            <div className="tabs">
              <button className={!code ? 'active' : ''} onClick={() => setCode(false)}>
                <ListChecks size={16} />
                Прогнозы
              </button>
              <button className={code ? 'active' : ''} onClick={() => setCode(true)}>
                <Braces size={16} />
                Код Python
              </button>
            </div>
            {code ? (
              <pre>{report.code}</pre>
            ) : (
              <PredictionPreview report={report} classifier={classifier} explain={explain} />
            )}
          </section>
        </div>
      )}
    </>
  )
}

export function Practice(props: Props) {
  const [completed, set] = useState<{ config: TableConfig; taskId?: string }>()
  const { mode, param, query } = routeInfo(props.route)
  if (mode === 'jobs') {
    const taskId = query.get('task') ?? query.get('task_id') ?? undefined
    return <History studio={props.studio} taskId={taskId || undefined} />
  }
  if (mode === 'saved') return <SavedEntry {...props} id={param} />
  if (mode === 'new') {
    const from = query.get('from')
    return (
      <NewPractice
        studio={props.studio}
        upload={props.upload}
        fromTree={from === 'tree'}
        fromClassic={from === 'classic'}
      />
    )
  }
  if (mode === 'tasks')
    return <TaskList studio={props.studio} upload={props.upload} />
  if (mode === 'task')
    return <TaskEntry {...props} id={param} query={query} />
  if (mode === 'copy') return <CopyEntry {...props} id={param} />
  if (!mode) {
    const last = rememberedPracticeSession()
    if (last?.taskId) {
      return (
        <TaskEntry
          {...props}
          id={last.taskId}
          query={new URLSearchParams()}
          modeOverride={last.mode}
          remembered
        />
      )
    }
    const lastDataset = last && props.studio.datasets.find((d) => d.id === last.dataset)
    if (last && lastDataset)
      return <Workspace {...props} datasetOverride={lastDataset.id} modeOverride={last.mode} />
    const latest = latestDraft(props.studio.datasets)
    if (latest) return <Workspace {...props} datasetOverride={latest.dataset} />
    return <NewPractice studio={props.studio} upload={props.upload} />
  }
  if (!props.studio.datasets.length)
    return (
      <PracticeState
        title="Нет доступных датасетов"
        message="Загрузите таблицу или откройте раздел «Датасеты», чтобы начать работу."
        links={[{ href: '#datasets', label: 'К датасетам', primary: true }]}
      />
    )
  if (mode === 'job') {
    if (!param)
      return (
        <PracticeState
          title="Задание не найдено"
          message="В адресе не указан идентификатор задания подбора."
          links={[
            { href: '#practice/jobs', label: 'К истории подбора', primary: true },
            { href: '#models?source=job', label: 'К экспериментам' },
          ]}
        />
      )
    return completed ? (
      <Workspace
        {...props}
        completed={completed.config}
        completedJobId={param}
        completedTaskId={completed.taskId}
      />
    ) : (
      <SearchRun
        id={param}
        studio={props.studio}
        complete={(config, job) => {
          const taskId = job?.task_id ?? jobTaskId(param)
          set({ config, taskId })
        }}
      />
    )
  }
  const compareOrTune = mode === 'compare' || mode === 'tune'
  const requested = compareOrTune ? param : mode
  if (requested && !props.studio.datasets.some((d) => d.id === requested))
    return (
      <PracticeState
        title="Датасет не найден"
        message={`Набор «${requested}» отсутствует в библиотеке. Возможно, ссылка устарела или файл был удалён.`}
        links={[
          { href: '#datasets', label: 'К датасетам', primary: true },
          { href: '#models', label: 'К экспериментам' },
        ]}
      />
    )
  return <Workspace {...props} />
}

function TaskEntry({
  id,
  query,
  studio,
  upload,
  modeOverride,
  remembered,
  ...props
}: Props & {
  id?: string
  query: URLSearchParams
  modeOverride?: FormMode
  remembered?: boolean
}) {
  const [state, setState] = useState<
    | { status: 'loading' }
    | { status: 'error'; message: string; notFound?: boolean }
    | { status: 'ready'; task: Task }
  >({ status: 'loading' })
  const [attempt, retry] = useState(0)
  useEffect(() => {
    if (!id) return
    let active = true
    setState({ status: 'loading' })
    getTask(id)
      .then((task) => {
        if (active) setState({ status: 'ready', task })
      })
      .catch((e) => {
        if (!active) return
        const notFound = e instanceof TaskHttpError && e.status === 404
        if (notFound) forgetRememberedTask(id)
        setState({ status: 'error', message: (e as Error).message, notFound })
      })
    return () => {
      active = false
    }
  }, [id, attempt])
  if (!id)
    return (
      <PracticeState
        title="Задача не найдена"
        message="В адресе не указан идентификатор задачи."
        links={[
          { href: '#practice/tasks', label: 'К задачам', primary: true },
          { href: '#practice/new', label: 'Новая задача' },
        ]}
      />
    )
  if (state.status === 'loading')
    return (
      <div className="practice-page">
        <PrepareHeader upload={upload} />
        <p className="message">Открываем задачу…</p>
      </div>
    )
  if (state.status === 'error')
    return (
      <PracticeState
        title={state.notFound ? 'Задача не найдена' : 'Не удалось открыть задачу'}
        message={
          state.notFound
            ? `${remembered ? 'Последняя открытая задача' : 'Задача'} не найдена: возможно, она была удалена. Подстановка другой задачи или черновика не выполняется.`
            : state.message
        }
        links={[
          { href: '#practice/tasks', label: 'К задачам', primary: true },
          { href: '#practice/new', label: 'Новая задача' },
          { href: '#datasets', label: 'К датасетам' },
        ]}
      >
        <button className="secondary" onClick={() => retry((n) => n + 1)}>
          Повторить
        </button>
      </PracticeState>
    )
  const task = state.task
  const copyDataset = query.get('dataset')
  if (copyDataset && copyDataset !== task.config.dataset) {
    const target = studio.datasets.find((d) => d.id === copyDataset)
    if (!target)
      return (
        <PracticeState
          title="Таблица для копии не найдена"
          message={`Набор «${copyDataset}» отсутствует в библиотеке. Исходная задача не изменена.`}
          links={[
            {
              href: '#practice/task/' + encodeURIComponent(task.id) + '?mode=' + modeOf(task.config),
              label: 'К задаче',
              primary: true,
            },
            { href: '#datasets', label: 'К датасетам' },
          ]}
        />
      )
    return <TaskCopyView task={task} target={target} studio={studio} upload={upload} />
  }
  const ds = studio.datasets.find((d) => d.id === task.config.dataset)
  if (!ds)
    return (
      <PracticeState
        title="Таблица задачи не найдена"
        message={`Набор «${task.config.dataset}» задачи «${task.name}» отсутствует в библиотеке. Подстановка другой таблицы не выполняется.`}
        links={[
          { href: '#practice/tasks', label: 'К задачам', primary: true },
          { href: '#datasets', label: 'К датасетам' },
          { href: '#models?task=' + encodeURIComponent(task.id), label: 'Модели задачи' },
        ]}
      />
    )
  const missing = missingTaskColumns(task.config, ds)
  if (missing.length)
    return (
      <PracticeState
        title="Таблица не совпадает с задачей"
        message={`В наборе «${ds.name}» отсутствуют столбцы задачи: ${missing.join(', ')}. Настройки задачи не перезаписаны. Создайте копию задачи на подходящей таблице или новую задачу.`}
        links={[
          { href: '#practice/tasks', label: 'К задачам', primary: true },
          { href: '#datasets/' + encodeURIComponent(ds.id), label: 'К таблице' },
          { href: '#models?task=' + encodeURIComponent(task.id), label: 'Модели задачи' },
        ]}
      />
    )
  return (
    <Workspace
      {...props}
      task={task}
      upload={upload}
      studio={studio}
      modeOverride={modeOverride}
    />
  )
}

function PrepareHeader({ upload }: { upload: () => void }) {
  return <PracticeHeader upload={upload} />
}

function CopyEntry({ id, studio, upload, ...props }: Props & { id?: string }) {
  if (!id)
    return (
      <PracticeState
        title="Модель для копии не найдена"
        message="В адресе не указан идентификатор сохранённой модели."
        links={[{ href: '#models', label: 'К экспериментам', primary: true }]}
      />
    )
  const model = studio.saved.find((item) => item.id === id)
  if (!model)
    return (
      <PracticeState
        title="Сохранённая модель не найдена"
        message={`Запись «${id}» отсутствует в библиотеке. Возможно, она была удалена или ссылка устарела.`}
        links={[
          { href: '#models?view=saved', label: 'К моим моделям', primary: true },
          { href: '#practice/new', label: 'Новая задача' },
        ]}
      />
    )
  const cfg = model.config
  if (cfg.algorithm !== 'table')
    return (
      <PracticeState
        title="Копия настроек доступна для табличных моделей"
        message="Для классических методов откройте метод в лаборатории и перенесите совместимые настройки в практикум."
        links={[
          { href: '#models?view=saved', label: 'К моим моделям', primary: true },
          { href: '#lab/' + cfg.algorithm + '?dataset=' + encodeURIComponent(cfg.dataset), label: 'Открыть в лаборатории' },
        ]}
      />
    )
  const ds = studio.datasets.find((d) => d.id === cfg.dataset)
  if (!ds)
    return (
      <PracticeState
        title="Таблица модели не найдена"
        message={`Набор «${cfg.dataset}» отсутствует в библиотеке. Копия настроек не может быть открыта без исходной таблицы.`}
        links={[
          { href: '#models?view=saved', label: 'К моим моделям', primary: true },
          { href: '#datasets', label: 'К датасетам' },
        ]}
      />
    )
  const missing = missingTaskColumns(cfg, ds)
  if (missing.length)
    return (
      <PracticeState
        title="Таблица не совпадает с настройками модели"
        message={`В наборе «${ds.name}» отсутствуют столбцы: ${missing.join(', ')}. Копия не создаётся, обучение не запускалось.`}
        links={[
          { href: '#models?view=saved', label: 'К моим моделям', primary: true },
          { href: '#practice/task/' + encodeURIComponent(id), label: 'Открыть запись' },
        ]}
      />
    )
  return <Workspace {...props} copyModel={model} upload={upload} studio={studio} />
}

function SavedEntry({ id, studio, predict, Metrics }: Props & { id?: string }) {
  if (!id)
    return (
      <PracticeState
        title="Сохранённая модель не найдена"
        message="В адресе не указан идентификатор модели."
        links={[{ href: '#models', label: 'К экспериментам', primary: true }]}
      />
    )
  const model = studio.saved.find((m) => m.id === id)
  if (!model)
    return (
      <PracticeState
        title="Сохранённая модель не найдена"
        message={`Запись «${id}» отсутствует в библиотеке. Возможно, она была удалена или ссылка устарела.`}
        links={[{ href: '#models', label: 'К экспериментам', primary: true }]}
      />
    )
  const cfg = model.config
  // An unavailable model has no artifact on disk: show archived parameters and
  // metrics from the record without requesting /api/report.
  if (model.available === false)
    return <SavedRecord model={model} studio={studio} predict={predict} />
  if (cfg.algorithm === 'table') {
    const legacyReport = Boolean(cfg.comparison || cfg.tuning)
    const hasReport =
      model.has_report === true || (model.has_report === undefined && legacyReport)
    if (hasReport)
      return (
        <RecordReport
          key={model.id}
          model={model}
          studio={studio}
          predict={predict}
          Metrics={Metrics}
        />
      )
    return <SavedRecord model={model} studio={studio} predict={predict} />
  }
  if (model.has_report === true)
    return (
      <SavedRecord
        model={model}
        studio={studio}
        predict={predict}
        reportHref={'#models/classic/' + encodeURIComponent(model.id)}
      />
    )
  return <SavedRecord model={model} studio={studio} predict={predict} />
}

function RecordReport({
  model,
  studio,
  predict,
  Metrics,
}: {
  model: Model
  studio: Studio
  predict: (model: Model) => void
  Metrics: ComponentType<{ scores: Scores }>
}) {
  const cfg = model.config as TableConfig
  const [report, setReport] = useState<Report>()
  const [loading, load] = useState(true)
  const [error, fail] = useState('')
  useEffect(() => {
    let active = true
    load(true)
    fail('')
    api<Report>('report/' + encodeURIComponent(model.id))
      .then((data) => {
        if (active) setReport(data)
      })
      .catch((e) => {
        if (active) fail((e as Error).message || 'Не удалось загрузить сохранённый отчёт.')
      })
      .finally(() => {
        if (active) load(false)
      })
    return () => {
      active = false
    }
  }, [model.id])
  const datasetName = studio.datasets.find((d) => d.id === cfg.dataset)?.name ?? cfg.dataset
  const links: PracticeLink[] = [{ href: modelsBackHref(), label: 'К экспериментам', primary: true }]
  if (model.task_id)
    links.push({
      href: '#models?task=' + encodeURIComponent(model.task_id),
      label: 'Модели задачи',
    })
  if (cfg.tuning || model.job_id) links.push({ href: '#practice/jobs', label: 'К истории подбора' })
  if (loading)
    return (
      <div className="practice-page">
        <p className="message">Загружаем сохранённый отчёт…</p>
      </div>
    )
  if (error)
    return <PracticeState title="Не удалось открыть сохранённый отчёт" message={error} links={links} />
  if (!report)
    return (
      <PracticeState
        title="Сохранённый отчёт недоступен"
        message="Сервер не вернул отчёт для этой записи. Обучение не запускалось."
        links={links}
      />
    )
  return (
    <div className="practice-page">
      <Outcome
        report={report}
        cfg={cfg}
        datasetName={datasetName}
        save={() => undefined}
        saved={model}
        predict={predict}
        Metrics={Metrics}
        busy={false}
      />
    </div>
  )
}

type WorkspaceProps = Props & {
  completed?: TableConfig
  completedJobId?: string
  completedTaskId?: string
  datasetOverride?: string
  modeOverride?: FormMode
  task?: Task
  copyModel?: Model
}

function Workspace({
  studio,
  route,
  upload,
  onSaved,
  predict,
  Metrics,
  completed,
  completedJobId,
  completedTaskId,
  datasetOverride,
  modeOverride,
  task,
  copyModel,
}: WorkspaceProps) {
  const { mode, param, query } = routeInfo(route)
  const host: 'task' | 'copy' | 'dataset' = task ? 'task' : copyModel ? 'copy' : 'dataset'
  const existing = completed
  const copyCfg =
    copyModel && copyModel.config.algorithm === 'table' ? (copyModel.config as TableConfig) : undefined
  const stored = rememberedPracticeDataset()
  const fallback =
    studio.datasets.find((d) => d.id === stored) ??
    studio.datasets.find((d) => d.id === 'titanic') ??
    studio.datasets[0]
  const requested =
    existing?.dataset ??
    (host === 'task' && task
      ? task.config.dataset
      : host === 'copy' && copyCfg
        ? copyCfg.dataset
        : mode === 'compare' || mode === 'tune'
          ? param
          : (mode ?? datasetOverride ?? (host === 'dataset' ? stored : undefined)))
  const ds = (requested ? studio.datasets.find((d) => d.id === requested) : undefined) ?? fallback
  const missingSource = !!existing && !studio.datasets.some((d) => d.id === existing.dataset)
  const datasetUnavailable = ds.available === false
  const queryModeValue = query.get('mode')
  const queryMode: FormMode | undefined =
    queryModeValue === 'compare' || queryModeValue === 'tune' || queryModeValue === 'plain'
      ? queryModeValue
      : undefined
  const routeMode = queryMode ?? modeOverride ?? plainMode(mode)
  const [initial] = useState(() => {
    if (existing) {
      const modes = sanitizeModes(
        { comparison: existing.comparison ?? undefined, tuning: existing.tuning ?? undefined },
        existing,
      )
      return {
        cfg: cloneTableConfig(existing),
        modes,
        slot: 'main' as DraftSlot,
        transfer: undefined as Config | undefined,
        name: '',
      }
    }
    if (host === 'task' && task) {
      const work = loadTaskWork(task.id, task.revision, ds)
      const serverModes = cleanModes(sanitizeModes(task.modes, task.config), task.config.task)
      const workModes = work ? cleanModes({ ...work.modes }, work.config.task) : undefined
      const staleConflict = Boolean(
        work &&
          work.stale &&
          workModes &&
          modesSignature(work.name, work.config, workModes) !==
            modesSignature(task.name, task.config, serverModes),
      )
      if (work?.stale && !staleConflict) clearTaskWork(task.id)
      let cfg = cloneTableConfig(work ? work.config : task.config)
      const modes: DraftModes = cleanModes(
        { ...serverModes, ...(workModes ?? {}) },
        cfg.task,
      )
      if (cfg.comparison) modes.comparison = cfg.comparison
      if (cfg.tuning) modes.tuning = cfg.tuning
      if (routeMode) cfg = withMode(cfg, routeMode, modes)
      if (cfg.comparison) modes.comparison = cfg.comparison
      if (cfg.tuning) modes.tuning = cfg.tuning
      return {
        cfg,
        modes,
        slot: 'main' as DraftSlot,
        transfer: undefined as Config | undefined,
        name: work ? work.name : task.name,
        taskWorkRevision:
          work && work.stale && !staleConflict ? task.revision : (work?.revision ?? task.revision),
        staleConflict,
      }
    }
    if (host === 'copy' && copyModel && copyCfg) {
      const saved = loadCopyDraft(copyModel.id, ds)
      const baseCopy: { config: TableConfig; modes: DraftModes } = saved ?? {
        config: cloneTableConfig(copyCfg),
        modes: sanitizeModes({}, cloneTableConfig(copyCfg)),
      }
      const cfg = cloneTableConfig(baseCopy.config)
      const modes: DraftModes = cleanModes({ ...baseCopy.modes }, cfg.task)
      if (cfg.comparison) modes.comparison = cfg.comparison
      if (cfg.tuning) modes.tuning = cfg.tuning
      return {
        cfg,
        modes,
        slot: 'main' as DraftSlot,
        transfer: undefined as Config | undefined,
        name: '',
      }
    }
    let slot = activeSlot(ds.id)
    let loaded = loadDraft(ds, slot)
    if (!loaded && slot !== 'main') {
      slot = 'main'
      loaded = loadDraft(ds, slot)
      if (loaded) setActiveSlot(ds.id, 'main')
    }
    const modes: DraftModes = loaded ? { ...loaded.modes } : {}
    let base = loaded ? { ...loaded.config } : preset(ds)
    if (!loaded && routeMode === 'tune') base = { ...base, estimator: 'tree' }
    if (routeMode) base = withMode(base, routeMode, modes)
    if (base.comparison) modes.comparison = base.comparison
    if (base.tuning) modes.tuning = base.tuning
    return {
      cfg: base,
      modes,
      slot,
      transfer: loaded?.transfer,
      name: '',
    }
  })
  const [cfg, setCfg] = useState<TableConfig>(initial.cfg)
  const [draftModes, setDraftModes] = useState<DraftModes>(initial.modes)
  const [slot, setSlot] = useState<DraftSlot>(initial.slot)
  const [transferSource, setTransferSource] = useState<Config | undefined>(initial.transfer)
  const [hasMain, setHasMain] = useState(() => host === 'dataset' && !existing && !!loadDraft(ds, 'main'))
  const [hasTree, setHasTree] = useState(() => host === 'dataset' && !existing && !!loadDraft(ds, 'tree'))
  const initialStaleConflict = 'staleConflict' in initial && Boolean(initial.staleConflict)
  const initialWorkRevision =
    'taskWorkRevision' in initial
      ? (initial.taskWorkRevision ?? task?.revision ?? 0)
      : (task?.revision ?? 0)
  const [taskState, setTaskState] = useState<Task | undefined>(task)
  const currentTask = taskState ?? task
  const [taskRevision, setTaskRevision] = useState(task?.revision ?? 0)
  const [taskWorkRevision, setTaskWorkRevision] = useState(initialWorkRevision)
  const [taskName, setTaskName] = useState(initial.name || task?.name || '')
  const [serverSnapshot, setServerSnapshot] = useState(() =>
    host === 'task' && task
      ? modesSignature(
          task.name,
          task.config,
          cleanModes(sanitizeModes(task.modes, task.config), task.config.task),
        )
      : '',
  )
  const [taskSaving, setTaskSaving] = useState(false)
  const [taskError, setTaskError] = useState('')
  const [taskNotice, setTaskNotice] = useState('')
  const [taskConflict, setTaskConflict] = useState<Task | undefined>(() =>
    initialStaleConflict && task ? task : undefined,
  )
  const [taskConflictLocal, setTaskConflictLocal] = useState(initialStaleConflict)
  const [askTaskName, setAskTaskName] = useState(false)
  const [newTaskName, setNewTaskName] = useState('')
  const [newTaskError, setNewTaskError] = useState('')
  const [creatingTask, setCreatingTask] = useState(false)
  const [draftWarning, setDraftWarning] = useState(
    () => host === 'dataset' && !existing && draftConflict(ds.id, initial.slot),
  )
  const [report, setReport] = useState<Report | undefined>()
  const [reportCfg, setReportCfg] = useState<TableConfig | undefined>()
  const [reportRunId, setReportRunId] = useState<string | undefined>()
  const [runError, setRunError] = useState('')
  const [restoringRun, setRestoringRun] = useState(false)
  const [saved, remember] = useState<Model | undefined>()
  const [busy, working] = useState(!!existing)
  const [error, setError] = useState('')
  const [fieldIssues, setIssues] = useState<FieldIssue[]>([])
  const [archiveError, archiveFail] = useState('')
  const [search, filter] = useState('')
  const [step, setStep] = useState<Step>('data')
  const [types, setTypes] = useState(() =>
    ds.columns.filter((column) =>
      cfg.features.includes(column) ? cfg.categorical.includes(column) : !ds.numeric.includes(column),
    ),
  )
  const mounted = useRef(true)
  const runToken = useRef(0)
  const taskOp = useRef(0)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      runToken.current += 1
      taskOp.current += 1
    }
  }, [])
  const currentScope = (slotValue: DraftSlot = slot): RunScope | undefined => {
    if (existing) return undefined
    if (host === 'task' && currentTask) return { kind: 'task', taskId: currentTask.id }
    if (host === 'copy' && copyModel) return { kind: 'copy', modelId: copyModel.id }
    if (host === 'dataset') return { kind: 'dataset', dataset: ds.id, slot: slotValue }
    return undefined
  }
  const scope = currentScope()
  const scopeKey = scope ? runScopeKey(scope) : ''
  const savedForRun = (runId?: string): Model | undefined => {
    if (!runId) return undefined
    const taskContextId = host === 'task' && currentTask ? currentTask.id : undefined
    return studio.saved.find(
      (item) =>
        item.run_id === runId && (taskContextId ? item.task_id === taskContextId : !item.task_id),
    )
  }
  const rememberHost = (
    nextCfg: TableConfig,
    nextModes: DraftModes,
    nextName = taskName,
    targetSlot: DraftSlot = slot,
  ) => {
    if (existing) return
    if (host === 'task' && currentTask) {
      saveTaskWork(currentTask.id, taskWorkRevision, nextName, nextCfg, nextModes)
      return
    }
    if (host === 'copy' && copyModel) {
      saveCopyDraft(copyModel.id, nextCfg, nextModes)
      return
    }
    saveDraft(nextCfg, targetSlot, nextModes)
  }
  useEffect(() => {
    if (existing || missingSource) return
    if (host === 'task' && currentTask) {
      rememberPracticeDataset(ds.id)
      rememberPracticeSession(ds.id, modeOf(cfg), currentTask.id)
    } else if (host === 'copy') {
      rememberPracticeDataset(ds.id)
      rememberPracticeSession(ds.id, modeOf(cfg))
    } else if (host === 'dataset') {
      rememberPracticeDataset(ds.id)
      rememberPracticeSession(ds.id, modeOf(cfg))
    }
  }, [host, ds.id, existing, missingSource, routeMode, cfg, currentTask?.id])
  useEffect(() => {
    if (host !== 'dataset' || existing) return
    const onChange = (event: Event) => {
      const detail = (event as CustomEvent).detail as { dataset?: string; slot?: DraftSlot } | undefined
      if (detail?.dataset === ds.id && (!detail.slot || detail.slot === slot)) setDraftWarning(true)
    }
    window.addEventListener('ml-studio:practice-conflict', onChange)
    return () => window.removeEventListener('ml-studio:practice-conflict', onChange)
  }, [host, existing, ds.id, slot])
  useEffect(() => {
    if (!scope || existing) return
    const current = scope
    const ref = readRunRef(current)
    if (!ref) {
      setRestoringRun(false)
      return
    }
    let active = true
    setRestoringRun(true)
    setRunError('')
    getRun(ref.run_id)
      .then((data) => {
        if (!active) return
        if (!data || !data.report) {
          setRunError('Сервер не вернул отчёт для последнего запуска.')
          setReport(undefined)
          setReportCfg(undefined)
          setReportRunId(undefined)
          setStep('results')
          return
        }
        setReport(data.report)
        setReportCfg(data.config ? cloneTableConfig(data.config) : ref.config)
        const restoredRunId = data.run_id || ref.run_id
        setReportRunId(restoredRunId)
        remember(savedForRun(restoredRunId))
        setStep('results')
      })
      .catch((e) => {
        if (!active) return
        if (e instanceof TaskHttpError && [404, 409, 410].includes(e.status)) clearRunRef(current)
        setRunError((e as Error).message || 'Не удалось восстановить последний отчёт запуска.')
        setReport(undefined)
        setReportCfg(undefined)
        setReportRunId(undefined)
        setStep('results')
      })
      .finally(() => {
        if (active) setRestoringRun(false)
      })
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scopeKey, existing])
  useEffect(() => {
    if (!existing) return
    const jobId = completedJobId ?? param
    if (!jobId) return
    let active = true
    working(true)
    archiveFail('')
    setError('')
    api<Report>(`jobs/${encodeURIComponent(jobId)}/report`)
      .then((data) => {
        if (!active) return
        setReport(data)
        setReportCfg(cloneTableConfig(existing))
        setReportRunId(data.run_id ?? jobId)
        setStep('results')
        window.scrollTo(0, 0)
      })
      .catch((e) => {
        if (active) {
          archiveFail((e as Error).message || 'Не удалось загрузить сохранённый отчёт подбора.')
          window.scrollTo(0, 0)
        }
      })
      .finally(() => {
        if (active) working(false)
      })
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [existing, completedJobId, param])
  const persistModeDraft = (nextCfg: TableConfig, modes: DraftModes) => {
    if (nextCfg.comparison) modes.comparison = nextCfg.comparison
    if (nextCfg.tuning) modes.tuning = nextCfg.tuning
  }
  const update = (change: Partial<TableConfig>) => {
    setError('')
    setIssues([])
    const next = normalizeTable({ ...cfg, ...change }, cfg)
    const modes: DraftModes = { ...draftModes }
    if (next.task !== cfg.task) {
      if (modes.comparison)
        modes.comparison = cleanComparison(modes.comparison, next.task) ?? comparisonDefaults(next.task)
      if (modes.tuning)
        modes.tuning = cleanTuning(modes.tuning, next.task) ?? tuningDefaults(next.task)
      if (next.comparison) next.comparison = cleanComparison(next.comparison, next.task) ?? comparisonDefaults(next.task)
      if (next.tuning) next.tuning = cleanTuning(next.tuning, next.task) ?? tuningDefaults(next.task)
    }
    persistModeDraft(next, modes)
    setCfg(next)
    setDraftModes(modes)
    rememberHost(next, modes)
    if (host === 'dataset' && !existing) {
      if (slot === 'main') setHasMain(true)
      else setHasTree(true)
    }
  }
  const changeMode = (target: FormMode) => {
    if (modeOf(cfg) === target) return
    setError('')
    setIssues([])
    const modes: DraftModes = { ...draftModes }
    if (cfg.comparison) modes.comparison = cfg.comparison
    if (cfg.tuning) modes.tuning = cfg.tuning
    let next = withMode(cloneTableConfig(cfg), target, modes)
    next = normalizeTable(next, cfg)
    if (target === 'compare') {
      next.comparison = cleanComparison(next.comparison, next.task) ?? comparisonDefaults(next.task)
      modes.comparison = next.comparison
    } else if (target === 'tune') {
      next.tuning = cleanTuning(next.tuning, next.task) ?? tuningDefaults(next.task)
      modes.tuning = next.tuning
    }
    setCfg(next)
    setDraftModes(modes)
    rememberHost(next, modes)
    if (host === 'task' && currentTask) {
      const hash = '#' + taskHash(currentTask.id, target)
      if (location.hash !== hash) history.replaceState(history.state, '', hash)
    } else if (host === 'dataset' && !existing) {
      if (slot === 'main') setHasMain(true)
      else setHasTree(true)
      rememberPracticeSession(ds.id, target)
      const hash = '#' + modeHash(ds.id, target)
      if (location.hash !== hash) history.replaceState(history.state, '', hash)
    }
  }
  const openSlot = (target: DraftSlot) => {
    if (busy || host !== 'dataset' || existing) return
    setError('')
    setIssues([])
    remember(undefined)
    setActiveSlot(ds.id, target)
    const loaded = loadDraft(ds, target)
    const base = loaded ? { ...loaded.config } : preset(ds)
    const modes: DraftModes = loaded ? cleanModes(loaded.modes, base.task) : {}
    setSlot(target)
    setDraftModes(modes)
    setCfg(base)
    setTransferSource(loaded?.transfer)
    setReport(undefined)
    setReportCfg(undefined)
    setReportRunId(undefined)
    setRunError('')
    setTypes(
      ds.columns.filter((column) =>
        base.features.includes(column) ? base.categorical.includes(column) : !ds.numeric.includes(column),
      ),
    )
    setHasMain(!!loadDraft(ds, 'main'))
    setHasTree(!!loadDraft(ds, 'tree'))
    rememberPracticeDataset(ds.id)
    rememberPracticeSession(ds.id, modeOf(base))
    const hash = modeHash(ds.id, modeOf(base))
    if (location.hash.slice(1) !== hash) location.hash = hash
  }
  const mark = (selected: string[], categories = types) => {
    const features = ds.columns.filter((column) => selected.includes(column) && column !== cfg.target)
    update({ features, categorical: features.filter((column) => categories.includes(column)) })
  }
  const scopeForSave = (): RunScope | undefined => {
    if (existing) return undefined
    if (host === 'task' && currentTask) return { kind: 'task', taskId: currentTask.id }
    if (host === 'copy' && copyModel) return { kind: 'copy', modelId: copyModel.id }
    if (host === 'dataset') return { kind: 'dataset', dataset: ds.id, slot }
    return undefined
  }
  async function execute(save = false) {
    if (busy) return
    if (!save && datasetUnavailable) {
      setError(
        `Таблица «${ds.name}» недоступна: файл не найден. Обучение и подбор на ней не запускаются. Откройте копию настроек на другой версии таблицы или выберите доступную таблицу.`,
      )
      setStep('train')
      return
    }
    if (save) {
      const runId = reportRunId ?? report?.run_id ?? (existing ? (completedJobId ?? param) : undefined)
      if (!report || !reportCfg || !runId) {
        setError('Сначала выполните запуск: сохраняется только снимок выполненного запуска.')
        setStep('train')
        return
      }
      const taskId =
        host === 'task'
          ? currentTask?.id
          : existing
            ? (completedTaskId ?? jobTaskId(completedJobId ?? param ?? ''))
            : undefined
      const queryString =
        'run_id=' +
        encodeURIComponent(runId) +
        (taskId ? '&task_id=' + encodeURIComponent(taskId) : '')
      const token = ++taskOp.current
      working(true)
      setError('')
      try {
        const model = await api<Model>('save?' + queryString, cloneTableConfig(reportCfg))
        if (!mounted.current || token !== taskOp.current) return
        onSaved(model)
        remember(model)
      } catch (e) {
        if (!mounted.current || token !== taskOp.current) return
        setError((e as Error).message)
        window.scrollTo(0, 0)
      } finally {
        if (mounted.current && token === taskOp.current) working(false)
      }
      return
    }
    const issues = validateConfig(ds, cfg)
    if (issues.length) {
      setIssues(issues)
      setError('Исправьте отмеченные поля перед запуском.')
      setStep(issues[0].step)
      window.setTimeout(() => focusIssue(issues[0]), 0)
      return
    }
    const launchCfg = cloneTableConfig(cfg)
    const token = ++runToken.current
    working(true)
    setError('')
    setIssues([])
    setRunError('')
    try {
      if (launchCfg.tuning) {
        const taskId = host === 'task' ? currentTask?.id : undefined
        const url = 'jobs' + (taskId ? '?task_id=' + encodeURIComponent(taskId) : '')
        const job = await api<{ id: string }>(url, launchCfg)
        if (!mounted.current || token !== runToken.current) return
        if (taskId) rememberJobTask(job.id, taskId)
        working(false)
        location.hash = 'practice/job/' + job.id
        return
      }
      const data = await api<Report>('train', launchCfg)
      if (!mounted.current || token !== runToken.current) return
      setReport(data)
      setReportCfg(launchCfg)
      const runId = data.run_id
      setReportRunId(runId)
      remember(undefined)
      setStep('results')
      if (runId) {
        const targetScope = scopeForSave()
        if (targetScope) rememberRunRef(targetScope, runId, launchCfg)
      }
      window.scrollTo(0, 0)
    } catch (e) {
      if (!mounted.current || token !== runToken.current) return
      setError((e as Error).message)
      window.scrollTo(0, 0)
    } finally {
      if (mounted.current && token === runToken.current) working(false)
    }
  }
  const applyReportSettings = () => {
    if (!reportCfg) return
    const next = cloneTableConfig(reportCfg)
    const modes: DraftModes = { ...draftModes }
    if (next.task !== cfg.task) {
      if (modes.comparison)
        modes.comparison = cleanComparison(modes.comparison, next.task) ?? comparisonDefaults(next.task)
      if (modes.tuning)
        modes.tuning = cleanTuning(modes.tuning, next.task) ?? tuningDefaults(next.task)
    }
    if (next.comparison) modes.comparison = next.comparison
    if (next.tuning) modes.tuning = next.tuning
    setCfg(next)
    setDraftModes(modes)
    setTypes(
      ds.columns.filter((column) =>
        next.features.includes(column) ? next.categorical.includes(column) : !ds.numeric.includes(column),
      ),
    )
    setError('')
    setIssues([])
    remember(savedForRun(reportRunId))
    rememberHost(next, modes)
    if (host === 'task' && currentTask) {
      const hash = '#' + taskHash(currentTask.id, modeOf(next))
      if (location.hash !== hash) history.replaceState(history.state, '', hash)
    } else if (host === 'dataset' && !existing) {
      rememberPracticeSession(ds.id, modeOf(next))
      const hash = '#' + modeHash(ds.id, modeOf(next))
      if (location.hash !== hash) history.replaceState(history.state, '', hash)
    }
  }
  const gotoIssue = (issue: FieldIssue) => {
    setStep(issue.step)
    window.setTimeout(() => focusIssue(issue), 0)
  }
  const focusIssue = (issue: FieldIssue) => {
    const element = document.getElementById('practice-field-' + issue.field)
    if (!element) return
    element.scrollIntoView({ block: 'center', behavior: 'smooth' })
    const control = element.matches('input, select, textarea, button')
      ? element
      : element.querySelector<HTMLElement>('input, select, textarea, button')
    ;(control ?? element).focus?.({ preventScroll: true })
  }
  const fieldError = (field: string) => fieldIssues.find((issue) => issue.field === field)?.message
  const invalid = (field: string) => Boolean(fieldError(field))
  const FieldError = ({ field }: { field: string }) => {
    const message = fieldError(field)
    return message ? (
      <small className="pilot-field-error" role="alert">
        {message}
      </small>
    ) : null
  }
  const saveTask = async (overwrite = false) => {
    if (!currentTask || host !== 'task' || taskSaving) return
    if (datasetUnavailable) {
      setTaskError(
        'Таблица задачи недоступна: файл не найден. Сохранение настроек на неё невозможно — создайте копию на доступной версии таблицы.',
      )
      return
    }
    if (taskConflict && !overwrite) {
      setTaskError(
        'Задача изменена в другой вкладке. Загрузите актуальную версию или явно разрешите перезапись поверх серверной ревизии.',
      )
      return
    }
    const name = taskName.trim()
    if (!name) {
      setTaskError('Введите название задачи.')
      return
    }
    const modes: DraftModes = { ...draftModes }
    if (cfg.comparison) modes.comparison = cfg.comparison
    if (cfg.tuning) modes.tuning = cfg.tuning
    const cleanedModes = cleanModes(modes, cfg.task)
    const token = ++taskOp.current
    setTaskSaving(true)
    setTaskError('')
    setTaskNotice('')
    try {
      const updated = await updateTask(currentTask.id, {
        name,
        config: cloneTableConfig(cfg),
        modes: cleanedModes,
        revision: overwrite && taskConflict ? taskConflict.revision : taskRevision,
      })
      if (!mounted.current || token !== taskOp.current) return
      const nextCfg = cloneTableConfig(updated.config)
      const nextModes = sanitizeModes(updated.modes, updated.config)
      setTaskState(updated)
      setTaskRevision(updated.revision)
      setTaskWorkRevision(updated.revision)
      setTaskName(updated.name)
      setCfg(nextCfg)
      setDraftModes(nextModes)
      setTypes(
        ds.columns.filter((column) =>
          nextCfg.features.includes(column)
            ? nextCfg.categorical.includes(column)
            : !ds.numeric.includes(column),
        ),
      )
      setServerSnapshot(modesSignature(updated.name, updated.config, nextModes))
      clearTaskWork(updated.id)
      setTaskConflict(undefined)
      setTaskConflictLocal(false)
      setTaskNotice('Задача сохранена.')
    } catch (e) {
      if (!mounted.current || token !== taskOp.current) return
      if (e instanceof TaskHttpError && e.status === 409) {
        let latest = e.current
        if (!latest) latest = await getTask(currentTask.id).catch(() => undefined)
        if (!mounted.current || token !== taskOp.current) return
        setTaskConflictLocal(false)
        setTaskConflict(latest)
        setTaskError(e.message || 'Задача изменена в другой вкладке.')
      } else {
        setTaskError((e as Error).message)
      }
    } finally {
      if (mounted.current && token === taskOp.current) setTaskSaving(false)
    }
  }
  const loadLatestTask = async () => {
    if (!currentTask) return
    setTaskError('')
    const latest = await getTask(currentTask.id).catch((e) => {
      if (mounted.current) setTaskError((e as Error).message)
      return undefined
    })
    if (!latest || !mounted.current) return
    const nextCfg = cloneTableConfig(latest.config)
    const nextModes = sanitizeModes(latest.modes, latest.config)
    setTaskState(latest)
    setTaskRevision(latest.revision)
    setTaskWorkRevision(latest.revision)
    setTaskName(latest.name)
    setCfg(nextCfg)
    setDraftModes(nextModes)
    setTypes(
      ds.columns.filter((column) =>
        nextCfg.features.includes(column)
          ? nextCfg.categorical.includes(column)
          : !ds.numeric.includes(column),
      ),
    )
    setServerSnapshot(modesSignature(latest.name, latest.config, nextModes))
    clearTaskWork(latest.id)
    setTaskConflict(undefined)
    setTaskConflictLocal(false)
    setTaskNotice('Загружена актуальная версия задачи.')
  }
  const updateTaskName = (value: string) => {
    setTaskName(value)
    setTaskNotice('')
    rememberHost(cfg, draftModes, value)
  }
  const openSaveTask = () => {
    if (datasetUnavailable) {
      setError(
        `Таблица «${ds.name}» недоступна: файл не найден. Сохранить задачу или копию на ней нельзя — выберите доступную версию таблицы.`,
      )
      return
    }
    const suggested =
      taskName || `${ds.name}${host === 'copy' ? ' · копия настроек' : ` · ${tableName(cfg)}`}`
    setNewTaskName(suggested)
    setNewTaskError('')
    setAskTaskName(true)
  }
  const createNamedTask = async () => {
    if (creatingTask) return
    if (datasetUnavailable) {
      setNewTaskError(
        'Таблица недоступна: файл не найден. Сохранить задачу или копию на неё нельзя — выберите доступную версию таблицы.',
      )
      return
    }
    const name = newTaskName.trim()
    if (!name) {
      setNewTaskError('Введите название задачи.')
      return
    }
    const modes: DraftModes = { ...draftModes }
    if (cfg.comparison) modes.comparison = cfg.comparison
    if (cfg.tuning) modes.tuning = cfg.tuning
    const cleanedModes = cleanModes(modes, cfg.task)
    const token = ++taskOp.current
    setCreatingTask(true)
    setNewTaskError('')
    try {
      const created = await createTask({
        name,
        config: cloneTableConfig(cfg),
        modes: cleanedModes,
      })
      if (!mounted.current || token !== taskOp.current) return
      if (host === 'copy' && copyModel) clearCopyDraft(copyModel.id)
      setAskTaskName(false)
      setCreatingTask(false)
      rememberPracticeDataset(ds.id)
      location.hash = taskHash(created.id, modeOf(created.config))
    } catch (e) {
      if (!mounted.current || token !== taskOp.current) return
      setNewTaskError((e as Error).message)
      setCreatingTask(false)
    }
  }
  if (existing && !report) {
    if (archiveError)
      return (
        <PracticeState
          title="Не удалось открыть отчёт подбора"
          message={archiveError}
          links={[
            { href: '#practice/jobs', label: 'К истории подбора', primary: true },
            { href: '#models?source=job', label: 'К экспериментам' },
          ]}
        />
      )
    return (
      <div className="practice-page">
        <p className="message">Загружаем сохранённый отчёт…</p>
      </div>
    )
  }
  if (existing && report) {
    const jobId = completedJobId ?? param
    const jobTask = completedTaskId ?? jobTaskId(jobId ?? '')
    return (
      <div className="practice-page">
        <Outcome
          report={report}
          cfg={reportCfg ?? existing}
          datasetName={missingSource ? existing.dataset : ds.name}
          back={
            jobTask
              ? { href: '#practice/task/' + encodeURIComponent(jobTask) + '?mode=tune', label: 'К задаче' }
              : { href: '#practice/jobs', label: 'К истории подбора' }
          }
          save={() => execute(true)}
          saved={saved}
          predict={predict}
          Metrics={Metrics}
          busy={busy}
        />
      </div>
    )
  }
  const columns = ds.columns.filter((column) => column !== cfg.target)
  const shown = columns.filter((column) => column.toLowerCase().includes(search.trim().toLowerCase()))
  const excluded = ds.missing[ds.columns.indexOf(cfg.target)] ?? 0
  const numeric = cfg.features.length - cfg.categorical.length
  const cv = cfg.tuning ?? cfg.comparison
  const changeCV = (change: Partial<ComparisonSettings>) =>
    cfg.tuning
      ? update({ tuning: { ...cfg.tuning, ...change } })
      : update({ comparison: { ...cfg.comparison!, ...change } })
  const currentSnapshot =
    host === 'task' ? modesSignature(taskName, cfg, draftModes) : ''
  const dirty = host === 'task' && currentSnapshot !== serverSnapshot
  const stale = Boolean(reportCfg && configSignature(cfg) !== configSignature(reportCfg))
  const reportTarget = reportCfg ?? cfg
  const taskId = currentTask?.id
  const otherDatasets = studio.datasets.filter(
    (item) => item.id !== ds.id && item.available !== false,
  )
  const trainExplanation = () => {
    const available = Math.max(0, ds.rows - excluded)
    const testRows = Math.min(available, Math.ceil((available * cfg.test) / 100))
    const trainRows = Math.max(0, available - testRows)
    const rowsText = `Строк с известной целью: ${available}. Обучение: ${trainRows}. Тест: ${testRows} (${cfg.test}%).`
    if (cfg.tuning) {
      const t = cfg.tuning
      return `${rowsText} Подбор ${tuningMethodNames[t.method]} переберёт до ${t.trials} вариантов на обучающей части по метрике ${metricNames[t.metric] ?? t.metric} (разбиений: ${t.folds}, лимит ${t.timeout} с). Выбранная попытка один раз проверяется на тестовой части.`
    }
    if (cfg.comparison) {
      const c = cfg.comparison
      return `${rowsText} Сравнение baseline, линейной/логистической модели, дерева, леса и бустинга по метрике ${metricNames[c.metric] ?? c.metric} (разбиений: ${c.folds}) идёт на обучающей части; лучшая модель один раз проверяется на тестовой.`
    }
    return `${rowsText} Модель «${tableName(cfg)}» обучается и настраивается на обучающей части, итоговые метрики считаются на тестовой.`
  }
  const renderDataStep = () => (
    <section className="panel setup pilot-step-panel">
      <div className="panel-head">
        <Database size={19} />
        <h2>Данные</h2>
      </div>
      <div className="settings">
        <p className="pilot-step-hint">
          Выберите таблицу, цель и тип задачи. Здесь же видно, сколько строк доступно после
          исключения пропусков в цели.
        </p>
        <label className={invalid('dataset') ? 'pilot-field-invalid' : undefined}>
          Таблица
          <div className="select has-icon">
            <Database size={16} />
            <select
              id="practice-field-dataset"
              value={ds.id}
              disabled={host === 'copy'}
              aria-invalid={invalid('dataset') || undefined}
              onChange={(e) => {
                if (host === 'task' && currentTask) {
                  if (e.target.value !== ds.id)
                    location.hash =
                      'practice/task/' +
                      encodeURIComponent(currentTask.id) +
                      '?dataset=' +
                      encodeURIComponent(e.target.value)
                  return
                }
                location.hash =
                  (cfg.tuning
                    ? 'practice/tune/'
                    : cfg.comparison
                      ? 'practice/compare/'
                      : 'practice/') + encodeURIComponent(e.target.value)
              }}
            >
              {studio.datasets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} · {item.rows} строк
                  {item.available === false ? ' · файл недоступен' : ''}
                </option>
              ))}
            </select>
            <ChevronDown size={16} />
          </div>
          <FieldError field="dataset" />
          {host === 'task' && otherDatasets.length > 0 && (
            <small>
              Выбор другой таблицы откроет явную копию задачи с проверкой столбцов; исходная задача не
              изменится.
            </small>
          )}
          {host === 'copy' && <small>Копия настроек привязана к таблице исходной модели.</small>}
        </label>
        <label className={invalid('target') ? 'pilot-field-invalid' : undefined}>
          Целевой столбец
          <select
            id="practice-field-target"
            value={cfg.target}
            aria-invalid={invalid('target') || undefined}
            onChange={(e) => {
              const next = preset(ds, e.target.value)
              setTypes(
                ds.columns.filter(
                  (column) => !ds.numeric.includes(column) || next.categorical.includes(column),
                ),
              )
              update({
                target: next.target,
                task: next.task,
                comparison: cfg.comparison
                  ? { ...cfg.comparison, metric: comparisonDefaults(next.task).metric }
                  : null,
                tuning: cfg.tuning
                  ? { ...cfg.tuning, metric: comparisonDefaults(next.task).metric }
                  : null,
                features: next.features,
                categorical: next.categorical,
              })
            }}
          >
            {ds.columns.map((column) => (
              <option key={column}>{column}</option>
            ))}
          </select>
          <FieldError field="target" />
        </label>
        <label className={invalid('task') ? 'pilot-field-invalid' : undefined}>
          Тип задачи
          <select
            id="practice-field-task"
            value={cfg.task}
            onChange={(e) => {
              const nextTask = e.target.value as TableConfig['task']
              update({
                task: nextTask,
                comparison: cfg.comparison
                  ? { ...cfg.comparison, metric: comparisonDefaults(nextTask).metric }
                  : null,
                tuning: cfg.tuning
                  ? { ...cfg.tuning, metric: comparisonDefaults(nextTask).metric }
                  : null,
              })
            }}
          >
            <option value="classification">Классификация</option>
            <option value="regression">Регрессия</option>
          </select>
          <FieldError field="task" />
        </label>
        <div className="pilot-data-summary">
          <p>
            С целью: <b>{Math.max(0, ds.rows - excluded)}</b> из {ds.rows}. Исключено из-за пропусков в
            цели: {excluded}.
          </p>
          <small>
            {ds.columns.length} столбцов · признаков: {numeric < 0 ? 0 : cfg.features.length} ·{' '}
            {cfg.task === 'classification' ? 'классификация' : 'регрессия'}
          </small>
          {(host === 'task' || host === 'copy') && (
            <p className="pilot-task-linkline">
              <a href={'#datasets/' + encodeURIComponent(ds.id)}>Открыть таблицу в «Датасетах»</a>
            </p>
          )}
        </div>
      </div>
    </section>
  )
  const renderPrepStep = () => (
    <section className="panel variables pilot-step-panel">
      <div className="panel-head">
        <ListChecks size={19} />
        <h2>Подготовка</h2>
        <span className="badge">
          {cfg.features.length} из {columns.length}
        </span>
        <button className="link" onClick={() => mark([...cfg.features, ...shown])}>
          Выбрать {search ? 'найденные' : 'все'}
        </button>
        <button className="link" onClick={() => mark([])}>
          Снять все
        </button>
      </div>
      <FieldError field="features" />
      <FieldError field="categorical" />
      <div className="feature-tools">
        <label className="search">
          <Search size={16} />
          <input
            id="practice-field-features"
            placeholder="Поиск по столбцам"
            value={search}
            aria-invalid={invalid('features') || invalid('categorical') || undefined}
            onChange={(e) => filter(e.target.value)}
          />
        </label>
        <small>
          Числа: {numeric} · Категории: {cfg.categorical.length}
        </small>
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Столбец</th>
              <th>Тип</th>
              <th>Пропуски</th>
              <th>Уникальных</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((column) => {
              const index = ds.columns.indexOf(column)
              const checked = cfg.features.includes(column)
              return (
                <tr key={column} className={checked ? 'selected' : ''}>
                  <td>
                    <label>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          mark(
                            checked
                              ? cfg.features.filter((item) => item !== column)
                              : [...cfg.features, column],
                          )
                        }
                      />
                      {column}
                    </label>
                  </td>
                  <td>
                    <select
                      aria-label={'Тип: ' + column}
                      value={types.includes(column) ? 'category' : 'number'}
                      onChange={(e) => {
                        const next =
                          e.target.value === 'category'
                            ? [...types, column]
                            : types.filter((item) => item !== column)
                        setTypes(next)
                        mark(cfg.features, next)
                      }}
                    >
                      <option value="number">Число</option>
                      <option value="category">Категория</option>
                    </select>
                  </td>
                  <td>{ds.missing[index] || '—'}</td>
                  <td>{ds.counts[index]}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {!shown.length && <p>Нет доступных столбцов</p>}
      </div>
      <div className="prep">
        <h3>Подготовка данных</h3>
        <div className="prep-options">
          <label className={invalid('impute') ? 'pilot-field-invalid' : undefined}>
            Пропуски в числах
            <select
              id="practice-field-impute"
              disabled={!numeric}
              value={cfg.impute}
              onChange={(e) => update({ impute: e.target.value as TableConfig['impute'] })}
            >
              <option value="median">Медиана</option>
              <option value="mean">Среднее</option>
              <option value="most_frequent">Мода</option>
            </select>
          </label>
          <label className={invalid('category_impute') ? 'pilot-field-invalid' : undefined}>
            В категориях
            <select
              id="practice-field-category_impute"
              disabled={!cfg.categorical.length}
              value={cfg.category_impute}
              onChange={(e) =>
                update({ category_impute: e.target.value as TableConfig['category_impute'] })
              }
            >
              <option value="most_frequent">Мода</option>
              <option value="constant">Отдельная категория</option>
            </select>
          </label>
          <label className="normalize">
            Стандартизация
            <button
              id="practice-field-scale"
              role="switch"
              disabled={!numeric}
              aria-label="Стандартизация"
              aria-checked={cfg.scale}
              onClick={() => update({ scale: !cfg.scale })}
            >
              <i />
            </button>
          </label>
        </div>
        <small>Категории → One-Hot. Новые значения при прогнозе не создают лишних столбцов.</small>
        <div className="practice-engineering">
          <label className={invalid('interactions') ? 'pilot-field-invalid' : undefined}>
            <input
              id="practice-field-interactions"
              type="checkbox"
              checked={!!cfg.interactions}
              disabled={numeric < 2}
              onChange={(e) => update({ interactions: e.target.checked })}
            />
            Парные произведения
          </label>
          <label className={invalid('top_k') ? 'pilot-field-invalid' : undefined}>
            Отбор по F-статистике
            <select
              id="practice-field-top_k"
              value={cfg.top_k ?? 0}
              onChange={(e) => update({ top_k: +e.target.value })}
            >
              <option value={0}>Без отбора</option>
              {[1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 100].map((n) => (
                <option key={n} value={n}>
                  Оставить до {n}
                </option>
              ))}
            </select>
          </label>
        </div>
        <FieldError field="interactions" />
        <FieldError field="top_k" />
        <small>
          {numeric < 2
            ? 'Для произведений нужны два числовых признака. '
            : `Произведения первых ${Math.min(numeric, 6)} числовых признаков добавляются до стандартизации. `}
          Отбор после кодирования, только на обучении{cv ? ' каждого разбиения' : ''}.{' '}
          <a href="#course/3/5">L04 · Отбор признаков</a>
        </small>
      </div>
    </section>
  )
  const renderTrainStep = () => (
    <section className="panel setup pilot-step-panel pilot-train-panel">
        <div className="panel-head">
          <Settings2 size={19} />
          <h2>Обучение</h2>
          {cv && <span className="badge">{modeLabel(modeOf(cfg))}</span>}
        </div>
        <div className="settings">
          <div className="compare-toggle pilot-mode-toggle" role="group" aria-label="Режим практикума">
            <button aria-pressed={!cv} disabled={busy} onClick={() => changeMode('plain')}>
              Одна модель
            </button>
            <button aria-pressed={!!cfg.comparison} disabled={busy} onClick={() => changeMode('compare')}>
              Сравнение моделей
            </button>
            <button aria-pressed={!!cfg.tuning} disabled={busy} onClick={() => changeMode('tune')}>
              Подбор
            </button>
          </div>
          {!cfg.comparison && (
            <label className={invalid('estimator') ? 'pilot-field-invalid' : undefined}>
              Алгоритм
              <select
                id="practice-field-estimator"
                value={cfg.estimator}
                disabled={busy}
                aria-invalid={invalid('estimator') || undefined}
                onChange={(e) => update({ estimator: e.target.value as TableConfig['estimator'] })}
              >
                {(['baseline', 'linear', 'tree', 'forest', 'boost'] as Estimator[])
                  .filter(
                    (key) =>
                      !cfg.tuning ||
                      (key !== 'baseline' && (key !== 'linear' || cfg.task === 'classification')),
                  )
                  .map((estimator) => (
                    <option key={estimator} value={estimator}>
                      {tableName({ ...cfg, estimator })}
                    </option>
                  ))}
              </select>
              <FieldError field="estimator" />
            </label>
          )}
          {cfg.tuning && (
            <div
              id="practice-field-tuning"
              className={invalid('tuning') ? 'pilot-field-invalid' : undefined}
              tabIndex={-1}
            >
              <TuneOptions cfg={cfg} change={(tuning) => update({ tuning })} />
              <FieldError field="tuning" />
            </div>
          )}
          {!cfg.tuning &&
            (cfg.comparison || cfg.estimator === 'tree' || cfg.estimator === 'forest') && (
              <label className={invalid('depth') ? 'pilot-field-invalid' : undefined}>
                {cfg.comparison ? 'Глубина дерева и леса' : 'Максимальная глубина'}: {cfg.depth}
                <input
                  id="practice-field-depth"
                  type="range"
                  min={1}
                  max={30}
                  value={cfg.depth}
                  disabled={busy}
                  onChange={(e) => update({ depth: +e.target.value })}
                />
              </label>
            )}
          <FieldError field="depth" />
          {cv && (
            <div className="cv-options">
              <label className={invalid('cv-metric') ? 'pilot-field-invalid' : undefined}>
                Метрика
                <select
                  id="practice-field-cv-metric"
                  value={cv.metric}
                  aria-invalid={invalid('cv-metric') || undefined}
                  onChange={(e) =>
                    changeCV({ metric: e.target.value as ComparisonSettings['metric'] })
                  }
                >
                  {(cfg.task === 'classification'
                    ? (['f1', 'accuracy'] as const)
                    : (['mae', 'rmse'] as const)
                  ).map((key) => (
                    <option key={key} value={key}>
                      {metricNames[key]}
                    </option>
                  ))}
                </select>
                <FieldError field="cv-metric" />
              </label>
              <label className={invalid('cv-folds') ? 'pilot-field-invalid' : undefined}>
                Разбиения
                <select
                  id="practice-field-cv-folds"
                  value={cv.folds}
                  aria-invalid={invalid('cv-folds') || undefined}
                  onChange={(e) => changeCV({ folds: +e.target.value })}
                >
                  {[2, 3, 4, 5, 6, 7, 8, 9, 10].map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
                <FieldError field="cv-folds" />
              </label>
            </div>
          )}
          <div className="pilot-split-fields">
            <label className={`slider${invalid('test') ? ' pilot-field-invalid' : ''}`}>
              <span className="row spread">
                Тестовая выборка<b>{cfg.test}%</b>
              </span>
              <input
                id="practice-field-test"
                type="range"
                min={10}
                max={50}
                step={5}
                value={cfg.test}
                disabled={busy}
                onChange={(e) => update({ test: +e.target.value })}
              />
              <FieldError field="test" />
            </label>
            <label className={invalid('seed') ? 'pilot-field-invalid' : undefined}>
              Случайное зерно (seed)
              <input
                id="practice-field-seed"
                type="number"
                min={0}
                max={4294967295}
                step={1}
                value={cfg.seed}
                disabled={busy}
                aria-invalid={invalid('seed') || undefined}
                onChange={(e) => update({ seed: Math.max(0, Math.trunc(Number(e.target.value))) })}
              />
              <FieldError field="seed" />
            </label>
          </div>
          <small>
            С целью: {Math.max(0, ds.rows - excluded)} из {ds.rows}. Исключено: {excluded}.
            {cfg.comparison && ' Тест — только для лучшей модели.'}
            {cfg.tuning && ' Финальный тест выполняется один раз после выбора попытки.'}
          </small>
          <div className="pilot-run-explain" role="note">
            <b>Что произойдёт при запуске</b>
            <p>{trainExplanation()}</p>
            <small>
              Таблица «{ds.name}» · цель «{cfg.target}» · признаков: {cfg.features.length} ·
              категориальных: {cfg.categorical.length} · {modeLabel(modeOf(cfg))} · seed {cfg.seed}.
            </small>
            <small>
              Обучение начинается только по кнопке; до запуска настройки можно сохранить в задачу без
              обучения.
            </small>
          </div>
          <button
            className="primary train"
            disabled={!cfg.features.length || busy || datasetUnavailable}
            title={
              datasetUnavailable
                ? 'Таблица недоступна: файл не найден. Обучение и подбор не запускаются.'
                : undefined
            }
            onClick={() => execute()}
          >
            {busy ? <LoaderCircle className="spin" /> : <Play fill="currentColor" />}
            {busy
              ? cfg.comparison
                ? 'Сравниваем…'
                : 'Выполняется…'
              : cfg.tuning
                ? 'Запустить подбор'
                : cfg.comparison
                  ? 'Сравнить модели'
                  : 'Обучить модель'}
          </button>
          {busy && !cfg.tuning && (
            <small className="pilot-run-warning" role="status">
              Дождитесь результата на этой странице: при переходе несохранённый запуск можно потерять.
            </small>
          )}
        </div>
    </section>
  )
  const renderResultsStep = () => (
    <>
      {restoringRun && !report && <p className="message">Восстанавливаем последний отчёт запуска…</p>}
      {runError && (
        <section className="panel pilot-run-error" role="alert">
          <h2>Не удалось восстановить отчёт запуска</h2>
          <p>{runError}</p>
          <p>
            Повторное обучение не запускалось. Если запуск устарел или недоступен, измените настройки
            и выполните запуск снова.
          </p>
          <div className="row pilot-new-warning-actions">
            <button className="primary" onClick={() => setStep('train')}>
              К обучению
            </button>
            <button
              className="secondary"
              onClick={() => {
                if (scope) clearRunRef(scope)
                setRunError('')
              }}
            >
              Скрыть сообщение
            </button>
          </div>
        </section>
      )}
      {report && reportCfg ? (
        <Outcome
          report={report}
          cfg={reportTarget}
          datasetName={missingSource ? reportTarget.dataset : ds.name}
          edit={busy ? undefined : (estimator) => {
            if (estimator) {
              update({ estimator, comparison: null })
              if (host === 'task' && currentTask) {
                const hash = '#' + taskHash(currentTask.id, 'plain')
                if (location.hash !== hash) history.replaceState(history.state, '', hash)
              } else if (host === 'dataset' && !existing) {
                rememberPracticeSession(ds.id, 'plain')
                const hash = '#' + modeHash(ds.id, 'plain')
                if (location.hash !== hash) history.replaceState(history.state, '', hash)
              }
            }
            setStep('train')
            window.scrollTo(0, 0)
          }}
          save={() => execute(true)}
          saved={saved}
          predict={predict}
          Metrics={Metrics}
          busy={busy}
          stale={stale}
          returnSettings={applyReportSettings}
        />
      ) : (
        !restoringRun &&
        !runError && (
          <section className="panel pilot-results-empty">
            <h2>Результатов пока нет</h2>
            <p>
              Отчёт появится здесь после запуска. Форма уже сохраняет выбранные данные, признаки,
              подготовку, разбиение и параметры всех режимов — обучение выполняется только по кнопке.
            </p>
            <ul>
              <li>Шаг «Данные»: таблица и цель — {cfg.target || 'не выбрана'}.</li>
              <li>Шаг «Подготовка»: признаков: {cfg.features.length}.</li>
              <li>Шаг «Обучение»: режим — {modeLabel(modeOf(cfg))}.</li>
            </ul>
            <button className="primary" onClick={() => setStep('train')}>
              Перейти к обучению
            </button>
          </section>
        )
      )}
    </>
  )
  return (
    <div className="practice-page">
      <PracticeHeader
        upload={upload}
        historyDataset={ds.id}
        taskId={host === 'task' ? currentTask?.id : undefined}
      />
      {datasetUnavailable && (
        <div className="pilot-conflict pilot-dataset-warning" role="alert">
          <b>Таблица «{ds.name}» недоступна: файл не найден</b>
          <small>
            Настройки открыты для просмотра с предупреждением. Запускать обучение и подбор, сохранять
            задачу или копировать настройки на эту таблицу нельзя. Выберите другую доступную версию
            таблицы{host === 'task' ? ' в поле «Таблица» — откроется явная копия задачи' : ''}.
          </small>
          <div className="row pilot-new-warning-actions">
            <a className="secondary" href="#datasets">
              К датасетам
            </a>
            {host === 'dataset' && otherDatasets.length > 0 && (
              <label className="pilot-task-copy-select">
                Другая версия…
                <select
                  aria-label="Выбрать другую доступную таблицу"
                  value=""
                  onChange={(e) => {
                    if (!e.target.value) return
                    location.hash =
                      (cfg.tuning
                        ? 'practice/tune/'
                        : cfg.comparison
                          ? 'practice/compare/'
                          : 'practice/') + encodeURIComponent(e.target.value)
                  }}
                >
                  <option value="">Выберите таблицу</option>
                  {otherDatasets.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} · {item.rows} строк
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        </div>
      )}
      {host === 'task' && currentTask && (
        <section className="pilot-task-bar" aria-label="Именованная задача">
          <div className="pilot-task-card-main">
            <label>
              Название задачи
              <input
                id="practice-field-task-name"
                value={taskName}
                disabled={taskSaving || busy}
                aria-invalid={!taskName.trim() || undefined}
                onChange={(e) => updateTaskName(e.target.value)}
              />
            </label>
            <small>
              {ds.name} · цель: {cfg.target} · признаков: {cfg.features.length} · ревизия {taskRevision}
            </small>
          </div>
          <div className="pilot-task-status" role="status" aria-live="polite">
            {dirty ? 'Есть несохранённые изменения' : 'Сохранено'}
            {taskNotice && ` · ${taskNotice}`}
          </div>
          <div className="row pilot-task-actions">
            <button
              className="primary"
              disabled={taskSaving || busy || datasetUnavailable || Boolean(taskConflict)}
              title={
                datasetUnavailable
                  ? 'Таблица задачи недоступна: сохранить настройки на неё нельзя.'
                  : taskConflict
                    ? 'Задача изменена в другой вкладке: загрузите актуальную версию или явно разрешите перезапись.'
                    : undefined
              }
              onClick={() => saveTask(false)}
            >
              {taskSaving ? 'Сохраняем…' : 'Сохранить задачу'}
            </button>
            <a
              className="secondary"
              href={'#models?task=' + encodeURIComponent(currentTask.id)}
            >
              Модели задачи
            </a>
            {otherDatasets.length > 0 && (
              <label className="pilot-task-copy-select">
                Копия на другой таблице…
                <select
                  aria-label="Создать копию задачи на другой таблице"
                  value=""
                  onChange={(e) => {
                    if (!e.target.value) return
                    location.hash =
                      'practice/task/' +
                      encodeURIComponent(currentTask.id) +
                      '?dataset=' +
                      encodeURIComponent(e.target.value)
                  }}
                >
                  <option value="">Выберите таблицу</option>
                  {otherDatasets.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
          {taskError && (
            <div className="message error" role="alert">
              {taskError}
            </div>
          )}
          {taskConflict && (
            <div className="pilot-conflict" role="alert">
              <b>Задача уже изменена в другой вкладке</b>
              <small>
                {taskConflictLocal
                  ? `В другой вкладке сохранена серверная ревизия ${taskConflict.revision}. Ваши несохранённые правки остались в этой вкладке; обычное «Сохранить задачу» не перезапишет сервер.`
                  : `Сервер хранит более свежую ревизию ${taskConflict.revision}. Загрузите её или явно сохраните свои изменения поверх — молча чужой вариант не перезаписывается.`}
              </small>
              <div className="row pilot-new-warning-actions">
                <button className="secondary" onClick={() => loadLatestTask()}>
                  Загрузить актуальную версию
                </button>
                <button
                  className="secondary pilot-danger"
                  disabled={datasetUnavailable || taskSaving}
                  onClick={() => saveTask(true)}
                >
                  Разрешить перезапись поверх ревизии {taskConflict.revision}
                </button>
              </div>
            </div>
          )}
          {!taskConflict && taskError && taskRevision > 0 && /изменен|ревиз|устарел/i.test(taskError) && (
            <div className="row pilot-new-warning-actions">
              <button className="secondary" onClick={() => loadLatestTask()}>
                Загрузить актуальную версию с сервера
              </button>
            </div>
          )}
        </section>
      )}
      {host === 'copy' && copyModel && copyCfg && (
        <section className="pilot-copy-bar" aria-label="Копия настроек модели">
          <div>
            <b>Копия настроек модели{modelName(copyModel) ? ` «${modelName(copyModel)}»` : ''}</b>
            <small>
              Независимая копия для таблицы «{ds.name}». Исходная модель и её отчёт не изменяются,
              обучение не запускалось.
            </small>
            {copyModel.available === false && (
              <small className="pilot-task-warning">
                Файл исходной модели недоступен на диске: копируются только сохранённые настройки, без
                отчёта и прогноза.
              </small>
            )}
          </div>
          <div className="row pilot-task-actions">
            <button
              className="primary"
              disabled={datasetUnavailable}
              title={
                datasetUnavailable
                  ? 'Таблица недоступна: сохранить копию как задачу на ней нельзя.'
                  : undefined
              }
              onClick={openSaveTask}
            >
              Сохранить как задачу
            </button>
            <a className="secondary" href="#models?view=saved">
              К моим моделям
            </a>
          </div>
        </section>
      )}
      {host === 'dataset' && (
        <div className="pilot-workspace-bar">
          <div>
            <b>{ds.name}</b>
            <small>
              цель: {cfg.target} · признаков: {cfg.features.length} · {modeLabel(modeOf(cfg))}
              {missingSource ? ' · исходная таблица не найдена' : ''}
            </small>
          </div>
          <div className="row pilot-task-actions">
            <button
              className="secondary"
              disabled={datasetUnavailable}
              title={
                datasetUnavailable
                  ? 'Таблица недоступна: сохранить задачу на ней нельзя.'
                  : undefined
              }
              onClick={openSaveTask}
            >
              Сохранить задачу
            </button>
          </div>
        </div>
      )}
      {askTaskName && (
        <section className="panel pilot-save-box" role="form" aria-label="Сохранить задачу">
          <h2>{host === 'copy' ? 'Сохранить копию как задачу' : 'Сохранить задачу'}</h2>
          <p>
            Сохранятся имя, таблица, цель, признаки, подготовка, разбиение и параметры всех режимов.
            Обучение не запускается.
          </p>
          <label>
            Название задачи
            <input
              autoFocus
              value={newTaskName}
              onChange={(e) => setNewTaskName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') createNamedTask()
              }}
              aria-invalid={!newTaskName.trim() || undefined}
            />
          </label>
          {newTaskError && (
            <div className="message error" role="alert">
              {newTaskError}
            </div>
          )}
          <div className="row pilot-new-warning-actions">
            <button
              className="primary"
              disabled={creatingTask || datasetUnavailable}
              title={
                datasetUnavailable
                  ? 'Таблица недоступна: сохранить задачу или копию на ней нельзя.'
                  : undefined
              }
              onClick={createNamedTask}
            >
              {creatingTask ? 'Сохраняем…' : 'Сохранить задачу'}
            </button>
            <button
              className="secondary"
              disabled={creatingTask}
              onClick={() => {
                setAskTaskName(false)
                setNewTaskError('')
              }}
            >
              Отмена
            </button>
          </div>
        </section>
      )}
      {draftWarning && (
        <div className="pilot-conflict" role="status">
          <b>Черновик открыт в нескольких вкладках</b>
          <small>
            В другой вкладке сохранены отличия. Ваши правки сохранены отдельно и не перезаписали чужие;
            текущая вкладка продолжает работать со своей версией.
          </small>
        </div>
      )}
      {!existing && host === 'dataset' && slot === 'main' && hasMain && hasTree && (
        <div className="pilot-draft-switch">
          <span className="pilot-draft-switch-title">Основной черновик</span>
          <button className="link" disabled={busy} onClick={() => openSlot('tree')}>
            Открыть черновик дерева
          </button>
        </div>
      )}
      {!existing && host === 'dataset' && slot === 'tree' && hasTree && hasMain && (
        <div className="pilot-draft-switch">
          <span className="pilot-draft-switch-title">Дерево из лаборатории</span>
          <button className="link" disabled={busy} onClick={() => openSlot('main')}>
            Открыть основной черновик
          </button>
        </div>
      )}
      {!existing && host === 'dataset' && transferSource && (
        <TransferNotice
          key={`${slot}:${ds.id}`}
          studio={studio}
          dataset={ds.id}
          source={transferSource}
          onClose={() => {
            clearDraftTransfer(ds.id, slot)
            setTransferSource(undefined)
          }}
        />
      )}
      {error && (
        <div role="alert" className="message error">
          {error}
        </div>
      )}
      <div className="pilot-steps" role="tablist" aria-label="Шаги задачи">
        {STEPS.map((item, index) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={step === item.id}
            className={step === item.id ? 'active' : ''}
            onClick={() => setStep(item.id)}
          >
            <span className="pilot-step-num">{index + 1}</span>
            {item.label}
            {item.id === 'results' && report && !stale && (
              <span className="pilot-step-mark" aria-label="есть отчёт">
                ✓
              </span>
            )}
          </button>
        ))}
      </div>
      {fieldIssues.length > 0 && (
        <section className="panel pilot-validation" role="alert" aria-label="Ошибки в настройках">
          <h2>Проверьте поля перед запуском</h2>
          <ul>
            {fieldIssues.map((issue, index) => (
              <li key={`${issue.field}:${index}`}>
                <button className="link" onClick={() => gotoIssue(issue)}>
                  {issue.message}
                </button>
                <small>
                  Шаг «{STEPS.find((item) => item.id === issue.step)?.label ?? issue.step}»
                </small>
              </li>
            ))}
          </ul>
        </section>
      )}
      <fieldset className="pilot-form-fieldset" disabled={busy && !existing}>
        {step === 'data' && renderDataStep()}
        {step === 'prep' && renderPrepStep()}
        {step === 'train' && renderTrainStep()}
        {step === 'results' && renderResultsStep()}
      </fieldset>
    </div>
  )
}

function modelName(model: Model) {
  return typeof model.name === 'string' ? model.name.trim() : ''
}
