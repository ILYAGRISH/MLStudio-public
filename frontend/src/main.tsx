import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  BookOpen,
  Bookmark,
  Check,
  ChevronDown,
  CircleHelp,
  Database,
  FileSpreadsheet,
  Table2,
  FlaskConical,
  History,
  LoaderCircle,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  X,
} from 'lucide-react'
import '@fontsource-variable/onest'
import {
  api,
  algorithms,
  isLine,
  type Algorithm,
  defaults,
  download,
  feature,
  metrics,
  request,
  type Config,
  type Dataset,
  type Model,
  type Result,
  type Studio,
} from './api'
import { Chart } from './Chart'
import { Metrics } from './Metrics'
export type { Config, Result } from './api'
export type { Config as ClassicConfig, Result as ClassicResult } from './api'
import { Practice } from './Practice'
import Datasets from './Datasets'
import LabCatalog from './LabCatalog'
import { LabShell } from './LabNavigation'
import { findLabTool } from './labTools'
import SavedModels from './SavedModels'
import { openClassicInPractice, openTreeInPractice } from './practiceTransfer'
import { Exploration } from './Exploration'
import { AISettingsButton } from './AISettings'
import { ExplainabilityIce } from './ExplainabilityIce'
import {
  classicHash,
  courseReturnLecture,
  datasetHash,
  parseRoute,
  readClassicConfig,
  readCourseReturn,
  readCourseSources,
  readTreeConfig,
  rememberClassicLast,
  rememberCourseReturn,
  rememberCourseSource,
  rememberRecentTool,
  supportsClassic,
  theoryHref,
  theoryLectureIndex,
  validateClassicConfig,
  withDistinctDatasetNames,
  writeClassicConfig,
  writeTreeConfig,
  type CourseSources,
} from './navigation'
import './style.css'
import './lab.css'
import './navigation.css'

const Course = lazy(() => import('./Course'))
const Explainability = lazy(() => import('./Explainability'))
const Reinforcement = lazy(() => import('./Reinforcement'))
const Neural = lazy(() => import('./Neural'))
const Convolution = lazy(() => import('./Convolution'))
const Optimizers = lazy(() => import('./Optimizers'))
const Architectures = lazy(() => import('./Architectures'))
const Recurrent = lazy(() => import('./Recurrent'))
const Forecast = lazy(() => import('./Forecast'))
const CharLab = lazy(() => import('./CharLab'))
const Attention = lazy(() => import('./Attention'))
const Decoding = lazy(() => import('./Decoding'))
const VisionTokens = lazy(() => import('./VisionTokens'))
const NewsLab = lazy(() => import('./NewsLab'))
const Segmentation = lazy(() => import('./Segmentation'))
const Upsampling = lazy(() => import('./Upsampling'))
const Detection = lazy(() => import('./Detection'))
const PhotoLab = lazy(() => import('./PhotoLab'))
const MetricLearning = lazy(() => import('./MetricLearning'))
const ClipLab = lazy(() => import('./ClipLab'))
const LatentLab = lazy(() => import('./LatentLab'))
const Generative = lazy(() => import('./Generative'))
const nav = [
  ['lab', 'Лаборатория', FlaskConical],
  ['practice', 'Практикум', Table2],
  ['course', 'Курс МГУ', BookOpen],
  ['datasets', 'Датасеты', Database],
  ['models', 'Эксперименты', History],
] as const
const getRoute = () => location.hash.slice(1) || 'course'

function classicDataset(studio: Studio, algorithm: Algorithm) {
  const usable = studio.datasets.filter((d) => supportsClassic(algorithm, d))
  const key = isLine(algorithm) ? 'students' : algorithm === 'tree' ? 'iris' : 'wine'
  return usable.find((d) => d.id === key) ?? usable[0]
}

function classicConfig(ds: Dataset, algorithm: Algorithm): Config {
  if (algorithm === 'tree') {
    const stored = readTreeConfig(ds)
    if (stored) return stored
  }
  const stored = readClassicConfig(ds, algorithm)
  if (stored) return stored
  return defaults(ds, algorithm)
}

function sameRunId(left: string | undefined, right: string | undefined) {
  if (!left || !right) return false
  const normalize = (value: string) => value.toLowerCase().replace(/-/g, '')
  return normalize(left) === normalize(right)
}

function extractResult<T extends object>(raw: T & { run_id?: unknown }): { data: Result; runId?: string } {
  if ('report' in raw && raw.report && typeof raw.report === 'object') {
    const wrapped = raw as unknown as { run_id?: unknown; report: Result }
    return {
      data: wrapped.report,
      runId: typeof wrapped.run_id === 'string' ? wrapped.run_id : undefined,
    }
  }
  const copy: Record<string, unknown> = { ...raw }
  const runId = typeof copy.run_id === 'string' ? copy.run_id : undefined
  delete copy.run_id
  return { data: copy as unknown as Result, runId }
}

function addSaved(studio: Studio, model: Model): Studio {
  return {
    ...studio,
    saved: [model, ...studio.saved.filter((item) => item.id !== model.id)],
  }
}

const failure = (e: unknown) => (e instanceof Error ? e.message : 'Ошибка приложения')

function Select({
  value,
  options,
  onChange,
  label,
  display = (s) => s,
  icon = false,
}: {
  value: string
  options: string[]
  onChange: (v: string) => void
  label: string
  display?: (v: string) => string
  icon?: boolean
}) {
  return (
    <div className={'select ' + (icon ? 'has-icon' : '')}>
      {icon && <Database size={17} />}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        title={display(value)}
      >
        {options.map((s) => (
          <option key={s} value={s}>
            {display(s)}
          </option>
        ))}
      </select>
      <ChevronDown size={16} />
    </div>
  )
}

function Slider({
  title,
  min,
  max,
  value,
  change,
  step = 1,
  suffix = '',
}: {
  title: string
  min: number
  max: number
  value: number
  change: (n: number) => void
  step?: number
  suffix?: string
}) {
  return (
    <label className="slider">
      <span className="row spread">
        {title}
        <b>
          {value}
          {suffix}
        </b>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => change(+e.target.value)}
        style={{
          background: `linear-gradient(to right,var(--violet) ${((value - min) * 100) / (max - min)}%,#e7e8f0 0)`,
        }}
      />
      <span className="ends row spread">
        <span>
          {min}
          {suffix}
        </span>
        <span>
          {max}
          {suffix}
        </span>
      </span>
    </label>
  )
}

export type Run = { config: Config; data: Result; runId?: string }

function AlgorithmMenu({
  cfg,
  choose,
  busy,
}: {
  cfg: Config
  choose: (a: Algorithm) => void
  busy: boolean
}) {
  const [visible, setVisible] = useState(false)
  const menu = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const outside = (e: PointerEvent) => {
      if (!menu.current?.contains(e.target as Node)) setVisible(false)
    }
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setVisible(false)
    }
    document.addEventListener('pointerdown', outside)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [])
  return (
    <div ref={menu} className="algorithm-menu">
      <h1>
        <button
          disabled={busy}
          aria-expanded={visible}
          title="Выбрать алгоритм"
          onClick={() => setVisible(!visible)}
        >
          {algorithms[cfg.algorithm].title}
          <span className="badge">
            {algorithms[cfg.algorithm].short} <ChevronDown size={16} />
          </span>
        </button>
      </h1>
      {visible && (
        <div className="panel choices">
          <small>Выберите алгоритм</small>
          {(Object.keys(algorithms) as Algorithm[]).map((a) => (
            <button
              key={a}
              onClick={() => {
                setVisible(false)
                choose(a)
              }}
              className={a === cfg.algorithm ? 'current' : ''}
            >
              <span>
                {algorithms[a].title}
                <small>{algorithms[a].hint}</small>
              </span>
              {a === cfg.algorithm && <Check size={17} />}
            </button>
          ))}
          <a className="choices-all" href="#lab" onClick={() => setVisible(false)}>
            Все инструменты
          </a>
        </div>
      )}
    </div>
  )
}

function Lab({
  studio,
  cfg,
  setCfg,
  chooseAlgorithm,
  chooseDataset,
  theoryRoute,
  run,
  train,
  busy,
  training,
  upload,
  save,
  trainingError,
}: {
  studio: Studio
  cfg: Config
  setCfg: (config: Config) => void
  chooseAlgorithm: (algorithm: Algorithm) => void
  chooseDataset: (datasetId: string) => void
  theoryRoute: string
  run?: Run
  train: (config: Config) => void
  busy: boolean
  training?: boolean
  upload: () => void
  save: () => void
  trainingError: string
}) {
  const line = isLine(cfg.algorithm)
  const datasets = studio.datasets.filter((d) => (line ? d.numeric.length >= 2 : d.target))
  const ds = datasets.find((d) => d.id === cfg.dataset)
  if (!ds) return <div className="panel empty">Для этого метода нет подходящего набора данных.</div>
  const unavailable = ds.available === false
  const update = (changes: Partial<Config>) => setCfg({ ...cfg, ...changes })
  const dirty =
    !run || Object.keys(cfg).some((key) => run.config[key as keyof Config] !== cfg[key as keyof Config])
  const numericColumns = ds.numeric
  function chooseTarget(target: string) {
    const nums = numericColumns.filter((n) => n !== target)
    update({ target, x: nums[0], y: nums[1] })
  }
  const uploaded = cfg.dataset.includes('.')
  return (
    <>
      <div className="lab">
        <section className="panel controls">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Параметры</h2>
            <button
              className="icon"
              title="Сбросить параметры"
              onClick={() => {
                const next = defaults(ds, cfg.algorithm)
                if (next.algorithm === 'tree') writeTreeConfig(next)
                setCfg(next)
              }}
            >
              <RotateCcw size={17} />
            </button>
          </div>
          <div className="fields">
            <div>
              <div className="row spread field-title">
                Датасет
                <button className="link" onClick={upload}>
                  <Upload size={14} />
                  Загрузить
                </button>
              </div>
              <Select
                label="Датасет"
                icon
                value={cfg.dataset}
                options={datasets.map((d) => d.id)}
                display={(id) => datasets.find((d) => d.id === id)!.name}
                onChange={chooseDataset}
              />
            </div>
            {uploaded && !line && (
              <label>
                Целевой столбец
                <Select
                  label="Целевой столбец"
                  value={cfg.target}
                  options={ds.targets}
                  onChange={chooseTarget}
                />
              </label>
            )}
            {line ? (
              <div className="line-inputs">
                <label>
                  Признак X
                  <Select
                    label="Признак X"
                    options={ds.numeric}
                    value={cfg.x}
                    display={(v) => feature(ds.id, v)}
                    onChange={(x) => update({ x, target: x === cfg.target ? cfg.x : cfg.target })}
                  />
                </label>
                <label>
                  Прогнозируем Y
                  <Select
                    label="Прогнозируем Y"
                    options={ds.numeric}
                    value={cfg.target}
                    display={(v) => feature(ds.id, v)}
                    onChange={(target) => update({ target, x: target === cfg.x ? cfg.target : cfg.x })}
                  />
                </label>
              </div>
            ) : (
              <div className="axis-inputs">
                {(['x', 'y'] as const).map((axis) => (
                  <div className="axis-field" key={axis}>
                    <b>{axis.toUpperCase()}</b>
                    <Select
                      label={'Признак ' + axis.toUpperCase()}
                      options={ds.numeric.filter((col) => col !== cfg.target)}
                      value={cfg[axis]}
                      display={(v) => feature(ds.id, v)}
                      onChange={(v) => {
                        const other = axis === 'x' ? 'y' : 'x'
                        update({ [axis]: v, [other]: v === cfg[other] ? cfg[axis] : cfg[other] })
                      }}
                    />
                  </div>
                ))}
              </div>
            )}
            <div className="rule" />
            {cfg.algorithm === 'knn' && (
              <>
                <Slider
                  title="Число соседей (k)"
                  value={cfg.k}
                  min={1}
                  max={31}
                  change={(k) => update({ k })}
                />
                <label>
                  Расстояние
                  <Select
                    label="Расстояние"
                    options={Object.keys(metrics)}
                    display={(v) => metrics[v]}
                    value={cfg.metric}
                    onChange={(metric) => update({ metric })}
                  />
                </label>
              </>
            )}
            {cfg.algorithm === 'tree' && (
              <>
                <Slider
                  title="Глубина дерева"
                  min={1}
                  max={10}
                  value={cfg.depth}
                  change={(depth) => update({ depth })}
                />
                <Slider
                  title="Мин. строк в листе"
                  min={1}
                  max={30}
                  value={cfg.leaf}
                  change={(leaf) => update({ leaf })}
                />
                <label>
                  Критерий
                  <Select
                    label="Критерий"
                    value={cfg.criterion}
                    options={['gini', 'entropy']}
                    display={(v) => (v === 'gini' ? 'Индекс Джини' : 'Энтропия')}
                    onChange={(criterion) => update({ criterion })}
                  />
                </label>
              </>
            )}
            {cfg.algorithm === 'gd' && (
              <>
                <Slider
                  title="Скорость (α)"
                  min={0.01}
                  max={1}
                  step={0.01}
                  value={cfg.rate}
                  change={(rate) => update({ rate })}
                />
                <Slider
                  title="Число шагов"
                  min={1}
                  max={100}
                  value={cfg.steps}
                  change={(steps) => update({ steps })}
                />
              </>
            )}
            {cfg.algorithm === 'linear' && (
              <div className="method-tip">
                <b>Метод наименьших квадратов</b>
                <p>Подбираем прямую с минимальной суммой квадратов ошибок на обучающих данных.</p>
                <button className="link" disabled={busy} onClick={() => chooseAlgorithm('gd')}>
                  Сравнить с градиентным спуском →
                </button>
              </div>
            )}
            <Slider
              title="Тестовая выборка"
              value={cfg.test}
              min={10}
              max={50}
              step={5}
              suffix="%"
              change={(test) => update({ test })}
            />
            {cfg.algorithm === 'knn' && (
              <label
                className="row spread"
                title="StandardScaler: среднее и масштаб вычисляются на обучающей выборке"
              >
                Стандартизация
                <button
                  role="switch"
                  aria-checked={cfg.scale}
                  aria-label="Стандартизация"
                  onClick={() => update({ scale: !cfg.scale })}
                >
                  <i />
                </button>
              </label>
            )}
            <button
              className="primary train"
              onClick={() => train(cfg)}
              disabled={busy || unavailable}
              title={unavailable ? 'Файл датасета недоступен — загрузите таблицу заново или выберите другой набор.' : undefined}
            >
              {busy ? (
                <>
                  <LoaderCircle className="spin" />
                  Выполняется…
                </>
              ) : (
                <>
                  <Play size={17} fill="currentColor" />
                  Обучить модель
                </>
              )}
            </button>
          </div>
        </section>
        <div className="result">
          {training && (
            <div className="message" role="status">
              Дождитесь результата на этой странице: при переходе несохранённый запуск можно потерять.
            </div>
          )}
          {unavailable ? (
            <div className="message error">
              Файл датасета «{ds.name}» недоступен. Обучение и перенос в практикум отключены; загрузите
              таблицу заново или выберите другой набор.
            </div>
          ) : trainingError ? (
            <div className="message error">{trainingError}</div>
          ) : (
            dirty &&
            run && (
              <div className="message">
                Показан предыдущий результат. Нажмите «Обучить модель», чтобы применить изменения.
              </div>
            )
          )}
          {run && run.config.algorithm === cfg.algorithm ? (
            <>
              <Chart
                key={`${run.config.algorithm}:${run.runId ?? ''}`}
                data={run.data}
                config={run.config}
                runId={run.runId}
              />
              <Metrics scores={run.data.scores} />
              {(run.data.used !== studio.datasets.find((d) => d.id === run.config.dataset)?.rows ||
                run.data.used > 1500) && (
                <small>
                  После исключения пропусков: {run.data.used} строк. Точек на графике:{' '}
                  {run.data.points.length}.
                </small>
              )}
            </>
          ) : (
            <div className="panel empty">
              {busy ? 'Обучаем модель…' : 'Настройте параметры и запустите обучение.'}
            </div>
          )}
        </div>
      </div>
    </>
  )
}

function NotFound({
  title,
  message,
  backHref,
  backLabel,
  secondaryHref,
  secondaryLabel,
}: {
  title: string
  message: string
  backHref: string
  backLabel: string
  secondaryHref?: string
  secondaryLabel?: string
}) {
  return (
    <div className="panel empty navigation-missing">
      <CircleHelp size={30} />
      <h1>{title}</h1>
      <p>{message}</p>
      <div className="row navigation-actions">
        <a className="primary" href={backHref}>
          {backLabel}
        </a>
        {secondaryHref && <a className="secondary" href={secondaryHref}>{secondaryLabel}</a>}
      </div>
    </div>
  )
}

function App() {
  const [route, navigate] = useState(getRoute)
  const parsed = parseRoute(route)
  const page = parsed.path.split('/')[0] || 'course'
  const activeSection =
    parsed.view === 'practice' &&
    (parsed.path === 'practice/saved' || parsed.path.startsWith('practice/saved/'))
      ? 'models'
      : page
  useEffect(() => {
    const titles: Record<string, string> = {
      course: 'ML Studio — Курс МГУ',
      lab: 'ML Studio — Лаборатория',
      practice: 'ML Studio — Практикум',
      datasets: 'ML Studio — Датасеты',
      models: 'ML Studio — Эксперименты',
    }
    if (titles[page]) document.title = titles[page]
  }, [page])
  const classicView = parsed.view === 'classic'
  const classicRouteAlgorithm = parsed.view === 'classic' ? parsed.algorithm : undefined
  const classicRouteDataset = parsed.view === 'classic' ? parsed.datasetId : undefined
  const classicRouteRun = parsed.view === 'classic' ? parsed.runId : undefined
  const classicRouteCopy = parsed.view === 'classic' ? parsed.copyId : undefined
  const currentTool =
    parsed.view === 'lab' || parsed.view === 'classic' ? findLabTool(parsed.path) : undefined
  const [studio, setStudio] = useState<Studio>()
  const displayDatasets = useMemo(
    () => withDistinctDatasetNames(studio?.datasets ?? []),
    [studio?.datasets],
  )
  const displayStudio = useMemo(
    () => (studio ? { ...studio, datasets: displayDatasets } : undefined),
    [studio, displayDatasets],
  )
  const [cfg, setCfg] = useState<Config>()
  const classicRef = useRef<Config | undefined>(undefined)
  classicRef.current = cfg
  const [run, setRun] = useState<Run>()
  const runRef = useRef<Run | undefined>(undefined)
  runRef.current = run
  const currentRouteRef = useRef(route)
  currentRouteRef.current = route
  const copyAppliedRef = useRef('')
  const [busy, setBusy] = useState(false)
  const [toast, notify] = useState('')
  const [error, setError] = useState('')
  const [loadError, setLoadError] = useState('')
  const [courseSources, setCourseSources] = useState<CourseSources>(() => readCourseSources())
  const [dialog, show] = useState<'upload' | 'help' | 'about' | Model>()
  const [dialogError, setDialogError] = useState('')
  const [runLoading, setRunLoading] = useState(false)
  const [runError, setRunError] = useState('')
  const [copyError, setCopyError] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const version = useRef(0)
  const busySeq = useRef(0)
  const trainRequestRef = useRef<{ id: number; busyToken: number; route: string } | null>(null)
  const [classicTraining, setClassicTraining] = useState(false)
  function setRunState(next: Run | undefined) {
    runRef.current = next
    setRun(next)
  }
  function startBusy() {
    const token = ++busySeq.current
    setBusy(true)
    return token
  }
  function finishBusy(token: number) {
    if (busySeq.current === token) setBusy(false)
  }
  function stopBusy() {
    busySeq.current++
    setBusy(false)
  }
  function cancelTrain() {
    const active = trainRequestRef.current
    if (!active) return
    trainRequestRef.current = null
    version.current++
    setClassicTraining(false)
    finishBusy(active.busyToken)
  }
  function commitClassic(next: Config) {
    classicRef.current = next
    setCfg(next)
    if (next.algorithm === 'tree') writeTreeConfig(next)
    writeClassicConfig(next)
    rememberClassicLast(next)
  }
  useEffect(() => {
    const change = () => {
      const next = getRoute()
      const previous = currentRouteRef.current
      if (next !== previous) cancelTrain()
      if (previous.startsWith('course/') && next.startsWith('lab/')) {
        const tool = findLabTool(parseRoute(next).path)
        const lecture = courseReturnLecture(previous)
        if (tool && (lecture === undefined || lecture === theoryLectureIndex(tool.theory)))
          rememberCourseReturn(tool.path, previous)
      }
      currentRouteRef.current = next
      navigate(next)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    api<Studio>('studio')
      .then(setStudio)
      .catch((e) => setLoadError(failure(e)))
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    if (currentTool) rememberRecentTool(currentTool.path)
  }, [currentTool?.path, parsed.view])
  useEffect(() => {
    const active = trainRequestRef.current
    if (active && active.route !== route) cancelTrain()
  }, [route])
  useEffect(() => {
    if (!classicView || !classicRouteAlgorithm) return
    if (classicRouteRun || classicRouteCopy) return
    cancelTrain()
    if (runRef.current) setRunState(undefined)
    if (!studio) return
    const target =
      classicRouteDataset !== undefined
        ? studio.datasets.find((d) => d.id === classicRouteDataset)
        : classicDataset(studio, classicRouteAlgorithm)
    if (!target) return
    if (classicRouteDataset !== undefined && !supportsClassic(classicRouteAlgorithm, target)) return
    const prev = classicRef.current
    if (prev && prev.algorithm === classicRouteAlgorithm && prev.dataset === target.id) return
    version.current++
    stopBusy()
    setError('')
    setRunState(undefined)
    commitClassic(classicConfig(target, classicRouteAlgorithm))
  }, [studio, classicView, classicRouteAlgorithm, classicRouteDataset, classicRouteRun, classicRouteCopy])
  useEffect(() => {
    if (!classicView || !classicRouteCopy) {
      copyAppliedRef.current = ''
      if (copyError) setCopyError('')
      return
    }
    if (!studio || !classicRouteAlgorithm || classicRouteRun) return
    const key = `${classicRouteCopy}|${classicRouteAlgorithm}`
    if (copyAppliedRef.current === key) return
    const model = studio.saved.find((item) => item.id === classicRouteCopy)
    if (!model || model.config.algorithm === 'table' || model.config.algorithm !== classicRouteAlgorithm) {
      copyAppliedRef.current = key
      setCopyError('Сохранённая модель не найдена или относится к другому методу.')
      return
    }
    const next = model.config
    const dataset = studio.datasets.find((item) => item.id === next.dataset)
    if (!dataset || !supportsClassic(next.algorithm, dataset)) {
      copyAppliedRef.current = key
      setCopyError('Датасет сохранённой модели недоступен для выбранного метода.')
      return
    }
    if (classicRouteDataset !== undefined && classicRouteDataset !== next.dataset) {
      copyAppliedRef.current = key
      setCopyError('Настройки сохранённой модели относятся к другому датасету.')
      return
    }
    const checked = validateClassicConfig(next, dataset)
    if (!checked || checked.algorithm !== classicRouteAlgorithm) {
      copyAppliedRef.current = key
      setCopyError('Сохранённые настройки модели не прошли проверку.')
      return
    }
    copyAppliedRef.current = key
    cancelTrain()
    version.current++
    stopBusy()
    setError('')
    setCopyError('')
    setRunState(undefined)
    commitClassic({ ...checked })
    const hash = classicHash(checked.algorithm, checked.dataset, { copy: classicRouteCopy })
    if (getRoute() !== hash) {
      history.replaceState(history.state, '', '#' + hash)
      navigate(hash)
    }
  }, [
    studio,
    classicView,
    classicRouteAlgorithm,
    classicRouteDataset,
    classicRouteCopy,
    classicRouteRun,
  ])
  useEffect(() => {
    if (!classicView || !classicRouteRun) {
      setRunLoading(false)
      setRunError('')
      return
    }
    const algorithmError = (actual: Algorithm) =>
      `Запуск ${classicRouteRun} относится к другому методу (${algorithms[actual].title}), а не к «${algorithms[classicRouteAlgorithm!].title}». Откройте его в нужном инструменте.`
    const datasetError = (actual: string) => {
      const actualName = studio?.datasets.find((item) => item.id === actual)?.name ?? actual
      const expectedName =
        studio?.datasets.find((item) => item.id === classicRouteDataset)?.name ?? classicRouteDataset
      return `Запуск ${classicRouteRun} относится к другому датасету (${actualName}), а не к «${expectedName}». Настройки не подменены.`
    }
    const validateRoute = (config: Config | undefined) => {
      if (!config || !Object.hasOwn(algorithms, config.algorithm))
        return 'Этот запуск не относится к классическим методам. Откройте его в «Экспериментах».'
      if (config.algorithm !== classicRouteAlgorithm) return algorithmError(config.algorithm)
      if (classicRouteDataset !== undefined && config.dataset !== classicRouteDataset)
        return datasetError(config.dataset)
      return ''
    }
    if (runRef.current && sameRunId(runRef.current.runId, classicRouteRun)) {
      const cachedError = validateRoute(runRef.current.config)
      if (cachedError) {
        setRunLoading(false)
        setRunError(cachedError)
        return
      }
      setRunLoading(false)
      setRunError('')
      return
    }
    if (!studio || !classicRouteAlgorithm) return
    let active = true
    cancelTrain()
    stopBusy()
    if (runRef.current && !sameRunId(runRef.current.runId, classicRouteRun))
      setRunState(undefined)
    setRunLoading(true)
    setRunError('')
    setError('')
    api<{ run_id?: string; config: Config; report: Result }>(
      'runs/' + encodeURIComponent(classicRouteRun),
    )
      .then((response) => {
        if (!active) return
        if (
          response.run_id !== undefined &&
          (typeof response.run_id !== 'string' ||
            !sameRunId(response.run_id, classicRouteRun))
        ) {
          throw new Error('Ответ сервера относится к другому запуску.')
        }
        const config = response.config
        const mismatch = validateRoute(config)
        if (mismatch) throw new Error(mismatch)
        const verified = config as Config
        const dataset = studio.datasets.find((item) => item.id === verified.dataset)
        if (!dataset || !supportsClassic(verified.algorithm, dataset))
          throw new Error('Датасет запуска недоступен в библиотеке.')
        version.current++
        commitClassic({ ...verified })
        const restored: Run = {
          config: { ...verified },
          data: response.report,
          runId: response.run_id ?? classicRouteRun,
        }
        setRunState(restored)
        const hash = classicHash(verified.algorithm, verified.dataset, { run: restored.runId })
        if (getRoute() !== hash) {
          history.replaceState(history.state, '', '#' + hash)
          navigate(hash)
        }
        setRunLoading(false)
      })
      .catch((e) => {
        if (!active) return
        setRunState(undefined)
        setRunError(failure(e))
        setRunLoading(false)
      })
    return () => {
      active = false
    }
  }, [studio, classicView, classicRouteAlgorithm, classicRouteDataset, classicRouteRun])
  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => notify(''), 3700)
    return () => clearTimeout(t)
  }, [toast])
  useEffect(() => {
    setDialogError('')
  }, [dialog])
  useEffect(() => {
    if (cfg?.algorithm === 'tree') writeTreeConfig(cfg)
  }, [cfg])
  async function train(config: Config) {
    const source = studio?.datasets.find((item) => item.id === config.dataset)
    if (source?.available === false) {
      setError('Файл датасета недоступен. Обучение отключено; загрузите таблицу заново или выберите другой набор.')
      return
    }
    const requestRoute = getRoute()
    const v = ++version.current
    const busyToken = startBusy()
    trainRequestRef.current = { id: v, busyToken, route: requestRoute }
    setClassicTraining(true)
    setError('')
    try {
      const raw = await api<Result & { run_id?: string }>('train', config)
      const active =
        trainRequestRef.current?.id === v &&
        v === version.current &&
        getRoute() === requestRoute
      if (!active) return
      const { data, runId } = extractResult(raw)
      trainRequestRef.current = null
      setClassicTraining(false)
      const nextRun: Run = { data, config, runId }
      setRunState(nextRun)
      if (runId) {
        const hash = classicHash(config.algorithm, config.dataset, { run: runId })
        if (getRoute() !== hash) {
          history.replaceState(history.state, '', '#' + hash)
          navigate(hash)
        }
      }
    } catch (e) {
      const active =
        trainRequestRef.current?.id === v &&
        v === version.current &&
        getRoute() === requestRoute
      if (active) setError(failure(e))
    } finally {
      if (trainRequestRef.current?.id === v) {
        trainRequestRef.current = null
        setClassicTraining(false)
      }
      finishBusy(busyToken)
    }
  }
  function applyClassic(next: Config) {
    cancelTrain()
    version.current++
    stopBusy()
    setError('')
    setRunState(undefined)
    commitClassic(next)
    const hash = classicHash(next.algorithm, next.dataset)
    if (getRoute() !== hash) location.hash = hash
  }
  function chooseAlgorithm(algorithm: Algorithm) {
    if (!studio || !cfg || algorithm === cfg.algorithm) return
    let next: Config
    if (isLine(algorithm) === isLine(cfg.algorithm)) next = { ...cfg, algorithm }
    else {
      const current = studio.datasets.find((d) => d.id === cfg.dataset)
      if (current && cfg.dataset.includes('.') && (isLine(algorithm) || current.target))
        next = classicConfig(current, algorithm)
      else {
        const fallback = classicDataset(studio, algorithm)
        if (!fallback) return
        next = classicConfig(fallback, algorithm)
      }
    }
    applyClassic(next)
  }
  function chooseDataset(id: string) {
    if (!studio || !cfg) return
    const ds = studio.datasets.find((d) => d.id === id)
    if (!ds || !supportsClassic(cfg.algorithm, ds)) return
    applyClassic(classicConfig(ds, cfg.algorithm))
  }
  async function save() {
    if (!run?.runId) return
    const target = run
    const busyToken = startBusy()
    try {
      const model = await api<Model>(
        `save?run_id=${encodeURIComponent(target.runId!)}`,
        target.config,
      )
      setStudio((s) => s && addSaved(s, model))
      notify('Модель сохранена в «Экспериментах»')
    } catch (e) {
      notify(failure(e))
    } finally {
      finishBusy(busyToken)
    }
  }
  async function fileAction(file?: File) {
    if (!file || busy) return
    const fd = new FormData()
    fd.append('file', file)
    const busyToken = startBusy()
    setDialogError('')
    try {
      if (typeof dialog === 'object') {
        const res = await request('predict/' + dialog.id, fd)
        download(await res.blob(), 'predictions.xlsx')
        show(undefined)
        finishBusy(busyToken)
      } else {
        const d = await api<Dataset>('upload', fd)
        setStudio((s) => s && { ...s, datasets: [...s.datasets, d] })
        show(undefined)
        finishBusy(busyToken)
        if (parsed.view === 'lab' && parsed.screen === 'exploration') {
          if (d.numeric.length >= 2)
            location.hash = `lab/l04/${parsed.l04Method ?? 'dbscan'}/${encodeURIComponent(d.id)}`
          else location.hash = 'practice/' + encodeURIComponent(d.id)
        } else if (parsed.view === 'datasets') {
          location.hash = datasetHash(d.id)
        } else if (parsed.view === 'practice') {
          location.hash = 'practice/' + encodeURIComponent(d.id)
        } else if (parsed.view === 'classic') {
          if (d.numeric.length >= 2) {
            const algorithm: Algorithm = isLine(parsed.algorithm) || d.target ? parsed.algorithm : 'linear'
            location.hash = classicHash(algorithm, d.id)
          } else location.hash = 'practice/' + encodeURIComponent(d.id)
        } else location.hash = 'practice/' + encodeURIComponent(d.id)
      }
    } catch (e) {
      setDialogError(failure(e))
      finishBusy(busyToken)
    }
    if (input.current) input.current.value = ''
  }
  const upload = () => show('upload')
  const classicTarget =
    parsed.view === 'classic' && studio
      ? parsed.datasetId !== undefined
        ? studio.datasets.find(
            (d) => d.id === parsed.datasetId && supportsClassic(parsed.algorithm, d),
          )
        : classicDataset(studio, parsed.algorithm)
      : undefined
  const classicDatasetIssue =
    parsed.view === 'classic' && parsed.datasetId !== undefined && !classicTarget
  const classicUnavailable =
    parsed.view === 'classic' && !!studio && parsed.datasetId === undefined && !classicTarget
  const classicReady =
    parsed.view === 'classic' &&
    !!cfg &&
    !!classicTarget &&
    cfg.algorithm === parsed.algorithm &&
    cfg.dataset === classicTarget.id
  const classicDirty =
    !!cfg &&
    (!run ||
      Object.keys(cfg).some(
        (key) => run.config[key as keyof Config] !== cfg[key as keyof Config],
      ))
  const classicRestorePending =
    classicView &&
    !!classicRouteRun &&
    !sameRunId(runRef.current?.runId, classicRouteRun) &&
    !runError
  const courseReturn = currentTool
    ? (readCourseReturn(currentTool.path) ??
      (classicView && cfg ? courseSources[cfg.algorithm] : undefined))
    : undefined
  const labKey = (base: string, runId?: string) =>
    runId ? `${base}::run=${encodeURIComponent(runId)}` : base
  const classicCurrentDataset =
    classicView && cfg && studio ? studio.datasets.find((item) => item.id === cfg.dataset) : undefined
  const classicDatasetUnavailable = classicCurrentDataset?.available === false
  const classicActions =
    cfg && classicView ? (
      <>
        <button
          className="primary tree-to-practice"
          disabled={classicDatasetUnavailable}
          title={
            classicDatasetUnavailable
              ? 'Датасет недоступен — перенос в практикум отключён.'
              : 'Перенести текущие настройки в практикум'
          }
          onClick={() => {
            if (classicDatasetUnavailable) return
            if (cfg.algorithm === 'tree') {
              writeTreeConfig(cfg)
              openTreeInPractice(cfg)
            } else {
              openClassicInPractice(cfg)
            }
          }}
        >
          <Table2 />
          В практикум
        </button>
        {run?.runId ? (
          <button className="secondary" onClick={save} disabled={classicDirty || busy}>
            <Bookmark />
            Сохранить<span> эксперимент</span>
          </button>
        ) : null}
      </>
    ) : undefined
  const l04Missing =
    parsed.view === 'lab' &&
    parsed.screen === 'exploration' &&
    parsed.l04DatasetId !== undefined &&
    (!studio ||
      !studio.datasets.some((d) => d.id === parsed.l04DatasetId && d.numeric.length >= 2))
  return (
    <>
      <header>
        <div className="container top">
          <a className="logo" href="#lab">
            <img src="/brand.svg" width="36" height="36" alt="" />
            ML Studio
          </a>
          <nav>
            {nav.map(([id, title, Icon]) => (
              <a
                key={id}
                href={'#' + id}
                className={activeSection === id ? 'active' : ''}
                aria-current={activeSection === id ? 'page' : undefined}
              >
                <Icon size={18} />
                {title}
              </a>
            ))}
          </nav>
          <div className="system">
            <AISettingsButton compact />
            <span title={studio?.python ? `Локальный сервер ML Studio · Python ${studio.python}` : 'Локальный сервер ML Studio'}>
              <i />
              Локально
            </span>
            <button title="Справка" aria-label="Справка" className="icon help-trigger" popoverTarget="studio-help">
              <CircleHelp size={20} />
            </button>
            <div id="studio-help" className="studio-help" popover="auto" aria-label="Справка">
              <button type="button" popoverTarget="studio-help" popoverTargetAction="hide" onClick={() => show('about')}>
                О программе
              </button>
              <button type="button" popoverTarget="studio-help" popoverTargetAction="hide" onClick={() => show('help')}>
                Как пользоваться
              </button>
            </div>
          </div>
        </div>
      </header>
      <main className="container">
        {!studio ? (
          <div className="empty">{loadError || 'Загружаем студию…'}</div>
        ) : parsed.view === 'catalog' ? (
          <LabCatalog studio={displayStudio ?? studio} route={route} />
        ) : parsed.view === 'course' ? (
          <Suspense fallback="Загружаем учебник…">
            <Course
              route={route}
              replaceRoute={(next) => {
                history.replaceState(history.state, '', '#' + next)
                navigate(next)
              }}
              experiment={(algorithm) => {
                const sources = rememberCourseSource(algorithm, getRoute())
                if (sources) setCourseSources(sources)
                location.hash = 'lab/' + algorithm
              }}
            />
          </Suspense>
        ) : parsed.view === 'practice' ? (
          <Practice
            key={route}
            route={route}
            studio={displayStudio ?? studio}
            upload={upload}
            Metrics={Metrics}
            onSaved={(model) => {
              setStudio((s) => s && addSaved(s, model))
              notify('Модель сохранена в «Экспериментах»')
            }}
            predict={show}
          />
        ) : parsed.view === 'datasets' ? (
          <Datasets
            studio={displayStudio ?? studio}
            selectedId={parsed.datasetId}
            upload={upload}
            route={route}
          />
        ) : parsed.view === 'models' ? (
          <SavedModels studio={displayStudio ?? studio} route={route} predict={show} />
        ) : parsed.view === 'lab' ? (
          l04Missing ? (
            <NotFound
              title="Датасет не найден"
              message={`Набор данных «${parsed.l04DatasetId}» не найден или не подходит для L04.`}
              backHref={'#' + (parsed.l04Method ? `lab/l04/${parsed.l04Method}` : 'lab/l04')}
              backLabel="Открыть L04"
              secondaryHref="#datasets"
              secondaryLabel="К датасетам"
            />
          ) : !currentTool ? (
            <NotFound
              title="Раздел не найден"
              message="Проверьте ссылку или вернитесь к инструментам."
              backHref="#lab"
              backLabel="Все инструменты"
            />
          ) : (
            <LabShell tool={currentTool} route={parsed.route} courseReturn={courseReturn}>
              {parsed.screen === 'exploration' ? (
                <Exploration
                  key={labKey(parsed.path, parsed.runId)}
                  route={parsed.path}
                  datasets={displayDatasets}
                  upload={upload}
                />
              ) : parsed.screen === 'convolution' ? (
                <Suspense fallback="Загружаем свёртки…">
                  <Convolution key={labKey(parsed.path, parsed.runId)} />
                </Suspense>
              ) : parsed.screen === 'optimizers' ? (
                <Suspense fallback="Загружаем оптимизаторы…">
                  <Optimizers key={labKey(parsed.path, parsed.runId)} />
                </Suspense>
              ) : parsed.screen === 'architectures' ? (
                <Suspense fallback="Загружаем схемы сетей…">
                  <Architectures key={labKey(parsed.path, parsed.runId)} />
                </Suspense>
              ) : ['recurrent', 'forecast', 'char'].includes(parsed.screen) ? (
                <Suspense fallback="Загружаем лабораторию RNN…">
                  {parsed.screen === 'forecast' ? (
                    <Forecast key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'char' ? (
                    <CharLab key={labKey(parsed.path, parsed.runId)} />
                  ) : (
                    <Recurrent key={labKey(parsed.path, parsed.runId)} />
                  )}
                </Suspense>
              ) : ['attention', 'news', 'decoding', 'vision-tokens'].includes(parsed.screen) ? (
                <Suspense fallback="Загружаем лабораторию трансформеров…">
                  {parsed.screen === 'news' ? (
                    <NewsLab key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'decoding' ? (
                    <Decoding key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'vision-tokens' ? (
                    <VisionTokens key={labKey(parsed.path, parsed.runId)} />
                  ) : (
                    <Attention key={labKey(parsed.path, parsed.runId)} />
                  )}
                </Suspense>
              ) : ['segmentation', 'detection', 'upsampling', 'photo'].includes(parsed.screen) ? (
                <Suspense fallback="Загружаем лабораторию компьютерного зрения…">
                  {parsed.screen === 'photo' ? (
                    <PhotoLab key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'detection' ? (
                    <Detection key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'upsampling' ? (
                    <Upsampling key={labKey(parsed.path, parsed.runId)} />
                  ) : (
                    <Segmentation key={labKey(parsed.path, parsed.runId)} />
                  )}
                </Suspense>
              ) : ['metric-learning', 'clip', 'latent'].includes(parsed.screen) ? (
                <Suspense fallback="Загружаем лабораторию представлений…">
                  {parsed.screen === 'metric-learning' ? (
                    <MetricLearning key={labKey(parsed.path, parsed.runId)} />
                  ) : parsed.screen === 'clip' ? (
                    <ClipLab key={labKey(parsed.path, parsed.runId)} />
                  ) : (
                    <LatentLab
                      key={labKey(parsed.path, parsed.runId)}
                      variant={
                        parsed.path.endsWith('/ae')
                          ? 'ae'
                          : parsed.path.endsWith('/vae')
                            ? 'vae'
                            : 'cvae'
                      }
                    />
                  )}
                </Suspense>
              ) : parsed.screen === 'generative' ? (
                <Suspense fallback="Загружаем генеративные модели…">
                  <Generative
                    key={labKey(parsed.path, parsed.runId)}
                    page={parsed.path.split('/')[2] ?? ''}
                  />
                </Suspense>
              ) : parsed.screen === 'reinforcement' ? (
                <Suspense fallback="Загружаем лабораторию обучения с подкреплением…">
                  <Reinforcement
                    key={labKey(parsed.path, parsed.runId)}
                    page={parsed.path.split('/')[2] ?? ''}
                  />
                  {parsed.path !== 'lab/l15/cartpole' && (
                    <p>
                      <a className="link" href="/api/reinforcement/code" download>
                        Скачать Python-код экспериментов с бандитами и MDP
                      </a>
                    </p>
                  )}
                </Suspense>
              ) : parsed.screen === 'explainability' ? (
                <Suspense fallback="Загружаем лабораторию объяснимости…">
                  <Explainability
                    key={labKey(parsed.path, parsed.runId)}
                    page={parsed.path.split('/')[2] ?? ''}
                  />
                  {parsed.path === 'lab/l14/perturbation' && <ExplainabilityIce />}
                  {parsed.path !== 'lab/l14/gradients' && (
                    <p>
                      <a className="link" href="/api/explainability/code" download>
                        Скачать Python-код табличных экспериментов
                      </a>
                    </p>
                  )}
                </Suspense>
              ) : parsed.screen === 'neural' || parsed.screen === 'neural-vision' ? (
                <Suspense fallback="Загружаем лабораторию нейросетей…">
                  <Neural
                    key={labKey(parsed.path, parsed.runId)}
                    cnn={parsed.path === 'lab/l06/cnn'}
                    study={parsed.path === 'lab/l07/training'}
                    vision={parsed.screen === 'neural-vision' ? parsed.vision : undefined}
                  />
                </Suspense>
              ) : (
                <NotFound
                  title="Раздел не найден"
                  message="Проверьте ссылку или вернитесь к инструментам."
                  backHref="#lab"
                  backLabel="Все инструменты"
                />
              )}
            </LabShell>
          )
        ) : parsed.view === 'classic' ? (
          currentTool ? (
            <LabShell
              tool={currentTool}
              route={parsed.route}
              courseReturn={courseReturn}
              actions={classicReady ? classicActions : undefined}
            >
              {classicRouteCopy && copyError ? (
                <NotFound
                  title="Сохранённая модель недоступна"
                  message={copyError}
                  backHref={'#' + classicHash(parsed.algorithm, parsed.datasetId)}
                  backLabel="К настройкам метода"
                  secondaryHref="#models?view=saved"
                  secondaryLabel="Мои модели"
                />
              ) : classicRouteRun && runError ? (
                <NotFound
                  title="Запуск не найден"
                  message={runError}
                  backHref={'#' + classicHash(parsed.algorithm, parsed.datasetId)}
                  backLabel="К настройкам метода"
                  secondaryHref="#models"
                  secondaryLabel="К экспериментам"
                />
              ) : classicRestorePending ? (
                <div className="empty">Загружаем запуск…</div>
              ) : classicDatasetIssue || classicUnavailable ? (
                <NotFound
                  title={parsed.datasetId !== undefined ? 'Датасет недоступен' : 'Нет подходящих данных'}
                  message={
                    parsed.datasetId !== undefined
                      ? `Набор данных «${parsed.datasetId}» не найден или не подходит для выбранного метода.`
                      : 'В библиотеке нет подходящего набора данных для этого метода.'
                  }
                  backHref={'#' + classicHash(parsed.algorithm)}
                  backLabel="Настройки метода"
                  secondaryHref="#datasets"
                  secondaryLabel="К датасетам"
                />
              ) : !classicReady || !cfg ? (
                <div className="empty">Загружаем настройки…</div>
              ) : (
                <Lab
                  studio={displayStudio ?? studio}
                  cfg={cfg}
                  setCfg={commitClassic}
                  chooseAlgorithm={chooseAlgorithm}
                  chooseDataset={chooseDataset}
                  theoryRoute={theoryHref(cfg.algorithm, courseSources)}
                  run={run}
                  train={train}
                  busy={busy}
                  training={classicTraining}
                  upload={upload}
                  save={save}
                  trainingError={error}
                />
              )}
            </LabShell>
          ) : (
            <NotFound
              title="Раздел не найден"
              message="Проверьте ссылку или вернитесь к инструментам."
              backHref="#lab"
              backLabel="Все инструменты"
            />
          )
        ) : (
          <NotFound
            title="Раздел не найден"
            message={`Адрес «#${route}» не найден. Проверьте ссылку или вернитесь к инструментам.`}
            backHref="#lab"
            backLabel="Все инструменты"
          />
        )}
      </main>
      {dialog && (
        <dialog
          className={dialog === 'help' ? 'help-dialog' : undefined}
          ref={(d) => {
            if (d && !d.open) d.showModal()
          }}
          onCancel={() => show(undefined)}
        >
          {dialog === 'help' ? (
            <div className="help-dialog-head">
              <h2>Как пользоваться</h2>
              <button
                className="icon"
                aria-label="Закрыть диалог"
                title="Закрыть"
                onClick={() => show(undefined)}
              >
                <X size={18} />
              </button>
            </div>
          ) : (
            <div className="row spread">
              <h2>
                {dialog === 'about'
                  ? 'О программе'
                  : dialog === 'upload'
                    ? 'Загрузить датасет'
                    : 'Прогноз по таблице'}
              </h2>
              <button
                className="icon"
                aria-label="Закрыть диалог"
                title="Закрыть"
                onClick={() => show(undefined)}
              >
                <X size={18} />
              </button>
            </div>
          )}
          {dialog === 'about' ? (
            <>
              <p>Версия: 1.9.0</p>
              <p>Автор: Гришутин Илья, <a href="mailto:ilgrmail@bk.ru">ilgrmail@bk.ru</a></p>
              <p>
                Обсуждение ML Studio в Telegram:{' '}
                <a href="https://t.me/IlgrCNL" target="_blank" rel="noopener noreferrer">@IlgrCNL</a>
              </p>
              <p>ML Studio разработана на основе материалов курса MSU.AI v.2.3, 2025 г.</p>
            </>
          ) : dialog === 'help' ? (
            <div className="help-dialog-body">
              <p className="help-intro">
                ML Studio помогает учиться по курсу МГУ и решать задачи на своих таблицах. Если хотите разобраться
                в теории и методах, откройте «Курс МГУ» и «Лабораторию»; если у вас уже есть таблица — начните с
                «Практикума» или «Датасетов». Подробная пошаговая справка — в файле help.md рядом с программой.
                Видеолекции:{' '}
                <a href="https://msu.ai/programme" target="_blank" rel="noopener noreferrer">
                  Все видеолекции MSU.AI
                </a>
                {' · '}
                <a href="https://youtube.com/@msu_ai" target="_blank" rel="noopener noreferrer">
                  YouTube-канал MSU.AI
                </a>
                {' · '}
                <a href="https://rutube.ru/channel/41484206/" target="_blank" rel="noopener noreferrer">
                  Rutube — резервная площадка
                </a>.
              </p>
              <details className="help-topic" open>
                <summary>
                  <span>С чего начать</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    Если лекций ещё нет, выберите <b>один</b> источник — из корня проекта в PowerShell. Нужны
                    только 15 проверенных ноутбуков с исходными именами вида <code>L01_….ipynb</code> …{' '}
                    <code>L15_….ipynb</code> из списка установщика, не произвольные <code>.ipynb</code>.
                  </p>
                  <ol className="help-steps">
                    <li>
                      <b>Colab (по умолчанию):</b> <code>.\install-course.bat</code> или{' '}
                      <code>.\install-course.bat --source colab</code> — 15 опубликованных ноутбуков с
                      сохранёнными выводами по прямым Google Drive/Colab-ссылкам со страниц MSU.AI в{' '}
                      <code>..\MSU</code>; работающий сайт не нужен, если доступны прямые файлы.
                    </li>
                    <li>
                      <b>GitHub:</b> <code>.\install-course.bat --source github</code> — закреплённые ветки{' '}
                      <code>msu-ai-course/msu-ai-lectures</code> (dev-2.3 для L01–L08, dev-2.4 для L09–L15).
                      Оригиналы сохраняются в <code>..\MSU\github-originals</code>, а в <code>..\MSU</code> —
                      совместимые копии с точечными поправками до порядка и исходников комплекта 2025 года;
                      готовых выводов в них нет (авторство не подменяется; пояснения могут ссылаться на
                      примеры выводов из учебного комплекта).
                    </li>
                    <li>
                      <b>Локальный резерв (установка курса без сети):</b>{' '}
                      <code>.\install-course.bat --source bundled</code> или двойной щелчок по{' '}
                      <code>install-course-offline.bat</code> в корне (окно не закрывается до прочтения
                      результата) — те же проверенные совместимые копии GitHub (6115 ячеек, без сохранённых
                      выводов) из встроенного ZIP <code>course-reserve/notebooks/msu-ai-course-bundled.zip</code>,
                      без отдельных <code>github-originals</code>. Интернет не нужен для установки курса при
                      установленном Python 3.12 в <code>.venv</code> или <code>uv</code>;{' '}
                      <code>--source bundled</code> копирует только недостающие <code>.ipynb</code>. Отдельно{' '}
                      <code>course-reserve/examples</code> содержит три авторские схемы L02/L06/L11
                      (CC0 1.0, EPC-MSU/EduNet-content), оригинальный Wine Quality L04 (UCI, CC BY 4.0),
                      собственные линейные веса L05 (<code>L05/mlstudio_alt_l05_*_linear_weights.txt</code>,
                      не авторские) и собственные веса ML Studio для L06 (<code>2layer-mlstudio.pt</code> и
                      метаданные <code>2layer-mlstudio.json</code>, не авторские). Схемы автоматически
                      показываются при отсутствии локальной копии, Wine Quality используется{' '}
                      <code>tools.download_l04</code> при отсутствии <code>raw</code> до сетевой загрузки,
                      а резервы L05 и L06 доступны офлайн как явные варианты весов; лицензии и SHA-256 — в{' '}
                      <code>course-reserve/examples/README.md</code>,{' '}
                      <code>course-reserve/examples/L05/README.md</code> и <code>SOURCES.md</code>; общий{' '}
                      <code>manifest.json</code> по-прежнему описывает 6 материалов. Оригинальный{' '}
                      <code>2layer.pt</code>, архив CIFAR-10 и остальные данные, веса, PDF и медиа не входят;
                      офлайн доступны не все возможности приложения.
                    </li>
                    <li>
                      <b>Своя копия:</b> <code>.\install-course.bat --from-folder "D:\Backup\MSU"</code> —
                      офлайн из проверенной папки (например, из пользовательской резервной копии 15
                      ноутбуков).
                    </li>
                  </ol>
                  <p>
                    Установщик не переключает источник автоматически: проверяет SHA-256, размер и структуру
                    каждого файла, <b>не запускает код</b> и <b>не заменяет существующие файлы</b> — только
                    дополняет недостающие (возможна смесь источников). Чтобы заменить комплект целиком,
                    вручную переместите прежнюю папку <code>..\MSU</code> в безопасное место, установите нужный
                    источник и перезапустите приложение.
                  </p>
                  <p>
                    <b>Проверка и резервная копия.</b> Проверка без сети и записи:{' '}
                    <code>.\install-course.bat --check</code>.{' '}
                    <code>.\install-course.bat --backup "D:\Backup\MSU"</code> — пользовательская резервная
                    копия только 15 установленных ноутбуков с исходными именами (со встроенными выводами при
                    наличии) в отдельную пустую папку; встроенный ZIP <code>course-reserve/notebooks</code>,
                    ресурсы <code>course-reserve/examples</code>, PDF, внешние изображения, наборы, модели и{' '}
                    <code>github-originals</code> в неё не входят. Для офлайн-команд,{' '}
                    <code>--source bundled</code>, <code>--check</code> и <code>--backup</code> нужен
                    доступный Python 3.12 (<code>.venv</code> или <code>uv</code>). После установки
                    перезапустите приложение. PDF и внешние иллюстрации не скачиваются; для чтения лекций
                    Jupyter не нужен.
                  </p>
                  <p>
                    <b>Что скачивается при установке.</b> <code>install.bat</code> ставит базовые
                    библиотеки, собирает интерфейс, создаёт шесть небольших табличных примеров и
                    скачивает три фотографии COCO (около 275 КБ суммарно); большие данные и веса
                    моделей не скачиваются. Ноутбуки ставятся отдельно, а{' '}
                    <code>--source github</code> относится только к ним; полных комплектов в GitHub
                    Releases ML Studio пока нет.
                  </p>
                  <p>
                    <b>Подготовка материалов курса.</b> На стартовом экране «Курс МГУ» компактная кнопка
                    «Подготовить материалы» открывает сводку по 15 лекциям: что уже есть, что можно подготовить,
                    что нужно вручную или не проверено, и где конфликт. Ссылка «Каталог материалов»
                    (#course/materials) открывает отдельный список имеющихся материалов. Окно работает только
                    с локальным сервером ML Studio, читает метаданные и ничего не скачивает и не устанавливает;
                    библиотеки .venv-live показаны отдельно и не ставятся. Доступные материалы отмечают или
                    выбирают кнопкой «Только локально (без сети)», явно выбирают источник для совместимых файлов
                    L05/L11/L15, смотрят предпросмотр объёма и пропусков, затем подтверждают последовательную
                    очередь с прогрессом, ошибками, остановкой после текущего файла и повтором неудачных.
                    Закрытие окна не останавливает очередь; обновление страницы (F5) сбрасывает очередь и её
                    отметки в браузере (текущий серверный файл может завершиться, оставшиеся пункты не
                    продолжаются). Существующие файлы не перезаписываются. CIFAR-10 Python и иллюстрации
                    офлайн открываются отдельными кнопками и используют существующие блоки. Ручные файлы,
                    большие модели и данные подготавливаются отдельно; полный офлайн и раздача пакетов
                    материалов не обещаются.
                  </p>
                  <p>
                    <b>Первый запуск кода.</b> После запуска открывается список «Курс МГУ» с кнопкой
                    «Подготовить материалы» (если ноутбуков ещё нет — подсказка по установке). Откройте L01
                    «Введение в машинное обучение» → раздел «Данные» → ячейку №122 (load_wine) и нажмите
                    «Запустить» или Ctrl+Enter. Затем
                    запустите №124 с y.unique() — появятся классы, и №126 — гистограмму. Код ячейки выполняется
                    на вашем компьютере с вашими правами; для некоторых примеров нужны дополнительные данные,
                    библиотеки, интернет или GPU, а !pip автоматически пакеты не устанавливает. Переменные
                    сохраняются между разделами, при запуске ячейки в другой лекции ядро сбрасывается.
                  </p>
                  <p>
                    Во всех лекциях L01–L15 есть редактор с выделением, подсветкой и статическими построчными
                    пояснениями; он работает и при выключенном ИИ. Локальные правки и сохранённые в ноутбуке
                    авторские результаты (если они есть; в копиях GitHub и bundled выводов нет) показываются
                    отдельно: «Восстановить» возвращает локальную версию до ваших правок, оригинал кода лекции
                    открывается отдельно, а авторский вывод относится именно к оригиналу; кнопки ИИ по
                    авторскому выводу доступны, только если результат сохранён. В адаптированных ячейках L01 и
                    L04–L15 карточка пояснения показывает команду из оригинала;
                    запуск и ИИ используют локальную версию в редакторе, а сравнение ваших правок идёт с
                    локальной версией. Пути /content и команды Colab часто адаптированы под локальную папку
                    лекции.
                  </p>
                  <p>
                    <b>Окно подготовки.</b> Баннер «Подготовка к лекции Lxx» и кнопка «Установить» доступны
                    даже при установленном Jupyter. Рядом с кнопкой всегда видно, что библиотеки ставятся в
                    общее виртуальное окружение .venv-live, системный Python не меняется; данные, веса, архивы
                    и иллюстрации хранятся отдельно. В окне есть шаги первого примера, раскрывающийся раздел
                    «Для следующих примеров» и раздел «Команды PowerShell для опытных». Для недостающих шагов
                    по запросу доступны кнопки установки библиотек («Установить библиотеки» или «Установить
                    Jupyter и библиотеки») в общую .venv-live и пофайловые кнопки подготовки файлов из списка
                    источников лекции, включая «Скачать файл» и «Подготовить данные»; ошибка показывается
                    сообщением, «Проверить снова» обновляет состояние. Установка только по нажатию кнопки;
                    закрытие окна её не прерывает. Автоматического запуска кода и авто-сброса ядра нет. Это
                    выбор отдельных примеров и файлов из списка источников лекции — он не гарантирует
                    готовность всей лекции; скрипты (.py, .sh), сторонние ресурсы и файлы вне списка остаются
                    ручными. Окно можно закрыть и читать
                    лекцию, редактировать код и пользоваться подсказками без запуска. Команды по-прежнему можно
                    ввести вручную в PowerShell из папки копии ML Studio с start.bat (Проводник → адресная
                    строка → powershell → Enter). У каждой копии своя .venv-live — одна на все 15 лекций этой
                    копии; пакеты отдельно для каждой лекции не ставятся. Соседние MLStudio и MLStudio-public
                    используют общую ..\MSU, а рабочие файлы лекции лежат в storage/live/Lxx. Начать достаточно с
                    .\install-live-roll.bat; дополнительные группы и L02/L03 — отдельно позже. Наличие
                    .venv-live, kernel.json, «Ядро Jupyter: да» или статусов подготовки не гарантирует запуск;
                    после установки нажмите F5, а если ядро не видит новых библиотек, вручную нажмите «Сбросить
                    ядро» (переменные и результаты потеряются).
                  </p>
                  <p>
                    <b>Источники файлов.</b> Для <code>universal_approximation.mp4</code> (L05, №59),{' '}
                    <code>cat.png</code> (L11, №100) и <code>checkpoint.pth</code> (L15, №111) в блоке
                    «Источники файлов» можно вручную выбрать «Из первоисточника» (edunet) или
                    «С GitHub» и нажать «Скачать файл»; при ошибке источник не переключается
                    автоматически. Это выбор отдельных файлов, не <code>--source github</code> для
                    ноутбуков, и он не гарантирует готовность всей лекции. Подробности — в{' '}
                    <code>SOURCES.md</code>.
                  </p>
                  <p>
                    <b>Прямой старт с L06.</b> Нажмите кнопку установки пакетов в окне подготовки или
                    выполните <code>.\install-live-roll.bat l06-start</code> (база + CPU torch +
                    torchvision). После F5 откройте L06: №8 определяет класс FCNet и работает без весов
                    (вывода нет — это нормально). Для №10–№14 любая из трёх кнопок доступна сразу — не
                    нужно ждать таймаута или сначала скачивать оригинал:
                  </p>
                  <ul>
                    <li>
                      <b>«Скачать авторские веса»</b> — оригинальный <code>2layer.pt</code> с edunet (в git
                      и резерв не входит, загрузка может прерваться; необязательно в PowerShell:{' '}
                      <code>.\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt</code>).
                    </li>
                    <li>
                      <b>«Использовать резервные веса ML Studio»</b> — собственные проверенные{' '}
                      <code>2layer-mlstudio.pt</code> и <code>2layer-mlstudio.json</code> из дистрибутива,
                      офлайн, точность 54,26% (5426 из 10 000).
                      Эти веса обучены отдельно, оригинал скачивать не нужно.
                    </li>
                    <li>
                      <b>«Обучить самостоятельно»</b> — с подтверждением обучения на CPU, CIFAR-10 из кэша
                      или загрузкой 162 МиБ, результат в отдельный файл <code>2layer-trained-…</code>, затем
                      «Использовать обученные».
                    </li>
                  </ul>
                  <p>
                    Активные ручные правки ячеек имеют приоритет: в изменённых ячейках имя весов не
                    подставляется, «Восстановить» возвращает локальную версию. После выбора весов
                    повторите №8 → №10 → №12 → №14; результаты и график отличаются. CIFAR-10: University
                    of Toronto (https://www.cs.toronto.edu/~kriz/cifar.html), датасет создан Alex
                    Krizhevsky, Vinod Nair и Geoffrey Hinton; цитируется работа Alex Krizhevsky «Learning
                    Multiple Layers of Features from Tiny Images» (2009); 50 000 train / 10 000 test; архив
                    CIFAR-10 в git не входит. Если ядро не видит библиотек — вручную «Сбросить ядро»
                    (переменные и результаты потеряются). Остальные примеры L06 — позже{' '}
                    <code>.\install-live-roll.bat l06</code> (=vision), файлы из списка источников лекции —
                    кнопками или через <code>tools.live_assets</code>, скрипты и сторонние ресурсы — вручную;
                    torchaudio не входит.
                  </p>
                  <p>
                    <b>L05: авторские или резервные веса.</b> В окне подготовки (кнопка «Установить») для первых шаблонов
                    можно оставить «Авторские веса» (edunet) или выбрать «Использовать резерв ML Studio» —
                    оба локальных файла из <code>course-reserve/examples/L05/</code> без сети. Выбор не ставит
                    библиотеки и не загружает датасеты; ячейки №15 → №16 → №19 запускаются отдельно. Ручные
                    правки сохраняются и важнее, исходная лекция не меняется, рисунок различается. Это
                    собственные линейные модели ML Studio (CPU): 92,34% MNIST и 38,32% CIFAR-10 на тестах
                    по 10 000, не показатели авторской модели; SHA-256 — в{' '}
                    <code>course-reserve/examples/L05/README.md</code>.
                  </p>
                  <p>
                    <b>CIFAR-10 Python для torchvision (L06/L07/L08/L10/L13).</b> В окне подготовки (кнопка «Установить») этих
                    пяти лекций можно явно выбрать текущую лекцию (по умолчанию) или все пять, скачать один
                    официальный <code>cifar-10-python.tar.gz</code> (~162,6 МиБ) по HTTPS Университета Торонто
                    либо выбрать локальный архив через браузер — он потоково передаётся только локальному
                    серверу ML Studio. Проверенная копия сохраняется в{' '}
                    <code>storage/datasets/cifar10_python/</code> и используется повторно без сети. Размер
                    сети/диска, состояние, прогресс и ошибки видны в блоке; открытие окна не скачивает и не
                    хеширует большие файлы. Проверяются SHA-256 архива и семь файлов без pickle; конфликты не
                    перезаписываются. Это не бинарный архив L05/L06; источник — University of Toronto,
                    Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images.
                  </p>
                  <p>
                    <b>L13: авторский архив или учебный аналог DDPM.</b> Возле №332 и в окне подготовки (кнопка «Установить») можно явно
                    выбрать авторский <code>ddpm_fmnist_28.zip</code> (требует сети/подготовки) или лёгкий офлайн-аналог
                    ML Studio — не оригинал МГУ: 10 эпох / 4690 шагов, 100 настоящих сгенерированных изображений и
                    интерактивные графики реальных loss/lr. Просмотр вручную не запускает обучение и ничего не скачивает;
                    в комплект входят только PNG и ряд метрик без архива и весов. Кнопка «Подготовить резерв ML Studio»
                    локально кладёт проверенные файлы в изолированный{' '}
                    <code>storage/live/L13/mlstudio_ddpm_analog/ddpm-fmnist-28/</code>, не смешивая с авторским
                    <code>ddpm-fmnist-28</code>; при выбранном резерве №332/333/335 работают как явно помеченные
                    локальные адаптации, ручные правки сохраняются, авторский код не меняется.
                  </p>
                  <p>
                    Запуск с начала по эту ячейку требует подтверждения; «Сбросить ядро» очищает переменные и
                    показанные результаты. «Прервать вычисление» отправляет сигнал, но на Windows длительный
                    вызов библиотеки не всегда останавливается немедленно; «Остановить после ячейки» доступна
                    только при запуске с начала. Для L02 и L03 база ставится так же: install-live.bat готовит
                    данные L02 (Anscombe), install-live-l03.bat ставит пакеты L03 и готовит данные Heart
                    Disease и California Housing (это данные, не пакеты). Доступны типы ячеек, которые есть в
                    самой лекции; лаборатории и практикум — отдельные инструменты.
                  </p>
                  <p>
                    В «Лаборатории» — каталог всех инструментов: ищите по названию, теме или номеру лекции
                    («дерево», CNN, SHAP, L14) или выбирайте тему. Ниже видны недавние инструменты и
                    «Продолжить» для рабочей формы.
                  </p>
                  <p>
                    Внутри инструмента общая компактная шапка: название темы открывает отфильтрованный каталог,
                    «Все инструменты» ищет без выхода из работы (Esc закрывает поиск), рядом — «Теория»,
                    «Упражнения», «Мои запуски» для журналов и «В практикум» для табличных методов. Из курса
                    доступна кнопка «Вернуться к ячейке».
                  </p>
                  <p>
                    В классике доступны k-NN, дерево решений, линейная регрессия и градиентный спуск. Нажмите
                    «Обучить модель» после изменения настроек: в классификации фон показывает прогноз, точки —
                    реальные классы; нажмите на график для разбора решения.
                  </p>
                  <p>
                    Accuracy — доля верных ответов на тесте. F1 macro усредняет F1 по классам с равными весами.
                    Для регрессии R² показывает долю объяснённой дисперсии, MAE и RMSE — величину ошибки.
                    Разбиение фиксировано (seed 42).
                  </p>
                  <p>
                    <b>Отчёт и сохранённая модель — не одно и то же.</b> После «Обучить модель» появляется отчёт
                    выполненного запуска: это временный результат, а не сохранённая модель. Кнопка «Сохранить
                    эксперимент» показывается только после обучения и недоступна, если после запуска изменены
                    настройки; она сохраняет именно этот запуск в «Эксперименты» без повторного обучения. Уже
                    сохранённую модель можно открыть в «Экспериментах» и применить к новой таблице кнопкой
                    «Прогноз XLSX» (для классической модели понадобятся два числовых столбца).
                  </p>
                  <p>Данные и модели находятся на этом компьютере в папке storage.</p>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>Лекции: компьютер и облако</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    В открытой лекции слева под разделами есть сворачиваемый блок «Требования к компьютеру»:
                    минимум и рекомендация по ядрам CPU, RAM, видеопамяти GPU и свободному диску, а также отличие
                    чтения без запуска, первых примеров на CPU и самых тяжёлых ячеек. Это ориентиры, не измерения
                    и не гарантия; минимум подходит не для всех ячеек, а диск указан с учётом общего окружения и
                    по лекциям не суммируется.
                  </p>
                  <p>
                    Там же раздел «Запуск в облаке»: «Открыть в Google Colab» ведёт на оригинал лекции, если
                    ссылка доступна, а «Яндекс DataSphere» — на официальный сервис. В DataSphere уже
                    установленный файл <code>..\MSU\Lxx_….ipynb</code> импортируют вручную; облачные ресурсы
                    могут быть платными, GPU не гарантирован, локальные изменения и данные сами не передаются.
                    Если ссылка Colab не работает, в блоке «Запуск в облаке» раскройте «Ссылка на лекцию не
                    работает?» и нажмите «Загрузить свой ноутбук в Colab»: на главной Colab выберите «Файл →
                    Загрузить блокнот» или вкладку «Загрузить» и тот же файл. Файлы данных подключаются отдельно,
                    а правки редактора ML Studio в исходный .ipynb не записываются.
                  </p>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>Инструменты по лекциям</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    <b>L04 · Анализ данных.</b> Выберите метод и столбцы. Попробуйте K-Means и DBSCAN на двух
                    лунах, затем сравните PCA, t-SNE и UMAP на рукописных цифрах. Для сохранения модели с
                    отбором признаков откройте «Практикум».
                  </p>
                  <p>
                    <b>L05 · Нейросети.</b> Обучите сеть распознавать рукописные цифры. После каждой эпохи
                    сохраняются веса и метрики. Сравнивайте настройки по валидации. Финальный тест доступен один
                    раз на запуск и завершает эксперимент.
                  </p>
                  <p>
                    <b>L06 · Свёртки.</b> Выберите точку на карте признаков, чтобы увидеть, какие пиксели и веса
                    дали этот результат. Затем обучите CNN и сравните отклики восьми фильтров на одну цифру.
                  </p>
                  <p>
                    <b>L07 · Оптимизация.</b> Сравните траектории из одной точки. В режимах обучения MNIST
                    меняйте по одному параметру при одинаковых данных и seed. Сравнивайте потери на валидации.
                  </p>
                  <p>
                    <b>L08 · Архитектуры CNN.</b> Сравните размеры карт признаков, число параметров и вычислений.
                    Выберите блок и ширину сети, затем нажмите «Обучить на MNIST».
                  </p>
                  <p>
                    <b>L09 · RNN.</b> Проследите, как сеть запоминает последовательность. Сравните прогнозы
                    пассажиропотока с реальными предыдущими месяцами и без подсказок или обучите генератор на
                    собственном тексте.
                  </p>
                  <p>
                    <b>L10 · Трансформеры.</b> Выберите слово в матрице внимания и посмотрите, какие слова
                    влияют на его представление. Сравните способы генерации, разберите изображение на патчи или
                    обучите модель определять тему английской новости.
                  </p>
                  <p>
                    <b>L11 · Сегментация.</b> Нарисуйте маску, проверьте IoU и Dice, разберите увеличение карт
                    признаков и подавление повторных рамок. Сравните прогноз Mask R-CNN с разметкой COCO или
                    загрузите своё фото.
                  </p>
                  <p>
                    <b>L12 · Представления.</b> Изучите поиск по сходству, затем обучите автоэнкодер на MNIST.
                  </p>
                  <p>
                    <b>L13 · Генерация.</b> Сравните GAN и диффузию на Fashion-MNIST. Нарисуйте цифру и
                    проверьте, что изменится после сжатия, добавления шума или смены класса.
                  </p>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>Практикум и свои данные</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    Загрузить свою таблицу можно в «Датасетах» или кнопкой «Загрузить данные» в «Практикуме»
                    (CSV, TSV, XLSX, Parquet до 25 МБ; первая строка — названия столбцов). В «Практикуме»
                    выберите цель и любое число признаков. Пропуски в признаках заполняются по обучающей части.
                  </p>
                  <p>
                    После запуска появляется отчёт с метриками и прогнозами — это результат выполненного
                    запуска, а не сохранённая модель. Кнопка «Сохранить модель» (в режиме сравнения — «Сохранить
                    лучшую») сохраняет именно этот запуск без повторного обучения; после сохранения появляется
                    кнопка «Прогноз XLSX», а сохранённая модель применит те же преобразования к новой таблице.
                  </p>
                  <p>
                    В режиме «Сравнение моделей» нажмите «Сравнить модели» — проверяются модели на одинаковых
                    разбиениях обучающей выборки. Побеждает наибольшее среднее F1 macro или Accuracy, для
                    регрессии — наименьшая MAE или RMSE. На отложенном тесте оценивается только победитель.
                    Важность признака показывает, как меняется качество, если перемешать значения этого столбца.
                  </p>
                  <p>
                    В режиме «Подбор» укажите алгоритм, метод поиска и лимиты. В разделе «История подбора» можно
                    остановить поиск, выбрать завершённую попытку и один раз оценить её на тесте. Кнопка SHAP у
                    прогноза показывает вклад каждого признака в результат модели.
                  </p>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>ИИ-помощник · L01–L15</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    <b>Где и как включить.</b> Помощник доступен во всех 15 лекциях L01–L15 и по умолчанию
                    выключен. Откройте «Настройки ИИ-помощника» (шестерёнка в шапке; в лекции также «Настройки
                    ИИ» слева), включите переключатель, выберите профиль и нажмите «Сохранить».
                  </p>
                  <p>
                    <b>Редактор и запуск.</b> Редактор, построчные пояснения и запуск кода работают и при
                    выключенном ИИ; как запустить первый пример — в разделе «С чего начать».
                  </p>
                  <p>
                    <b>Локально и облако.</b> Локальный профиль (Ollama, LM Studio, llama.cpp) отправляет вопрос
                    сразу. Облачный профиль (Polza AI) перед каждым сообщением показывает подтверждение:
                    раскройте «Что отправится», при необходимости снимите лишние фрагменты и нажмите «Отправить
                    в облако». «Отмена» или Esc закрывает подтверждение без отправки и сохраняет черновик.
                    Отправка — кнопка со значком ↑ «Отправить сообщение» или клавиша Enter.
                  </p>
                  <p><b>Что уходит при отправке.</b> Во вкладке «Контекст» видно состав запроса:</p>
                  <ul className="help-steps">
                    <li>системная инструкция персонализации и текст вопроса;</li>
                    <li>
                      отмеченные фрагменты: выделение текста или формулы, строка, ячейка, вывод, ваши фрагменты и
                      определения справочника (до трёх предложенных по тексту);
                    </li>
                    <li>завершённые пары из «Истории» → «Этот сеанс».</li>
                  </ul>
                  <p>
                    Текущая ячейка, вся лекция, старые вложения и архив сами не добавляются. Правила
                    контекста и подтверждения одинаковы для всех 15 лекций.
                  </p>
                  <p>
                    <b>Лимиты.</b> История считается вместе с новым вопросом: до 40 сообщений (максимум 19
                    завершённых пар плюс новый вопрос), до 8 000 символов в сообщении, включая вопрос, и до
                    24 000 символов суммы истории и вопроса. Фрагменты контекста учитываются отдельно: до 12
                    штук, до 8 000 символов каждый и до 24 000 суммарно. Бюджет ввода — окно контекста минус
                    лимит ответа. При нехватке места сначала исключаются определения справочника, затем старые
                    пары и ваши фрагменты; вопрос и выделение не обрезаются.
                  </p>
                  <p>
                    <b>Текст, формулы, код и результаты.</b> Выделение текста, нажатие на формулу, строка или
                    ячейка кода, вывод и ошибка открывают кнопки ИИ: они только готовят редактируемый черновик в
                    поле вопроса, не отправляют запрос, не применяют и не запускают код. Кнопка «Остановить» или
                    обрыв сохраняют видимую часть ответа с пометкой; такая пара не входит в следующий запрос и
                    не сохраняется в архив. Смена профиля или режима — только через «Новый диалог». Изменение
                    персонализации меняет системную инструкцию и требует заново подтвердить облачную отправку.
                  </p>
                  <p>
                    Если помощник выключен, поле вопроса скрыто; теория, формулы, код и пояснения без ИИ
                    продолжают работать. Автоматического подсчёта стоимости запросов и локальной статистики в
                    этой версии нет; оценка токенов в «Контексте» приблизительная.
                  </p>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>Архив диалогов</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <ol className="help-steps">
                    <li>
                      <b>Включение.</b> «Настройки ИИ-помощника» → «Архив» → «Сохранять диалоги на этом
                      компьютере» → «Сохранить». По умолчанию архив выключен. В панели помощника переключайтесь
                      между «История» → «Этот сеанс» и «Архив».
                    </li>
                    <li>
                      <b>Что сохраняется.</b> Только завершённые пары «вопрос — ответ» с вложениями, локально и
                      без ключей. Чтение, поиск, избранное и экспорт не обращаются к провайдеру.
                    </li>
                    <li>
                      <b>Чтение и поиск.</b> Сохранённый диалог читается целиком без ограничения длины; ищите по
                      названию и тексту, выбирайте лекцию в поле «Лекция» («Все лекции» или L01–L15) или
                      «Избранные», переименовывайте.
                    </li>
                    <li>
                      <b>Продолжение.</b> «Продолжить» доступно в той же лекции с тем же профилем и режимом, при
                      включённом помощнике и без идущего ответа. Вложения из архива сами не подставляются —
                      отметьте нужные в «Вложения для продолжения». Лимиты действуют только на отправку: с
                      новым вопросом — до 40 сообщений (максимум 19 старых пар плюс новый вопрос), 8 000
                      символов на сообщение и 24 000 символов суммы; лишние старые пары исключаются из запроса
                      с уведомлением, но остаются в истории. Отправка в облако снова требует подтверждения.
                    </li>
                    <li>
                      <b>Выключение и удаление.</b> Выключение прекращает запись, сохранённое остаётся до
                      удаления; повторное включение не сохраняет старое задним числом. «Удалить» (подтверждение
                      «Удалить навсегда») и «Очистить весь архив» («Удалить всё») удаляют безвозвратно; очистка
                      архива не затрагивает текущий диалог и настройки.
                    </li>
                    <li>
                      <b>Экспорт.</b> «Скачать .md» сохраняет сообщения, даты и снимки вложений. Проверьте файл
                      перед передачей: в нём могут быть ваши личные данные; распознаваемые ключи и служебные
                      пути в обычном тексте маскируются, но код, формулы и вложения автоматически не
                      проверяются.
                    </li>
                  </ol>
                </div>
              </details>
              <details className="help-topic">
                <summary>
                  <span>Если что-то не работает</span>
                  <ChevronDown size={16} className="help-topic-chevron" aria-hidden="true" />
                </summary>
                <div className="help-topic-body">
                  <p>
                    Если помощника нет — проверьте, что помощник включён и настройки сохранены: в лабораториях и
                    практикуме его кнопок нет. Если он выключен или не выбран профиль/модель — откройте
                    настройки, включите помощника, заполните профиль и модель, сохраните. Для локального сервера
                    проверьте, что Ollama, LM Studio или llama.cpp запущен и
                    адрес в «Дополнительных настройках подключения» совпадает; нажмите «Проверить подключение» и
                    «Тестовый ответ». Для Polza AI проверьте сохранение API-ключа и состояние аккаунта у
                    провайдера. При ошибке соединения перезапустите ML Studio и обновите страницу.
                  </p>
                  <p>
                    Данные и модели хранятся локально в папке storage; исходные учебные материалы и атрибуция
                    курса сохранены.
                  </p>
                </div>
              </details>
              <p className="course-credit help-credit">
                ML Studio разработана на основе материалов курса{' '}
                <a href="https://msu.ai/programme" target="_blank" rel="noreferrer">
                  MSU.AI v.2.3, 2025 г.
                </a>
              </p>
              {studio?.python && (
                <small className="help-version">Локальный сервер ML Studio · Python {studio.python}</small>
              )}
            </div>
          ) : (
            <>
              <p>
                {dialog === 'upload'
                  ? page === 'practice' || page === 'datasets'
                    ? 'Первая строка — названия столбцов. В практикуме выберите цель и хотя бы один числовой или категориальный признак.'
                    : 'Первая строка — названия столбцов. В лаборатории нужны два числовых столбца; для классификации — ещё и столбец с 2–8 классами. Для смешанных данных откройте «Практикум».'
                  : dialog.config.algorithm === 'table'
                    ? `Обязательные поля: ${dialog.config.features
                        .map(
                          (name) =>
                            `${name} (${
                              (dialog.config as { categorical?: string[] }).categorical?.includes(name)
                                ? 'категориальный'
                                : 'числовой'
                            })`,
                        )
                        .join(', ')}. Порядок столбцов не важен. Цель «${dialog.config.target}» не нужна.`
                    : `Обязательные числовые поля: ${[dialog.config.x, dialog.config.y]
                        .filter(Boolean)
                        .map((name) => `${name} (числовой)`)
                        .join(', ')}. Порядок столбцов не важен. Цель «${dialog.config.target}» не нужна; к таблице добавится прогноз «${dialog.config.target}».`}
              </p>
              <button className="file-button" disabled={busy} onClick={() => input.current?.click()}>
                <FileSpreadsheet />
                {busy ? 'Обрабатываем…' : 'Выбрать файл'}
                <small>CSV, TSV, XLSX, Parquet · до 25 МБ</small>
              </button>
              <input
                ref={input}
                hidden
                type="file"
                accept=".csv,.tsv,.xlsx,.parquet"
                onChange={(e) => fileAction(e.target.files?.[0])}
              />
              {dialogError && <p className="message error">{dialogError}</p>}
            </>
          )}
        </dialog>
      )}
      {toast && (
        <div className="toast" role="status">
          <Check size={18} />
          {toast}
        </div>
      )}
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
