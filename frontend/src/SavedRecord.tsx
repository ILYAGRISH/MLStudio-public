import type { ReactNode } from 'react'
import { ArrowLeft, Clock, Database, Download, Info, Settings2, Target } from 'lucide-react'
import {
  algorithms,
  metrics,
  number,
  percent,
  tableName,
  type Config,
  type Model,
  type Studio,
  type TableConfig,
} from './api'
import { modelsBackHref } from './ExperimentShared'
import './saved-record.css'

export type PracticeLink = { href: string; label: string; primary?: boolean }

export function PracticeState({
  title,
  message,
  links = [],
  children,
}: {
  title: string
  message?: string
  links?: PracticeLink[]
  children?: ReactNode
}) {
  return (
    <div className="practice-page nav02-state">
      <div className="panel nav02-state-panel" role="alert">
        <h1>{title}</h1>
        {message && <p>{message}</p>}
        {(links.length > 0 || children) && (
          <div className="nav02-state-actions">
            {links.map((link) => (
              <a
                key={link.href + link.label}
                className={link.primary ? 'primary' : 'secondary'}
                href={link.href}
              >
                {link.label}
              </a>
            ))}
            {children}
          </div>
        )}
      </div>
    </div>
  )
}

const imputeLabels: Record<string, string> = {
  median: 'Медиана',
  mean: 'Среднее',
  most_frequent: 'Мода',
}

const categoryImputeLabels: Record<string, string> = {
  most_frequent: 'Мода',
  constant: 'Отдельная категория',
}

export function tableConfigRows(cfg: TableConfig): [string, string][] {
  const rows: [string, string][] = []
  const numeric = cfg.features.filter((column) => !cfg.categorical.includes(column)).length
  rows.push(['Задача', cfg.task === 'classification' ? 'Классификация' : 'Регрессия'])
  rows.push(['Алгоритм', tableName(cfg)])
  rows.push(['Цель', cfg.target])
  rows.push(['Признаки', cfg.features.length ? `${cfg.features.length}: ${cfg.features.join(', ')}` : 'нет'])
  rows.push(['Категориальные признаки', cfg.categorical.length ? cfg.categorical.join(', ') : 'нет'])
  if (numeric) rows.push(['Пропуски в числах', imputeLabels[cfg.impute] ?? cfg.impute])
  if (cfg.categorical.length)
    rows.push(['Пропуски в категориях', categoryImputeLabels[cfg.category_impute] ?? cfg.category_impute])
  if (numeric) rows.push(['Стандартизация', cfg.scale ? 'да' : 'нет'])
  if (cfg.interactions !== undefined)
    rows.push(['Парные произведения', cfg.interactions ? 'да' : 'нет'])
  if (cfg.top_k !== undefined)
    rows.push(['Отбор по F-статистике', cfg.top_k ? `до ${cfg.top_k}` : 'без отбора'])
  if (cfg.estimator === 'tree' || cfg.estimator === 'forest')
    rows.push(['Максимальная глубина', String(cfg.depth)])
  if (cfg.comparison)
    rows.push(['Сравнение', `метрика ${cfg.comparison.metric}, разбиений ${cfg.comparison.folds}`])
  if (cfg.tuning)
    rows.push([
      'Подбор',
      `${cfg.tuning.method}, метрика ${cfg.tuning.metric}, разбиений ${cfg.tuning.folds}, попыток ${cfg.tuning.trials}, лимит ${cfg.tuning.timeout} с`,
    ])
  rows.push(['Тестовая выборка', `${cfg.test}%`])
  rows.push(['Случайное зерно (seed)', String(cfg.seed)])
  return rows
}

export function classicRows(cfg: Config): [string, string][] {
  const rows: [string, string][] = []
  const add = (label: string, value: unknown) => {
    if (value === undefined || value === null || value === '') return
    rows.push([label, typeof value === 'boolean' ? (value ? 'да' : 'нет') : String(value)])
  }
  add('Алгоритм', algorithms[cfg.algorithm]?.title ?? cfg.algorithm)
  const features = cfg.algorithm === 'linear' ? cfg.x : [cfg.x, cfg.y].filter(Boolean).join(', ')
  add(cfg.algorithm === 'linear' ? 'Признак' : 'Признаки', features)
  add('Цель', cfg.target)
  if (cfg.algorithm === 'knn') {
    add('k', cfg.k)
    add('Метрика расстояния', metrics[cfg.metric] ?? cfg.metric)
    add('Стандартизация', cfg.scale)
  } else if (cfg.algorithm === 'tree') {
    add('Максимальная глубина', cfg.depth)
    add('Минимум строк в листе', cfg.leaf)
    add('Критерий разбиения', { gini: 'Gini', entropy: 'Энтропия' }[cfg.criterion] ?? cfg.criterion)
  } else if (cfg.algorithm === 'gd') {
    add('Скорость обучения α', cfg.rate)
    add('Число шагов', cfg.steps)
  }
  if (cfg.test !== undefined && cfg.test !== null) add('Тестовая выборка', `${cfg.test}%`)
  return rows
}

function SavedMetrics({ scores }: { scores: Model['scores'] }) {
  const values = scores as unknown as Record<string, unknown>
  const readNumber = (key: string): number | undefined => {
    const value = values[key]
    return typeof value === 'number' && Number.isFinite(value) ? value : undefined
  }
  const classification =
    'accuracy' in values ||
    'f1' in values ||
    'correct' in values ||
    'train_accuracy' in values ||
    ('total' in values && !('mae' in values) && !('rmse' in values) && !('r2' in values))
  const cards: { label: string; value: string }[] = []
  if (classification) {
    const accuracy = readNumber('accuracy')
    const f1 = readNumber('f1')
    const correct = readNumber('correct')
    const total = readNumber('total')
    const trainAccuracy = readNumber('train_accuracy')
    if (accuracy !== undefined) cards.push({ label: 'Accuracy', value: percent(accuracy) })
    if (f1 !== undefined) cards.push({ label: 'F1 macro', value: f1.toFixed(3).replace('.', ',') })
    if (correct !== undefined && total !== undefined)
      cards.push({ label: 'Верных ответов', value: `${correct} / ${total}` })
    if (trainAccuracy !== undefined)
      cards.push({ label: 'Accuracy на обучении', value: percent(trainAccuracy) })
  } else {
    const r2 = readNumber('r2')
    const mae = readNumber('mae')
    const rmse = readNumber('rmse')
    const total = readNumber('total')
    if ('r2' in values) cards.push({ label: 'R²', value: r2 === undefined ? '—' : number(r2) })
    if (mae !== undefined) cards.push({ label: 'MAE', value: number(mae) })
    if (rmse !== undefined) cards.push({ label: 'RMSE', value: number(rmse) })
    if (total !== undefined) cards.push({ label: 'Тестовых строк', value: String(total) })
  }
  if (!cards.length) return <small>Числовые метрики для этой записи не сохранялись.</small>
  return (
    <div className="saved-record-metrics">
      {cards.map((card) => (
        <div className="saved-record-metric" key={card.label}>
          <small>{card.label}</small>
          <strong>{card.value}</strong>
        </div>
      ))}
    </div>
  )
}

export function SavedRecord({
  model,
  studio,
  predict,
  reportHref,
}: {
  model: Model
  studio: Studio
  predict: (model: Model) => void
  reportHref?: string
}) {
  const cfg = model.config
  const table = cfg.algorithm === 'table'
  const title = table ? tableName(cfg) : (algorithms[cfg.algorithm]?.title ?? cfg.algorithm)
  const dataset = studio.datasets.find((item) => item.id === cfg.dataset)
  const datasetName = dataset?.name ?? cfg.dataset
  const date = new Date(model.date)
  const dateText = Number.isNaN(date.getTime()) ? model.date : date.toLocaleString('ru')
  const rows = table ? tableConfigRows(cfg) : classicRows(cfg)
  const unavailable = model.available === false
  const hasReport = model.has_report === true
  return (
    <div className="practice-page saved-record-page">
      <div className="saved-record-head">
        <div className="grow">
          <a className="link" href={modelsBackHref()}>
            <ArrowLeft size={15} />
            К экспериментам
          </a>
          <h1>{title}</h1>
          {model.name && <p className="saved-record-name">{model.name}</p>}
          <p className="saved-record-summary">
            <span>
              <Clock size={14} />
              {dateText}
            </span>
            <span>
              <Database size={14} />
              {datasetName}
            </span>
          </p>
        </div>
        <div className="row saved-record-actions">
          {reportHref && !unavailable && (
            <a className="primary" href={reportHref}>
              Открыть отчёт в журнале
            </a>
          )}
          {table && !unavailable && dataset && dataset.available !== false && (
            <a className="secondary" href={'#practice/copy/' + encodeURIComponent(model.id)}>
              Повторить с изменениями
            </a>
          )}
          <button
            className={reportHref && !unavailable ? 'secondary' : 'primary'}
            disabled={unavailable}
            title={unavailable ? 'Файл модели недоступен' : undefined}
            onClick={() => predict(model)}
          >
            <Download />
            Прогноз XLSX
          </button>
        </div>
      </div>
      {unavailable ? (
        <div className="saved-record-note saved-record-warning" role="note">
          <Info size={18} />
          <div>
            <b>Файл модели недоступен</b>
            <small>
              Файл модели не найден на диске, поэтому полный отчёт, разбор строк и прогноз не
              загружаются. Ниже показаны только сохранённые архивные параметры и метрики; обучение не
              запускалось.
            </small>
          </div>
        </div>
      ) : reportHref ? (
        <div className="saved-record-note saved-record-info" role="note">
          <Info size={18} />
          <div>
            <b>Полный отчёт сохранён в журнале</b>
            <small>
              Для классической модели полный отчёт и разбор тестовых строк открываются в журнале
              экспериментов по ссылке <a href={reportHref}>«Открыть отчёт в журнале»</a>.
            </small>
          </div>
        </div>
      ) : hasReport ? (
        <div className="saved-record-note saved-record-info" role="note">
          <Info size={18} />
          <div>
            <b>Полный отчёт сохранён</b>
            <small>Откройте запись из журнала, чтобы посмотреть отчёт и разбор строк.</small>
          </div>
        </div>
      ) : (
        <div className="saved-record-note" role="note">
          <Info size={18} />
          <div>
            <b>Полный отчёт не сохранялся</b>
            <small>
              Для этой записи доступны только сохранённые метрики и настройки. Прогнозы, код и разбор
              тестовых строк не сохранялись.
            </small>
          </div>
        </div>
      )}
      {(model.task_id || model.job_id) && (
        <p className="saved-record-links">
          {model.task_id && (
            <a href={'#models?task=' + encodeURIComponent(model.task_id)}>Связанные записи задачи</a>
          )}
          {model.job_id && (
            <a href={'#practice/job/' + encodeURIComponent(model.job_id)}>Открыть задание подбора</a>
          )}
        </p>
      )}
      {!dataset && (
        <p className="saved-record-missing">
          Исходный датасет «{cfg.dataset}» не найден в библиотеке. Настройки показаны по сохранённой
          конфигурации модели.
        </p>
      )}
      <section className="panel saved-record-section">
        <div className="panel-head">
          <Target size={18} />
          <h2>Сохранённые метрики</h2>
        </div>
        <div className="saved-record-body">
          <SavedMetrics scores={model.scores} />
        </div>
      </section>
      <section className="panel saved-record-section">
        <div className="panel-head">
          <Settings2 size={18} />
          <h2>Настройки запуска</h2>
        </div>
        <div className="saved-record-body">
          <dl className="saved-record-settings">
            {rows.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </div>
  )
}
