import { useCallback, useEffect, useMemo, useState } from 'react'
import { Chart } from './Chart'
import { Metrics } from './Metrics'
import {
  Activity,
  ArrowLeft,
  CalendarDays,
  Clock,
  Database,
  Download,
  ExternalLink,
  FlaskConical,
  Info,
  LoaderCircle,
  RefreshCw,
  Settings2,
  Target,
} from 'lucide-react'
import { algorithms, api, type Config, type Model, type Result, type Studio, type TableConfig } from './api'
import { classicRows, tableConfigRows } from './SavedRecord'
import ResultActions from './ResultActions'
import { taskDisplayName, taskHref, useTaskNames } from './ExperimentTasks'
import {
  STATUS_LABELS,
  SOURCE_LABELS,
  canonicalMethod,
  describeModel,
  formatDatasetLabel,
  formatEntryDate,
  isActiveStatus,
  isModelSource,
  modelEntry,
  normalizeDetail,
  normalizeWarningMessage,
  parseModelsRoute,
  modelsBackHref,
  shortenDatasetText,
  sourceOfModel,
  statusTone,
  toolLabel,
  type ExperimentDetail,
  type ExperimentEntry,
} from './ExperimentShared'
import './savedModels.css'

export type ExperimentRecordProps = {
  studio: Studio
  predict: (model: Model) => void
  route: string
  source?: string
  id?: string
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined
}

function settingValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? 'да' : 'нет'
  if (typeof value === 'number' || typeof value === 'string') return String(value)
  if (Array.isArray(value)) return value.map((item) => settingValue(item)).join(', ')
  try {
    return JSON.stringify(value)
  } catch {
    return String(value)
  }
}

function configRows(raw: unknown): [string, string][] {
  const record = asRecord(raw)
  if (!record) return []
  if (record.algorithm === 'table') {
    try {
      return tableConfigRows(record as unknown as TableConfig)
    } catch {
      // fall through to the generic representation
    }
  }
  if (
    typeof record.algorithm === 'string' &&
    Object.hasOwn(algorithms, record.algorithm) &&
    typeof record.dataset === 'string'
  ) {
    try {
      return classicRows(record as unknown as Config)
    } catch {
      // fall through to the generic representation
    }
  }
  return Object.entries(record)
    .filter(([, value]) => value !== undefined && value !== null && value !== '')
    .map(([key, value]) => [key, settingValue(value)] as [string, string])
}

function isResultData(raw: unknown): raw is Result {
  const record = asRecord(raw)
  if (!record) return false
  return (
    (record.kind === 'classification' || record.kind === 'regression') &&
    Array.isArray(record.points) &&
    typeof record.code === 'string' &&
    Boolean(asRecord(record.scores))
  )
}

function ConfigSection({
  title,
  rows,
  rawConfig,
}: {
  title: string
  rows: [string, string][]
  rawConfig?: unknown
}) {
  if (!rows.length && rawConfig === undefined) return null
  return (
    <section className="saved-models__panel" aria-label={title}>
      <div className="saved-models__panel-head">
        <Settings2 size={18} aria-hidden="true" />
        <h2>{title}</h2>
      </div>
      {rows.length > 0 && (
        <dl className="saved-models__settings">
          {rows.map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
      )}
      {!rows.length && rawConfig !== undefined && (
        <pre className="saved-models__code-block">
          {typeof rawConfig === 'string' ? rawConfig : JSON.stringify(rawConfig, null, 2)}
        </pre>
      )}
      {rows.length > 0 && rawConfig !== undefined && (
        <details className="saved-models__raw-config">
          <summary>Полная конфигурация запуска</summary>
          <pre className="saved-models__code-block">
            {typeof rawConfig === 'string' ? rawConfig : JSON.stringify(rawConfig, null, 2)}
          </pre>
        </details>
      )}
    </section>
  )
}

export function ExperimentRecord({ studio, predict, route, source, id }: ExperimentRecordProps) {
  const parsed = parseModelsRoute(route)
  const parsedSource = parsed.kind === 'detail' ? parsed.source : ''
  const parsedId = parsed.kind === 'detail' ? parsed.id : ''
  const detailId = id ?? parsedId
  const explicitSource = source ?? parsedSource
  const model = useMemo(
    () => studio.saved.find((item) => item.id === detailId),
    [studio.saved, detailId],
  )
  const effectiveSource = explicitSource || (model ? sourceOfModel(model) : '')
  const modelDatasetName = model
    ? formatDatasetLabel(
        model.config.dataset,
        studio.datasets.find((dataset) => dataset.id === model.config.dataset)?.name ??
          model.config.dataset,
      )
    : ''
  const localEntry = useMemo<ExperimentEntry | undefined>(
    () => (model ? modelEntry(model, modelDatasetName) : undefined),
    [model, modelDatasetName],
  )

  const [detail, setDetail] = useState<ExperimentDetail | undefined>(undefined)
  const [detailError, setDetailError] = useState('')
  const [loadingDetail, setLoadingDetail] = useState(true)
  const [report, setReport] = useState<Result | undefined>(undefined)
  const [reportError, setReportError] = useState('')
  const [reportLoading, setReportLoading] = useState(false)
  const [backHref] = useState(() => modelsBackHref())

  const loadDetail = useCallback(
    async (silent = false) => {
      if (!detailId) {
        if (!silent) {
          setDetailError('В адресе не указан идентификатор записи.')
          setLoadingDetail(false)
        }
        return
      }
      if (!effectiveSource) {
        if (!silent) {
          setDetailError('В адресе не указан источник записи.')
          setLoadingDetail(false)
        }
        return
      }
      if (!silent) setLoadingDetail(true)
      try {
        const raw = await api<ExperimentDetail>(
          `experiments/${encodeURIComponent(effectiveSource)}/${encodeURIComponent(detailId)}`,
        )
        const next = normalizeDetail(raw)
        if (!next) throw new Error('Сервер вернул запись в неизвестном формате.')
        setDetail(next)
        setDetailError('')
      } catch (error) {
        if (!silent) setDetailError(normalizeWarningMessage(error))
      } finally {
        if (!silent) setLoadingDetail(false)
      }
    },
    [detailId, effectiveSource],
  )

  useEffect(() => {
    setDetail(undefined)
    setDetailError('')
    setLoadingDetail(true)
    void loadDetail(false)
  }, [loadDetail])

  useEffect(() => {
    if (!detail || !isActiveStatus(detail.status)) return
    const timer = window.setInterval(() => {
      void loadDetail(true)
    }, 2000)
    return () => window.clearInterval(timer)
  }, [detail, loadDetail])

  const classicReportId =
    model &&
    model.config.algorithm !== 'table' &&
    model.available !== false &&
    model.has_report === true
      ? model.id
      : ''
  useEffect(() => {
    setReport(undefined)
    setReportError('')
    if (!classicReportId) {
      setReportLoading(false)
      return
    }
    let active = true
    setReportLoading(true)
    api<unknown>(`report/${encodeURIComponent(classicReportId)}`)
      .then((raw) => {
        if (!active) return
        if (!isResultData(raw)) throw new Error('Сервер вернул отчёт в неизвестном формате.')
        setReport(raw)
      })
      .catch((error) => {
        if (active) setReportError(normalizeWarningMessage(error))
      })
      .finally(() => {
        if (active) setReportLoading(false)
      })
    return () => {
      active = false
    }
  }, [classicReportId])

  const entry: ExperimentEntry | undefined = detail ?? localEntry
  const datasetId = model?.config.dataset ?? entry?.dataset ?? ''
  const datasetName = datasetId
    ? formatDatasetLabel(
        datasetId,
        studio.datasets.find((dataset) => dataset.id === datasetId)?.name ?? datasetId,
      )
    : ''
  const linkedModels = useMemo(() => {
    if (!entry) return []
    const ids = new Set(entry.model_ids)
    if (isModelSource(entry.source) && entry.id && studio.saved.some((item) => item.id === entry.id))
      ids.add(entry.id)
    ids.delete(model?.id ?? '')
    ids.delete(detailId)
    return [...ids]
      .map((linkedId) => studio.saved.find((item) => item.id === linkedId))
      .filter((item): item is Model => Boolean(item))
  }, [entry, studio.saved, model, detailId])

  const linkedInfo = useMemo(() => {
    const map = new Map<string, ReturnType<typeof describeModel>>()
    for (const item of linkedModels) {
      const name = formatDatasetLabel(
        item.config.dataset,
        studio.datasets.find((dataset) => dataset.id === item.config.dataset)?.name ??
          item.config.dataset,
      )
      map.set(item.id, describeModel(item, name))
    }
    return map
  }, [linkedModels, studio.datasets])

  const taskId = entry?.task_id ?? model?.task_id ?? ''
  const taskNames = useTaskNames(taskId ? [taskId] : [])

  if (!entry) {
    if (loadingDetail && detailId) {
      return (
        <div className="saved-models saved-models__detail">
          <a className="saved-models__back" href={backHref}>
            <ArrowLeft size={16} aria-hidden="true" />
            К списку
          </a>
          <section className="saved-models__state" aria-label="Загрузка записи">
            <LoaderCircle size={28} className="saved-models__spin" aria-hidden="true" />
            <h2>Загружаем запись…</h2>
            <p>Читаем сохранённые сведения о запуске.</p>
          </section>
        </div>
      )
    }
    return (
      <div className="saved-models saved-models__detail">
        <a className="saved-models__back" href={backHref}>
          <ArrowLeft size={16} aria-hidden="true" />
          К списку
        </a>
        <section className="saved-models__state" role="alert" aria-label="Запись не найдена">
          <Info size={28} aria-hidden="true" />
          <h2>Запись не найдена</h2>
          <p>
            {detailId
              ? `Запись «${detailId}» не найдена или недоступна. Возможно, ссылка устарела или источник отключён.`
              : 'В адресе не указан идентификатор записи.'}{' '}
            {detailError ? `Ответ сервера: ${detailError}. ` : ''}
            Обучение не запускалось.
          </p>
          <div className="saved-models__state-actions">
            <a className="saved-models__btn saved-models__btn--primary" href="#models">
              К экспериментам
            </a>
            <a className="saved-models__btn saved-models__btn--secondary" href="#models?view=saved">
              Мои модели
            </a>
            <a className="saved-models__btn saved-models__btn--secondary" href="#lab">
              В лабораторию
            </a>
          </div>
        </section>
      </div>
    )
  }

  const routeSource = entry.source || effectiveSource
  const classicConfig =
    model && model.config.algorithm !== 'table' ? (model.config as Config) : undefined
  const fallbackOpenHref = isModelSource(routeSource)
    ? `#practice/saved/${encodeURIComponent(model?.id ?? detailId)}`
    : '#models'
  const openHref = entry.href || fallbackOpenHref
  const selfDetailHref = `#models/${encodeURIComponent(routeSource)}/${encodeURIComponent(entry.id)}`
  const openIsSelf = openHref === `#${route}` || openHref === selfDetailHref
  const unavailable = model?.available === false
  const classicHasReport = Boolean(classicConfig && model?.has_report === true && !unavailable)
  const isTableModel = Boolean(model && model.config.algorithm === 'table')
  const classicResultShown = classicHasReport && !reportLoading && !reportError && Boolean(report)
  const settingsRows = model ? configRows(model.config) : configRows(detail?.config)
  const modelInfo = model ? describeModel(model, datasetName || modelDatasetName) : undefined
  const tableReportHref = model ? `#practice/saved/${encodeURIComponent(model.id)}` : ''

  return (
    <div
      className="saved-models saved-models__detail"
      data-view="detail"
      data-source={routeSource}
      data-status={entry.status}
    >
      <a className="saved-models__back" href={backHref}>
        <ArrowLeft size={16} aria-hidden="true" />
        К списку
      </a>

      <div className="saved-models__headline">
        <div className="saved-models__heading saved-models__detail-heading">
          <h1>{model?.name?.trim() ? model.name.trim() : shortenDatasetText(entry.title)}</h1>
          <span className={`saved-models__badge saved-models__badge--${entry.source}`}>
            {SOURCE_LABELS[entry.source] ?? entry.source}
          </span>
          <span
            className={`saved-models__badge saved-models__status saved-models__status--${statusTone(entry.status)}`}
          >
            {entry.status === 'running' && (
              <LoaderCircle size={13} className="saved-models__spin" aria-hidden="true" />
            )}
            {STATUS_LABELS[entry.status]}
          </span>
          {!entry.available && (
            <span className="saved-models__badge saved-models__badge--danger">Недоступно</span>
          )}
        </div>
        <div className="saved-models__actions saved-models__detail-actions">
          {!openIsSelf && (
            <a
              className="saved-models__btn saved-models__btn--primary"
              href={openHref}
              title={entry.href || 'Открыть запись'}
            >
              <ExternalLink size={16} aria-hidden="true" />
              Открыть
            </a>
          )}
          {model && (
            <button
              type="button"
              className="saved-models__btn saved-models__btn--secondary"
              onClick={() => predict(model)}
              disabled={unavailable}
              title={
                unavailable
                  ? 'Файл модели недоступен — прогноз XLSX сейчас невозможен'
                  : 'Применить модель к новой таблице и скачать XLSX'
              }
            >
              <Download size={16} aria-hidden="true" />
              Прогноз XLSX
            </button>
          )}
          {model && <ResultActions model={model} studio={studio} />}
        </div>
      </div>

      {model?.name?.trim() &&
        modelInfo?.title &&
        modelInfo.title !== model.name.trim() && (
          <p className="saved-models__detail-subtitle">{modelInfo.title}</p>
        )}

      <p className="saved-models__meta saved-models__detail-meta">
        <span className="saved-models__meta-item">
          <CalendarDays size={14} aria-hidden="true" />
          <time dateTime={entry.date}>{formatEntryDate(entry.date)}</time>
        </span>
        {entry.tool && (
          <span className="saved-models__meta-item" title={entry.tool}>
            <FlaskConical size={14} aria-hidden="true" />
            {toolLabel(entry.tool)}
          </span>
        )}
        {datasetId && (
          <a
            className="saved-models__meta-item saved-models__meta-link"
            href={`#datasets/${encodeURIComponent(datasetId)}`}
            title="Открыть набор данных"
          >
            <Database size={14} aria-hidden="true" />
            {datasetName || datasetId}
          </a>
        )}
        {entry.method && (
          <span className="saved-models__meta-item">
            <Activity size={14} aria-hidden="true" />
            {canonicalMethod(entry.method) || entry.method}
          </span>
        )}
        {entry.target && <span className="saved-models__meta-item">Цель: {entry.target}</span>}
        {modelInfo && <span className="saved-models__meta-item">{modelInfo.task}</span>}
        <span className="saved-models__id" title={`ID: ${entry.id}`}>
          ID {entry.id}
        </span>
      </p>

      {entry.progress && (
        <p className="saved-models__progress" role="status">
          <Clock size={14} aria-hidden="true" />
          {entry.progress}
        </p>
      )}
      {entry.error && (
        <p className="saved-models__error" role="alert">
          {entry.error}
        </p>
      )}
      {!entry.available && !unavailable && (
        <p className="saved-models__unavailable" role="note">
          Запуск или его файлы сейчас недоступны. Сохранённые сведения остаются доступными для
          просмотра.
        </p>
      )}
      {unavailable && (
        <div className="saved-models__notice saved-models__notice--quiet" role="note">
          <Info size={17} aria-hidden="true" />
          <p>
            Файл модели недоступен: прогноз XLSX и полный отчёт сейчас открыть нельзя. Сохранённые
            метрики, параметры запуска и ссылка на данные остаются доступны.
          </p>
        </div>
      )}
      {detailError && model && (
        <p className="saved-models__notice saved-models__notice--inline" role="status">
          <Info size={16} aria-hidden="true" />
          Сведения журнала недоступны: {detailError}. Показаны сохранённые данные модели.
        </p>
      )}
      {taskId && (
        <p className="saved-models__task-link">
          Задача:{' '}
          {taskNames[taskId] ? (
            <a href={taskHref(taskId)} title={`ID задачи: ${taskId}`}>
              {taskNames[taskId]}
            </a>
          ) : (
            <span title={`ID задачи: ${taskId}`}>{taskDisplayName(taskId, taskNames)}</span>
          )}{' '}
          · <a href={`#models?task=${encodeURIComponent(taskId)}`}>Записи задачи</a>
        </p>
      )}

      {classicHasReport && (
        <>
          {reportLoading && (
            <section className="saved-models__panel" aria-label="Загрузка отчёта">
              <p className="saved-models__detail-summary">
                <LoaderCircle size={16} className="saved-models__spin" aria-hidden="true" />{' '}
                Загружаем сохранённый отчёт…
              </p>
            </section>
          )}
          {!reportLoading && reportError && (
            <div className="saved-models__notice saved-models__notice--error" role="alert">
              <Info size={17} aria-hidden="true" />
              <p>
                Не удалось загрузить сохранённый отчёт: {reportError}. Обучение не запускалось;
                ниже показаны сохранённые метрики и настройки.
              </p>
            </div>
          )}
          {!reportLoading && !reportError && report && classicConfig && model && (
            <>
              <section className="saved-models__panel" aria-label="Результат запуска">
                <div className="saved-models__panel-head">
                  <h2>Результат запуска</h2>
                  <span className="saved-models__badge saved-models__badge--task">
                    Точный сохранённый отчёт
                  </span>
                </div>
                <div className="saved-models__chart">
                  <Chart data={report} config={classicConfig} modelId={model.id} />
                </div>
                <Metrics scores={report.scores} />
              </section>
            </>
          )}
        </>
      )}

      {isTableModel && model && (
        <div className="saved-models__notice saved-models__notice--quiet" role="note">
          <Info size={17} aria-hidden="true" />
          <div>
            {unavailable ? (
              <>
                <b>Полный отчёт и прогнозы недоступны</b>
                <p>
                  Файл модели не найден, поэтому открыть отчёт в практикуме и построить прогноз
                  нельзя. Метрики и параметры сохранены в записи.
                </p>
              </>
            ) : model.has_report === true ? (
              <>
                <b>Полный отчёт открывается в практикуме</b>
                <p>
                  Здесь — краткая сводка, параметры и связи. Прогнозы, код и разбор ошибок:{' '}
                  <a href={tableReportHref}>открыть сохранённый отчёт</a>.
                </p>
              </>
            ) : (
              <>
                <b>Полный отчёт не сохранялся</b>
                <p>
                  Для этой записи доступны сохранённые метрики и настройки; прогноз можно построить
                  по сохранённой модели.
                </p>
              </>
            )}
          </div>
        </div>
      )}

      {model && !isTableModel && model.has_report !== true && (
        <div className="saved-models__notice saved-models__notice--quiet" role="note">
          <Info size={17} aria-hidden="true" />
          <div>
            <b>Полный отчёт не сохранялся</b>
            <p>
              Для этой записи доступны только сохранённые метрики и настройки. График, код и
              разбор тестовых строк не сохранялись.
            </p>
          </div>
        </div>
      )}

      {model && model.has_report === true && !isTableModel && unavailable && (
        <div className="saved-models__notice saved-models__notice--quiet" role="note">
          <Info size={17} aria-hidden="true" />
          <div>
            <b>Полный отчёт недоступен</b>
            <p>Файл модели отсутствует, поэтому отчёт не запрашивался. Метрики и настройки ниже.</p>
          </div>
        </div>
      )}

      {model && classicHasReport && !reportLoading && !reportError && !report && (
        <div className="saved-models__notice saved-models__notice--error" role="alert">
          <Info size={17} aria-hidden="true" />
          <p>
            Сохранённый отчёт не получен. Обучение не запускалось; ниже показаны сохранённые
            метрики и настройки.
          </p>
        </div>
      )}

      {model && !classicResultShown && (
        <section className="saved-models__panel" aria-label="Сохранённые метрики">
          <div className="saved-models__panel-head">
            <Target size={18} aria-hidden="true" />
            <h2>Сохранённые метрики</h2>
          </div>
          <Metrics scores={model.scores} />
        </section>
      )}
      <ConfigSection
        title={model ? 'Настройки запуска' : 'Параметры запуска'}
        rows={settingsRows}
        rawConfig={detail?.config}
      />

      {linkedModels.length > 0 && (
        <section className="saved-models__panel" aria-label="Связанные модели">
          <div className="saved-models__panel-head">
            <h2>{entry.source === 'job' ? 'Модели задания' : 'Связанные модели'}</h2>
          </div>
          <ul className="saved-models__linked-list saved-models__linked-list--detail">
            {linkedModels.map((item) => {
              const linkedSource = sourceOfModel(item)
              const info = linkedInfo.get(item.id)
              const title = item.name || info?.title || item.id
              return (
                <li key={item.id} className="saved-models__linked-item">
                  <a
                    className="saved-models__linked-link"
                    href={`#models/${linkedSource}/${encodeURIComponent(item.id)}`}
                    title={title}
                  >
                    {title}
                  </a>
                  <a
                    className="saved-models__linked-open"
                    href={`#practice/saved/${encodeURIComponent(item.id)}`}
                  >
                    К модели
                  </a>
                  {item.available !== false ? (
                    <button
                      type="button"
                      className="saved-models__link-btn"
                      onClick={() => predict(item)}
                    >
                      <Download size={14} aria-hidden="true" />
                      Прогноз XLSX
                    </button>
                  ) : (
                    <span className="saved-models__unavailable">Файл модели недоступен</span>
                  )}
                  <ResultActions model={item} studio={studio} />
                </li>
              )
            })}
          </ul>
        </section>
      )}

      {modelInfo && modelInfo.features.length > 0 && (
        <p className="saved-models__features saved-models__detail-features">
          Признаки: {modelInfo.features.join(', ')}
        </p>
      )}

      {model && !studio.datasets.some((dataset) => dataset.id === model.config.dataset) && (
        <p className="saved-models__unavailable">
          Исходный датасет «{formatDatasetLabel(model.config.dataset)}» не найден в библиотеке.
          Настройки показаны по сохранённой конфигурации модели.
        </p>
      )}

      {detail && isActiveStatus(detail.status) && (
        <p className="saved-models__live saved-models__live--detail" role="status">
          <LoaderCircle size={14} className="saved-models__spin" aria-hidden="true" />
          Запуск ещё выполняется — статус обновляется автоматически.
          <button
            type="button"
            className="saved-models__link-btn"
            onClick={() => void loadDetail(false)}
          >
            <RefreshCw size={14} aria-hidden="true" />
            Обновить
          </button>
        </p>
      )}
    </div>
  )
}

export default ExperimentRecord
