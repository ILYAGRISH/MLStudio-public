import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Copy, Database, Trash2 } from 'lucide-react'
import type { Dataset, Studio, TableConfig } from './api'
import { PracticeHeader } from './PracticeStart'
import { PracticeState } from './SavedRecord'
import {
  TaskHttpError,
  createTask,
  deleteTask,
  listTasks,
  type Task,
} from './taskApi'
import {
  cleanComparison,
  cleanModes,
  cleanTuning,
  cloneTableConfig,
  comparisonDefaults,
  modeOf,
  modeLabel,
  normalizeTable,
  preset,
  taskHash,
  tuningDefaults,
  withMode,
  type FormMode,
} from './taskUtils'
import type { DraftModes } from './practiceDraft'
import { forgetRememberedTask, rememberPracticeDataset } from './practiceContext'

function taskDate(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString('ru')
}

function taskDatasetName(studio: Studio, task: Task) {
  return studio.datasets.find((d) => d.id === task.config.dataset)?.name ?? task.config.dataset
}

function taskTaskLabel(cfg: TableConfig) {
  return cfg.task === 'classification' ? 'Классификация' : 'Регрессия'
}

export function TaskList({ studio, upload }: { studio: Studio; upload: () => void }) {
  const [state, setState] = useState<
    { status: 'loading' } | { status: 'error'; message: string } | { status: 'ready'; tasks: Task[] }
  >({ status: 'loading' })
  const [attempt, retry] = useState(0)
  const [query, setQuery] = useState('')
  const [confirmId, setConfirmId] = useState<string>()
  const [deleting, setDeleting] = useState<string>()
  const [actionError, setActionError] = useState('')
  useEffect(() => {
    let active = true
    setState({ status: 'loading' })
    listTasks()
      .then((tasks) => {
        if (active) setState({ status: 'ready', tasks })
      })
      .catch((e) => {
        if (active) setState({ status: 'error', message: (e as Error).message })
      })
    return () => {
      active = false
    }
  }, [attempt])
  const remove = async (task: Task) => {
    setDeleting(task.id)
    setActionError('')
    try {
      await deleteTask(task.id, task.revision)
      forgetRememberedTask(task.id)
      setState((current) =>
        current.status === 'ready'
          ? { status: 'ready', tasks: current.tasks.filter((item) => item.id !== task.id) }
          : current,
      )
      setConfirmId(undefined)
    } catch (e) {
      const message =
        e instanceof TaskHttpError && e.status === 409
          ? 'Задача уже изменена в другой вкладке. Список обновлён — проверьте задачу перед удалением.'
          : (e as Error).message
      setActionError(message)
      if (e instanceof TaskHttpError && e.status === 409) retry((n) => n + 1)
    } finally {
      setDeleting(undefined)
    }
  }
  const tasks =
    state.status === 'ready'
      ? [...state.tasks].sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)))
      : []
  const tokens = query.toLocaleLowerCase('ru').replace(/ё/g, 'е').split(/\s+/).filter(Boolean)
  const visible = tasks.filter((task) => {
    if (!tokens.length) return true
    const haystack = [
      task.name,
      taskDatasetName(studio, task),
      task.config.target,
      taskTaskLabel(task.config),
      modeLabel(modeOf(task.config)),
    ]
      .join(' ')
      .toLocaleLowerCase('ru')
      .replace(/ё/g, 'е')
    return tokens.every((token) => haystack.includes(token))
  })
  return (
    <div className="practice-page pilot-tasks-page">
      <PracticeHeader upload={upload} />
      <div className="headline">
        <div>
          <a className="link" href="#practice">
            <ArrowLeft size={15} />
            К практике
          </a>
          <h1>Мои задачи</h1>
          <p className="pilot-subtitle">Именованные задачи с настройками таблиц и связанными запусками</p>
        </div>
        <a className="primary" href="#practice/new">
          Новая задача
        </a>
      </div>
      {state.status === 'loading' && <p className="message">Загружаем задачи…</p>}
      {state.status === 'error' && (
        <PracticeState
          title="Не удалось загрузить задачи"
          message={state.message}
          links={[
            { href: '#practice', label: 'К практике', primary: true },
            { href: '#practice/new', label: 'Новая задача' },
          ]}
        >
          <button className="secondary" onClick={() => retry((n) => n + 1)}>
            Повторить
          </button>
        </PracticeState>
      )}
      {state.status === 'ready' && (
        <>
          {actionError && (
            <div className="message error" role="alert">
              {actionError}
            </div>
          )}
          {!tasks.length ? (
            <section className="panel pilot-tasks-empty">
              <Database size={28} />
              <h2>Задач пока нет</h2>
              <p>
                Соберите настройки на таблице и нажмите «Сохранить задачу» — задача сохранит данные,
                цель, признаки, подготовку, разбиение и параметры режимов даже без обучения.
              </p>
              <div className="row pilot-new-warning-actions">
                <a className="primary" href="#practice/new">
                  Создать задачу
                </a>
                <a className="secondary" href="#practice">
                  Открыть практикум
                </a>
              </div>
            </section>
          ) : (
            <>
              <div className="pilot-tasks-toolbar">
                <label className="search">
                  <input
                    type="search"
                    placeholder="Поиск по названию, таблице, цели"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                </label>
                <small>
                  Задач: {visible.length} из {tasks.length}
                </small>
              </div>
              {!visible.length ? (
                <section className="panel pilot-tasks-empty">
                  <h2>Ничего не найдено</h2>
                  <p>Измените запрос или очистите поиск.</p>
                  <button className="secondary" onClick={() => setQuery('')}>
                    Очистить поиск
                  </button>
                </section>
              ) : (
                <div className="pilot-task-list">
                  {visible.map((task) => {
                    const cfg = task.config
                    const mode = modeOf(cfg)
                    const datasetName = taskDatasetName(studio, task)
                    return (
                      <article className="panel pilot-task-card" key={task.id}>
                        <div className="pilot-task-card-main">
                          <h2>{task.name}</h2>
                          <p className="pilot-task-card-meta">
                            <span>{datasetName}</span>
                            <span>{taskTaskLabel(cfg)}</span>
                            <span>цель: {cfg.target}</span>
                            <span>признаков: {cfg.features.length}</span>
                            <span>режим: {modeLabel(mode)}</span>
                          </p>
                          <small>
                            Обновлена: {taskDate(task.updated_at)} · ревизия {task.revision}
                          </small>
                        </div>
                        <div className="pilot-task-card-actions">
                          <a
                            className="primary"
                            href={'#' + taskHash(task.id, mode)}
                          >
                            Открыть
                          </a>
                          <a className="secondary" href={'#models?task=' + encodeURIComponent(task.id)}>
                            Модели задачи
                          </a>
                          <a
                            className="secondary"
                            href={'#practice/jobs?task=' + encodeURIComponent(task.id)}
                          >
                            История подбора
                          </a>
                          {studio.datasets.some(
                            (d) => d.id !== cfg.dataset && d.available !== false,
                          ) && (
                            <label className="pilot-task-copy-select">
                              <Copy size={14} />
                              <select
                                aria-label={'Создать копию задачи «' + task.name + '» на другой таблице'}
                                value=""
                                onChange={(e) => {
                                  if (!e.target.value) return
                                  location.hash =
                                    'practice/task/' +
                                    encodeURIComponent(task.id) +
                                    '?dataset=' +
                                    encodeURIComponent(e.target.value)
                                }}
                              >
                                <option value="">Копия на таблице…</option>
                                {studio.datasets
                                  .filter((d) => d.id !== cfg.dataset && d.available !== false)
                                  .map((d) => (
                                    <option key={d.id} value={d.id}>
                                      {d.name}
                                    </option>
                                  ))}
                              </select>
                            </label>
                          )}
                          {confirmId === task.id ? (
                            <span className="pilot-task-delete-confirm">
                              <button
                                className="secondary pilot-danger"
                                disabled={deleting === task.id}
                                onClick={() => remove(task)}
                              >
                                {deleting === task.id ? 'Удаляем…' : 'Удалить задачу'}
                              </button>
                              <button
                                className="link"
                                disabled={deleting === task.id}
                                onClick={() => setConfirmId(undefined)}
                              >
                                Отмена
                              </button>
                            </span>
                          ) : (
                            <button
                              className="link pilot-task-delete"
                              aria-label={'Удалить задачу ' + task.name}
                              onClick={() => {
                                setActionError('')
                                setConfirmId(task.id)
                              }}
                            >
                              <Trash2 size={14} />
                              Удалить
                            </button>
                          )}
                        </div>
                      </article>
                    )
                  })}
                </div>
              )}
            </>
          )}
        </>
      )}
    </div>
  )
}

type CopyMapping = {
  config?: TableConfig
  modes: DraftModes
  issues: string[]
  differences: string[]
  features: string[]
  categorical: string[]
}

function copyMapping(
  task: Task,
  target: Dataset,
  originalDataset: Dataset | undefined,
  targetColumn: string,
  taskType: TableConfig['task'],
): CopyMapping {
  const original = task.config
  const issues: string[] = []
  const differences: string[] = []
  const oldName = originalDataset?.name ?? original.dataset
  differences.push(`Таблица: «${oldName}» → «${target.name}» (${target.rows} строк, ${target.columns.length} столбцов).`)
  if (originalDataset && originalDataset.rows !== target.rows)
    differences.push(`Число строк: ${originalDataset.rows} → ${target.rows}.`)
  if (!targetColumn) {
    issues.push(
      `В таблице «${target.name}» нет исходной цели «${original.target}» — выберите целевой столбец.`,
    )
  } else if (!target.columns.includes(targetColumn)) {
    issues.push(`Столбец «${targetColumn}» отсутствует в таблице «${target.name}».`)
  } else if (taskType === 'regression' && !target.numeric.includes(targetColumn)) {
    issues.push('Для регрессии целевой столбец должен быть числовым.')
  } else if (taskType === 'classification') {
    const index = target.columns.indexOf(targetColumn)
    const unique = index >= 0 ? target.counts[index] : undefined
    if (unique !== undefined && unique < 2)
      issues.push('Для классификации в целевом столбце должно быть не менее двух классов.')
  }
  if (targetColumn && targetColumn !== original.target) {
    if (target.columns.includes(original.target)) differences.push(`Цель изменена: ${original.target} → ${targetColumn}.`)
    else differences.push(`Цель: ${original.target} отсутствовала в новой таблице, выбрана ${targetColumn}.`)
  } else if (targetColumn) {
    differences.push(`Цель сохранена: ${targetColumn}.`)
  }
  const missingFeatures = original.features.filter((column) => !target.columns.includes(column))
  let features = original.features.filter(
    (column) => column !== targetColumn && target.columns.includes(column),
  )
  if (missingFeatures.length)
    differences.push(`Нет столбцов исходных признаков: ${missingFeatures.join(', ')} — исключены из копии.`)
  const oldColumns = new Set(
    originalDataset?.columns ?? [...original.features, original.target, ...original.categorical],
  )
  const added = target.columns.filter((column) => !oldColumns.has(column) && column !== targetColumn)
  let fallbackUsed = false
  if (!features.length && targetColumn) {
    const fallback = preset(target, targetColumn).features.filter((column) => column !== targetColumn)
    if (fallback.length) {
      features = fallback
      fallbackUsed = true
      differences.push(
        `Общих признаков не осталось — выбраны доступные признаки новой таблицы: ${fallback.join(', ')}.`,
      )
    } else {
      issues.push('В таблице не осталось признаков для выбранной цели.')
    }
  }
  if (added.length && !fallbackUsed)
    differences.push(
      `${originalDataset ? 'Новые столбцы таблицы' : 'Прочие столбцы таблицы'}: ${added.slice(0, 12).join(', ')}${added.length > 12 ? '…' : ''} — не добавлены автоматически.`,
    )
  const typeChanges: string[] = []
  for (const column of features) {
    const wasCategorical = original.categorical.includes(column)
    const nowNumeric = target.numeric.includes(column)
    if (wasCategorical && nowNumeric)
      typeChanges.push(`${column}: было «категория», стало «число» (оставлена категорией по настройкам задачи)`)
    if (!wasCategorical && !nowNumeric)
      typeChanges.push(`${column}: было «число», стало «категория» (тип обновлён)`)
  }
  if (typeChanges.length) differences.push(`Типы столбцов: ${typeChanges.join('; ')}.`)
  const categorical = features.filter(
    (column) => original.categorical.includes(column) || !target.numeric.includes(column),
  )
  differences.push(
    `Признаки копии: ${features.length ? features.join(', ') : 'нет'}; категориальные: ${categorical.length ? categorical.join(', ') : 'нет'}.`,
  )
  if (!targetColumn || issues.length) return { modes: {}, issues, differences, features, categorical }
  const modes = cleanModes(task.modes, taskType)
  if (original.comparison) {
    const comparison = cleanComparison(modes.comparison ?? original.comparison, taskType)
    if (comparison) modes.comparison = comparison
    else modes.comparison = comparisonDefaults(taskType)
  }
  if (original.tuning) {
    const tuning = cleanTuning(modes.tuning ?? original.tuning, taskType)
    if (tuning) modes.tuning = tuning
    else modes.tuning = tuningDefaults(taskType)
  }
  const base = cloneTableConfig(original)
  base.dataset = target.id
  base.task = taskType
  base.target = targetColumn
  base.features = features
  base.categorical = categorical
  const active: FormMode = modeOf(original)
  let next = withMode(base, active, modes)
  next = normalizeTable(next, original)
  if (next.comparison) modes.comparison = next.comparison
  if (next.tuning) modes.tuning = next.tuning
  return { config: next, modes, issues, differences, features, categorical }
}

export function TaskCopyView({
  task,
  target,
  studio,
  upload,
}: {
  task: Task
  target: Dataset
  studio: Studio
  upload: () => void
}) {
  const original = task.config
  const originalDataset = studio.datasets.find((d) => d.id === original.dataset)
  const [name, setName] = useState(`${task.name} · ${target.name}`)
  const [targetColumn, setTargetColumn] = useState(() =>
    target.columns.includes(original.target) ? original.target : '',
  )
  const [taskType, setTaskType] = useState<TableConfig['task']>(original.task)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const mounted = useRef(true)
  const request = useRef(0)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      request.current += 1
    }
  }, [])
  const mapping = copyMapping(task, target, originalDataset, targetColumn, taskType)
  const targetUnavailable = target.available === false
  const backHref = '#practice/task/' + encodeURIComponent(task.id) + '?mode=' + modeOf(original)
  async function create() {
    if (saving) return
    if (targetUnavailable) {
      setError(
        `Таблица «${target.name}» недоступна: файл не найден. Создание копии на ней невозможно — выберите другую версию таблицы.`,
      )
      return
    }
    const messages = [...mapping.issues]
    if (!name.trim()) messages.unshift('Введите название копии задачи.')
    if (!mapping.config || messages.length) {
      setError(messages.join(' '))
      return
    }
    const token = ++request.current
    setSaving(true)
    setError('')
    try {
      const created = await createTask({
        name: name.trim(),
        config: mapping.config,
        modes: mapping.modes,
      })
      if (!mounted.current || token !== request.current) return
      rememberPracticeDataset(target.id)
      location.hash = taskHash(created.id, modeOf(created.config))
    } catch (e) {
      if (mounted.current && token === request.current) setError((e as Error).message)
    } finally {
      if (mounted.current && token === request.current) setSaving(false)
    }
  }
  return (
    <div className="practice-page pilot-copy-page">
      <PracticeHeader upload={upload} />
      <div className="headline">
        <div>
          <a className="link" href={backHref}>
            <ArrowLeft size={15} />
            К задаче
          </a>
          <h1>Копия задачи на другой таблице</h1>
          <p className="pilot-subtitle">
            {task.name} · {originalDataset?.name ?? original.dataset} → {target.name}
          </p>
        </div>
      </div>
      {targetUnavailable && (
        <div className="pilot-conflict pilot-dataset-warning" role="alert">
          <b>Таблица «{target.name}» недоступна: файл не найден</b>
          <small>
            Копировать задачу на недоступную таблицу нельзя. Настройки ниже показаны для проверки
            столбцов и расхождений; выберите другую доступную версию таблицы или вернитесь к задаче.
          </small>
          <div className="row pilot-new-warning-actions">
            <a className="secondary" href="#datasets">
              К датасетам
            </a>
          </div>
        </div>
      )}
      <section className="panel pilot-copy-diff" aria-label="Расхождения таблиц">
        <h2>Проверка столбцов и расхождения</h2>
        <p>
          Исходная задача останется без изменений. Будет создана новая задача с настройками для
          таблицы «{target.name}»; обучение не запускается.
        </p>
        <ul className="pilot-copy-differences">
          {mapping.differences.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
        {mapping.issues.length > 0 && (
          <div className="pilot-transfer-error" role="alert">
            {mapping.issues.map((line) => (
              <span key={line}>{line}</span>
            ))}
          </div>
        )}
      </section>
      <section className="panel pilot-copy-form" aria-label="Настройки копии">
        <label>
          Название копии
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            aria-invalid={!name.trim()}
            placeholder="Например, Отток клиентов · новая версия"
          />
        </label>
        <div className="pilot-copy-row">
          <label>
            Целевой столбец
            <select
              value={targetColumn}
              onChange={(e) => {
                setTargetColumn(e.target.value)
                setError('')
              }}
              aria-invalid={!targetColumn}
            >
              <option value="">— выберите столбец —</option>
              {target.columns.map((column) => (
                <option key={column} value={column}>
                  {column}
                  {column === original.target ? ' (исходная цель)' : ''}
                </option>
              ))}
            </select>
          </label>
          <label>
            Тип задачи
            <select
              value={taskType}
              onChange={(e) => setTaskType(e.target.value as TableConfig['task'])}
            >
              <option value="classification">Классификация</option>
              <option value="regression">Регрессия</option>
            </select>
          </label>
          <div className="pilot-copy-dataset">
            <small>Таблица</small>
            <b>{target.name}</b>
            <small>
              {target.rows} строк · {target.columns.length} столбцов
            </small>
          </div>
        </div>
        {error && (
          <div className="message error" role="alert">
            {error}
          </div>
        )}
        <div className="row pilot-copy-actions">
          <button
            className="primary"
            disabled={saving || targetUnavailable}
            title={
              targetUnavailable
                ? 'Таблица недоступна: файл не найден. Копирование на неё невозможно.'
                : undefined
            }
            onClick={create}
          >
            {saving ? 'Создаём копию…' : 'Создать копию задачи'}
          </button>
          <a className="secondary" href={backHref}>
            Отмена
          </a>
        </div>
      </section>
    </div>
  )
}
