import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Database, FlaskConical, Info, Upload, X } from 'lucide-react'
import { metrics, type Config, type Dataset, type Studio } from './api'
import {
  availableDraft,
  clearDrafts,
  clearRememberedDrafts,
  loadDraft,
  mirrorSessionDrafts,
  saveDraft,
  setActiveSlot,
  type DraftModes,
} from './practiceDraft'
import {
  clearPracticeTransfer,
  practiceTransferConfig,
  readPracticeTransfer,
  sourceLabHref,
  type PracticeTransfer,
} from './practiceTransfer'
import {
  rememberPracticeDataset,
  rememberPracticeSettings,
  setRememberPracticeSettings,
} from './practiceContext'
import './practice-pilot.css'

export function PracticeHeader({
  upload,
  historyDataset,
  taskId,
}: {
  upload: () => void
  historyDataset?: string
  taskId?: string
}) {
  const [remember, setRemember] = useState(rememberPracticeSettings)
  const historyHref = taskId
    ? '#models?source=job&task=' + encodeURIComponent(taskId)
    : '#models?source=job'
  const toggleRemember = (checked: boolean) => {
    setRemember(checked)
    setRememberPracticeSettings(checked)
    if (checked) mirrorSessionDrafts()
    else clearRememberedDrafts()
  }
  return (
    <div className="headline pilot-headline">
      <div className="pilot-title">
        <h1>Практикум</h1>
        <p className="pilot-subtitle">Модели на табличных данных</p>
      </div>
      <div className="row pilot-header-actions">
        <a href="#practice/tasks" className="secondary">
          Мои задачи
        </a>
        <a href="#practice/new" className="secondary">
          Новая задача
        </a>
        <a
          href={historyHref}
          className="secondary"
          onClick={historyDataset ? () => rememberPracticeDataset(historyDataset) : undefined}
        >
          История подбора
        </a>
        <button className="secondary" onClick={upload}>
          <Upload />
          Загрузить данные
        </button>
        <label
          className="pilot-remember"
          title="Сохранять рабочие настройки форм локально между сеансами. Без этой опции черновик живёт только в текущей вкладке, включая F5."
        >
          <input
            type="checkbox"
            checked={remember}
            onChange={(e) => toggleRemember(e.target.checked)}
          />
          Запоминать рабочие настройки
        </label>
      </div>
    </div>
  )
}

function transferMode(source: Config) {
  if (source.algorithm === 'tree') return 'Дерево решений · классификация'
  if (source.algorithm === 'knn') return 'k-NN → табличная классификация'
  if (source.algorithm === 'gd') return 'Градиентный спуск → регрессия'
  return 'Линейная регрессия'
}

function TransferDetails({ source, ds, applied }: { source: Config; ds: Dataset; applied?: boolean }) {
  const mapping = practiceTransferConfig(source, ds)
  if (!mapping.ok)
    return (
      <div className="pilot-transfer-error" role="alert">
        {mapping.error}
      </div>
    )
  return (
    <>
      <div className="pilot-transfer-summary">
        <p>
          <b>{applied ? 'Перенесено из лаборатории:' : 'Будет перенесено:'}</b> {mapping.summary[0]}
        </p>
        <ul>
          {mapping.summary.slice(1).map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </div>
      <div className="pilot-transfer-diff">
        <b>Отличия от лаборатории</b>
        <ul>
          {mapping.differences.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </div>
    </>
  )
}

function TransferBrief({ source, ds }: { source: Config; ds: Dataset }) {
  const cells: [string, string][] = [
    ['Датасет', ds.name],
    [
      'Задача',
      source.algorithm === 'tree'
        ? 'дерево решений · классификация'
        : source.algorithm === 'knn'
          ? 'k-NN · классификация'
          : source.algorithm === 'gd'
            ? 'градиентный спуск · регрессия'
            : 'линейная регрессия',
    ],
    ['Цель', source.target],
  ]
  if (source.algorithm === 'knn') {
    cells.push(['Признаки', `${source.x}, ${source.y}`])
    cells.push(['k', String(source.k)])
    cells.push(['Метрика расстояния', metrics[source.metric] ?? source.metric])
    cells.push(['Стандартизация', source.scale ? 'да' : 'нет'])
  } else if (source.algorithm === 'linear') {
    cells.push(['Признак', source.x])
  } else if (source.algorithm === 'gd') {
    cells.push(['Признак', source.x])
    cells.push(['Скорость обучения α', String(source.rate)])
    cells.push(['Число шагов', String(source.steps)])
  } else {
    cells.push(['Признаки', `${source.x}, ${source.y}`])
    cells.push(['Глубина', String(source.depth)])
  }
  cells.push(['Доля теста', `${source.test}%`])
  return (
    <dl className="pilot-transfer-brief">
      {cells.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function PendingTransfer({
  studio,
  transfer,
  onCancel,
}: {
  studio: Studio
  transfer: PracticeTransfer
  onCancel: () => void
}) {
  const { source } = transfer
  const ds = studio.datasets.find((item) => item.id === source.dataset)
  const backLabel = source.algorithm === 'tree' ? 'К дереву' : 'К методу'
  if (!ds)
    return (
      <section className="panel pilot-transfer" role="region" aria-label="Перенос из лаборатории">
        <div className="pilot-transfer-head">
          <FlaskConical size={18} />
          <h2>Перенос из лаборатории</h2>
        </div>
        <div className="pilot-transfer-error" role="alert">
          Датасет «{source.dataset}» из переноса не найден в библиотеке.
        </div>
        <div className="row pilot-transfer-actions">
          <button className="secondary" onClick={onCancel}>
            Отменить перенос
          </button>
          <a className="secondary" href={sourceLabHref(source)}>
            {backLabel}
          </a>
        </div>
      </section>
    )
  const mapping = practiceTransferConfig(source, ds)
  const mainDraft = loadDraft(ds, 'main')
  const treeDraft = loadDraft(ds, 'tree')
  const blocked = ds.available === false
  const apply = (slot: 'main' | 'tree') => {
    if (!mapping.ok || blocked) return
    const modes: DraftModes = {}
    saveDraft(mapping.config, slot, modes, source)
    clearPracticeTransfer()
    rememberPracticeDataset(ds.id)
    location.hash = 'practice/' + encodeURIComponent(ds.id)
  }
  const hasTreeReplace = Boolean(mainDraft && treeDraft)
  const isTree = source.algorithm === 'tree'
  return (
    <section className="panel pilot-transfer pilot-transfer-pending" role="region" aria-label="Перенос из лаборатории">
      <div className="pilot-transfer-head">
        <FlaskConical size={18} />
        <h2>Перенос из лаборатории · {transferMode(source)}</h2>
      </div>
      {mapping.ok ? (
        <TransferBrief source={source} ds={ds} />
      ) : (
        <div className="pilot-transfer-error" role="alert">
          {mapping.error}
        </div>
      )}
      {mapping.ok && (
        <details className="pilot-transfer-more">
          <summary>Детали и отличия</summary>
          <TransferDetails source={source} ds={ds} />
        </details>
      )}
      {blocked && (
        <div className="pilot-transfer-error" role="alert">
          Таблица «{ds.name}» недоступна: файл не найден. Перенести настройки на неё нельзя. Выберите
          доступную версию таблицы в разделе «Датасеты» и повторите перенос.
        </div>
      )}
      {mapping.ok && !blocked && mainDraft && (
        <div className="pilot-transfer-conflict">
          <Info size={17} />
          <p>
            {hasTreeReplace
              ? `У датасета уже есть основной черновик и отдельный черновик дерева. Чтобы не потерять правки, выберите, какой из них заменить переносом.`
              : isTree
                ? `У датасета «${ds.name}» уже есть черновик. Откройте перенос отдельным черновиком для дерева или явно замените основной черновик.`
                : `У датасета «${ds.name}» уже есть черновик. Откройте перенос отдельным черновиком или явно замените основной черновик.`}
          </p>
        </div>
      )}
      {mapping.ok && !blocked && !mainDraft && treeDraft && (
        <p className="pilot-transfer-note">Отдельный черновик дерева сохранится без изменений.</p>
      )}
      <div className="row pilot-transfer-actions">
        {mapping.ok &&
          !blocked &&
          (mainDraft ? (
            <>
              {!treeDraft && (
                <button className="primary" onClick={() => apply('tree')}>
                  Открыть отдельным черновиком
                </button>
              )}
              {hasTreeReplace && (
                <button className="primary" onClick={() => apply('tree')}>
                  Заменить черновик дерева
                </button>
              )}
              <button className="secondary pilot-danger" onClick={() => apply('main')}>
                Заменить основной черновик
              </button>
            </>
          ) : (
            <button className="primary" onClick={() => apply('main')}>
              Перенести в практикум
            </button>
          ))}
        {blocked && (
          <a className="secondary" href="#datasets">
            К датасетам
          </a>
        )}
        <button className="secondary" onClick={onCancel}>
          Отменить перенос
        </button>
        <a className="secondary" href={sourceLabHref(source)}>
          {backLabel}
        </a>
      </div>
    </section>
  )
}

export function TransferNotice({
  studio,
  dataset,
  source,
  onClose,
}: {
  studio: Studio
  dataset: string
  source: Config
  onClose: () => void
}) {
  const [open, setOpen] = useState(false)
  const ds = studio.datasets.find((item) => item.id === dataset)
  if (!ds) return null
  const mapping = practiceTransferConfig(source, ds)
  const count = mapping.ok
    ? mapping.config.features.length
    : source.algorithm === 'knn'
      ? 2
      : 1
  const word = count === 1 ? 'признак' : count >= 2 && count <= 4 ? 'признака' : 'признаков'
  const backLabel = source.algorithm === 'tree' ? 'К дереву' : 'К методу'
  const summary =
    source.algorithm === 'tree'
      ? `Из лаборатории: ${ds.name} · дерево глубины ${source.depth} · ${count} ${word}`
      : source.algorithm === 'knn'
        ? `Из лаборатории: ${ds.name} · k-NN · ${count} ${word}`
        : source.algorithm === 'gd'
          ? `Из лаборатории: ${ds.name} · градиентный спуск · ${count} ${word}`
          : `Из лаборатории: ${ds.name} · линейная регрессия · ${count} ${word}`
  return (
    <section className="pilot-transfer-strip" role="status" aria-label="Перенос из лаборатории">
      <div className="pilot-transfer-strip-row">
        <span className="pilot-transfer-strip-text">{summary}</span>
        <div className="pilot-transfer-strip-actions">
          <button className="link" aria-expanded={open} onClick={() => setOpen((value) => !value)}>
            Что перенесено
          </button>
          <a className="link" href={sourceLabHref(source)}>
            <ArrowLeft size={14} />
            {backLabel}
          </a>
          <button
            className="icon"
            aria-label="Скрыть сообщение о переносе"
            title="Скрыть"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>
      </div>
      {open && (
        <div className="pilot-transfer-strip-details">
          <TransferDetails source={source} ds={ds} applied />
        </div>
      )}
    </section>
  )
}

function modeLabel(cfg: { tuning?: unknown; comparison?: unknown }) {
  return cfg.tuning ? 'Подбор' : cfg.comparison ? 'Сравнение моделей' : 'Одна модель'
}

function DatasetChoices({
  title,
  items,
  choose,
}: {
  title: string
  items: Dataset[]
  choose: (ds: Dataset) => void
}) {
  if (!items.length) return null
  return (
    <section className="pilot-new-group">
      <h2>{title}</h2>
      <div className="pilot-dataset-grid">
        {items.map((ds) => {
          const draft = availableDraft(ds)
          return (
            <button key={ds.id} className="panel pilot-dataset" onClick={() => choose(ds)}>
              <span className="pilot-dataset-icon">
                <Database size={18} />
              </span>
              <span className="pilot-dataset-text">
                <b>{ds.name}</b>
                <small>
                  {ds.rows} строк · {ds.columns.length} столбцов
                </small>
              </span>
              {ds.available === false && <span className="badge">Файл недоступен</span>}
              {draft && (
                <span className="badge">
                  Черновик · {modeLabel(draft.draft.config)}
                </span>
              )}
            </button>
          )
        })}
      </div>
    </section>
  )
}

export function NewPractice({
  studio,
  upload,
  fromTree,
  fromClassic,
}: {
  studio: Studio
  upload: () => void
  fromTree?: boolean
  fromClassic?: boolean
}) {
  const [transfer, setTransfer] = useState<PracticeTransfer | undefined>(() =>
    fromTree || fromClassic ? readPracticeTransfer() : undefined,
  )
  const [selected, setSelected] = useState<{ ds: Dataset; slot: 'main' | 'tree' } | undefined>()
  const continueRef = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!fromTree && !fromClassic) clearPracticeTransfer()
  }, [fromTree, fromClassic])
  useEffect(() => {
    if (!selected) return
    continueRef.current?.scrollIntoView({ block: 'center' })
    continueRef.current?.focus({ preventScroll: true })
  }, [selected])
  const cancelTransfer = () => {
    clearPracticeTransfer()
    setTransfer(undefined)
    if (location.hash.slice(1) !== 'practice/new') location.hash = 'practice/new'
  }
  if (transfer)
    return (
      <div className="practice-page pilot-new-page">
        <PracticeHeader upload={upload} />
        <PendingTransfer studio={studio} transfer={transfer} onCancel={cancelTransfer} />
      </div>
    )
  const own = studio.datasets.filter((ds) => /^[0-9a-f]{32}\./.test(ds.id))
  const examples = studio.datasets.filter((ds) => !/^[0-9a-f]{32}\./.test(ds.id))
  const startFresh = (ds: Dataset) => {
    clearDrafts(ds.id)
    rememberPracticeDataset(ds.id)
    setSelected(undefined)
    location.hash = 'practice/' + encodeURIComponent(ds.id)
  }
  const continueDraft = (ds: Dataset, slot: 'main' | 'tree') => {
    const loaded = loadDraft(ds, slot)
    const mode = loaded?.config.tuning ? 'tune' : loaded?.config.comparison ? 'compare' : 'plain'
    setActiveSlot(ds.id, slot)
    rememberPracticeDataset(ds.id)
    setSelected(undefined)
    location.hash =
      (mode === 'compare' ? 'practice/compare/' : mode === 'tune' ? 'practice/tune/' : 'practice/') +
      encodeURIComponent(ds.id)
  }
  const choose = (ds: Dataset) => {
    const draft = availableDraft(ds)
    if (draft) {
      setSelected({ ds, slot: draft.slot })
      return
    }
    startFresh(ds)
  }
  return (
    <div className="practice-page pilot-new-page">
      <PracticeHeader upload={upload} />
      {selected && (() => {
        const hasMain = Boolean(loadDraft(selected.ds, 'main'))
        const hasTree = Boolean(loadDraft(selected.ds, 'tree'))
        const both = hasMain && hasTree
        return (
          <section className="panel pilot-new-warning" role="alert">
            <h2>
              {both
                ? `У датасета «${selected.ds.name}» уже есть два черновика`
                : `У датасета «${selected.ds.name}» уже есть черновик`}
            </h2>
            <p>
              {both
                ? 'Сохранены основной черновик и отдельный черновик дерева из лаборатории. Новый старт сбросит оба.'
                : 'Новый старт заменит сохранённые настройки этого датасета. Продолжите черновик или начните заново.'}
            </p>
            <div className="row pilot-new-warning-actions">
              <button
                ref={continueRef}
                className="primary"
                onClick={() => continueDraft(selected.ds, selected.slot)}
              >
                Продолжить черновик
              </button>
              <button className="secondary pilot-danger" onClick={() => startFresh(selected.ds)}>
                {both ? 'Сбросить оба и начать заново' : 'Начать заново'}
              </button>
              <button className="link" onClick={() => setSelected(undefined)}>
                Отмена
              </button>
            </div>
          </section>
        )
      })()}
      <p className="pilot-new-intro">
        Выберите таблицу из примеров или своих данных. Настройки откроются в форме, обучение
        запускается только по кнопке.
      </p>
      <DatasetChoices title="Примеры" items={examples} choose={choose} />
      <DatasetChoices title="Мои данные" items={own} choose={choose} />
      {!own.length && (
        <button className="secondary pilot-upload-more" onClick={upload}>
          <Upload />
          Загрузить свою таблицу
        </button>
      )}
      {!studio.datasets.length && (
        <div className="panel empty">
          <Database size={30} />
          Загрузите таблицу, чтобы начать работу.
          <button className="primary" onClick={upload}>
            <Upload />
            Загрузить данные
          </button>
        </div>
      )}
    </div>
  )
}
