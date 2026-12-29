import {
  useEffect, useId, useLayoutEffect, useRef, useState,
  type FormEvent, type KeyboardEvent as ReactKeyboardEvent, type ReactNode, type RefObject,
} from 'react'
import { createPortal } from 'react-dom'
import {
  AlertTriangle, BarChart3, CheckCircle2, Database, ExternalLink, Info, LoaderCircle,
  Pencil, Play, RefreshCw, RotateCcw, Settings2, Target, Trash2, X,
} from 'lucide-react'
import { algorithms, number, percent, tableName, type Model, type Studio } from './api'
import { classicRows, tableConfigRows } from './SavedRecord'
import './resultActions.css'

export type ResultActionsProps = { model: Model; studio: Studio }
type DialogKind = 'params' | 'compare' | 'rename' | 'delete'
type CompareMetric = { key: string; label: string; left: number; right: number }
type CompareResult = { compatible: boolean; reasons: string[]; metrics: CompareMetric[] }

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    const info = (await response.json().catch(() => null)) as { detail?: unknown } | null
    throw new Error(typeof info?.detail === 'string' ? info.detail : 'Не удалось выполнить действие. Попробуйте снова.')
  }
  return (await response.json()) as T
}

const shortId = (value: string, size = 10) => (value.length > size ? value.slice(0, size) + '…' : value)
const datasetLabel = (model: Model, studio: Studio) => {
  const id = model.config.dataset
  const found = studio.datasets.find((item) => item.id === id)
  if (!found || found.name.toLowerCase() === id.toLowerCase()) return found?.name ?? id
  if (found.name.toLowerCase().includes(id.slice(0, 8).toLowerCase())) return found.name
  return `${found.name} (${shortId(id, 8)})`
}
const modelTitle = (model: Model) => {
  const cfg = model.config
  return cfg.algorithm === 'table' ? tableName(cfg) : algorithms[cfg.algorithm]?.title ?? cfg.algorithm
}
const nameOf = (model: Model, studio: Studio) =>
  model.name?.trim() || `${datasetLabel(model, studio)} · ${modelTitle(model)}`
const dateOf = (raw: string) => {
  const date = new Date(raw)
  return Number.isNaN(date.getTime()) ? raw : date.toLocaleString('ru')
}
const recordLabel = (model: Model, studio: Studio) => {
  const custom = model.name?.trim()
  const data = datasetLabel(model, studio)
  const head = custom ? `${custom} · ${data}` : `${data} · ${modelTitle(model)}`
  return `${head} · ${dateOf(model.date)} · ID ${shortId(model.id)}`
}
const copyHref = (model: Model) => {
  const cfg = model.config
  const id = encodeURIComponent(model.id)
  return cfg.algorithm === 'table'
    ? `#practice/copy/${id}`
    : `#lab/${cfg.algorithm}?dataset=${encodeURIComponent(cfg.dataset)}&copy=${id}`
}
const formatMetric = (key: string, value: number) => {
  const k = key.toLowerCase()
  return k.includes('accuracy') ? percent(value) : k.includes('f1') ? value.toFixed(3).replace('.', ',') : number(value)
}
function reloadAfterDelete() {
  const path = window.location.hash.replace(/^#/, '').split('?')[0].replace(/\/+$/, '')
  if (path !== 'models') window.history.replaceState(null, '', '#models?view=saved')
  window.location.reload()
}

function DialogFrame({
  title, description, onClose, locked = false, wide = false, initialFocusRef, children, footer,
}: {
  title: string; description: string; onClose: () => void; locked?: boolean; wide?: boolean
  initialFocusRef?: RefObject<HTMLElement | null>; children: ReactNode; footer: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  const titleId = useId()
  const descId = useId()
  useEffect(() => {
    const dialog = ref.current!
    if (!dialog.open) dialog.showModal()
    const target =
      initialFocusRef?.current ??
      dialog.querySelector<HTMLElement>('[data-autofocus]') ??
      dialog.querySelector<HTMLElement>('button:not(:disabled), input:not(:disabled), select:not(:disabled), a[href]')
    target?.focus({ preventScroll: true })
    if (target instanceof HTMLInputElement && target.dataset.selectText) target.select()
    return () => { if (dialog.open) dialog.close() }
  }, [initialFocusRef])

  return createPortal(
    <dialog
      ref={ref}
      className={`result-actions-dialog${wide ? ' result-actions-dialog--wide' : ''}`}
      aria-labelledby={titleId}
      aria-describedby={descId}
      onCancel={(event) => { event.preventDefault(); if (!locked) onClose() }}
      onClick={(event) => { if (!locked && event.target === event.currentTarget) onClose() }}
    >
      <div className="result-actions-dialog__panel">
        <header className="result-actions-dialog__header">
          <div>
            <h2 id={titleId}>{title}</h2>
            <p id={descId}>{description}</p>
          </div>
          <button type="button" className="icon" aria-label="Закрыть" title="Закрыть" onClick={onClose} disabled={locked}>
            <X size={18} aria-hidden="true" />
          </button>
        </header>
        <div className="result-actions-dialog__body">{children}</div>
        <footer className="result-actions-dialog__footer">{footer}</footer>
      </div>
    </dialog>,
    document.body,
  )
}

function ParamsDialog({ model, studio, onClose }: { model: Model; studio: Studio; onClose: () => void }) {
  const cfg = model.config
  const rows = cfg.algorithm === 'table' ? tableConfigRows(cfg) : classicRows(cfg)
  const dataset = studio.datasets.find((item) => item.id === cfg.dataset)
  const reportHref =
    cfg.algorithm !== 'table' && model.has_report === true
      ? `#models/classic/${encodeURIComponent(model.id)}`
      : `#practice/saved/${encodeURIComponent(model.id)}`
  const linksId = useId()
  const paramsId = useId()
  return (
    <DialogFrame
      title="Параметры модели"
      description={recordLabel(model, studio)}
      onClose={onClose}
      footer={
        <>
          <button type="button" className="secondary" onClick={onClose}>Закрыть</button>
          <a className="primary" href={copyHref(model)} onClick={onClose}>
            <RotateCcw size={16} aria-hidden="true" />Повторить с изменениями
          </a>
        </>
      }
    >
      {model.available === false && (
        <p className="message result-actions-warn" role="note">
          <AlertTriangle size={16} aria-hidden="true" />
          <span><b>Файл модели недоступен.</b> Параметры и метрики сохранены, но отчёт, сравнение и прогноз могут быть недоступны.</span>
        </p>
      )}
      {model.has_report === false && (
        <p className="message" role="note">
          <Info size={16} aria-hidden="true" />
          <span><b>Полный отчёт не сохранялся.</b> Доступны сохранённые метрики и параметры запуска.</span>
        </p>
      )}
      <section aria-labelledby={linksId}>
        <h3 id={linksId}>Связи</h3>
        <dl className="result-actions-links">
          <div>
            <dt><Database size={15} aria-hidden="true" />Данные</dt>
            <dd>
              {dataset ? (
                <a href={`#datasets/${encodeURIComponent(cfg.dataset)}`}>
                  {dataset.name}<ExternalLink size={13} aria-hidden="true" />
                </a>
              ) : (
                <span className="result-actions-tag">набор не найден</span>
              )}
              <code title={cfg.dataset}>{cfg.dataset}</code>
              {dataset?.available === false && <span className="result-actions-tag">файл недоступен</span>}
            </dd>
          </div>
          <div>
            <dt><Target size={15} aria-hidden="true" />Задача</dt>
            <dd>
              {model.task_id ? (
                <a href={`#practice/task/${encodeURIComponent(model.task_id)}`}>
                  Открыть задачу<code title={model.task_id}>{shortId(model.task_id)}</code>
                  <ExternalLink size={13} aria-hidden="true" />
                </a>
              ) : (
                <small>не указана</small>
              )}
            </dd>
          </div>
          <div>
            <dt><Play size={15} aria-hidden="true" />Запуск</dt>
            <dd>
              <a href={reportHref}>
                Открыть запуск и отчёт<ExternalLink size={13} aria-hidden="true" />
              </a>
              {model.run_id && <span>ID запуска <code title={model.run_id}>{shortId(model.run_id)}</code></span>}
              {model.job_id && (
                <a href={`#practice/job/${encodeURIComponent(model.job_id)}`}>
                  Задание подбора<code title={model.job_id}>{shortId(model.job_id)}</code>
                  <ExternalLink size={13} aria-hidden="true" />
                </a>
              )}
            </dd>
          </div>
        </dl>
      </section>
      <section aria-labelledby={paramsId}>
        <h3 id={paramsId}>Параметры запуска</h3>
        <dl className="result-actions-params">
          {rows.map(([label, value]) => (
            <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
          ))}
        </dl>
      </section>
    </DialogFrame>
  )
}

function RenameDialog({ model, studio, onClose }: { model: Model; studio: Studio; onClose: () => void }) {
  const [name, setName] = useState(model.name ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)
  const fieldId = useId()
  const formId = useId()
  const hintId = useId()
  const next = name.trim()

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    if (!next) {
      setError('Введите название модели.')
      inputRef.current?.focus()
      return
    }
    setBusy(true)
    setError('')
    try {
      await apiRequest<Model>(`/api/models/${encodeURIComponent(model.id)}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: next }),
      })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось переименовать модель. Попробуйте снова.')
      setBusy(false)
      return
    }
    window.location.reload()
  }

  return (
    <DialogFrame
      title="Переименовать модель"
      description={recordLabel(model, studio)}
      onClose={onClose}
      locked={busy}
      initialFocusRef={inputRef}
      footer={
        <>
          <button type="button" className="secondary" onClick={onClose} disabled={busy}>Отмена</button>
          <button type="submit" form={formId} className="primary" disabled={busy || !next}>
            {busy && <LoaderCircle size={16} className="spin" aria-hidden="true" />}
            {busy ? 'Сохранение…' : 'Сохранить'}
          </button>
        </>
      }
    >
      <form id={formId} className="result-actions-form" onSubmit={submit} noValidate>
        {error && <p className="message error" role="alert">{error}</p>}
        <label htmlFor={fieldId}>
          Название модели
          <input
            ref={inputRef}
            id={fieldId}
            className="result-actions-input"
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder={nameOf(model, studio)}
            maxLength={200}
            autoComplete="off"
            spellCheck={false}
            disabled={busy}
            aria-invalid={!!error}
            aria-describedby={hintId}
            data-select-text="true"
          />
        </label>
        <small id={hintId}>Название отображается в журнале и в деталях модели.</small>
      </form>
    </DialogFrame>
  )
}

function DeleteDialog({ model, studio, onClose }: { model: Model; studio: Studio; onClose: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const name = nameOf(model, studio)
  const dataName = datasetLabel(model, studio)

  async function confirmDelete() {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await apiRequest<{ deleted: string }>(
        `/api/models/${encodeURIComponent(model.id)}?confirm=${encodeURIComponent(model.id)}`,
        { method: 'DELETE' },
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Не удалось удалить модель. Попробуйте снова.')
      setBusy(false)
      return
    }
    reloadAfterDelete()
  }

  return (
    <DialogFrame
      title="Удалить модель?"
      description={recordLabel(model, studio)}
      onClose={onClose}
      locked={busy}
      footer={
        <>
          <button type="button" className="secondary" onClick={onClose} disabled={busy} data-autofocus="true">Отмена</button>
          <button type="button" className="primary result-actions-danger" onClick={confirmDelete} disabled={busy}>
            {busy ? <LoaderCircle size={16} className="spin" aria-hidden="true" /> : <Trash2 size={16} aria-hidden="true" />}
            {busy ? 'Удаление…' : 'Удалить модель'}
          </button>
        </>
      }
    >
      {error && <p className="message error" role="alert">{error}</p>}
      <p className="result-actions-lead">Проверьте последствия. После удаления отменить его из интерфейса нельзя.</p>
      <ul className="result-actions-consequences">
        <li>Запись <b>«{name}»</b> исчезнет из журнала сохранённых моделей и перестанет открываться.</li>
        <li>
          <b>Файл модели <code>{model.id}.joblib</code> удаляется безвозвратно</b> — вместе с её собственным
          отчётом и возможностью прогнозировать. Открыть или применить эту модель больше не получится.
        </li>
        <li>
          Остальные модели, исходный набор данных <b>{dataName}</b>, задача и отдельное задание подбора
          с его отчётом сохраняются.
        </li>
        <li>Связанные копии моделей и их файлы не затрагиваются.</li>
      </ul>
    </DialogFrame>
  )
}

function CompareDialog({ model, studio, onClose }: { model: Model; studio: Studio; onClose: () => void }) {
  const others = studio.saved.filter((item) => item.id !== model.id)
  const [otherId, setOtherId] = useState(others[0]?.id ?? '')
  const [result, setResult] = useState<CompareResult>()
  const [loading, setLoading] = useState(others.length > 0)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const selectId = useId()
  const reasonsId = useId()
  const metricsId = useId()
  const other = others.find((item) => item.id === otherId)
  const currentName = nameOf(model, studio)

  useEffect(() => {
    if (!otherId) return
    const controller = new AbortController()
    setLoading(true)
    setError('')
    setResult(undefined)
    apiRequest<CompareResult>(
      `/api/models/${encodeURIComponent(model.id)}/compare/${encodeURIComponent(otherId)}`,
      { signal: controller.signal },
    )
      .then((data) => { if (!controller.signal.aborted) setResult(data) })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Не удалось сравнить модели. Попробуйте снова.')
        }
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [attempt, model.id, otherId])

  return (
    <DialogFrame
      title="Сравнить модели"
      description={recordLabel(model, studio)}
      onClose={onClose}
      wide
      footer={<button type="button" className="secondary" onClick={onClose}>Закрыть</button>}
    >
      {others.length ? (
        <label htmlFor={selectId} className="result-actions-select-field">
          С какой моделью сравнить
          <select
            id={selectId}
            className="result-actions-select"
            value={otherId}
            onChange={(event) => {
              setOtherId(event.target.value)
              setError('')
              setResult(undefined)
            }}
            data-autofocus="true"
          >
            {others.map((item) => (
              <option key={item.id} value={item.id}>
                {recordLabel(item, studio)}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <p className="message" role="note">
          <Info size={16} aria-hidden="true" />
          <span>В журнале нет других сохранённых моделей. Сохраните ещё одну модель, чтобы сравнить тестовые метрики.</span>
        </p>
      )}

      {loading && (
        <p className="result-actions-status" role="status">
          <LoaderCircle size={16} className="spin" aria-hidden="true" />Загружаем сравнение…
        </p>
      )}

      {error && !loading && (
        <p className="message error" role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            {error}{' '}
            <button type="button" className="link" onClick={() => { setError(''); setAttempt((v) => v + 1) }}>
              <RefreshCw size={14} aria-hidden="true" />Повторить
            </button>
          </span>
        </p>
      )}

      {result && !loading && (
        <div className="result-actions-compare" aria-live="polite">
          <div className={`message ${result.compatible ? 'result-actions-ok' : 'result-actions-warn'}`} role="status">
            {result.compatible ? <CheckCircle2 size={18} aria-hidden="true" /> : <AlertTriangle size={18} aria-hidden="true" />}
            <div>
              <b>{result.compatible ? 'Модели совместимы' : 'Сравнение недоступно'}</b>
              <p>
                {result.compatible
                  ? 'Задача, версия данных, цель, разбиение и метрика совпадают — тестовые метрики можно сравнивать.'
                  : 'Модели нельзя сравнивать по тестовым метрикам.'}
              </p>
            </div>
          </div>

          {!result.compatible && (
            <section className="result-actions-reasons" aria-labelledby={reasonsId}>
              <h3 id={reasonsId}>Причины отказа</h3>
              <ul>
                {result.reasons.map((reason, index) => <li key={`${index}:${reason}`}>{reason}</li>)}
              </ul>
            </section>
          )}

          {result.metrics.length > 0 && (
            <section aria-labelledby={metricsId}>
              <h3 id={metricsId}>Тестовые метрики</h3>
              <p className="result-actions-compare-names">
                <span>{currentName}</span><span aria-hidden="true">↔</span>
                <span>{other ? nameOf(other, studio) : '—'}</span>
              </p>
              <div className="result-actions-table-wrap">
                <table className="result-actions-table">
                  <caption className="result-actions-sr">
                    Сравнение тестовых метрик: {currentName} и {other ? nameOf(other, studio) : '—'}
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">Метрика</th>
                      <th scope="col">Эта модель</th>
                      <th scope="col">Другая модель</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.metrics.map((metric, index) => (
                      <tr key={`${metric.key}:${index}`}>
                        <th scope="row">{metric.label}</th>
                        <td>{formatMetric(metric.key, metric.left)}</td>
                        <td>{formatMetric(metric.key, metric.right)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      )}
    </DialogFrame>
  )
}

export default function ResultActions({ model, studio }: ResultActionsProps) {
  const [menuOpen, setMenuOpen] = useState(false)
  const [dialog, setDialog] = useState<DialogKind | null>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const pendingFocusRef = useRef<'first' | 'last'>('first')
  const menuId = useId()
  const modelName = nameOf(model, studio)

  const closeMenu = (restoreFocus = false) => {
    setMenuOpen(false)
    if (restoreFocus) triggerRef.current?.focus()
  }
  const openDialog = (kind: DialogKind) => {
    setMenuOpen(false)
    setDialog(kind)
  }
  const closeDialog = () => {
    setDialog(null)
    window.requestAnimationFrame(() => triggerRef.current?.focus())
  }
  const menuItems = () => Array.from(menuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? [])
  const focusMenu = (which: 'first' | 'last') => {
    const items = menuItems()
    ;(which === 'last' ? items.at(-1) : items[0])?.focus({ preventScroll: true })
  }

  function handleMenuKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    const items = menuItems()
    const active = document.activeElement as HTMLElement
    const index = items.indexOf(active)
    const focusAt = (next: number) => items[(next + items.length) % items.length]?.focus({ preventScroll: true })
    if (event.key === 'ArrowDown') { event.preventDefault(); focusAt(index + 1) }
    else if (event.key === 'ArrowUp') { event.preventDefault(); focusAt(index - 1) }
    else if (event.key === 'Home') { event.preventDefault(); focusAt(0) }
    else if (event.key === 'End') { event.preventDefault(); focusAt(items.length - 1) }
    else if (event.key === 'Escape') { event.preventDefault(); closeMenu(true) }
    else if (event.key === 'Tab') { setMenuOpen(false); triggerRef.current?.focus() }
    else if (event.key === ' ' && active?.tagName === 'A') { event.preventDefault(); active.click() }
  }

  useLayoutEffect(() => {
    if (!menuOpen) return
    const menu = menuRef.current
    const trigger = triggerRef.current
    if (!menu || !trigger) return
    if (!menu.matches(':popover-open')) menu.showPopover()
    const place = () => {
      const margin = 8
      const rect = trigger.getBoundingClientRect()
      const box = menu.getBoundingClientRect()
      let left = Math.max(margin, Math.min(rect.right - box.width, window.innerWidth - margin - box.width))
      let top = rect.bottom + 6
      if (top + box.height > window.innerHeight - margin) top = rect.top - 6 - box.height
      top = Math.max(margin, top)
      menu.style.left = `${Math.round(left)}px`
      menu.style.top = `${Math.round(top)}px`
      menu.style.visibility = 'visible'
    }
    place()
    focusMenu(pendingFocusRef.current)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [menuOpen])

  useEffect(() => {
    if (!menuOpen) return
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node
      if (menuRef.current?.contains(target) || triggerRef.current?.contains(target)) return
      setMenuOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown, true)
    return () => document.removeEventListener('pointerdown', onPointerDown, true)
  }, [menuOpen])

  const item = (kind: DialogKind, icon: ReactNode, label: string) => (
    <button type="button" role="menuitem" tabIndex={-1} className="result-actions__item" onClick={() => openDialog(kind)}>
      {icon}{label}
    </button>
  )

  return (
    <>
      <div className="result-actions">
        <button
          ref={triggerRef}
          type="button"
          className="result-actions__trigger"
          aria-label={`Действия с моделью «${modelName}»`}
          title="Действия"
          aria-haspopup="menu"
          aria-expanded={menuOpen}
          aria-controls={menuId}
          onClick={() => {
            pendingFocusRef.current = 'first'
            if (menuOpen) closeMenu()
            else setMenuOpen(true)
          }}
          onKeyDown={(event) => {
            if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
            event.preventDefault()
            const which = event.key === 'ArrowDown' ? 'first' : 'last'
            pendingFocusRef.current = which
            if (menuOpen) focusMenu(which)
            else setMenuOpen(true)
          }}
        >
          <span className="result-actions__dots" aria-hidden="true">…</span>
        </button>
      </div>

      {menuOpen &&
        createPortal(
          <div
            ref={menuRef}
            id={menuId}
            popover="manual"
            className="result-actions__menu"
            role="menu"
            aria-label={`Действия с моделью «${modelName}»`}
            onKeyDown={handleMenuKeyDown}
          >
            {item('params', <Settings2 size={16} aria-hidden="true" />, 'Параметры')}
            <a role="menuitem" tabIndex={-1} className="result-actions__item" href={copyHref(model)} onClick={() => setMenuOpen(false)}>
              <RotateCcw size={16} aria-hidden="true" />Повторить с изменениями
            </a>
            {item('rename', <Pencil size={16} aria-hidden="true" />, 'Переименовать')}
            {item('compare', <BarChart3 size={16} aria-hidden="true" />, 'Сравнить')}
            <div className="result-actions__separator" role="separator" />
            <button
              type="button"
              role="menuitem"
              tabIndex={-1}
              className="result-actions__item result-actions__item--danger"
              onClick={() => openDialog('delete')}
            >
              <Trash2 size={16} aria-hidden="true" />Удалить
            </button>
          </div>,
          document.body,
        )}

      {dialog === 'params' && <ParamsDialog model={model} studio={studio} onClose={closeDialog} />}
      {dialog === 'rename' && <RenameDialog model={model} studio={studio} onClose={closeDialog} />}
      {dialog === 'compare' && <CompareDialog model={model} studio={studio} onClose={closeDialog} />}
      {dialog === 'delete' && <DeleteDialog model={model} studio={studio} onClose={closeDialog} />}
    </>
  )
}
