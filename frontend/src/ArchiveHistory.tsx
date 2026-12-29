import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  AlertTriangle, Archive, ChevronLeft, Download, Link2, MessageCircle, Pencil, Play, Plus,
  RefreshCw, Search, Star, Trash2, X,
} from 'lucide-react'
import { AISettingsButton } from './AISettings'
import { AssistantMarkdown } from './AssistantMarkdown'
import type { DraftContextItem } from './aiContext'
import {
  archiveExportUrl, clearArchive, deleteArchiveChat, favoriteArchiveTurn, getArchiveChat,
  getArchiveState, listArchive, renameArchiveChat, subscribeArchive,
  type ArchiveDetail, type ArchiveState, type ArchiveSummary, type ArchiveTurn,
} from './aiArchive'
import './aiArchive.css'

export type ArchiveHistoryProps = {
  children: ReactNode
  lecture: number
  profiles: { id: string; identity: string; mode: 'local' | 'cloud' }[]
  busy: boolean
  onContinue: (chat: ArchiveDetail, attachments: DraftContextItem[]) => void
  onNew: () => void
  activeId?: string
}

type ProfileRef = ArchiveHistoryProps['profiles'][number]
type Tab = 'session' | 'archive'
type SnapEntry = { key: string; item: DraftContextItem; turn: number }

function lectureName(lecture: number) {
  return `L${String(lecture + 1).padStart(2, '0')}`
}
const MAX_TITLE = 120
const LECTURE_OPTIONS = Array.from({ length: 15 }, (_, value) => ({
  value,
  label: lectureName(value),
}))
const KIND_LABEL: Record<string, string> = {
  selection: 'Выделение',
  fragment: 'Фрагмент',
  glossary: 'Определение',
}
const kindLabel = (kind: string) => KIND_LABEL[kind] ?? 'Вложение'
const errText = (error: unknown) => (error instanceof Error && error.message) || 'Не удалось выполнить действие с архивом.'
const modeName = (mode: 'local' | 'cloud') => (mode === 'cloud' ? 'Облако' : 'Локально')

function plural(count: number, one: string, few: string, many: string) {
  const mod10 = count % 10
  const mod100 = count % 100
  if (mod10 === 1 && mod100 !== 11) return one
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few
  return many
}
const turnsWord = (count: number) => plural(count, 'ответ', 'ответа', 'ответов')

const dateFormat = new Intl.DateTimeFormat('ru-RU', {
  day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
})
function formatDate(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : dateFormat.format(date)
}

function placeHref(lecture: number, place: NonNullable<ArchiveTurn['place']>) {
  const target = place.cell == null
    ? ''
    : `/cell-${place.cell}${place.line != null && place.line >= 1 ? `-line-${place.line}` : ''}`
  return `#course/${lecture}/${place.chapter}${target}`
}

function placeLabel(place: NonNullable<ArchiveTurn['place']>) {
  const parts = [`раздел ${place.chapter + 1}`]
  if (place.cell != null) parts.push(`ячейка ${place.cell}`)
  if (place.cell != null && place.line != null && place.line >= 1) parts.push(`строка ${place.line}`)
  return parts.join(' · ')
}

// The assistant lives inside a mobile <dialog> in narrow mode; a course link
// should reveal the lecture instead of staying covered by the dialog.
function closeHostDialog(event: { currentTarget: HTMLElement }) {
  const dialog = event.currentTarget.closest('dialog')
  if (dialog?.open) dialog.close()
}

function checkContinue(chat: ArchiveSummary, lecture: number, profiles: ProfileRef[], busy: boolean) {
  const reasons: string[] = []
  const lectureMismatch = chat.lecture !== lecture
  if (lectureMismatch) {
    reasons.push(`Диалог сохранён в лекции ${lectureName(chat.lecture)}. Продолжить его можно только в этой лекции — перейдите туда или начните новый диалог.`)
  }
  if (busy) reasons.push('Сейчас идёт ответ или отправка. Дождитесь завершения, чтобы продолжить архивный диалог, или начните новый диалог.')
  const profile = profiles.find((item) => item.id === chat.profile_id)
  if (!profile) {
    reasons.push(`Профиль «${chat.profile_name}» не найден среди доступных. Продолжение возможно только с тем же профилем — начните новый диалог.`)
  } else if (profile.identity !== chat.identity) {
    reasons.push(`Настройки профиля «${chat.profile_name}» изменились (модель, адрес или параметры). Точного совпадения с архивным диалогом нет — начните новый диалог.`)
  } else if (profile.mode !== chat.mode) {
    reasons.push(`Профиль «${chat.profile_name}» сейчас работает в режиме «${modeName(profile.mode)}», а диалог сохранён для режима «${modeName(chat.mode)}». Начните новый диалог.`)
  }
  return { ok: reasons.length === 0, reasons, lectureMismatch }
}

export function ArchiveHistory({ children, lecture, profiles, busy, onContinue, onNew, activeId }: ArchiveHistoryProps) {
  const [tab, setTab] = useState<Tab>('session')
  const [q, setQ] = useState('')
  const [query, setQuery] = useState('')
  const [lectureFilter, setLectureFilter] = useState<number | null>(null)
  const [favOnly, setFavOnly] = useState(false)
  const [reload, setReload] = useState(0)
  const [items, setItems] = useState<ArchiveSummary[] | null>(null)
  const [listLoading, setListLoading] = useState(false)
  const [listError, setListError] = useState('')
  const [archiveState, setArchiveState] = useState<ArchiveState | null>(null)
  const [stateError, setStateError] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<ArchiveDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [notice, setNotice] = useState('')

  const alive = useRef(true)
  const selfAction = useRef(0)
  const listSeq = useRef(0)
  const stateSeq = useRef(0)
  const detailSeq = useRef(0)
  const tabRef = useRef(tab); tabRef.current = tab
  const selectedRef = useRef(selectedId); selectedRef.current = selectedId

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => setQuery(q.trim()), 220)
    return () => window.clearTimeout(timer)
  }, [q])

  const runAction = useCallback(async <T,>(action: () => Promise<T>): Promise<T> => {
    selfAction.current += 1
    try {
      return await action()
    } finally {
      selfAction.current -= 1
    }
  }, [])

  const closeDetail = useCallback(() => {
    detailSeq.current += 1
    selectedRef.current = null
    setSelectedId(null)
    setDetail(null)
    setDetailLoading(false)
    setDetailError('')
  }, [])

  const loadDetail = useCallback(async (id: string, silent: boolean) => {
    const seq = ++detailSeq.current
    if (!silent) {
      setDetail(null)
      setDetailLoading(true)
      setDetailError('')
    }
    try {
      const data = await getArchiveChat(id)
      if (!alive.current || seq !== detailSeq.current || selectedRef.current !== id) return
      setDetail(data)
      setDetailError('')
      setDetailLoading(false)
    } catch (error) {
      if (!alive.current || seq !== detailSeq.current || selectedRef.current !== id) return
      let exists: boolean | null = null
      try {
        const all = await listArchive()
        if (!alive.current || seq !== detailSeq.current || selectedRef.current !== id) return
        exists = all.some((chat) => chat.id === id)
      } catch {
        // Existence check is best-effort: a network failure keeps the current view.
      }
      if (!alive.current || seq !== detailSeq.current || selectedRef.current !== id) return
      setDetailLoading(false)
      if (exists === false) {
        closeDetail()
        setItems((prev) => (prev ? prev.filter((chat) => chat.id !== id) : prev))
        setNotice(silent ? 'Диалог удалён в другой вкладке.' : 'Диалог не найден — возможно, он уже удалён.')
        return
      }
      setDetailError(errText(error))
    }
  }, [closeDetail])

  // Archive changes from another tab (or the settings dialog) refresh the list
  // and silently re-read the open chat; a deleted chat closes with a notice.
  useEffect(() => {
    return subscribeArchive(() => {
      if (selfAction.current > 0 || !alive.current) return
      if (tabRef.current !== 'archive') return
      setReload((value) => value + 1)
      const id = selectedRef.current
      if (id) void loadDetail(id, true)
    })
  }, [loadDetail])

  useEffect(() => {
    if (tab !== 'archive') return
    const seq = ++listSeq.current
    const stateToken = ++stateSeq.current
    setListLoading(true)
    setListError('')
    listArchive({ q: query || undefined, lecture: lectureFilter ?? undefined, favorite: favOnly || undefined })
      .then((data) => {
        if (!alive.current || seq !== listSeq.current) return
        setItems(data)
      })
      .catch((error) => {
        if (!alive.current || seq !== listSeq.current) return
        setListError(errText(error))
      })
      .finally(() => {
        if (alive.current && seq === listSeq.current) setListLoading(false)
      })
    getArchiveState()
      .then((next) => {
        if (!alive.current || stateToken !== stateSeq.current) return
        setArchiveState(next)
        setStateError('')
      })
      .catch((error) => {
        if (!alive.current || stateToken !== stateSeq.current) return
        setStateError(errText(error))
      })
  }, [tab, query, lectureFilter, favOnly, reload])

  function resetFilters() {
    setQ('')
    setQuery('')
    setLectureFilter(null)
    setFavOnly(false)
  }

  function openChat(id: string) {
    if (selectedRef.current === id) return
    selectedRef.current = id
    setSelectedId(id)
    setNotice('')
    void loadDetail(id, false)
  }

  function switchTab(next: Tab) {
    if (next === tab) return
    setTab(next)
    setNotice('')
    if (next === 'archive' && selectedRef.current) void loadDetail(selectedRef.current, true)
  }

  function applyUpdate(updated: ArchiveDetail, favoriteTurnId: string | null) {
    setDetail((prev) => {
      if (!prev || prev.id !== updated.id) return prev
      if (!favoriteTurnId) return { ...prev, title: updated.title, updated_at: updated.updated_at }
      const fresh = updated.turns.find((turn) => turn.id === favoriteTurnId)
      return {
        ...prev,
        favorite_count: updated.favorite_count,
        updated_at: updated.updated_at,
        turns: prev.turns.map((turn) => (
          turn.id === favoriteTurnId ? { ...turn, favorite: fresh ? fresh.favorite : turn.favorite } : turn
        )),
      }
    })
    setItems((prev) => (prev ? prev.map((item) => (
      item.id === updated.id
        ? { ...item, title: updated.title, favorite_count: updated.favorite_count, updated_at: updated.updated_at }
        : item
    )) : prev))
  }

  async function renameChat(id: string, title: string) {
    try {
      const updated = await runAction(() => renameArchiveChat(id, title))
      if (alive.current) applyUpdate(updated, null)
      return updated
    } catch (error) {
      if (alive.current && /не найден|404/i.test(errText(error))) void loadDetail(id, true)
      throw error
    } finally {
      if (alive.current) setReload((value) => value + 1)
    }
  }

  async function favoriteTurn(id: string, turnId: string, favorite: boolean) {
    try {
      const updated = await runAction(() => favoriteArchiveTurn(id, turnId, favorite))
      if (alive.current) applyUpdate(updated, turnId)
      return updated
    } catch (error) {
      if (alive.current && /не найден|404/i.test(errText(error))) void loadDetail(id, true)
      throw error
    } finally {
      if (alive.current) setReload((value) => value + 1)
    }
  }

  async function deleteChat(id: string) {
    try {
      await runAction(() => deleteArchiveChat(id))
      if (!alive.current) return
      if (selectedRef.current === id) {
        closeDetail()
        setItems((prev) => (prev ? prev.filter((item) => item.id !== id) : prev))
        setNotice('Диалог удалён из архива.')
      }
    } catch (error) {
      if (alive.current && selectedRef.current === id) void loadDetail(id, true)
      throw error
    } finally {
      if (alive.current) setReload((value) => value + 1)
    }
  }

  async function clearAllArchive() {
    try {
      await runAction(() => clearArchive())
      if (!alive.current) return
      closeDetail()
      setItems([])
      resetFilters()
      setNotice('Архив очищен. Текущий диалог, настройки и статистика не затронуты.')
    } finally {
      if (alive.current) setReload((value) => value + 1)
    }
  }

  return (
    <div className="ai-arch">
      <div className="ai-arch-tabs" role="tablist" aria-label="История и архив">
        <button
          type="button" role="tab" id="ai-arch-tab-session" aria-selected={tab === 'session'}
          aria-controls="ai-arch-panel-session" onClick={() => switchTab('session')}
        >
          <MessageCircle size={15} aria-hidden />Этот сеанс
        </button>
        <button
          type="button" role="tab" id="ai-arch-tab-archive" aria-selected={tab === 'archive'}
          aria-controls="ai-arch-panel-archive" onClick={() => switchTab('archive')}
        >
          <Archive size={15} aria-hidden />Архив
        </button>
      </div>
      <div
        className="ai-arch-panel ai-arch-session" id="ai-arch-panel-session" role="tabpanel"
        aria-labelledby="ai-arch-tab-session" hidden={tab !== 'session'}
      >
        {children}
      </div>
      <div
        className="ai-arch-panel" id="ai-arch-panel-archive" role="tabpanel"
        aria-labelledby="ai-arch-tab-archive" hidden={tab !== 'archive'}
      >
        {tab === 'archive' && (
          <>
            {notice && (
              <div className="ai-arch-notice" role="status">
                <span>{notice}</span>
                <button type="button" className="ai-arch-icon-btn" aria-label="Скрыть сообщение" onClick={() => setNotice('')}>
                  <X size={14} aria-hidden />
                </button>
              </div>
            )}
            {selectedId ? (
              detail ? (
                <ArchiveDetailView
                  key={selectedId}
                  chat={detail}
                  lecture={lecture}
                  profiles={profiles}
                  busy={busy}
                  activeId={activeId}
                  onContinue={onContinue}
                  onNew={onNew}
                  onBack={closeDetail}
                  warning={detailError}
                  onRetry={() => void loadDetail(detail.id, true)}
                  onRename={renameChat}
                  onFavorite={favoriteTurn}
                  onDelete={deleteChat}
                />
              ) : (
                <DetailPlaceholder
                  loading={detailLoading}
                  error={detailError}
                  onBack={closeDetail}
                  onRetry={() => { if (selectedId) void loadDetail(selectedId, false) }}
                />
              )
            ) : (
              <ArchiveListView
                items={items}
                loading={listLoading}
                error={listError}
                state={archiveState}
                stateError={stateError}
                q={q}
                query={query}
                lectureFilter={lectureFilter}
                favOnly={favOnly}
                activeId={activeId}
                onQ={setQ}
                onClearQuery={() => { setQ(''); setQuery('') }}
                onLecture={setLectureFilter}
                onFavOnly={setFavOnly}
                onOpen={openChat}
                onRetry={() => setReload((value) => value + 1)}
                onResetFilters={resetFilters}
                onClearAll={clearAllArchive}
              />
            )}
          </>
        )}
      </div>
    </div>
  )
}

function DetailPlaceholder({ loading, error, onBack, onRetry }: {
  loading: boolean
  error: string
  onBack: () => void
  onRetry: () => void
}) {
  return (
    <div className="ai-arch-body">
      <button type="button" className="ai-arch-back" onClick={onBack}>
        <ChevronLeft size={15} aria-hidden />К списку
      </button>
      {loading && <p className="ai-arch-muted" role="status">Открываю диалог…</p>}
      {error && (
        <div className="ai-arch-errorbox" role="alert">
          <strong>Не удалось открыть диалог</strong>
          <p>{error}</p>
          <div className="ai-arch-row">
            <button type="button" className="ai-arch-btn" onClick={onRetry}>
              <RefreshCw size={14} aria-hidden />Повторить
            </button>
            <button type="button" className="ai-arch-btn ai-arch-small" onClick={onBack}>К списку архива</button>
          </div>
        </div>
      )}
    </div>
  )
}

function ArchiveListView({
  items, loading, error, state, stateError, q, query, lectureFilter, favOnly, activeId,
  onQ, onClearQuery, onLecture, onFavOnly, onOpen, onRetry, onResetFilters, onClearAll,
}: {
  items: ArchiveSummary[] | null
  loading: boolean
  error: string
  state: ArchiveState | null
  stateError: string
  q: string
  query: string
  lectureFilter: number | null
  favOnly: boolean
  activeId?: string
  onQ: (value: string) => void
  onClearQuery: () => void
  onLecture: (value: number | null) => void
  onFavOnly: (value: boolean) => void
  onOpen: (id: string) => void
  onRetry: () => void
  onResetFilters: () => void
  onClearAll: () => Promise<void>
}) {
  const [confirmClear, setConfirmClear] = useState(false)
  const [clearBusy, setClearBusy] = useState(false)
  const [clearError, setClearError] = useState('')
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])
  // A cleared archive or an empty filtered result hides the clear confirmation.
  useEffect(() => {
    if (items && items.length > 0) return
    setConfirmClear(false)
    setClearError('')
  }, [items])
  const hasFilters = q.trim() !== '' || query !== '' || lectureFilter !== null || favOnly

  async function confirmClearAll() {
    if (clearBusy) return
    setClearBusy(true)
    setClearError('')
    try {
      await onClearAll()
      if (alive.current) setConfirmClear(false)
    } catch (failure) {
      if (alive.current) setClearError(errText(failure))
    } finally {
      if (alive.current) setClearBusy(false)
    }
  }

  return (
    <div className="ai-arch-body">
      <RecordingStatus state={state} error={stateError} onRetry={onRetry} />
      <div className="ai-arch-tools">
        <div className="ai-arch-search">
          <Search size={15} aria-hidden />
          <input
            type="search" value={q} placeholder="Поиск по названию и тексту" aria-label="Поиск по архиву"
            maxLength={200} onChange={(event) => onQ(event.target.value)}
          />
          {q !== '' && (
            <button type="button" className="ai-arch-icon-btn" aria-label="Очистить поиск" title="Очистить поиск" onClick={onClearQuery}>
              <X size={14} aria-hidden />
            </button>
          )}
        </div>
        <div className="ai-arch-filters" role="group" aria-label="Фильтры архива">
          <label className="ai-arch-lecture">
            <span>Лекция</span>
            <select
              aria-label="Лекция"
              value={lectureFilter === null ? 'all' : String(lectureFilter)}
              onChange={(event) => {
                const value = event.target.value
                if (value === 'all') {
                  onLecture(null)
                  return
                }
                const index = Number(value)
                if (Number.isInteger(index) && index >= 0 && index < LECTURE_OPTIONS.length) {
                  onLecture(index)
                }
              }}
            >
              <option value="all">Все лекции</option>
              {LECTURE_OPTIONS.map((option) => (
                <option key={option.value} value={String(option.value)}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button" className="ai-arch-chip ai-arch-chip-fav" aria-pressed={favOnly}
            onClick={() => onFavOnly(!favOnly)}
          >
            <Star size={13} aria-hidden fill={favOnly ? 'currentColor' : 'none'} />Избранные
          </button>
        </div>
      </div>

      {error && items && (
        <div className="ai-arch-warn" role="alert">
          <span>Не удалось обновить список: {error}</span>
          <button type="button" className="ai-arch-btn ai-arch-small" onClick={onRetry}>Повторить</button>
        </div>
      )}
      {!items && loading && <p className="ai-arch-muted" role="status">Загружаю архив…</p>}
      {!items && !loading && error && (
        <div className="ai-arch-errorbox" role="alert">
          <strong>Не удалось загрузить архив</strong>
          <p>{error}</p>
          <button type="button" className="ai-arch-btn" onClick={onRetry}>
            <RefreshCw size={14} aria-hidden />Повторить
          </button>
        </div>
      )}

      {items && items.length === 0 && (hasFilters ? (
        <div className="ai-arch-empty">
          <Search size={22} aria-hidden />
          <strong>Ничего не найдено</strong>
          <p>Попробуйте изменить запрос или сбросить фильтры. Поиск идёт по названию диалога и тексту сообщений.</p>
          <button type="button" className="ai-arch-btn" onClick={onResetFilters}>Сбросить фильтры</button>
        </div>
      ) : (
        <div className="ai-arch-empty">
          <Archive size={24} aria-hidden />
          <strong>В архиве пока нет диалогов</strong>
          {state?.enabled ? (
            <p>Запись включена: завершённые пары «вопрос — ответ» появятся здесь автоматически.</p>
          ) : state || stateError ? (
            <>
              <p>
                Запись в архив выключена. Включите «Сохранять диалоги на этом компьютере» в настройках ИИ
                на вкладке «Архив» и нажмите «Сохранить».
              </p>
              <p>
                Задним числом прошлые диалоги не добавятся. Уже сохранённое остаётся доступным для чтения,
                даже когда запись выключена.
              </p>
              <AISettingsButton />
            </>
          ) : (
            <p>Проверяю статус записи…</p>
          )}
        </div>
      ))}

      {items && items.length > 0 && (
        <>
          {loading && <p className="ai-arch-hint" role="status">Обновляю список…</p>}
          <ul className="ai-arch-list">
            {items.map((chat) => (
              <li key={chat.id}>
                <button
                  type="button"
                  className={'ai-arch-item' + (chat.id === activeId ? ' is-active' : '')}
                  aria-current={chat.id === activeId ? 'true' : undefined}
                  onClick={() => onOpen(chat.id)}
                >
                  <span className="ai-arch-item-title">{chat.title}</span>
                  <span className="ai-arch-item-meta">
                    <span className="ai-arch-badge">{lectureName(chat.lecture)}</span>
                    <span className={'ai-arch-mode ' + chat.mode}>{modeName(chat.mode)}</span>
                    {chat.id === activeId && <span className="ai-arch-badge ai-arch-badge-now">в диалоге</span>}
                    <span>{chat.turn_count} {turnsWord(chat.turn_count)}</span>
                    {chat.favorite_count > 0 && (
                      <span className="ai-arch-fav-count" title="Избранные ответы">
                        <Star size={12} aria-hidden fill="currentColor" />{chat.favorite_count}
                      </span>
                    )}
                  </span>
                  <span className="ai-arch-item-sub">
                    {formatDate(chat.updated_at)} · {chat.profile_name}{chat.model ? ` · ${chat.model}` : ''}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          {confirmClear ? (
            <div className="ai-arch-confirm" role="group" aria-label="Подтверждение удаления всех диалогов">
              <strong>Удалить все диалоги из архива?</strong>
              <p>
                Будут удалены все сохранённые диалоги, сообщения, вложения и избранные ответы. Отменить это
                действие нельзя. Текущий диалог, настройки и статистика не изменятся.
              </p>
              {clearError && <p className="ai-arch-error" role="alert">{clearError}</p>}
              <div className="ai-arch-row">
                <button type="button" className="ai-arch-btn ai-arch-danger" disabled={clearBusy} onClick={() => void confirmClearAll()}>
                  {clearBusy ? 'Удаляю…' : 'Удалить всё'}
                </button>
                <button
                  type="button" className="ai-arch-btn" disabled={clearBusy}
                  onClick={() => { setConfirmClear(false); setClearError('') }}
                >
                  Отмена
                </button>
              </div>
            </div>
          ) : (
            <div className="ai-arch-foot">
              <button
                type="button" className="ai-arch-danger-link"
                onClick={() => { setConfirmClear(true); setClearError('') }}
              >
                <Trash2 size={14} aria-hidden />Очистить весь архив
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}

function ArchiveDetailView({
  chat, lecture, profiles, busy, activeId, onContinue, onNew, onBack, warning, onRetry, onRename, onFavorite, onDelete,
}: {
  chat: ArchiveDetail
  lecture: number
  profiles: ProfileRef[]
  busy: boolean
  activeId?: string
  onContinue: (chat: ArchiveDetail, attachments: DraftContextItem[]) => void
  onNew: () => void
  onBack: () => void
  warning: string
  onRetry: () => void
  onRename: (id: string, title: string) => Promise<ArchiveDetail>
  onFavorite: (id: string, turnId: string, favorite: boolean) => Promise<ArchiveDetail>
  onDelete: (id: string) => Promise<void>
}) {
  const [renaming, setRenaming] = useState(false)
  const [renameValue, setRenameValue] = useState('')
  const [renameError, setRenameError] = useState('')
  const [renameBusy, setRenameBusy] = useState(false)
  const [favPending, setFavPending] = useState<Set<string>>(() => new Set())
  const [favError, setFavError] = useState<{ turn: string; message: string } | null>(null)
  const [picked, setPicked] = useState<Set<string>>(() => new Set())
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [deleteBusy, setDeleteBusy] = useState(false)
  const [deleteError, setDeleteError] = useState('')
  const alive = useRef(true)
  const pendingFav = useRef<Set<string>>(new Set())

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  // A silent refresh from another tab must not drop manually picked attachments.
  useEffect(() => {
    setPicked((prev) => {
      if (!prev.size) return prev
      const valid = new Set(chat.turns.flatMap((turn) => turn.context.map((_, index) => `${turn.id}:${index}`)))
      const next = new Set([...prev].filter((key) => valid.has(key)))
      return next.size === prev.size ? prev : next
    })
  }, [chat.turns])
  useEffect(() => {
    setPicked((prev) => (prev.size ? new Set() : prev))
  }, [lecture])

  const snaps = useMemo<SnapEntry[]>(() => (
    chat.turns.flatMap((turn, turnIndex) => turn.context.map((item, index) => ({
      key: `${turn.id}:${index}`,
      item,
      turn: turnIndex + 1,
    })))
  ), [chat.turns])
  const check = checkContinue(chat, lecture, profiles, busy)
  const chosenCount = snaps.filter((entry) => picked.has(entry.key)).length

  function startRename() {
    setRenameValue(chat.title)
    setRenameError('')
    setRenaming(true)
  }

  function cancelRename() {
    if (renameBusy) return
    setRenaming(false)
    setRenameError('')
  }

  async function saveRename() {
    if (renameBusy) return
    const title = renameValue.trim()
    if (!title) {
      setRenameError('Название не может быть пустым.')
      return
    }
    if (title.length > MAX_TITLE) {
      setRenameError(`Название длиннее ${MAX_TITLE} символов.`)
      return
    }
    if (title === chat.title) {
      setRenaming(false)
      setRenameError('')
      return
    }
    setRenameBusy(true)
    setRenameError('')
    try {
      await onRename(chat.id, title)
      if (!alive.current) return
      setRenaming(false)
    } catch (failure) {
      if (alive.current) setRenameError(errText(failure))
    } finally {
      if (alive.current) setRenameBusy(false)
    }
  }

  async function toggleFavorite(turn: ArchiveTurn) {
    if (pendingFav.current.has(turn.id)) return
    pendingFav.current = new Set(pendingFav.current).add(turn.id)
    setFavPending(pendingFav.current)
    setFavError(null)
    try {
      await onFavorite(chat.id, turn.id, !turn.favorite)
    } catch (failure) {
      if (alive.current) setFavError({ turn: turn.id, message: errText(failure) })
    } finally {
      const next = new Set(pendingFav.current)
      next.delete(turn.id)
      pendingFav.current = next
      if (alive.current) setFavPending(next)
    }
  }

  async function removeChat() {
    if (deleteBusy) return
    setDeleteBusy(true)
    setDeleteError('')
    try {
      await onDelete(chat.id)
    } catch (failure) {
      if (alive.current) setDeleteError(errText(failure))
    } finally {
      if (alive.current) setDeleteBusy(false)
    }
  }

  function continueChat() {
    if (!check.ok) return
    const attachments = snaps.filter((entry) => picked.has(entry.key)).map((entry) => ({ ...entry.item }))
    onContinue(chat, attachments)
    setPicked(new Set())
  }

  function startNew() {
    setPicked(new Set())
    setRenaming(false)
    setRenameError('')
    onNew()
  }

  function togglePick(key: string, checked: boolean) {
    setPicked((prev) => {
      const next = new Set(prev)
      if (checked) next.add(key)
      else next.delete(key)
      return next
    })
  }

  return (
    <div className="ai-arch-body ai-arch-detail">
      <div className="ai-arch-detail-top">
        <button type="button" className="ai-arch-back" onClick={onBack}>
          <ChevronLeft size={15} aria-hidden />К списку
        </button>
        {!renaming && (
          <button type="button" className="ai-arch-btn ai-arch-small" onClick={startRename}>
            <Pencil size={13} aria-hidden />Переименовать
          </button>
        )}
      </div>

      {renaming ? (
        <form className="ai-arch-rename" onSubmit={(event) => { event.preventDefault(); void saveRename() }}>
          <label htmlFor="ai-arch-rename-input">Название диалога</label>
          <input
            id="ai-arch-rename-input" type="text" value={renameValue} maxLength={MAX_TITLE} autoFocus
            disabled={renameBusy}
            onChange={(event) => {
              setRenameValue(event.target.value)
              if (renameError) setRenameError('')
            }}
          />
          <div className="ai-arch-rename-foot">
            {renameError && <span className="ai-arch-error" role="alert">{renameError}</span>}
            <span>{renameValue.length}/{MAX_TITLE}</span>
          </div>
          <div className="ai-arch-row">
            <button type="submit" className="ai-arch-btn ai-arch-primary" disabled={renameBusy || !renameValue.trim()}>
              {renameBusy ? 'Сохраняю…' : 'Сохранить'}
            </button>
            <button type="button" className="ai-arch-btn" disabled={renameBusy} onClick={cancelRename}>Отмена</button>
          </div>
        </form>
      ) : (
        <h3 className="ai-arch-detail-title">{chat.title}</h3>
      )}

      {warning && (
        <div className="ai-arch-warn" role="alert">
          <span>Не удалось обновить диалог: {warning}</span>
          <button type="button" className="ai-arch-btn ai-arch-small" onClick={onRetry}>Повторить</button>
        </div>
      )}

      <div className="ai-arch-detail-meta">
        <span className="ai-arch-badge">{lectureName(chat.lecture)}</span>
        <span className={'ai-arch-mode ' + chat.mode}>{modeName(chat.mode)}</span>
        {chat.id === activeId && <span className="ai-arch-badge ai-arch-badge-now">в диалоге</span>}
        <span>{chat.turn_count} {turnsWord(chat.turn_count)}</span>
        {chat.favorite_count > 0 && (
          <span className="ai-arch-fav-count" title="Избранные ответы">
            <Star size={12} aria-hidden fill="currentColor" />{chat.favorite_count}
          </span>
        )}
      </div>
      <p className="ai-arch-detail-sub">
        Профиль «{chat.profile_name}»{chat.model ? ` · модель ${chat.model}` : ''}
      </p>
      <p className="ai-arch-detail-sub">
        Создан {formatDate(chat.created_at)} · обновлён {formatDate(chat.updated_at)}
      </p>

      <div className="ai-arch-actions">
        <button type="button" className="ai-arch-btn ai-arch-primary" disabled={!check.ok} onClick={continueChat}>
          <Play size={14} aria-hidden />Продолжить
        </button>
        <a className="ai-arch-btn" href={archiveExportUrl(chat.id)} download>
          <Download size={14} aria-hidden />Скачать .md
        </a>
        <button
          type="button" className="ai-arch-btn ai-arch-danger-ghost"
          onClick={() => { setConfirmDelete(true); setDeleteError('') }}
        >
          <Trash2 size={14} aria-hidden />Удалить
        </button>
      </div>

      {!check.ok && (
        <div className="ai-arch-reasons" role="note">
          {check.reasons.map((reason) => <p key={reason}>{reason}</p>)}
          <div className="ai-arch-row">
            {check.lectureMismatch && (
              <a className="ai-arch-btn ai-arch-small" href={`#course/${chat.lecture}/0`} onClick={closeHostDialog}>
                Перейти к {lectureName(chat.lecture)}
              </a>
            )}
            <button type="button" className="ai-arch-btn ai-arch-small" onClick={startNew}>
              <Plus size={13} aria-hidden />Новый диалог
            </button>
          </div>
        </div>
      )}

      {check.ok && snaps.length > 0 && (
        <p className="ai-arch-note">
          Продолжение пойдёт с текущим профилем. Вложения из архива сами в запрос не попадут — отметьте нужные ниже.
        </p>
      )}

      <p className="ai-arch-export-note">
        <Download size={13} aria-hidden />
        <span>
          В файл .md попадут сообщения, даты и снимки вложений. Если в вашем тексте есть личные данные,
          они тоже окажутся в файле — проверьте его перед передачей.
        </span>
      </p>

      {confirmDelete && (
        <div className="ai-arch-confirm" role="group" aria-label="Подтверждение удаления диалога">
          <strong>Удалить диалог «{chat.title}»?</strong>
          <p>Сообщения, вложения и избранные ответы будут удалены без возможности восстановления.</p>
          {deleteError && <p className="ai-arch-error" role="alert">{deleteError}</p>}
          <div className="ai-arch-row">
            <button type="button" className="ai-arch-btn ai-arch-danger" disabled={deleteBusy} onClick={() => void removeChat()}>
              {deleteBusy ? 'Удаляю…' : 'Удалить навсегда'}
            </button>
            <button
              type="button" className="ai-arch-btn" disabled={deleteBusy}
              onClick={() => { setConfirmDelete(false); setDeleteError('') }}
            >
              Отмена
            </button>
          </div>
        </div>
      )}

      {snaps.length > 0 && (
        <section className="ai-arch-picker" aria-label="Вложения для продолжения">
          <h4 className="ai-arch-picker-title">
            Вложения для продолжения
            <span>{chosenCount ? `выбрано: ${chosenCount}` : 'не выбраны'}</span>
          </h4>
          <p className="ai-arch-note">
            {check.ok
              ? 'Снимки не подставляются автоматически. Отметьте вручную то, что нужно приложить к следующему вопросу.'
              : 'Отметить вложения можно будет, когда продолжение диалога станет доступно.'}
          </p>
          <ul className="ai-arch-picks">
            {snaps.map((entry) => (
              <li key={entry.key}>
                <label className="ai-arch-pick">
                  <input
                    type="checkbox" checked={picked.has(entry.key)} disabled={!check.ok}
                    onChange={(event) => togglePick(entry.key, event.target.checked)}
                  />
                  <span>
                    <b>{entry.item.title || kindLabel(entry.item.kind)}</b>
                    <small>
                      {kindLabel(entry.item.kind)} · вопрос {entry.turn}{entry.item.source ? ` · ${entry.item.source}` : ''}
                    </small>
                  </span>
                </label>
              </li>
            ))}
          </ul>
        </section>
      )}

      {chat.turns.length === 0 ? (
        <p className="ai-arch-muted">В диалоге нет сохранённых сообщений.</p>
      ) : (
        <ol className="ai-arch-turns">
          {chat.turns.map((turn) => (
            <ArchiveTurnCard
              key={turn.id}
              lecture={chat.lecture}
              turn={turn}
              favoriteBusy={favPending.has(turn.id)}
              favoriteError={favError?.turn === turn.id ? favError.message : ''}
              onFavorite={() => void toggleFavorite(turn)}
            />
          ))}
        </ol>
      )}
    </div>
  )
}

function RecordingStatus({ state, error, onRetry }: {
  state: ArchiveState | null
  error: string
  onRetry: () => void
}) {
  if (error) {
    return (
      <div className="ai-arch-status is-error" role="alert">
        <AlertTriangle size={14} aria-hidden />
        <span>Не удалось проверить запись в архив: {error}</span>
        <button type="button" className="ai-arch-btn ai-arch-small" onClick={onRetry}>Повторить</button>
      </div>
    )
  }
  if (!state) {
    return <p className="ai-arch-status" role="status"><span className="ai-arch-dot" aria-hidden />Проверяю статус записи…</p>
  }
  if (state.enabled) {
    return <p className="ai-arch-status is-on" role="status"><span className="ai-arch-dot" aria-hidden />Запись в архив включена</p>
  }
  return (
    <p className="ai-arch-status is-off" role="status">
      <span className="ai-arch-dot" aria-hidden />
      <span>
        Запись в архив выключена. Сохранённые диалоги остаются доступны для чтения; включить запись можно
        в настройках ИИ на вкладке «Архив».
      </span>
    </p>
  )
}

function ArchiveTurnCard({ lecture, turn, favoriteBusy, favoriteError, onFavorite }: {
  lecture: number
  turn: ArchiveTurn
  favoriteBusy: boolean
  favoriteError: string
  onFavorite: () => void
}) {
  return (
    <li className="ai-arch-turn">
      <div className="ai-arch-turn-head">
        <span className="ai-arch-who">Вы</span>
        <time dateTime={turn.created_at}>{formatDate(turn.created_at)}</time>
      </div>
      <div className="ai-arch-question">{turn.question}</div>
      {turn.place && (
        <a className="ai-arch-place" href={placeHref(lecture, turn.place)} onClick={closeHostDialog}>
          <Link2 size={12} aria-hidden />К месту в лекции · {placeLabel(turn.place)}
        </a>
      )}
      {turn.context.length > 0 && (
        <details className="ai-arch-snaps">
          <summary>Вложения · На момент отправки ({turn.context.length})</summary>
          <p className="ai-arch-snap-note">
            На момент отправки сохранены именно эти текст и код. Сейчас код в лекции мог измениться —
            сверяйтесь с актуальной версией в лекции.
          </p>
          {turn.context.map((item, index) => (
            <div className="ai-arch-snap" key={index}>
              <div className="ai-arch-snap-head">
                <b>{item.title || kindLabel(item.kind)}</b>
                <span>{kindLabel(item.kind)} · На момент отправки</span>
                {item.source && <small>{item.source}</small>}
              </div>
              <pre>{item.content}</pre>
            </div>
          ))}
        </details>
      )}
      <div className="ai-arch-turn-head ai-arch-answer-head">
        <span className="ai-arch-who">Помощник</span>
        <button
          type="button" className="ai-arch-fav" aria-pressed={turn.favorite} disabled={favoriteBusy}
          title={turn.favorite ? 'Убрать ответ из избранного' : 'Добавить ответ в избранное'}
          onClick={onFavorite}
        >
          <Star size={14} aria-hidden fill={turn.favorite ? 'currentColor' : 'none'} />
          {turn.favorite ? 'В избранном' : 'В избранное'}
        </button>
      </div>
      {favoriteError && <p className="ai-arch-error" role="alert">{favoriteError}</p>}
      <div className="ai-chat-md ai-arch-answer">
        <AssistantMarkdown content={turn.answer} />
      </div>
    </li>
  )
}
