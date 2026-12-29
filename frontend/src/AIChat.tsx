import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type UIEvent,
} from 'react'
import {
  ArrowUp, Bot, ChevronRight, Cloud, History, Layers, MessageCircle, PanelRightClose,
  PanelRightOpen, Paperclip, Plus, Sparkles, Square, X,
} from 'lucide-react'
import { AISettingsButton } from './AISettings'
import { ArchiveHistory } from './ArchiveHistory'
import { useAiBridge, type AiBridgeRequest } from './aiBridge'
import { AssistantMarkdown, CopyButton } from './AssistantMarkdown'
import {
  CONTEXT_MAX_CONTENT_CHARS,
  CONTEXT_MAX_ITEMS,
  CONTEXT_MAX_TOTAL_CHARS,
  assembleRequest,
  buildHistoryPairs,
  contextItemFromDraft,
  type ContextItem,
  type DraftContextItem,
  type HistoryPair,
  type OutboundMessage,
} from './aiContext'
import {
  getArchiveChat,
  getArchiveState,
  notifyArchive,
  subscribeArchive,
  type ArchiveDetail,
  type ArchiveMeta,
  type ArchiveState,
} from './aiArchive'
import {
  ARCHIVE_MAX_MESSAGE_CHARS as MAX_MESSAGE_CHARS,
  ARCHIVE_MAX_MESSAGES as MAX_MESSAGES,
  ARCHIVE_MAX_TOTAL_CHARS as MAX_TOTAL_CHARS,
  archiveAttachmentFragments,
  archiveHistoryPlan,
  archiveRestoreMessages,
  checkArchiveCompatibility,
  type ArchiveProfileRef,
  type ArchiveRestoredMessage,
} from './aiArchiveRestore'
import { relevantTerms } from './glossary/terms'
import {
  analyzeSelectionSegments,
  collectSelectionSegments,
  presetsFor,
  selectionFragmentText,
  type SelectionKind,
  type SelectionPlace,
  type WalkNode,
  type WalkRange,
} from './lectureSelection'
import './aiChat.css'

type Mode = 'local' | 'cloud'
type ProfileState = {
  id: string
  name: string
  provider: string
  model: string
  max_tokens: number
  context_tokens: number
  mode: Mode
  identity: string
}
type ChatState = {
  enabled: boolean
  active_id: string
  profiles: ProfileState[]
  personalization?: Record<string, string>
  instruction: string
  instruction_hash: string
}
type Place = SelectionPlace
type Bound = {
  id: string
  name: string
  model: string
  max_tokens: number
  context_tokens: number
  mode: Mode
  identity: string
}
type Shown = {
  id: string
  name: string
  model: string
  max_tokens: number
  context_tokens: number
  mode: Mode
}
type SelectionUi = {
  kind: SelectionKind
  fragment: string
  tex?: string
  display?: boolean
  place: Place
  rect: { left: number; top: number; right: number; bottom: number }
  range?: Range
  element?: Element
}
type DraftProposal = { question: string; selection: ContextItem | null; place: Place; focusEnd: boolean }
type ChatItem = {
  id: string
  role: 'user' | 'assistant'
  content: string
  place?: Place
  status?: 'streaming' | 'done' | 'stopped' | 'error'
  error?: string
  failed?: boolean
  model?: string
  mode?: Mode
}
type RequestSnapshot = {
  messages: { role: 'user' | 'assistant'; content: string }[]
  question: string
  context: DraftContextItem[]
  instruction_hash: string
}
type ConfirmBase = {
  profile: ProfileState
  place: Place
  question: string
  instruction: string
  instructionHash: string
  budget: number
  historyPairs: HistoryPair[]
  selection: ContextItem | null
  userFragments: ContextItem[]
  glossary: ContextItem[]
}
type ConfirmData = {
  base: ConfirmBase
  disabledIds: Set<string>
}

const WIDTH_KEY = 'mlstudio:assistant-pane-width'
const MIN_WIDTH = 350
const MAX_WIDTH = 960
const countText = (value: number) => value.toLocaleString('ru-RU')
const tokenWord = (value: number) => {
  const mod10 = value % 10
  const mod100 = value % 100
  if (mod10 === 1 && mod100 !== 11) return 'токен'
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return 'токена'
  return 'токенов'
}
const clampWidth = (value: number) => Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, Math.round(value)))
const modelLabel = (value: string) => value.trim() || 'Модель не выбрана'
const narrowQuery = '(max-width: 1279px)'
const PROMPT_MAX_FALLBACK = 0.38
function fitPromptField(field: HTMLTextAreaElement | null, reveal: 'start' | 'caret' = 'start') {
  if (!field || !field.isConnected || field.clientWidth === 0) return
  const computed = parseFloat(window.getComputedStyle(field).maxHeight)
  const limit = Number.isFinite(computed) && computed > 0 ? computed : window.innerHeight * PROMPT_MAX_FALLBACK
  field.style.height = 'auto'
  field.style.overflowY = 'hidden'
  const needed = field.scrollHeight
  const overflowing = needed > limit + 1
  field.style.height = `${Math.min(needed, limit)}px`
  field.style.overflowY = overflowing ? 'auto' : 'hidden'
  if (!overflowing || reveal === 'start') {
    field.scrollTop = 0
    return
  }
  try {
    const end = field.value.length
    if (document.activeElement === field && field.selectionStart === end && field.selectionEnd === end) {
      field.scrollTop = field.scrollHeight
    }
  } catch {
    // Selection range is optional.
  }
}
const isNarrow = () => typeof window !== 'undefined' && window.matchMedia(narrowQuery).matches
const excludedLabel = (kind: string, title: string) =>
  kind === 'history'
    ? `${title} (старая история)`
    : kind === 'glossary'
      ? `определение «${title}»`
      : kind === 'selection'
        ? `выделение «${title}»`
        : `фрагмент «${title}»`
const outboundRoleLabel = (message: OutboundMessage, index: number, total: number) => {
  if (message.role === 'system') return 'Системная инструкция (настройки персонализации)'
  if (index === total - 1) return 'Вы · новый вопрос (с выбранным контекстом)'
  return message.role === 'user' ? 'Вы · история' : 'Помощник · история'
}

function initialWidth() {
  try {
    const saved = Number(localStorage.getItem(WIDTH_KEY))
    if (saved >= MIN_WIDTH && saved <= MAX_WIDTH) return saved
  } catch {
    // Ignore unavailable storage.
  }
  return 490
}

async function detailOf(response: Response) {
  try {
    const data = await response.json()
    if (typeof data?.detail === 'string') return data.detail
    if (Array.isArray(data?.detail) && typeof data.detail[0]?.msg === 'string') return data.detail[0].msg
  } catch {
    // Use a generic message below.
  }
  return `Не удалось выполнить запрос (HTTP ${response.status}).`
}

function newArchiveId() {
  const cryptoApi = globalThis.crypto
  if (cryptoApi && typeof cryptoApi.randomUUID === 'function') {
    return cryptoApi.randomUUID().replace(/-/g, '').toLowerCase()
  }
  const bytes = new Uint8Array(16)
  cryptoApi.getRandomValues(bytes)
  return Array.from(bytes, (value) => value.toString(16).padStart(2, '0')).join('')
}

function useNarrow() {
  const [narrow, setNarrow] = useState(isNarrow)
  useEffect(() => {
    const media = window.matchMedia(narrowQuery)
    const change = () => setNarrow(media.matches)
    media.addEventListener('change', change)
    return () => media.removeEventListener('change', change)
  }, [])
  return narrow
}

export function AssistantChat({
  lecture,
  chapter,
  chapterTitle,
  cell,
}: {
  lecture: number
  chapter: number
  chapterTitle: string
  cell: number | null
}) {
  const narrow = useNarrow()
  const [open, setOpen] = useState(() => !isNarrow())
  const [state, setState] = useState<ChatState>()
  const stateRef = useRef<ChatState | undefined>(undefined)
  const [loadError, setLoadError] = useState('')
  const [selectedId, setSelectedId] = useState('')
  const selectedRef = useRef('')
  const [messages, setMessages] = useState<ChatItem[]>([])
  const messagesRef = useRef<ChatItem[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const busyRef = useRef(false)
  const abortRef = useRef<AbortController | null>(null)
  const sendVersion = useRef(0)
  const mountedRef = useRef(true)
  const [bound, setBound] = useState<Bound | null>(null)
  const boundRef = useRef<Bound | null>(null)
  const [stale, setStale] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState<ConfirmData | null>(null)
  const confirmRef = useRef<ConfirmData | null>(null)
  const stateRequest = useRef(0)
  const stateAbort = useRef<AbortController | null>(null)
  const [width, setWidth] = useState(initialWidth)
  const [resizing, setResizing] = useState(false)
  const drag = useRef<{ x: number; width: number } | null>(null)
  const mobileDialog = useRef<HTMLDialogElement>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const desktopPanel = useRef<HTMLElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const promptRevealRef = useRef(false)
  const promptValueRef = useRef(input)
  const stick = useRef(true)
  const [selectionUi, setSelectionUi] = useState<SelectionUi | null>(null)
  const selectionRef = useRef<SelectionUi | null>(null)
  const toolbarRef = useRef<HTMLDivElement>(null)
  const toolbarPointer = useRef(false)
  const formulaPicked = useRef(0)
  const dismissedSelection = useRef<{
    anchorNode: Node | null
    anchorOffset: number
    focusNode: Node | null
    focusOffset: number
  } | null>(null)
  const [toolbarPos, setToolbarPos] = useState<{ left: number; top: number } | null>(null)
  const [draftProposal, setDraftProposal] = useState<DraftProposal | null>(null)
  const [draftPlace, setDraftPlace] = useState<Place | null>(null)
  const [selectionContext, setSelectionContext] = useState<ContextItem | null>(null)
  const [userFragments, setUserFragments] = useState<ContextItem[]>([])
  const [disabledIds, setDisabledIds] = useState<Set<string>>(() => new Set())
  const [fragmentInput, setFragmentInput] = useState('')
  const [addingFragment, setAddingFragment] = useState(false)
  const [view, setView] = useState<'chat' | 'history' | 'context'>('chat')
  const fragmentSeq = useRef(0)
  const [focusTick, setFocusTick] = useState(0)
  const chapterRef = useRef(chapter)
  const cellRef = useRef(cell)
  chapterRef.current = chapter
  cellRef.current = cell
  const lectureRef = useRef(lecture)
  lectureRef.current = lecture
  const draftTextRef = useRef(input)
  draftTextRef.current = input
  const [archiveState, setArchiveState] = useState<ArchiveState>({ enabled: false, epoch: '' })
  const archiveStateRef = useRef<ArchiveState>({ enabled: false, epoch: '' })
  const archiveStateKnown = useRef(false)
  const archiveStateRequest = useRef(0)
  const [archiveChatId, setArchiveChatId] = useState<string | null>(null)
  const archiveChatIdRef = useRef<string | null>(null)
  const [archiveLoading, setArchiveLoading] = useState(false)
  const archiveLoadingRef = useRef(false)
  const archiveContinueToken = useRef(0)
  const [archiveError, setArchiveError] = useState<{ text: string; offerNew: boolean } | null>(null)
  const [archivePrompt, setArchivePrompt] = useState<{ chat: ArchiveDetail; attachments: DraftContextItem[] } | null>(null)
  const [archiveNotice, setArchiveNotice] = useState('')
  const [restoredFromArchive, setRestoredFromArchive] = useState(false)
  const bridge = useAiBridge()
  const bridgeRef = useRef(bridge)
  bridgeRef.current = bridge
  const codeRequestRef = useRef<(request: AiBridgeRequest) => void>(() => {})
  const lastCodeRequestRef = useRef<{ fingerprint: string; at: number } | null>(null)

  function commit(updater: (prev: ChatItem[]) => ChatItem[]) {
    const next = updater(messagesRef.current)
    messagesRef.current = next
    setMessages(next)
  }
  function replaceInput(value: string) {
    promptRevealRef.current = true
    setInput(value)
  }
  function updateBound(value: Bound | null) {
    boundRef.current = value
    setBound(value)
  }
  function updateSelected(id: string) {
    selectedRef.current = id
    setSelectedId(id)
  }
  function updateConfirm(value: ConfirmData | null) {
    confirmRef.current = value
    setConfirm(value)
  }
  function toggleDisabled(id: string) {
    setDisabledIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }
  function clearPreparedContext() {
    setSelectionContext(null)
    setUserFragments([])
    setDisabledIds(new Set())
    setFragmentInput('')
    setAddingFragment(false)
  }
  function updateArchiveChatId(value: string | null) {
    archiveChatIdRef.current = value
    setArchiveChatId(value)
  }
  function applyArchiveState(next: ArchiveState) {
    const previous = archiveStateRef.current
    const known = archiveStateKnown.current
    archiveStateKnown.current = true
    archiveStateRef.current = next
    setArchiveState(next)
    // A new saved chat id is created on the first message after enabling; old session
    // messages are never written to the archive retroactively. Clearing the archive
    // or changing its epoch also invalidates the previous chat id.
    if (!next.enabled || (known && (!previous.enabled || previous.epoch !== next.epoch))) {
      updateArchiveChatId(null)
    }
  }
  async function refreshArchiveState() {
    const requestId = ++archiveStateRequest.current
    try {
      const next = await getArchiveState()
      if (!mountedRef.current || requestId !== archiveStateRequest.current) return
      if (!next || typeof next.enabled !== 'boolean' || typeof next.epoch !== 'string') return
      applyArchiveState({ enabled: next.enabled, epoch: next.epoch })
    } catch {
      // Archive availability must not break the chat; keep the last known state.
    }
  }
  function showArchiveError(text: string, offerNew: boolean) {
    setArchiveError({ text, offerNew })
  }
  function applyArchiveContinuation(
    detail: ArchiveDetail,
    profile: ArchiveProfileRef,
    fragments: DraftContextItem[],
    restored: ArchiveRestoredMessage[],
    excludedPairIds: string[],
  ) {
    const currentState = stateRef.current
    const current = currentState?.profiles.find((item) => item.id === profile.id)
    if (
      !currentState?.enabled ||
      !current ||
      current.identity !== detail.identity ||
      current.mode !== detail.mode
    ) {
      showArchiveError('Профиль или настройки изменились во время загрузки. Продолжение отменено; доступны чтение и новый диалог.', true)
      return
    }
    lastCodeRequestRef.current = null
    updateConfirm(null)
    setDraftProposal(null)
    setError('')
    setArchiveError(null)
    setArchiveNotice('')
    setArchivePrompt(null)
    dismissedSelection.current = null
    clearSelectionUi()
    // Pending cloud consent and old fragments are always dropped; the question draft remains.
    clearPreparedContext()
    if (fragments.length > 0) {
      setUserFragments(fragments.map((item) => ({ ...item, id: `archive:${++fragmentSeq.current}` })))
    }
    setDisabledIds(new Set(excludedPairIds))
    if (!draftTextRef.current.trim()) setDraftPlace(null)
    commit(() => restored.map((item) => ({ ...item })))
    updateBound({
      id: current.id,
      name: current.name,
      model: current.model,
      max_tokens: current.max_tokens,
      context_tokens: current.context_tokens,
      mode: current.mode,
      identity: current.identity,
    })
    updateSelected(current.id)
    updateArchiveChatId(detail.id)
    setRestoredFromArchive(true)
    setView('chat')
    stick.current = true
  }
  async function beginArchiveContinue(
    requested: ArchiveDetail,
    attachments: DraftContextItem[],
    confirmed: boolean,
  ) {
    if (busyRef.current) {
      showArchiveError('Дождитесь завершения текущего ответа, чтобы продолжить диалог из архива.', false)
      return
    }
    if (!requested || typeof requested.id !== 'string' || !requested.id) {
      showArchiveError('Не удалось определить выбранный диалог архива.', true)
      return
    }
    const token = ++archiveContinueToken.current
    archiveLoadingRef.current = true
    setArchiveLoading(true)
    setArchiveError(null)
    setArchivePrompt(null)
    try {
      let fresh: ArchiveDetail
      try {
        fresh = await getArchiveChat(requested.id)
      } catch (error) {
        if (!mountedRef.current || token !== archiveContinueToken.current) return
        showArchiveError(
          error instanceof Error && error.message ? error.message : 'Не удалось загрузить диалог из архива.',
          true,
        )
        return
      }
      if (!mountedRef.current || token !== archiveContinueToken.current) return
      if (!fresh || typeof fresh !== 'object' || fresh.id !== requested.id) {
        showArchiveError('Сервер вернул другой диалог архива. Продолжение отменено.', true)
        return
      }
      const requestedTurns = Array.isArray(requested.turns) ? requested.turns : []
      const freshTurns = Array.isArray(fresh.turns) ? fresh.turns : []
      if (
        freshTurns.length !== requestedTurns.length ||
        freshTurns.some((turn, index) => turn?.id !== requestedTurns[index]?.id)
      ) {
        showArchiveError(
          'Диалог изменился после открытия: в архиве появились новые записи или он был обновлён. Откройте диалог в архиве заново, чтобы продолжить; текущий черновик сохранён.',
          true,
        )
        return
      }
      if (busyRef.current) {
        showArchiveError('Дождитесь завершения текущего ответа, чтобы продолжить диалог из архива.', false)
        return
      }
      const currentState = stateRef.current
      const compatibility = checkArchiveCompatibility(
        fresh,
        lectureRef.current,
        (currentState?.profiles ?? []) as ArchiveProfileRef[],
        Boolean(currentState?.enabled),
      )
      if (!compatibility.ok) {
        showArchiveError(compatibility.reason, true)
        return
      }
      const attachmentResult = archiveAttachmentFragments(attachments)
      if (!attachmentResult.ok) {
        showArchiveError(attachmentResult.message, false)
        return
      }
      if (
        !confirmed &&
        (selectionContext != null || userFragments.length > 0)
      ) {
        setArchivePrompt({ chat: fresh, attachments })
        return
      }
      const restored = archiveRestoreMessages(fresh)
      const plan = archiveHistoryPlan(restored, draftTextRef.current)
      applyArchiveContinuation(
        fresh,
        compatibility.profile,
        attachmentResult.fragments,
        restored,
        plan.excludedPairIds,
      )
    } finally {
      if (mountedRef.current && token === archiveContinueToken.current) {
        archiveLoadingRef.current = false
        setArchiveLoading(false)
      }
    }
  }
  function cancelArchivePrompt() {
    setArchivePrompt(null)
  }
  function confirmArchivePrompt() {
    const pending = archivePrompt
    if (!pending) return
    setArchivePrompt(null)
    void beginArchiveContinue(pending.chat, pending.attachments, true)
  }
  function clearArchiveUi() {
    archiveContinueToken.current++
    archiveLoadingRef.current = false
    setArchiveLoading(false)
    setArchivePrompt(null)
    setArchiveError(null)
    setArchiveNotice('')
  }
  function updateSelectionUi(value: SelectionUi | null) {
    selectionRef.current = value
    setSelectionUi(value)
    if (!value) setToolbarPos(null)
  }
  function placeForNode(node: Node | null | undefined): Place {
    const element = node instanceof Element ? node : node?.parentElement ?? null
    const prose = element?.closest<HTMLElement>('.lecture-md')
    const raw = prose?.dataset.cell
    const parsed = raw && /^\d+$/.test(raw) ? Number(raw) : null
    return { chapter: chapterRef.current, cell: parsed ?? cellRef.current }
  }
  function clearSelectionUi() {
    toolbarPointer.current = false
    updateSelectionUi(null)
  }
  function dismissCurrentSelection() {
    const selection = window.getSelection()
    dismissedSelection.current =
      selection && !selection.isCollapsed
        ? {
            anchorNode: selection.anchorNode,
            anchorOffset: selection.anchorOffset,
            focusNode: selection.focusNode,
            focusOffset: selection.focusOffset,
          }
        : null
    clearSelectionUi()
  }

  function applyState(data: ChatState, opts: { preferId?: string; selectActive?: boolean } = {}) {
    const previousActive = stateRef.current?.active_id
    stateRef.current = data
    setState(data)
    bridgeRef.current?.setEnabled(Boolean(data.enabled))
    if (!data.enabled) {
      lastCodeRequestRef.current = null
      dismissedSelection.current = null
      clearSelectionUi()
      setDraftProposal(null)
      setDraftPlace(null)
      clearPreparedContext()
    }
    if (messagesRef.current.length === 0) {
      const available = (id: string | undefined) => !!id && data.profiles.some((item) => item.id === id)
      let nextId = selectedRef.current
      if (opts.preferId && available(opts.preferId)) nextId = opts.preferId
      else if (opts.selectActive || !available(nextId) || (previousActive !== undefined && previousActive !== data.active_id))
        nextId = data.active_id
      if (!available(nextId)) nextId = data.active_id
      updateSelected(nextId)
      setStale(null)
    } else {
      const currentBound = boundRef.current
      const profile = currentBound ? data.profiles.find((item) => item.id === currentBound.id) : undefined
      let reason = ''
      if (!data.enabled) reason = 'ИИ-помощник выключен. Начните новый диалог после включения.'
      else if (!currentBound || !profile) reason = 'Профиль диалога удалён. Начните новый диалог.'
      else if (!profile.model.trim()) reason = 'В профиле не выбрана модель. Начните новый диалог.'
      else if (profile.identity !== currentBound.identity) reason = 'Профиль или его модель изменились. Начните новый диалог.'
      setStale(reason || null)
      if (reason && busyRef.current) {
        // Destination/availability changed mid-stream: cancel the active request now.
        abortRef.current?.abort()
      }
    }
    const pending = confirmRef.current
    if (pending) {
      const profile = data.profiles.find((item) => item.id === pending.base.profile.id)
      const invalid =
        !data.enabled ||
        !profile ||
        !profile.model.trim() ||
        profile.mode !== pending.base.profile.mode ||
        profile.identity !== pending.base.profile.identity ||
        data.instruction_hash !== pending.base.instructionHash ||
        (messagesRef.current.length === 0 && selectedRef.current !== pending.base.profile.id)
      if (invalid) {
        updateConfirm(null)
        setError('Настройки профиля или персонализации изменились — подтверждение отправки отменено. Проверьте черновик и подтвердите снова.')
      }
    }
  }

  function selectedItemFor(selection: SelectionUi): DraftContextItem {
    const where = `L${String(lecture + 1).padStart(2, '0')}, раздел ${selection.place.chapter + 1}${selection.place.cell != null ? `, ячейка ${selection.place.cell}` : ''}`
    return {
      kind: 'selection',
      title: selection.kind === 'formula' ? 'Выбранная формула' : 'Выделенный фрагмент текста',
      source: where,
      content: selectionFragmentText(selection),
    }
  }

  function proposalFor(selection: SelectionUi, question: string, focusEnd: boolean): DraftProposal {
    return {
      question,
      selection: contextItemFromDraft(selectedItemFor(selection), 'selection'),
      place: selection.place,
      focusEnd,
    }
  }

  function sameSelection(first: ContextItem | null, second: ContextItem | null) {
    if (!first || !second) return first === second
    return first.title === second.title && first.source === second.source && first.content === second.content
  }

  function applyProposal(proposal: DraftProposal) {
    lastCodeRequestRef.current = null
    setDraftProposal(null)
    replaceInput(proposal.question)
    setSelectionContext(proposal.selection ? { ...proposal.selection } : null)
    setDraftPlace(proposal.place)
    setDisabledIds((prev) => {
      const next = new Set(prev)
      next.delete('selection')
      return next
    })
    setOpen(true)
    if (proposal.focusEnd) setFocusTick((value) => value + 1)
  }

  function prepareProposal(proposal: DraftProposal) {
    updateConfirm(null)
    setError('')
    setView('chat')
    const questionDirty = input.trim() !== '' && input !== proposal.question
    const selectionDirty = selectionContext != null && !sameSelection(selectionContext, proposal.selection)
    if (questionDirty || selectionDirty) {
      setDraftProposal(proposal)
      setOpen(true)
      return
    }
    applyProposal(proposal)
  }

  function prepareSelection(selection: SelectionUi, question: string, focusEnd: boolean) {
    const proposal = proposalFor(selection, question, focusEnd)
    dismissCurrentSelection()
    prepareProposal(proposal)
  }

  codeRequestRef.current = (request: AiBridgeRequest) => {
    if (!mountedRef.current) return
    if (!stateRef.current?.enabled) return
    if (request.lecture !== lecture) return
    if (request.chapter !== chapterRef.current) return
    const fingerprint =
      request.kind === 'draft'
        ? `draft|${request.lecture}|${request.chapter}|${request.cell}|${request.action ?? ''}|${request.draft}`
        : `notice|${request.lecture}|${request.chapter}|${request.cell}|${request.message}`
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const last = lastCodeRequestRef.current
    if (last && last.fingerprint === fingerprint && now - last.at < 500) return
    lastCodeRequestRef.current = { fingerprint, at: now }
    if (request.kind === 'draft') {
      const structured = request.context?.[0]
      prepareProposal({
        question: request.question ?? request.draft,
        selection: structured ? contextItemFromDraft(structured, 'selection') : null,
        place: { chapter: request.chapter, cell: request.cell, line: request.line ?? null },
        focusEnd: request.focusEnd !== false,
      })
    } else {
      updateConfirm(null)
      setError(request.message)
      setView('chat')
      setOpen(true)
    }
  }

  function replaceDraft() {
    const proposal = draftProposal
    if (!proposal) return
    applyProposal(proposal)
  }

  function leaveDraft() {
    lastCodeRequestRef.current = null
    setDraftProposal(null)
  }

  async function loadState(opts: { preferId?: string; selectActive?: boolean; quiet?: boolean } = {}) {
    const requestId = ++stateRequest.current
    stateAbort.current?.abort()
    const controller = new AbortController()
    stateAbort.current = controller
    try {
      const response = await fetch('/api/assistant/chat/state', { cache: 'no-store', signal: controller.signal })
      if (!response.ok) throw Error('Не удалось загрузить настройки ИИ.')
      const raw = (await response.json()) as ChatState
      if (typeof raw.instruction !== 'string' || !raw.instruction.trim() ||
          typeof raw.instruction_hash !== 'string' || !raw.instruction_hash) {
        if (!mountedRef.current || requestId !== stateRequest.current || controller.signal.aborted) return
        stateAbort.current = null
        setLoadError('Сервер не вернул системную инструкцию. Если ML Studio недавно обновилась, перезапустите её и обновите страницу.')
        return
      }
      const data: ChatState = {
        ...raw,
        profiles: (raw.profiles ?? []).map((item) => ({
          ...item,
          context_tokens: typeof item.context_tokens === 'number' ? item.context_tokens : 8192,
        })),
      }
      if (!mountedRef.current || requestId !== stateRequest.current || controller.signal.aborted) return
      if (stateAbort.current === controller) stateAbort.current = null
      setLoadError('')
      applyState(data, opts)
    } catch (e) {
      if (stateAbort.current === controller) stateAbort.current = null
      if (!mountedRef.current || requestId !== stateRequest.current || controller.signal.aborted) return
      if (!opts.quiet) setLoadError(e instanceof Error ? e.message : 'Не удалось загрузить настройки ИИ.')
    }
  }

  useEffect(() => {
    mountedRef.current = true
    bridgeRef.current?.setEnabled(false)
    void loadState({ selectActive: true })
    void refreshArchiveState()
    const unsubscribeArchive = subscribeArchive(() => {
      void refreshArchiveState()
    })
    const onSettings = () => {
      void loadState({ quiet: true })
      void refreshArchiveState()
    }
    const onFocus = () => {
      void refreshArchiveState()
    }
    window.addEventListener('mlstudio:ai-settings', onSettings)
    window.addEventListener('focus', onFocus)
    return () => {
      mountedRef.current = false
      unsubscribeArchive()
      window.removeEventListener('mlstudio:ai-settings', onSettings)
      window.removeEventListener('focus', onFocus)
      stateRequest.current++
      stateAbort.current?.abort()
      stateAbort.current = null
      archiveStateRequest.current++
      archiveContinueToken.current++
      archiveLoadingRef.current = false
      sendVersion.current++
      abortRef.current?.abort()
      abortRef.current = null
      busyRef.current = false
      lastCodeRequestRef.current = null
      bridgeRef.current?.setEnabled(false)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!open) return
    void refreshArchiveState()
  }, [open, view])

  useEffect(() => {
    const current = bridgeRef.current
    if (!current) return
    current.setHandler((request) => codeRequestRef.current(request))
    return () => current.setHandler(null)
  }, [bridge])

  useEffect(() => {
    try {
      localStorage.setItem(WIDTH_KEY, String(width))
    } catch {
      // Ignore unavailable storage.
    }
  }, [width])

  useEffect(() => {
    const dialog = mobileDialog.current
    if (!dialog) return
    if (narrow && open && !dialog.open) {
      try {
        dialog.showModal()
      } catch {
        // Ignore when the dialog is not connected yet.
      }
    } else if ((!narrow || !open) && dialog.open) {
      dialog.close()
    }
  }, [narrow, open])

  useEffect(() => {
    // Leaving the preview always returns to the editable draft.
    if (!open || view !== 'chat' || loadError) updateConfirm(null)
  }, [open, view, loadError])

  useEffect(() => {
    updateConfirm(null)
  }, [chapter])

  useEffect(() => {
    const node = listRef.current
    if (node && stick.current) node.scrollTop = node.scrollHeight
  }, [messages, open, narrow, view])

  useLayoutEffect(() => {
    const field = inputRef.current
    const typed = field !== null && field === document.activeElement &&
      promptValueRef.current !== input && !promptRevealRef.current
    promptValueRef.current = input
    promptRevealRef.current = false
    fitPromptField(field, typed ? 'caret' : 'start')
  }, [input, view, open, narrow, width, confirm, focusTick, state?.enabled, loadError])

  useEffect(() => {
    if (!open) return
    const onResize = () => fitPromptField(inputRef.current, 'start')
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [open, narrow])

  // The lecture header scrolls off screen before the assistant becomes sticky.
  useLayoutEffect(() => {
    const panel = desktopPanel.current
    if (!open || narrow || !panel) return
    const fitPanel = () => {
      const top = Math.max(14, Math.round(panel.getBoundingClientRect().top))
      panel.style.setProperty('--assistant-top', `${top}px`)
    }
    fitPanel()
    window.addEventListener('scroll', fitPanel, { passive: true })
    window.addEventListener('resize', fitPanel)
    return () => {
      window.removeEventListener('scroll', fitPanel)
      window.removeEventListener('resize', fitPanel)
    }
  }, [open, narrow])

  const aiReady = Boolean(state?.enabled) && !loadError

  useEffect(() => {
    dismissedSelection.current = null
    clearSelectionUi()
    setDraftProposal(null)
    lastCodeRequestRef.current = null
  }, [lecture, chapter])

  useEffect(() => {
    if (!aiReady) {
      clearSelectionUi()
      return
    }
    let frame = 0
    const readSelection = () => {
      const selection = window.getSelection()
      if (!selection || selection.rangeCount === 0 || selection.isCollapsed) {
        dismissedSelection.current = null
        const current = selectionRef.current
        if (
          current?.kind === 'formula' &&
          current.element?.isConnected &&
          (document.activeElement === current.element || performance.now() - formulaPicked.current < 400)
        ) {
          return
        }
        clearSelectionUi()
        return
      }
      const dismissed = dismissedSelection.current
      if (dismissed) {
        if (
          dismissed.anchorNode === selection.anchorNode &&
          dismissed.anchorOffset === selection.anchorOffset &&
          dismissed.focusNode === selection.focusNode &&
          dismissed.focusOffset === selection.focusOffset
        ) {
          return
        }
        dismissedSelection.current = null
      }
      const range = selection.getRangeAt(0)
      if (!range || range.collapsed) {
        clearSelectionUi()
        return
      }
      const panel = document.querySelector('.reader-shell article.panel') ?? document.body
      const roots = Array.from(panel.querySelectorAll<HTMLElement>('.lecture-md'))
      if (!roots.length) {
        clearSelectionUi()
        return
      }
      const segments = collectSelectionSegments(
        roots as unknown as WalkNode[],
        range as unknown as WalkRange,
      )
      const analysis = analyzeSelectionSegments(segments)
      if (!analysis) {
        clearSelectionUi()
        return
      }
      const rect = range.getBoundingClientRect()
      const rects = range.getClientRects()
      const box = rect.width || rect.height ? rect : rects.length ? rects[rects.length - 1] : rect
      if (!box || (box.width === 0 && box.height === 0)) {
        clearSelectionUi()
        return
      }
      const startElement =
        range.startContainer instanceof Element ? range.startContainer : range.startContainer.parentElement
      updateSelectionUi({
        kind: analysis.kind,
        fragment: analysis.fragment,
        tex: analysis.tex,
        display: analysis.display,
        place: placeForNode(startElement ?? range.startContainer),
        rect: { left: box.left, top: box.top, right: box.right, bottom: box.bottom },
        range,
      })
    }
    const scheduleRead = () => {
      if (frame) return
      frame = window.requestAnimationFrame(() => {
        frame = 0
        readSelection()
      })
    }
    const onSelectionChange = () => {
      if (toolbarPointer.current) return
      scheduleRead()
    }
    const onScrollOrResize = () => {
      const current = selectionRef.current
      if (!current) return
      const node = current.range ?? current.element
      if (!node) return
      try {
        const rect = node.getBoundingClientRect()
        if (rect.width || rect.height) {
          updateSelectionUi({
            ...current,
            rect: { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom },
          })
        }
      } catch {
        clearSelectionUi()
      }
    }
    const onFormulaClick = (event: MouseEvent) => {
      const target =
        event.target instanceof Element
          ? event.target.closest<HTMLElement>('.math-source[data-tex]')
          : null
      if (!target || !target.closest('.lecture-md') || target.closest('.ai-chat')) return
      const active = window.getSelection()
      if (active && !active.isCollapsed && active.toString().trim()) return
      const tex = target.getAttribute('data-tex') || ''
      if (!tex.trim()) return
      const display =
        target.getAttribute('data-math-display') === 'true' ||
        target.classList.contains('math-source-display')
      const rect = target.getBoundingClientRect()
      formulaPicked.current = performance.now()
      updateSelectionUi({
        kind: 'formula',
        fragment: tex,
        tex,
        display,
        place: placeForNode(target),
        rect: { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom },
        element: target,
      })
    }
    const onPointerDown = (event: globalThis.PointerEvent) => {
      const target = event.target instanceof Element ? event.target : null
      if (target?.closest('.lecture-ai-toolbar')) return
      dismissedSelection.current = null
    }
    const onEscape = (event: globalThis.KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || !selectionRef.current || document.querySelector('dialog:modal')) return
      event.preventDefault()
      const formula = selectionRef.current.element
      if (formula instanceof HTMLElement && toolbarRef.current?.contains(document.activeElement)) {
        formula.focus({ preventScroll: true })
      }
      dismissCurrentSelection()
    }
    document.addEventListener('keydown', onEscape)
    document.addEventListener('selectionchange', onSelectionChange)
    document.addEventListener('click', onFormulaClick)
    document.addEventListener('pointerdown', onPointerDown, true)
    window.addEventListener('scroll', onScrollOrResize, { passive: true })
    window.addEventListener('resize', onScrollOrResize)
    return () => {
      if (frame) window.cancelAnimationFrame(frame)
      document.removeEventListener('keydown', onEscape)
      document.removeEventListener('selectionchange', onSelectionChange)
      document.removeEventListener('click', onFormulaClick)
      document.removeEventListener('pointerdown', onPointerDown, true)
      window.removeEventListener('scroll', onScrollOrResize)
      window.removeEventListener('resize', onScrollOrResize)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [aiReady, lecture])

  useLayoutEffect(() => {
    if (!selectionUi || !toolbarRef.current) return
    const node = toolbarRef.current
    const width = node.offsetWidth
    const height = node.offsetHeight
    const margin = 8
    const left = Math.min(
      Math.max(margin, selectionUi.rect.left),
      Math.max(margin, window.innerWidth - width - margin),
    )
    let top = selectionUi.rect.bottom + 8
    if (top + height > window.innerHeight - margin) {
      top = Math.max(margin, selectionUi.rect.top - height - 8)
    }
    setToolbarPos({ left: Math.round(left), top: Math.round(top) })
  }, [selectionUi, narrow, open])

  useEffect(() => {
    if (!focusTick || !open) return
    const frame = window.requestAnimationFrame(() => {
      const field = inputRef.current
      if (!field) return
      field.focus()
      const end = field.value.length
      try {
        field.setSelectionRange(end, end)
      } catch {
        // Selection range is optional for focus.
      }
      fitPromptField(field, 'start')
      field.scrollIntoView({ block: 'nearest' })
    })
    return () => window.cancelAnimationFrame(frame)
  }, [focusTick, open, narrow])

  const profiles = state?.profiles ?? []
  const archiveProfiles = useMemo(
    () => (state?.profiles ?? []).map((item) => ({ id: item.id, identity: item.identity, mode: item.mode })),
    [state?.profiles],
  )
  const selectedProfile = profiles.find((item) => item.id === selectedId)
  const boundCurrent = bound ? profiles.find((item) => item.id === bound.id) : undefined
  const shown: Shown | undefined =
    messages.length > 0 ? (stale && bound ? bound : (boundCurrent ?? bound ?? undefined)) : selectedProfile
  const activeTarget =
    messages.length > 0
      ? profiles.find((item) => bound && item.id === bound.id && item.identity === bound.identity)
      : selectedProfile
  const mode = shown?.mode
  const historyPairs = useMemo(() => buildHistoryPairs(messages), [messages])
  const glossaryCandidates = useMemo(() => {
    const text = [
      input,
      selectionContext && !disabledIds.has(selectionContext.id) ? selectionContext.content : '',
      ...userFragments.filter((item) => !disabledIds.has(item.id)).map((item) => item.content),
    ].join('\n')
    if (!text.trim()) return []
    return relevantTerms([text], lecture + 1, 3).map((term) => ({
      id: `glossary:${term.id}`,
      kind: 'glossary' as const,
      title: term.title,
      source: `Справочник · L${String(term.lecture).padStart(2, '0')} · #course/glossary/${term.id}`,
      content: term.definition,
    }))
  }, [input, selectionContext, userFragments, disabledIds, lecture])
  const budget = shown ? Math.max(0, shown.context_tokens - shown.max_tokens) : 0
  const instruction = state?.instruction ?? ''
  const instructionHash = state?.instruction_hash ?? ''
  const assembly = assembleRequest({
    instruction,
    instructionHash,
    question: input,
    historyPairs,
    selection: selectionContext,
    userFragments,
    glossary: glossaryCandidates,
    disabledIds,
    budget,
  })
  const confirmAssembly = confirm
    ? assembleRequest({
        instruction: confirm.base.instruction,
        instructionHash: confirm.base.instructionHash,
        question: confirm.base.question,
        historyPairs: confirm.base.historyPairs,
        selection: confirm.base.selection,
        userFragments: confirm.base.userFragments,
        glossary: confirm.base.glossary,
        disabledIds: confirm.disabledIds,
        budget: confirm.base.budget,
      })
    : null
  const projectedMessages =
    input.trim() !== '' ? [...assembly.payload.messages, { role: 'user' as const, content: input }] : assembly.payload.messages
  const projectedChars = projectedMessages.reduce((total, message) => total + message.content.length, 0)
  const baseLimitIssue = projectedMessages.some((message) => message.content.length > MAX_MESSAGE_CHARS)
    ? `Одно из сообщений длиннее ${countText(MAX_MESSAGE_CHARS)} символов и не помещается в историю.`
    : projectedMessages.length > MAX_MESSAGES
      ? `Достигнут лимит истории: не более ${MAX_MESSAGES} сообщений.`
      : projectedChars > MAX_TOTAL_CHARS
        ? `Достигнут лимит истории: не более ${countText(MAX_TOTAL_CHARS)} символов.`
        : ''
  const contextChars = assembly.contextIncluded.reduce((total, item) => total + item.content.length, 0)
  const contextLimitIssue =
    assembly.contextIncluded.length > CONTEXT_MAX_ITEMS
      ? `В контексте слишком много фрагментов: не более ${CONTEXT_MAX_ITEMS}.`
      : contextChars > CONTEXT_MAX_TOTAL_CHARS
        ? `Контекст длиннее ${countText(CONTEXT_MAX_TOTAL_CHARS)} символов.`
        : ''
  const limitIssue = baseLimitIssue || contextLimitIssue
  const excludedHistoryIds = new Set<string>()
  for (const entry of assembly.disabledItems) {
    if (entry.kind === 'history') excludedHistoryIds.add(entry.id)
  }
  for (const entry of assembly.budgetExcluded) {
    if (entry.kind === 'history') excludedHistoryIds.add(entry.id)
  }
  const excludedHistoryCount = excludedHistoryIds.size
  const controlsDisabled =
    !state?.enabled || !!stale || !activeTarget || !activeTarget.model.trim() || !!loadError
  const canSend =
    !controlsDisabled && !limitIssue && !assembly.overflow && !!instructionHash && !sending && input.trim() !== ''

  function snapshotFromCurrent(): RequestSnapshot {
    return {
      messages: assembly.payload.messages.map((message) => ({ ...message })),
      question: assembly.payload.question,
      context: assembly.payload.context.map((item) => ({ ...item })),
      instruction_hash: assembly.payload.instruction_hash,
    }
  }

  function addUserFragment() {
    const content = fragmentInput
    if (!content.trim()) return
    const id = `frag:${++fragmentSeq.current}`
    const number = userFragments.length + 1
    setUserFragments((prev) => [
      ...prev,
      {
        id,
        kind: 'fragment',
        title: `Фрагмент пользователя ${number}`,
        source: 'добавлен вручную',
        content,
      },
    ])
    setFragmentInput('')
    setAddingFragment(false)
    setView('chat')
    setFocusTick((value) => value + 1)
  }

  function toggleConfirmId(id: string) {
    const current = confirmRef.current
    if (!current) return
    const next = new Set(current.disabledIds)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    updateConfirm({ ...current, disabledIds: next })
  }

  function submit() {
    if (confirmRef.current || !canSend || !activeTarget || !state) return
    const text = input
    if (!text.trim()) return
    setDraftProposal(null)
    const place: Place = draftPlace ?? { chapter, cell }
    if (activeTarget.mode === 'cloud') {
      updateConfirm({
        base: {
          profile: { ...activeTarget },
          place,
          question: text,
          instruction: state.instruction,
          instructionHash: state.instruction_hash,
          budget,
          historyPairs: historyPairs.map((pair) => ({
            ...pair,
            user: { ...pair.user },
            assistant: { ...pair.assistant },
          })),
          selection: selectionContext ? { ...selectionContext } : null,
          userFragments: userFragments.map((item) => ({ ...item })),
          glossary: glossaryCandidates.map((item) => ({ ...item })),
        },
        disabledIds: new Set(disabledIds),
      })
      return
    }
    void startSend(text, false, { ...activeTarget }, place, snapshotFromCurrent())
  }

  function stop() {
    abortRef.current?.abort()
  }

  function newDialog(keepDraft = false) {
    setView('chat')
    sendVersion.current++
    abortRef.current?.abort()
    abortRef.current = null
    busyRef.current = false
    setSending(false)
    const preferred = boundRef.current?.id || selectedRef.current
    updateBound(null)
    commit(() => [])
    setStale(null)
    setError('')
    updateConfirm(null)
    clearArchiveUi()
    updateArchiveChatId(null)
    setRestoredFromArchive(false)
    dismissedSelection.current = null
    clearSelectionUi()
    setDraftProposal(null)
    if (!keepDraft) {
      replaceInput('')
      setDraftPlace(null)
      clearPreparedContext()
    }
    stick.current = true
    void loadState({ preferId: preferred })
  }

  function cancelCloud() {
    updateConfirm(null)
    setFocusTick((value) => value + 1)
  }

  function confirmCloud() {
    const data = confirm
    if (!data) return
    const currentState = stateRef.current
    const current = currentState?.profiles.find((item) => item.id === data.base.profile.id)
    if (
      !currentState?.enabled ||
      !current ||
      current.identity !== data.base.profile.identity ||
      current.mode !== 'cloud' ||
      currentState.instruction_hash !== data.base.instructionHash
    ) {
      updateConfirm(null)
      setError('Профиль, окно контекста или персонализация изменились. Проверьте черновик и подтвердите отправку снова.')
      return
    }
    const assemblyNow = assembleRequest({
      instruction: data.base.instruction,
      instructionHash: data.base.instructionHash,
      question: data.base.question,
      historyPairs: data.base.historyPairs,
      selection: data.base.selection,
      userFragments: data.base.userFragments,
      glossary: data.base.glossary,
      disabledIds: data.disabledIds,
      budget: data.base.budget,
    })
    if (assemblyNow.overflow) {
      setError(assemblyNow.overflowMessage)
      return
    }
    updateConfirm(null)
    const snapshot: RequestSnapshot = {
      messages: assemblyNow.payload.messages.map((message) => ({ ...message })),
      question: assemblyNow.payload.question,
      context: assemblyNow.payload.context.map((item) => ({ ...item })),
      instruction_hash: assemblyNow.payload.instruction_hash,
    }
    void startSend(data.base.question, true, { ...current }, data.base.place, snapshot)
  }

  async function startSend(
    text: string,
    consent: boolean,
    profile: ProfileState,
    place?: Place,
    snapshot?: RequestSnapshot,
  ) {
    if (busyRef.current) return
    const currentState = stateRef.current
    if (!currentState?.enabled) {
      setError('ИИ-помощник выключен.')
      return
    }
    const current = currentState.profiles.find((item) => item.id === profile.id)
    if (!current || current.identity !== profile.identity) {
      setError('Профиль или его модель изменились. Начните новый диалог.')
      return
    }
    if (!current.model.trim()) {
      setError('В профиле не выбрана модель.')
      return
    }
    if (current.mode === 'cloud' && consent !== true) {
      setError('Подтвердите отправку сообщений в облако.')
      return
    }
    if (!snapshot || snapshot.instruction_hash !== currentState.instruction_hash) {
      setError('Настройки персонализации изменились. Обновите запрос и подтвердите отправку снова.')
      return
    }
    if (messagesRef.current.length > 0) {
      const currentBound = boundRef.current
      if (!currentBound || currentBound.id !== current.id || currentBound.identity !== current.identity) {
        setStale('Профиль или его модель изменились. Начните новый диалог.')
        return
      }
    }
    const version = ++sendVersion.current
    const controller = new AbortController()
    abortRef.current = controller
    busyRef.current = true
    setSending(true)
    setError('')
    setArchiveNotice('')
    stick.current = true
    const userId = `u-${version}`
    const assistantId = `a-${version}`
    if (messagesRef.current.length === 0) {
      const previousBound = boundRef.current
      if (previousBound && (previousBound.id !== current.id || previousBound.identity !== current.identity)) {
        updateArchiveChatId(null)
      }
      updateBound({
        id: current.id,
        name: current.name,
        model: current.model,
        max_tokens: current.max_tokens,
        context_tokens: current.context_tokens,
        mode: current.mode,
        identity: current.identity,
      })
    }
    const newUser: ChatItem = { id: userId, role: 'user', content: text, place }
    const placeholder: ChatItem = {
      id: assistantId,
      role: 'assistant',
      content: '',
      status: 'streaming',
      model: current.model,
      mode: current.mode,
    }
    commit((prev) => [...prev, newUser, placeholder])
    replaceInput('')
    setDraftPlace(null)
    clearPreparedContext()
    const archiveInfo = archiveStateRef.current
    let archiveMeta: ArchiveMeta | null = null
    if (archiveInfo.enabled && archiveInfo.epoch) {
      let chatId = archiveChatIdRef.current
      if (!chatId) {
        chatId = newArchiveId()
        updateArchiveChatId(chatId)
      }
      archiveMeta = {
        chat_id: chatId,
        turn_id: newArchiveId(),
        epoch: archiveInfo.epoch,
      }
    }
    const body = {
      lecture,
      profile_id: current.id,
      identity: current.identity,
      messages: snapshot.messages,
      question: snapshot.question,
      context: snapshot.context,
      instruction_hash: snapshot.instruction_hash,
      place: place
        ? {
            chapter: place.chapter,
            cell: place.cell,
            ...(place.line != null && place.line >= 1 ? { line: place.line } : {}),
          }
        : null,
      ...(archiveMeta ? { archive: archiveMeta } : {}),
      cloud_consent: current.mode === 'cloud' ? consent === true : false,
    }
    let assistantText = ''
    let sawDone = false
    let failure = ''
    let archivedResult: boolean | null = null
    try {
      const response = await fetch('/api/assistant/chat', {
        method: 'POST',
        cache: 'no-store',
        headers: {
          'Content-Type': 'application/json',
          'X-MLStudio': 'ai-settings',
          Accept: 'application/x-ndjson',
        },
        body: JSON.stringify(body),
        signal: controller.signal,
      })
      if (version !== sendVersion.current) return
      if (!response.ok) {
        failure = await detailOf(response)
      } else if (!response.body) {
        failure = 'Сервер не вернул поток ответа.'
      } else {
        const reader = response.body.getReader()
        const decoder = new TextDecoder('utf-8', { fatal: true })
        let buffer = ''
        const handleLine = (line: string) => {
          if (!line.trim() || failure || version !== sendVersion.current) return
          let event: any
          try {
            event = JSON.parse(line)
          } catch {
            failure = 'Сервер вернул некорректный ответ.'
            return
          }
          if (event?.type === 'delta' && typeof event.text === 'string' && event.text) {
            assistantText += event.text
            const chunk = event.text
            commit((prev) =>
              prev.map((item) => (item.id === assistantId ? { ...item, content: item.content + chunk } : item)),
            )
          } else if (event?.type === 'done') {
            sawDone = true
            if (typeof event.archived === 'boolean') archivedResult = event.archived
            if (archiveMeta && event.archived === true) notifyArchive()
          } else if (event?.type === 'error') {
            failure = typeof event.message === 'string' && event.message ? event.message : 'Не удалось получить ответ.'
          }
        }
        try {
          while (version === sendVersion.current) {
            const { done, value } = await reader.read()
            if (done) {
              if (!failure) {
                try {
                  buffer += decoder.decode()
                } catch {
                  failure = 'Сервер вернул текст в неизвестной кодировке.'
                }
                if (!failure && buffer.trim()) handleLine(buffer.trim())
              }
              break
            }
            try {
              buffer += decoder.decode(value, { stream: true })
            } catch {
              failure = 'Сервер вернул текст в неизвестной кодировке.'
              break
            }
            let newline = -1
            while ((newline = buffer.indexOf('\n')) >= 0) {
              const line = buffer.slice(0, newline).replace(/\r$/, '')
              buffer = buffer.slice(newline + 1)
              handleLine(line)
              if (failure) break
            }
            if (failure) break
          }
        } catch {
          if (!controller.signal.aborted && version === sendVersion.current) {
            failure = 'Соединение прервано до завершения ответа.'
          }
        } finally {
          try {
            await reader.cancel()
          } catch {
            // Stream is already closed.
          }
        }
        if (version === sendVersion.current && !failure && !sawDone) {
          failure = 'Соединение прервано до завершения ответа.'
        }
      }
    } catch {
      if (version === sendVersion.current && !controller.signal.aborted) {
        failure = 'Не удалось получить ответ. Проверьте соединение с ML Studio.'
      }
    } finally {
      if (version === sendVersion.current) {
        busyRef.current = false
        abortRef.current = null
        setSending(false)
        const aborted = controller.signal.aborted
        if (failure || aborted) {
          if (assistantText) {
            commit((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? { ...item, status: aborted ? 'stopped' : 'error', error: aborted ? undefined : failure }
                  : item,
              ),
            )
          } else {
            const note = aborted ? 'Отправка остановлена до получения ответа.' : failure
            commit((prev) =>
              prev
                .filter((item) => item.id !== assistantId)
                .map((item) => (item.id === userId ? { ...item, failed: true, error: note } : item)),
            )
          }
        } else if (!assistantText.trim()) {
          const note = 'Модель не вернула видимый ответ.'
          commit((prev) =>
            prev
              .filter((item) => item.id !== assistantId)
              .map((item) => (item.id === userId ? { ...item, failed: true, error: note } : item)),
          )
        } else {
          commit((prev) => prev.map((item) => (item.id === assistantId ? { ...item, status: 'done' } : item)))
          if (archiveMeta && archivedResult === false) {
            setArchiveNotice('Ответ получен, но в архив не сохранён.')
          }
        }
      }
    }
  }

  function resizeStart(event: PointerEvent<HTMLDivElement>) {
    if (narrow) return
    event.preventDefault()
    drag.current = { x: event.clientX, width }
    setResizing(true)
    try {
      event.currentTarget.setPointerCapture(event.pointerId)
    } catch {
      // Pointer capture is optional.
    }
  }
  function resizeMove(event: PointerEvent<HTMLDivElement>) {
    const current = drag.current
    if (!current) return
    setWidth(clampWidth(current.width + (current.x - event.clientX)))
  }
  function resizeEnd(event: PointerEvent<HTMLDivElement>) {
    if (!drag.current) return
    drag.current = null
    setResizing(false)
    try {
      event.currentTarget.releasePointerCapture(event.pointerId)
    } catch {
      // Pointer capture is optional.
    }
  }
  function resizeKey(event: KeyboardEvent<HTMLDivElement>) {
    let next: number | null = null
    if (event.key === 'ArrowLeft') next = width + 24
    else if (event.key === 'ArrowRight') next = width - 24
    else if (event.key === 'Home') next = MIN_WIDTH
    else if (event.key === 'End') next = MAX_WIDTH
    if (next === null) return
    event.preventDefault()
    setWidth(clampWidth(next))
  }
  function onListScroll(event: UIEvent<HTMLDivElement>) {
    const node = event.currentTarget
    stick.current = node.scrollHeight - node.scrollTop - node.clientHeight < 80
  }

  function placeHref(place: Place) {
    const target = place.cell == null ? '' : `/cell-${place.cell}${place.line != null && place.line >= 1 ? `-line-${place.line}` : ''}`
    return `#course/${lecture}/${place.chapter}${target}`
  }

  const hasDialog = messages.length > 0
  const lastQuestion = messages.map((item) => item.role).lastIndexOf('user')
  const currentMessages = lastQuestion < 0 ? [] : messages.slice(lastQuestion)
  const turns = messages.flatMap((item, index) =>
    item.role === 'user'
      ? [{ question: item, answer: messages[index + 1]?.role === 'assistant' ? messages[index + 1] : undefined }]
      : [],
  )
  const activeView = !state?.enabled || loadError ? 'chat' : view
  const activeProfile = profiles.find((item) => item.id === state?.active_id)
  const dialogProfile = hasDialog ? (boundCurrent ?? bound) : selectedProfile
  const profileNote =
    state?.enabled &&
    !loadError &&
    activeView === 'chat' &&
    !stale &&
    !controlsDisabled &&
    activeProfile &&
    dialogProfile &&
    activeProfile.id !== dialogProfile.id
      ? { activeProfile, dialogProfile, empty: !hasDialog }
      : null
  const attached = assembly.contextIncluded.filter((item) => item.kind !== 'glossary')
  const title = chapterTitle.replace(/[.?!]+$/, '')
  const starters = [
    ['Объяснить тему проще', `Объясни тему «${title}» простыми словами. В чём основная идея?`],
    ['Показать пример на Python', `Покажи небольшой пример на Python по теме «${title}» и объясни результат.`],
    ['Проверить мои знания', `Задай мне один вопрос по теме «${title}». Дождись моего ответа, а затем проверь его.`],
  ]

  const panel = (
    <div className="ai-chat-inner" onKeyDown={(event) => {
      if (event.key === 'Escape' && confirm) {
        event.preventDefault()
        event.stopPropagation()
        cancelCloud()
      }
    }}>
      <div className="ai-chat-head">
        <div className="ai-chat-title">
          <Bot size={19} />
          <h2>ИИ-помощник</h2>
        </div>
        <div className="ai-chat-head-actions">
          <button
            type="button"
            className="icon"
            title="Начать новый диалог"
            aria-label="Начать новый диалог"
            disabled={!hasDialog && !sending}
            onClick={() => newDialog()}
          >
            <Plus size={18} />
            <span>Новый диалог</span>
          </button>
          {narrow ? (
            <button
              type="button"
              className="icon"
              title="Закрыть ИИ-помощника"
              aria-label="Закрыть ИИ-помощника"
              onClick={() => setOpen(false)}
            >
              <X size={18} />
            </button>
          ) : (
            <button
              type="button"
              className="icon"
              title="Свернуть ИИ-помощника"
              aria-label="Свернуть ИИ-помощника"
              aria-expanded={true}
              onClick={() => setOpen(false)}
            >
              <PanelRightClose size={18} />
            </button>
          )}
        </div>
      </div>
      {state?.enabled && !loadError && (
        <div className="ai-chat-view-switch" role="group" aria-label="Разделы помощника">
          <button type="button" aria-pressed={activeView === 'chat'} onClick={() => setView('chat')}>
            <MessageCircle size={15} />Диалог
          </button>
          <button type="button" aria-pressed={activeView === 'history'} onClick={() => setView('history')}>
            <History size={15} />История{turns.length > 0 && <span>{turns.length}</span>}
          </button>
          <button type="button" aria-pressed={activeView === 'context'} onClick={() => setView('context')}>
            <Layers size={15} />Контекст{assembly.contextIncluded.length > 0 && <span>{assembly.contextIncluded.length}</span>}
          </button>
        </div>
      )}
      {!!archivePrompt && (
        <div className="ai-chat-alert" role="alert">
          <span>
            В черновике есть вложения ({(selectionContext ? 1 : 0) + userFragments.length}). Продолжение диалога из
            архива сбросит старые вложения; черновик вопроса сохранится.
          </span>
          <div className="ai-draft-conflict-actions">
            <button type="button" className="secondary" onClick={cancelArchivePrompt}>
              Отмена
            </button>
            <button type="button" className="primary" onClick={confirmArchivePrompt}>
              Продолжить
            </button>
          </div>
        </div>
      )}
      {!!archiveError && (
        <div className="ai-chat-alert" role="alert">
          <span>{archiveError.text}</span>
          <div className="ai-draft-conflict-actions">
            {archiveError.offerNew && (
              <button type="button" className="secondary" onClick={() => newDialog(true)}>
                Начать новый диалог
              </button>
            )}
            <button
              type="button"
              className="icon"
              aria-label="Скрыть сообщение"
              onClick={() => setArchiveError(null)}
            >
              <X size={16} />
            </button>
          </div>
        </div>
      )}
      {!!archiveNotice && (
        <div className="ai-chat-notice" role="status">
          <span>{archiveNotice}</span>
          <button type="button" className="secondary" onClick={() => newDialog(true)}>
            Начать новый диалог
          </button>
        </div>
      )}
      {restoredFromArchive && (excludedHistoryCount > 0 || assembly.overflow || !!limitIssue) && (
        <div className="ai-chat-notice" role="alert">
          <span>
            {excludedHistoryCount > 0
              ? `Диалог из архива прочитан полностью, но ${excludedHistoryCount} старых пар сейчас исключены из контекста запроса (лимиты: ${MAX_MESSAGES} сообщений, ${countText(MAX_MESSAGE_CHARS)} символов на сообщение, ${countText(MAX_TOTAL_CHARS)} символов всего; также учитывается бюджет окна). Они остаются в истории и не отправляются; новые пары не урезаются.`
              : 'Запрос из архивного диалога не помещается в лимиты или бюджет окна. Измените контекст или начните новый диалог — черновик сохранится.'}
          </span>
          <button type="button" className="secondary" onClick={() => newDialog(true)}>
            Начать новый диалог
          </button>
        </div>
      )}
      <section className="ai-chat-archive" aria-label="История диалога" hidden={activeView !== 'history'}>
        <ArchiveHistory
          lecture={lecture}
          profiles={archiveProfiles}
          busy={sending || archiveLoading}
          onContinue={(chat: ArchiveDetail, attachments: DraftContextItem[]) => {
            void beginArchiveContinue(chat, attachments, false)
          }}
          onNew={() => newDialog(true)}
          activeId={archiveChatId ?? undefined}
        >
          <p>{turns.length ? 'Раскройте вопрос, чтобы перечитать ответ. Снимите галочку, чтобы исключить эту пару из следующего запроса.' : 'Здесь появятся ваши вопросы и ответы из текущего диалога.'}</p>
          {activeView === 'history' && [...turns].reverse().map(({ question, answer }) => {
            const pair = historyPairs.find((entry) => entry.id === `hist:${question.id}`)
            return (
            <div className="ai-turn" key={question.id}>
            {pair && <input type="checkbox" aria-label={`Включить вопрос в контекст: ${question.content.slice(0, 70)}`}
              checked={!disabledIds.has(pair.id)} onChange={() => toggleDisabled(pair.id)} />}
            <details>
              <summary>{question.content}</summary>
              {pair && assembly.budgetExcluded.some((entry) => entry.id === pair.id) && <small>Не помещается в запрос</small>}
              {question.place && (
                <a className="ai-place-link" href={placeHref(question.place)} onClick={() => narrow && setOpen(false)}>К месту в лекции</a>
              )}
              {question.error && <p>{question.error}</p>}
              {answer?.content && <div className="ai-chat-md"><AssistantMarkdown content={answer.content} /></div>}
              {answer?.content && <CopyButton text={answer.content} label="Скопировать прошлый ответ" />}
              {answer?.status === 'stopped' && <p>Ответ остановлен</p>}
              {answer?.error && <p>{answer.error}</p>}
            </details>
            </div>
            )
          })}
        </ArchiveHistory>
      </section>

      {state?.enabled && activeView === 'chat' && !loadError && (
        <>
          <div className="ai-chat-profile">
            <label>
              <select
                aria-label="Профиль ИИ"
                title={hasDialog ? 'Для смены профиля начните новый диалог' : 'Профиль ИИ'}
                value={shown?.id ?? selectedId}
                disabled={hasDialog || sending || !!confirm || !state.enabled}
                onChange={(event) => updateSelected(event.target.value)}
              >
                {profiles.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            <span className="ai-chat-model" title={shown?.model}>{shown?.model || 'Модель не выбрана'}</span>
            <span className={'ai-mode ' + (mode ?? 'local')}>{mode === 'cloud' ? 'Облако' : 'Локально'}</span>
          </div>
          {profileNote && (
            <p className="ai-chat-profile-note" role="status">
              {profileNote.empty
                ? `Выбран профиль «${profileNote.dialogProfile.name}» (${modelLabel(profileNote.dialogProfile.model)}); в настройках активен «${profileNote.activeProfile.name}» (${modelLabel(profileNote.activeProfile.model)}). Следующий вопрос пойдёт в выбранный профиль; список профилей разблокирован — просто выберите нужный по имени, без нового диалога.`
                : `Следующий вопрос пойдёт в текущий профиль диалога: «${profileNote.dialogProfile.name}» (${modelLabel(profileNote.dialogProfile.model)}). Новый профиль из настроек: «${profileNote.activeProfile.name}» (${modelLabel(profileNote.activeProfile.model)}). Для смены нажмите «Новый диалог» и выберите нужный профиль по имени; автоматической смены нет.`}
            </p>
          )}
        </>
      )}

      {state?.enabled && shown && (
        <section className="ai-context-box" aria-label="Контекст и персонализация запроса" hidden={activeView !== 'context'}>
            <div className="ai-context-body">
              <div className="ai-usage">
                <div><strong>Запрос</strong><span>≈ {countText(assembly.tokenEstimate)} из {countText(budget)} {tokenWord(budget)}</span></div>
                <progress aria-label="Оценка объёма запроса" max={Math.max(budget, 1)} value={assembly.tokenEstimate} />
                <small>Окно контекста: {countText(shown.context_tokens)} · Лимит ответа: {countText(shown.max_tokens)} {tokenWord(shown.max_tokens)}</small>
                <small>Оценка по длине текста, не фактический расход.</small>
              </div>
              {assembly.overflow && (
                <div className="ai-limit-alert" role="alert">
                  {assembly.overflowMessage}
                </div>
              )}
              {assembly.budgetExcluded.length > 0 && (
                <div className="ai-context-excluded" role="status">
                  Исключено из-за бюджета: {assembly.budgetExcluded.map((entry) => excludedLabel(entry.kind, entry.title)).join('; ')}.
                  Уменьшите контекст или отключите менее важные фрагменты; вопрос и выделение не обрезаются.
                </div>
              )}

              {selectionContext && (
                <div className="ai-context-item">
                  <label className="ai-context-check">
                    <input
                      type="checkbox"
                      checked={!disabledIds.has(selectionContext.id)}
                      onChange={() => toggleDisabled(selectionContext.id)}
                    />
                    <b>{selectionContext.title}</b>
                  </label>
                  <small>{selectionContext.source}</small>
                  <textarea
                    aria-label="Выделенный фрагмент контекста"
                    rows={3}
                    maxLength={CONTEXT_MAX_CONTENT_CHARS}
                    value={selectionContext.content}
                    onChange={(event) => {
                      const value = event.target.value
                      setSelectionContext((item) => (item ? { ...item, content: value } : item))
                    }}
                  />
                  <button
                    type="button"
                    className="link ai-context-remove"
                    onClick={() => {
                      setSelectionContext(null)
                      if (!input.trim()) setDraftPlace(null)
                      setDisabledIds((prev) => {
                        const next = new Set(prev)
                        next.delete('selection')
                        return next
                      })
                    }}
                  >
                    Убрать выделение
                  </button>
                </div>
              )}

              <div className="ai-context-group">
                {!!userFragments.length && <b>Мои фрагменты</b>}
                {userFragments.map((item) => (
                  <div className="ai-context-item" key={item.id}>
                    <label className="ai-context-check">
                      <input
                        type="checkbox"
                        checked={!disabledIds.has(item.id)}
                        onChange={() => toggleDisabled(item.id)}
                      />
                      <span>{item.title}</span>
                    </label>
                    <small>{item.source}</small>
                    <textarea
                      aria-label={item.title}
                      rows={2}
                      maxLength={CONTEXT_MAX_CONTENT_CHARS}
                      value={item.content}
                      onChange={(event) => {
                        const value = event.target.value
                        setUserFragments((prev) => prev.map((fragment) => (fragment.id === item.id ? { ...fragment, content: value } : fragment)))
                      }}
                    />
                    <button
                      type="button"
                      className="link ai-context-remove"
                      onClick={() => {
                        setUserFragments((prev) => prev.filter((fragment) => fragment.id !== item.id))
                        setDisabledIds((prev) => {
                          const next = new Set(prev)
                          next.delete(item.id)
                          return next
                        })
                      }}
                    >
                      Убрать фрагмент
                    </button>
                  </div>
                ))}
                {addingFragment ? (
                  <div className="ai-context-add">
                    <textarea
                      aria-label="Новый фрагмент пользователя"
                      autoFocus
                      rows={3}
                      maxLength={CONTEXT_MAX_CONTENT_CHARS}
                      placeholder="Вставьте свой фрагмент…"
                      value={fragmentInput}
                      onChange={(event) => setFragmentInput(event.target.value)}
                    />
                    <div className="ai-context-add-actions">
                      <button type="button" className="secondary" disabled={!fragmentInput.trim()} onClick={addUserFragment}>
                        Добавить
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => {
                          setAddingFragment(false)
                          setFragmentInput('')
                        }}
                      >
                        Отмена
                      </button>
                    </div>
                  </div>
                ) : (
                  <button type="button" className="secondary ai-context-add-btn" onClick={() => setAddingFragment(true)}>
                    Добавить фрагмент
                  </button>
                )}
              </div>

              {!!glossaryCandidates.length && <div className="ai-context-group">
                <b>Определения справочника</b>
                {glossaryCandidates.map((item) => (
                  <div className="ai-context-item" key={item.id}>
                    <label className="ai-context-check">
                      <input
                        type="checkbox"
                        checked={!disabledIds.has(item.id)}
                        onChange={() => toggleDisabled(item.id)}
                      />
                      <span>{item.title}</span>
                    </label>
                    <details className="ai-definition">
                      <summary>Показать определение</summary>
                      <small>{item.source}</small>
                      <pre className="ai-context-content">{item.content}</pre>
                    </details>
                  </div>
                ))}
              </div>}
              {!!historyPairs.length && <button type="button" className="ai-history-link" onClick={() => setView('history')}>
                История в запросе: {assembly.historyPairsIncluded.length} из {historyPairs.length} <ChevronRight size={16} />
              </button>}

              <details className="ai-context-details">
                <summary>Полный запрос и системная инструкция</summary>
                <div className="ai-outbound-preview">
                  {assembly.messages.map((message, index) => (
                    <div className="ai-confirm-msg" key={index}>
                      <b>{outboundRoleLabel(message, index, assembly.messages.length)}</b>
                      <pre>{message.content}</pre>
                    </div>
                  ))}
                </div>
              </details>
              <AISettingsButton />
            </div>
        </section>
      )}
      <section className="ai-chat-workspace-current" aria-label="Текущий вопрос и ответ" hidden={activeView !== 'chat'}>

      {!!stale && (
        <div className="ai-chat-alert" role="alert">
          <span>{stale}</span>
          <button type="button" className="secondary" onClick={() => newDialog(true)}>
            Начать новый диалог
          </button>
        </div>
      )}
      {!!error && (
        <div className="ai-chat-alert" role="alert">
          <span>{error}</span>
          <button type="button" className="icon" aria-label="Скрыть сообщение" onClick={() => setError('')}>
            <X size={16} />
          </button>
        </div>
      )}
      {!!draftProposal && (
        <div className="ai-chat-alert ai-draft-conflict" role="alert">
          <span>В поле уже есть черновик. Заменить его новым черновиком по выбранным данным?</span>
          <div className="ai-draft-conflict-actions">
            <button type="button" className="secondary" onClick={leaveDraft}>
              Оставить черновик
            </button>
            <button type="button" className="primary" onClick={replaceDraft}>
              Заменить
            </button>
          </div>
        </div>
      )}
      {!!loadError && (
        <div className="ai-chat-alert" role="alert">
          <span>{loadError}</span>
          <button type="button" className="secondary" onClick={() => void loadState({ selectActive: true })}>
            Повторить
          </button>
        </div>
      )}
      {!state && !loadError && (
        <p className="ai-chat-notice" role="status">
          Загружаем настройки ИИ…
        </p>
      )}
      {state && !state.enabled && (
        <div className="ai-chat-notice">
          <p>ИИ-помощник выключен. Включите его и сохраните настройки.</p>
          <AISettingsButton />
        </div>
      )}
      {state?.enabled && shown && !shown.model.trim() && !stale && (
        <div className="ai-chat-notice">
          <p>В профиле не выбрана модель. Укажите её в настройках ИИ.</p>
          <AISettingsButton />
        </div>
      )}

      <div
        className="ai-chat-list"
        ref={listRef}
        onScroll={onListScroll}
        aria-label="Сообщения диалога"
        aria-live="off"
      >
        {!messages.length && !controlsDisabled && (
          <div className="ai-chat-empty">
            <Sparkles size={30} aria-hidden="true" />
            <h3>{chapterTitle}</h3>
            <p>Выделите текст в лекции, нажмите на формулу или выберите «ИИ · Ячейка» либо выделение кода.</p>
            {!input.trim() && !selectionContext && !userFragments.length && starters.map(([label, question]) => (
              <button key={label} type="button" onClick={() => {
                replaceInput(question)
                setDraftPlace({ chapter, cell: null })
                setFocusTick((value) => value + 1)
              }}>
                {label}<ChevronRight size={16} />
              </button>
            ))}
          </div>
        )}
        {currentMessages.map((item) =>
          item.role === 'user' ? (
            <div key={item.id} className={'ai-msg user' + (item.failed ? ' failed' : '')}>
              <div className="ai-bubble">{item.content}</div>
              {item.place && (
                <a
                  className="ai-place-link"
                  href={placeHref(item.place)}
                  onClick={() => narrow && setOpen(false)}
                  title={`Перейти к разделу ${item.place.chapter + 1}${item.place.cell != null ? `, ячейка ${item.place.cell}` : ''}${item.place.cell != null && item.place.line != null && item.place.line >= 1 ? `, строка ${item.place.line}` : ''}`}
                >
                  К месту в лекции: раздел {item.place.chapter + 1}
                  {item.place.cell != null ? `, ячейка ${item.place.cell}` : ''}
                  {item.place.cell != null && item.place.line != null && item.place.line >= 1 ? `, строка ${item.place.line}` : ''}
                </a>
              )}
              {item.error && (
                <div className="ai-msg-error" role="alert">
                  {item.error}
                </div>
              )}
            </div>
          ) : (
            <div
              key={item.id}
              className={'ai-msg assistant' + (item.status === 'streaming' ? ' streaming' : '')}
              aria-busy={item.status === 'streaming' || undefined}
            >
              <div className="ai-bubble ai-chat-md">
                {item.content ? (
                  <AssistantMarkdown content={item.content} />
                ) : item.status === 'streaming' ? (
                  <span className="ai-typing" role="status">
                    Печатает…
                  </span>
                ) : null}
              </div>
              {item.content && (
                <div className="ai-msg-foot">
                  <CopyButton text={item.content} label="Скопировать ответ" />
                  {item.status === 'stopped' && <span className="ai-msg-note">Ответ остановлен</span>}
                </div>
              )}
              {item.error && (
                <div className="ai-msg-error" role="alert">
                  {item.error}
                </div>
              )}
            </div>
          ),
        )}
      </div>

      {confirm && confirmAssembly ? cloudPreview(confirm, confirmAssembly) : state?.enabled && !loadError && <form
        className="ai-chat-form"
        onSubmit={(event) => {
          event.preventDefault()
          submit()
        }}
      >
        <label className="ai-sr" htmlFor={`ai-chat-input-${lecture}`}>
          Вопрос ИИ-помощнику
        </label>
        {!!attached.length && (
          <button className="ai-attached" type="button" onClick={() => setView('context')}>
            <Paperclip size={14} />
            <span>{attached[0].title} · {attached[0].content.slice(0, 85)}</span>
            {attached.length > 1 && <b>+{attached.length - 1}</b>}
            <ChevronRight size={14} />
          </button>
        )}
        {(assembly.overflow || !!assembly.budgetExcluded.length) && (
          <button className="ai-budget-warning" type="button" onClick={() => setView('context')}>
            {assembly.overflow ? 'Запрос слишком большой' : `Не вошло в запрос: ${assembly.budgetExcluded.length}`} · Проверить контекст
          </button>
        )}
        <textarea
          ref={inputRef}
          id={`ai-chat-input-${lecture}`}
          rows={2}
          maxLength={MAX_MESSAGE_CHARS}
          value={input}
          disabled={controlsDisabled || !state}
          placeholder={hasDialog ? 'Задайте уточняющий вопрос…' : 'Задайте вопрос по лекции…'}
          title="Enter — отправить, Shift+Enter — новая строка"
          onChange={(event) => {
            const value = event.target.value
            setInput(value)
            if (draftProposal) setDraftProposal(null)
            if (!value.trim() && !selectionContext) setDraftPlace(null)
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              submit()
            }
          }}
        />
        {!!limitIssue && (
          <div className="ai-limit-alert" role="alert">
            <span>{limitIssue} Начните новый диалог, чтобы продолжить; черновик сохранится.</span>
            <button type="button" className="secondary" onClick={() => newDialog(true)}>
              Начать новый диалог
            </button>
          </div>
        )}
        <div className="ai-chat-form-row">
          <button type="button" className="ai-attach-btn" title="Добавить текст или код" aria-label="Добавить фрагмент" onClick={() => {
            setView('context')
            setAddingFragment(true)
          }}><Paperclip size={17} /></button>
          <button type="button" className="ai-token-btn" onClick={() => setView('context')}
            title="Примерный размер запроса и доступный объём ввода. Открыть контекст">
            <span className={assembly.overflow ? 'over' : ''} style={{ backgroundImage: `conic-gradient(currentColor ${Math.min(100, 100 * assembly.tokenEstimate / Math.max(1, budget))}%, #e6e7f1 0)` }} />
            ≈ {countText(assembly.tokenEstimate)} / {countText(budget)} ток.
          </button>
          {input.length >= MAX_MESSAGE_CHARS * .9 && <small>{input.length} / {MAX_MESSAGE_CHARS}</small>}
          {sending ? (
            <button type="button" className="secondary ai-stop" onClick={stop} aria-label="Остановить ответ">
              <Square size={14} fill="currentColor" />
              Остановить
            </button>
          ) : (
            <button type="submit" className="primary ai-send" disabled={!canSend} aria-label="Отправить сообщение"
              title={mode === 'cloud' ? 'Проверить перед отправкой в облако' : 'Отправить сообщение'}>
              <ArrowUp size={19} />
            </button>
          )}
        </div>
      </form>}
      </section>
    </div>
  )

  function cloudPreview({ base, disabledIds }: ConfirmData, preview: ReturnType<typeof assembleRequest>) {
    const options = [
      ...(base.selection ? [base.selection] : []),
      ...base.userFragments,
      ...base.glossary.map(({ id, title }) => ({ id, title: `Справочник: ${title}` })),
      ...base.historyPairs.map(({ id, user }) => ({ id, title: `История: ${user.content.slice(0, 70)}${user.content.length > 70 ? '…' : ''}` })),
    ]
    const definitions = preview.contextIncluded.filter((item) => item.kind === 'glossary').length
    const fragments = preview.contextIncluded.length - definitions
    const summary = [
      fragments && `Фрагменты: ${fragments}`,
      definitions && `Справочник: ${definitions}`,
      preview.historyPairsIncluded.length && `История: ${preview.historyPairsIncluded.length}`,
    ].filter(Boolean).join(' · ')
    return (
      <section className="ai-confirm" aria-labelledby="ai-confirm-title">
        <div className="ai-confirm-head">
          <Cloud size={17} />
          <strong id="ai-confirm-title">Отправить в {base.profile.name}?</strong>
          <small aria-live="polite">≈ {countText(preview.tokenEstimate)} ток.</small>
        </div>
        <div className="ai-confirm-body">
          <div className="ai-confirm-question">{base.question}</div>
          <details>
            <summary>
              <ChevronRight size={15} />Что отправится
              {summary && <small>{summary}</small>}
            </summary>
            {options.length > 0 && (
              <div className="ai-confirm-context" role="group" aria-label="Необязательные фрагменты контекста">
                {options.map(({ id, title }) => (
                  <label className="ai-context-check" key={id}>
                    <input type="checkbox" checked={!disabledIds.has(id)} onChange={() => toggleConfirmId(id)} />
                    <span>{title}</span>
                  </label>
                ))}
              </div>
            )}
            {preview.budgetExcluded.length > 0 && (
              <div className="ai-context-excluded" role="status">
                Не вошло в запрос: {preview.budgetExcluded.map((entry) => excludedLabel(entry.kind, entry.title)).join('; ')}.
              </div>
            )}
            <div className="ai-confirm-list" role="group" aria-label="Текст, отправляемый в облако">
              {preview.messages.map((message, index) => (
                <div key={index} className="ai-confirm-msg">
                  <b>{outboundRoleLabel(message, index, preview.messages.length)}</b>
                  <pre>{message.content}</pre>
                </div>
              ))}
            </div>
          </details>
        </div>
        {preview.overflow && <div className="ai-limit-alert" role="alert">Запрос слишком большой. Уберите лишние фрагменты.</div>}
        <div className="ai-confirm-actions">
          <button type="button" className="secondary" autoFocus onClick={cancelCloud}>Отмена</button>
          <button type="button" className="primary" disabled={preview.overflow} onClick={confirmCloud}>
            Отправить в облако
          </button>
        </div>
      </section>
    )
  }

  const selectionToolbar =
    selectionUi && aiReady ? (
      <div
        ref={toolbarRef}
        className="lecture-ai-toolbar"
        role="toolbar"
        aria-label={selectionUi.kind === 'formula' ? 'ИИ: действия с формулой' : 'ИИ: действия с выделенным текстом'}
        style={toolbarPos ?? { left: selectionUi.rect.left, top: selectionUi.rect.bottom + 8 }}
        onPointerDown={() => {
          toolbarPointer.current = true
          window.setTimeout(() => {
            toolbarPointer.current = false
          }, 450)
        }}
        onMouseDown={(event) => event.preventDefault()}
      >
          <span className="lecture-ai-toolbar-title" aria-hidden="true">
            <Sparkles size={15} />ИИ
          </span>
          {presetsFor(selectionUi.kind).map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="secondary"
              title={preset.question}
              onClick={() => prepareSelection(selectionUi, preset.question, false)}
            >
              {preset.label}
            </button>
          ))}
          <button
            type="button"
            className="primary"
            title="Подготовить черновик со своим вопросом"
            onClick={() => prepareSelection(selectionUi, '', true)}
          >
            Свой вопрос
          </button>
      </div>
    ) : null

  if (narrow) {
    return (
      <>
        {!open && (
          <button
            type="button"
            className="ai-chat-fab"
            aria-label="Открыть ИИ-помощника"
            aria-expanded={false}
            onClick={() => setOpen(true)}
          >
            <Bot size={18} />
            ИИ-помощник
          </button>
        )}
        <dialog
          ref={mobileDialog}
          className="ai-chat-mobile"
          aria-label="ИИ-помощник"
          onCancel={(event) => {
            event.preventDefault()
            if (confirm) cancelCloud()
            else setOpen(false)
          }}
          onClose={() => setOpen(false)}
        >
          {open && panel}
        </dialog>
        {selectionToolbar}
      </>
    )
  }

  if (!open) {
    return (
      <>
        <aside className="ai-chat-rail" aria-label="ИИ-помощник">
          <button
            type="button"
            className="ai-chat-rail-btn"
            aria-label="Открыть ИИ-помощника"
            aria-expanded={false}
            title="Открыть ИИ-помощника"
            onClick={() => setOpen(true)}
          >
            <PanelRightOpen size={18} />
            <span>ИИ-помощник</span>
          </button>
        </aside>
        {selectionToolbar}
      </>
    )
  }

  return (
    <>
      <aside
        ref={desktopPanel}
        className={'ai-chat' + (resizing ? ' resizing' : '')}
        aria-label="ИИ-помощник"
        style={{ width }}
      >
        <div
          className="ai-chat-resizer"
          role="separator"
          aria-orientation="vertical"
          aria-label="Изменить ширину панели ИИ-помощника"
          aria-valuemin={MIN_WIDTH}
          aria-valuemax={MAX_WIDTH}
          aria-valuenow={width}
          tabIndex={0}
          title="Потяните, чтобы изменить ширину; работают стрелки клавиатуры"
          onPointerDown={resizeStart}
          onPointerMove={resizeMove}
          onPointerUp={resizeEnd}
          onPointerCancel={resizeEnd}
          onKeyDown={resizeKey}
        >
          <span aria-hidden="true" />
        </div>
        {panel}
      </aside>
      {selectionToolbar}
    </>
  )
}
