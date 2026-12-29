// AI-04 contextual menus for code cells, editor selections and the caret.
// All menus are custom (not native <select>), keyboard accessible and render
// their floating parts in a portal so lecture containers cannot clip them.
import {
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from 'react'
import { createPortal } from 'react-dom'
import {
  BookOpen,
  ChevronDown,
  FlaskConical,
  GitCompareArrows,
  ListOrdered,
  MessageCircleQuestion,
  MoreHorizontal,
  Rows3,
  Sparkles,
  SquareFunction,
  type LucideIcon,
} from 'lucide-react'
import './codeAiMenus.css'

export type CodeAiCellAction = 'explain' | 'steps' | 'experiment' | 'changes' | 'custom'
export type CodeAiSelectionAction =
  | 'explain'
  | 'parameters'
  | 'example'
  | 'experiment'
  | 'custom'
  | 'line'
  | 'group'
  | 'function'
export type CodeAiCursorAction = 'line' | 'group' | 'function'

// ---------------------------------------------------------------------------
// Shared dropdown (cell menu + cursor menu with extra options)
// ---------------------------------------------------------------------------

type MenuItemEntry<T extends string> = {
  action: T
  label: string
  icon?: LucideIcon
  hint?: string
  accent?: boolean
}
type MenuSeparatorEntry = { type: 'separator'; key: string }
type MenuEntry<T extends string> = MenuItemEntry<T> | MenuSeparatorEntry

type AiDropdownMenuProps<T extends string> = {
  wrapperClassName?: string
  triggerClassName?: string
  menuClassName?: string
  menuLabel: string
  triggerLabel?: string
  triggerTitle?: string
  icon?: ReactNode
  children: ReactNode
  chevron?: boolean
  align?: 'left' | 'right'
  disabled?: boolean
  entries: MenuEntry<T>[]
  onSelect: (action: T) => void
}

function isSeparator<T extends string>(entry: MenuEntry<T>): entry is MenuSeparatorEntry {
  return 'type' in entry && entry.type === 'separator'
}

function AiDropdownMenu<T extends string>({
  wrapperClassName,
  triggerClassName,
  menuClassName,
  menuLabel,
  triggerLabel,
  triggerTitle,
  icon,
  children,
  chevron = true,
  align = 'left',
  disabled = false,
  entries,
  onSelect,
}: AiDropdownMenuProps<T>) {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([])
  const menuId = useId()

  const items = useMemo(
    () => entries.filter((entry): entry is MenuItemEntry<T> => !isSeparator(entry)),
    [entries],
  )
  const itemsRef = useRef(items)
  itemsRef.current = items
  const onSelectRef = useRef(onSelect)
  onSelectRef.current = onSelect

  useEffect(() => {
    if (disabled) setOpen(false)
  }, [disabled])

  useEffect(() => {
    if (!open) return
    const node = itemRefs.current[Math.min(active, Math.max(0, items.length - 1))]
    node?.focus({ preventScroll: true })
  }, [open, active, items.length])

  // Fixed positioning in a portal: clamped to the viewport, flipped above the
  // trigger when there is no room below, and kept attached on scroll/resize.
  useLayoutEffect(() => {
    if (!open) {
      setPos(null)
      return
    }
    let frame = 0
    const place = () => {
      const trigger = triggerRef.current
      const menu = menuRef.current
      if (!trigger || !menu) return
      const rect = trigger.getBoundingClientRect()
      const menuWidth = menu.offsetWidth
      const menuHeight = menu.offsetHeight
      const margin = 8
      const gap = 6
      const viewportWidth = window.innerWidth
      const viewportHeight = window.innerHeight
      let left = align === 'right' ? rect.right - menuWidth : rect.left
      left = Math.min(Math.max(margin, left), Math.max(margin, viewportWidth - margin - menuWidth))
      let top = rect.bottom + gap
      if (top + menuHeight > viewportHeight - margin) {
        const above = rect.top - menuHeight - gap
        top = above >= margin ? above : Math.max(margin, viewportHeight - margin - menuHeight)
      }
      const next = { left: Math.round(left), top: Math.round(top) }
      setPos((prev) => (prev && prev.left === next.left && prev.top === next.top ? prev : next))
    }
    place()
    const schedule = () => {
      if (frame) return
      frame = window.requestAnimationFrame(() => {
        frame = 0
        place()
      })
    }
    window.addEventListener('scroll', schedule, true)
    window.addEventListener('resize', schedule)
    window.visualViewport?.addEventListener('resize', schedule)
    window.visualViewport?.addEventListener('scroll', schedule)
    let observer: ResizeObserver | undefined
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(schedule)
      if (menuRef.current) observer.observe(menuRef.current)
      if (triggerRef.current) observer.observe(triggerRef.current)
    }
    return () => {
      if (frame) window.cancelAnimationFrame(frame)
      window.removeEventListener('scroll', schedule, true)
      window.removeEventListener('resize', schedule)
      window.visualViewport?.removeEventListener('resize', schedule)
      window.visualViewport?.removeEventListener('scroll', schedule)
      observer?.disconnect()
    }
  }, [open, align, entries])

  useEffect(() => {
    if (!open) return
    const outside = (target: Node | null | undefined) =>
      !!target &&
      !rootRef.current?.contains(target) &&
      !menuRef.current?.contains(target)
    const onPointerDown = (event: PointerEvent) => {
      if (outside(event.target as Node | null)) setOpen(false)
    }
    const onFocusIn = (event: FocusEvent) => {
      if (outside(event.target as Node | null)) setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown, true)
    document.addEventListener('focusin', onFocusIn)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown, true)
      document.removeEventListener('focusin', onFocusIn)
    }
  }, [open])

  function choose(action: T) {
    setOpen(false)
    onSelectRef.current(action)
  }

  function handleKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key === 'Escape') {
      if (!open) return
      event.preventDefault()
      event.stopPropagation()
      setOpen(false)
      triggerRef.current?.focus()
      return
    }
    const target = event.target as Node | null
    const fromTrigger = target === triggerRef.current
    const inMenu = !!target && !!menuRef.current?.contains(target)
    if (!open) {
      if (fromTrigger && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
        event.preventDefault()
        if (disabled || !itemsRef.current.length) return
        setActive(event.key === 'ArrowDown' ? 0 : itemsRef.current.length - 1)
        setOpen(true)
      }
      return
    }
    if (event.key === 'Tab') {
      setOpen(false)
      return
    }
    if (!inMenu && !fromTrigger) return
    const count = Math.max(1, itemsRef.current.length)
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActive((value) => (value + 1) % count)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActive((value) => (value - 1 + count) % count)
    } else if (event.key === 'Home') {
      event.preventDefault()
      setActive(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      setActive(count - 1)
    }
  }

  function handleBlur(event: React.FocusEvent<HTMLDivElement>) {
    if (!open) return
    const next = event.relatedTarget as Node | null
    if (!next || (!rootRef.current?.contains(next) && !menuRef.current?.contains(next))) {
      setOpen(false)
    }
  }

  let itemIndex = 0
  const dropdown = open
    ? createPortal(
        <div
          ref={menuRef}
          id={menuId}
          className={'code-ai-dropdown' + (menuClassName ? ` ${menuClassName}` : '')}
          role="menu"
          aria-label={menuLabel}
          style={{
            left: pos?.left ?? 0,
            top: pos?.top ?? 0,
            visibility: pos ? 'visible' : 'hidden',
          }}
        >
          {entries.map((entry, entryKey) => {
            if (isSeparator(entry)) {
              return <div key={entry.key} className="code-ai-separator" role="separator" />
            }
            const index = itemIndex++
            const Icon = entry.icon
            return (
              <button
                key={entry.action}
                ref={(node) => {
                  itemRefs.current[index] = node
                }}
                type="button"
                role="menuitem"
                tabIndex={index === active ? 0 : -1}
                className={'code-ai-item' + (entry.accent ? ' code-ai-item-accent' : '')}
                title={entry.hint ?? entry.label}
                onClick={() => choose(entry.action)}
              >
                {Icon && <Icon size={15} aria-hidden="true" />}
                <span className="code-ai-item-label">{entry.label}</span>
              </button>
            )
          })}
        </div>,
        document.body,
      )
    : null

  return (
    <div
      ref={rootRef}
      className={'code-ai-dropdown-root' + (wrapperClassName ? ` ${wrapperClassName}` : '')}
      onKeyDown={handleKeyDown}
      onBlur={handleBlur}
    >
      <button
        ref={triggerRef}
        type="button"
        className={'code-ai-trigger' + (triggerClassName ? ` ${triggerClassName}` : '')}
        disabled={disabled}
        aria-label={triggerLabel}
        title={triggerTitle}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => {
          if (disabled) return
          if (open) setOpen(false)
          else {
            setActive(0)
            setOpen(true)
          }
        }}
      >
        {icon}
        <span className="code-ai-trigger-label">{children}</span>
        {chevron && <ChevronDown size={14} aria-hidden="true" className="code-ai-chevron" />}
      </button>
      {dropdown}
    </div>
  )
}

// ---------------------------------------------------------------------------
// 1. Cell menu: «ИИ · Ячейка» (replaces the old native select in .live-tools)
// ---------------------------------------------------------------------------

export function CodeAiCellMenu({
  edited,
  disabled,
  onAsk,
}: {
  edited: boolean
  disabled: boolean
  onAsk: (action: CodeAiCellAction) => void
}) {
  // `disabled` means the current code is empty. An edited cell can still be
  // compared with the original even after its code was cleared completely, so
  // in that case keep the trigger available with only «Сравнить с оригиналом».
  const onlyChanges = disabled && edited
  const triggerDisabled = disabled && !edited
  const entries = useMemo<MenuEntry<CodeAiCellAction>[]>(() => {
    if (onlyChanges) {
      return [
        {
          action: 'changes',
          label: 'Сравнить с оригиналом',
          hint: 'отличия пустой ячейки от исходного кода курса',
          icon: GitCompareArrows,
        },
      ]
    }
    const list: MenuEntry<CodeAiCellAction>[] = [
      {
        action: 'explain',
        label: 'Объяснить весь код',
        hint: 'что делает ячейка, её синтаксис и параметры',
        icon: BookOpen,
      },
      {
        action: 'steps',
        label: 'Разобрать по шагам',
        hint: 'что происходит на каждом шаге и какие получаются значения',
        icon: ListOrdered,
      },
      {
        action: 'experiment',
        label: 'Что можно изменить?',
        hint: 'идеи эксперимента только текстом, без запуска кода',
        icon: FlaskConical,
      },
    ]
    if (edited) {
      list.push({
        action: 'changes',
        label: 'Сравнить с оригиналом',
        hint: 'отличия текущего кода от исходного кода курса',
        icon: GitCompareArrows,
      })
    }
    list.push({ type: 'separator', key: 'custom' })
    list.push({
      action: 'custom',
      label: 'Свой вопрос',
      hint: 'черновик с контекстом ячейки и пустым полем для вашего вопроса',
      icon: MessageCircleQuestion,
      accent: true,
    })
    return list
  }, [edited, onlyChanges])

  return (
    <AiDropdownMenu<CodeAiCellAction>
      wrapperClassName="code-ai-cell"
      triggerClassName="code-ai-cell-trigger"
      menuClassName="code-ai-cell-dropdown"
      menuLabel={onlyChanges ? 'ИИ: сравнить с оригиналом' : 'ИИ: действия с ячейкой'}
      triggerTitle={onlyChanges ? 'Сравнить пустую ячейку с исходным кодом курса' : 'ИИ-помощник по коду этой ячейки'}
      icon={<Sparkles size={15} aria-hidden="true" />}
      align="right"
      disabled={triggerDisabled}
      entries={entries}
      onSelect={onAsk}
    >
      ИИ · Ячейка
    </AiDropdownMenu>
  )
}

// ---------------------------------------------------------------------------
// 3. Cursor menu: compact «Строка N», dropdown only when extra variants exist
// ---------------------------------------------------------------------------

export function CodeAiCursorMenu({
  line,
  groupLabel,
  functionLabel,
  onAsk,
}: {
  /** 1-based line number of the caret. */
  line: number
  groupLabel?: string
  functionLabel?: string
  onAsk: (action: CodeAiCursorAction) => void
}) {
  const entries = useMemo<MenuEntry<CodeAiCursorAction>[]>(() => {
    const list: MenuEntry<CodeAiCursorAction>[] = [
      { action: 'line', label: `Строка ${line}`, icon: Rows3 },
    ]
    if (groupLabel) list.push({ action: 'group', label: groupLabel, icon: ListOrdered })
    if (functionLabel) list.push({ action: 'function', label: functionLabel, icon: SquareFunction })
    return list
  }, [line, groupLabel, functionLabel])

  if (!Number.isFinite(line) || line < 1) return null
  const extras = Boolean(groupLabel || functionLabel)

  if (!extras) {
    return (
      <button
        type="button"
        className="code-ai-trigger code-ai-cursor-trigger"
        onClick={() => onAsk('line')}
        title={`Спросить ИИ о строке ${line}`}
        aria-label={`Спросить ИИ о строке ${line}`}
      >
        <Sparkles size={14} aria-hidden="true" />
        <span className="code-ai-trigger-label">Строка {line}</span>
      </button>
    )
  }

  return (
    <AiDropdownMenu<CodeAiCursorAction>
      wrapperClassName="code-ai-cursor"
      triggerClassName="code-ai-cursor-trigger"
      menuClassName="code-ai-cursor-dropdown"
      menuLabel={`ИИ: действия со строкой ${line}`}
      triggerTitle={`Спросить ИИ о строке ${line}, группе строк или функции`}
      icon={<Sparkles size={14} aria-hidden="true" />}
      entries={entries}
      onSelect={onAsk}
    >
      Строка {line}
    </AiDropdownMenu>
  )
}

// ---------------------------------------------------------------------------
// 2. Selection menu: floating toolbar near the exact textarea selection
// ---------------------------------------------------------------------------

type Rect = { left: number; top: number; right: number; bottom: number }

function getTextarea(editorId: string): HTMLTextAreaElement | null {
  if (typeof document === 'undefined') return null
  const element = document.getElementById(editorId)
  return element instanceof HTMLTextAreaElement ? element : null
}

function selectedFromCode(code: string, start: number, end: number) {
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return ''
  if (code.length >= end) return code.slice(start, end)
  // Tolerate callers that pass only the selected fragment as `code`.
  if (code.length === end - start) return code
  return ''
}

function px(value: string) {
  const parsed = Number.parseFloat(value)
  return Number.isFinite(parsed) ? parsed : 0
}

/**
 * Measures the exact selection rectangle inside a textarea using an offscreen
 * mirror with copied layout styles. Works with wrapping, wrap="off", scrolling,
 * padding, borders and tab size, without depending on DOM selection rectangles
 * (textareas do not expose them). Returns viewport coordinates clipped to the
 * visible part of the textarea, or null when the selection is not visible.
 */
function measureSelectionAnchor(field: HTMLTextAreaElement, start: number, end: number): Rect | null {
  const source = field.value
  if (start < 0 || end > source.length || end <= start) return null
  const selected = source.slice(start, end)
  if (!selected.trim()) return null
  const fieldRect = field.getBoundingClientRect()
  if (!field.isConnected || field.getClientRects().length === 0 || fieldRect.width <= 0 || fieldRect.height <= 0) {
    return null
  }
  const cs = window.getComputedStyle(field)
  if (cs.visibility === 'hidden' || cs.display === 'none') return null

  const mirror = document.createElement('div')
  mirror.setAttribute('aria-hidden', 'true')
  const style = mirror.style
  style.position = 'fixed'
  style.left = '-100000px'
  style.top = '0'
  style.zIndex = '-1'
  style.visibility = 'hidden'
  style.pointerEvents = 'none'
  style.margin = '0'
  style.boxSizing = 'content-box'
  style.overflow = 'hidden'
  style.height = 'auto'
  style.minHeight = '0'
  style.maxWidth = 'none'
  style.maxHeight = 'none'
  const borderTop = px(cs.borderTopWidth)
  const borderRight = px(cs.borderRightWidth)
  const borderBottom = px(cs.borderBottomWidth)
  const borderLeft = px(cs.borderLeftWidth)
  const padLeft = px(cs.paddingLeft)
  const padRight = px(cs.paddingRight)
  // clientWidth excludes borders and scrollbars: mirror the real text column.
  style.width = `${Math.max(0, field.clientWidth - padLeft - padRight)}px`
  style.paddingTop = cs.paddingTop
  style.paddingRight = cs.paddingRight
  style.paddingBottom = cs.paddingBottom
  style.paddingLeft = cs.paddingLeft
  style.borderStyle = 'solid'
  style.borderColor = 'transparent'
  style.borderWidth = `${borderTop}px ${borderRight}px ${borderBottom}px ${borderLeft}px`
  style.fontFamily = cs.fontFamily
  style.fontSize = cs.fontSize
  style.fontWeight = cs.fontWeight
  style.fontStyle = cs.fontStyle
  style.fontVariant = cs.fontVariant
  style.lineHeight = cs.lineHeight
  style.letterSpacing = cs.letterSpacing
  style.wordSpacing = cs.wordSpacing
  style.textTransform = cs.textTransform
  style.textIndent = cs.textIndent
  style.textAlign = cs.textAlign
  style.direction = cs.direction
  style.tabSize = cs.tabSize
  const noWrap = field.wrap === 'off' || cs.whiteSpace === 'pre' || cs.whiteSpace === 'nowrap'
  style.whiteSpace = noWrap ? 'pre' : cs.whiteSpace
  style.overflowWrap = noWrap ? 'normal' : cs.overflowWrap
  style.wordBreak = noWrap ? 'normal' : cs.wordBreak
  style.fontKerning = cs.fontKerning
  style.fontFeatureSettings = cs.fontFeatureSettings
  style.textRendering = cs.textRendering
  style.unicodeBidi = cs.unicodeBidi

  mirror.appendChild(document.createTextNode(source.slice(0, start)))
  const startMark = document.createElement('span')
  startMark.textContent = '\u200b'
  mirror.appendChild(startMark)
  const selectedSpan = document.createElement('span')
  selectedSpan.textContent = selected
  mirror.appendChild(selectedSpan)
  const endMark = document.createElement('span')
  endMark.textContent = '\u200b'
  mirror.appendChild(endMark)
  mirror.appendChild(document.createTextNode(source.slice(end)))
  document.body.appendChild(mirror)
  try {
    const mirrorRect = mirror.getBoundingClientRect()
    let left = Infinity
    let top = Infinity
    let right = -Infinity
    let bottom = -Infinity
    const add = (rect: DOMRect) => {
      if (!rect || (rect.width === 0 && rect.height === 0)) return
      left = Math.min(left, rect.left)
      top = Math.min(top, rect.top)
      right = Math.max(right, rect.right)
      bottom = Math.max(bottom, rect.bottom)
    }
    const selectionRects = Array.from(selectedSpan.getClientRects())
    for (const rect of selectionRects) add(rect)
    if (!selectionRects.length) add(selectedSpan.getBoundingClientRect())
    if (!Number.isFinite(left) || !Number.isFinite(top)) return null
    // Selection of only whitespace around line breaks still has an anchor.
    if (right <= left || bottom <= top) add(startMark.getBoundingClientRect())
    if (!Number.isFinite(left) || right <= left || bottom <= top) return null

    const dx = fieldRect.left - mirrorRect.left - field.scrollLeft
    const dy = fieldRect.top - mirrorRect.top - field.scrollTop
    const viewport: Rect = { left: left + dx, top: top + dy, right: right + dx, bottom: bottom + dy }
    const visibleLeft = Math.max(viewport.left, fieldRect.left)
    const visibleRight = Math.min(viewport.right, fieldRect.right)
    const visibleTop = Math.max(viewport.top, fieldRect.top)
    const visibleBottom = Math.min(viewport.bottom, fieldRect.bottom)
    if (visibleRight - visibleLeft < 1 || visibleBottom - visibleTop < 1) return null
    return { left: visibleLeft, top: visibleTop, right: visibleRight, bottom: visibleBottom }
  } finally {
    mirror.remove()
  }
}

const SELECTION_ITEMS: Array<{
  action: Exclude<CodeAiSelectionAction, 'custom' | 'line' | 'group' | 'function'>
  label: string
  title: string
}> = [
  { action: 'explain', label: 'Объяснить', title: 'Объяснить выделенный фрагмент: синтаксис, параметры и смысл' },
  { action: 'parameters', label: 'Параметры', title: 'Разобрать параметры и аргументы выделенного фрагмента' },
  { action: 'example', label: 'Пример', title: 'Показать пример использования выделенного фрагмента' },
  { action: 'experiment', label: 'Что изменить?', title: 'Что можно изменить в выделенном фрагменте и зачем' },
]

export function CodeAiSelectionMenu({
  editorId,
  start,
  end,
  code,
  line,
  groupLabel,
  functionLabel,
  onAsk,
}: {
  editorId: string
  start: number
  end: number
  /** Current editor code (or the exact selected fragment) for validation. */
  code: string
  /** 1-based starting line of the selection. */
  line: number
  groupLabel?: string
  functionLabel?: string
  onAsk: (action: CodeAiSelectionAction) => void
}) {
  const selected = selectedFromCode(code, start, end)
  const validSelection = selected.trim() !== ''
  const rangeKey = `${editorId}:${start}:${end}`
  const lineNumber = Number.isFinite(line) && line > 0 ? Math.trunc(line) : 1
  const [engaged, setEngaged] = useState(() => {
    const field = getTextarea(editorId)
    return !!field && document.activeElement === field
  })
  const [pointerDown, setPointerDown] = useState(false)
  const [dismissedRange, setDismissedRange] = useState<string | null>(null)
  const [moreOpen, setMoreOpen] = useState(false)
  const [coords, setCoords] = useState<{ left: number; top: number } | null>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const moreId = useId()
  const rangeKeyRef = useRef(rangeKey)
  rangeKeyRef.current = rangeKey
  const onAskRef = useRef(onAsk)
  onAskRef.current = onAsk
  const startRef = useRef(start)
  startRef.current = start
  const endRef = useRef(end)
  endRef.current = end
  const editorIdRef = useRef(editorId)
  editorIdRef.current = editorId

  const open = validSelection && engaged && !pointerDown && dismissedRange !== rangeKey
  const visible = open && coords !== null

  // A new selection (or a cleared one) is a new interaction: reopen and reset
  // secondary row. Escape/blur dismissal applies only to the old range.
  useEffect(() => {
    setDismissedRange(null)
    setMoreOpen(false)
  }, [rangeKey, validSelection])

  // Editor focus/blur and menu focus tracking. Menu buttons use mousedown
  // preventDefault so mouse clicks keep the textarea focused and selected.
  useEffect(() => {
    const field = getTextarea(editorId)
    if (!field) return
    if (document.activeElement === field) setEngaged(true)
    const onFieldBlur = (event: FocusEvent) => {
      const next = event.relatedTarget as Node | null
      if (next && menuRef.current?.contains(next)) return
      setEngaged(false)
      setDismissedRange(rangeKeyRef.current)
    }
    const onFocusIn = (event: FocusEvent) => {
      const target = event.target as Node | null
      if (!target) return
      if (target === field || menuRef.current?.contains(target)) {
        setEngaged(true)
        return
      }
      setEngaged((was) => {
        if (was) setDismissedRange(rangeKeyRef.current)
        return false
      })
    }
    field.addEventListener('blur', onFieldBlur)
    document.addEventListener('focusin', onFocusIn)
    return () => {
      field.removeEventListener('blur', onFieldBlur)
      document.removeEventListener('focusin', onFocusIn)
    }
  }, [editorId])

  // Pointer and window lifecycle: dragging/selecting is never obstructed, the
  // menu is hidden while the pointer is down inside the editor and returns
  // after release for the new selection. Clicking anywhere outside closes it.
  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null
      if (!target) return
      if (menuRef.current?.contains(target)) return
      const field = getTextarea(editorIdRef.current)
      if (field && (target === field || field.contains(target))) {
        // A fresh pointer interaction in the textarea (drag, caret, scrollbar):
        // keep quiet until release, then reopen only for a real selection.
        setDismissedRange(null)
        setPointerDown(true)
        return
      }
      setDismissedRange(rangeKeyRef.current)
    }
    const onPointerUp = () => setPointerDown(false)
    const closeOnBlur = () => {
      setDismissedRange(rangeKeyRef.current)
      setEngaged(false)
      setPointerDown(false)
    }
    const onVisibility = () => {
      if (document.hidden) closeOnBlur()
    }
    document.addEventListener('pointerdown', onPointerDown, true)
    document.addEventListener('pointerup', onPointerUp, true)
    document.addEventListener('pointercancel', onPointerUp, true)
    document.addEventListener('visibilitychange', onVisibility)
    window.addEventListener('blur', closeOnBlur)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown, true)
      document.removeEventListener('pointerup', onPointerUp, true)
      document.removeEventListener('pointercancel', onPointerUp, true)
      document.removeEventListener('visibilitychange', onVisibility)
      window.removeEventListener('blur', closeOnBlur)
    }
  }, [])

  // Escape hides the menu without touching the textarea selection.
  useEffect(() => {
    if (!visible) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      event.preventDefault()
      event.stopImmediatePropagation()
      setDismissedRange(rangeKeyRef.current)
      const active = document.activeElement
      if (menuRef.current?.contains(active)) {
        const field = getTextarea(editorIdRef.current)
        if (field) {
          const from = startRef.current
          const to = endRef.current
          const restorable = from >= 0 && to <= field.value.length && from < to
          if (restorable) {
            try {
              field.setSelectionRange(from, to)
            } catch {
              // Selection range is optional for focus.
            }
          }
          field.focus({ preventScroll: true })
          if (restorable) {
            try {
              field.setSelectionRange(from, to)
            } catch {
              // Selection range is optional for focus.
            }
          }
        }
      }
    }
    document.addEventListener('keydown', onKeyDown, true)
    return () => document.removeEventListener('keydown', onKeyDown, true)
  }, [visible])

  // Shift+F10 / ContextMenu focuses the floating menu for keyboard users.
  useEffect(() => {
    if (!visible) return
    const field = getTextarea(editorId)
    if (!field) return
    const onFieldKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return
      const menuKey = (event.key === 'F10' && event.shiftKey) || event.key === 'ContextMenu'
      if (!menuKey) return
      event.preventDefault()
      event.stopPropagation()
      const first = menuRef.current?.querySelector<HTMLButtonElement>('.code-ai-selection-item')
      first?.focus({ preventScroll: true })
    }
    field.addEventListener('keydown', onFieldKeyDown, true)
    return () => field.removeEventListener('keydown', onFieldKeyDown, true)
  }, [visible, editorId])

  // Exact geometry from the textarea mirror, recalculated on scrolling,
  // resizing, wrapping or menu growth. Missing/hidden/stale editors hide it.
  useLayoutEffect(() => {
    if (!open) {
      setCoords((prev) => (prev === null ? prev : null))
      return
    }
    let frame = 0
    const update = () => {
      const field = getTextarea(editorId)
      const menu = menuRef.current
      if (!field || !menu || !field.isConnected) {
        setCoords(null)
        return
      }
      // Hide when the editor is no longer the focused control (tab switch,
      // removal of an editor, or programmatic focus elsewhere). Keyboard users
      // may move focus into the menu itself.
      const active = document.activeElement
      if (active !== field && !(active && menu.contains(active))) {
        setCoords(null)
        return
      }
      // Never show for an outdated prop range (e.g. old selection after tab
      // switch or a DOM selection that has already collapsed).
      if (field.selectionStart !== start || field.selectionEnd !== end) {
        setCoords(null)
        return
      }
      const anchor = measureSelectionAnchor(field, start, end)
      if (!anchor) {
        setCoords(null)
        return
      }
      const menuWidth = menu.offsetWidth
      const menuHeight = menu.offsetHeight
      const margin = 8
      const gap = 8
      const viewportWidth = window.innerWidth
      const viewportHeight = window.innerHeight
      let left = anchor.left
      left = Math.min(Math.max(margin, left), Math.max(margin, viewportWidth - margin - menuWidth))
      let top = anchor.bottom + gap
      if (top + menuHeight > viewportHeight - margin) {
        const above = anchor.top - menuHeight - gap
        top = above >= margin ? above : Math.max(margin, viewportHeight - margin - menuHeight)
      }
      const next = { left: Math.round(left), top: Math.round(top) }
      setCoords((prev) => (prev && prev.left === next.left && prev.top === next.top ? prev : next))
    }
    update()
    const schedule = () => {
      if (frame) return
      frame = window.requestAnimationFrame(() => {
        frame = 0
        update()
      })
    }
    window.addEventListener('scroll', schedule, true)
    window.addEventListener('resize', schedule)
    window.visualViewport?.addEventListener('resize', schedule)
    window.visualViewport?.addEventListener('scroll', schedule)
    const field = getTextarea(editorId)
    field?.addEventListener('scroll', schedule)
    let observer: ResizeObserver | undefined
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(schedule)
      if (field) observer.observe(field)
      if (menuRef.current) observer.observe(menuRef.current)
    }
    return () => {
      if (frame) window.cancelAnimationFrame(frame)
      window.removeEventListener('scroll', schedule, true)
      window.removeEventListener('resize', schedule)
      window.visualViewport?.removeEventListener('resize', schedule)
      window.visualViewport?.removeEventListener('scroll', schedule)
      field?.removeEventListener('scroll', schedule)
      observer?.disconnect()
    }
  }, [open, editorId, start, end, code, lineNumber, groupLabel, functionLabel, moreOpen])

  if (!validSelection) return null

  function choose(action: CodeAiSelectionAction) {
    setMoreOpen(false)
    setDismissedRange(rangeKeyRef.current)
    onAskRef.current(action)
  }

  function handleMenuKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (!['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return
    const menu = menuRef.current
    if (!menu?.contains(document.activeElement)) return
    const buttons = Array.from(menu.querySelectorAll<HTMLButtonElement>('.code-ai-selection-item'))
    if (!buttons.length) return
    const current = buttons.indexOf(document.activeElement as HTMLButtonElement)
    if (current < 0) return
    event.preventDefault()
    let next = current
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = (current + 1) % buttons.length
    else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = (current - 1 + buttons.length) % buttons.length
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = buttons.length - 1
    buttons[next]?.focus({ preventScroll: true })
  }

  function handleMenuBlur(event: React.FocusEvent<HTMLDivElement>) {
    const next = event.relatedTarget as Node | null
    const field = getTextarea(editorId)
    if (next && menuRef.current?.contains(next)) return
    if (next && field && (next === field || field.contains(next))) return
    setEngaged(false)
    setDismissedRange(rangeKeyRef.current)
  }

  const secondary: Array<{ action: CodeAiSelectionAction; label: string; icon: LucideIcon }> = [
    { action: 'line', label: `Строка ${lineNumber}`, icon: Rows3 },
  ]
  if (groupLabel) secondary.push({ action: 'group', label: groupLabel, icon: ListOrdered })
  if (functionLabel) secondary.push({ action: 'function', label: functionLabel, icon: SquareFunction })

  const menu = createPortal(
    <div
      ref={menuRef}
      className="code-ai-selection"
      role="toolbar"
      aria-label={`ИИ: действия с выделенным кодом, строка ${lineNumber}`}
      aria-hidden={coords ? undefined : true}
      style={{
        left: coords?.left ?? 0,
        top: coords?.top ?? 0,
        visibility: coords ? 'visible' : 'hidden',
      }}
      onMouseDown={(event) => event.preventDefault()}
      onKeyDown={handleMenuKeyDown}
      onBlur={handleMenuBlur}
    >
      <div className="code-ai-selection-row">
        <span className="code-ai-selection-title" aria-hidden="true">
          <Sparkles size={15} />
          ИИ
        </span>
        {SELECTION_ITEMS.map((item) => (
          <button
            key={item.action}
            type="button"
            className="code-ai-selection-item"
            title={item.title}
            onClick={() => choose(item.action)}
          >
            {item.label}
          </button>
        ))}
        <button
          type="button"
          className="code-ai-selection-item code-ai-selection-accent"
          title="Подготовить черновик со своим вопросом к выделенному коду"
          onClick={() => choose('custom')}
        >
          Свой вопрос
        </button>
        <button
          type="button"
          className="code-ai-selection-item code-ai-selection-more-toggle"
          aria-haspopup="true"
          aria-expanded={moreOpen}
          aria-controls={moreId}
          aria-label={`Другие варианты: строка ${lineNumber}${groupLabel ? `, ${groupLabel}` : ''}${functionLabel ? `, ${functionLabel}` : ''}`}
          title="Другие варианты: строка, группа строк или функция"
          onClick={() => setMoreOpen((value) => !value)}
        >
          <MoreHorizontal size={16} aria-hidden="true" />
        </button>
      </div>
      {moreOpen && (
        <div id={moreId} className="code-ai-selection-row code-ai-selection-secondary" role="group" aria-label="Другие варианты">
          {secondary.map((item) => {
            const Icon = item.icon
            return (
              <button
                key={item.action}
                type="button"
                className="code-ai-selection-item"
                title={item.label}
                onClick={() => choose(item.action)}
              >
                <Icon size={13} aria-hidden="true" />
                {item.label}
              </button>
            )
          })}
        </div>
      )}
    </div>,
    document.body,
  )

  return open ? menu : null
}
