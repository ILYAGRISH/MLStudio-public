import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { tokenizePython } from './pythonHighlight'
import { CodeAiSelectionMenu } from './CodeAiMenus'
import type { Explanation } from './StaticCode'

// Geometry shared with liveLecture.css. The editor input (textarea) and the
// highlighted overlay must use identical font metrics, padding and tab size so
// the transparent textarea caret/selection line up with the rendered tokens.
export const CODE_FONT_SIZE = 14
export const CODE_LINE_HEIGHT = 14 * 1.55
export const CODE_PADDING = 15
export const CODE_GUTTER_PADDING = 54

export type LineHelpEntry = {
  group: Explanation
  originalLine: number
  start: number
  end: number
}

export type SelectionMenuAction =
  | 'explain'
  | 'parameters'
  | 'example'
  | 'experiment'
  | 'custom'
  | 'line'
  | 'group'
  | 'function'

export type SelectionMenuData = {
  start: number
  end: number
  line: number
  groupLabel?: string
  functionLabel?: string
  onAsk: (action: SelectionMenuAction) => void
}

export function codeEditorId(cellId: number) {
  return `cell-${cellId}-editor`
}

export function codeLineTop(line: number, scrollTop: number) {
  return CODE_PADDING + line * CODE_LINE_HEIGHT - scrollTop
}

type Props = {
  cellId: number
  code: string
  label: string
  lines: string[]
  lineHelp: Map<number, LineHelpEntry>
  selectedLine: number | undefined
  onSelectLine: (line: number | undefined) => void
  onChange: (value: string, field: HTMLTextAreaElement) => void
  onCursor: (field: HTMLTextAreaElement) => void
  onRun?: () => void
  selectionMenu?: SelectionMenuData | null
}

export function LiveCodeEditor({
  cellId,
  code,
  label,
  lines,
  lineHelp,
  selectedLine,
  onSelectLine,
  onChange,
  onCursor,
  onRun,
  selectionMenu,
}: Props) {
  const editorId = codeEditorId(cellId)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const highlightRef = useRef<HTMLElement>(null)
  const numbersRef = useRef<HTMLDivElement>(null)
  const bandRef = useRef<HTMLDivElement>(null)
  const scrollRef = useRef({ top: 0, left: 0 })
  const selectedRef = useRef(selectedLine)
  selectedRef.current = selectedLine

  const tokens = useMemo(() => tokenizePython(code), [code])

  // Keep the overlay text, gutter and line highlight in sync with the native
  // textarea scroll position on both axes. Called from scroll events and after
  // renders/resizes so programmatic caret scrolling is reflected as well.
  function applyScroll(top: number, left: number) {
    scrollRef.current = { top, left }
    if (highlightRef.current) {
      highlightRef.current.style.transform = `translate(${-left}px, ${-top}px)`
    }
    const numbers = numbersRef.current
    if (numbers && Math.abs(numbers.scrollTop - top) > 0.5) numbers.scrollTop = top
    const line = selectedRef.current
    if (bandRef.current && line != null) {
      bandRef.current.style.top = `${codeLineTop(line, top)}px`
    }
  }

  function syncFromTextarea() {
    const field = textareaRef.current
    if (field) applyScroll(field.scrollTop, field.scrollLeft)
  }

  // After every render (typing, Tab, undo, selection change) and once after
  // mount, restore alignment. This also handles the textarea auto-scrolling
  // when the browser follows the caret.
  useLayoutEffect(() => {
    syncFromTextarea()
  })

  // Vertical resize (CSS resize: vertical) and container width changes move
  // the textarea edges; the overlay is absolutely inset, so only the clamped
  // scroll offsets need refreshing.
  useEffect(() => {
    const field = textareaRef.current
    if (!field) return
    const refresh = () => syncFromTextarea()
    window.addEventListener('resize', refresh)
    let observer: ResizeObserver | undefined
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(refresh)
      observer.observe(field)
    }
    return () => {
      window.removeEventListener('resize', refresh)
      observer?.disconnect()
    }
  }, [])

  return (
    <div className="live-editor live-code-editor live-annotated">
      <div className="live-code-surface">
        <div className="live-line-band-layer" aria-hidden="true">
          {selectedLine != null && selectedLine >= 0 && selectedLine < lines.length && (
            <div
              className="live-line-band"
              ref={bandRef}
              style={{ top: `${codeLineTop(selectedLine, scrollRef.current.top)}px` }}
            />
          )}
        </div>
        <pre className="live-highlight" aria-hidden="true">
          <code
            ref={highlightRef}
            style={{
              transform: `translate(${-scrollRef.current.left}px, ${-scrollRef.current.top}px)`,
            }}
          >
            {tokens.map((token, index) => (
              <span key={index} className={token.kind === 'plain' ? undefined : `live-token-${token.kind}`}>
                {token.text}
              </span>
            ))}
          </code>
        </pre>
        <div className="live-line-numbers" ref={numbersRef}>
          <div className="live-line-list">
            {lines.map((_, i) =>
              lineHelp.has(i) ? (
                <button
                  key={i}
                  id={`cell-${cellId}-line-${i + 1}`}
                  type="button"
                  aria-label={`Объяснить строку ${i + 1}`}
                  aria-expanded={selectedLine === i}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => onSelectLine(selectedLine === i ? undefined : i)}
                >
                  {i + 1}
                </button>
              ) : (
                <span key={i} id={`cell-${cellId}-line-${i + 1}`}>
                  {i + 1}
                </span>
              ),
            )}
          </div>
        </div>
        <textarea
          ref={textareaRef}
          id={editorId}
          className="live-code-input"
          aria-label={label}
          spellCheck={false}
          wrap="off"
          rows={Math.min(26, Math.max(3, lines.length + 1))}
          value={code}
          onScroll={syncFromTextarea}
          onSelect={(event) => onCursor(event.currentTarget)}
          onKeyUp={(event) => onCursor(event.currentTarget)}
          onClick={(event) => onCursor(event.currentTarget)}
          onFocus={(event) => onCursor(event.currentTarget)}
          onChange={(event) => {
            onChange(event.target.value, event.target)
            onCursor(event.target)
          }}
          onKeyDown={(event) => {
            if (onRun && event.ctrlKey && event.key === 'Enter') {
              event.preventDefault()
              onRun()
            }
            if (event.key === 'Tab' && !event.shiftKey) {
              event.preventDefault()
              const input = event.currentTarget
              input.setRangeText('    ', input.selectionStart, input.selectionEnd, 'end')
              onChange(input.value, input)
              onCursor(input)
            }
          }}
        />
      </div>
      {selectionMenu && (
        <CodeAiSelectionMenu
          editorId={editorId}
          start={selectionMenu.start}
          end={selectionMenu.end}
          code={code}
          line={selectionMenu.line}
          groupLabel={selectionMenu.groupLabel}
          functionLabel={selectionMenu.functionLabel}
          onAsk={selectionMenu.onAsk}
        />
      )}
    </div>
  )
}
