// Extraction of a user-selected lecture fragment for AI-03.
// Kept DOM-agnostic so the same traversal can be covered by Node regression tests.
export type SelectionPlace = { chapter: number; cell: number | null; line?: number | null }
export type SelectionKind = 'text' | 'formula'

export type SelectionPreset = { id: string; label: string; question: string }

export const TEXT_PRESETS: SelectionPreset[] = [
  { id: 'simple', label: 'Объяснить проще', question: 'Объясни этот фрагмент проще, коротко и понятно.' },
  { id: 'detailed', label: 'Подробнее', question: 'Объясни этот фрагмент подробнее и глубже.' },
  { id: 'example', label: 'Пример', question: 'Приведи понятный пример к этому фрагменту.' },
  {
    id: 'math',
    label: 'Математика',
    question: 'Разбери этот фрагмент математически: обозначения, смысл и ключевые шаги.',
  },
]

export const FORMULA_PRESETS: SelectionPreset[] = [
  {
    id: 'notation',
    label: 'Обозначения',
    question: 'Объясни обозначения в этой формуле: что означает каждая переменная, индекс и оператор.',
  },
  {
    id: 'derive',
    label: 'Вывод',
    question: 'Выведи эту формулу, если это уместно, или объясни, откуда она следует.',
  },
  { id: 'geometry', label: 'Геометрия', question: 'Дай геометрическую интерпретацию этой формулы.' },
  { id: 'numeric', label: 'Численный пример', question: 'Покажи численный пример с этой формулой.' },
  { id: 'python', label: 'Python', question: 'Покажи, как эта формула реализуется в Python.' },
]

export function presetsFor(kind: SelectionKind) {
  return kind === 'formula' ? FORMULA_PRESETS : TEXT_PRESETS
}

export type SelectionSegment =
  | { type: 'text'; value: string }
  | { type: 'formula'; tex: string; display: boolean }
  | { type: 'break'; block: boolean }

export type SelectionAnalysis = {
  fragment: string
  kind: SelectionKind
  tex?: string
  display?: boolean
}

export type WalkNode = {
  nodeType: number
  tagName?: string
  data?: string
  nodeValue?: string | null
  childNodes?: ArrayLike<WalkNode>
  getAttribute?: (name: string) => string | null
}

export type WalkRange = {
  startContainer: WalkNode
  startOffset: number
  endContainer: WalkNode
  endOffset: number
  intersectsNode: (node: WalkNode) => boolean
}

const EXCLUDED_TAGS = new Set([
  'PRE',
  'CODE',
  'KBD',
  'SAMP',
  'TEXTAREA',
  'INPUT',
  'SELECT',
  'SCRIPT',
  'STYLE',
  'NOSCRIPT',
  'IMG',
  'SVG',
  'MATH',
  'TEMPLATE',
  'BUTTON',
])
const BLOCK_TAGS = new Set([
  'P',
  'DIV',
  'LI',
  'UL',
  'OL',
  'H1',
  'H2',
  'H3',
  'H4',
  'H5',
  'H6',
  'BLOCKQUOTE',
  'TABLE',
  'THEAD',
  'TBODY',
  'TR',
  'TD',
  'TH',
  'SECTION',
  'FIGURE',
  'FIGCAPTION',
  'DL',
  'DT',
  'DD',
  'HR',
])
const EXCLUDED_CLASSES = new Set([
  'ai-chat',
  'ai-chat-inner',
  'lecture-ai-toolbar',
  'live-cell',
  'live-static',
  'live-bar',
  'live-editor',
  'live-tools',
  'output',
  'notebook-output',
  'output-tools',
  'gallery',
  'chapter-images',
  'course-credit',
  'katex',
  'katex-mathml',
])

function attr(node: WalkNode, name: string) {
  const value = node.getAttribute?.(name)
  return typeof value === 'string' ? value : ''
}

function classTokens(node: WalkNode) {
  return attr(node, 'class').split(/\s+/).filter(Boolean)
}

export function isExcludedElement(tagName: string, className: string, ariaHidden = '') {
  const tag = tagName.toUpperCase()
  if (ariaHidden === 'true' || EXCLUDED_TAGS.has(tag)) return true
  return className.split(/\s+/).some((name) => EXCLUDED_CLASSES.has(name))
}

function formulaOf(node: WalkNode): { tex: string; display: boolean } | null {
  if (!classTokens(node).includes('math-source')) return null
  const tex = attr(node, 'data-tex')
  if (!tex.trim()) return null
  const display = attr(node, 'data-math-display') === 'true' || classTokens(node).includes('math-source-display')
  return { tex, display }
}

function selectedText(node: WalkNode, range: WalkRange) {
  if (!range.intersectsNode(node)) return ''
  const text = typeof node.data === 'string' ? node.data : (node.nodeValue ?? '')
  let start = 0
  let end = text.length
  if (node === range.startContainer) start = Math.max(0, Math.min(text.length, range.startOffset))
  if (node === range.endContainer) end = Math.max(0, Math.min(text.length, range.endOffset))
  return start < end ? text.slice(start, end) : ''
}

function walk(node: WalkNode, range: WalkRange, out: SelectionSegment[]): boolean {
  if (node.nodeType === 3) {
    const value = selectedText(node, range)
    if (!value) return false
    out.push({ type: 'text', value })
    return true
  }
  if (node.nodeType !== 1) return false
  const tag = (node.tagName || '').toUpperCase()
  const formula = formulaOf(node)
  if (formula) {
    if (!range.intersectsNode(node)) return false
    out.push({ type: 'formula', tex: formula.tex, display: formula.display })
    return true
  }
  if (isExcludedElement(tag, attr(node, 'class'), attr(node, 'aria-hidden'))) return false
  if (tag === 'BR') {
    if (!range.intersectsNode(node)) return false
    out.push({ type: 'break', block: false })
    return true
  }
  const children = node.childNodes
  const block = BLOCK_TAGS.has(tag)
  const before = out.length
  let any = false
  if (children) {
    for (let i = 0; i < children.length; i++) {
      if (walk(children[i], range, out)) any = true
    }
  }
  if (block && any) {
    out.splice(before, 0, { type: 'break', block: true })
    out.push({ type: 'break', block: true })
  }
  return any
}

export function collectSelectionSegments(roots: ArrayLike<WalkNode>, range: WalkRange) {
  const out: SelectionSegment[] = []
  for (let i = 0; i < roots.length; i++) walk(roots[i], range, out)
  return out
}

export function composeFragment(segments: SelectionSegment[]) {
  let out = ''
  const pushBreak = (block: boolean) => {
    if (!out) return
    out = out.replace(/[ \t]+$/, '')
    if (!out) return
    if (block) {
      out = out.replace(/\n+$/, '') + '\n\n'
    } else if (!out.endsWith('\n')) {
      out += '\n'
    }
  }
  for (const segment of segments) {
    if (segment.type === 'break') {
      pushBreak(segment.block)
    } else if (segment.type === 'text') {
      let value = segment.value.replace(/[ \t\r\n]+/g, ' ')
      if ((out.endsWith(' ') || out.endsWith('\n')) && value.startsWith(' ')) value = value.slice(1)
      out += value
    } else if (segment.display) {
      pushBreak(true)
      out += `$$\n${segment.tex}\n$$`
      pushBreak(true)
    } else {
      out += `$${segment.tex}$`
    }
  }
  return out.replace(/^[\s\u00a0]+|[\s\u00a0]+$/g, '')
}

export function analyzeSelectionSegments(segments: SelectionSegment[]): SelectionAnalysis | null {
  const meaningful = segments.filter(
    (segment) => segment.type !== 'break' && (segment.type !== 'text' || segment.value.trim() !== ''),
  )
  if (!meaningful.length) return null
  const fragment = composeFragment(segments)
  if (!fragment.trim()) return null
  const first = meaningful[0]
  if (meaningful.length === 1 && first.type === 'formula') {
    return { fragment, kind: 'formula', tex: first.tex, display: first.display }
  }
  return { fragment, kind: 'text' }
}

export function selectionFragmentText(selection: { fragment: string; kind: SelectionKind; tex?: string; display?: boolean }) {
  return selection.kind === 'formula' && selection.tex != null
    ? selection.display
      ? `$$\n${selection.tex}\n$$`
      : `$${selection.tex}$`
    : selection.fragment
}

export function buildSelectionDraft(
  selection: { fragment: string; kind: SelectionKind; tex?: string; display?: boolean },
  question: string,
) {
  return `Фрагмент:\n${selectionFragmentText(selection)}\n\nВопрос: ${question}`
}
