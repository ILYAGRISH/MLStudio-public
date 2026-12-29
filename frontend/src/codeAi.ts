// Pure helpers for AI-04 «Код и результаты».
// Kept DOM-agnostic so the extraction, function boundaries and draft limits
// can be covered by Node regression checks and reused by the UI.
import type { DraftContextItem } from './aiContext'

export type CodePlace = { chapter: number; cell: number | null }

export type DraftOutcome =
  | { ok: true; draft: string; question?: string; context?: DraftContextItem[] }
  | { ok: false; error: string }

export const MAX_MESSAGE_CHARS = 8000
export const DIFF_CONTEXT = 2

export function lectureLabel(lecture: number) {
  return `L${String(lecture + 1).padStart(2, '0')}`
}

export function codeFence(code: string, language = 'python') {
  let longest = 0
  for (const match of code.matchAll(/`+/g)) longest = Math.max(longest, match[0].length)
  const fence = '`'.repeat(Math.max(3, longest + 1))
  return `${fence}${language}\n${code}\n${fence}`
}

function tooLarge(length: number, hint: string) {
  return {
    ok: false as const,
    error:
      `Не удалось подготовить черновик: выбранные данные занимают ${length.toLocaleString('ru-RU')} символов ` +
      `при лимите сообщения ${MAX_MESSAGE_CHARS.toLocaleString('ru-RU')}. Данные не обрезаны и не отправлены. ` +
      `Сузьте выбор: ${hint}`,
  }
}

function finalizeDraft(
  parts: string[],
  hint: string,
  structured?: { question: string; context: DraftContextItem[] },
): DraftOutcome {
  const draft = parts.join('\n\n')
  if (draft.length > MAX_MESSAGE_CHARS) return tooLarge(draft.length, hint)
  return structured ? { ok: true, draft, question: structured.question, context: structured.context } : { ok: true, draft }
}

function lineSpan(start: number, end: number) {
  return start === end ? `строка ${start + 1}` : `строки ${start + 1}–${end + 1}`
}

function codeStatus(edited: boolean, readOnly = false) {
  if (readOnly) return 'read-only пример, исходный текст'
  return edited
    ? 'текущий код редактора; отличается от исходного кода курса'
    : 'исходный код курса; совпадает с текущим кодом редактора'
}

export type SourceScope = 'line' | 'selection' | 'group' | 'function' | 'cell'

export type SourceDraftInput = {
  lecture: number
  chapter: number
  cell: number | null
  scope: SourceScope
  code: string
  startLine: number
  endLine: number
  edited: boolean
  readOnly?: boolean
  functionName?: string
  question?: string
}

const DEFAULT_CODE_QUESTION =
  'Объясни этот фрагмент кода: синтаксис, параметры и смысл. Если видишь возможную ошибку или полезный эксперимент, предложи исправление или эксперимент только текстом. Не изменяй и не запускай код.'

export function sourceQuestion(scope: SourceScope, functionName?: string) {
  if (scope === 'function') {
    return `Объясни функцию ${functionName ? `\`${functionName}\` ` : ''}целиком: синтаксис, параметры, тело и результат. Если видишь возможную ошибку или полезный эксперимент, предложи исправление или эксперимент только текстом. Не изменяй и не запускай код.`
  }
  if (scope === 'cell') {
    return `Разбери эту ячейку целиком: что делает код, его синтаксис и параметры. Если видишь возможную ошибку или полезный эксперимент, предложи исправление или эксперимент только текстом. Не изменяй и не запускай код.`
  }
  if (scope === 'group') {
    return `Подробно объясни эту команду: синтаксис, параметры и смысл. Если уместно, предложи эксперимент только текстом. Не изменяй и не запускай код.`
  }
  return DEFAULT_CODE_QUESTION
}

// ---------------------------------------------------------------------------
// Editable preset questions (AI-04 contextual menus)
// ---------------------------------------------------------------------------

export type CodePreset =
  | 'explain'
  | 'steps'
  | 'experiment'
  | 'parameters'
  | 'example'
  | 'custom'
  | 'detail'

const CODE_PRESET_QUESTIONS: Record<Exclude<CodePreset, 'custom'>, string> = {
  explain:
    'Объясни этот код: что он делает, его синтаксис, параметры и смысл. Если видишь ошибку или полезный эксперимент, предложи исправление только текстом. Не изменяй и не запускай код.',
  steps:
    'Разбери этот код по шагам: что происходит на каждом шаге и какие получаются промежуточные значения. Не изменяй и не запускай код.',
  experiment:
    'Что можно изменить в этом коде и как это повлияет на результат? Предложи эксперимент только текстом. Не изменяй и не запускай код.',
  parameters:
    'Объясни параметры и аргументы этого кода: что означает каждый, какие значения используются и как их менять. Не изменяй и не запускай код.',
  example:
    'Покажи понятный пример использования этого кода с конкретными значениями и ожидаемым результатом. Не изменяй и не запускай код.',
  detail:
    'Подробнее объясни эту команду: синтаксис, параметры, смысл и результат. Не изменяй и не запускай код.',
}

const QUESTION_MARKER = '\n\nВопрос: '

/**
 * Replaces only the editable trailing question of a successful code draft,
 * keeping its header, code fence, source and structured context intact.
 * Failed outcomes are returned as-is (original refusal/limit error).
 * `custom` returns an empty question so the chat can focus an empty input
 * with the draft context attached, like "Свой вопрос" for lecture text.
 */
export function withCodePreset(outcome: DraftOutcome, preset: CodePreset): DraftOutcome {
  if (!outcome.ok) return outcome
  const question = preset === 'custom' ? '' : CODE_PRESET_QUESTIONS[preset]
  if (question === undefined) return outcome
  const markerIndex = outcome.draft.lastIndexOf(QUESTION_MARKER)
  const body = markerIndex >= 0 ? outcome.draft.slice(0, markerIndex) : outcome.draft.replace(/\s+$/, '')
  const draft = `${body}${QUESTION_MARKER}${question}`
  if (draft.length > MAX_MESSAGE_CHARS) {
    return tooLarge(draft.length, 'выберите более короткий фрагмент или сократите свой вопрос.')
  }
  return { ...outcome, draft, question }
}

export function buildSourceDraft(input: SourceDraftInput): DraftOutcome {
  const { lecture, cell, scope, code, startLine, endLine, edited, readOnly } = input
  const label = lectureLabel(lecture)
  const scopeText =
    scope === 'cell'
      ? `ячейка целиком, ${lineSpan(startLine, endLine)}`
      : scope === 'function'
        ? `функция${input.functionName ? ` ${input.functionName}` : ''}, ${lineSpan(startLine, endLine)}`
        : scope === 'group'
          ? `команда, ${lineSpan(startLine, endLine)}`
          : scope === 'selection'
            ? `выделение в редакторе, ${lineSpan(startLine, endLine)}`
            : lineSpan(startLine, endLine)
  const where = cell == null ? `${label}` : `${label}, ячейка ${cell}`
  const header = `${where}, ${scopeText} (${codeStatus(edited, readOnly)}):`
  const question = input.question ?? sourceQuestion(scope, input.functionName)
  const hint =
    scope === 'cell'
      ? 'выберите отдельную строку, функцию или выделите короткий фрагмент в редакторе.'
      : scope === 'function'
        ? 'выделите меньший фрагмент внутри функции или выберите одну строку.'
        : 'выделите более короткий фрагмент кода или выберите одну строку.'
  return finalizeDraft(
    [header, codeFence(code), `Вопрос: ${question}`],
    hint,
    {
      question,
      context: [{ kind: 'selection', title: `Код: ${scopeText}`, source: `${where} (${codeStatus(edited, readOnly)})`, content: codeFence(code) }],
    },
  )
}

export type LineExplanationDraftInput = {
  lecture: number
  cell: number
  code: string
  startLine: number
  endLine: number
  edited: boolean
  selectedLine: number
}

export function buildLineExplanationDraft(input: LineExplanationDraftInput): DraftOutcome {
  const { lecture, cell, code, startLine, endLine, edited, selectedLine } = input
  const where = `${lectureLabel(lecture)}, ячейка ${cell}`
  const scopeText = startLine === endLine ? `строка ${startLine + 1}` : `команда, строки ${startLine + 1}–${endLine + 1}`
  const header = `${where}, ${scopeText} (${codeStatus(edited)}):`
  const target = startLine === endLine ? `строку ${selectedLine + 1}` : `команду (строки ${startLine + 1}–${endLine + 1})`
  const question = `Подробнее объясни ${target}: синтаксис, параметры и смысл. Не изменяй и не запускай код.`
  return finalizeDraft(
    [header, codeFence(code), `Вопрос: ${question}`],
    'выберите одну строку или более короткий фрагмент.',
    {
      question,
      context: [{ kind: 'selection', title: `Код: ${scopeText}`, source: `${where} (${codeStatus(edited)})`, content: codeFence(code) }],
    },
  )
}

// ---------------------------------------------------------------------------
// Python function boundaries
// ---------------------------------------------------------------------------

export type PythonFunction = { name: string; start: number; end: number }

type PythonLine = {
  logicalStart: boolean
  hasCode: boolean
  indent: number
  code: string
  openAfter: boolean
  stmtStart: number
}

const OPEN_BRACKETS = '([{'
const CLOSE_BRACKETS = ')]}'

function scanPython(code: string): PythonLine[] | null {
  const lines = code.replace(/\r\n?/g, '\n').split('\n')
  let triple: string | null = null
  let depth = 0
  const stack: string[] = []
  let continued = false
  let statement = -1
  const result: PythonLine[] = []
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    const raw = lines[lineIndex]
    const wasOpen = triple !== null || depth > 0 || continued
    const logicalStart = !wasOpen
    // Indentation is significant only at the start of a logical line.
    let indent = 0
    let pos = 0
    if (logicalStart) {
      const lead = /^[ \t]*/.exec(raw)![0]
      if (lead.includes(' ') && lead.includes('\t')) return null
      for (const ch of lead) indent = ch === '\t' ? (Math.floor(indent / 8) + 1) * 8 : indent + 1
      pos = lead.length
    }
    let out = ''
    let hasNonWhitespace = false
    let escapedNewline = false
    while (pos < raw.length) {
      const ch = raw[pos]
      if (triple) {
        if (ch === '\\') {
          pos += 2
          continue
        }
        if (raw.startsWith(triple, pos)) {
          pos += 3
          triple = null
          out += ch
          continue
        }
        pos++
        continue
      }
      if (ch === '#') {
        pos = raw.length
        break
      }
      if (ch === '"' || ch === "'") {
        const tripleCheck = raw.startsWith(ch.repeat(3), pos)
        if (tripleCheck) {
          triple = ch.repeat(3)
          pos += 3
          out += ch
          continue
        }
        // Single-line string: skip its content with escapes; reject unterminated.
        pos++
        let closed = false
        while (pos < raw.length) {
          const c = raw[pos]
          if (c === '\\') {
            pos += 2
            continue
          }
          if (c === ch) {
            pos++
            closed = true
            break
          }
          pos++
        }
        if (!closed) return null
        out += "''"
        hasNonWhitespace = true
        continue
      }
      if (OPEN_BRACKETS.includes(ch)) {
        stack.push(ch)
        depth++
        out += ch
        hasNonWhitespace = true
        pos++
        continue
      }
      if (CLOSE_BRACKETS.includes(ch)) {
        const expected = OPEN_BRACKETS[CLOSE_BRACKETS.indexOf(ch)]
        if (stack.pop() !== expected) return null
        depth--
        if (depth < 0) return null
        out += ch
        hasNonWhitespace = true
        pos++
        continue
      }
      if (ch === '\\' && raw.slice(pos + 1).trim() === '') {
        escapedNewline = true
        pos = raw.length
        break
      }
      if (ch !== ' ' && ch !== '\t' && ch !== '\r') hasNonWhitespace = true
      out += ch
      pos++
    }
    const openAfter = triple !== null || depth > 0 || escapedNewline
    const hasCode = hasNonWhitespace && out.trim() !== ''
    if (logicalStart && hasCode) statement = lineIndex
    else if (!logicalStart && hasCode && statement < 0) statement = 0
    result.push({
      logicalStart,
      hasCode,
      indent,
      code: out,
      openAfter,
      stmtStart: statement,
    })
    continued = escapedNewline
    if (triple !== null) continued = true
  }
  if (triple !== null || depth !== 0 || continued) return null
  return result
}

function stripCode(lines: PythonLine[], start: number, end: number) {
  return lines
    .slice(start, end + 1)
    .map((line) => line.code)
    .join('\n')
}

function headerHasColon(lines: PythonLine[], start: number, end: number) {
  const text = stripCode(lines, start, end)
  let depth = 0
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (OPEN_BRACKETS.includes(ch)) depth++
    else if (CLOSE_BRACKETS.includes(ch)) depth--
    else if (ch === ':' && depth === 0) return text.slice(i + 1).trim() ? 'inline' : 'block'
  }
  return null
}

function findStatementEnd(lines: PythonLine[], start: number) {
  let end = start
  while (end + 1 < lines.length && lines[end].openAfter) end++
  return end
}

export function findPythonFunctions(code: string): PythonFunction[] | null {
  if (!code.trim()) return []
  const lines = scanPython(code)
  if (!lines) return null
  const functions: PythonFunction[] = []
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (!line.logicalStart || !line.hasCode) continue
    const match = /^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/.exec(line.code.trimStart())
    if (!match) continue
    const headerEnd = findStatementEnd(lines, i)
    const colon = headerHasColon(lines, i, headerEnd)
    if (!colon) return null
    let end = headerEnd
    if (colon === 'block') {
      let sawBody = false
      let j = headerEnd + 1
      let active = false
      while (j < lines.length) {
        const current = lines[j]
        if (current.logicalStart) {
          if (current.hasCode) {
            if (current.indent <= line.indent) break
            sawBody = true
            active = current.openAfter
            end = findStatementEnd(lines, j)
            j = end + 1
            active = false
            continue
          }
        } else {
          // Continuation of an open statement or a docstring/triple string inside the body.
          if (sawBody || active) end = j
        }
        j++
      }
      if (!sawBody) return null
    }
    // Include contiguous decorators directly above the definition.
    let start = i
    let probe = i - 1
    while (probe >= 0) {
      const prev = lines[probe]
      if (!prev.hasCode && !prev.openAfter) {
        probe--
        continue
      }
      if (!prev.logicalStart) {
        // Find the start of the logical statement that owns this continuation line.
        let k = probe
        while (k > 0 && !lines[k].logicalStart) k--
        probe = k
      }
      const candidate = lines[probe]
      if (candidate.hasCode && candidate.indent === line.indent && candidate.code.trimStart().startsWith('@')) {
        start = probe
        probe--
        continue
      }
      break
    }
    functions.push({ name: match[1], start, end })
  }
  return functions
}

export function functionAt(code: string, line: number): PythonFunction | null {
  const functions = findPythonFunctions(code)
  if (!functions) return null
  const matches = functions.filter((fn) => line >= fn.start && line <= fn.end)
  if (!matches.length) return null
  matches.sort((a, b) => {
    const span = a.end - a.start - (b.end - b.start)
    return span !== 0 ? span : b.start - a.start
  })
  return matches[0]
}

// ---------------------------------------------------------------------------
// Changes / bounded unified diff
// ---------------------------------------------------------------------------

type DiffOp = { type: ' ' | '+' | '-'; oldNo: number | null; newNo: number | null; line: string }

export function unifiedDiff(oldCode: string, newCode: string, context = DIFF_CONTEXT) {
  const oldLines = oldCode.replace(/\r\n?/g, '\n').split('\n')
  const newLines = newCode.replace(/\r\n?/g, '\n').split('\n')
  if (oldLines.join('\n') === newLines.join('\n')) return { changed: false, diff: '' }
  if (oldLines.length * newLines.length > 250000) return null
  const n = oldLines.length
  const m = newLines.length
  const table = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      table[i][j] = oldLines[i] === newLines[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1])
    }
  }
  const ops: DiffOp[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (oldLines[i] === newLines[j]) {
      ops.push({ type: ' ', oldNo: i + 1, newNo: j + 1, line: oldLines[i] })
      i++
      j++
    } else if (table[i + 1][j] >= table[i][j + 1]) {
      ops.push({ type: '-', oldNo: i + 1, newNo: null, line: oldLines[i] })
      i++
    } else {
      ops.push({ type: '+', oldNo: null, newNo: j + 1, line: newLines[j] })
      j++
    }
  }
  while (i < n) {
    ops.push({ type: '-', oldNo: i + 1, newNo: null, line: oldLines[i] })
    i++
  }
  while (j < m) {
    ops.push({ type: '+', oldNo: null, newNo: j + 1, line: newLines[j] })
    j++
  }
  const changedIndexes = ops.flatMap((op, index) => (op.type === ' ' ? [] : [index]))
  if (!changedIndexes.length) return { changed: false, diff: '' }
  const ranges: [number, number][] = []
  let start = Math.max(0, changedIndexes[0] - context)
  let end = Math.min(ops.length - 1, changedIndexes[0] + context)
  for (const index of changedIndexes.slice(1)) {
    const from = Math.max(0, index - context)
    const to = Math.min(ops.length - 1, index + context)
    if (from <= end + 1) end = Math.max(end, to)
    else {
      ranges.push([start, end])
      start = from
      end = to
    }
  }
  ranges.push([start, end])
  const chunks: string[] = []
  for (const [from, to] of ranges) {
    const slice = ops.slice(from, to + 1)
    const oldCount = slice.filter((op) => op.type !== '+').length
    const newCount = slice.filter((op) => op.type !== '-').length
    const oldStart = slice.find((op) => op.oldNo != null)?.oldNo ?? (from === 0 ? 0 : ops[from - 1].oldNo)
    const newStart = slice.find((op) => op.newNo != null)?.newNo ?? (from === 0 ? 0 : ops[from - 1].newNo)
    chunks.push(`@@ -${oldStart ?? 0},${oldCount} +${newStart ?? 0},${newCount} @@`)
    for (const op of slice) chunks.push(`${op.type}${op.line}`)
  }
  return {
    changed: true,
    diff: ['--- исходный код курса', '+++ текущий код редактора', ...chunks].join('\n'),
  }
}

export type ChangesDraftInput = {
  lecture: number
  chapter: number
  cell: number
  originalCode: string
  currentCode: string
  selection?: { text: string; startLine: number; endLine: number } | null
}

const CHANGES_QUESTION =
  'Объясни, что изменилось по сравнению с исходным кодом курса и к чему это может привести. Предложи исправление или эксперимент только текстом. Не изменяй и не запускай код.'

export function buildChangesDraft(input: ChangesDraftInput): DraftOutcome {
  const { lecture, cell, originalCode, currentCode, selection } = input
  const where = `${lectureLabel(lecture)}, ячейка ${cell}`
  if (selection && selection.text.trim()) {
    const header = `${where}: исходный код курса и выбранный изменённый фрагмент`
    const parts = [
      header,
      `Исходный код курса (полностью):\n${codeFence(originalCode)}`,
      `Выбранный фрагмент из текущего редактора (${lineSpan(selection.startLine, selection.endLine)}):\n${codeFence(selection.text)}`,
      `Вопрос: ${CHANGES_QUESTION}`,
    ]
    return finalizeDraft(
      parts,
      'выделите в редакторе более короткий изменённый фрагмент.',
      {
        question: CHANGES_QUESTION,
        context: [{
          kind: 'selection',
          title: 'Изменения кода',
          source: where,
          content: [`${header}`, `Исходный код курса (полностью):\n${codeFence(originalCode)}`, `Выбранный фрагмент из текущего редактора (${lineSpan(selection.startLine, selection.endLine)}):\n${codeFence(selection.text)}`].join('\n\n'),
        }],
      },
    )
  }
  const result = unifiedDiff(originalCode, currentCode)
  if (result === null) {
    return {
      ok: false,
      error:
        'Не удалось подготовить diff: ячейка слишком большая для надёжного построчного сравнения. ' +
        'Данные не обрезаны и не отправлены. Сузьте выбор: выделите изменённый фрагмент в редакторе или выберите отдельную строку/функцию.',
    }
  }
  if (!result.changed) {
    return {
      ok: true,
      draft: `${where}: исходный код курса и текущий код редактора совпадают.\n\nВопрос: ${CHANGES_QUESTION}`,
      question: CHANGES_QUESTION,
      context: [{ kind: 'selection', title: 'Изменения кода', source: `${where} (совпадение)`, content: 'Исходный код курса и текущий код редактора совпадают.' }],
    }
  }
  const header = `${where}: ограниченный diff (исходный код курса → текущий код редактора, контекст ${DIFF_CONTEXT} строки)`
  return finalizeDraft(
    [header, codeFence(result.diff, 'diff'), `Вопрос: ${CHANGES_QUESTION}`],
    'выделите в редакторе более короткий изменённый фрагмент (тогда будут отправлены исходник курса и только это выделение).',
    {
      question: CHANGES_QUESTION,
      context: [{ kind: 'selection', title: 'Ограниченный diff', source: where, content: codeFence(result.diff, 'diff') }],
    },
  )
}

// ---------------------------------------------------------------------------
// Live result / output / error / author result
// ---------------------------------------------------------------------------

export type LaunchResult = {
  code?: string | null
  ok?: boolean
  count?: number | null
  stale?: boolean
}

export type OutputDraftInput = {
  lecture: number
  chapter: number
  cell: number
  output: { text: string; stderr?: boolean }
  outputIndex?: number
  outputsCount?: number
  result: LaunchResult
  currentCode?: string | null
  author?: boolean
  question?: string
}

export function resultStale(launchCode: string | null | undefined, currentCode: string | null | undefined) {
  if (launchCode == null) return 'unknown' as const
  if (currentCode == null) return 'unknown' as const
  return launchCode === currentCode ? 'fresh' as const : 'stale' as const
}

function outputKindLabel(input: OutputDraftInput) {
  const { output, result, author } = input
  if (author) return 'авторский результат'
  if (output.stderr || result.ok === false) return output.stderr ? 'stderr / ошибка' : 'ошибка'
  return 'stdout / вывод'
}

const OUTPUT_QUESTION =
  'Проанализируй этот вывод: объясни значения и метрики, если они есть. Предложи, что проверить дальше, только текстом. Не изменяй и не запускай код.'
const ERROR_QUESTION =
  'Разбери эту ошибку Python (traceback): объясни причину и предложи исправление только текстом. Не запускай и не изменяй код.'

export function buildOutputDraft(input: OutputDraftInput): DraftOutcome {
  const { lecture, cell, output, result, outputIndex, outputsCount, currentCode, author } = input
  const where = `${lectureLabel(lecture)}, ячейка ${cell}`
  const number = typeof outputIndex === 'number' ? `вывод №${outputIndex + 1}${typeof outputsCount === 'number' ? ` из ${outputsCount}` : ''}` : 'вывод'
  const kind = outputKindLabel(input)
  const isError = Boolean(output.stderr || result.ok === false)
  const question = input.question ?? (isError ? ERROR_QUESTION : OUTPUT_QUESTION)
  const parts: string[] = []
  if (author) {
    parts.push(`${where}, авторский результат (${kind}, ${number}; относится к исходному коду лекции, а не к текущему коду редактора):`)
    parts.push(`Результат:\n${codeFence(output.text, 'text')}`)
    const launchCode = result.code
    if (typeof launchCode === 'string' && launchCode.length > 0) {
      parts.push(`Исходный код курса, к которому относится авторский результат:\n${codeFence(launchCode)}`)
    } else {
      parts.push('Исходный код курса для этого авторского результата недоступен. Не восстанавливай его по текущему коду редактора.')
    }
    return finalizeDraft(
      [...parts, `Вопрос: ${question}`],
      'выберите другой, более короткий вывод; если результат длинный, скопируйте в вопрос только нужные строки.',
      {
        question,
        context: [{ kind: 'selection', title: parts[0], source: where, content: parts.slice(1).join('\n\n') }],
      },
    )
  }
  const status = resultStale(result.code, currentCode)
  const execution = typeof result.count === 'number' ? `выполнение [${result.count}]` : 'выполнение без номера'
  const outcome = result.ok === false ? 'ошибка' : 'выполнено'
  parts.push(`${where}, ${number} (${kind}; ${execution}; ${outcome}):`)
  let statusText: string
  if (status === 'fresh' && !result.stale) {
    statusText = 'Статус: актуален — код в редакторе совпадает с кодом запуска.'
  } else if (status === 'stale' || result.stale) {
    statusText = 'Статус: вывод устарел — код в редакторе изменён после запуска. Ниже приведён именно код, отправленный при запуске, а не текущий код редактора.'
    if (result.code == null) {
      statusText = 'Статус: вывод устарел — он относится к коду, отправленному при запуске, а не к текущему коду редактора, но сам код запуска недоступен.'
    }
  } else if (result.code == null) {
    statusText = 'Статус: проверить актуальность нельзя — код запуска недоступен. Не восстанавливай его по текущему коду редактора.'
  } else {
    statusText = 'Статус: актуальность относительно текущего редактора неизвестна; используй только приложенный код запуска.'
  }
  parts.push(statusText)
  parts.push(`Выбранный вывод (${isError ? 'ошибка / stderr' : 'stdout'}):\n${codeFence(output.text, 'text')}`)
  if (typeof result.code === 'string' && result.code.length > 0) {
    parts.push(`Код, отправленный при запуске (сохранён вместе с выводом):\n${codeFence(result.code)}`)
  } else {
    parts.push('Код, отправленный при запуске, недоступен. Не подставляй вместо него текущий код редактора.')
  }
  return finalizeDraft(
    [...parts, `Вопрос: ${question}`],
    'выберите другой, более короткий вывод; если вывод длинный, скопируйте в вопрос только нужные строки (например, последнюю строку ошибки).',
    {
      question,
      context: [{ kind: 'selection', title: parts[0], source: where, content: parts.slice(1).join('\n\n') }],
    },
  )
}
