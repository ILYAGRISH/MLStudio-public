// AI-05: personalization defaults, deterministic token estimate and context assembly.
// Pure helpers shared by the UI and the Node regression checks. The token
// estimate mirrors backend/ai_context.py exactly for Unicode/Cyrillic/emoji.
export type Personalization = {
  python_level: 'beginner' | 'basic' | 'confident' | 'advanced'
  ml_level: 'beginner' | 'basic' | 'confident' | 'advanced'
  language: 'auto' | 'ru' | 'en'
  detail: 'brief' | 'medium' | 'detailed'
  analogies: 'auto' | 'more' | 'off'
  math: 'auto' | 'more' | 'off'
  examples: 'auto' | 'more' | 'off'
}

export const DEFAULT_PERSONALIZATION: Personalization = {
  python_level: 'basic',
  ml_level: 'basic',
  language: 'auto',
  detail: 'medium',
  analogies: 'auto',
  math: 'auto',
  examples: 'auto',
}

export const PYTHON_LEVEL_OPTIONS = [
  ['beginner', 'Начинающий'],
  ['basic', 'Базовый'],
  ['confident', 'Уверенный'],
  ['advanced', 'Продвинутый'],
] as const
export const ML_LEVEL_OPTIONS = PYTHON_LEVEL_OPTIONS
export const LANGUAGE_OPTIONS = [
  ['auto', 'Как в вопросе'],
  ['ru', 'Русский'],
  ['en', 'Английский'],
] as const
export const DETAIL_OPTIONS = [
  ['brief', 'Кратко'],
  ['medium', 'Средне'],
  ['detailed', 'Подробно'],
] as const
export const HINT_OPTIONS = [
  ['off', 'Нет'],
  ['auto', 'По необходимости'],
  ['more', 'Чаще'],
] as const

export const MESSAGE_OVERHEAD_TOKENS = 4
export const CONTEXT_MAX_ITEMS = 12
export const CONTEXT_MAX_CONTENT_CHARS = 8000
export const CONTEXT_MAX_TOTAL_CHARS = 24000

export type ContextKind = 'selection' | 'fragment' | 'glossary'
export type DraftContextItem = { kind: ContextKind; title: string; source: string; content: string }
export type ContextItem = DraftContextItem & { id: string }
export type OutboundRole = 'system' | 'user' | 'assistant'
export type OutboundMessage = { role: OutboundRole; content: string }
export type HistoryMessage = { role: 'user' | 'assistant'; content: string }
export type HistoryPair = {
  id: string
  index: number
  user: HistoryMessage
  assistant: HistoryMessage
  preview: string
}
export type ExcludedEntry = { id: string; kind: ContextKind | 'history'; title: string; reason: 'disabled' | 'budget' }

function unitWeight(cp: number) {
  if (cp === 0x200d || (cp >= 0xfe00 && cp <= 0xfe0f) || (cp >= 0x2600 && cp <= 0x27bf) || cp >= 0x1f000) {
    return 4
  }
  if (cp > 0x7f) return 2
  if ((cp >= 48 && cp <= 57) || (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122) || cp === 32 || cp === 9 || cp === 10 || cp === 13) {
    return 1
  }
  return 2
}

export function estimateTokens(text: string) {
  if (!text) return 0
  let units = 0
  for (const ch of text) units += unitWeight(ch.codePointAt(0)!)
  return Math.ceil(units / 4)
}

export function estimateMessagesTokens(messages: Array<{ content: string }>) {
  return messages.reduce((total, message) => total + MESSAGE_OVERHEAD_TOKENS + estimateTokens(message.content), 0)
}

export function renderFinalUserMessage(context: DraftContextItem[], question: string) {
  if (!context.length) return question
  const blocks = context.map((item, index) => {
    const source = item.source.trim()
    const header = `[${index + 1}] ${item.title}${source ? ` — ${source}` : ''}`
    return `${header}\n${item.content}`
  })
  return 'Контекст:\n\n' + blocks.join('\n\n') + '\n\nВопрос:\n' + question
}

export function buildOutboundMessages(
  instruction: string,
  history: HistoryMessage[],
  context: DraftContextItem[],
  question: string,
): OutboundMessage[] {
  const messages: OutboundMessage[] = []
  if (instruction) messages.push({ role: 'system', content: instruction })
  for (const message of history) messages.push({ role: message.role, content: message.content })
  messages.push({ role: 'user', content: renderFinalUserMessage(context, question) })
  return messages
}

type HistorySourceItem = {
  id: string
  role: 'user' | 'assistant'
  content: string
  status?: 'streaming' | 'done' | 'stopped' | 'error'
  failed?: boolean
}

function isCompletedHistoryItem(item: HistorySourceItem) {
  if (item.failed || item.content.trim() === '') return false
  // Old saved records have no status and remain usable; only explicit non-done replies are partial.
  return item.role !== 'assistant' || item.status === undefined || item.status === 'done'
}

export function buildHistoryPairs(items: HistorySourceItem[]): HistoryPair[] {
  const pairs: HistoryPair[] = []
  let pairIndex = 0
  for (let index = 0; index < items.length; ) {
    const first = items[index]
    const second = items[index + 1]
    if (
      first?.role === 'user' &&
      isCompletedHistoryItem(first) &&
      second?.role === 'assistant' &&
      isCompletedHistoryItem(second)
    ) {
      const preview = `${first.content.replace(/\s+/g, ' ').slice(0, 80)} → ${second.content.replace(/\s+/g, ' ').slice(0, 80)}`
      pairs.push({
        id: `hist:${first.id}`,
        index: pairIndex++,
        user: { role: 'user', content: first.content },
        assistant: { role: 'assistant', content: second.content },
        preview,
      })
      index += 2
      continue
    }
    // Only original adjacent user→assistant pairs qualify; skipped items never bridge other turns.
    index += 1
  }
  return pairs
}

export type AssemblyInput = {
  instruction: string
  instructionHash?: string
  question: string
  historyPairs: HistoryPair[]
  selection: ContextItem | null
  userFragments: ContextItem[]
  glossary: ContextItem[]
  disabledIds: ReadonlySet<string>
  budget: number
}

export type AssemblyResult = {
  messages: OutboundMessage[]
  contextIncluded: ContextItem[]
  historyPairsIncluded: HistoryPair[]
  budgetExcluded: ExcludedEntry[]
  disabledItems: ExcludedEntry[]
  tokenEstimate: number
  budget: number
  overflow: boolean
  overflowMessage: string
  payload: {
    messages: HistoryMessage[]
    question: string
    context: DraftContextItem[]
    instruction_hash: string
  }
}

function entryFor(item: ContextItem, reason: 'disabled' | 'budget'): ExcludedEntry {
  return { id: item.id, kind: item.kind, title: item.title, reason }
}

function entryForHistory(pair: HistoryPair, reason: 'disabled' | 'budget'): ExcludedEntry {
  return { id: pair.id, kind: 'history', title: `История · пара ${pair.index + 1}`, reason }
}

export function assembleRequest(input: AssemblyInput): AssemblyResult {
  const disabledItems: ExcludedEntry[] = []
  const selection = input.selection && !input.disabledIds.has(input.selection.id) ? input.selection : null
  if (input.selection && !selection) disabledItems.push(entryFor(input.selection, 'disabled'))
  let fragments = input.userFragments.filter((item) => !input.disabledIds.has(item.id))
  for (const item of input.userFragments) {
    if (!fragments.includes(item)) disabledItems.push(entryFor(item, 'disabled'))
  }
  let glossary = input.glossary.filter((item) => !input.disabledIds.has(item.id))
  for (const item of input.glossary) {
    if (!glossary.includes(item)) disabledItems.push(entryFor(item, 'disabled'))
  }
  let pairs = input.historyPairs.filter((pair) => !input.disabledIds.has(pair.id))
  for (const pair of input.historyPairs) {
    if (!pairs.includes(pair)) disabledItems.push(entryForHistory(pair, 'disabled'))
  }

  const budgetExcluded: ExcludedEntry[] = []
  const build = () => {
    const context: ContextItem[] = [...(selection ? [selection] : []), ...fragments, ...glossary]
    const history = pairs.flatMap((pair) => [pair.user, pair.assistant])
    const messages = buildOutboundMessages(input.instruction, history, context, input.question)
    return { context, history, messages, tokens: estimateMessagesTokens(messages) }
  }

  let current = build()
  // Lowest priority first: glossary (least relevant at the end), then the oldest history pairs,
  // then user-added fragments. Question and explicit selection are never silently trimmed.
  while (current.tokens > input.budget && glossary.length > 0) {
    const removed = glossary.pop()!
    budgetExcluded.push(entryFor(removed, 'budget'))
    current = build()
  }
  while (current.tokens > input.budget && pairs.length > 0) {
    const removed = pairs.shift()!
    budgetExcluded.push(entryForHistory(removed, 'budget'))
    current = build()
  }
  while (current.tokens > input.budget && fragments.length > 0) {
    const removed = fragments.pop()!
    budgetExcluded.push(entryFor(removed, 'budget'))
    current = build()
  }
  const overflow = current.tokens > input.budget
  const protectedParts = ['обязательный вопрос']
  if (selection) protectedParts.push('явное выделение')
  protectedParts.push('системная инструкция')
  const overflowMessage = overflow
    ? `Запрос не помещается в бюджет ввода: ${protectedParts.join(', ')} занимают ${current.tokens} токенов ` +
      `при бюджете ${input.budget} токенов. Вопрос и выделение не обрезаются; уменьшите их размер, ` +
      'увеличьте окно контекста или уменьшите резерв ответа max_tokens.'
    : ''
  const includedContext = current.context
  const includedPairs = pairs
  return {
    messages: current.messages,
    contextIncluded: includedContext,
    historyPairsIncluded: includedPairs,
    budgetExcluded,
    disabledItems,
    tokenEstimate: current.tokens,
    budget: input.budget,
    overflow,
    overflowMessage,
    payload: {
      messages: includedPairs.flatMap((pair) => [pair.user, pair.assistant]),
      question: input.question,
      context: includedContext.map((item) => ({
        kind: item.kind,
        title: item.title,
        source: item.source,
        content: item.content,
      })),
      instruction_hash: input.instructionHash ?? '',
    },
  }
}

export function contextItemFromDraft(item: DraftContextItem, id: string): ContextItem {
  return { ...item, id }
}
