// Regression checks for AI-05: personalization defaults, deterministic token
// estimate (Unicode/Cyrillic/emoji), glossary selection/opt-out, bounded
// context assembly with priority/exclusions and structured AI-03/04 drafts.
import assert from 'node:assert/strict'
import {
  DEFAULT_PERSONALIZATION,
  assembleRequest,
  buildHistoryPairs,
  buildOutboundMessages,
  estimateMessagesTokens,
  estimateTokens,
  renderFinalUserMessage,
} from '../src/aiContext.ts'
import { buildSourceDraft, buildOutputDraft } from '../src/codeAi.ts'
import { selectionFragmentText } from '../src/lectureSelection.ts'
import { relevantTerms } from '../src/glossary/terms.ts'

const pass = (label) => console.log('PASS', label)

// 1. Neutral independent defaults and token estimate vectors shared with Python.
assert.deepEqual(DEFAULT_PERSONALIZATION, {
  python_level: 'basic',
  ml_level: 'basic',
  language: 'auto',
  detail: 'medium',
  analogies: 'auto',
  math: 'auto',
  examples: 'auto',
})
assert.deepEqual(
  ['', 'abc', 'Привет', '😀', '👨‍👩‍👧‍👦', 'a🚀б', 'hello world', 'Привет, мир!'].map(estimateTokens),
  [0, 1, 3, 1, 7, 2, 3, 6],
)
assert.equal(estimateMessagesTokens([{ content: 'abc' }, { content: 'Привет' }]), 4 + 1 + 4 + 3)
const instruction = 'Ты — помощник.\nПерсонализация ответа:\n- Уровень Python: базовый.'
const simpleOutbound = buildOutboundMessages(instruction, [], [], 'Что такое градиент?')
assert.deepEqual(simpleOutbound, [
  { role: 'system', content: instruction },
  { role: 'user', content: 'Что такое градиент?' },
])
pass('defaults and JS/Python token estimate vectors')

// 2. Exact outbound message format with context and history (mirrors Python fixture).
const contextItems = [
  {
    id: 'selection',
    kind: 'selection',
    title: 'Выделенный фрагмент текста',
    source: 'L02, раздел 2, ячейка 9',
    content: 'Фрагмент $x_i$ и формула.',
  },
  {
    id: 'frag:1',
    kind: 'fragment',
    title: 'Фрагмент пользователя 1',
    source: 'добавлен вручную',
    content: 'свой текст',
  },
  {
    id: 'glossary:linear',
    kind: 'glossary',
    title: 'Линейная регрессия',
    source: 'Справочник · L02 · #course/glossary/linear',
    content: 'Линейная регрессия — модель линейной зависимости.',
  },
]
const finalUser = renderFinalUserMessage(contextItems, 'Объясни проще.')
assert.equal(
  finalUser,
  'Контекст:\n\n' +
    '[1] Выделенный фрагмент текста — L02, раздел 2, ячейка 9\nФрагмент $x_i$ и формула.\n\n' +
    '[2] Фрагмент пользователя 1 — добавлен вручную\nсвой текст\n\n' +
    '[3] Линейная регрессия — Справочник · L02 · #course/glossary/linear\n' +
    'Линейная регрессия — модель линейной зависимости.\n\n' +
    'Вопрос:\nОбъясни проще.',
)
assert.equal(
  renderFinalUserMessage([], 'Только вопрос'),
  'Только вопрос',
)
pass('exact context/question rendering')

// 3. Deterministic bounded glossary lookup reusing existing terms/search and opt-out.
const terms = relevantTerms(['Как работает градиентный спуск?', 'градиентный спуск обучение модели'], 2, 3)
assert.ok(terms.length > 0 && terms.length <= 3)
assert.equal(terms[0].id, 'gd')
assert.deepEqual(
  terms.map((term) => term.id),
  relevantTerms(['Как работает градиентный спуск?', 'градиентный спуск обучение модели'], 2, 3).map((term) => term.id),
)
assert.ok(relevantTerms([''], 2, 3).length === 0)
const glossary = terms.map((term) => ({
  id: `glossary:${term.id}`,
  kind: 'glossary',
  title: term.title,
  source: `Справочник · L${String(term.lecture).padStart(2, '0')} · #course/glossary/${term.id}`,
  content: term.definition,
}))
pass('deterministic bounded glossary definitions with source')

// 4. History pairing preserves chronology and never sends orphan replies.
const pairs = buildHistoryPairs([
  { id: 'a1', role: 'assistant', content: 'Сиротский ответ' },
  { id: 'u1', role: 'user', content: 'Первый вопрос' },
  { id: 'a2', role: 'assistant', content: 'Первый ответ' },
  { id: 'u2', role: 'user', content: 'Второй вопрос' },
  { id: 'a3', role: 'assistant', content: 'Второй ответ' },
  { id: 'u3', role: 'user', content: 'Без ответа' },
])
assert.equal(pairs.length, 2)
assert.deepEqual(pairs[0].user.content, 'Первый вопрос')
assert.deepEqual(pairs[0].assistant.content, 'Первый ответ')
assert.deepEqual(pairs[1].user.content, 'Второй вопрос')
pass('history pairs without orphans keep order')

// 4b. Only completed pairs are sent: partial/streaming/stopped/error replies and their
// questions are dropped, legacy records without status stay compatible, and skipped
// items never bridge unrelated neighboring turns into a new pair.
const statusPairs = buildHistoryPairs([
  { id: 'oa', role: 'assistant', content: 'Старый сиротский ответ' },
  { id: 'u1', role: 'user', content: 'Готовый вопрос' },
  { id: 'a1', role: 'assistant', content: 'Готовый ответ', status: 'done' },
  { id: 'u2', role: 'user', content: 'Остановленный вопрос' },
  { id: 'a2', role: 'assistant', content: 'Частичный остановленный ответ', status: 'stopped' },
  { id: 'u3', role: 'user', content: 'Вопрос в потоке' },
  { id: 'a3', role: 'assistant', content: 'Ещё пишется', status: 'streaming' },
  { id: 'u4', role: 'user', content: 'Вопрос с ошибкой' },
  { id: 'a4', role: 'assistant', content: 'Частичный ответ с ошибкой', status: 'error', error: 'Обрыв' },
  { id: 'u5', role: 'user', content: 'Старый вопрос' },
  { id: 'a5', role: 'assistant', content: 'Старый ответ без статуса' },
])
assert.deepEqual(
  statusPairs.map((pair) => [pair.user.content, pair.assistant.content]),
  [
    ['Готовый вопрос', 'Готовый ответ'],
    ['Старый вопрос', 'Старый ответ без статуса'],
  ],
)
const bridged = buildHistoryPairs([
  { id: 'bu1', role: 'user', content: 'Вопрос без законченного ответа' },
  { id: 'ba1', role: 'assistant', content: 'Оборванный ответ', status: 'stopped' },
  { id: 'ba2', role: 'assistant', content: 'Чужой законченный ответ', status: 'done' },
  { id: 'bu2', role: 'user', content: 'Следующий вопрос' },
  { id: 'ba3', role: 'assistant', content: 'Следующий ответ', status: 'done' },
])
assert.deepEqual(bridged.map((pair) => [pair.id, pair.assistant.content]), [
  ['hist:bu2', 'Следующий ответ'],
])
const partialPayload = assembleRequest({
  instruction: 'Инструкция',
  question: 'Новый вопрос',
  historyPairs: statusPairs,
  selection: null,
  userFragments: [],
  glossary: [],
  disabledIds: new Set(),
  budget: 10000,
})
assert.deepEqual(
  partialPayload.payload.messages.map((message) => message.content),
  ['Готовый вопрос', 'Готовый ответ', 'Старый вопрос', 'Старый ответ без статуса'],
)
pass('only completed history pairs are sent without bridging orphans')

// 5. Tight budget: glossary drops first, then oldest history, then user fragments;
// question and explicit selection are protected and overflow blocks with explanation.
const selection = {
  id: 'selection',
  kind: 'selection',
  title: 'Выделение',
  source: 'L02',
  content: 'x = 1',
}
const userFragment = {
  id: 'frag:1',
  kind: 'fragment',
  title: 'Фрагмент пользователя 1',
  source: 'добавлен вручную',
  content: 'пользовательский фрагмент',
}
const historyPairs = pairs.map((pair, index) => ({ ...pair, index }))
const baseInput = {
  instruction: 'Инструкция',
  instructionHash: 'a'.repeat(64),
  question: 'Короткий вопрос',
  historyPairs,
  selection,
  userFragments: [userFragment],
  glossary,
  disabledIds: new Set(),
  budget: 10000,
}
const full = assembleRequest(baseInput)
assert.equal(full.overflow, false)
assert.equal(full.budgetExcluded.length, 0)
assert.deepEqual(full.payload.messages.map((m) => m.role), ['user', 'assistant', 'user', 'assistant'])
assert.deepEqual(full.payload.context.map((item) => item.kind), ['selection', 'fragment', 'glossary', 'glossary', 'glossary', 'glossary'].slice(0, 2 + glossary.length))

const budgetFor = (result) => result.tokenEstimate
// Set budget to exactly exclude only the last glossary item(s), then old history.
const withoutOneGlossary = assembleRequest({
  ...baseInput,
  disabledIds: new Set([glossary[glossary.length - 1].id]),
})
const tight = assembleRequest({ ...baseInput, budget: withoutOneGlossary.tokenEstimate })
assert.equal(tight.overflow, false)
assert.ok(tight.budgetExcluded.length >= 1)
assert.equal(tight.budgetExcluded[0].kind, 'glossary')
assert.equal(tight.budgetExcluded[0].id, glossary[glossary.length - 1].id)
const historyPairOnly = assembleRequest({
  ...baseInput,
  disabledIds: new Set(glossary.map((item) => item.id)),
})
const budgetBeforeOldestPair = historyPairOnly.tokenEstimate - 1
const trimmed = assembleRequest({
  ...baseInput,
  disabledIds: new Set(glossary.map((item) => item.id)),
  budget: budgetBeforeOldestPair,
})
assert.equal(trimmed.overflow, false)
assert.deepEqual(trimmed.budgetExcluded.map((entry) => entry.kind), ['history'])
assert.equal(trimmed.budgetExcluded[0].id, historyPairs[0].id)
assert.deepEqual(trimmed.payload.messages.map((message) => message.content), ['Второй вопрос', 'Второй ответ'])
assert.ok(trimmed.contextIncluded.some((item) => item.id === 'selection'))

// User fragments drop only after glossary and history are gone.
const onlySelectionQuestion = assembleRequest({
  ...baseInput,
  disabledIds: new Set([...glossary.map((item) => item.id), ...historyPairs.map((pair) => pair.id)]),
})
const budgetToDropFragment = onlySelectionQuestion.tokenEstimate - 1
const dropFragment = assembleRequest({
  ...baseInput,
  disabledIds: new Set([...glossary.map((item) => item.id), ...historyPairs.map((pair) => pair.id)]),
  budget: budgetToDropFragment,
})
assert.equal(dropFragment.overflow, false)
assert.equal(dropFragment.budgetExcluded[0].kind, 'fragment')
assert.ok(dropFragment.contextIncluded.some((item) => item.id === 'selection'))

// Mandatory question + selection + instruction do not fit: no silent truncation.
const mandatoryOnly = assembleRequest({
  ...baseInput,
  disabledIds: new Set([...glossary.map((item) => item.id), ...historyPairs.map((pair) => pair.id), userFragment.id]),
})
const overflow = assembleRequest({
  ...baseInput,
  disabledIds: new Set([...glossary.map((item) => item.id), ...historyPairs.map((pair) => pair.id), userFragment.id]),
  budget: mandatoryOnly.tokenEstimate - 1,
})
assert.equal(overflow.overflow, true)
assert.match(overflow.overflowMessage, /Вопрос и выделение не обрезаются/)
assert.ok(overflow.payload.context.some((item) => item.kind === 'selection'))
assert.equal(overflow.payload.question, 'Короткий вопрос')

// Opt-out via disabled checkbox removes a fragment from the payload entirely.
const optedOut = assembleRequest({
  ...baseInput,
  disabledIds: new Set(['selection', 'frag:1', ...glossary.map((item) => item.id)]),
})
assert.equal(optedOut.payload.context.length, 0)
assert.equal(optedOut.disabledItems.length, 2 + glossary.length)
assert.ok(optedOut.messages[optedOut.messages.length - 1].content === 'Короткий вопрос')
pass('priority, automatic exclusions, opt-out and mandatory overflow')

// 6. Structured AI-03/04 drafts carry fragment + question separately, not parsed from strings.
const sourceDraft = buildSourceDraft({
  lecture: 1, chapter: 2, cell: 9, scope: 'line', code: 'w = 0.5', startLine: 0, endLine: 0, edited: false,
})
assert.equal(sourceDraft.ok, true)
assert.ok(sourceDraft.question && sourceDraft.question.includes('Объясни'))
assert.equal(sourceDraft.context?.length, 1)
assert.equal(sourceDraft.context?.[0].kind, 'selection')
assert.ok(sourceDraft.context?.[0].content.includes('w = 0.5'))
assert.ok(!sourceDraft.context?.[0].content.includes(sourceDraft.question))
assert.ok(sourceDraft.draft.includes('Фрагмент') === false && sourceDraft.draft.endsWith(sourceDraft.question))

const outputDraft = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: 'Traceback\nZeroDivisionError', stderr: true },
  result: { code: '1 / 0', ok: false, count: 1 }, currentCode: '1 / 0',
})
assert.equal(outputDraft.ok, true)
assert.ok(outputDraft.context?.[0].content.includes('ZeroDivisionError'))
assert.ok(outputDraft.context?.[0].content.includes('1 / 0'))
assert.ok(outputDraft.question && outputDraft.question.includes('traceback'))

const formulaContext = selectionFragmentText({ fragment: 'x^2', kind: 'formula', tex: 'x^2', display: false })
assert.equal(formulaContext, '$x^2$')
const textContext = selectionFragmentText({ fragment: 'текст $x$', kind: 'text' })
assert.equal(textContext, 'текст $x$')
pass('structured AI-03/04 context and separate editable question')

console.log('AI-05 static regressions: OK')
