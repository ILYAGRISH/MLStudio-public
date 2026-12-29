// AI-06.1 behavioral checks: archived dialog turns through the real pure
// context helpers (stable saved UUIDs, completed-only history, bounded budget
// with explicit exclusions, explicit attachments and preview consistency).
import assert from 'node:assert/strict'
import {
  assembleRequest,
  buildHistoryPairs,
  contextItemFromDraft,
  estimateMessagesTokens,
  renderFinalUserMessage,
} from '../src/aiContext.ts'

const pass = (label) => console.log('PASS', label)

const uuid = (prefix, index) => `${prefix}0000000-0000-4000-8000-${String(index).padStart(12, '0')}`
const archiveTurn = (index, extra = {}) => ({
  id: `chat-turn-${index}`,
  user_id: uuid('1', index),
  assistant_id: uuid('2', index),
  question: `archive question ${index}`,
  answer: `archive answer ${index}`,
  status: 'done',
  favorite: false,
  created_at: '2026-12-27T12:00:00Z',
  place: null,
  context: [],
  ...extra,
})
const archiveMessages = (turns) =>
  turns.flatMap((turn) => [
    { id: turn.user_id, role: 'user', content: turn.question, status: turn.status },
    { id: turn.assistant_id, role: 'assistant', content: turn.answer, status: turn.status },
  ])

// 1. Saved archive UUIDs determine stable pair ids across reloads and appends.
const savedTurns = [1, 2, 3].map((index) => archiveTurn(index))
const savedPairs = buildHistoryPairs(archiveMessages(savedTurns))
const reloadedPairs = buildHistoryPairs(archiveMessages(JSON.parse(JSON.stringify(savedTurns))))
assert.deepEqual(
  savedPairs.map((pair) => pair.id),
  savedTurns.map((turn) => `hist:${turn.user_id}`),
)
assert.ok(savedPairs.every((pair, index) => pair.id === reloadedPairs[index].id))
const appendedPairs = buildHistoryPairs(archiveMessages([...savedTurns, archiveTurn(4)]))
assert.deepEqual(appendedPairs.slice(0, 3).map((pair) => pair.id), savedPairs.map((pair) => pair.id))
assert.deepEqual(
  savedPairs.map((pair) => [pair.user.content, pair.assistant.content]),
  savedTurns.map((turn) => [turn.question, turn.answer]),
)
pass('saved archive UUIDs stay stable for restored and extended dialogs')

// 2. Partial, stopped, failed and error turns never enter archive history.
const brokenTurns = [
  archiveMessages([archiveTurn(10)])[0],
  archiveMessages([archiveTurn(10)])[1],
  { id: uuid('3', 1), role: 'user', content: 'partial question' },
  { id: uuid('4', 1), role: 'assistant', content: 'partial answer', status: 'streaming' },
  { id: uuid('3', 2), role: 'user', content: 'stopped question' },
  { id: uuid('4', 2), role: 'assistant', content: 'stopped answer', status: 'stopped' },
  { id: uuid('3', 3), role: 'user', content: 'error question' },
  { id: uuid('4', 3), role: 'assistant', content: 'error answer', status: 'error', error: 'boom' },
  { id: uuid('3', 4), role: 'user', content: 'failed question', failed: true },
  { id: uuid('4', 4), role: 'assistant', content: 'failed answer', status: 'done', failed: true },
  { id: uuid('3', 5), role: 'user', content: 'empty question' },
  { id: uuid('4', 5), role: 'assistant', content: '   ', status: 'done' },
]
const cleanPairs = buildHistoryPairs(brokenTurns)
assert.deepEqual(cleanPairs.map((pair) => pair.id), [`hist:${uuid('1', 10)}`])
assert.deepEqual(
  cleanPairs.map((pair) => [pair.user.content, pair.assistant.content]),
  [['archive question 10', 'archive answer 10']],
)
const brokenAssembly = assembleRequest({
  instruction: 'system',
  question: 'next',
  historyPairs: cleanPairs,
  selection: null,
  userFragments: [],
  glossary: [],
  disabledIds: new Set(),
  budget: 10000,
})
assert.deepEqual(brokenAssembly.payload.messages, [
  { role: 'user', content: 'archive question 10' },
  { role: 'assistant', content: 'archive answer 10' },
])
for (const text of ['partial', 'stopped', 'error', 'failed', 'empty']) {
  assert.ok(!brokenAssembly.payload.messages.some((message) => message.content.includes(text)))
}
pass('partial and failed archive turns are excluded without orphans')

// 3. 24 archive pairs under a small budget drop oldest pairs explicitly, never silently.
const manyTurns = Array.from({ length: 24 }, (_, index) => archiveTurn(100 + index))
const manyPairs = buildHistoryPairs(archiveMessages(manyTurns))
assert.equal(manyPairs.length, 24)
const instruction = 'system instruction'
const question = 'follow-up question'
const base = {
  instruction,
  instructionHash: 'a'.repeat(64),
  question,
  historyPairs: manyPairs,
  selection: null,
  userFragments: [],
  glossary: [],
  disabledIds: new Set(),
}
const allFits = assembleRequest({ ...base, budget: 100000 })
assert.equal(allFits.overflow, false)
assert.equal(allFits.historyPairsIncluded.length, 24)
assert.equal(allFits.payload.messages.length, 48)
assert.equal(allFits.budgetExcluded.length, 0)

const keptPairs = manyPairs.slice(-3)
const smallBudget = estimateMessagesTokens([
  { content: instruction },
  ...keptPairs.flatMap((pair) => [pair.user, pair.assistant]),
  { content: question },
])
const trimmed = assembleRequest({ ...base, budget: smallBudget })
assert.equal(trimmed.overflow, false)
assert.ok(trimmed.tokenEstimate <= smallBudget)
assert.deepEqual(trimmed.historyPairsIncluded.map((pair) => pair.id), keptPairs.map((pair) => pair.id))
assert.equal(trimmed.budgetExcluded.length, 21)
assert.ok(trimmed.budgetExcluded.every((entry) => entry.kind === 'history' && entry.reason === 'budget'))
assert.deepEqual(
  trimmed.budgetExcluded.map((entry) => entry.id),
  manyPairs.slice(0, 21).map((pair) => pair.id),
)
assert.deepEqual(
  trimmed.payload.messages,
  keptPairs.flatMap((pair) => [pair.user, pair.assistant]),
)
assert.equal(trimmed.payload.messages.length % 2, 0)
for (let index = 0; index < trimmed.payload.messages.length; index += 2) {
  assert.deepEqual(trimmed.payload.messages[index].role, 'user')
  assert.deepEqual(trimmed.payload.messages[index + 1].role, 'assistant')
}
const includedIds = new Set(trimmed.historyPairsIncluded.map((pair) => pair.id))
const excludedIds = new Set(trimmed.budgetExcluded.map((entry) => entry.id))
assert.equal(excludedIds.size, 21)
assert.equal([...includedIds].some((id) => excludedIds.has(id)), false)
assert.equal(new Set([...includedIds, ...excludedIds]).size, 24)
for (const entry of trimmed.budgetExcluded) {
  const pair = manyPairs.find((candidate) => candidate.id === entry.id)
  assert.ok(pair)
  assert.ok(!trimmed.payload.messages.some((message) => message.content === pair.user.content))
  assert.ok(!trimmed.payload.messages.some((message) => message.content === pair.assistant.content))
}

const mandatoryBudget = estimateMessagesTokens([{ content: instruction }, { content: question }])
const noneFit = assembleRequest({ ...base, budget: mandatoryBudget })
assert.equal(noneFit.overflow, false)
assert.equal(noneFit.historyPairsIncluded.length, 0)
assert.equal(noneFit.payload.messages.length, 0)
assert.equal(noneFit.budgetExcluded.length, 24)
assert.ok(noneFit.budgetExcluded.every((entry) => entry.kind === 'history' && entry.reason === 'budget'))
pass('24 archived pairs fit through explicit budget exclusions without orphan messages')

// 4. Archived attachments are ignored until explicitly passed as userFragments.
const savedAttachment = {
  kind: 'selection',
  title: 'Saved code snapshot',
  source: 'L02, cell 9',
  content: 'snapshot_value = 42',
}
const turnWithAttachment = archiveTurn(200, { context: [savedAttachment] })
const attachedMessages = archiveMessages([turnWithAttachment])
attachedMessages[0] = { ...attachedMessages[0], context: [savedAttachment] }
const attachedPair = buildHistoryPairs(attachedMessages)
assert.equal(attachedPair.length, 1)
const withoutExplicit = assembleRequest({ ...base, historyPairs: attachedPair, budget: 10000 })
assert.deepEqual(withoutExplicit.payload.context, [])
assert.deepEqual(withoutExplicit.contextIncluded, [])
assert.deepEqual(withoutExplicit.payload.messages, [
  { role: 'user', content: turnWithAttachment.question },
  { role: 'assistant', content: turnWithAttachment.answer },
])
assert.ok(!withoutExplicit.messages.some((message) => message.content.includes(savedAttachment.content)))

const explicitFragment = contextItemFromDraft(savedAttachment, `frag:${turnWithAttachment.id}`)
const withExplicit = assembleRequest({
  ...base,
  historyPairs: attachedPair,
  userFragments: [explicitFragment],
  budget: 10000,
})
assert.deepEqual(withExplicit.payload.context, [savedAttachment])
assert.deepEqual(withExplicit.contextIncluded.map((item) => item.id), [explicitFragment.id])
assert.deepEqual(withExplicit.payload.messages, [
  { role: 'user', content: turnWithAttachment.question },
  { role: 'assistant', content: turnWithAttachment.answer },
])
assert.ok(withExplicit.messages[withExplicit.messages.length - 1].content.includes(savedAttachment.content))
pass('archive attachments reach payload only when explicitly added as userFragments')

// 5. Changing an attachment does not rewrite the archived snapshot or prior preview.
const snapshotTurn = archiveTurn(201, {
  context: [{ kind: 'selection', title: 'Original', source: 'L02', content: 'original snapshot code' }],
})
const snapshotCopy = JSON.parse(JSON.stringify(snapshotTurn))
const chosenFragment = contextItemFromDraft(snapshotTurn.context[0], `frag:${snapshotTurn.id}`)
const beforeEdit = assembleRequest({
  ...base,
  historyPairs: attachedPair,
  userFragments: [chosenFragment],
  budget: 10000,
})
assert.equal(chosenFragment.content, 'original snapshot code')
assert.equal(beforeEdit.payload.context[0].content, 'original snapshot code')

chosenFragment.content = 'edited current attachment'
assert.deepEqual(snapshotTurn, snapshotCopy)
assert.equal(beforeEdit.payload.context[0].content, 'original snapshot code')
const afterEdit = assembleRequest({
  ...base,
  historyPairs: attachedPair,
  userFragments: [chosenFragment],
  budget: 10000,
})
assert.equal(afterEdit.payload.context[0].content, 'edited current attachment')
assert.equal(snapshotTurn.context[0].content, 'original snapshot code')
beforeEdit.payload.context[0].content = 'mutated preview copy'
assert.equal(chosenFragment.content, 'edited current attachment')
assert.equal(snapshotTurn.context[0].content, 'original snapshot code')
pass('attachment edits leave the saved archive snapshot and earlier preview intact')

// 6. Assembled preview composition matches the outbound payload exactly.
const previewTurns = [300, 301, 302, 303].map((index) => archiveTurn(index))
const previewPairs = buildHistoryPairs(archiveMessages(previewTurns))
const selection = {
  id: 'selection',
  kind: 'selection',
  title: 'Selected',
  source: 'L03',
  content: 'selected fragment',
}
const fragment = contextItemFromDraft(
  { kind: 'fragment', title: 'Attachment', source: 'archive', content: 'saved attachment' },
  'frag:preview',
)
const glossary = [
  { id: 'glossary:linear', kind: 'glossary', title: 'Linear', source: 'L02', content: 'linear definition' },
  { id: 'glossary:loss', kind: 'glossary', title: 'Loss', source: 'L02', content: 'loss definition' },
]
const previewInput = {
  instruction,
  instructionHash: 'b'.repeat(64),
  question,
  historyPairs: previewPairs,
  selection,
  userFragments: [fragment],
  glossary,
  disabledIds: new Set(['glossary:loss']),
  budget: 10000,
}
const preview = assembleRequest(previewInput)
assert.equal(preview.overflow, false)
assert.deepEqual(
  preview.payload.messages,
  preview.historyPairsIncluded.flatMap((pair) => [pair.user, pair.assistant]),
)
assert.deepEqual(
  preview.payload.context,
  preview.contextIncluded.map(({ kind, title, source, content }) => ({ kind, title, source, content })),
)
assert.equal(preview.messages[0].role, 'system')
assert.equal(preview.messages[0].content, instruction)
assert.deepEqual(preview.messages.slice(1, -1), preview.payload.messages)
assert.equal(preview.messages[preview.messages.length - 1].role, 'user')
assert.equal(
  preview.messages[preview.messages.length - 1].content,
  renderFinalUserMessage(preview.payload.context, question),
)
assert.equal(preview.tokenEstimate, estimateMessagesTokens(preview.messages))
assert.equal(preview.payload.question, question)
assert.equal(preview.payload.instruction_hash, 'b'.repeat(64))
assert.equal(
  preview.historyPairsIncluded.length * 2,
  preview.payload.messages.length,
)
assert.equal(preview.payload.context.length, preview.contextIncluded.length)
assert.deepEqual(preview.disabledItems.map((entry) => entry.id), ['glossary:loss'])
assert.ok(!preview.payload.context.some((item) => item.title === 'Loss'))
assert.ok(!preview.budgetExcluded.some((entry) => entry.id === 'glossary:loss'))
assert.deepEqual(assembleRequest(previewInput).payload, preview.payload)
pass('assembled preview composition matches payload and determinism')

console.log('AI-06 checks: OK')
