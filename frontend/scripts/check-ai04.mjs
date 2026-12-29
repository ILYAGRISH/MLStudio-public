// Regression checks for AI-04: exact selection drafts, Python function
// boundaries (including edits), bounded diff, stale result status and limits.
import assert from 'node:assert/strict'
import {
  MAX_MESSAGE_CHARS,
  buildChangesDraft,
  buildLineExplanationDraft,
  buildOutputDraft,
  buildSourceDraft,
  codeFence,
  findPythonFunctions,
  functionAt,
  lectureLabel,
  resultStale,
  unifiedDiff,
  withCodePreset,
} from '../src/codeAi.ts'

const pass = (label) => console.log('PASS', label)

// 1. Labels and fences.
assert.equal(lectureLabel(1), 'L02')
assert.equal(lectureLabel(2), 'L03')
assert.equal(codeFence('print(1)'), '```python\nprint(1)\n```')
assert.equal(codeFence('x = """```\ninside\n```"""'), '````python\nx = """```\ninside\n```"""\n````')
pass('labels and fences')

// 2. Python function boundaries: nested defs, decorators, multiline headers,
// docstrings containing fake defs, comments/blank lines and syntax errors.
const sample = [
  'import numpy as np',
  '',
  '# comment before',
  'def outer(a,',
  '          b):',
  '    """Docstring with',
  'def fake_in_string():',
  '    """',
  '    def inner(x):',
  '        return x * 2',
  '    return inner(a) + b',
  '',
  '',
  '@decorator(',
  '    option=1,',
  ')',
  'async def decorated(x: int) -> dict[str, int]:',
  '    if x:',
  '        return {"x": x}',
  '    return {}',
  '',
  '# trailing comment',
  'value = 1',
].join('\n')
const funcs = findPythonFunctions(sample)
assert.deepEqual(funcs, [
  { name: 'outer', start: 3, end: 10 },
  { name: 'inner', start: 8, end: 9 },
  { name: 'decorated', start: 13, end: 19 },
])
assert.deepEqual(functionAt(sample, 4), { name: 'outer', start: 3, end: 10 })
assert.equal(functionAt(sample, 9)?.name, 'inner')
assert.equal(functionAt(sample, 13)?.name, 'decorated')
assert.equal(functionAt(sample, 15)?.name, 'decorated')
assert.equal(functionAt(sample, 2), null)
assert.equal(functionAt(sample, 12), null)
assert.equal(functionAt(sample, 21), null)
assert.equal(functionAt(sample, 22), null)

// An edit inside a function must recompute its exact end boundary.
const edited = sample.replace('    return inner(a) + b', '    return inner(a) + b\n    # extra edited comment\n    total = 1')
const editedOuter = findPythonFunctions(edited)?.find((fn) => fn.name === 'outer')
assert.deepEqual(editedOuter, { name: 'outer', start: 3, end: 12 })
assert.equal(functionAt(edited, 12)?.name, 'outer')
assert.equal(functionAt(edited, 13), null)

// Single-line def, class method and trailing comments.
const oneLine = 'def one(): return 1\nclass Box:\n    def method(self):\n        return 2  # note\n\n# after'
assert.deepEqual(findPythonFunctions(oneLine), [
  { name: 'one', start: 0, end: 0 },
  { name: 'method', start: 2, end: 3 },
])

// Unbalanced brackets, unterminated strings and invalid bodies are not treated as functions.
assert.equal(findPythonFunctions('def broken(x:\n    return x'), null)
assert.equal(findPythonFunctions('def broken():\n    s = "unterminated\n    pass'), null)
assert.equal(findPythonFunctions('def broken():\n    """unterminated\n    pass'), null)
assert.equal(findPythonFunctions('def no_body():\nvalue = 1'), null)
assert.deepEqual(findPythonFunctions(''), [])
pass('python function boundaries and edits')

// 3. Source drafts for line, selection, group, function and whole cell.
const code = [
  'import numpy as np',
  '',
  'def estimate(x, y):',
  '    n = len(x)',
  '    w = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x * x) - np.sum(x) ** 2)',
  '    b = np.mean(y) - w * np.mean(x)',
  '    return w, b',
  '',
  'print(estimate([1, 2], [2, 4]))',
].join('\n')
const lines = code.split('\n')

const lineDraft = buildSourceDraft({ lecture: 1, chapter: 2, cell: 9, scope: 'line', code: lines[4], startLine: 4, endLine: 4, edited: false })
assert.equal(lineDraft.ok, true)
assert.match(lineDraft.draft, /^L02, ячейка 9, строка 5 \(исходный код курса; совпадает с текущим кодом редактора\):/)
assert.ok(lineDraft.draft.includes(lines[4]))
assert.ok(!lineDraft.draft.includes('return w, b'))
assert.ok(!lineDraft.draft.includes('print(estimate'))

const selectionDraft = buildSourceDraft({ lecture: 2, chapter: 1, cell: 51, scope: 'selection', code: 'w = (n * np.sum(x * y)', startLine: 3, endLine: 4, edited: true })
assert.equal(selectionDraft.ok, true)
assert.match(selectionDraft.draft, /L03, ячейка 51, выделение в редакторе, строки 4–5 \(текущий код редактора; отличается от исходного кода курса\)/)
assert.ok(selectionDraft.draft.includes('w = (n * np.sum(x * y)'))
assert.ok(!selectionDraft.draft.includes('return w, b'))

const fn = functionAt(code, 4)
assert.deepEqual(fn, { name: 'estimate', start: 2, end: 6 })
const fnDraft = buildSourceDraft({ lecture: 1, chapter: 0, cell: 26, scope: 'function', code: lines.slice(2, 7).join('\n'), startLine: 2, endLine: 6, edited: false, functionName: 'estimate' })
assert.equal(fnDraft.ok, true)
assert.match(fnDraft.draft, /функция estimate, строки 3–7/)
assert.ok(fnDraft.draft.includes('def estimate(x, y):'))
assert.ok(!fnDraft.draft.includes('print(estimate'))

const groupDraft = buildSourceDraft({ lecture: 1, chapter: 2, cell: 9, scope: 'group', code: 'plt.scatter(x, y, s=10)', startLine: 8, endLine: 9, edited: false })
assert.match(groupDraft.draft, /команда, строки 9–10/)

const cellDraft = buildSourceDraft({ lecture: 1, chapter: 2, cell: 9, scope: 'cell', code, startLine: 0, endLine: lines.length - 1, edited: true })
assert.equal(cellDraft.ok, true)
assert.match(cellDraft.draft, /ячейка целиком, строки 1–9/)
assert.ok(cellDraft.draft.includes(code))
assert.ok(!cellDraft.draft.includes('```diff'))
assert.ok(!cellDraft.draft.includes('Авторский результат'))
pass('source drafts select only the chosen code')

// 4. No silent truncation: oversized selections are refused with narrowing advice.
const huge = 'x = 1\n'.repeat(1500)
const hugeDraft = buildSourceDraft({ lecture: 1, chapter: 0, cell: 9, scope: 'cell', code: huge, startLine: 0, endLine: 1499, edited: false })
assert.equal(hugeDraft.ok, false)
assert.match(hugeDraft.error, /не обрезаны и не отправлены/)
assert.match(hugeDraft.error, /Сузьте выбор/)
assert.match(hugeDraft.error, /выберите отдельную строку, функцию или выделите короткий фрагмент/)
assert.ok(!hugeDraft.error.includes('x = 1\n'))
assert.equal('draft' in hugeDraft, false)
const maxCode = 'a'.repeat(MAX_MESSAGE_CHARS)
const maxFail = buildSourceDraft({ lecture: 1, chapter: 0, cell: 9, scope: 'line', code: maxCode, startLine: 0, endLine: 0, edited: false, question: '' })
assert.equal(maxFail.ok, false)
pass('message limit refuses oversized data without truncation')

// 5. Line explanation draft (existing per-line explanation entry point).
const explanationDraft = buildLineExplanationDraft({ lecture: 2, cell: 51, code: lines.slice(2, 5).join('\n'), startLine: 2, endLine: 4, edited: true, selectedLine: 3 })
assert.equal(explanationDraft.ok, true)
assert.match(explanationDraft.draft, /L03, ячейка 51, команда, строки 3–5 \(текущий код редактора; отличается/)
assert.ok(explanationDraft.draft.includes('def estimate(x, y):'))
assert.ok(explanationDraft.draft.includes('Подробнее объясни команду'))
assert.ok(!explanationDraft.draft.includes('print(estimate'))
const oneLineExplanation = buildLineExplanationDraft({ lecture: 1, cell: 9, code: lines[8], startLine: 8, endLine: 8, edited: false, selectedLine: 8 })
assert.match(oneLineExplanation.draft, /строка 9 \(исходный код курса; совпадает/)
assert.match(oneLineExplanation.draft, /Подробнее объясни строку 9/)
pass('line explanation drafts')

// 5b. Editable preset questions: only the trailing question changes, code,
// header, source, context and limits stay intact; failures pass through.
const presetSource = buildSourceDraft({
  lecture: 2, chapter: 1, cell: 51, scope: 'selection', code: 'w = (n * np.sum(x * y)', startLine: 3, endLine: 4, edited: false,
})
assert.equal(presetSource.ok, true)
const presetBody = presetSource.draft.slice(0, presetSource.draft.lastIndexOf('\n\nВопрос: '))
const expectedPresetQuestions = {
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
const distinctPresetQuestions = new Set()
for (const [preset, question] of Object.entries(expectedPresetQuestions)) {
  const result = withCodePreset(presetSource, preset)
  assert.equal(result.ok, true)
  assert.equal(result.question, question)
  assert.ok(result.draft.endsWith(`\n\nВопрос: ${question}`))
  assert.equal(result.draft.slice(0, result.draft.lastIndexOf('\n\nВопрос: ')), presetBody)
  assert.ok(result.draft.includes('w = (n * np.sum(x * y)'))
  assert.ok(result.draft.startsWith('L03, ячейка 51, выделение в редакторе, строки 4–5 (исходный код курса;'))
  assert.ok(!result.draft.includes('print(estimate'))
  assert.deepEqual(result.context, presetSource.context)
  assert.ok(result.question.length < 260)
  assert.match(result.question, /Не изменяй и не запускай код\./)
  assert.ok(result.draft.length <= MAX_MESSAGE_CHARS)
  distinctPresetQuestions.add(question)
}
assert.equal(distinctPresetQuestions.size, 6)
// The original outcome is never mutated.
assert.match(presetSource.question, /^Объясни этот фрагмент кода/)
assert.notEqual(withCodePreset(presetSource, 'steps').draft, presetSource.draft)

// "Свой вопрос" (custom) leaves an empty focused-question payload and keeps
// the full prepared code context, like a lecture text selection.
const customPreset = withCodePreset(presetSource, 'custom')
assert.equal(customPreset.ok, true)
assert.equal(customPreset.question, '')
assert.equal(customPreset.draft, `${presetBody}\n\nВопрос: `)
assert.ok(customPreset.draft.includes('w = (n * np.sum(x * y)'))
assert.deepEqual(customPreset.context, presetSource.context)
assert.equal(customPreset.context?.length, 1)
assert.equal(customPreset.context?.[0].kind, 'selection')

// Presets reuse the structured builders: line detail, diff and author cells.
const detailPreset = withCodePreset(explanationDraft, 'detail')
assert.equal(detailPreset.ok, true)
assert.equal(detailPreset.question, expectedPresetQuestions.detail)
assert.equal(detailPreset.draft.slice(0, detailPreset.draft.lastIndexOf('\n\nВопрос: ')), explanationDraft.draft.slice(0, explanationDraft.draft.lastIndexOf('\n\nВопрос: ')))
assert.ok(detailPreset.draft.includes('def estimate(x, y):'))
assert.ok(!detailPreset.draft.includes('print(estimate'))
assert.deepEqual(detailPreset.context, explanationDraft.context)

// Refusals and size-limit errors are returned untouched (same object/error).
for (const failed of [hugeDraft, maxFail]) {
  assert.equal(failed.ok, false)
  for (const preset of ['explain', 'steps', 'experiment', 'parameters', 'example', 'custom', 'detail']) {
    const result = withCodePreset(failed, preset)
    assert.strictEqual(result, failed)
    assert.equal('draft' in result, false)
  }
}
assert.match(withCodePreset(maxFail, 'explain').error, /выбранные данные занимают/)
// A replacement question can never silently push a draft past the limit.
const nearLimitOutcome = { ok: true, draft: 'a'.repeat(MAX_MESSAGE_CHARS - 2), question: '?' }
const nearLimitPreset = withCodePreset(nearLimitOutcome, 'explain')
assert.equal(nearLimitPreset.ok, false)
assert.match(nearLimitPreset.error, /не обрезаны и не отправлены/)
assert.match(nearLimitPreset.error, /Сузьте выбор/)
assert.ok(!nearLimitPreset.error.includes('aaaa'))
assert.equal('draft' in nearLimitPreset, false)
const exactlyLimitBody = 'a'.repeat(MAX_MESSAGE_CHARS - '\n\nВопрос: '.length - expectedPresetQuestions.steps.length)
const atLimitPreset = withCodePreset({ ok: true, draft: exactlyLimitBody }, 'steps')
assert.equal(atLimitPreset.ok, true)
assert.equal(atLimitPreset.draft.length, MAX_MESSAGE_CHARS)
pass('editable preset questions, custom and limits')

// 6. Changes: selected modified fragment OR bounded unified diff, no other cells.
const original = ['import numpy as np', '', 'def f(x):', '    y = x * 2', '    return y', 'old_tail = 1'].join('\n')
const current = ['import numpy as np', '', 'def f(x):', '    y = x * 3', '    z = y + 1', '    return z', 'old_tail = 1'].join('\n')
const diff = unifiedDiff(original, current)
assert.equal(diff.changed, true)
assert.ok(diff.diff.includes('-    y = x * 2'))
assert.ok(diff.diff.includes('+    y = x * 3'))
assert.ok(diff.diff.includes('+    z = y + 1'))
assert.ok(diff.diff.includes(' old_tail = 1'))
assert.ok(!diff.diff.includes('old_tail = 1\n+'))
assert.match(diff.diff, /@@ -\d+,\d+ \+\d+,\d+ @@/)
assert.equal(unifiedDiff(original, original).changed, false)

const withSelection = buildChangesDraft({
  lecture: 1, chapter: 2, cell: 59, originalCode: original, currentCode: current,
  selection: { text: '    y = x * 3', startLine: 3, endLine: 3 },
})
assert.equal(withSelection.ok, true)
assert.match(withSelection.draft, /исходный код курса и выбранный изменённый фрагмент/)
assert.ok(withSelection.draft.includes('Исходный код курса (полностью):'))
assert.ok(withSelection.draft.includes('+    z = y + 1') === false)
assert.ok(withSelection.draft.includes('old_tail = 1'))
assert.match(withSelection.draft, /Выбранный фрагмент из текущего редактора \(строка 4\)/)
assert.ok(withSelection.draft.includes('y = x * 3'))
assert.ok(!withSelection.draft.includes('return z'))

const withoutSelection = buildChangesDraft({ lecture: 1, chapter: 2, cell: 59, originalCode: original, currentCode: current })
assert.equal(withoutSelection.ok, true)
assert.match(withoutSelection.draft, /ограниченный diff/)
assert.ok(withoutSelection.draft.includes('```diff'))
assert.ok(withoutSelection.draft.includes('-    y = x * 2'))
assert.ok(withoutSelection.draft.includes('+    z = y + 1'))
assert.ok(!withoutSelection.draft.includes('old_tail = 1\n+'))
const unchanged = buildChangesDraft({ lecture: 1, chapter: 2, cell: 59, originalCode: original, currentCode: original })
assert.match(unchanged.draft, /совпадают/)

const hugeOriginal = Array.from({ length: 160 }, (_, i) => `line_${i} = "${'a'.repeat(70)}"`).join('\n')
const hugeCurrent = hugeOriginal.replaceAll('"aaaa', '"bbbb')
const hugeDiff = buildChangesDraft({ lecture: 1, chapter: 2, cell: 59, originalCode: hugeOriginal, currentCode: hugeCurrent })
assert.equal(hugeDiff.ok, false)
assert.match(hugeDiff.error, /Не удалось подготовить/)
assert.match(hugeDiff.error, /выделите/)
assert.strictEqual(withCodePreset(hugeDiff, 'steps'), hugeDiff)
assert.match(withCodePreset(hugeDiff, 'custom').error, /не обрезаны и не отправлены/)

const diffPreset = withCodePreset(withSelection, 'steps')
assert.equal(diffPreset.ok, true)
assert.match(diffPreset.draft, /^L02, ячейка 59: исходный код курса и выбранный изменённый фрагмент/)
assert.ok(diffPreset.draft.includes('Исходный код курса (полностью):'))
assert.ok(diffPreset.draft.includes('y = x * 3'))
assert.ok(diffPreset.draft.endsWith(`\n\nВопрос: ${expectedPresetQuestions.steps}`))
assert.deepEqual(diffPreset.context, withSelection.context)

// Comparing an emptied edited cell with the original is still possible.
const emptiedCell = buildChangesDraft({
  lecture: 1, chapter: 2, cell: 59, originalCode: original, currentCode: '',
})
assert.equal(emptiedCell.ok, true)
assert.ok(emptiedCell.draft.includes('-import numpy as np'))
assert.ok(emptiedCell.draft.includes('-    return y'))
const emptiedPreset = withCodePreset(emptiedCell, 'explain')
assert.equal(emptiedPreset.ok, true)
assert.equal(emptiedPreset.question, expectedPresetQuestions.explain)
assert.ok(emptiedPreset.draft.includes('-    return y'))
assert.deepEqual(emptiedPreset.context, emptiedCell.context)
pass('changes drafts and bounded diff')

// 7. Live result analysis: exact output, exact launch code, stale/fresh/unknown.
const traceback = 'Traceback (most recent call last):\n  File "<ipython-input-1>", line 2, in <module>\n    1 / 0\nZeroDivisionError: division by zero'
const launch = 'value = 1\nresult = value / 0'
const editedCode = 'value = 2\nresult = value / 0'
assert.equal(resultStale(launch, launch), 'fresh')
assert.equal(resultStale(launch, editedCode), 'stale')
assert.equal(resultStale(undefined, editedCode), 'unknown')
assert.equal(resultStale(launch, undefined), 'unknown')

const freshError = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: traceback, stderr: true }, outputIndex: 0, outputsCount: 2,
  result: { code: launch, ok: false, count: 7 }, currentCode: launch,
})
assert.equal(freshError.ok, true)
assert.match(freshError.draft, /вывод №1 из 2 \(stderr \/ ошибка; выполнение \[7\]; ошибка\)/)
assert.match(freshError.draft, /Статус: актуален/)
assert.ok(freshError.draft.includes(traceback))
assert.ok(freshError.draft.includes(launch))
assert.match(freshError.draft, /Разбери эту ошибку Python \(traceback\)/)
assert.ok(!freshError.draft.includes('точность'))

const staleError = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: traceback, stderr: true }, outputIndex: 0, outputsCount: 2,
  result: { code: launch, ok: false, count: 7 }, currentCode: editedCode,
})
assert.equal(staleError.ok, true)
assert.match(staleError.draft, /Статус: вывод устарел/)
assert.match(staleError.draft, /именно код, отправленный при запуске, а не текущий код редактора/)
assert.ok(staleError.draft.includes(launch))
assert.ok(!staleError.draft.includes(editedCode))
assert.ok(!staleError.draft.includes('value = 2'))
// Returning to matching code clears stale in the builder too.
assert.match(buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: traceback, stderr: true }, result: { code: launch, ok: false, count: 7 }, currentCode: launch,
}).draft, /Статус: актуален/)

const metricsDraft = buildOutputDraft({
  lecture: 2, chapter: 1, cell: 51,
  output: { text: 'RMSE: 0.421\nR2: 0.913' }, outputIndex: 1, outputsCount: 3,
  result: { code: 'print("RMSE: 0.421\\nR2: 0.913")', ok: true, count: 12 }, currentCode: 'print("RMSE: 0.421\\nR2: 0.913")',
})
assert.equal(metricsDraft.ok, true)
assert.match(metricsDraft.draft, /stdout \/ вывод/)
assert.match(metricsDraft.draft, /Объясни значения и метрики|Проанализируй этот вывод: объясни значения и метрики/)
assert.ok(metricsDraft.draft.includes('RMSE: 0.421\nR2: 0.913'))
assert.ok(!metricsDraft.draft.includes('Traceback'))

const unavailable = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: 'accuracy = 0.9' }, result: { code: undefined, ok: true, count: 3 }, currentCode: editedCode,
})
assert.equal(unavailable.ok, true)
assert.match(unavailable.draft, /код запуска недоступен/)
assert.match(unavailable.draft, /Не подставляй вместо него текущий код редактора/)
assert.ok(!unavailable.draft.includes('value = 2'))

const staleFlagged = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: 'old output' }, result: { code: undefined, ok: true, stale: true }, currentCode: editedCode,
})
assert.match(staleFlagged.draft, /вывод устарел/)
assert.ok(!staleFlagged.draft.includes(editedCode))

const authorDraft = buildOutputDraft({
  lecture: 1, chapter: 0, cell: 9,
  output: { text: 'Авторский вывод: MSE = 0.12' }, outputIndex: 0, outputsCount: 1,
  result: { code: 'author_code = 1' }, author: true,
})
assert.equal(authorDraft.ok, true)
assert.match(authorDraft.draft, /авторский результат/)
assert.match(authorDraft.draft, /относится к исходному коду лекции, а не к текущему коду редактора/)
assert.ok(authorDraft.draft.includes('author_code = 1'))
assert.ok(authorDraft.draft.includes('Авторский вывод: MSE = 0.12'))

const hugeOutput = buildOutputDraft({
  lecture: 1, chapter: 2, cell: 9,
  output: { text: 'row\n'.repeat(3000) }, result: { code: launch, ok: true, count: 1 }, currentCode: launch,
})
assert.equal(hugeOutput.ok, false)
assert.match(hugeOutput.error, /не обрезаны/)
assert.match(hugeOutput.error, /выберите другой, более короткий вывод/)
assert.ok(!hugeOutput.error.includes('row\nrow'))
assert.strictEqual(withCodePreset(hugeOutput, 'explain'), hugeOutput)
pass('live result, traceback, metrics, author output and stale contexts')

console.log('AI-04 static regressions: OK')
