// Regression checks for AI-03: original TeX in the lecture DOM, safe mixed
// selection extraction without code/outputs, and draft boundaries.
import assert from 'node:assert/strict'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import Markdown from 'react-markdown'
import { parseFragment } from 'parse5'
import { courseMarkdown } from '../src/courseTex.ts'
import {
  FORMULA_PRESETS,
  TEXT_PRESETS,
  analyzeSelectionSegments,
  buildSelectionDraft,
  collectSelectionSegments,
  composeFragment,
  isExcludedElement,
} from '../src/lectureSelection.ts'

const render = (source) =>
  renderToStaticMarkup(createElement(Markdown, courseMarkdown(source, { formulaControls: true })))

function walk(node, visit) {
  visit(node)
  for (const child of node.childNodes ?? []) walk(child, visit)
}
function attr(node, name) {
  return (node.attrs ?? []).find((item) => item.name === name)?.value
}
function classes(node) {
  return (attr(node, 'class') ?? '').split(/\s+/).filter(Boolean)
}
function findAll(root, predicate) {
  const found = []
  walk(root, (node) => {
    if (predicate(node)) found.push(node)
  })
  return found
}

// 1. TeX source is stored on the formula control; KaTeX renders a single copy.
const sample = [
  'Текст с $w_i$ и формулой $x < 0$.',
  '',
  '$$\\begin{aligned}',
  'a &= b \\\\',
  'c &= d',
  '\\end{aligned}$$',
  '',
  'Следующий абзац с $\\text{inputs\\_count}=6$ и `код $не формула$`.',
  '',
  '```python',
  'print("не формула $x$")',
  '```',
  '',
  '<script>window.__xss = 1</script>',
].join('\n')
const html = render(sample)
const fragment = parseFragment(html)
const formulas = findAll(fragment, (node) => node.tagName === 'button' && classes(node).includes('math-source'))
assert.equal(formulas.length, 4, 'all four formulas must be formula controls')
assert.equal(attr(formulas[0], 'data-tex'), 'w_i')
assert.equal(attr(formulas[0], 'data-math-display'), 'false')
assert.equal(attr(formulas[1], 'data-tex'), 'x < 0')
assert.equal(attr(formulas[2], 'data-tex'), '\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}')
assert.equal(attr(formulas[2], 'data-math-display'), 'true')
assert.equal(attr(formulas[3], 'data-tex'), '\\text{inputs\\_count}=6')
for (const formula of formulas) {
  assert.ok(attr(formula, 'aria-label').includes(attr(formula, 'data-tex')))
  assert.equal(findAll(formula, (node) => classes(node).includes('katex')).length, 1)
}
const katexNodes = findAll(fragment, (node) => classes(node).includes('katex'))
assert.equal(katexNodes.length, formulas.length, 'no duplicate KaTeX renderings')
assert.equal(
  findAll(
    fragment,
    (node) =>
      node.tagName === 'button' &&
      classes(node).includes('math-source') &&
      node.childNodes.some(
        (child) => classes(child).includes('katex') || classes(child).includes('katex-display'),
      ),
  ).length,
  formulas.length,
)
const codeNodes = findAll(fragment, (node) => node.tagName === 'code')
assert.ok(codeNodes.every((node) => !classes(node).includes('math-source')))
assert.ok(!findAll(fragment, (node) => node.tagName === 'pre').some((node) => attr(node, 'data-tex')))
assert.ok(!html.includes('<script'))
assert.ok(!html.includes('window.__xss'))
assert.ok(!dataTeHasEscaped(fragment))

function dataTeHasEscaped(root) {
  return findAll(root, (node) => node.tagName === 'button' && classes(node).includes('math-source')).some((node) =>
    attr(node, 'data-tex').includes('&lt;'),
  )
}
const rawFormula = parseFragment(render('Условие $a \\& b$ и $z^2$.'))
const rawFormulas = findAll(rawFormula, (node) => node.tagName === 'button' && classes(node).includes('math-source'))
assert.equal(rawFormulas.length, 2)
assert.equal(attr(rawFormulas[0], 'data-tex'), 'a \\& b')
assert.equal(attr(rawFormulas[1], 'data-tex'), 'z^2')

// 2. Pure extraction: mixed prose + inline formula, excluded code/pre/output, display TeX.
class El {
  constructor(tagName, attrs = {}, childNodes = []) {
    this.nodeType = 1
    this.tagName = tagName.toUpperCase()
    this.attrs = attrs
    this.childNodes = childNodes
  }
  getAttribute(name) {
    return this.attrs[name] ?? null
  }
}
class Txt {
  constructor(data) {
    this.nodeType = 3
    this.data = data
    this.nodeValue = data
  }
}
function rangeOver(selected, startContainer, startOffset, endContainer, endOffset) {
  const nodes = new Set(selected)
  return {
    startContainer,
    startOffset,
    endContainer,
    endOffset,
    intersectsNode(node) {
      return nodes.has(node)
    },
  }
}
function selectedTree(node, selected) {
  selected.add(node)
  for (const child of node.childNodes ?? []) selectedTree(child, selected)
  return selected
}

const before = new Txt('До формулы ')
const renderedFormula = new Txt('x2')
const formula = new El('button', { class: 'math-source math-source-inline', 'data-tex': 'x^2 + \\frac{1}{2}', 'data-math-display': 'false' }, [renderedFormula])
const after = new Txt(' и после ')
const inlineCode = new El('code', {}, [new Txt('секрет_кода')])
const tail = new Txt(' конец.')
const p1 = new El('p', {}, [before, formula, after, inlineCode, tail])
const p2Text = new Txt('Во втором абзаце есть ещё текст.')
const p2 = new El('p', {}, [p2Text])
const displayTex = '\\begin{aligned}\n a &= b \\\\\n c &= d\n\\end{aligned}'
const displayFormula = new El('button', { class: 'math-source math-source-display', 'data-tex': displayTex, 'data-math-display': 'true' }, [new Txt('a=b')])
const caption = new Txt(' Подпись после.')
const p3 = new El('p', {}, [displayFormula, caption])
const pre = new El('pre', {}, [new El('code', {}, [new Txt('print("код")\n')])])
const textarea = new El('textarea', {}, [new Txt('редактор')])
const output = new El('div', { class: 'output' }, [new Txt('вывод_ячейки')])
const normalButton = new El('button', {}, [new Txt('обычная кнопка')])
const root1 = new El('div', { class: 'lecture-md', 'data-cell': '8' }, [p1, p2, pre, textarea, output, normalButton])
const root2 = new El('div', { class: 'lecture-md', 'data-cell': '10' }, [p3])
const selected = new Set()
for (const root of [root1, root2]) selectedTree(root, selected)
const mixedRange = rangeOver(selected, before, 0, caption, caption.data.length)
const mixed = collectSelectionSegments([root1, root2], mixedRange)
const mixedText = composeFragment(mixed)
assert.equal(
  mixedText,
  'До формулы $x^2 + \\frac{1}{2}$ и после конец.\n\nВо втором абзаце есть ещё текст.\n\n$$\n' +
    displayTex +
    '\n$$\n\nПодпись после.',
)
assert.ok(!mixedText.includes('x2'), 'rendered KaTeX text must not replace original TeX')
assert.ok(!mixedText.includes('секрет_кода'))
assert.ok(!mixedText.includes('print('))
assert.ok(!mixedText.includes('редактор'))
assert.ok(!mixedText.includes('вывод_ячейки'))
assert.ok(!mixedText.includes('обычная кнопка'))

const partialText = new Txt('Привет мир')
const partialRange = rangeOver(new Set([partialText]), partialText, 3, partialText, 6)
assert.equal(composeFragment(collectSelectionSegments([new El('p', {}, [partialText])], partialRange)), 'вет')

const onlyFormula = analyzeSelectionSegments([{ type: 'break', block: true }, { type: 'formula', tex: displayTex, display: true }, { type: 'break', block: true }])
assert.equal(onlyFormula.kind, 'formula')
assert.equal(onlyFormula.tex, displayTex)
assert.equal(onlyFormula.display, true)

assert.equal(isExcludedElement('code', ''), true)
assert.equal(isExcludedElement('pre', ''), true)
assert.equal(isExcludedElement('textarea', ''), true)
assert.equal(isExcludedElement('div', 'live-cell'), true)
assert.equal(isExcludedElement('div', 'output'), true)
assert.equal(isExcludedElement('div', 'katex'), true)
assert.equal(isExcludedElement('p', ''), false)

// 3. Draft contains only the selected fragment and question; presets are explicit.
assert.ok(TEXT_PRESETS.some((item) => item.label === 'Объяснить проще'))
assert.ok(TEXT_PRESETS.some((item) => item.label === 'Подробнее'))
assert.ok(TEXT_PRESETS.some((item) => item.label === 'Пример'))
assert.ok(TEXT_PRESETS.some((item) => item.label === 'Математика'))
const formulaLabels = FORMULA_PRESETS.map((item) => item.label)
assert.deepEqual(formulaLabels, ['Обозначения', 'Вывод', 'Геометрия', 'Численный пример', 'Python'])
const draft = buildSelectionDraft(onlyFormula, FORMULA_PRESETS[0].question)
assert.equal(draft, `Фрагмент:\n$$\n${displayTex}\n$$\n\nВопрос: ${FORMULA_PRESETS[0].question}`)
assert.equal(buildSelectionDraft({ fragment: 'Текст $x_i$', kind: 'text' }, ''), 'Фрагмент:\nТекст $x_i$\n\nВопрос: ')
assert.ok(!draft.includes('cell-'))
console.log('AI-03 static regressions: OK')
