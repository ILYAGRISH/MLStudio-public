// Проверяем конечную разметку читалки: успешный вызов KaTeX сам по себе
// не обнаружит пропавшее начало формулы или захваченный следующий абзац.
import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import Markdown from 'react-markdown'
import { courseMarkdown } from '../src/courseTex.ts'

const render = (source) => renderToStaticMarkup(createElement(Markdown, courseMarkdown(source, { formulaControls: true })))
const example = render(String.raw`$$f(x)=\begin{cases}
0,&\text{$x<0$}\\
x,&x\geq 0
\end{cases}$$
Следующий абзац с $w_i$.
$$a=b\tag{1}$$ $$\text{inputs_count}=6$$`)
assert.match(example, /<annotation[^>]*>f\(x\)=\\begin\{cases\}/)
assert.match(example, /<\/button>\s*Следующий абзац с <button[^>]*><span class="katex">/)
assert.equal(example.match(/class="katex-display"/g)?.length, 3)
assert.match(example, /class="tag"/)
assert.match(example, /class="math-source[^"]*"[^>]*data-tex="w_i"/)
assert.match(render('`$x$`'), /<code>\$x\$<\/code>/)
assert.match(render('<center><em>$R^2$</em></center>'), /<em><button[^>]*><span class="katex">/)

const folder = new URL('../../../MSU/', import.meta.url)
const files = readdirSync(folder).filter((name) => /^L\d+.*\.ipynb$/.test(name))
assert.ok(files.length, 'В ../MSU нет лекций')
let total = 0
let display = 0
for (const file of files) {
  const { cells } = JSON.parse(readFileSync(new URL(file, folder), 'utf8'))
  for (const [index, cell] of cells.entries()) {
    if (index < 2 || cell.cell_type !== 'markdown') continue
    const source = [cell.source].flat().join('').trim()
    if (!/\$|\\begin\{/.test(source)) continue
    const html = render(source)
    const location = `${file}, ячейка ${index}`
    assert.doesNotMatch(html, /katex-error|\uE000|<annotation[^>]*>\s*<\/annotation>/, location)
    // Не считаем валюту внутри формул и примеры кода разделителями.
    const prose = html.replace(/<math\b[^>]*>.*?<\/math>|<code\b[^>]*>.*?<\/code>/gs, '')
      .replace(/<[^>]+>/g, '')
    assert.doesNotMatch(prose, /\$\$|\\(?:begin|end|frac|text|dfrac)\{|(?<!\d)\$/, location)
    total += html.match(/class="katex"/g)?.length ?? 0
    display += html.match(/class="katex-display"/g)?.length ?? 0
  }
}
console.log(`Лекций: ${files.length}. Формул: ${total} (блочных: ${display}, строчных: ${total - display}).`)
