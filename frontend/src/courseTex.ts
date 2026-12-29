import type { Element, Root, Text } from 'hast'
import type { Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeRaw from 'rehype-raw'
import rehypeSanitize from 'rehype-sanitize'
import rehypeKatex from 'rehype-katex'

// Jupyter допускает начало и конец формулы на одной строке с $$.
// В Markdown такой префикс может стать метаданными блока, а не частью формулы.
// Сначала пропускаем код, HTML-теги и экранированные доллары. Внутри $$…$$
// допустимы и одиночные доллары (например, \text{$x<0$} в L05).
const literal = /(?<ticks>`+)[\s\S]*?\k<ticks>|<(?<tag>code|pre)\b[^>]*>[\s\S]*?<\/\k<tag>>|<\/?[a-zA-Z][^<>\n]*>|\\\$/
const blockMath = /\$\$(?<block>[\s\S]+?)\$\$/
// В L01 встречается лишний слеш у закрывающего $ на конце строки.
// В L07 у валюты после \$ есть ещё один $: первый входит в формулу.
const inlineMath = /\$(?!\$)(?<inline>(?:\\[^\n]|[^$\\])+?)(?:\\\$(?=[\r\n]|$)|\$)/
const environment = /\\begin\{(?<env>equation\*?|align\*?)\}[\s\S]*?\\end\{\k<env>\}/
const notebookTokens = new RegExp(
  [literal, blockMath, inlineMath, environment].map((pattern) => pattern.source).join('|'), 'g',
)

function normalizeTex(tex: string) {
  // Не обрезать пробел в команде «\ » на конце строки (L09, LSTM).
  return tex
    .replace(/^\s*\\\(([\s\S]*)\\\)\s*$/, '$1')
    .replace(/✭/g, '\\star ')
    .replace(/ϴ/g, '\\Theta ')
    .replace(/\\text\{\$([^$]+)\$\}/g, '$1')
    .replace(/\\text\{\\\\\}/g, '\\setminus ')
    // Только текстовые имена (inputs_count, F1_score, …), не индексы x_i.
    .replace(/\\text\{[^{}]*\}/g, (label) => label.replace(/(?<!\\)_/g, '\\_'))
    .replace(/\\begin\{eqnarray\*?\}([\s\S]*?)\\end\{eqnarray\*?\}/g, (_, rows: string) =>
      `\\begin{aligned}${rows.replace(/&\s*=\s*&/g, '& =')}\\end{aligned}`)
}

export function courseMarkdown(source: string, options: { formulaControls?: boolean } = {}): Options {
  const formulaControls = options.formulaControls === true
  const formulas: Element[] = []
  const children = source.replace(notebookTokens, (match, ...args) => {
    const { block, inline, env } = args.at(-1)
    if (!block && !inline && !env) return match
    const tex = normalizeTex(block ?? inline ?? match)
    const display = !inline || tex.includes('\n') || /\\tag\b/.test(tex)
    const id = formulas.length
    // In the L02/L03 pilot keep the original TeX expression in the DOM on a
    // focusable formula control. KaTeX still renders the single visual formula.
    // Other lectures keep the original read-only KaTeX markup unchanged.
    formulas.push({
      type: 'element',
      tagName: formulaControls ? 'button' : 'code',
      properties: formulaControls
        ? {
            type: 'button',
            className: ['math-source', display ? 'math-source-display' : 'math-source-inline'],
            dataTex: tex,
            dataMathDisplay: display ? 'true' : 'false',
            ariaLabel: `Формула: ${tex}. Выбрать для вопроса ИИ.`,
            title: 'Нажмите или нажмите Enter, чтобы спросить ИИ об этой формуле',
          }
        : { className: [display ? 'math-display' : 'math-inline'] },
      children: formulaControls
        ? [
            {
              type: 'element',
              tagName: 'code',
              properties: { className: [display ? 'math-display' : 'math-inline'] },
              children: [{ type: 'text', value: tex }],
            },
          ]
        : [{ type: 'text', value: tex }],
    })
    return `\uE000${id}\uE001`
  })

  // Восстанавливаем только текстовые узлы после очистки HTML. Так TeX не
  // интерпретируется как разметка, в том числе в подписях <center> и таблицах.
  function restoreMath(node: Root | Element) {
    if (!formulas.length) return
    for (let i = node.children.length - 1; i >= 0; --i) {
      const child = node.children[i]
      if (child.type === 'element') restoreMath(child)
      if (child.type !== 'text' || !child.value.includes('\uE000')) continue
      const parts = child.value.split(/\uE000(\d+)\uE001/).map((value, j): Text | Element =>
        j % 2 && formulas[+value] ? formulas[+value] : { type: 'text', value },
      )
      node.children.splice(i, 1, ...parts)
    }
  }

  return {
    children,
    remarkPlugins: [remarkGfm],
    rehypePlugins: [
      rehypeRaw, rehypeSanitize, () => restoreMath,
      // В ноутбуках \color{red}{W} выделяет только W, а не остаток строки.
      [rehypeKatex, { colorIsTextColor: true, strict: 'ignore' }],
    ],
  }
}
