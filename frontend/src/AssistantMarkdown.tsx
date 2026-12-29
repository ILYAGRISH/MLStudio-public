import { Children, isValidElement, useEffect, useRef, useState, type ReactNode } from 'react'
import Markdown, { type Components, type Options } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeKatex from 'rehype-katex'
import type { Element, Root, Text } from 'hast'
import { Check, Copy } from 'lucide-react'

export async function copyText(text: string) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // Fall through to the selection-based fallback.
  }
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  let copied = false
  try {
    copied = document.execCommand('copy')
  } catch {
    copied = false
  }
  area.remove()
  return copied
}

export function CopyButton({ text, label, className = '' }: { text: string; label: string; className?: string }) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  return (
    <button
      type="button"
      className={'ai-copy ' + className}
      aria-label={label}
      title={copied ? 'Скопировано' : label}
      disabled={!text}
      onClick={async () => {
        if (await copyText(text)) {
          setCopied(true)
          window.clearTimeout(timer.current)
          timer.current = window.setTimeout(() => setCopied(false), 1600)
        }
      }}
    >
      {copied ? <Check size={15} /> : <Copy size={15} />}
      <span>{copied ? 'Скопировано' : 'Копировать'}</span>
    </button>
  )
}

function textOf(children: ReactNode): string {
  return Children.toArray(children)
    .map((child) => {
      if (typeof child === 'string' || typeof child === 'number') return String(child)
      if (isValidElement<{ children?: ReactNode }>(child)) return textOf(child.props.children)
      return ''
    })
    .join('')
}

function CodeFence({ children }: { children?: ReactNode }) {
  const child = Children.toArray(children)[0]
  let language = ''
  let code = ''
  if (isValidElement<{ className?: string; children?: ReactNode }>(child)) {
    language = /(?:^|\s)language-([\w+#.-]+)/.exec(child.props.className || '')?.[1] ?? ''
    code = textOf(child.props.children)
  }
  return (
    <div className="ai-code">
      <div className="ai-code-head">
        <span>{language || 'код'}</span>
        <CopyButton text={code} label="Скопировать блок кода" />
      </div>
      <pre>{children}</pre>
    </div>
  )
}

const components: Components = {
  a: ({ children, ...props }) => (
    <a {...props} target="_blank" rel="noopener noreferrer nofollow">
      {children}
    </a>
  ),
  img: ({ alt }) => <span className="ai-md-image">[Изображение: {alt || 'без описания'}]</span>,
  pre: ({ children }) => <CodeFence>{children}</CodeFence>,
  table: ({ children }) => (
    <div className="ai-table-wrap">
      <table>{children}</table>
    </div>
  ),
}

// Math is converted to placeholders before Markdown parsing and restored as
// text nodes, so no raw HTML is enabled and code spans are left untouched.
const mathTokens =
  /```[\s\S]*?```|~~~[\s\S]*?~~~|(`+)[\s\S]*?\1|(?<block>\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])|(?<paren>\\\([\s\S]+?\\\))|(?<inline>\$(?!\$)(?:\\.|[^$\\\n])+?\$)/g

export function assistantMarkdown(source: string): Options {
  const formulas: Element[] = []
  const children = source.replace(mathTokens, (match, ...args: any[]) => {
    const { block, paren, inline } = args.at(-1)
    const raw = block ?? paren ?? inline
    if (!raw) return match
    const tex = raw.startsWith('$$')
      ? raw.slice(2, -2)
      : raw.startsWith('\\[')
        ? raw.slice(2, -2)
        : raw.startsWith('\\(')
          ? raw.slice(2, -2)
          : raw.slice(1, -1)
    const display = Boolean(block)
    const id = formulas.length
    formulas.push({
      type: 'element',
      tagName: 'code',
      properties: { className: [display ? 'math-display' : 'math-inline'] },
      children: [{ type: 'text', value: tex.trim() }],
    })
    return `\uE000${id}\uE001`
  })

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
    rehypePlugins: [() => restoreMath, [rehypeKatex, { strict: 'ignore', throwOnError: false }]],
  }
}

export function AssistantMarkdown({ content }: { content: string }) {
  return (
    <Markdown {...assistantMarkdown(content)} components={components} />
  )
}
