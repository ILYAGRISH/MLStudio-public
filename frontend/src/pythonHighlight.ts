// Pure Python tokenizer for the editable course code editor.
// It never returns HTML: the UI renders token text through React text nodes,
// so source code is escaped by React. `tokens.map(t => t.text).join('')`
// always equals the original `code` string.
export type PythonTokenKind = 'plain' | 'keyword' | 'function' | 'string' | 'number' | 'comment'

export type PythonToken = {
  kind: PythonTokenKind
  text: string
}

export const PYTHON_KEYWORDS: ReadonlySet<string> = new Set([
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
  'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally',
  'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal',
  'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
])

const IDENT_START = /[A-Za-z_\u0080-\uFFFF]/
const IDENT_PART = /[A-Za-z0-9_\u0080-\uFFFF]/
const STRING_START = /^(?:[rRbBuUfF]{1,2})?('''|"""|'|")/
const NUMBER_START = /^(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?[jJ]?)/

function isDigit(ch: string | undefined) {
  return ch != null && ch >= '0' && ch <= '9'
}

/** Tokenize Python source preserving every character, including newlines. */
export function tokenizePython(code: string): PythonToken[] {
  const tokens: PythonToken[] = []
  const n = code.length
  let i = 0
  let plainStart = 0

  const flushPlain = (end: number) => {
    if (end > plainStart) tokens.push({ kind: 'plain', text: code.slice(plainStart, end) })
  }
  const push = (kind: PythonTokenKind, text: string, end: number, from: number) => {
    flushPlain(from)
    tokens.push({ kind, text })
    plainStart = end
  }

  while (i < n) {
    const ch = code[i]

    // Comment: from # to the end of the line (newline stays plain).
    if (ch === '#') {
      let end = code.indexOf('\n', i)
      if (end < 0) end = n
      push('comment', code.slice(i, end), end, i)
      i = end
      continue
    }

    // String (optionally prefixed): single, double or triple quoted.
    if (ch === '"' || ch === "'" || /[rRbBuUfF]/.test(ch)) {
      const opening = STRING_START.exec(code.slice(i))
      // A string prefix must not continue a longer identifier: when we are at
      // the start of a new token this is guaranteed by the scanning loop.
      if (opening) {
        const quote = opening[1]
        let end = i + opening[0].length
        const triple = quote.length === 3
        while (end < n) {
          const c = code[end]
          if (c === '\\') {
            end += 2
            continue
          }
          if (code.startsWith(quote, end)) {
            end += quote.length
            break
          }
          if (!triple && (c === '\n' || c === '\r')) break
          end++
        }
        if (end > n) end = n
        push('string', code.slice(i, end), end, i)
        i = end
        continue
      }
    }

    // Identifier, keyword or function name (identifier immediately before "(").
    if (IDENT_START.test(ch)) {
      let end = i + 1
      while (end < n && IDENT_PART.test(code[end])) end++
      const word = code.slice(i, end)
      let probe = end
      while (probe < n && (code[probe] === ' ' || code[probe] === '\t')) probe++
      const kind: PythonTokenKind = PYTHON_KEYWORDS.has(word)
        ? 'keyword'
        : code[probe] === '('
          ? 'function'
          : 'plain'
      if (kind === 'plain') {
        i = end
        continue
      }
      push(kind, word, end, i)
      i = end
      continue
    }

    // Number: decimal/float/exponent/imaginary and 0x/0b/0o bases.
    if (isDigit(ch) || (ch === '.' && isDigit(code[i + 1]))) {
      const match = NUMBER_START.exec(code.slice(i))
      if (match) {
        const end = i + match[0].length
        push('number', match[0], end, i)
        i = end
        continue
      }
    }

    i++
  }
  flushPlain(n)
  return tokens
}
