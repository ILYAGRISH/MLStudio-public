// Static regression checks for the editable Python syntax highlighter.
// Run: node --experimental-strip-types scripts/check-code-highlight.mjs
import assert from 'node:assert/strict'
import { tokenizePython } from '../src/pythonHighlight.ts'

const pass = (label) => console.log('PASS', label)
const kinds = (code) => tokenizePython(code).filter((t) => t.kind !== 'plain').map((t) => [t.kind, t.text])
const join = (code) => tokenizePython(code).map((t) => t.text).join('')

// 1. Exact text preservation, including CRLF-free multiline code, Russian
// strings, quotes, trailing newlines and empty trailing lines.
const samples = [
  '',
  '\n',
  'print("Привет, мир!")\n',
  'x = 1\n\n\n',
  'def f(x):\n    # комментарий с "кавычками" и #\n    return f"{x} — значение"\n',
  's = """первая\nвторая\nтретья"""\nt = \'\'\'a\nb\'\'\'',
  'a = "unterminated\nb = 2',
  'x = 0xFF + 0b1010 + 0o17 + 1_000.25e-3 + .5j\n',
  'if (x := 2) and not False:\n    pass\n',
  '<script>alert("x")</script> = 1  # <b>not html</b>',
]
for (const code of samples) {
  assert.equal(join(code), code, `token text must preserve source: ${JSON.stringify(code)}`)
  for (const token of tokenizePython(code)) assert.ok(token.text.length > 0, 'no empty tokens')
}
pass('exact source preservation and safe raw text')

// 2. Keywords purple, calls/functions light blue, strings green, numbers orange, comments gray.
assert.deepEqual(kinds('def foo(x):\n    return len(x) + 1\n'), [
  ['keyword', 'def'],
  ['function', 'foo'],
  ['keyword', 'return'],
  ['function', 'len'],
  ['number', '1'],
])
assert.deepEqual(kinds('print("Привет", 42, 3.14)'), [
  ['function', 'print'],
  ['string', '"Привет"'],
  ['number', '42'],
  ['number', '3.14'],
])
assert.deepEqual(kinds('True and None or False'), [
  ['keyword', 'True'],
  ['keyword', 'and'],
  ['keyword', 'None'],
  ['keyword', 'or'],
  ['keyword', 'False'],
])
assert.deepEqual(kinds('if (x) and foo (y): pass'), [
  ['keyword', 'if'],
  ['keyword', 'and'],
  ['function', 'foo'],
  ['keyword', 'pass'],
])
pass('token kinds')

// 3. Strings: prefixes, escapes, triple quotes, Russian text and "#' inside.
assert.deepEqual(kinds('s = r"a\\"b"; t = f"Привет {name}"'), [
  ['string', 'r"a\\"b"'],
  ['string', 'f"Привет {name}"'],
])
assert.deepEqual(kinds('s = """строка # не комментарий\n"кавычки" и \\""" конец""" # комментарий'), [
  ['string', '"""строка # не комментарий\n"кавычки" и \\""" конец"""'],
  ['comment', '# комментарий'],
])
assert.deepEqual(kinds("'it\\'s' # don't \"fail\""), [
  ['string', "'it\\'s'"],
  ['comment', "# don't \"fail\""],
])
// A '#' inside a string is not a comment; a quote inside a comment opens nothing.
assert.deepEqual(kinds('x = "a#b"  # c "d"'), [
  ['string', '"a#b"'],
  ['comment', '# c "d"'],
])
// Unterminated strings stop at line end and do not swallow following code.
assert.deepEqual(kinds('a = "oops\nb = 2'), [
  ['string', '"oops'],
  ['number', '2'],
])
pass('strings, prefixes, escapes, multiline and comments')

// 4. Numbers: bases, underscores, floats, exponents, imaginary and dot forms.
assert.deepEqual(kinds('a=0xFF; b=0b1010; c=0o17; d=1_000.25e-3; e=.5j; f=1.'), [
  ['number', '0xFF'],
  ['number', '0b1010'],
  ['number', '0o17'],
  ['number', '1_000.25e-3'],
  ['number', '.5j'],
  ['number', '1.'],
])
// Digits inside identifiers stay plain (and identifier names are not numbers).
assert.deepEqual(kinds('model_v2 = layer1 + x2'), [])
assert.deepEqual(kinds('r2_score(y, pred)'), [['function', 'r2_score']])
pass('numbers and identifiers')

// 5. Function names are only highlighted for calls/definitions, not plain names
// or attributes that are not called.
assert.deepEqual(kinds('value = obj.method\nresult = obj.method()'), [['function', 'method']])
assert.deepEqual(kinds('def estimate(x, y=1):\n    return x + y\n'), [
  ['keyword', 'def'],
  ['function', 'estimate'],
  ['number', '1'],
  ['keyword', 'return'],
])
// Cyrillic identifiers and strings survive unchanged.
assert.deepEqual(kinds('значение = "тест"\nпечать(значение)'), [
  ['string', '"тест"'],
  ['function', 'печать'],
])
// No HTML is produced: markup-like source stays plain/string text.
assert.deepEqual(kinds('<img src=x onerror=alert(1)>'), [
  ['function', 'alert'],
  ['number', '1'],
])
assert.ok(tokenizePython('<b>').every((t) => t.text === '<b>'))
pass('functions, Cyrillic identifiers and markup text')

console.log('Python highlighter regressions: OK')
