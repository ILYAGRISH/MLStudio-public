// Lightweight integrity check for the static L10 Attention viewer data.
// Usage: node --experimental-strip-types scripts/check-l10-attention-data.mjs
import {
  L10_ATTENTION_EOS,
  L10_ATTENTION_EXAMPLES,
  L10_ATTENTION_STATS,
  L10_ATTENTION_VOCAB,
} from '../src/l10AttentionData.ts'

function fail(message) {
  console.error('FAIL: ' + message)
  process.exit(1)
}
function assert(condition, message) {
  if (!condition) fail(message)
}

const stats = L10_ATTENTION_STATS
assert(stats.savedExamples === 8, 'savedExamples must be 8')
assert(stats.errorExamples === 2, 'errorExamples must be 2')
assert(stats.testPhrases === 298, 'testPhrases must be 298')
assert(stats.exactMatches === 296, 'exactMatches must be 296')
assert(stats.savedExamples !== stats.testPhrases, '8 saved examples are not 298 test phrases')
assert(L10_ATTENTION_EXAMPLES.length === stats.savedExamples, 'viewer examples count mismatch')
assert(L10_ATTENTION_EXAMPLES.filter((item) => !item.exactMatch).length === stats.errorExamples,
  'real error examples count mismatch')

const knownErrors = new Set([
  'я рад что у меня есть друг иногда',
  'я рад что у них есть друг иногда',
])
const seenErrors = new Set()
let correctExamples = 0
let errorExamples = 0
let rowsChecked = 0

for (const [index, item] of L10_ATTENTION_EXAMPLES.entries()) {
  const label = `example ${index + 1}`
  assert(typeof item.source === 'string' && item.source.trim(), `${label}: empty source`)
  assert(typeof item.reference === 'string' && item.reference.trim(), `${label}: empty reference`)
  assert(typeof item.prediction === 'string' && item.prediction.trim(), `${label}: empty prediction`)
  assert(Array.isArray(item.sourceTokens) && item.sourceTokens.length >= 2, `${label}: bad source tokens`)
  assert(Array.isArray(item.predictedTokens) && item.predictedTokens.length >= 2, `${label}: bad predicted tokens`)
  assert(item.sourceTokens.at(-1) === L10_ATTENTION_EOS, `${label}: source must end with <EOS>`)
  assert(item.predictedTokens.at(-1) === L10_ATTENTION_EOS, `${label}: prediction must end with <EOS>`)
  assert(!item.sourceTokens.slice(0, -1).includes(L10_ATTENTION_EOS), `${label}: <EOS> inside source`)
  assert(!item.predictedTokens.slice(0, -1).includes(L10_ATTENTION_EOS), `${label}: <EOS> inside prediction`)
  assert(item.sourceTokens.length <= 9, `${label}: source exceeds 9 words + <EOS>`)
  assert(item.predictedTokens.length <= 10, `${label}: prediction exceeds 10 decoder steps`)
  assert(item.sourceTokens.slice(0, -1).join(' ') === item.source.trim(), `${label}: source words/tokens mismatch`)
  assert(item.predictedTokens.slice(0, -1).join(' ') === item.prediction.trim(), `${label}: prediction words/tokens mismatch`)
  assert(Array.isArray(item.probabilities), `${label}: missing probability matrix`)
  assert(item.probabilities.length === item.predictedTokens.length, `${label}: matrix rows != predicted tokens`)
  for (const [rowIndex, row] of item.probabilities.entries()) {
    assert(Array.isArray(row) && row.length === item.sourceTokens.length,
      `${label}: row ${rowIndex} width != source tokens`)
    let sum = 0
    for (const value of row) {
      assert(Number.isFinite(value) && value >= 0 && value <= 1,
        `${label}: bad probability ${value}`)
      sum += value
    }
    assert(Math.abs(sum - 1) <= 1e-5, `${label}: row ${rowIndex} sum ${sum} != 1`)
    rowsChecked++
  }
  for (const token of [...item.sourceTokens, ...item.predictedTokens]) {
    if (token !== L10_ATTENTION_EOS) assert(typeof token === 'string' && token.length > 0, `${label}: empty token`)
  }
  if (item.exactMatch) {
    correctExamples++
    assert(item.prediction.trim() === item.reference.trim(), `${label}: exact example differs from reference`)
    assert(!seenErrors.has(item.source), `${label}: error example marked exact`)
  } else {
    errorExamples++
    assert(item.prediction.trim() !== item.reference.trim(), `${label}: error example equals reference`)
    assert(knownErrors.has(item.source), `${label}: unexpected error source ${item.source}`)
    seenErrors.add(item.source)
  }
}

assert(correctExamples === 6 && errorExamples === 2, 'expected 6 correct and 2 error examples')
assert(seenErrors.size === knownErrors.size, 'not all known real error examples are present')
assert(L10_ATTENTION_VOCAB.length === 49, 'expected 49 Russian vocabulary words')
assert(new Set(L10_ATTENTION_VOCAB).size === L10_ATTENTION_VOCAB.length, 'duplicate vocabulary word')
assert(!L10_ATTENTION_VOCAB.includes(L10_ATTENTION_EOS), 'special token in vocabulary')
const vocab = new Set(L10_ATTENTION_VOCAB)
for (const item of L10_ATTENTION_EXAMPLES) {
  for (const word of item.source.trim().split(/\s+/)) {
    assert(vocab.has(word), `example word outside vocabulary: ${word}`)
  }
}

console.log(`OK: ${L10_ATTENTION_EXAMPLES.length} saved examples (${correctExamples} correct, ${errorExamples} errors), ` +
  `${rowsChecked} probability rows, ${L10_ATTENTION_VOCAB.length} vocabulary words; ` +
  `stats=${stats.exactMatches}/${stats.testPhrases}.`)
