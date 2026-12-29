import assert from 'node:assert/strict'
import {budgetSnapshot, modelIssue, parseDraft, recommendBudget} from '../src/aiModelBudget.ts'

const profile = {temperature: 0.3, context_tokens: 15995, max_tokens: 8000}
const example = budgetSnapshot(profile)
assert.equal(example.input, 7995)
assert.equal(example.response, 8000)
assert.equal(example.inputShare + example.responseShare, 1)
assert.equal(example.tight, false)
assert.equal(modelIssue({temperature: 0, context_tokens: 512, max_tokens: 64}), '')
assert.equal(modelIssue({temperature: 2, context_tokens: 131072, max_tokens: 8192}), '')

for (const patch of [
  {temperature: NaN}, {temperature: -0.01}, {temperature: 2.01},
  {context_tokens: 511, max_tokens: 64}, {context_tokens: 131073}, {context_tokens: NaN},
  {max_tokens: NaN}, {max_tokens: 63}, {max_tokens: 8193}, {max_tokens: 64.5},
  {context_tokens: 8000}, {context_tokens: 1024},
]) {
  const draft = {...profile, ...patch}
  assert.ok(modelIssue(draft))
  const snapshot = budgetSnapshot(draft)
  assert.ok(snapshot.input >= 0 && Number.isFinite(snapshot.input))
  assert.equal(snapshot.tight, false)
  assert.equal(modelIssue(recommendBudget(draft)), '')
}

const tight = budgetSnapshot({...profile, context_tokens: 8192})
assert.equal(tight.input, 192)
assert.equal(tight.tight, true)
assert.equal(tight.recommendedAnswer, 4096)
assert.equal(budgetSnapshot({...profile, context_tokens: 8192, max_tokens: 6144}).tight, false)
for (const [window, expected] of [[512,256],[8192,4096],[15995,7997],[32768,8192],[131072,8192]]) {
  const result = recommendBudget({...profile, temperature: 1, context_tokens: window})
  assert.deepEqual(result, {temperature: 0.3, context_tokens: window, max_tokens: expected})
}
assert.deepEqual(parseDraft('0,', true), {text: '0,', value: 0})
assert.equal(parseDraft('0,3', true).value, 0.3)
assert.equal(parseDraft('.5', true).value, 0.5)
assert.ok(Number.isNaN(parseDraft('', false).value))
assert.equal(parseDraft('15\u00a0995', false).value, 15995)
assert.equal(parseDraft('1.5', false), null)
assert.equal(parseDraft('1,2,3', true), null)
console.log('AI settings: limits, context budget, recommendations and numeric drafts OK')
