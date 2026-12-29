// Limits mirror Profile in backend/ai_settings.py.
export type ModelBudgetFields = { temperature: number; context_tokens: number; max_tokens: number }
export type ModelBudgetProfile = ModelBudgetFields & { name: string; model: string }
export type ModelBudgetRevision = Partial<ModelBudgetFields>
const maxAnswer = 8192
const tokenFormatter = new Intl.NumberFormat('ru-RU')
const percentFormatter = new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: 2 })
export const formatTokens = (value: number) => tokenFormatter.format(value)
export const formatPercent = (share: number) => percentFormatter.format(share)

// Preserve an unfinished decimal, e.g. "0,", until the input loses focus.
export function parseDraft(raw: string, decimal: boolean) {
  const text = raw.replace(/\s/g, '')
  if (!(decimal ? /^\d*(?:[.,]\d*)?$/ : /^\d*$/).test(text)) return null
  return { text, value: text ? Number(text.replace(',', '.')) : NaN }
}

function issues({temperature, context_tokens: window, max_tokens: answer}: ModelBudgetFields) {
  const temperatureInvalid = !Number.isFinite(temperature) || temperature < 0 || temperature > 2
  const windowInvalid = !Number.isInteger(window) || window < 512 || window > 131072
  const answerInvalid = !Number.isInteger(answer) || answer < 64 || answer > maxAnswer
  const conflict = !windowInvalid && !answerInvalid && answer >= window
  const issue = temperatureInvalid ? 'Укажите температуру от 0 до 2.'
    : windowInvalid ? 'Укажите окно контекста от 512 до 131 072 токенов.'
    : answerInvalid ? 'Укажите лимит ответа от 64 до 8 192 токенов.'
    : conflict ? 'Лимит ответа должен быть меньше окна контекста. Уменьшите лимит, чтобы осталось место для вопроса.'
    : ''
  return { issue, temperatureInvalid, windowInvalid, responseInvalid: answerInvalid || conflict }
}

export const modelIssue = (profile: ModelBudgetFields) => issues(profile).issue

export function recommendBudget({context_tokens}: ModelBudgetFields): ModelBudgetFields {
  const window = Number.isFinite(context_tokens)
    ? Math.min(131072, Math.max(512, Math.floor(context_tokens))) : 8192
  return { temperature: 0.3, context_tokens: window, max_tokens: Math.min(maxAnswer, Math.floor(window / 2)) }
}

export function budgetSnapshot(profile: ModelBudgetFields) {
  const validation = issues(profile)
  const hasBasis = !validation.windowInvalid && !validation.responseInvalid
  const input = hasBasis ? profile.context_tokens - profile.max_tokens : 0
  const inputShare = hasBasis ? input / profile.context_tokens : 0
  return {
    ...validation, hasBasis, input, inputShare,
    response: hasBasis ? profile.max_tokens : 0,
    responseShare: hasBasis ? 1 - inputShare : 0,
    tight: !validation.issue && inputShare < 0.25,
    recommendedAnswer: recommendBudget(profile).max_tokens,
  }
}
