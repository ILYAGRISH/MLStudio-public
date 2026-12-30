export type L05TemplateChoice = 'author' | 'reserve'

export type L05Templates = {
  codes: {
    '15': string
    '16': string
    '19': string
  }
}

export const L05_TEMPLATE_CELLS = [15, 16, 19] as const
export const L05_WEIGHT_FILES = new Set(['lc_mnist_weights.txt', 'lc_cifar10_weights.txt'])
export const L05_RESERVE_UNAVAILABLE_MESSAGE =
  'Резерв недоступен. Показан код для авторских весов. Чтобы запустить его, выберите „Авторские веса“ в подготовке лекции.'

export function isL05TemplateCell(cellId: number) {
  return (L05_TEMPLATE_CELLS as readonly number[]).includes(cellId)
}

const CHOICE_KEY = 'mlstudio:L05:weights-choice'
let choiceFallback: L05TemplateChoice = 'author'

export function parseL05Templates(value: unknown): L05Templates | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const raw = value as { codes?: unknown }
  if (!raw.codes || typeof raw.codes !== 'object' || Array.isArray(raw.codes)) return null
  const codes = raw.codes as Record<string, unknown>
  for (const id of ['15', '16', '19']) {
    if (!Object.prototype.hasOwnProperty.call(codes, id)) return null
    const code = codes[id]
    if (typeof code !== 'string' || !code.trim()) return null
  }
  return { codes: { '15': codes['15'] as string, '16': codes['16'] as string, '19': codes['19'] as string } }
}

export function readL05TemplateChoice(): L05TemplateChoice {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const stored = window.sessionStorage.getItem(CHOICE_KEY)
      if (stored === 'reserve' || stored === 'author') {
        choiceFallback = stored
        return stored
      }
    }
  } catch { /* sessionStorage can be unavailable */ }
  return choiceFallback
}

export function writeL05TemplateChoice(choice: L05TemplateChoice) {
  choiceFallback = choice
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) window.sessionStorage.setItem(CHOICE_KEY, choice)
  } catch { /* sessionStorage can be unavailable */ }
}

export function isL05WeightStep(step: { action?: string; files?: string[] }) {
  if (step.action === 'asset:lc_mnist_weights.txt' || step.action === 'asset:lc_cifar10_weights.txt') return true
  return (step.files ?? []).some((name) => L05_WEIGHT_FILES.has(name))
}

export function L05TemplatesChoice({
  available,
  selected,
  unavailable,
  editedCells,
  onSelect,
}: {
  available: boolean
  selected: L05TemplateChoice
  unavailable: boolean
  editedCells: number[]
  onSelect: (choice: L05TemplateChoice) => void
}) {
  const reserveActive = selected === 'reserve' && available
  return <section className="l05-templates" aria-label="Веса для №15, 16 и 19">
    <div className="l05-templates-head">
      <b>Веса для №15, 16 и 19</b>
      <span>
        Резерв ML Studio — пара весов уже в приложении. Две линейные модели ML Studio обучены независимо.
        Точность на 10 000 тестовых изображений каждого набора: MNIST 92,34%, CIFAR-10 38,32%.
        Шаблоны отличаются от авторских. Выбор ничего не скачивает и не меняет.
      </span>
    </div>
    <div className="l05-templates-options" role="group" aria-label="Источник весов L05">
      <button type="button"
        className={`secondary l05-source-option${selected === 'author' ? ' is-active' : ''}`}
        aria-pressed={selected === 'author'}
        onClick={() => onSelect('author')}>
        Авторские веса
      </button>
      <button type="button"
        className={`secondary l05-source-option${selected === 'reserve' ? ' is-active' : ''}`}
        aria-pressed={selected === 'reserve'}
        disabled={!available}
        title={!available ? 'Резерв ML Studio недоступен' : undefined}
        onClick={() => onSelect('reserve')}>
        Использовать резерв ML Studio
      </button>
    </div>
    {reserveActive && <div className="l05-templates-status" role="status">
      <b>Выбран резерв ML Studio</b>
      <span>Инструкция: №15 → №16 → №19. Файлы весов не скачиваются и не меняются; выбор ничего не запускает.</span>
    </div>}
    {unavailable && <div className="l05-templates-warning" role="alert">
      <b>{L05_RESERVE_UNAVAILABLE_MESSAGE}</b>
    </div>}
    {editedCells.length > 0 && <p className="l05-templates-edits">
      Ваши правки в №{editedCells.join(', №')} сохраняются при переключении и остаются в приоритете.
    </p>}
  </section>
}
