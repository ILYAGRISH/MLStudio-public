import { useEffect, useRef, useState } from 'react'
import type { LectureSetupInfo } from './useLectureInstall'
import type { useLectureInstall } from './useLectureInstall'

export type L06WeightSelection =
  | { kind: 'author'; file: '2layer.pt' }
  | { kind: 'reserve'; file: '2layer-mlstudio.pt'; accuracy: number | null }
  | { kind: 'trained'; file: string; accuracy: number | null }

const SELECTION_KEY = 'mlstudio:L06:weights-selection'
const OLD_SOURCE_KEY = 'mlstudio:L06:weights-source'
const AUTHOR_FILE = '2layer.pt'
const RESERVE_FILE = '2layer-mlstudio.pt'
const TRAINED_RE = /^2layer-trained-[0-9a-f]{12}\.pt$/
const accuracyFormat = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 })
let selectionFallback: L06WeightSelection = { kind: 'author', file: AUTHOR_FILE }

function validAccuracy(value: unknown): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1)
}

function parseSelection(raw: string | null): L06WeightSelection | null {
  if (!raw) return null
  try {
    const value = JSON.parse(raw) as Record<string, unknown>
    if (!value || typeof value !== 'object' || Array.isArray(value)) return null
    if (value.kind === 'author') return { kind: 'author', file: AUTHOR_FILE }
    if (value.kind === 'reserve' && value.file === RESERVE_FILE && validAccuracy(value.accuracy)) {
      return { kind: 'reserve', file: RESERVE_FILE, accuracy: value.accuracy }
    }
    if (value.kind === 'trained' && typeof value.file === 'string' && TRAINED_RE.test(value.file) && validAccuracy(value.accuracy)) {
      return { kind: 'trained', file: value.file, accuracy: value.accuracy }
    }
    return null
  } catch {
    return null
  }
}

export function readL06WeightSelection(): L06WeightSelection {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const parsed = parseSelection(window.sessionStorage.getItem(SELECTION_KEY))
      if (parsed) {
        selectionFallback = parsed
        return parsed
      }
      const legacy = window.sessionStorage.getItem(OLD_SOURCE_KEY)
      if (legacy === 'author' || legacy === 'reserve') {
        const migrated: L06WeightSelection = legacy === 'author'
          ? { kind: 'author', file: AUTHOR_FILE }
          : { kind: 'reserve', file: RESERVE_FILE, accuracy: null }
        window.sessionStorage.setItem(SELECTION_KEY, JSON.stringify(migrated))
        window.sessionStorage.removeItem(OLD_SOURCE_KEY)
        selectionFallback = migrated
        return migrated
      }
      if (legacy) window.sessionStorage.removeItem(OLD_SOURCE_KEY)
    }
  } catch { /* sessionStorage can be unavailable */ }
  return selectionFallback
}

export function writeL06WeightSelection(selection: L06WeightSelection) {
  selectionFallback = selection
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      window.sessionStorage.setItem(SELECTION_KEY, JSON.stringify(selection))
      window.sessionStorage.removeItem(OLD_SOURCE_KEY)
    }
  } catch { /* sessionStorage can be unavailable */ }
}

export function l06AuthorSelection(): L06WeightSelection {
  return { kind: 'author', file: AUTHOR_FILE }
}

export function l06ReserveSelection(accuracy: number | null): L06WeightSelection {
  return { kind: 'reserve', file: RESERVE_FILE, accuracy: validAccuracy(accuracy) ? accuracy : null }
}

export function l06TrainedSelection(file: string, accuracy: number | null): L06WeightSelection | null {
  if (!TRAINED_RE.test(file)) return null
  return { kind: 'trained', file, accuracy: validAccuracy(accuracy) ? accuracy : null }
}

export function l06TrainedFile(setup: LectureSetupInfo | null): string | null {
  const file = setup?.l06?.trained_file
  return typeof file === 'string' && TRAINED_RE.test(file) ? file : null
}

export function l06SelectionTarget(selection: L06WeightSelection, setup: LectureSetupInfo | null): string | null {
  if (!setup?.l06 || selection.kind === 'author') return null
  return selection.file
}

export function l06SelectionAvailability(
  selection: L06WeightSelection,
  setup: LectureSetupInfo | null,
): 'ready' | 'missing' | 'unknown' | 'legacy' {
  if (!setup?.l06) return 'legacy'
  if (selection.kind === 'author') return setup.files.includes(AUTHOR_FILE) ? 'ready' : 'missing'
  if (selection.kind === 'reserve') return setup.l06.reserve_ready ? 'ready' : 'missing'
  const current = l06TrainedFile(setup)
  return current && current === selection.file ? 'ready' : 'unknown'
}

export function l06SelectionLabel(selection: L06WeightSelection): string {
  if (selection.kind === 'reserve') return `Резервные веса ML Studio (${RESERVE_FILE})`
  if (selection.kind === 'trained') return `Самостоятельно обученные (${selection.file})`
  return `Авторские веса (${AUTHOR_FILE})`
}

export function l06SelectionAccuracyText(selection: L06WeightSelection): string | null {
  if (selection.kind === 'author' || selection.accuracy === null) return null
  const formatted = formatL06Accuracy(selection.accuracy)
  return formatted ? `Точность при выборе: ${formatted}.` : null
}

export function l06SelectionIssue(selection: L06WeightSelection, setup: LectureSetupInfo | null): string | null {
  if (!setup?.l06 || selection.kind === 'author') return null
  const availability = l06SelectionAvailability(selection, setup)
  if (availability === 'missing') {
    if (selection.kind === 'reserve') {
      return `Выбранный резервный файл ${RESERVE_FILE} сейчас недоступен: код №10/№12 остаётся привязан к нему, авторские веса не подставляются автоматически.`
    }
    return `Выбранный файл ${selection.file} сейчас недоступен: код №10/№12 остаётся привязан к нему, авторские веса не подставляются автоматически.`
  }
  if (availability === 'unknown') {
    return `Наличие выбранного файла ${selection.file} не проверено: сервер сообщает только о последнем результате обучения (другой файл или сведений нет). Код №10/№12 остаётся привязан к ${selection.file}; авторские веса не подставляются автоматически.`
  }
  return null
}

export function l06SelectionShortIssue(selection: L06WeightSelection, setup: LectureSetupInfo | null): string | null {
  if (!setup?.l06 || selection.kind === 'author') return null
  const availability = l06SelectionAvailability(selection, setup)
  if (availability === 'missing') return `выбранный файл ${selection.file} недоступен`
  if (availability === 'unknown') return `наличие ${selection.file} не проверено`
  return null
}

export function formatL06Accuracy(value: number | null | undefined): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) return null
  return `${accuracyFormat.format(value * 100)}%`
}

function accuracyLine(value: number | null | undefined): string | null {
  const formatted = formatL06Accuracy(value)
  return formatted ? `Точность на тесте CIFAR-10 (10 000 примеров): ${formatted}.` : null
}

export function L06Weights({
  setup,
  installed,
  install,
  selection,
  onSelectionChange,
  editedCells,
}: {
  setup: LectureSetupInfo | null
  installed: boolean
  install: ReturnType<typeof useLectureInstall>
  selection: L06WeightSelection
  onSelectionChange: (selection: L06WeightSelection) => void
  editedCells: number[]
}) {
  const [pending, setPending] = useState<'author' | 'reserve' | null>(null)
  const pendingBusy = useRef(false)
  const pendingAction = useRef<string | null>(null)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const l06 = setup?.l06
  const busy = install.busy
  const authorReady = Boolean(setup?.files.includes(AUTHOR_FILE))
  const reserveReady = Boolean(l06?.reserve_ready)
  const reserveAvailable = Boolean(l06?.reserve_available)
  const trainedFile = l06TrainedFile(setup)
  const trainedAccuracy = l06?.trained_accuracy ?? null
  const torchReady = Boolean(setup?.packages.includes('torch'))
  const trainingAvailable = installed && torchReady
  const availability = l06SelectionAvailability(selection, setup)
  const selectionIssue = l06SelectionIssue(selection, setup)
  const selectionAcc = l06SelectionAccuracyText(selection)
  const selectedIsCurrentTrained = selection.kind === 'trained' && selection.file === trainedFile
  const selectedIsOldTrained = selection.kind === 'trained' && trainedFile !== null && selection.file !== trainedFile
  const reserveAccuracy = formatL06Accuracy(l06?.reserve_accuracy)
  const trainedAccuracyText = accuracyLine(trainedAccuracy)

  useEffect(() => {
    if (pending && busy) pendingBusy.current = true
    if (!pending) {
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    if (pending === 'author' && authorReady) {
      onSelectionChange(l06AuthorSelection())
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    if (pending === 'reserve' && reserveReady) {
      onSelectionChange(l06ReserveSelection(l06?.reserve_accuracy ?? null))
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    const active = install.busy && install.action === pendingAction.current
    if (pendingBusy.current && active) pendingBusy.current = true
    if (!busy && pendingBusy.current) {
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
    } else if (!busy && !install.available) {
      setPending(null)
      pendingAction.current = null
    }
  }, [pending, busy, install.action, install.available, authorReady, reserveReady, l06?.reserve_accuracy, onSelectionChange])

  function chooseAuthor() {
    if (busy) return
    if (authorReady) {
      onSelectionChange(l06AuthorSelection())
      setPending(null)
      return
    }
    if (!install.available) return
    setPending('author')
    pendingBusy.current = false
    pendingAction.current = 'asset:2layer.pt'
    install.start('asset:2layer.pt')
  }

  function chooseReserve() {
    if (busy) return
    if (reserveReady) {
      onSelectionChange(l06ReserveSelection(l06?.reserve_accuracy ?? null))
      setPending(null)
      return
    }
    if (!install.available || !reserveAvailable) return
    setPending('reserve')
    pendingBusy.current = false
    pendingAction.current = 'weights:reserve'
    install.start('weights:reserve')
  }

  function useTrained(file: string, accuracy: number | null) {
    const next = l06TrainedSelection(file, accuracy)
    if (next) onSelectionChange(next)
  }

  function startTraining() {
    if (busy || !install.available || !trainingAvailable) return
    setConfirmOpen(false)
    install.start('weights:train')
  }

  const authorBusy = busy && install.action === 'asset:2layer.pt'
  const reserveBusy = busy && install.action === 'weights:reserve'
  const trainBusy = busy && install.action === 'weights:train'

  return <div className="l06-weights">
    <div className="l06-weight-options">
      <div className="l06-weight-option">
        <button type="button" className={`secondary l06-weight-button${selection.kind === 'author' ? ' is-active' : ''}`}
          aria-pressed={selection.kind === 'author'}
          disabled={busy || (!authorReady && !install.available)}
          title={!authorReady && !install.available ? 'Автоматическая загрузка недоступна' : undefined}
          onClick={chooseAuthor}>
          {authorBusy ? 'Скачивание…' : authorReady ? 'Использовать авторские веса' : 'Скачать авторские веса'}
        </button>
        <small>{authorReady ? '2layer.pt уже есть в storage\\live\\L06.' : 'Скачает 2layer.pt; если файл уже есть — выберет сразу.'}</small>
      </div>
      <div className="l06-weight-option">
        <button type="button" className={`secondary l06-weight-button${selection.kind === 'reserve' ? ' is-active' : ''}`}
          aria-pressed={selection.kind === 'reserve'}
          disabled={busy || (!reserveReady && (!install.available || !reserveAvailable))}
          title={!reserveReady && !reserveAvailable ? 'Резервные веса недоступны в этой копии' : undefined}
          onClick={chooseReserve}>
          {reserveBusy ? 'Подготовка резерва…' : 'Использовать резервные веса ML Studio'}
        </button>
        <small>
          {reserveReady
            ? `Копия ${RESERVE_FILE} из дистрибутива уже готова.${reserveAccuracy ? ` Тест CIFAR-10: ${reserveAccuracy}.` : ''}`
            : reserveAvailable
              ? 'Копия из дистрибутива ML Studio, без сети; после подготовки резерв будет выбран.'
              : 'Резервные веса недоступны в этой копии.'}
        </small>
      </div>
      <div className="l06-weight-option">
        <button type="button" className="secondary l06-weight-button"
          disabled={busy || !install.available || !trainingAvailable}
          title={!trainingAvailable ? 'Нужны установленное ядро Jupyter и пакет torch' : !install.available ? 'Автоматическая подготовка недоступна' : undefined}
          onClick={() => setConfirmOpen(true)}>
          Обучить самостоятельно
        </button>
        <small>
          {!installed
            ? 'Сначала установите ядро Jupyter.'
            : !torchReady
              ? 'Сначала установите пакет torch (шаг PyTorch и torchvision).'
              : 'Обучение FCNet на CIFAR-10 на CPU; запуск только после подтверждения.'}
        </small>
      </div>
    </div>
    {confirmOpen && <div className="l06-train-confirm" role="region" aria-label="Подтверждение обучения">
      <p>
        CIFAR-10, ~162 МБ при отсутствии, 50 000 обучающих, 10 000 тестовых, CPU,
        может занять несколько минут, закрытие окна не остановит.
      </p>
      <p>После обучения веса не переключатся автоматически — нажмите «Использовать обученные».</p>
      <div className="l06-train-confirm-actions">
        <button type="button" className="primary" onClick={startTraining}>Начать обучение</button>
        <button type="button" className="secondary" onClick={() => setConfirmOpen(false)}>Отмена</button>
      </div>
    </div>}
    {trainBusy && <div className="l06-train-progress" role="status">{install.message || 'Обучение выполняется…'}</div>}
    <div className="l06-selection-block" role="status">
      <b>Текущий выбор: {l06SelectionLabel(selection)}</b>
      {selectionAcc && <span>{selectionAcc}</span>}
      {availability === 'missing' && selection.kind === 'author' && <span className="l06-warning">Файл 2layer.pt не найден.</span>}
      {selectionIssue && <span className="l06-warning">{selectionIssue}</span>}
      <span className="l06-reminder">После смены весов повторите №8 → №10 → №12 → №14; старые результаты не относятся к новому источнику.</span>
    </div>
    {trainedFile && <div className="l06-trained-result">
      <b>Последний результат обучения</b>
      <span>
        Файл: <code>{trainedFile}</code>
        {trainedAccuracyText ? ` · ${trainedAccuracyText}` : ''}
      </span>
      <small>Результат обучения не меняет текущий выбор автоматически.</small>
      {selectedIsOldTrained && <span className="l06-warning">
        Новый результат отличается от выбранного файла {selection.file}. Код №10/№12 пока остаётся привязан к {selection.file}; выберите явно: новые обученные, старые обученные, резерв или авторские веса.
      </span>}
      <div className="l06-trained-actions">
        <button type="button" className={`secondary l06-weight-button${selectedIsCurrentTrained ? ' is-active' : ''}`}
          aria-pressed={selectedIsCurrentTrained}
          disabled={busy}
          onClick={() => useTrained(trainedFile, trainedAccuracy)}>
          {selectedIsCurrentTrained ? 'Обученные веса выбраны' : selectedIsOldTrained ? 'Использовать новые обученные' : 'Использовать обученные'}
        </button>
        {selectedIsOldTrained && <button type="button" className="secondary l06-weight-button is-active"
          aria-pressed={true}
          disabled={busy}
          onClick={() => onSelectionChange(selection)}>
          Оставить старые обученные ({selection.file})
        </button>}
      </div>
    </div>}
    {editedCells.length > 0 && <p className="l06-edit-warning">
      В №{editedCells.join(', №')} есть ваши правки: они в приоритете, подстановка имени весов к ним не применяется.
      Чтобы применить выбранные веса, нажмите «Восстановить» в нужной ячейке.
    </p>}
  </div>
}
