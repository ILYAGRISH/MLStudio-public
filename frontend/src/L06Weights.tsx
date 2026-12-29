import { useEffect, useRef, useState } from 'react'
import type { LectureSetupInfo } from './useLectureInstall'
import type { useLectureInstall } from './useLectureInstall'

export type L06WeightSource = 'author' | 'reserve' | 'trained'

const SOURCE_KEY = 'mlstudio:L06:weights-source'
let sourceFallback: L06WeightSource = 'author'

export function readL06WeightSource(): L06WeightSource {
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) {
      const stored = window.sessionStorage.getItem(SOURCE_KEY)
      if (stored === 'author' || stored === 'reserve' || stored === 'trained') return stored
    }
  } catch { /* sessionStorage can be unavailable */ }
  return sourceFallback
}

export function writeL06WeightSource(source: L06WeightSource) {
  sourceFallback = source
  try {
    if (typeof window !== 'undefined' && window.sessionStorage) window.sessionStorage.setItem(SOURCE_KEY, source)
  } catch { /* sessionStorage can be unavailable */ }
}

export function l06TrainedFile(setup: LectureSetupInfo | null): string | null {
  const file = setup?.l06?.trained_file
  return typeof file === 'string' && /^2layer-trained-[0-9a-f]{12}\.pt$/.test(file) ? file : null
}

export function l06WeightTarget(source: L06WeightSource, setup: LectureSetupInfo | null): string | null {
  if (!setup?.l06) return null
  if (source === 'reserve') return setup.l06.reserve_ready ? '2layer-mlstudio.pt' : null
  if (source === 'trained') return l06TrainedFile(setup)
  return null
}

export function l06WeightSourceLabel(source: L06WeightSource, setup: LectureSetupInfo | null): string {
  if (source === 'reserve') return 'Резервные веса ML Studio (2layer-mlstudio.pt)'
  if (source === 'trained') {
    const file = l06TrainedFile(setup)
    return file ? `Самостоятельно обученные (${file})` : 'Самостоятельно обученные (файл не найден)'
  }
  return 'Авторские веса (2layer.pt)'
}

export function formatL06Accuracy(value: number | null | undefined): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) return null
  return `${(value * 100).toFixed(1).replace('.', ',')}%`
}

function accuracyLine(kind: 'reserve' | 'trained', setup: LectureSetupInfo | null): string | null {
  const value = kind === 'reserve' ? setup?.l06?.reserve_accuracy : setup?.l06?.trained_accuracy
  const formatted = formatL06Accuracy(value)
  if (!formatted) return null
  return kind === 'reserve'
    ? `Точность резервных весов на тесте CIFAR-10 (10 000 примеров): ${formatted}.`
    : `Точность обученных весов на тесте CIFAR-10 (10 000 примеров): ${formatted}.`
}

export function L06Weights({
  setup,
  installed,
  install,
  source,
  onSourceChange,
  editedCells,
}: {
  setup: LectureSetupInfo | null
  installed: boolean
  install: ReturnType<typeof useLectureInstall>
  source: L06WeightSource
  onSourceChange: (source: L06WeightSource) => void
  editedCells: number[]
}) {
  const [pending, setPending] = useState<'author' | 'reserve' | null>(null)
  const pendingBusy = useRef(false)
  const pendingAction = useRef<string | null>(null)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const l06 = setup?.l06
  const busy = install.busy
  const authorReady = Boolean(setup?.files.includes('2layer.pt'))
  const reserveReady = Boolean(l06?.reserve_ready)
  const reserveAvailable = Boolean(l06?.reserve_available)
  const trainedFile = l06TrainedFile(setup)
  const torchReady = Boolean(setup?.packages.includes('torch'))
  const trainingAvailable = installed && torchReady
  const target = l06WeightTarget(source, setup)
  const activeAccuracy = source === 'reserve'
    ? accuracyLine('reserve', setup)
    : source === 'trained' ? accuracyLine('trained', setup) : null

  useEffect(() => {
    if (pending && busy) pendingBusy.current = true
    if (!pending) {
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    const active = install.busy && install.action === pendingAction.current
    if (pendingBusy.current && active) pendingBusy.current = true
    if (pending === 'author' && authorReady) {
      onSourceChange('author')
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    if (pending === 'reserve' && reserveReady) {
      onSourceChange('reserve')
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
      return
    }
    if (!busy && pendingBusy.current) {
      setPending(null)
      pendingBusy.current = false
      pendingAction.current = null
    } else if (!busy && !install.available) {
      setPending(null)
      pendingAction.current = null
    }
  }, [pending, busy, install.action, install.available, authorReady, reserveReady, onSourceChange])

  function chooseAuthor() {
    if (busy) return
    if (authorReady) {
      onSourceChange('author')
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
      onSourceChange('reserve')
      setPending(null)
      return
    }
    if (!install.available || !reserveAvailable) return
    setPending('reserve')
    pendingBusy.current = false
    pendingAction.current = 'weights:reserve'
    install.start('weights:reserve')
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
    <p className="l06-weights-intro">
      Резервные веса ML Studio и самостоятельное обучение — та же FCNet, но другие веса:
      график и точность будут отличаться от авторского результата.
    </p>
    <div className="l06-active-source" role="status">
      <b>Активный источник весов: {l06WeightSourceLabel(source, setup)}</b>
      {activeAccuracy && <span>{activeAccuracy}</span>}
      {source !== 'author' && !target && <span className="l06-warning">Выбранный источник недоступен: код №10 и №12 не изменён. Выберите другой вариант.</span>}
      <span className="l06-reminder">После смены весов повторите №8 → №10 → №12 → №14; старые результаты не относятся к новому источнику.</span>
    </div>
    {editedCells.length > 0 && <p className="l06-edit-warning">
      В №{editedCells.join(', №')} есть ваши правки: они в приоритете, подстановка имени весов к ним не применяется.
      Чтобы применить выбранные веса, нажмите «Восстановить» в нужной ячейке.
    </p>}
    <div className="l06-weight-options">
      <div className="l06-weight-option">
        <button type="button" className={`secondary l06-weight-button${source === 'author' ? ' is-active' : ''}`}
          aria-pressed={source === 'author'}
          disabled={busy || (!authorReady && !install.available)}
          title={!authorReady && !install.available ? 'Автоматическая загрузка недоступна' : undefined}
          onClick={chooseAuthor}>
          {authorBusy ? 'Скачивание…' : authorReady ? 'Использовать авторские веса' : 'Скачать авторские веса'}
        </button>
        <small>{authorReady ? 'Авторский файл 2layer.pt уже есть в storage\\live\\L06.' : 'Скачает авторский 2layer.pt; если файл уже есть — выберет его сразу.'}</small>
      </div>
      <div className="l06-weight-option">
        <button type="button" className={`secondary l06-weight-button${source === 'reserve' ? ' is-active' : ''}`}
          aria-pressed={source === 'reserve'}
          disabled={busy || (!reserveReady && (!install.available || !reserveAvailable))}
          title={!reserveReady && !reserveAvailable ? 'Резервные веса недоступны в этой копии' : undefined}
          onClick={chooseReserve}>
          {reserveBusy ? 'Подготовка резерва…' : 'Использовать резервные веса ML Studio'}
        </button>
        <small>
          {reserveReady
            ? `Копия 2layer-mlstudio.pt из дистрибутива ML Studio уже готова.${accuracyLine('reserve', setup) ? ` ${accuracyLine('reserve', setup)}` : ''}`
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
    {trainedFile && <div className="l06-trained-block">
      <div>
        <b>Самостоятельно обученные веса: {trainedFile}</b>
        {accuracyLine('trained', setup) && <small>{accuracyLine('trained', setup)}</small>}
      </div>
      <button type="button" className={`secondary l06-weight-button${source === 'trained' ? ' is-active' : ''}`}
        aria-pressed={source === 'trained'}
        disabled={busy}
        onClick={() => onSourceChange('trained')}>
        Использовать обученные
      </button>
    </div>}
  </div>
}
