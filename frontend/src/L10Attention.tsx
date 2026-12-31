import { useEffect, useId, useMemo, useState } from 'react'
import {
  L10_ATTENTION_EOS,
  L10_ATTENTION_EXAMPLES,
  L10_ATTENTION_STATS,
  L10_ATTENTION_VOCAB,
  type L10AttentionExample,
} from './l10AttentionData'
import './l10Attention.css'

type DiffKind = 'same' | 'removed' | 'added'
type DiffToken = { word: string; kind: DiffKind }
type SelectedCell = { row: number; col: number } | null

let pendingOpenRequest = false

function contentTokens(tokens: string[]) {
  return tokens.filter(token => token !== L10_ATTENTION_EOS)
}

function wordDiff(reference: string[], prediction: string[]) {
  const n = reference.length
  const m = prediction.length
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = reference[i] === prediction[j]
        ? 1 + dp[i + 1][j + 1]
        : Math.max(dp[i + 1][j], dp[i][j + 1])
    }
  }
  const referenceOut: DiffToken[] = []
  const predictionOut: DiffToken[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (reference[i] === prediction[j]) {
      referenceOut.push({ word: reference[i], kind: 'same' })
      predictionOut.push({ word: prediction[j], kind: 'same' })
      i++; j++
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      referenceOut.push({ word: reference[i], kind: 'removed' })
      i++
    } else {
      predictionOut.push({ word: prediction[j], kind: 'added' })
      j++
    }
  }
  while (i < n) referenceOut.push({ word: reference[i++], kind: 'removed' })
  while (j < m) predictionOut.push({ word: prediction[j++], kind: 'added' })
  return { referenceOut, predictionOut }
}

function probabilityText(value: number) {
  return `${value.toFixed(6).replace('.', ',')} · ${(value * 100).toFixed(2).replace('.', ',')}%`
}

function cellFill(value: number) {
  const p = Math.min(1, Math.max(0, value))
  const from = [244, 240, 255]
  const to = [91, 62, 203]
  const rgb = from.map((base, i) => Math.round(base + (to[i] - base) * p))
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`
}

function cellInk(value: number) {
  return value > 0.52 ? '#ffffff' : '#241a4d'
}

function openPanel(): boolean {
  const panel = document.getElementById('l10-attention-analog')
  if (!(panel instanceof HTMLDetailsElement)) return false
  panel.open = true
  panel.scrollIntoView({ block: 'start', behavior: 'smooth' })
  panel.querySelector('summary')?.focus({ preventScroll: true })
  return true
}

function DiffLine({ label, tokens }: { label: string; tokens: DiffToken[] }) {
  return <div className="l10-att-diff-line">
    <span className="l10-att-diff-label">{label}:</span>{' '}
    {tokens.map((token, index) => <span key={`${token.word}-${index}`}
      className={`l10-att-diff-token${token.kind === 'same' ? '' : ` is-${token.kind}`}`}>
      {token.word}
    </span>)}
  </div>
}

function Heatmap({
  example, exampleNumber, selected, onSelect,
}: {
  example: L10AttentionExample
  exampleNumber: number
  selected: SelectedCell
  onSelect: (cell: SelectedCell) => void
}) {
  const tableId = useId().replace(/:/g, '')
  const noteId = `${tableId}-note`
  const columns = example.sourceTokens
  const rows = example.predictedTokens
  const selectedValue = selected ? example.probabilities[selected.row]?.[selected.col] : undefined
  const selectedRow = selected ? rows[selected.row] : undefined
  const selectedCol = selected ? columns[selected.col] : undefined

  return <div className="l10-att-heat">
    <div className="l10-att-heat-head">
      <b>Как работает внимание при переводе</b>
      <span id={noteId}>Цвет и число — вероятность внимания к слову входа; в строке сумма 1. Это не уверенность в переводе.</span>
    </div>
    <div className="l10-att-matrix-wrap">
      <table className="l10-att-matrix" aria-labelledby={`${tableId}-caption`} aria-describedby={noteId}>
        <caption id={`${tableId}-caption`} className="l10-att-sr">
          Матрица внимания для примера {exampleNumber}: строки — слова перевода модели, столбцы — слова исходной фразы и EOS.
        </caption>
        <thead>
          <tr>
            <th scope="col" className="l10-att-corner"><span className="l10-att-sr">Слова перевода ↓ / слова входа →</span><span aria-hidden="true">↓ / →</span></th>
            {columns.map((token, col) => <th key={`${token}-${col}`} scope="col" className="l10-att-col-head">
              <span className={token === L10_ATTENTION_EOS ? 'l10-att-eos-inline' : undefined}>{token}</span>
            </th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((rowToken, row) => <tr key={`${rowToken}-${row}`}>
            <th scope="row" className="l10-att-row-head">
              <span className={rowToken === L10_ATTENTION_EOS ? 'l10-att-eos-inline' : undefined}>{rowToken}</span>
            </th>
            {columns.map((colToken, col) => {
              const value = example.probabilities[row]?.[col] ?? 0
              const active = selected?.row === row && selected?.col === col
              const label = `Внимание: перевод «${rowToken}» ← вход «${colToken}»: ${probabilityText(value)}. Внимание, не уверенность в переводе.`
              return <td key={`${row}-${col}`} className="l10-att-td">
                <button
                  type="button"
                  className={`l10-att-cell${active ? ' is-selected' : ''}`}
                  style={{ backgroundColor: cellFill(value), color: cellInk(value) }}
                  aria-label={label}
                  aria-pressed={active}
                  title={label}
                  onMouseEnter={() => onSelect({ row, col })}
                  onFocus={() => onSelect({ row, col })}
                  onClick={() => onSelect({ row, col })}
                  onPointerDown={() => onSelect({ row, col })}
                >
                  <span className="l10-att-sr">{probabilityText(value)}</span>
                </button>
              </td>
            })}
          </tr>)}
        </tbody>
      </table>
    </div>
    <div className="l10-att-legend" aria-label="Шкала вероятности внимания от нуля до единицы">
      <span className="l10-att-legend-title">Шкала:</span>
      <span>0</span>
      <span className="l10-att-legend-bar" aria-hidden="true"/>
      <span>1</span>
      <span className="l10-att-legend-note">сумма по строке = 1</span>
    </div>
    <output className="l10-att-readout" aria-live="polite">
      {selected && selectedRow !== undefined && selectedCol !== undefined && selectedValue !== undefined
        ? <><b>{selectedRow}</b> ← <b>{selectedCol}</b>: <code>{selectedValue.toFixed(6).replace('.', ',')}</code> ({probabilityText(selectedValue).split(' · ')[1]}) · внимание, не уверенность в переводе</>
        : 'Наведите курсор, сфокусируйтесь или нажмите на клетку — покажу вероятность внимания.'}
    </output>
  </div>
}

export function L10AttentionPanel() {
  const detailsId = 'l10-attention-analog'
  const headingId = 'l10-attention-heading'
  const selectId = useId().replace(/:/g, '')
  const [index, setIndex] = useState(0)
  const [selected, setSelected] = useState<SelectedCell>(null)

  useEffect(() => {
    const applyPending = () => {
      if (!pendingOpenRequest) return
      if (openPanel()) pendingOpenRequest = false
    }
    const frame = requestAnimationFrame(applyPending)
    window.addEventListener('hashchange', applyPending)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('hashchange', applyPending)
    }
  }, [])

  const example = L10_ATTENTION_EXAMPLES[index]
  const referenceWords = useMemo(() => example.reference.split(/\s+/), [example])
  const predictionWords = useMemo(() => contentTokens(example.predictedTokens), [example])
  const sourceWords = useMemo(() => contentTokens(example.sourceTokens), [example])
  const diff = useMemo(() => wordDiff(referenceWords, predictionWords), [referenceWords, predictionWords])
  const wordCount = sourceWords.length

  return <details id={detailsId} className="l10-att" aria-labelledby={headingId}>
    <summary className="l10-att-summary">
      <span className="l10-att-summary-main">
        <b id={headingId}>Учебный переводчик ML Studio · офлайн</b>
        <span className="l10-att-badge">не оригинал</span>
      </span>
      <span className="l10-att-summary-sub">
        {L10_ATTENTION_STATS.savedExamples} сохранённых переводов, включая {L10_ATTENTION_STATS.errorExamples} ошибки · без сети и запуска
      </span>
    </summary>

    <div className="l10-att-body">
      <p className="l10-att-lead">
        <b>Отдельный учебный пример ML Studio</b>, не авторская модель и не подмена авторских s2s.py,
        eng_rus_vocab.txt, logs.zip и весов. Модель ML Studio точно перевела {L10_ATTENTION_STATS.exactMatches} из{' '}
        {L10_ATTENTION_STATS.testPhrases} тестовых фраз. Все они составлены по шаблонам, поэтому результат
        нельзя переносить на произвольный текст.
      </p>

      <div className="l10-att-toolbar">
        <label htmlFor={selectId} className="l10-att-select-label">Тестовый пример</label>
        <select id={selectId} className="l10-att-select" value={index}
          onChange={event => { setIndex(Number(event.target.value)); setSelected(null) }}>
          {L10_ATTENTION_EXAMPLES.map((item, i) => {
            const words = contentTokens(item.sourceTokens).length
            return <option key={i} value={i}>
              {i + 1}. {words} {words === 1 ? 'слово' : words < 5 ? 'слова' : 'слов'} · {item.exactMatch ? 'верно' : 'ошибка'}
            </option>
          })}
        </select>
        <span className={`l10-att-status ${example.exactMatch ? 'is-ok' : 'is-error'}`} role="status">
          {example.exactMatch ? 'Совпадает с эталоном' : 'Ошибка модели'}
        </span>
      </div>

      <div className="l10-att-phrase">
        <span className="l10-att-kicker">Фраза на русском</span>
        <p lang="ru" className="l10-att-source">{example.source}</p>
      </div>

      <div className="l10-att-answers">
        <div className={`l10-att-answer${example.exactMatch ? '' : ' is-error'}`}>
          <span className="l10-att-kicker">Перевод модели</span>
          <p lang="en" className="l10-att-prediction">
            {predictionWords.join(' ')}
            <span className="l10-att-eos-token" title="EOS — служебный знак конца фразы, не слово перевода"> {L10_ATTENTION_EOS}</span>
          </p>
        </div>
        <div className="l10-att-answer">
          <span className="l10-att-kicker">Эталон</span>
          <p lang="en" className="l10-att-reference">{example.reference}</p>
        </div>
      </div>

      <p className="l10-att-eos-note">
        <code>&lt;EOS&gt;</code> — служебный знак конца фразы, а не слово перевода; в таблице у него своя строка и столбец.
      </p>

      <div className={`l10-att-diff${example.exactMatch ? ' is-ok' : ' is-error'}`}>
        <div className="l10-att-diff-head">
          <b>{example.exactMatch ? 'Отличие: нет, перевод совпадает с эталоном.' : 'Отличие от эталона'}</b>
          {!example.exactMatch && <span>Красным — несовпадение в эталоне, фиолетовым — неверное или лишнее у модели (без &lt;EOS&gt;).</span>}
        </div>
        {!example.exactMatch && <>
          <DiffLine label="Эталон" tokens={diff.referenceOut}/>
          <DiffLine label="Модель" tokens={diff.predictionOut}/>
        </>}
      </div>

      <Heatmap example={example} exampleNumber={index + 1} selected={selected} onSelect={setSelected}/>

      <p className="l10-att-footnote">
        Здесь {L10_ATTENTION_STATS.savedExamples} переводов из {L10_ATTENTION_STATS.testPhrases} тестовых фраз; матрицы округлены до 6 знаков.
      </p>

      <details className="l10-att-local">
        <summary>Реальный ввод новой фразы — отдельный локальный CLI</summary>
        <div className="l10-att-local-body">
          <p>
            Просмотр выше работает без весов, ядра и сети. Для перевода своей фразы нужен отдельный локальный
            файл <code>weights.npz</code> (16 854 583 Б, SHA-256{' '}
            <code className="l10-att-sha">2dc697a5d2ae917265c10ad273d4065f9b93c7606980f95ccca6acb51f33ba49</code>).
            Он не входит в поставку и не публикуется на GitHub: инструкция ниже — только для владельца заранее
            полученного проверенного файла. Положите его вручную по фиксированному пути{' '}
            <code>storage\live\L10\mlstudio_attention_analog\weights.npz</code> в своей установке ML Studio.
            Загрузчика и URL нет; каталог с весами не нужен для просмотра.
          </p>
          <p>Затем запустите отдельный локальный сценарий из корня ML Studio (только по вашему действию):</p>
          <pre className="l10-att-command"><code>.\.venv-live\Scripts\python.exe -B -m tools.l10_attention_local "я рад что у тебя все получилось"</code></pre>
          <p>
            Словарь закрытый: {L10_ATTENTION_VOCAB.length} русских слов и служебные токены, не более 9 слов во фразе
            (плюс <code>&lt;EOS&gt;</code>). Пример фразы — «я рад что у тебя все получилось». Ввод вне словаря,
            длиннее 9 слов или с переводом строки отклоняется; это не свободный перевод, не Lightning/BLEU и не
            авторская модель. Полный список слов печатает{' '}
            <code>.\.venv-live\Scripts\python.exe -B -m tools.l10_attention_local --vocab</code>.
          </p>
          <details className="l10-att-vocab">
            <summary>Показать словарь ({L10_ATTENTION_VOCAB.length} русских слов)</summary>
            <p>{L10_ATTENTION_VOCAB.join(', ')}</p>
          </details>
        </div>
      </details>
    </div>
  </details>
}

export function L10AttentionLink() {
  return <button
    type="button"
    className="link l10-att-link"
    title="Открыть учебный переводчик ML Studio в №44"
    onClick={() => {
      if (openPanel()) return
      pendingOpenRequest = true
      if (window.location.hash !== '#course/9/2') window.location.hash = '#course/9/2'
    }}
  >
    Учебный переводчик ML Studio · офлайн (№44)
  </button>
}
