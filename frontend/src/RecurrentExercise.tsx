import { useState } from 'react'
import { ArrowLeft, ArrowRight, Code2, FlaskConical } from 'lucide-react'

export type RecurrentReport =
  | {
      kind: 'recurrent'
      task: 'windows'
      sequence: number[]
      window: number
      stride: number
      code: string
    }
  | {
      kind: 'recurrent'
      task: 'memory'
      f: number
      c_prev: number
      i: number
      g: number
      code: string
    }
  | {
      kind: 'recurrent'
      task: 'next-char'
      text: string
      prefix: string
      char: string
      code: string
    }

const decimal = (value: number) => String(value).replace('.', ',')

function WindowsView({ report }: { report: Extract<RecurrentReport, { task: 'windows' }> }) {
  const { sequence, window: size, stride } = report
  const n = sequence.length
  const [start, setStart] = useState(0)
  if (!n) return <p className="message">Последовательность не задана.</p>
  const maxStart = Math.max(0, n - size)
  const active = Math.min(start, maxStart)
  const next = active + size
  const hasNext = next < n
  return (
    <div className="rec-windows">
      <div className="rec-sequence" role="group" aria-label={`Последовательность из ${n} месячных значений`}>
        {sequence.map((value, index) => {
          const inWindow = index >= active && index < active + size
          const isNext = index === next
          return (
            <div
              className={
                'rec-month' +
                (inWindow ? ' rec-window' : '') +
                (isNext ? ' rec-next-month' : '')
              }
              key={index}
            >
              <small>{index + 1}</small>
              <b>{value}</b>
              {isNext && hasNext && <span>→ прогноз</span>}
            </div>
          )
        })}
      </div>
      <div className="rec-window-controls">
        <button
          type="button"
          className="link"
          disabled={active <= 0}
          onClick={() => setStart(Math.max(0, active - stride))}
        >
          <ArrowLeft size={15} /> Сдвинуть назад
        </button>
        <span>
          Окно: месяцы {active + 1}–{active + size}
          {hasNext ? ` → месяц ${next + 1}` : ' · следующего месяца нет'}
        </span>
        <button
          type="button"
          className="link"
          disabled={active >= maxStart}
          onClick={() => setStart(Math.min(maxStart, active + stride))}
        >
          Сдвинуть вперёд <ArrowRight size={15} />
        </button>
      </div>
      <dl className="rec-facts">
        <div>
          <dt>Значений N</dt>
          <dd>{n}</dd>
        </div>
        <div>
          <dt>Окно W</dt>
          <dd>{size}</dd>
        </div>
        <div>
          <dt>Шаг S</dt>
          <dd>{stride}</dd>
        </div>
        <div className="highlight">
          <dt>Пар «окно → месяц»</dt>
          <dd>?</dd>
        </div>
      </dl>
      <p className="rec-note">
        Фиолетовым выделено текущее окно, зелёным — месяц, который оно предсказывает. При шаге 1
        соседние окна перекрываются; допустимы только окна, после которых в последовательности ещё
        остаётся следующий месяц.
      </p>
    </div>
  )
}

function MemoryView({ report }: { report: Extract<RecurrentReport, { task: 'memory' }> }) {
  const cells = [
    { key: 'f', label: 'f · гейт забывания', value: report.f, tone: 'forget' },
    { key: 'c_prev', label: 'c_prev · прошлая память', value: report.c_prev, tone: 'memory' },
    { key: 'i', label: 'i · входной гейт', value: report.i, tone: 'input' },
    { key: 'g', label: 'g · кандидат', value: report.g, tone: 'candidate' },
  ]
  return (
    <div className="rec-memory">
      <div className="rec-formula">c_t = f · c_prev + i · g</div>
      <div className="rec-memory-grid" aria-label="Значения гейтов и памяти ячейки LSTM">
        {cells.map((cell) => {
          const width = Math.max(0, Math.min(1, Number.isFinite(cell.value) ? cell.value : 0)) * 100
          return (
            <div className={`rec-memory-card rec-tone-${cell.tone}`} key={cell.key}>
              <small>{cell.label}</small>
              <strong>{decimal(cell.value)}</strong>
              <div className="rec-bar" aria-hidden="true">
                <i style={{ width: `${width}%` }} />
              </div>
            </div>
          )
        })}
      </div>
      <div className="rec-memory-flow">
        <div>
          <small>Забываем прошлое</small>
          <b>
            f · c_prev = {decimal(report.f)} · {decimal(report.c_prev)}
          </b>
        </div>
        <span aria-hidden="true">+</span>
        <div>
          <small>Добавляем новое</small>
          <b>
            i · g = {decimal(report.i)} · {decimal(report.g)}
          </b>
        </div>
        <span aria-hidden="true">=</span>
        <div className="rec-result">
          <small>Новая память c_t</small>
          <b>? в сотых</b>
        </div>
      </div>
      <p className="rec-note">
        Гейт забывания f умножает прошлую память c_prev, а входной гейт i масштабирует кандидата g.
        Оба вклада складываются в новую память c_t; ответ нужен в сотых долях, то есть c_t · 100.
      </p>
    </div>
  )
}

function NextCharView({ report }: { report: Extract<RecurrentReport, { task: 'next-char' }> }) {
  const { text, prefix, char } = report
  const prefixMark = Array.from({ length: text.length }, () => false)
  const targetMark = Array.from({ length: text.length }, () => false)
  for (let start = 0; start + prefix.length <= text.length; start += 1) {
    if (!prefix || !text.startsWith(prefix, start)) continue
    for (let offset = 0; offset < prefix.length; offset += 1) prefixMark[start + offset] = true
    const next = start + prefix.length
    if (next < text.length && text[next] === char) targetMark[next] = true
  }
  return (
    <div className="rec-next">
      <div className="rec-char-legend">
        <span>
          <i className="rec-swatch rec-swatch-prefix" /> префикс «{prefix}»
        </span>
        <span>
          <i className="rec-swatch rec-swatch-target" /> символ «{char}» сразу после префикса
        </span>
      </div>
      <p className="rec-text" aria-label="Отрывок текста с подсвеченными вхождениями префикса">
        {Array.from(text).map((letter, index) => (
          <span
            className={
              'rec-char' +
              (prefixMark[index] ? ' rec-prefix' : '') +
              (targetMark[index] ? ' rec-target' : '')
            }
            key={index}
          >
            {letter}
          </span>
        ))}
      </p>
      <dl className="rec-facts">
        <div>
          <dt>Длина текста</dt>
          <dd>{text.length}</dd>
        </div>
        <div className="highlight">
          <dt>Префикс</dt>
          <dd>«{prefix}»</dd>
        </div>
        <div className="highlight">
          <dt>Следующий символ</dt>
          <dd>«{char}»</dd>
        </div>
        <div>
          <dt>Найдено</dt>
          <dd>?</dd>
        </div>
      </dl>
      <p className="rec-note">
        Проверяется каждая позиция текста, поэтому перекрывающиеся вхождения префикса учитываются
        отдельно. Считаем только те префиксы, сразу после которых стоит символ «{char}».
      </p>
    </div>
  )
}

function meta(report: RecurrentReport) {
  if (report.task === 'windows')
    return `Скользящее окно · значений: ${report.sequence.length} · окно ${report.window} · шаг ${report.stride}`
  if (report.task === 'memory')
    return `LSTM · c_t = f·c_prev + i·g · ответ в сотых`
  return `Текст · префикс «${report.prefix}» → символ «${report.char}» · ${report.text.length} знаков`
}

function labLink(report: RecurrentReport) {
  if (report.task === 'windows') return { href: '#lab/l09/forecast', label: 'L09 · прогноз' }
  if (report.task === 'memory') return { href: '#lab/l09', label: 'Лаборатория L09' }
  return { href: '#lab/l09/text', label: 'L09 · текст' }
}

export function RecurrentExercise({
  run,
  report,
}: {
  run: { title: string }
  report: RecurrentReport
}) {
  const [code, show] = useState(false)
  const link = labLink(report)
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-rec">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href={link.href}>
            <FlaskConical size={15} />
            {link.label}
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{meta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'windows' ? (
            <WindowsView report={report} />
          ) : report.task === 'memory' ? (
            <MemoryView report={report} />
          ) : (
            <NextCharView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
