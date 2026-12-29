import { useState, type ReactNode } from 'react'

export type Explanation = {
  start: number
  end: number
  summary: string
  details: Record<number, string[]>
}

export function inlineCode(text: string) {
  return text.split('`').map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))
}

export function StaticCode({
  code,
  groups,
  label,
  source,
  children,
}: {
  code: string
  groups: Explanation[]
  label: string
  source?: string
  children?: ReactNode
}) {
  const [selected, setSelected] = useState<number>()
  const lines = code.split('\n')
  const lineHelp = new Map<
    number,
    { group: Explanation; originalLine: number; start: number; end: number }
  >()
  for (const group of groups)
    for (let i = group.start; i <= group.end; i++)
      if (lines[i]?.trim() && !lines[i].trimStart().startsWith('#'))
        lineHelp.set(i, { group, originalLine: i, start: group.start, end: group.end })
  const help = selected == null ? undefined : lineHelp.get(selected)
  return (
    <div className="live-cell live-static" data-source={source}>
      {groups.length > 0 && (
        <small className="live-line-hint">
          Нажмите на выделенный номер строки. Подсказки относятся к исходной команде.
        </small>
      )}
      <div className={`live-editor${groups.length ? ' live-annotated' : ''}`}>
        {!!groups.length && (
          <div className="live-line-numbers">
            <div className="live-line-list">
              {lines.map((_, i) =>
                lineHelp.has(i) ? (
                  <button
                    key={i}
                    id={`cell-${source ?? 'static'}-line-${i + 1}`}
                    type="button"
                    aria-label={`Объяснить строку ${i + 1}`}
                    aria-expanded={selected === i}
                    onClick={() => setSelected(selected === i ? undefined : i)}
                  >
                    {i + 1}
                  </button>
                ) : (
                  <span key={i} id={`cell-${source ?? 'static'}-line-${i + 1}`}>{i + 1}</span>
                ),
              )}
            </div>
          </div>
        )}
        <textarea
          aria-label={label}
          readOnly
          spellCheck={false}
          wrap="off"
          className="live-readonly"
          rows={Math.min(26, Math.max(3, lines.length + 1))}
          value={code}
          onScroll={(e) => {
            const numbers = e.currentTarget.parentElement?.querySelector<HTMLElement>(
              '.live-line-numbers',
            )
            if (numbers) numbers.scrollTop = e.currentTarget.scrollTop
          }}
        />
      </div>
      {help && (
        <div className="live-explanation" role="region" aria-label="Пояснение к коду">
          <b>
            {help.start === help.end
              ? `Строка ${help.start + 1}`
              : `Команда · строки ${help.start + 1}–${help.end + 1}`}
          </b>
          <button className="link" onClick={() => setSelected(undefined)}>
            Закрыть
          </button>
          <p>{inlineCode(help.group.summary)}</p>
          {!!help.group.details[help.originalLine]?.length && (
            <details open>
              <summary>Подробности строки {selected! + 1}</summary>
              <ul>
                {help.group.details[help.originalLine].map((text) => (
                  <li key={text}>{inlineCode(text)}</li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
      {children}
    </div>
  )
}
