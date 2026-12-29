import { useEffect, useRef, useState } from 'react'
import {
  ArrowLeft,
  BookOpen,
  Check,
  ChevronRight,
  FlaskConical,
  Lightbulb,
  Link2,
  ListChecks,
  Search,
  X,
} from 'lucide-react'
import { actions, lectureLabel, related, searchTerms, termPath, terms, type Term } from './terms'
import { MetricDemo } from './MetricDemo'
import './glossary.css'

type Lecture = { title: string; chapters: { title: string }[] }

function Card({ term, lesson }: { term: Term; lesson?: Lecture }) {
  const [copied, setCopied] = useState(false)
  const [manual, show] = useState(false)
  const link = location.href.split('#')[0] + termPath + term.id
  const chapter = lesson?.chapters[term.chapter]
  const { experiment, title, exercise } = actions(term.id)
  const near = related(term)
  async function copy() {
    try {
      await navigator.clipboard.writeText(link)
      setCopied(true)
    } catch {
      show(true)
    }
  }
  return (
    <section className="panel term-card" aria-label="Карточка термина">
      <div className="row spread">
        <span className="term-lecture">
          {lectureLabel(term.lecture)} · {lesson?.title ?? 'Курс МГУ'}
        </span>
        <button className="icon" title={copied ? 'Ссылка скопирована' : 'Скопировать ссылку'} onClick={copy}>
          {copied ? <Check size={17} /> : <Link2 size={17} />}
        </button>
      </div>
      {manual && (
        <input
          readOnly
          aria-label="Ссылка на термин"
          value={link}
          onFocus={(e) => e.target.select()}
          autoFocus
        />
      )}
      <h2>{term.title}</h2>
      <p className="term-alias">{term.alias}</p>
      <p className="term-definition">{term.definition}</p>
      <div className="term-example">
        <b>
          <Lightbulb size={17} /> Пример
        </b>
        <p>{term.example}</p>
      </div>
      <div className="term-actions">
        {chapter && (
          <a className="secondary" href={`#course/${term.lecture - 1}/${term.chapter}`} title={chapter.title}>
            <BookOpen />К разделу лекции
          </a>
        )}
        {experiment && (
          <a className="primary" href={experiment}>
            <FlaskConical />
            {title}
          </a>
        )}
        {exercise && (
          <a className="secondary" href={exercise}>
            <ListChecks />
            Упражнение
          </a>
        )}
      </div>
      <MetricDemo id={term.id} />
      {!!near.length && (
        <div className="term-near">
          <h3>Связанные понятия</h3>
          <div>
            {near.map((t) => (
              <a href={termPath + t.id} key={t.id}>
                {t.title}
              </a>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

function filterSuffix(query: string, lecture: number) {
  const filters = new URLSearchParams()
  if (query) filters.set('q', query)
  if (lecture) filters.set('lecture', String(lecture))
  return filters.size ? '?' + filters : ''
}

type GlossaryProps = { route: string; lessons: Lecture[]; replaceRoute: (route: string) => void }

export default function Glossary({ route, lessons, replaceRoute }: GlossaryProps) {
  const [path, params] = route.split('?')
  const initial = new URLSearchParams(params)
  const q = initial.get('q') ?? ''
  const lecture = Number(initial.get('lecture')) || 0
  const chosen =
    path.split('/')[2] ||
    terms.find((t) => t.lecture === lecture && t.chapter === Number(initial.get('chapter') ?? -1))?.id
  const list = useRef<HTMLDivElement>(null)
  const matches = searchTerms(q, lecture)
  const active = matches.find((t) => t.id === chosen) ?? matches[0]
  const missing = chosen && !terms.some((t) => t.id === chosen)
  const suffix = filterSuffix(q, lecture)
  const source = lessons[lecture - 1]
  useEffect(() => {
    const current = list.current?.querySelector<HTMLElement>('[aria-current]')
    if (current && list.current) {
      const box = list.current.getBoundingClientRect(),
        row = current.getBoundingClientRect()
      if (row.top < box.top || row.bottom > box.bottom) list.current.scrollTop += row.top - box.top
    }
  }, [active?.id, suffix])
  function filter(query: string, number: number) {
    replaceRoute('course/glossary/' + filterSuffix(query, number))
  }
  return (
    <div className="glossary">
      <div className="headline">
        <div>
          <a className="link" href="#course">
            <ArrowLeft size={15} /> Все лекции
          </a>
          <h1>
            Справочник <span className="badge">Терминов: {terms.length}</span>
          </h1>
        </div>
        {source && (
          <a className="secondary" href={`#course/${lecture - 1}/0`}>
            <BookOpen />
            Открыть {lectureLabel(lecture)}
          </a>
        )}
      </div>
      <div className="term-layout">
        <section className="panel term-browser" aria-label="Поиск по справочнику">
          <div className="term-filters">
            <div className="search">
              <Search size={16} />
              <input
                aria-label="Поиск термина"
                placeholder="Например, полнота или PCA"
                value={q}
                onChange={(e) => filter(e.target.value, lecture)}
                onKeyDown={(e) => {
                  if (e.key === 'Escape') filter('', lecture)
                  if (e.key === 'Enter' && active) location.hash = termPath + active.id + suffix
                }}
              />
              {q && (
                <button className="icon" aria-label="Очистить поиск" onClick={() => filter('', lecture)}>
                  <X size={15} />
                </button>
              )}
            </div>
            <select value={lecture} aria-label="Лекция" onChange={(e) => filter(q, +e.target.value)}>
              <option value={0}>Все лекции</option>
              {lessons.map((l, i) => (
                <option key={i} value={i + 1}>
                  {lectureLabel(i + 1)} · {l.title}
                </option>
              ))}
            </select>
            <div className="row spread">
              <small aria-live="polite">
                Найдено: {matches.length} из {terms.length}
              </small>
              {(q || lecture > 0) && (
                <button className="link" onClick={() => filter('', 0)}>
                  Сбросить
                </button>
              )}
            </div>
          </div>
          <div className="term-list" ref={list}>
            {matches.map((t) => (
              <a key={t.id} href={termPath + t.id + suffix} aria-current={active === t ? 'page' : undefined}>
                <div className="grow">
                  <b>{t.title}</b>
                  <small>{t.alias}</small>
                </div>
                <small>{lectureLabel(t.lecture)}</small>
                {active === t && <ChevronRight size={16} />}
              </a>
            ))}
          </div>
        </section>
        {!active || missing ? (
          <div className="panel empty">
            {missing
              ? 'Нет такой карточки.'
              : 'Ничего не найдено. Попробуйте другое название или сокращение.'}{' '}
            <a href="#course/glossary">Все термины</a>
          </div>
        ) : (
          <Card key={active.id} term={active} lesson={lessons[active.lecture - 1]} />
        )}
      </div>
    </div>
  )
}
