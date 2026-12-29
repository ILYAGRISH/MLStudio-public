import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from 'react'
import { ArrowLeft, BookOpen, CircleCheck, History, Search, SearchX, X } from 'lucide-react'
import {
  catalogSize,
  filterCatalog,
  labModePath,
  labModesFor,
  type LabNavTool,
} from './labTools'

function totalLabel(count: number): string {
  const mod10 = count % 10
  const mod100 = count % 100
  const noun =
    mod10 === 1 && mod100 !== 11
      ? 'инструмент'
      : mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)
        ? 'инструмента'
        : 'инструментов'
  return `${count} ${noun}`
}

type LabNavigationProps = {
  tool: LabNavTool
  route: string
  courseReturn?: string
  actions?: ReactNode
}

export function LabNavigation({ tool, route, courseReturn, actions }: LabNavigationProps) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const triggerRef = useRef<HTMLButtonElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const wasOpen = useRef(false)
  const panelId = useId()
  const currentPath = route.split('?')[0]
  const modes = useMemo(() => labModesFor(tool), [tool])
  const result = useMemo(() => filterCatalog(query, 'all'), [query])
  const trimmed = query.trim()

  useEffect(() => {
    setOpen(false)
  }, [route])

  useEffect(() => {
    if (!open) {
      if (wasOpen.current) {
        wasOpen.current = false
        triggerRef.current?.focus()
      }
      return
    }
    wasOpen.current = true
    const timer = window.setTimeout(() => inputRef.current?.focus(), 0)
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        setOpen(false)
      }
    }
    document.addEventListener('keydown', onKey, true)
    return () => {
      window.clearTimeout(timer)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [open])

  function closeSearch() {
    setOpen(false)
    setQuery('')
  }

  function onInputKeyDown(event: ReactKeyboardEvent<HTMLInputElement>) {
    if (event.key === 'Escape' && query) {
      event.preventDefault()
      event.stopPropagation()
      setQuery('')
      return
    }
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      closeSearch()
    }
  }

  const searchStatus =
    result.total === 0
      ? 'Совпадений нет'
      : trimmed
        ? `Найдено ${totalLabel(result.total)} из ${catalogSize}`
        : totalLabel(result.total)

  return (
    <div className="labnav" role="navigation" aria-label={`Навигация лаборатории: ${tool.navTitle}`}>
      <div className="labnav__bar">
        <div className="labnav__crumbs">
          <a href="#lab">Лаборатория</a>
          <span aria-hidden="true">/</span>
          <a
            href={'#lab?topic=' + tool.topic}
            title={`Показать тему «${tool.groupTitle}» в каталоге`}
          >
            {tool.groupTitle}
          </a>
        </div>
        <button
          ref={triggerRef}
          type="button"
          className="labnav__all"
          aria-haspopup="dialog"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => {
            setQuery('')
            setOpen((value) => !value)
          }}
        >
          <Search size={15} aria-hidden="true" />
          Все инструменты
        </button>
      </div>

      <div className="labnav__main">
        <h1 className="labnav__title">
          {tool.navTitle} <span className="badge">{tool.lecture}</span>
        </h1>
        <div className="labnav__actions">
          {courseReturn && (
            <a className="secondary labnav__return" href={'#' + courseReturn}>
              <ArrowLeft size={15} aria-hidden="true" />
              Вернуться к ячейке
            </a>
          )}
          <a className="secondary" href={'#' + tool.theory}>
            <BookOpen size={15} aria-hidden="true" />
            Теория
          </a>
          <a className="secondary" href={'#' + tool.exercises}>
            <CircleCheck size={15} aria-hidden="true" />
            Упражнения
          </a>
          {tool.history && (
            <a
              className="secondary"
              href={`#models?tool=${tool.historyTool ?? tool.path}`}
            >
              <History size={15} aria-hidden="true" />
              Мои запуски
            </a>
          )}
          {actions}
        </div>
      </div>

      {modes.length > 1 && (
        <div className="labnav__modes" role="navigation" aria-label="Режимы темы">
          {modes.map((mode) => {
            const path = labModePath(mode, currentPath, route)
            const active = mode.path === tool.path
            return (
              <a
                key={mode.id}
                href={'#' + path}
                className={active ? 'labnav__mode is-active' : 'labnav__mode'}
                aria-current={active ? 'page' : undefined}
              >
                {mode.modeTitle}
              </a>
            )
          })}
        </div>
      )}

      {open && (
        <div
          className="labnav-search-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) closeSearch()
          }}
        >
          <div
            id={panelId}
            className="labnav-search"
            role="dialog"
            aria-modal="true"
            aria-label="Все инструменты"
          >
            <div className="labnav-search__head">
              <div>
                <h2>Все инструменты</h2>
                <p>Поиск по всем 48 инструментам без выхода из текущей работы.</p>
              </div>
              <button
                type="button"
                className="icon"
                aria-label="Закрыть поиск"
                title="Закрыть (Esc)"
                onClick={closeSearch}
              >
                <X size={18} aria-hidden="true" />
              </button>
            </div>
            <div className="labnav-search__field" role="search">
              <Search className="labnav-search__icon" size={17} aria-hidden="true" />
              <input
                ref={inputRef}
                type="search"
                value={query}
                maxLength={80}
                placeholder="Метод, тема или L14…"
                aria-label="Поиск по всем инструментам"
                autoComplete="off"
                spellCheck={false}
                enterKeyHint="search"
                onChange={(event) => setQuery(event.target.value.slice(0, 80))}
                onKeyDown={onInputKeyDown}
              />
              {query && (
                <button
                  type="button"
                  className="labnav-search__clear"
                  aria-label="Очистить поиск"
                  title="Очистить поиск"
                  onClick={() => {
                    setQuery('')
                    inputRef.current?.focus()
                  }}
                >
                  <X size={16} aria-hidden="true" />
                </button>
              )}
            </div>
            <p className="labnav-search__status" role="status" aria-live="polite">
              {searchStatus}
            </p>
            {result.total === 0 ? (
              <div className="labnav-search__empty">
                <SearchX size={24} aria-hidden="true" />
                <p>По запросу «{trimmed}» ничего не найдено. Проверьте написание или сбросьте поиск.</p>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => {
                    setQuery('')
                    inputRef.current?.focus()
                  }}
                >
                  Сбросить поиск
                </button>
              </div>
            ) : (
              <div className="labnav-search__results">
                {result.classic.length > 0 && (
                  <section className="labnav-search__group" aria-label="Классические методы">
                    <h3>Классические методы</h3>
                    <ul>
                      {result.classic.map((card) => (
                        <li key={card.id}>
                          <a href={card.href} onClick={closeSearch}>
                            <span>
                              <b>{card.title}</b>
                              <small>{card.question}</small>
                            </span>
                            <span className="lc-lecture">{card.lecture}</span>
                          </a>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
                {result.groups.map(({ group, tools }) => (
                  <section className="labnav-search__group" key={group.id} aria-label={group.title}>
                    <h3>{group.title}</h3>
                    <ul>
                      {tools.map((item) => (
                        <li key={item.id}>
                          <a href={item.href} onClick={closeSearch}>
                            <span>
                              <b>
                                {item.title}
                                {item.en && <small lang="en"> {item.en}</small>}
                              </b>
                              <small>{item.hint}</small>
                            </span>
                            <span className="lc-lecture">{item.lecture}</span>
                          </a>
                        </li>
                      ))}
                    </ul>
                  </section>
                ))}
              </div>
            )}
            <div className="labnav-search__foot">
              <a href="#lab" onClick={closeSearch}>
                Открыть каталог целиком
              </a>
              <small>Esc — закрыть поиск и вернуться к инструменту</small>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export function LabShell({
  tool,
  route,
  courseReturn,
  actions,
  children,
}: LabNavigationProps & { children: ReactNode }) {
  return (
    <div className="lab-shell" data-lab={tool.id}>
      <LabNavigation
        tool={tool}
        route={route}
        courseReturn={courseReturn}
        actions={actions}
      />
      <div className="lab-body">{children}</div>
    </div>
  )
}
