import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  Bookmark,
  ChartScatter,
  Eye,
  FlaskConical,
  Layers,
  Lightbulb,
  Network,
  RotateCcw,
  Route,
  Search,
  SearchX,
  Sparkles,
  Table2,
  WandSparkles,
  Waves,
  X,
  type LucideIcon,
} from 'lucide-react'
import './labCatalog.css'
import {
  catalogSize,
  classicGroup,
  filterCatalog,
  findLabTool,
  topicCount,
  topics,
  type ClassicCard,
  type DiagramKind,
  type GroupId,
  type LabTool,
  type LabNavTool,
  type TopicId,
} from './labTools'
import { algorithms, type Config, type Studio } from './api'
import { latestDraft } from './practiceDraft'
import { rememberedPracticeSession } from './practiceContext'
import { taskHash } from './taskUtils'
import {
  classicHash,
  readClassicLast,
  readRecentTools,
  validateClassicConfig,
} from './navigation'

const STORAGE_KEY = 'mlstudio.labCatalog.v1'
const MAX_QUERY = 80

type StoredFilters = { query: string; topic: TopicId }

function loadFilters(): StoredFilters {
  const fallback: StoredFilters = { query: '', topic: 'all' }
  if (typeof window === 'undefined') return fallback
  try {
    const raw = window.sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return fallback
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return fallback
    const data = parsed as { query?: unknown; topic?: unknown }
    const query = typeof data.query === 'string' ? data.query.slice(0, MAX_QUERY) : ''
    const topic: TopicId = topics.some((item) => item.id === data.topic)
      ? (data.topic as TopicId)
      : 'all'
    return { query, topic }
  } catch {
    return fallback
  }
}

function saveFilters(filters: StoredFilters) {
  if (typeof window === 'undefined') return
  try {
    window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(filters))
  } catch {
    // Хранилище может быть недоступно в приватном режиме — каталог продолжает работать.
  }
}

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

const groupIcons: Record<GroupId, LucideIcon> = {
  classic: Sparkles,
  data: ChartScatter,
  neural: Network,
  sequence: Waves,
  vision: Eye,
  representations: Layers,
  generative: WandSparkles,
  explain: Lightbulb,
  reinforcement: Route,
}

function KnnArt() {
  return (
    <svg
      className="lc-card__art"
      viewBox="0 0 240 110"
      aria-hidden="true"
      focusable="false"
    >
      <circle
        cx="112"
        cy="57"
        r="39"
        fill="#6847ee"
        fillOpacity="0.06"
        stroke="#6847ee"
        strokeWidth="1.4"
        strokeDasharray="4 4"
      />
      <path
        d="M112 57 L88 47 M112 57 L87 66 M112 57 L144 45"
        fill="none"
        stroke="#9087bc"
        strokeWidth="1.3"
        strokeLinecap="round"
      />
      {[
        [42, 42],
        [56, 26],
        [46, 66],
        [68, 80],
        [88, 47],
        [87, 66],
      ].map(([cx, cy]) => (
        <circle
          key={`a-${cx}-${cy}`}
          cx={cx}
          cy={cy}
          r="4.3"
          fill="#6847ee"
          stroke="#fff"
          strokeWidth="1.4"
        />
      ))}
      {[
        [144, 45],
        [176, 28],
        [200, 48],
        [190, 78],
        [164, 90],
        [212, 64],
      ].map(([cx, cy]) => (
        <circle
          key={`b-${cx}-${cy}`}
          cx={cx}
          cy={cy}
          r="4.3"
          fill="#12a594"
          stroke="#fff"
          strokeWidth="1.4"
        />
      ))}
      <path
        d="M112 49 L120 57 L112 65 L104 57 Z"
        fill="#e9a23b"
        stroke="#fff"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <text
        x="112"
        y="60.8"
        textAnchor="middle"
        fontSize="10.5"
        fontWeight="700"
        fill="#4a2f05"
      >
        ?
      </text>
      <rect x="13" y="10" width="42" height="21" rx="7" fill="#fff" stroke="#e1e4ef" />
      <text
        x="34"
        y="24.2"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#5a47b8"
      >
        k = 3
      </text>
    </svg>
  )
}

function TreeArt() {
  return (
    <svg
      className="lc-card__art"
      viewBox="0 0 240 110"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M104 33 L68 47 M136 33 L177 47 M54 69 L39 80 M74 69 L91 80"
        fill="none"
        stroke="#c9c2ec"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <text x="84" y="37.5" textAnchor="middle" fontSize="9.5" fill="#7a8196">
        да
      </text>
      <text x="157" y="37.5" textAnchor="middle" fontSize="9.5" fill="#7a8196">
        нет
      </text>
      <rect x="88" y="11" width="64" height="22" rx="8" fill="#fff" stroke="#6847ee" strokeWidth="1.5" />
      <text
        x="120"
        y="25.7"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#2b2f4a"
      >
        x ≤ 3
      </text>
      <rect x="34" y="47" width="60" height="22" rx="8" fill="#fff" stroke="#6847ee" strokeWidth="1.5" />
      <text
        x="64"
        y="61.7"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#2b2f4a"
      >
        y ≤ 1
      </text>
      <rect x="14" y="80" width="42" height="22" rx="11" fill="#6847ee" />
      <text
        x="35"
        y="94.7"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#fff"
      >
        A
      </text>
      <rect x="74" y="80" width="42" height="22" rx="11" fill="#12a594" />
      <text
        x="95"
        y="94.7"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#fff"
      >
        B
      </text>
      <rect x="158" y="47" width="42" height="22" rx="11" fill="#12a594" />
      <text
        x="179"
        y="61.7"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#fff"
      >
        B
      </text>
    </svg>
  )
}

function LinearArt() {
  return (
    <svg
      className="lc-card__art"
      viewBox="0 0 240 110"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M25 34 V94 H222"
        fill="none"
        stroke="#d3d7e6"
        strokeWidth="1.3"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M46 71 V78.3 M74 69.5 V77 M100 55 V61.3 M154 37 V44.3 M182 35.5 V41 M204 22 V28.5"
        fill="none"
        stroke="#b7aef0"
        strokeWidth="1.3"
        strokeDasharray="2.5 3"
        strokeLinecap="round"
      />
      <path
        d="M28 84 L212 26"
        fill="none"
        stroke="#6847ee"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M126 53.1 V64"
        fill="none"
        stroke="#e9a23b"
        strokeWidth="1.6"
        strokeDasharray="2.5 3"
        strokeLinecap="round"
      />
      {[
        [46, 71],
        [74, 77],
        [100, 55],
        [154, 37],
        [182, 41],
        [204, 22],
      ].map(([cx, cy]) => (
        <circle
          key={`${cx}-${cy}`}
          cx={cx}
          cy={cy}
          r="4.4"
          fill="#6847ee"
          stroke="#fff"
          strokeWidth="1.5"
        />
      ))}
      <circle cx="126" cy="64" r="4.8" fill="#e9a23b" stroke="#fff" strokeWidth="1.5" />
      <text x="132" y="62" fontSize="10.5" fontWeight="650" fill="#a86610">
        e
      </text>
      <rect x="12" y="9" width="82" height="21" rx="7" fill="#fff" stroke="#e1e4ef" />
      <text
        x="53"
        y="23.6"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#5a47b8"
      >
        y = ax + b
      </text>
    </svg>
  )
}

function GdArt() {
  return (
    <svg
      className="lc-card__art"
      viewBox="0 0 240 110"
      aria-hidden="true"
      focusable="false"
    >
      <path
        d="M24 24 Q120 152 216 24"
        fill="none"
        stroke="#c3baf0"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
      <path
        d="M58.6 61.8 L81.6 77.8 L93.1 83 L100.8 85.4 L113 87.6"
        fill="none"
        stroke="#6847ee"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M113.6 84.7 L119 88.2 L113.1 90.5"
        fill="none"
        stroke="#6847ee"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="58.6" cy="61.8" r="5" fill="#e9a23b" stroke="#fff" strokeWidth="1.7" />
      <circle cx="81.6" cy="77.8" r="4.3" fill="#6847ee" stroke="#fff" strokeWidth="1.5" />
      <circle cx="93.1" cy="83" r="4.3" fill="#6847ee" stroke="#fff" strokeWidth="1.5" />
      <circle cx="100.8" cy="85.4" r="4.3" fill="#6847ee" stroke="#fff" strokeWidth="1.5" />
      <circle cx="120" cy="88" r="5.2" fill="#12a594" stroke="#fff" strokeWidth="1.7" />
      <text
        x="120"
        y="104.2"
        textAnchor="middle"
        fontSize="10.5"
        fontWeight="550"
        fill="#3d8d80"
      >
        минимум
      </text>
      <rect x="12" y="9" width="104" height="21" rx="7" fill="#fff" stroke="#e1e4ef" />
      <text
        x="64"
        y="23.6"
        textAnchor="middle"
        fontSize="11"
        fontWeight="650"
        fill="#5a47b8"
      >
        шаг к минимуму
      </text>
    </svg>
  )
}

function MethodArt({ kind }: { kind: DiagramKind }) {
  if (kind === 'knn') return <KnnArt />
  if (kind === 'tree') return <TreeArt />
  if (kind === 'linear') return <LinearArt />
  return <GdArt />
}

function ClassicCardLink({ card }: { card: ClassicCard }) {
  return (
    <a className="lc-card" href={card.href}>
      <span className="lc-card__top">
        <span className="lc-card__kind">{card.kind}</span>
        <span className="lc-lecture">{card.lecture}</span>
      </span>
      <MethodArt kind={card.diagram} />
      <span className="lc-card__body">
        <span className="lc-card__name">
          {card.title} <span className="lc-card__alias" lang="en">{card.en}</span>
        </span>
        <span className="lc-card__question">{card.question}</span>
      </span>
      <span className="lc-card__open">
        Открыть
        <ArrowRight size={15} aria-hidden="true" />
      </span>
    </a>
  )
}

function ToolLink({ tool }: { tool: LabTool }) {
  return (
    <a className="lc-tool" href={tool.href}>
      <span className="lc-tool__main">
        <span className="lc-tool__name">
          {tool.title}
          {tool.en && <span className="lc-tool__alias" lang="en">{tool.en}</span>}
        </span>
        <span className="lc-tool__hint">{tool.hint}</span>
      </span>
      <span className="lc-tool__side">
        <span className="lc-lecture">{tool.lecture}</span>
        <ArrowUpRight className="lc-tool__arrow" size={16} aria-hidden="true" />
      </span>
    </a>
  )
}

function routeFilters(route: string): Partial<StoredFilters> | undefined {
  const index = route.indexOf('?')
  if (index === -1) return undefined
  const params = new URLSearchParams(route.slice(index + 1))
  const next: Partial<StoredFilters> = {}
  const nextTopic = params.get('topic')
  if (nextTopic && topics.some((item) => item.id === nextTopic)) next.topic = nextTopic as TopicId
  if (params.has('q')) next.query = (params.get('q') ?? '').slice(0, MAX_QUERY)
  return Object.keys(next).length ? next : undefined
}

function classicParam(cfg: Config) {
  if (cfg.algorithm === 'tree') return `глубина ${cfg.depth}`
  if (cfg.algorithm === 'knn') return `k = ${cfg.k}`
  if (cfg.algorithm === 'gd') return `α = ${cfg.rate}, шагов ${cfg.steps}`
  return `тест ${cfg.test}%`
}

export default function LabCatalog({ studio, route }: { studio: Studio; route: string }) {
  const [filters, setFilters] = useState<StoredFilters>(() => {
    const stored = loadFilters()
    const fromRoute = routeFilters(route)
    return fromRoute ? { ...stored, ...fromRoute } : stored
  })
  const { query, topic } = filters
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const fromRoute = routeFilters(route)
    if (!fromRoute) return
    setFilters((previous) => {
      const next = { ...previous, ...fromRoute }
      if (next.query === previous.query && next.topic === previous.topic) return previous
      saveFilters(next)
      return next
    })
  }, [route])

  const result = useMemo(() => filterCatalog(query, topic), [query, topic])

  const latest = useMemo(() => latestDraft(studio.datasets), [studio.datasets])
  const continueItem = useMemo(() => {
    const remembered = rememberedPracticeSession()
    const modeName = (mode: 'plain' | 'compare' | 'tune') =>
      mode === 'tune' ? 'Подбор' : mode === 'compare' ? 'Сравнение моделей' : 'Одна модель'
    if (remembered?.taskId) {
      const dataset = studio.datasets.find((item) => item.id === remembered.dataset)
      const matching = latest && latest.dataset === remembered.dataset ? latest : undefined
      const cfg = matching?.draft.config
      return {
        title: `${dataset?.name ?? remembered.dataset} · ${modeName(remembered.mode)}`,
        meta: cfg && matching
          ? matching.draft.transfer
            ? 'Есть перенос из лаборатории'
            : `Цель: ${cfg.target} · признаков: ${cfg.features.length}`
          : 'Именованная задача',
        href: '#' + taskHash(remembered.taskId, remembered.mode),
      }
    }
    if (latest) {
      const dataset = studio.datasets.find((item) => item.id === latest.dataset)
      const cfg = latest.draft.config
      const mode = cfg.tuning ? 'Подбор' : cfg.comparison ? 'Сравнение моделей' : 'Одна модель'
      const id = encodeURIComponent(latest.dataset)
      const href =
        '#' +
        (cfg.tuning ? 'practice/tune/' : cfg.comparison ? 'practice/compare/' : 'practice/') +
        id
      return {
        title: `${dataset?.name ?? latest.dataset} · ${mode}`,
        meta: latest.draft.transfer
          ? 'Есть перенос из лаборатории'
          : `Цель: ${cfg.target} · признаков: ${cfg.features.length}`,
        href,
      }
    }
    const last = readClassicLast()
    if (!last) return undefined
    const dataset = studio.datasets.find((item) => item.id === last.config.dataset)
    if (!dataset) return undefined
    const cfg = validateClassicConfig(last.config, dataset)
    if (!cfg || cfg.algorithm !== last.config.algorithm) return undefined
    return {
      title: `${algorithms[cfg.algorithm].title} · ${dataset.name}`,
      meta: classicParam(cfg),
      href: '#' + classicHash(cfg.algorithm, dataset.id),
    }
  }, [latest, studio.datasets])

  const recentTools = useMemo(() => {
    const seen = new Set<string>()
    const tools: LabNavTool[] = []
    for (const path of readRecentTools()) {
      const tool = findLabTool(path)
      if (!tool || seen.has(tool.path)) continue
      seen.add(tool.path)
      tools.push(tool)
      if (tools.length === 3) break
    }
    return tools
  }, [])
  const activeTopic = topics.find((item) => item.id === topic) ?? topics[0]
  const trimmedQuery = query.trim()
  const hasQuery = trimmedQuery.length > 0
  const hasTopic = topic !== 'all'
  const filtered = hasQuery || hasTopic
  const status =
    result.total === 0
      ? 'Совпадений нет'
      : filtered
        ? `Найдено ${totalLabel(result.total)} из ${catalogSize}`
        : totalLabel(result.total)

  function commit(next: StoredFilters) {
    setFilters(next)
    saveFilters(next)
  }

  function updateQuery(value: string) {
    const next = value.slice(0, MAX_QUERY)
    if (next !== query) commit({ query: next, topic })
  }

  function updateTopic(next: TopicId) {
    if (next !== topic) commit({ query, topic: next })
  }

  function resetFilters() {
    commit({ query: '', topic: 'all' })
    inputRef.current?.focus()
  }

  function onSearchKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === 'Escape' && query) {
      event.preventDefault()
      event.stopPropagation()
      updateQuery('')
    }
  }

  const emptyText = hasQuery
    ? `По запросу «${trimmedQuery}»${hasTopic ? ` в теме «${activeTopic.label}»` : ''} нет подходящих инструментов. Проверьте написание или сбросьте фильтры.`
    : 'В выбранной теме пока нет инструментов. Выберите другую тему или сбросьте фильтр.'

  return (
    <div className="lc-cat">
      <div className="lc-head">
        <h1 className="lc-title">Лаборатория</h1>
        <div className="lc-search" role="search" aria-label="Поиск по лаборатории">
          <Search className="lc-search__icon" size={17} aria-hidden="true" />
          <input
            ref={inputRef}
            className="lc-search__input"
            type="search"
            value={query}
            maxLength={MAX_QUERY}
            placeholder="Метод, тема или L14…"
            aria-label="Поиск по методам и темам лаборатории"
            autoComplete="off"
            spellCheck={false}
            enterKeyHint="search"
            onChange={(event) => updateQuery(event.target.value)}
            onKeyDown={onSearchKeyDown}
          />
          {query && (
            <button
              type="button"
              className="lc-search__clear"
              aria-label="Очистить поиск"
              title="Очистить поиск (Esc)"
              onClick={() => {
                updateQuery('')
                inputRef.current?.focus()
              }}
            >
              <X size={16} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      <div className="lc-quick" role="group" aria-label="Быстрые переходы">
        <a className="lc-quick__link lc-quick__link--primary" href="#datasets?view=mine">
          <Table2 size={16} aria-hidden="true" />
          Изучить свою таблицу
        </a>
        <a className="lc-quick__link" href="#practice/new">
          <FlaskConical size={16} aria-hidden="true" />
          Построить модель
        </a>
        <a className="lc-quick__link" href="#models?view=saved">
          <Bookmark size={16} aria-hidden="true" />
          Мои модели
        </a>
      </div>

      {(continueItem || recentTools.length > 0) && (
        <div className="lc-memory">
          {continueItem && (
            <section className="lc-continue" aria-label="Продолжить работу">
              <span className="lc-continue__icon" aria-hidden="true">
                <Bookmark size={16} />
              </span>
              <div className="lc-continue__text">
                <small>Продолжить</small>
                <b>{continueItem.title}</b>
                <span>{continueItem.meta}</span>
              </div>
              <a className="lc-continue__link" href={continueItem.href}>
                К настройкам
                <ArrowRight size={15} aria-hidden="true" />
              </a>
            </section>
          )}
          {recentTools.length > 0 && (
            <section className="lc-recent" aria-label="Недавние инструменты">
              <small>Недавние инструменты</small>
              <div className="lc-recent__list">
                {recentTools.map((tool) => (
                  <a key={tool.id} className="lc-recent__item" href={tool.href}>
                    <span className="lc-lecture">{tool.lecture}</span>
                    <span>{tool.title}</span>
                  </a>
                ))}
              </div>
            </section>
          )}
        </div>
      )}

      <div className="lc-controls">
        <div className="lc-topics" role="group" aria-label="Быстрый выбор темы">
          {topics.map((item) => (
            <button
              key={item.id}
              type="button"
              className="lc-topic"
              aria-pressed={item.id === topic}
              onClick={() => updateTopic(item.id)}
            >
              {item.label}
              <span className="lc-topic__count">{topicCount(item.id)}</span>
            </button>
          ))}
        </div>
        <p className="lc-status" role="status" aria-live="polite">
          {status}
        </p>
      </div>

      {result.total === 0 ? (
        <section className="lc-empty" aria-labelledby="lc-empty-title">
          <span className="lc-empty__icon" aria-hidden="true">
            <SearchX size={25} />
          </span>
          <h2 className="lc-empty__title" id="lc-empty-title">
            Ничего не найдено
          </h2>
          <p className="lc-empty__text">{emptyText}</p>
          <p className="lc-empty__hint">
            Поиск понимает русские и английские названия: например, «дерево»,{' '}
            <span lang="en">CNN</span>, <span lang="en">SHAP</span> или L14.
          </p>
          <button
            type="button"
            className="lc-empty__reset"
            title="Очистить поиск и выбрать все темы"
            onClick={resetFilters}
          >
            <RotateCcw size={16} aria-hidden="true" />
            Сбросить фильтры
          </button>
        </section>
      ) : (
        <div className="lc-results">
          {result.classic.length > 0 && (
            <section className="lc-group" aria-labelledby="lc-group-classic">
              <div className="lc-group__head">
                <span className="lc-group__icon" aria-hidden="true">
                  <Sparkles size={17} />
                </span>
                <h2 className="lc-group__title" id="lc-group-classic">
                  {classicGroup.title}
                </h2>
                <span className="lc-group__range">{classicGroup.lectures}</span>
              </div>
              <ul className="lc-cards">
                {result.classic.map((card) => (
                  <li className="lc-card-item" key={card.id}>
                    <ClassicCardLink card={card} />
                  </li>
                ))}
              </ul>
            </section>
          )}

          {result.groups.map(({ group, tools }) => {
            const Icon = groupIcons[group.id]
            return (
              <section
                className="lc-group"
                key={group.id}
                aria-labelledby={`lc-group-${group.id}`}
              >
                <div className="lc-group__head">
                  <span className="lc-group__icon" aria-hidden="true">
                    <Icon size={17} />
                  </span>
                  <h2 className="lc-group__title" id={`lc-group-${group.id}`}>
                    {group.title}
                  </h2>
                  <span className="lc-group__range">{group.lectures}</span>
                  <p className="lc-group__note">{group.note}</p>
                </div>
                <ul className="lc-tools">
                  {tools.map((tool) => (
                    <li className="lc-tool-item" key={tool.id}>
                      <ToolLink tool={tool} />
                    </li>
                  ))}
                </ul>
              </section>
            )
          })}
        </div>
      )}
    </div>
  )
}
