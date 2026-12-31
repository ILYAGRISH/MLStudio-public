import {
  Children, createContext, isValidElement, lazy, useCallback, useContext, useEffect,
  useRef, useState, type ComponentProps, type ReactNode,
} from 'react'
import Markdown from 'react-markdown'
import { courseMarkdown } from './courseTex'
import { StaticCode } from './StaticCode'
import 'katex/dist/katex.min.css'
import {
  ArrowLeft,
  ArrowRight,
  BookOpenText,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Download,
  ExternalLink,
  FileText,
  FlaskConical,
  FolderOpen,
  Images,
  PackageOpen,
  Search,
  Video,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { api, algorithms, download, type Algorithm } from './api'
import { GitHubExplanationNote, useLectureKernel } from './LiveLecture'
import { L10AttentionLink } from './L10Attention'
import { AISettingsButton } from './AISettings'
import { AssistantChat } from './AIChat'
import { AiBridgeProvider, useAiBridge } from './aiBridge'
import { buildOutputDraft } from './codeAi'
import { Momentum, MomentumProvider } from './Momentum'
import { BookmarkButton, BookmarkList } from './Bookmarks'
import { ExerciseLink, Exercises } from './Exercises'
import { LectureSidebarInfo } from './LectureSidebarInfo'
import { ReadingIllustrationsDialog } from './ReadingIllustrations'
import { CourseResourcesDialog } from './CourseResources'

const Glossary = lazy(() => import('./glossary/Glossary'))
const Materials = lazy(() => import('./Materials'))

type Lecture = {
  title: string
  chapters: { title: string; start: number; images: number }[]
  code: number
  github?: boolean
  lecturer?: { name: string; photo: string }
  original?: string
  pdf?: string
  colab_url?: string
  notebook_name?: string
}
type CourseStatus = {
  available: boolean
  expected: number
  candidates: number
  ready: number
  missing: string[]
  duplicates: Record<string, string[]>
  invalid: string[]
  read_errors: string[]
  issues: string[]
}

function Credit() {
  return (
    <p className="course-credit">
      ML Studio разработана на основе материалов курса{' '}
      <a href="https://msu.ai/programme" target="_blank" rel="noreferrer">
        MSU.AI v.2.3, 2025 г. <ExternalLink size={13} />
      </a>
    </p>
  )
}

function GitHubTag() {
  return (
    <span
      className="course-github-tag"
      title="Совместимая версия GitHub: без сохранённых выводов, исходники адаптированы к ML Studio"
    >
      GitHub · без выводов
    </span>
  )
}

function GitHubNote() {
  return (
    <div className="course-github-note" role="note">
      <b>Совместимая версия GitHub.</b> Сохранённых выводов нет: структура и исходники
      адаптированы к учебной версии ML Studio. Оригиналы авторов сохраняются отдельно только при
      загрузке через <code>--source github</code>; при <code>--source bundled</code> (локальный
      резерв) их нет, а в резервную копию и восстановление они не входят.
    </div>
  )
}

function Lecturer({ lesson }: { lesson: Lecture }) {
  if (!lesson.lecturer) return null
  const { photo, name } = lesson.lecturer
  return (
    <span className="lecturer">
      <img src={photo} alt={name} width="48" height="48" />
      <span>
        <small>Лектор</small>
        {name}
      </span>
    </span>
  )
}
type Source = { href?: string; page?: number; adapted?: boolean }
type Cell = {
  id: number
  type: string
  source: string
  links: Record<string, Source>
  results: { text?: string; stderr?: boolean; image?: string; mime?: string }[]
}
const num = (i: number) => String(i + 1).padStart(2, '0')
const VIDEO_LECTURES = [
  'https://msu.ai/introduction_to_ml',
  'https://msu.ai/linear_models',
  'https://msu.ai/decision_trees_ensembles',
  'https://msu.ai/feature_engineering',
  'https://msu.ai/neural_networks',
  'https://msu.ai/convolutional_neural_networks',
  'https://msu.ai/how_to_train_nn',
  'https://msu.ai/nn_architectures',
  'https://msu.ai/recurrent_neural_networks',
  'https://msu.ai/transformers',
  'https://msu.ai/segmentation_detection',
  'https://msu.ai/representation_learning_autoencoders',
  'https://msu.ai/generative_models',
  'https://msu.ai/explainability',
  'https://msu.ai/reinforcement_learning',
] as const

function TextOutput({ text, stderr, filename, onAskAi }: { text: string; stderr?: boolean; filename: string; onAskAi?: () => void }) {
  const [expanded, setExpanded] = useState(false)
  if (!text.trim()) return null
  const lines = text.replace(/\r?\n$/, '').split(/\r?\n/)
  const wrap = lines.some((line) => line.length > 240)
  const long = lines.length > 16 || text.length > 1600
  const className = wrap ? 'output wrap-output' : 'output'
  const ask = onAskAi ? (
    <button type="button" className="secondary live-output-ai live-author-ai" title="Подготовить черновик вопроса по этому авторскому выводу (без отправки)" onClick={onAskAi}>
      {stderr ? 'Спросить ИИ об авторской ошибке' : 'Спросить ИИ об авторском результате'}
    </button>
  ) : null
  if (!long && !stderr) return <div className="live-output"><pre className={className}>{text}</pre>{ask}</div>

  const preview =
    lines.length > 16
      ? [lines.slice(0, 8).join('\n').slice(0, 1100), lines.slice(-2).join('\n').slice(-300)]
      : [text.slice(0, 1100), text.slice(-300)]
  return (
    <div className="notebook-output">
      <div className="output-tools">
        <span>
          {stderr ? 'Журнал выполнения' : 'Вывод'} · {text.length.toLocaleString('ru-RU')} симв.
        </span>
        <button className="link" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          {expanded ? 'Свернуть' : 'Показать полностью'}
        </button>
        <button
          className="link"
          title="Скачать полный текст"
          onClick={() => download(new Blob([text], { type: 'text/plain;charset=utf-8' }), filename)}
        >
          <Download size={15} /> TXT
        </button>
      </div>
      {(expanded || !stderr) && (
        <pre className={className} key={String(expanded)} tabIndex={0}>
          {expanded ? text : preview.join('\n…\n')}
        </pre>
      )}
      {ask}
    </div>
  )
}

type Practice = { experiment: (a: Algorithm) => void }
function Picture({
  src,
  alt,
  width,
  open,
}: {
  src: string
  alt: string
  width?: string | number
  open: (node: HTMLElement) => void
}) {
  const [failed, fail] = useState(false)
  if (src.endsWith('?demo=momentum')) return <Momentum expand={open} />
  if (failed)
    return (
      <span className="missing-picture" data-original={src}>
        Иллюстрация недоступна ·{' '}
        <a href={src} target="_blank" rel="noreferrer">
          Открыть источник
        </a>
      </span>
    )
  const image = (
    <img
      className="course-picture"
      src={src}
      alt={alt}
      width={width}
      loading="lazy"
      referrerPolicy="no-referrer"
      onError={() => fail(true)}
      role="button"
      tabIndex={0}
      title="Увеличить иллюстрацию"
      onClick={(e) => {
        e.preventDefault()
        open(e.currentTarget)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          open(e.currentTarget)
        }
      }}
    />
  )
  return src.endsWith('?frame=pdf') ? (
    <span className="printed-frame">
      {image}
      <small>Статичный кадр из PDF</small>
    </span>
  ) : (
    image
  )
}

type MarkdownBlockResult = ReturnType<ReturnType<typeof useLectureKernel>['markdownBlock']>
type MarkdownCodeContextValue = {
  cellId: number
  github: boolean
  markdownBlock: (cell: number, code: string) => MarkdownBlockResult
}
const MarkdownCodeContext = createContext<MarkdownCodeContextValue | null>(null)
const ReaderOpenContext = createContext<(node: HTMLElement) => void>(() => {})
const MARKDOWN_COMPONENTS = { img: MarkdownImage, a: MarkdownAnchor, pre: MarkdownPre }

function MarkdownImage({ src, alt, width }: { src?: string | number; alt?: string; width?: string | number }) {
  const open = useContext(ReaderOpenContext)
  return typeof src === 'string' ? (
    <Picture key={src} src={src} alt={alt || 'Иллюстрация курса'} width={width} open={open} />
  ) : null
}

function MarkdownAnchor({ node: _node, ...props }: ComponentProps<'a'> & { node?: unknown }) {
  return <a {...props} target="_blank" rel="noreferrer" />
}

function MarkdownPre({ children }: { children?: ReactNode }) {
  const ctx = useContext(MarkdownCodeContext)
  const child = Children.toArray(children)[0]
  if (ctx && isValidElement<{ className?: string; children?: ReactNode }>(child)) {
    const language = /(?:^|\s)language-([\w-]+)/.exec(
      child.props.className || '',
    )?.[1]?.toLowerCase()
    if (
      (language === 'python' || !language) &&
      typeof child.props.children === 'string'
    ) {
      const block = ctx.markdownBlock(ctx.cellId, child.props.children)
      if (block)
        return (
          <StaticCode
            code={block.code}
            groups={block.explanations}
            label={`${block.language === 'python' ? 'Python' : 'Текст'} · ячейка ${block.cell}, блок ${block.block + 1}`}
            source={block.id}
          >
            {ctx.github && <GitHubExplanationNote staticBlock />}
          </StaticCode>
        )
    }
  }
  return <pre>{children}</pre>
}

function MarkdownCell({
  cell,
  github,
  markdownBlock,
}: {
  cell: Cell
  github: boolean
  markdownBlock: MarkdownCodeContextValue['markdownBlock']
}) {
  const codeContext = { cellId: cell.id, github, markdownBlock }
  return (
    <MarkdownCodeContext.Provider value={codeContext}>
      <Markdown
        {...courseMarkdown(cell.source, { formulaControls: true })}
        components={MARKDOWN_COMPONENTS}
      />
    </MarkdownCodeContext.Provider>
  )
}

type GalleryData = { pictures: string[]; initial: number; sources: Record<string, Source> }
function Gallery({
  pictures,
  initial,
  sources,
  index,
  lesson,
  close,
}: GalleryData & {
  index: number
  lesson: Lecture
  close: () => void
}) {
  const [pos, select] = useState(initial)
  const [large, zoom] = useState(false)
  const [failed, fail] = useState(false)
  const interactive = pictures[pos] === 'momentum'
  const source = pictures[pos].startsWith('data:') ? undefined : sources[pictures[pos]]
  const pdf = source?.page && lesson.pdf ? `/api/course/${index}/pdf#page=${source.page}` : undefined
  const reference = source?.href || (!pdf ? lesson.original : undefined)
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    dialog.current?.showModal()
  }, [])
  const move = (by: number) => {
    select((pos + by + pictures.length) % pictures.length)
    zoom(false)
    fail(false)
  }
  return (
    <dialog
      ref={dialog}
      className="gallery"
      onCancel={close}
      onKeyDown={(e) => {
        if (e.target instanceof HTMLInputElement) return
        if (e.key === 'ArrowLeft') move(-1)
        if (e.key === 'ArrowRight') move(1)
      }}
    >
      <div className="row spread">
        <strong>
          Иллюстрация {pos + 1} из {pictures.length}
          {pictures[pos].endsWith('?frame=pdf') && ' · Кадр из PDF'}
        </strong>
        <div className="row">
          <button className="icon" title="Предыдущая" disabled={pictures.length < 2} onClick={() => move(-1)}>
            <ArrowLeft />
          </button>
          <button className="icon" title="Следующая" disabled={pictures.length < 2} onClick={() => move(1)}>
            <ArrowRight />
          </button>
          {!interactive && (
            <button className="icon" title="Масштаб" onClick={() => zoom(!large)}>
              {large ? <ZoomOut /> : <ZoomIn />}
            </button>
          )}
          <button className="icon" title="Закрыть" onClick={close}>
            <X />
          </button>
        </div>
      </div>
      <div key={pos} className={large ? 'zoomed' : ''}>
        {!interactive && (
          <div className="gallery-sources">
            {source?.adapted && <span>Адаптация ML Studio</span>}
            {reference && (
              <a href={reference} target="_blank" rel="noreferrer">
                Источник · {new URL(reference).hostname} <ExternalLink size={13} />
              </a>
            )}
            {pdf && (
              <a href={pdf} target="_blank" rel="noreferrer">
                <FileText size={14} /> PDF · с. {source?.page}
              </a>
            )}
          </div>
        )}
        {pictures[pos].startsWith('https:') && (
          <span className="missing-picture">
            {failed ? 'Источник недоступен' : 'Иллюстрация из сети'} ·{' '}
            <a href={pictures[pos]} target="_blank" rel="noreferrer">
              Открыть источник
            </a>
          </span>
        )}
        {interactive ? (
          <Momentum />
        ) : (
          !failed && (
            <img
              src={pictures[pos]}
              referrerPolicy="no-referrer"
              alt="Иллюстрация курса"
              onError={() => fail(true)}
              onClick={() => zoom(!large)}
            />
          )
        )}
      </div>
    </dialog>
  )
}
function Reader({
  index,
  chapter,
  target,
  lesson,
  experiment,
  onPlaceChange,
}: { index: number; chapter: number; target: string; lesson: Lecture; onPlaceChange?: (cell: number | null) => void } & Practice) {
  const [cells, setCells] = useState<Cell[]>([])
  const [refreshKey, setRefreshKey] = useState(0)
  const [readingOpen, setReadingOpen] = useState(false)
  const live = useLectureKernel(index, chapter, Boolean(lesson.github))
  const bridge = useAiBridge()
  const aiEnabled = Boolean(bridge?.enabled)
  const [error, setError] = useState('')
  const article = useRef<HTMLElement>(null)
  const [gallery, show] = useState<GalleryData>()
  const openRef = useRef<(image?: HTMLElement | number) => void>(() => {})
  const openMarkdown = useCallback((node: HTMLElement) => openRef.current(node), [])
  const placeCallback = useRef(onPlaceChange)
  placeCallback.current = onPlaceChange
  function askAuthorOutput(cellId: number, source: string, results: Cell['results'], outputIndex: number, text: string, stderr?: boolean) {
    if (!bridge || !aiEnabled) return
    const outcome = buildOutputDraft({
      lecture: index,
      chapter,
      cell: cellId,
      output: { text, stderr },
      outputIndex,
      outputsCount: results.length,
      author: true,
      result: { code: source },
    })
    if (outcome.ok) {
      bridge.request({ kind: 'draft', lecture: index, chapter, cell: cellId, draft: outcome.draft, question: outcome.question, context: outcome.context, focusEnd: true, action: `author-output:${cellId}:${outputIndex}` })
    } else {
      bridge.request({ kind: 'notice', lecture: index, chapter, cell: cellId, message: outcome.error })
    }
  }
  function open(image?: HTMLElement | number) {
    const nodes = Array.from(
      article.current!.querySelectorAll<HTMLElement>('img.course-picture,[data-original]'),
    )
    const initial = typeof image === 'number' ? image - 1 : image ? nodes.indexOf(image) : 0
    if (!nodes[initial]) return
    if (typeof image === 'number') nodes[initial].scrollIntoView({ block: 'center' })
    show({
      sources: Object.assign({}, ...cells.map((c) => c.links)),
      pictures: nodes.map((n) =>
        n instanceof HTMLImageElement ? n.getAttribute('src')! : n.dataset.original!,
      ),
      initial,
    })
  }
  openRef.current = open
  const waitingForEditor = target.startsWith('cell-') && live.loading
  useEffect(() => {
    if (!cells.length || waitingForEditor) return
    const cellMatch = /^cell-(\d+)(?:-line-(\d+))?$/.exec(target)
    if (cellMatch) {
      const cellId = cellMatch[1]
      const lineNo = cellMatch[2]
      const lineNode = lineNo ? document.getElementById(`cell-${cellId}-line-${lineNo}`) : null
      if (lineNode) {
        lineNode.scrollIntoView({ block: 'center' })
        lineNode.classList.add('line-target')
        window.setTimeout(() => lineNode.classList.remove('line-target'), 1800)
        return
      }
      const cell = document.getElementById(`cell-${cellId}`)
      const output = cell?.querySelector('.output-tools')
      if (output) output.scrollIntoView({ block: 'center' })
      else cell?.scrollIntoView()
    } else if (+target > 0) open(+target)
  }, [cells, target, waitingForEditor])
  useEffect(() => {
    let active = true
    api<Cell[]>(`course/${index}/${chapter}`)
      .then((c) => {
        if (active) setCells(c)
      })
      .catch((e) => setError(e.message))
    return () => {
      active = false
    }
  }, [index, chapter, refreshKey])
  useEffect(() => {
    if (!placeCallback.current) return
    if (!cells.length) {
      placeCallback.current(null)
      return
    }
    let frame = 0
    const update = () => {
      frame = 0
      const nodes = Array.from(article.current?.querySelectorAll<HTMLElement>('.cell[id^="cell-"]') ?? [])
      if (!nodes.length) {
        placeCallback.current?.(null)
        return
      }
      const current = nodes.find((node) => node.getBoundingClientRect().bottom > 100) ?? nodes[nodes.length - 1]
      const id = Number(current.id.slice('cell-'.length))
      placeCallback.current?.(Number.isFinite(id) ? id : null)
    }
    const schedule = () => {
      if (!frame) frame = window.requestAnimationFrame(update)
    }
    update()
    window.addEventListener('scroll', schedule, { passive: true })
    window.addEventListener('resize', schedule)
    return () => {
      if (frame) window.cancelAnimationFrame(frame)
      window.removeEventListener('scroll', schedule)
      window.removeEventListener('resize', schedule)
      placeCallback.current?.(null)
    }
  }, [cells, target])
  return (
    <MomentumProvider>
      <ReaderOpenContext.Provider value={openMarkdown}>
      <div className="reader">
        <aside>
          <a href="#course">
            <ArrowLeft size={16} /> Все лекции
          </a>
          <h3>
            {num(index)}. {lesson.title}
          </h3>
          <Lecturer lesson={lesson} />
          <BookmarkButton lecture={index} chapter={chapter} />
          <AISettingsButton />
          <a href={`#course/glossary/?lecture=${index + 1}&chapter=${chapter}`}>
            <BookOpenText size={16} /> Термины лекции
          </a>
          <div className="lecture-links">
            {lesson.pdf && (
              <a href={`/api/course/${index}/pdf`} target="_blank" rel="noreferrer">
                <FileText size={15} />
                PDF {lesson.pdf === 'PDF' ? '' : `v.${lesson.pdf}`}
              </a>
            )}
            {index >= 0 && index < VIDEO_LECTURES.length && (
              <a
                href={VIDEO_LECTURES[index]}
                target="_blank"
                rel="noopener noreferrer"
                title={`Видеолекция L${num(index)} «${lesson.title}» — открыть на MSU.AI в новой вкладке`}
                aria-label={`Видеолекция L${num(index)} на MSU.AI (откроется в новой вкладке)`}
              >
                <Video size={15} aria-hidden="true" />
                Видеолекция
              </a>
            )}
            {lesson.original && lesson.original !== VIDEO_LECTURES[index] && (
              <a href={lesson.original} target="_blank" rel="noopener noreferrer">
                MSU.AI <ExternalLink size={14} />
              </a>
            )}
          </div>
          <LectureSidebarInfo index={index} lesson={lesson} />
          {lesson.chapters.map((c, j) => (
            <a key={j} className={j === chapter ? 'selected' : ''} href={`#course/${index}/${j}`}>
              {c.title}
            </a>
          ))}
          <a href={`#course/exercises/l${num(index)}`}>
            Упражнения L{num(index)} <ChevronRight size={16} />
          </a>
          {index === 3 && (
            <a
              className="primary practice"
              href={
                [
                  '#lab/l04/balance',
                  '#lab/l04/dbscan',
                  '#practice/customers',
                  '#lab/l04/pca/wine_quality',
                  '#lab/l04/selection/wine_quality',
                  '#lab/l04/selection',
                  '#lab/l04/pca',
                ][chapter]
              }
            >
              <FlaskConical size={16} />К эксперименту L04
            </a>
          )}
          {index === 4 && (
            <a className="primary practice" href="#lab/l05">
              <FlaskConical size={16} />Обучить сеть на MNIST
            </a>
          )}
          {index === 5 && (
            <a className="primary practice" href={chapter === 2 || chapter === 4 ? '#lab/l06/cnn' : '#lab/l06'}>
              <FlaskConical size={16} />{chapter === 2 || chapter === 4 ? 'Обучить CNN' : 'Свёртка по шагам'}
            </a>
          )}
          {index === 7 && (
            <a className="primary practice" href="#lab/l08">
              <FlaskConical size={16} />Сравнить архитектуры CNN
            </a>
          )}
          {index === 6 && (
            <a className="primary practice" href={chapter === 7 || chapter === 0 ? '#lab/l07' : '#lab/l07/training'}>
              <FlaskConical size={16} />{chapter === 7 || chapter === 0 ? 'Сравнить оптимизаторы' : 'Режимы обучения'}
            </a>
          )}
          {index === 8 && (
            <a className="primary practice" href={chapter < 2 ? '#lab/l09/forecast' : chapter === 2 ? '#lab/l09' : '#lab/l09/text'}>
              <FlaskConical size={16} />
              {chapter < 2 ? 'Прогноз пассажиропотока' : chapter === 2 ? 'Ячейки RNN по шагам' : 'Посимвольная генерация'}
            </a>
          )}
          {index === 9 && (
            <a className="primary practice" href={'#lab/l10' + (['', '', '', '/news', '/generation', '/vit'][chapter] ?? '')}>
              <FlaskConical size={16} />
              {chapter === 3 ? 'Классификация новостей BBC' : chapter === 4 ? 'Стратегии генерации' :
                chapter === 5 ? 'Патчи и внимание ViT' : 'Механизм внимания'}
            </a>
          )}
          {index === 10 && (
            <a className="primary practice" href={chapter === 1 ? '#lab/l11' : chapter === 2 ? '#lab/l11/detection' : '#lab/l11/photo'}>
              <FlaskConical size={16} />
              {chapter === 1 ? 'Маски, IoU и Dice' : chapter === 2 ? 'Рамки и NMS' : 'Mask R-CNN на фото'}
            </a>
          )}
          {index === 11 && (
            <a className="primary practice" href={'#lab/l12' + (['', '', '/ae', '/vae', '/cvae'][chapter] ?? '')}>
              <FlaskConical size={16} />
              {['Поиск по сходству', 'Triplet loss', 'Автоэнкодер', 'Обучить VAE', 'Обучить CVAE'][chapter]}
            </a>
          )}
          {index === 12 && (
            <a className="primary practice" href={'#lab/l13' + (['', '', '/gan', '/diffusion'][chapter] ?? '')}>
              <FlaskConical size={16} />
              {['От шума к параболе', 'Обучение GAN', 'DCGAN и cGAN', 'Диффузия по шагам'][chapter]}
            </a>
          )}
          {index === 13 && (
            <a className="primary practice" href={'#lab/l14' + (['', '', '', '/perturbation', '/gradients'][chapter] ?? '')}>
              <FlaskConical size={16} />
              {['Лаборатория объяснимости', 'Объяснимость моделей', 'Важность признаков и SHAP', 'Локальные объяснения', 'Градиентные карты'][chapter]}
            </a>
          )}
          {index === 14 && (
            <a className="primary practice" href={'#lab/l15' + (['', '', '', '/cartpole', '/mdp', '/cartpole'][chapter] ?? '')}>
              <FlaskConical size={16} />
              {['Лаборатория RL', 'Стратегии агента', 'Многорукие бандиты', 'Метод CEM', 'MDP и уравнение Беллмана', 'Обучение CartPole'][chapter]}
            </a>
          )}
          {(Object.keys(algorithms) as Algorithm[])
            .filter((a) => algorithms[a].theory.startsWith(index + '/'))
            .map((a) => (
              <button className="primary practice" key={a} onClick={() => experiment(a)}>
                <FlaskConical size={16} />
                {a === 'knn' ? 'К эксперименту k-NN' : algorithms[a].title}
              </button>
            ))}
        </aside>
        {gallery && <Gallery {...gallery} index={index} lesson={lesson} close={() => show(undefined)} />}
        <ReadingIllustrationsDialog
          open={readingOpen}
          lecture={index}
          onClose={() => setReadingOpen(false)}
          onInstalled={() => setRefreshKey((value) => value + 1)}
        />
        <article ref={article} className="panel">
          {lesson.github && <GitHubNote />}
          {live.enabled && live.bar}
          <div className="chapter-tools">
            {!!lesson.chapters[chapter].images && !!cells.length && (
              <button className="link chapter-images" onClick={() => open()}>
                <Images size={16} />
                Иллюстрации раздела · {lesson.chapters[chapter].images}
              </button>
            )}
            <button type="button"
              className="link reading-open-button"
              title="Локальные ZIP-пакеты иллюстраций для чтения: проверка и установка без сети"
              onClick={() => setReadingOpen(true)}>
              <Images size={16} aria-hidden="true" />
              Иллюстрации офлайн
            </button>
          </div>
          {error || (!cells.length ? 'Загружаем раздел…' : null)}
          {cells.map((c) => {
            if (c.type === 'markdown') {
              const l10AttentionLink = index === 9 && c.id === 54
              return (
                <div key={c.id} id={`cell-${c.id}`} className="lecture-md" data-cell={c.id}>
                  <MarkdownCell cell={c} github={Boolean(lesson.github)} markdownBlock={live.markdownBlock} />
                  {l10AttentionLink && <div className="l10-att-link-row"><L10AttentionLink/></div>}
                </div>
              )
            }
            const tsneAnalog = index === 3 && c.id === 507 && c.source.includes('tSNE.html') && c.source.includes('HTML(filename=')
            return (
              <div key={c.id} className="cell" id={`cell-${c.id}`}>
                {tsneAnalog && (
                  <div className="course-github-note" role="note">
                    <a href="/demos/tsne-mlstudio.html" target="_blank" rel="noopener noreferrer">
                      Открыть учебный аналог t-SNE
                    </a>
                    <br />
                    ML Studio · 56 точек, 300 шагов. Без сети. Оригинал ячейки не меняется.
                  </div>
                )}
                {live.cell(c.id, c.source, <>
                {c.results.map((o, j) =>
                  o.image ? (
                    <Picture
                      key={j}
                      open={open}
                      src={`data:${o.mime || 'image/png'};base64,` + o.image}
                      alt="График из ноутбука"
                    />
                  ) : (
                    <TextOutput
                      key={j}
                      text={o.text ?? ''}
                      stderr={o.stderr}
                      filename={`L${num(index)}-cell-${c.id}-output-${j + 1}.txt`}
                      onAskAi={aiEnabled && bridge ? () => askAuthorOutput(c.id, c.source, c.results, j, o.text ?? '', o.stderr) : undefined}
                    />
                  ),
                )}</>)}
              </div>
            )
          })}
          <div className="row spread">
            <a href="#course">
              <ArrowLeft size={16} /> К лекциям
            </a>
            {chapter + 1 < lesson.chapters.length && (
              <a href={`#course/${index}/${chapter + 1}`}>
                Следующий раздел <ArrowRight size={16} />
              </a>
            )}
          </div>
          <Credit />
        </article>
      </div>
      </ReaderOpenContext.Provider>
    </MomentumProvider>
  )
}

function CourseLinks({ onOpenResources }: { onOpenResources?: () => void }) {
  return (
    <nav className="course-install-links" aria-label="Разделы курса без лекций">
      <a href="#course/exercises">
        <FlaskConical size={17} />
        Упражнения
      </a>
      <a href="#course/glossary">
        <BookOpenText size={17} />
        Справочник
      </a>
      <a href="#course/materials">
        <FolderOpen size={17} />
        Каталог материалов
      </a>
      {onOpenResources && (
        <button type="button" className="secondary course-resources-open"
          title="Проверить наличие и выбрать материалы для подготовки" aria-haspopup="dialog"
          onClick={onOpenResources}>
          <PackageOpen size={17} aria-hidden="true" />
          Подготовить материалы
        </button>
      )}
    </nav>
  )
}

function CourseState({ children, onOpenResources }: { children: ReactNode; onOpenResources?: () => void }) {
  return (
    <div className="course-state">
      <div className="headline course-head">
        <h1>Курс МГУ</h1>
      </div>
      <Credit />
      <CourseLinks onOpenResources={onOpenResources} />
      {children}
    </div>
  )
}

function CourseUnavailable({
  status,
  statusError,
  direct,
  onOpenResources,
}: {
  status: CourseStatus | null
  statusError: string
  direct: boolean
  onOpenResources?: () => void
}) {
  const issues = status?.issues?.filter(Boolean) ?? []
  return (
    <CourseState onOpenResources={onOpenResources}>
      <section className="course-install panel" aria-labelledby="course-install-title">
        <div className="course-install-head">
          <span className="course-install-icon" aria-hidden="true">
            <BookOpenText size={24} />
          </span>
          <div>
            <h2 id="course-install-title">
              {direct ? 'Лекция по прямой ссылке пока недоступна' : 'Курс МГУ пока не установлен'}
            </h2>
            <p>
              Для курса нужен полный согласованный комплект из 15 ноутбуков{' '}
              <code>L01_…L15_*.ipynb</code> в соседней папке <code>..\MSU</code>.
            </p>
          </div>
        </div>
        <p className="course-install-subtitle">
          Выберите один источник и выполните команду из корня ML Studio (источник не переключается
          автоматически, существующие файлы не перезаписываются):
        </p>
        <div className="course-install-modes" role="list" aria-label="Источники курса">
          <div className="course-install-mode" role="listitem">
            <code>.\install-course.bat</code>
            <div>
              <b>Colab MSU.AI — с сохранёнными выводами.</b>
              <p>
                Официальные ноутбуки по прямым ссылкам MSU.AI; нужен интернет. Та же команда
                явно: <code>.\install-course.bat --source colab</code>.
              </p>
            </div>
          </div>
          <div className="course-install-mode" role="listitem">
            <code>.\install-course.bat --source github</code>
            <div>
              <b>GitHub — совместимая версия без сохранённых выводов.</b>
              <p>
                Структура и исходники адаптированы к учебной версии ML Studio. Оригиналы авторов
                сохраняются отдельно в <code>..\MSU\github-originals</code> только при такой
                загрузке и в резервную копию не входят.
              </p>
            </div>
          </div>
          <div className="course-install-mode" role="listitem">
            <code>.\install-course.bat --source bundled</code>
            <div>
              <b>Локальный резерв — установка курса без сети при установленном Python.</b>
              <p>
                Те же проверенные совместимые копии GitHub (6115 ячеек, без сохранённых выводов)
                из встроенного ZIP <code>course-reserve/notebooks/msu-ai-course-bundled.zip</code>;
                отдельные <code>github-originals</code> не создаются, копируются только
                недостающие <code>.ipynb</code>. Для новичка — двойной щелчок по{' '}
                <code>install-course-offline.bat</code> в корне: окно не закрывается до прочтения
                результата. Отдельно <code>course-reserve/examples</code> содержит три схемы
                L02/L06/L11 (CC0 1.0), оригинальный Wine Quality L04 (UCI, CC BY 4.0), собственные
                линейные веса L05 (<code>L05/mlstudio_alt_l05_*_linear_weights.txt</code>, не авторские)
                и собственные веса ML Studio для L06 (<code>2layer-mlstudio.pt</code> и метаданные{' '}
                <code>2layer-mlstudio.json</code>, не авторские). Схемы автоматически показываются
                при отсутствии локальной копии, Wine Quality используется{' '}
                <code>tools.download_l04</code> при отсутствии <code>raw</code> до сетевой
                загрузки, а резервы L05 и L06 доступны офлайн как явные варианты весов; лицензии и
                SHA-256 — в <code>course-reserve/examples/README.md</code>,{' '}
                <code>course-reserve/examples/L05/README.md</code> и <code>SOURCES.md</code>; общий{' '}
                <code>manifest.json</code> по-прежнему описывает 6 материалов. Оригинальный{' '}
                <code>2layer.pt</code>, архив CIFAR-10 и остальные данные, PDF и медиа не входят;
                офлайн доступны не все возможности приложения.
              </p>
            </div>
          </div>
          <div className="course-install-mode" role="listitem">
            <code>.\install-course.bat --from-folder "D:\Backup\MSU"</code>
            <div>
              <b>Своя папка — без сети.</b>
              <p>
                Укажите путь к папке с проверенным комплектом из 15 ноутбуков с исходными
                именами (в том числе к пользовательской резервной копии); пример пути замените на
                свой.
              </p>
            </div>
          </div>
        </div>
        <ol className="course-install-steps course-install-after">
          <li>
            <b>
              Проверьте комплект без сети: <code>.\install-course.bat --check</code>.
            </b>
          </li>
          <li>
            <b>Перезапустите ML Studio.</b> Курс появится только при полном наборе L01–L15 без
            дублей и ошибок чтения.
          </li>
          <li>
            <b>
              Для запуска Python-ячеек по желанию выполните <code>.\install-live-roll.bat</code>.
            </b>{' '}
            В окне «Подготовка к лекции» библиотеки в общую <code>.venv-live</code> и файлы из
            списка источников лекции можно подготовить кнопками по запросу; команды остаются в
            разделе «Команды PowerShell для опытных». Скрипты и сторонние ресурсы остаются ручными.
            Установка только по нажатию кнопки; закрытие окна её не прерывает. Автоматического
            запуска кода и авто-сброса ядра нет.
          </li>
        </ol>
        {(issues.length > 0 || statusError) && (
          <div className="course-install-diagnostics" role="status">
            {statusError ? (
              <p>Не удалось получить диагностику комплекта: {statusError}</p>
            ) : (
              <>
                <b>Что обнаружено при проверке:</b>
                <ul>
                  {issues.map((issue, index) => (
                    <li key={index}>{issue}</li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}
        <p className="course-install-note">
          Лаборатории и практикум работают и без курса. Упражнения, справочник и материалы доступны
          по ссылкам выше.
        </p>
      </section>
    </CourseState>
  )
}

type CourseProps = Practice & { route: string; replaceRoute: (route: string) => void }

export default function Course({ route, experiment, replaceRoute }: CourseProps) {
  const [list, setList] = useState<Lecture[]>([])
  const [query, setQuery] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [status, setStatus] = useState<CourseStatus | null>(null)
  const [statusError, setStatusError] = useState('')
  const [place, setPlace] = useState<{ route: string; cell: number | null }>({ route: '', cell: null })
  const [resourcesOpen, setResourcesOpen] = useState(false)
  useEffect(() => {
    let cancelled = false
    api<Lecture[]>('course')
      .then(async (lectures) => {
        if (cancelled) return
        setList(lectures)
        if (lectures.length !== 15) {
          try {
            const info = await api<CourseStatus>('course/status')
            if (!cancelled) setStatus(info)
          } catch (e) {
            if (!cancelled) setStatusError(e instanceof Error ? e.message : 'неизвестная ошибка')
          }
        }
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Ошибка API')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])
  const [routePath] = route.split('?')
  const [, idx, section, target = ''] = routePath.split('/')
  if (idx === 'exercises') return <Exercises key={section} id={section} />
  if (idx === 'glossary') return <Glossary route={route} replaceRoute={replaceRoute} lessons={list} />
  if (idx === 'materials') return <Materials lessons={list} />
  if (loading) {
    return (
      <CourseState>
        <div className="empty" role="status" aria-live="polite">
          Загружаем лекции…
        </div>
      </CourseState>
    )
  }
  if (error) {
    return (
      <CourseState>
        <p className="message error" role="alert">
          Не удалось загрузить список лекций: {error}
        </p>
        <p className="course-install-note">
          Проверьте, что сервер ML Studio запущен, и обновите страницу.
        </p>
      </CourseState>
    )
  }
  if (list.length !== 15) {
    return (
      <>
        <CourseUnavailable status={status} statusError={statusError}
          direct={/^\d+$/.test(idx ?? '')} onOpenResources={() => setResourcesOpen(true)} />
        <CourseResourcesDialog open={resourcesOpen} onClose={() => setResourcesOpen(false)} canOpenCourse={false} />
      </>
    )
  }
  const lectureIndex = /^\d+$/.test(idx ?? '') ? Number(idx) : -1
  const chapterIndex = /^\d+$/.test(section ?? '') ? Number(section) : -1
  const lesson = lectureIndex >= 0 && lectureIndex < list.length ? list[lectureIndex] : undefined
  if (lesson && chapterIndex >= 0 && chapterIndex < lesson.chapters.length) {
    const placeCell = place.route === route ? place.cell : null
    return (
      <AiBridgeProvider key={lectureIndex}>
        <div className="reader-shell">
          <Reader
            key={route}
            index={lectureIndex}
            chapter={chapterIndex}
            target={target}
            lesson={lesson}
            experiment={experiment}
            onPlaceChange={(cell) => setPlace({ route, cell })}
          />
          <AssistantChat key={lectureIndex} lecture={lectureIndex} chapter={chapterIndex}
            chapterTitle={lesson.chapters[chapterIndex].title} cell={placeCell} />
        </div>
      </AiBridgeProvider>
    )
  }
  if (lectureIndex >= 0 && chapterIndex >= 0) {
    return (
      <CourseState>
        <p className="message error" role="alert">
          Лекция или раздел не найдены. <a href="#course">К списку лекций</a>
        </p>
      </CourseState>
    )
  }
  const filtered = list
    .map((l, i) => ({ ...l, i }))
    .filter((l) =>
      [l.title, l.lecturer?.name, ...l.chapters.map((c) => c.title)]
        .join(' ')
        .toLowerCase()
        .replaceAll('ё', 'е')
        .includes(query.trim().toLowerCase().replaceAll('ё', 'е')),
    )
  return (
    <>
      <div className="headline course-head">
        <h1>
          Курс МГУ <span className="badge">{list.length} лекций</span>
        </h1>
        <div className="course-head-controls">
          <div className="course-head-actions">
            <a href="#course/glossary" className="secondary">
              <BookOpenText />
              Справочник
            </a>
            <a href="#course/materials" className="secondary">
              <FolderOpen />
              Каталог материалов
            </a>
            <button type="button" className="secondary course-resources-open"
              title="Проверить наличие и выбрать материалы для подготовки" aria-haspopup="dialog"
              onClick={() => setResourcesOpen(true)}>
              <PackageOpen size={18} aria-hidden="true" />
              Подготовить материалы
            </button>
          </div>
          <label className="search">
            <Search size={17} />
            <input placeholder="Тема или лектор" value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
        </div>
      </div>
      <Credit />
      <ExerciseLink />
      <BookmarkList lessons={list} />
      <div className="panel list lecture-list">
        {filtered.map((l) => (
          <a key={l.i} href={`#course/${l.i}/0`}>
            <b className="badge">{num(l.i)}</b>
            <div className="grow">
              <h3>{l.title}</h3>
              <small>
                Разделов: {l.chapters.length} · Ячеек кода: {l.code} · Иллюстраций:{' '}
                {l.chapters.reduce((n, c) => n + c.images, 0)}
              </small>
              {l.github && <GitHubTag />}
            </div>
            <Lecturer lesson={l} />
            <ChevronRight size={18} />
          </a>
        ))}
        {!filtered.length && <p>Темы не найдены</p>}
      </div>
      <CourseResourcesDialog open={resourcesOpen} onClose={() => setResourcesOpen(false)} canOpenCourse />
    </>
  )
}
