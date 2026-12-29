import { useEffect, useState, type CSSProperties } from 'react'
import {
  ArrowUpRight,
  BarChart3,
  BookOpen,
  Brain,
  Check,
  ChevronLeft,
  ChevronRight,
  Code2,
  Download,
  Image as ImageIcon,
  Info,
  ListChecks,
  LoaderCircle,
  RefreshCw,
  Workflow,
} from 'lucide-react'
import { api, download } from './api'
import {
  BlockDiagram,
  TensorGlyph,
  diagramLegend,
  type ArchFamily,
} from './ArchitecturesDiagrams'
import './architectures.css'

export type VisionLayer = {
  name: string
  shape: string
  params: number
  macs: number
  description: string
}

export type Vision = {
  family: ArchFamily
  width: number
  params: number
  macs: number
  layers: VisionLayer[]
  code: string
}

type FamilyMeta = {
  id: ArchFamily
  title: string
  tagline: string
  section: number
  accent: string
  soft: string
}

const FAMILIES: FamilyMeta[] = [
  {
    id: 'vgg',
    title: 'VGG',
    tagline: 'Две свёртки 3×3 подряд',
    section: 3,
    accent: '#6a55d8',
    soft: '#efecfb',
  },
  {
    id: 'inception',
    title: 'Inception',
    tagline: 'Четыре ветки и склейка',
    section: 4,
    accent: '#168f8c',
    soft: '#e2f5f4',
  },
  {
    id: 'resnet',
    title: 'ResNet',
    tagline: 'Сумма с входом — skip connection',
    section: 6,
    accent: '#3466d9',
    soft: '#e7effc',
  },
  {
    id: 'resnext',
    title: 'ResNeXt',
    tagline: 'ResNet со свёртками groups=4',
    section: 7,
    accent: '#c94f84',
    soft: '#fbe8f0',
  },
]

const FAMILY: Record<ArchFamily, FamilyMeta> = Object.fromEntries(
  FAMILIES.map((f) => [f.id, f]),
) as Record<ArchFamily, FamilyMeta>

const WIDTHS = [16, 32, 64]
const STEP_TAGS = ['stem', 'блок 1', 'MaxPool', 'блок 2', 'GAP', 'выход']
const POOL_COLOR = '#4a8fe8'
const GAP_COLOR = '#1f9d8f'
const LINEAR_COLOR = '#d65a8c'

const fmtInt = (v: number) => Math.round(v).toLocaleString('ru-RU')

function fmtShort(v: number): string {
  const abs = Math.abs(v)
  if (abs >= 1e9) return (v / 1e9).toLocaleString('ru', { maximumFractionDigits: 2 }) + ' млрд'
  if (abs >= 1e6) return (v / 1e6).toLocaleString('ru', { maximumFractionDigits: 2 }) + ' млн'
  if (abs >= 1e4) return (v / 1e3).toLocaleString('ru', { maximumFractionDigits: 1 }) + ' тыс'
  return fmtInt(v)
}

function vars(style: Record<string, string>): CSSProperties {
  return style as CSSProperties
}

export default function Architectures() {
  const [family, setFamily] = useState<ArchFamily>('resnet')
  const [width, setWidth] = useState(16)
  const [step, setStep] = useState(1)
  const [byWidth, setByWidth] = useState<Partial<Record<number, Vision[]>>>({})
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (byWidth[width]) {
      setLoading(false)
      setError('')
      return
    }
    let active = true
    setLoading(true)
    setError('')
    api<Vision[]>('vision', { width })
      .then((list) => {
        if (!active) return
        setByWidth((prev) => ({ ...prev, [width]: list }))
        setLoading(false)
      })
      .catch((e: unknown) => {
        if (!active) return
        setLoading(false)
        setError(e instanceof Error ? e.message : 'Не удалось загрузить архитектуры.')
      })
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [width, attempt])

  const list = byWidth[width] ?? null
  const rows = list
    ? FAMILIES.map((f) => list.find((v) => v.family === f.id)).filter(
        (v): v is Vision => Boolean(v),
      )
    : []
  const current = rows.find((v) => v.family === family) ?? rows[0] ?? null
  const shownFamily = current?.family ?? family
  const meta = FAMILY[shownFamily]
  const layers = current?.layers ?? []
  const safeStep = Math.min(step, Math.max(0, layers.length - 1))
  const layer = layers[safeStep]

  const maxParams = rows.reduce((m, v) => Math.max(m, v.params), 0) || 1
  const maxMacs = rows.reduce((m, v) => Math.max(m, v.macs), 0) || 1
  const share =
    layer && current && current.macs > 0
      ? ((100 * layer.macs) / current.macs).toLocaleString('ru', { maximumFractionDigits: 1 }) + '%'
      : '0%'

  const stepColor = (i: number) =>
    i === 2 ? POOL_COLOR : i === 4 ? GAP_COLOR : i === 5 ? LINEAR_COLOR : meta.accent

  const pickFamily = (id: ArchFamily) => {
    setFamily(id)
    if (step !== 3) setStep(1)
  }

  const downloadCode = () => {
    if (!current?.code) return
    download(
      new Blob([current.code], { type: 'text/x-python;charset=utf-8' }),
      `L08-${current.family}-C${current.width}.py`,
    )
  }

  const legend = layer ? diagramLegend(shownFamily, safeStep) : []

  return (
    <div className="arch8" style={vars({ '--arch-accent': meta.accent, '--arch-soft': meta.soft })}>
      <div className="headline arch8-head">
        <div className="arch8-title">
          <h1>
            Архитектуры CNN <span className="badge">L08</span>
          </h1>
          <p className="arch8-lead">
            Сравните, как четыре сети обрабатывают одну цифру и сколько вычислений им нужно.
          </p>
        </div>
        <div className="arch8-links">
          <a className="secondary" href="#course/7/8">
            <BookOpen />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l08">
            <ListChecks />
            Упражнения
          </a>
          <a className="primary" href={`#lab/l08/training/${family}/${width}`}>
            <Brain />
            Обучить на MNIST
          </a>
        </div>
      </div>

      <section className="panel arch8-setup" aria-label="Выбор архитектуры и ширины каналов">
        <div className="arch8-setup-row">
          <div className="arch8-field arch8-fams-field">
            <span className="arch8-label">Семейство архитектур</span>
            <div className="arch8-fams" role="group" aria-label="Семейство архитектур">
              {FAMILIES.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  className={'arch8-fam' + (family === f.id ? ' on' : '')}
                  style={vars({ '--fam': f.accent, '--fam-soft': f.soft })}
                  aria-pressed={family === f.id}
                  onClick={() => pickFamily(f.id)}
                >
                  <span className="arch8-fam-top">
                    <i className="arch8-fam-dot" aria-hidden="true" />
                    <b>{f.title}</b>
                    {family === f.id && <Check size={15} className="arch8-fam-check" aria-hidden="true" />}
                  </span>
                  <small>{f.tagline}</small>
                </button>
              ))}
            </div>
          </div>
          <div className="arch8-field arch8-width">
            <span className="arch8-label">Число каналов C</span>
            <div className="arch8-seg" role="group" aria-label="Ширина каналов">
              {WIDTHS.map((w) => (
                <button
                  key={w}
                  type="button"
                  className={width === w ? 'on' : ''}
                  aria-pressed={width === w}
                  onClick={() => setWidth(w)}
                >
                  {w}
                </button>
              ))}
            </div>
            <small>Одинаково для обоих блоков</small>
          </div>
        </div>
        <p className="arch8-note">
          <Info size={15} aria-hidden="true" />
          <span>
            <b>Учебные адаптации для MNIST.</b> Во всех четырёх сетях одинаковые входная свёртка
            и классификатор. Выберите блок до или после пулинга, чтобы изучить его схему.
          </span>
        </p>
      </section>

      {!list && loading && (
        <div className="panel arch8-state" role="status">
          <LoaderCircle size={22} className="arch8-spin" aria-hidden="true" />
          <div>
            <b>Считаем параметры и MAC…</b>
            <small>Запрашиваем четыре архитектуры для C = {width}</small>
          </div>
        </div>
      )}

      {!list && !loading && error && (
        <div className="panel arch8-state arch8-state-error" role="alert">
          <div>
            <b>Не удалось загрузить архитектуры</b>
            <small>{error}</small>
          </div>
          <button type="button" className="secondary arch8-smallbtn" onClick={() => setAttempt((a) => a + 1)}>
            <RefreshCw size={15} aria-hidden="true" />
            Повторить
          </button>
        </div>
      )}

      {list && !current && (
        <div className="panel arch8-state arch8-state-error" role="alert">
          <div>
            <b>В ответе нет выбранной архитектуры</b>
            <small>Попробуйте обновить данные или выбрать другое семейство.</small>
          </div>
          <button type="button" className="secondary arch8-smallbtn" onClick={() => setAttempt((a) => a + 1)}>
            <RefreshCw size={15} aria-hidden="true" />
            Обновить
          </button>
        </div>
      )}

      {current && layer && (
        <>
          {/* Общая схема прохождения изображения */}
          <section className="panel arch8-pipe-panel">
            <div className="panel-head">
              <Workflow size={19} aria-hidden="true" />
              <h2>Путь изображения через сеть</h2>
              <div className="arch8-pipe-meta">
                <span className="arch8-in-chip">
                  <ImageIcon size={15} aria-hidden="true" />
                  вход 1×28×28
                </span>
                <span className="arch8-total">
                  вся сеть: <b>{fmtShort(current.params)}</b> параметров · <b>{fmtShort(current.macs)}</b> MAC
                </span>
              </div>
            </div>
            <div className="arch8-pipe-wrap">
              <div className="arch8-pipe" role="group" aria-label="Шаги прохождения изображения через сеть">
                {layers.map((item, i) => {
                  const color = stepColor(i)
                  const active = i === safeStep
                  return (
                    <button
                      key={i}
                      type="button"
                      className={'arch8-node' + (active ? ' on' : '')}
                      style={vars({ '--step-color': color })}
                      aria-pressed={active}
                      onClick={() => setStep(i)}
                    >
                      <span className="arch8-node-top">
                        <span className="arch8-node-num">{i + 1}</span>
                        <span className="arch8-node-tag">{STEP_TAGS[i] ?? 'шаг'}</span>
                      </span>
                      <TensorGlyph step={i} channels={width} color={color} />
                      <b className="arch8-node-name">{item.name}</b>
                      <span className="arch8-node-shape">{item.shape}</span>
                      <span className="arch8-node-params">
                        {item.params > 0 ? `${fmtShort(item.params)} парам.` : 'без параметров'}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          </section>

          {/* Разбор выбранного шага */}
          <section className="panel arch8-detail">
            <div className="arch8-detail-head">
              <div className="arch8-detail-title">
                <span className="arch8-step-badge" style={vars({ '--step-color': stepColor(safeStep) })}>
                  Шаг {safeStep + 1} из {layers.length}
                </span>
                <h2>{layer.name}</h2>
                <span className="arch8-shape" title="Форма выхода без batch">
                  {layer.shape}
                </span>
              </div>
              <div className="arch8-metrics">
                <div>
                  <small>Параметры</small>
                  <b title={fmtInt(layer.params)}>{fmtShort(layer.params)}</b>
                </div>
                <div>
                  <small>MAC</small>
                  <b title={fmtInt(layer.macs)}>{fmtShort(layer.macs)}</b>
                </div>
                <div className="arch8-share">
                  <small>Доля MAC сети</small>
                  <b>{share}</b>
                </div>
              </div>
            </div>

            <p className="arch8-desc">{layer.description}</p>

            <div className="arch8-canvas">
              <BlockDiagram
                family={current.family}
                shape={layer.shape}
                step={safeStep}
                channels={width}
                accent={meta.accent}
                soft={meta.soft}
              />
            </div>

            <div className="arch8-legend" aria-label="Обозначения на схеме">
              {legend.map((item) => (
                <span key={item.label}>
                  <i
                    className={
                      item.kind === 'skip'
                        ? 'arch8-lg-skip'
                        : item.kind === 'split'
                          ? 'arch8-lg-split'
                          : undefined
                    }
                    style={item.kind ? undefined : { background: item.color }}
                    aria-hidden="true"
                  />
                  {item.label}
                </span>
              ))}
            </div>

            <div className="arch8-detail-foot">
              <small>Нажмите на другой шаг в схеме выше, чтобы разобрать его устройство.</small>
              <div className="arch8-detail-nav">
                <button
                  type="button"
                  className="secondary arch8-smallbtn"
                  disabled={safeStep === 0}
                  onClick={() => setStep(Math.max(0, safeStep - 1))}
                >
                  <ChevronLeft size={15} aria-hidden="true" />
                  Предыдущий шаг
                </button>
                <button
                  type="button"
                  className="secondary arch8-smallbtn"
                  disabled={safeStep >= layers.length - 1}
                  onClick={() => setStep(Math.min(layers.length - 1, safeStep + 1))}
                >
                  Следующий шаг
                  <ChevronRight size={15} aria-hidden="true" />
                </button>
              </div>
            </div>
          </section>

          {/* Сравнение всех четырёх архитектур */}
          {rows.length > 0 && (
            <section className="panel arch8-compare">
              <div className="panel-head">
                <BarChart3 size={19} aria-hidden="true" />
                <h2>Сравнение четырёх архитектур</h2>
                <small className="arch8-cmp-note">C = {width} · одно изображение 28×28</small>
              </div>
              <div className="arch8-table-wrap">
                <table className="arch8-table">
                  <thead>
                    <tr>
                      <th>Архитектура</th>
                      <th>Параметры</th>
                      <th>MAC</th>
                      <th>
                        <span className="arch8-sr">Выбор</span>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => {
                      const m = FAMILY[row.family]
                      const active = row.family === shownFamily
                      const paramsShort = fmtShort(row.params)
                      const paramsExact = fmtInt(row.params)
                      const macsShort = fmtShort(row.macs)
                      const macsExact = fmtInt(row.macs)
                      return (
                        <tr
                          key={row.family}
                          className={active ? 'on' : ''}
                          style={vars({ '--fam': m.accent, '--fam-soft': m.soft })}
                          onClick={() => pickFamily(row.family)}
                        >
                          <td>
                            <div className="arch8-arch">
                              <i className="arch8-arch-dot" aria-hidden="true" />
                              <div>
                                <b>
                                  {m.title}
                                  {active && <span className="arch8-here">выбрана</span>}
                                </b>
                                <small>{m.tagline}</small>
                                <a
                                  href={`#course/7/${m.section}`}
                                  onClick={(e) => e.stopPropagation()}
                                >
                                  Лекция · раздел {m.section}
                                  <ArrowUpRight size={12} aria-hidden="true" />
                                </a>
                              </div>
                            </div>
                          </td>
                          <td>
                            <div className="arch8-num">
                              <b>{paramsShort}</b>
                              {paramsShort !== paramsExact && <small>{paramsExact}</small>}
                            </div>
                            <div className="arch8-bar" aria-hidden="true">
                              <i style={{ width: `${Math.max(4, Math.round((100 * row.params) / maxParams))}%` }} />
                            </div>
                          </td>
                          <td>
                            <div className="arch8-num">
                              <b>{macsShort}</b>
                              {macsShort !== macsExact && <small>{macsExact} MAC</small>}
                            </div>
                            <div className="arch8-bar" aria-hidden="true">
                              <i style={{ width: `${Math.max(4, Math.round((100 * row.macs) / maxMacs))}%` }} />
                            </div>
                          </td>
                          <td>
                            <button
                              type="button"
                              className={'arch8-pick' + (active ? ' on' : '')}
                              aria-pressed={active}
                              onClick={(e) => {
                                e.stopPropagation()
                                pickFamily(row.family)
                              }}
                            >
                              {active ? (
                                <>
                                  <Check size={14} aria-hidden="true" />
                                  Выбрана
                                </>
                              ) : (
                                'Выбрать'
                              )}
                            </button>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <p className="arch8-footnote">
                <a href="#course/glossary/mac">MAC</a> — число умножений с накоплением в слоях Conv и Linear на одно изображение 28×28;
                BatchNorm, ReLU и пулинг не учитываются. Полосы показывают долю от максимума при
                C = {width}.
              </p>
            </section>
          )}

          {/* Код Python */}
          <section className="panel arch8-code">
            <div className="panel-head arch8-code-head">
              <Code2 size={19} aria-hidden="true" />
              <h2>Код модели на Python</h2>
              <small>
                {meta.title} · C = {width}
              </small>
              <button
                type="button"
                className="secondary arch8-download"
                onClick={downloadCode}
                disabled={!current.code}
              >
                <Download size={15} aria-hidden="true" />
                Скачать .py
              </button>
            </div>
            <pre className="arch8-pre" tabIndex={0}>
              {current.code || '# Код пока недоступен'}
            </pre>
          </section>
        </>
      )}
    </div>
  )
}
