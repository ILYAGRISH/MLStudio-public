import { useEffect, useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import {
  ArrowRight,
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Dices,
  Download,
  GitBranch,
  Lightbulb,
  ListTree,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  StepBack,
  StepForward,
  Target,
  Workflow,
} from 'lucide-react'
import { download } from './api'
import {
  buildPython,
  buildTree,
  clamp,
  dist,
  EOS,
  fmt,
  fmtP,
  isBranch,
  isPrefixOf,
  keyOf,
  MAX_BEAM,
  MAX_TEMPERATURE,
  MAX_TOP_K,
  MIN_TEMPERATURE,
  MIN_TOP_P,
  num,
  phrase,
  prefixLabel,
  runBeam,
  runGreedy,
  runSample,
  SEED_LIMIT,
  TREE_CONTEXTS,
  type BeamHyp,
  type BeamRun,
  type BeamStep,
  type GreedyRun,
  type GreedyStep,
  type Option,
  type SampleRun,
  type SampleStep,
  type TreeNode,
} from './decodingMath'
import './decoding.css'

type View = 'greedy' | 'beam' | 'sample'

const VIEW_META: Record<View, { name: string; short: string; hint: string }> = {
  greedy: { name: 'Жадный поиск', short: 'Жадный', hint: 'argmax p(токен | префикс) на каждом шаге — без взгляда вперёд.' },
  beam: { name: 'Beam search', short: 'Beam', hint: 'Держим B лучших гипотез и сравниваем их по сумме логарифмов Σ ln p.' },
  sample: { name: 'Сэмплирование', short: 'Выборка', hint: 'Случайный выбор: температура, top-k, top-p и воспроизводимый seed.' },
}

const SAMPLE_PRESETS = [
  { id: 'sharp', name: 'Почти жадный', temperature: 0.2, topK: 4, topP: 1 },
  { id: 'balanced', name: 'Баланс', temperature: 0.8, topK: 3, topP: 0.9 },
  { id: 'wide', name: 'Широкий', temperature: 1.5, topK: 4, topP: 0.8 },
]

const DEFAULTS = {
  view: 'beam' as View,
  beamWidth: 3,
  temperature: 0.8,
  topK: 3,
  topP: 0.9,
  seed: 42,
  step: 1,
}

/* ---------- Мелкие компоненты ---------- */

function NumField({
  value,
  onChange,
  min,
  max,
  step = 1,
  label,
}: {
  value: number
  onChange: (v: number) => void
  min: number
  max: number
  step?: number
  label: string
}) {
  const [draft, setDraft] = useState<string | null>(null)
  return (
    <input
      className="dec10-num-input"
      type="text"
      inputMode="numeric"
      autoComplete="off"
      spellCheck={false}
      aria-label={label}
      title={label}
      value={draft ?? String(value)}
      onFocus={() => setDraft(String(value))}
      onChange={(e) => {
        const raw = e.target.value.replace(/[^\d]/g, '')
        setDraft(raw)
        const t = raw.trim()
        if (!t) return
        const parsed = Number(t)
        if (Number.isFinite(parsed)) onChange(clamp(parsed, min, max))
      }}
      onBlur={() => setDraft(null)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault()
          const next = clamp(value + (e.key === 'ArrowUp' ? step : -step), min, max)
          onChange(next)
          setDraft(String(next))
        } else if (e.key === 'Enter') {
          ;(e.target as HTMLInputElement).blur()
        }
      }}
    />
  )
}

function Tok({ token, tone }: { token: string; tone?: string }) {
  if (token === EOS) {
    return <span className={`dec10-tokchip dec10-tokchip-eos${tone ? ` ${tone}` : ''}`}>EOS</span>
  }
  return <span className={`dec10-tokchip${tone ? ` ${tone}` : ''}`}>{token}</span>
}

function PrefixChips({ tokens, tone }: { tokens: string[]; tone?: 'g' | 'b' | 's' }) {
  const tc = tone ? `dec10-tc-${tone}` : undefined
  if (!tokens.length) {
    return <span className={`dec10-tokchip dec10-tokchip-bos${tc ? ` ${tc}` : ''}`}>⟨BOS⟩</span>
  }
  return (
    <span className="dec10-prefix">
      {tokens.map((t, i) => (
        <Tok key={i} token={t} tone={tc} />
      ))}
    </span>
  )
}

function HypRow({ rank, h }: { rank: number; h: BeamHyp }) {
  return (
    <div className={`dec10-hyp${h.finished ? ' dec10-hyp-done' : ''}`}>
      <span className="dec10-rank">{rank}</span>
      <span className="dec10-hyp-prefix">
        <PrefixChips tokens={h.tokens} tone="b" />
      </span>
      <span className="dec10-score">Σ {fmt(h.logp)}</span>
      {h.finished && <span className="dec10-tag dec10-tag-eos">готово</span>}
    </div>
  )
}

/* ---------- Визуализация шага ---------- */

function GreedyBars({ st }: { st: GreedyStep }) {
  const max = Math.max(...st.options.map((o) => o.prob))
  return (
    <div className="dec10-opts">
      {st.options.map((o, i) => {
        const on = i === st.chosenIndex
        return (
          <div key={o.token} className={`dec10-opt dec10-tone-g${on ? ' dec10-opt-on' : ''}${o.token === EOS ? ' dec10-opt-eos' : ''}`}>
            <div className="dec10-opt-head">
              <span className="dec10-opt-token">{o.token === EOS ? 'EOS · конец фразы' : o.token}</span>
              <span className="dec10-opt-num">
                p = <b>{fmt(o.prob)}</b> · ln p = {fmt(o.logp)}
              </span>
            </div>
            <div className="dec10-bar">
              <i className="dec10-bar-fill" style={{ width: `${(o.prob / max) * 100}%` }} />
            </div>
            {on && (
              <div className="dec10-opt-tags">
                <span className="dec10-tag dec10-tag-win">✓ выбран argmax</span>
                <span className="dec10-tag dec10-tag-plain">Σ ln p = {fmt(st.total)}</span>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

function BeamStage({ st, width }: { st: BeamStep; width: number }) {
  const dropped = st.rows.filter((r) => !r.kept).length
  return (
    <div className="dec10-beamflow">
      <div className="dec10-beamcol">
        <div className="dec10-beamcol-title">
          Луч до шага <span>{st.beamIn.length} гип.</span>
        </div>
        {st.beamIn.map((h, i) => (
          <HypRow key={i} rank={i + 1} h={h} />
        ))}
      </div>
      <ArrowRight className="dec10-beam-arrow" size={18} aria-hidden="true" />
      <div className="dec10-beamcol">
        <div className="dec10-beamcol-title">
          Луч после шага <span>B = {width}</span>
        </div>
        {st.kept.map((h, i) => (
          <HypRow key={i} rank={i + 1} h={h} />
        ))}
        <div className="dec10-dropcount">
          Отброшено кандидатов: <b>{dropped}</b>
        </div>
      </div>
    </div>
  )
}

function SampleStage({ st, seed }: { st: SampleStep; seed: number }) {
  const maxFinal = Math.max(...st.options.map((o) => o.final), 0.0001)
  return (
    <>
      <div className="dec10-opts">
        {st.options.map((o) => {
          const on = o.token === st.chosen.token
          let status: ReactNode = null
          if (on) status = <span className="dec10-tag dec10-tag-win">✓ выбран</span>
          else if (!o.passK) status = <span className="dec10-tag dec10-tag-drop">✗ top-k</span>
          else if (!o.passP) status = <span className="dec10-tag dec10-tag-drop">✗ top-p</span>
          else status = <span className="dec10-tag dec10-tag-off">альтернатива</span>
          return (
            <div
              key={o.token}
              className={`dec10-opt dec10-tone-s${on ? ' dec10-opt-on' : ''}${!o.passP ? ' dec10-opt-cut' : ''}${o.token === EOS ? ' dec10-opt-eos' : ''}`}
            >
              <div className="dec10-opt-head">
                <span className="dec10-opt-token">{o.token === EOS ? 'EOS · конец фразы' : o.token}</span>
                <span className="dec10-opt-num">
                  p = <b>{fmt(o.prob)}</b> → итог <b>{o.passP ? fmt(o.final) : '0.000'}</b>
                </span>
              </div>
              <div className="dec10-bar">
                <i className="dec10-bar-fill" style={{ width: `${(o.final / maxFinal) * 100}%` }} />
              </div>
              <div className="dec10-opt-tags">
                <span className={`dec10-tag ${o.passK ? 'dec10-tag-on' : 'dec10-tag-off'}`}>{o.passK ? '✓ top-k' : '✗ top-k'}</span>
                {o.passK && (
                  <span className={`dec10-tag ${o.passP ? 'dec10-tag-on' : 'dec10-tag-off'}`}>{o.passP ? '✓ top-p' : '✗ top-p'}</span>
                )}
                {status}
              </div>
            </div>
          )
        })}
      </div>
      <div className="dec10-draw">
        <div className="dec10-draw-u">
          <Dices size={15} aria-hidden="true" />
          {st.u === null ? (
            <span>
              Бросок не нужен: после фильтров остался один вариант — <b>{st.chosen.token}</b>.
            </span>
          ) : (
            <span>
              u = <b>{st.u.toFixed(6)}</b> из mulberry32(seed = {seed}) → выбран <b>{st.chosen.token === EOS ? 'EOS' : st.chosen.token}</b>
            </span>
          )}
        </div>
        <div className="dec10-kept">
          <span>Осталось после top-k и top-p:</span>
          {st.kept.map((t) => (
            <Tok key={t} token={t} tone="dec10-tc-s" />
          ))}
        </div>
      </div>
    </>
  )
}

/* ---------- Таблицы кандидатов ---------- */

function GreedyTable({ st }: { st: GreedyStep }) {
  return (
    <div className="dec10-tablewrap" tabIndex={0}>
      <table className="dec10-table">
        <thead>
          <tr>
            <th>Токен</th>
            <th className="dec10-num">p(токен | префикс)</th>
            <th className="dec10-num">ln p</th>
            <th className="dec10-num">Σ ln p, если выбрать</th>
            <th>Статус</th>
          </tr>
        </thead>
        <tbody>
          {st.options.map((o, i) => {
            const on = i === st.chosenIndex
            return (
              <tr key={o.token} className={on ? 'dec10-row-win dec10-row-g' : 'dec10-row-alt'}>
                <td>
                  <b>{o.token}</b>
                  {o.token === EOS && <small className="dec10-cellnote"> конец</small>}
                </td>
                <td className="dec10-num">{fmt(o.prob)}</td>
                <td className="dec10-num">{fmt(o.logp)}</td>
                <td className="dec10-num">{fmt(st.total - st.logp + o.logp)}</td>
                <td>{on ? <span className="dec10-tag dec10-tag-win">выбран · argmax</span> : <span className="dec10-tag dec10-tag-off">альтернатива</span>}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function BeamTable({ st, width }: { st: BeamStep; width: number }) {
  const expanded = st.beamIn.filter((h) => !h.finished).length
  const carried = st.rows.filter((r) => r.carried).length
  const generated = st.rows.length - carried
  const dropped = st.rows.filter((r) => !r.kept).length
  return (
    <>
      <div className="dec10-tablesum">
        <span>
          Луч до шага: <b>{st.beamIn.length}</b>
        </span>
        <span>
          Раскрыто гипотез: <b>{expanded}</b>
        </span>
        <span>
          Кандидатов: <b>{generated}</b>
          {carried > 0 && (
            <>
              {' '}
              + готовых: <b>{carried}</b>
            </>
          )}
        </span>
        <span>
          Прошло в луч (B = {width}): <b>{st.kept.length}</b>
        </span>
        <span>
          Отброшено: <b>{dropped}</b>
        </span>
      </div>
      <div className="dec10-tablewrap" tabIndex={0}>
        <table className="dec10-table dec10-table-beam">
          <thead>
            <tr>
              <th className="dec10-num">№</th>
              <th className="dec10-num">Из луча</th>
              <th>Префикс до шага</th>
              <th>Токен</th>
              <th className="dec10-num">p</th>
              <th className="dec10-num">ln p</th>
              <th className="dec10-num">Σ ln p</th>
              <th>Статус</th>
            </tr>
          </thead>
          <tbody>
            {st.rows.map((row, i) => (
              <tr key={i} className={row.kept ? 'dec10-row-win dec10-row-b' : 'dec10-row-drop'}>
                <td className="dec10-num">{i + 1}</td>
                <td className="dec10-num">№{row.parentRank}</td>
                <td>
                  <PrefixChips tokens={row.parent} />
                </td>
                <td>
                  {row.carried ? (
                    <span className="dec10-carried">— готово</span>
                  ) : (
                    <b className={row.token === EOS ? 'dec10-eos-word' : ''}>{row.token}</b>
                  )}
                </td>
                <td className="dec10-num">{row.carried ? '—' : fmt(row.prob as number)}</td>
                <td className="dec10-num">{row.carried ? '—' : fmt(row.logp as number)}</td>
                <td className="dec10-num">
                  <b>{fmt(row.total)}</b>
                </td>
                <td>
                  {row.kept ? (
                    <span className="dec10-tag dec10-tag-win">в луче · ранг {row.rank}</span>
                  ) : (
                    <span className="dec10-tag dec10-tag-drop">отброшен</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function SampleTable({ st }: { st: SampleStep }) {
  return (
    <div className="dec10-tablewrap" tabIndex={0}>
      <table className="dec10-table dec10-table-sample">
        <thead>
          <tr>
            <th>Токен</th>
            <th className="dec10-num">p</th>
            <th className="dec10-num">q(T)</th>
            <th className="dec10-num">После top-k</th>
            <th className="dec10-num">После top-p</th>
            <th className="dec10-num">Cum</th>
            <th>Статус</th>
          </tr>
        </thead>
        <tbody>
          {st.options.map((o, i) => {
            const on = i === st.chosenIndex
            let status: ReactNode
            if (on) status = <span className="dec10-tag dec10-tag-win">выбран</span>
            else if (!o.passK) status = <span className="dec10-tag dec10-tag-drop">не прошёл top-k</span>
            else if (!o.passP) status = <span className="dec10-tag dec10-tag-drop">не прошёл top-p</span>
            else status = <span className="dec10-tag dec10-tag-off">альтернатива</span>
            return (
              <tr key={o.token} className={on ? 'dec10-row-win dec10-row-s' : !o.passP ? 'dec10-row-drop' : 'dec10-row-alt'}>
                <td>
                  <b>{o.token}</b>
                </td>
                <td className="dec10-num">{fmt(o.prob)}</td>
                <td className="dec10-num">{fmt(o.tempered)}</td>
                <td className="dec10-num">{o.passK ? fmt(o.afterK) : '—'}</td>
                <td className="dec10-num">{o.passP ? fmt(o.final) : '—'}</td>
                <td className="dec10-num">{o.passP ? fmt(o.cumulative) : '—'}</td>
                <td>{status}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/* ---------- Обозреватель дерева ---------- */

function TreeBranch({
  node,
  paths,
  inspect,
  onInspect,
}: {
  node: TreeNode
  paths: { g: string[]; b: string[]; s: string[] }
  inspect: string | null
  onInspect: (key: string) => void
}) {
  const key = keyOf(node.prefix)
  const onG = isPrefixOf(node.prefix, paths.g)
  const onB = isPrefixOf(node.prefix, paths.b)
  const onS = isPrefixOf(node.prefix, paths.s)
  const isRoot = node.token === '⟨BOS⟩'
  const cls = [
    'dec10-trow',
    onG ? 'dec10-tr-g' : '',
    onB ? 'dec10-tr-b' : '',
    onS ? 'dec10-tr-s' : '',
    inspect === key ? 'dec10-tr-cur' : '',
    isRoot ? 'dec10-tr-root' : '',
  ]
    .filter(Boolean)
    .join(' ')
  return (
    <div className="dec10-tnode">
      <div className={cls}>
        <button
          type="button"
          className="dec10-trow-btn"
          onClick={() => onInspect(key)}
          title="Показать распределение p(· | этот префикс)"
        >
          <span className="dec10-tdot" aria-hidden="true" />
          <span className={`dec10-ttoken${node.token === EOS ? ' dec10-ttoken-eos' : ''}`}>{node.token}</span>
          <span className="dec10-tprob">
            p = {fmt(node.prob)}
            {node.prob < 1 && <> · ln p = {fmt(Math.log(node.prob))}</>}
          </span>
          {node.token === EOS && <span className="dec10-tmini">конец</span>}
        </button>
      </div>
      {node.children.length > 0 && (
        <div className="dec10-tchildren">
          {node.children.map((child) => (
            <TreeBranch key={child.token} node={child} paths={paths} inspect={inspect} onInspect={onInspect} />
          ))}
        </div>
      )}
    </div>
  )
}

function countNodes(node: TreeNode): number {
  let total = 1
  for (const child of node.children) total += countNodes(child)
  return total
}

/* ---------- Пояснения ---------- */

function cheatFor(view: View) {
  return {
    greedy: {
      name: 'Жадный поиск',
      text: 'На каждом шаге берётся один токен с максимальным p(токен | префикс). Быстро и дёшево, но одна жадная ошибка в начале не исправляется: оценка всей фразы Σ ln p может оказаться ниже.',
    },
    beam: {
      name: 'Beam search',
      text: 'Вместо одной гипотезы держим B. Каждая активная гипотеза раскрывается всеми продолжениями, кандидаты сортируются по Σ ln p = сумме логарифмов вероятностей, в луч проходят B лучших. Гипотеза с EOS готова: она остаётся в луче, но не раскрывается.',
    },
    sample: {
      name: 'Сэмплирование',
      text: 'Токен не выбирается жадно, а разыгрывается из распределения. Температура T < 1 делает распределение острее, T > 1 — площе; top-k оставляет k самых вероятных, top-p (nucleus) — минимальное ядро с массой ≥ p; seed воспроизводит броски u.',
    },
  } as const
}

/* ---------- Страница ---------- */

export default function Decoding() {
  const [view, setView] = useState<View>(DEFAULTS.view)
  const [beamWidth, setBeamWidth] = useState(DEFAULTS.beamWidth)
  const [temperature, setTemperature] = useState(DEFAULTS.temperature)
  const [topK, setTopK] = useState(DEFAULTS.topK)
  const [topP, setTopP] = useState(DEFAULTS.topP)
  const [seed, setSeed] = useState(DEFAULTS.seed)
  const [step, setStep] = useState(DEFAULTS.step)
  const [playing, setPlaying] = useState(false)
  const [inspect, setInspect] = useState<string | null>(null)

  const greedy: GreedyRun = useMemo(() => runGreedy(), [])
  const beam: BeamRun = useMemo(() => runBeam(beamWidth), [beamWidth])
  const sample: SampleRun = useMemo(
    () => runSample({ temperature, topK, topP, seed }),
    [temperature, topK, topP, seed],
  )
  const tree = useMemo(() => buildTree(), [])
  const treeNodes = useMemo(() => countNodes(tree), [tree])

  const stepCount = view === 'greedy' ? greedy.steps.length : view === 'beam' ? beam.steps.length : sample.steps.length
  const safeStep = clamp(step, 0, stepCount - 1)
  const gStep: GreedyStep | null = view === 'greedy' ? greedy.steps[safeStep] : null
  const bStep: BeamStep | null = view === 'beam' ? beam.steps[safeStep] : null
  const sStep: SampleStep | null = view === 'sample' ? sample.steps[safeStep] : null

  const pyCode = useMemo(
    () =>
      buildPython({
        view,
        beamWidth,
        temperature,
        topK,
        topP,
        seed,
        step: safeStep + 1,
      }),
    [view, beamWidth, temperature, topK, topP, seed, safeStep],
  )

  useEffect(() => {
    if (!playing) return
    if (safeStep >= stepCount - 1) {
      setPlaying(false)
      return
    }
    const id = window.setTimeout(() => {
      setStep(Math.min(stepCount - 1, safeStep + 1))
    }, 900)
    return () => window.clearTimeout(id)
  }, [playing, safeStep, stepCount])

  const stop = () => setPlaying(false)
  const countFor = (v: View) => (v === 'greedy' ? greedy.steps.length : v === 'beam' ? beam.steps.length : sample.steps.length)
  const pickView = (v: View) => {
    stop()
    setView(v)
    setStep((s) => clamp(s, 0, countFor(v) - 1))
  }
  const changeBeam = (b: number) => {
    stop()
    setBeamWidth(clamp(Math.round(b), 1, MAX_BEAM))
  }
  const changeTemp = (v: number) => {
    stop()
    setTemperature(clamp(Math.round(v * 100) / 100, MIN_TEMPERATURE, MAX_TEMPERATURE))
  }
  const changeTopK = (v: number) => {
    stop()
    setTopK(clamp(Math.round(v), 1, MAX_TOP_K))
  }
  const changeTopP = (v: number) => {
    stop()
    setTopP(clamp(Math.round(v * 100) / 100, MIN_TOP_P, 1))
  }
  const changeSeed = (v: number) => {
    stop()
    setSeed(clamp(Math.round(v), 0, SEED_LIMIT))
  }
  const applyPreset = (p: (typeof SAMPLE_PRESETS)[number]) => {
    stop()
    setView('sample')
    setTemperature(p.temperature)
    setTopK(p.topK)
    setTopP(p.topP)
  }
  const resetAll = () => {
    stop()
    setView(DEFAULTS.view)
    setBeamWidth(DEFAULTS.beamWidth)
    setTemperature(DEFAULTS.temperature)
    setTopK(DEFAULTS.topK)
    setTopP(DEFAULTS.topP)
    setSeed(DEFAULTS.seed)
    setStep(DEFAULTS.step)
    setInspect(null)
  }
  const pickStep = (i: number) => {
    stop()
    setStep(clamp(i, 0, stepCount - 1))
  }
  const stepBy = (delta: number) => {
    stop()
    setStep(clamp(safeStep + delta, 0, stepCount - 1))
  }
  const togglePlay = () => {
    if (playing) {
      stop()
      return
    }
    if (safeStep >= stepCount - 1) setStep(0)
    setPlaying(true)
  }
  const replay = () => {
    setStep(0)
    setPlaying(true)
  }
  const toggleInspect = (key: string) => setInspect((cur) => (cur === key ? null : key))

  /* --- Главный итог --- */
  const delta = beam.total - greedy.total
  const ratio = Math.exp(delta)
  const beamDiffers = phrase(beam.tokens) !== phrase(greedy.tokens)
  const insightText = sStep
    ? `На этом шаге выбран токен «${sStep.chosen.token}». Температура меняет вероятности, а top-k и top-p ограничивают набор вариантов. Измените seed, чтобы повторить выборку с другими случайными числами.`
    : beamDiffers
      ? `Жадный поиск выбирает самое вероятное слово на каждом шаге. При ширине луча B = ${beamWidth} поиск сохраняет несколько продолжений и находит фразу «${phrase(beam.tokens)}». Вероятность всей фразы в ${fmt(ratio, 2)} раза выше, чем у жадного варианта.`
      : `При B = ${beamWidth} результат совпадает с жадным поиском: «${phrase(beam.tokens)}» (Σ ln p = ${fmt(beam.total)}). Попробуйте B = 3: на втором шаге «Рыжий кот» обгоняет «Старый пёс».`

  /* --- Подписи шагов --- */
  const stepChips =
    view === 'greedy'
      ? greedy.steps.map((s, i) => ({
          label: s.chosen.token,
          score: s.total,
          title: `Шаг ${i + 1}: ${prefixLabel(s.prefix)} → ${s.chosen.token}`,
        }))
      : view === 'beam'
        ? beam.steps.map((s, i) => ({
            label: phrase(s.kept[0].tokens),
            score: s.kept[0].logp,
            title: `Шаг ${i + 1}: лучший результат в луче — ${phrase(s.kept[0].tokens)}`,
          }))
        : sample.steps.map((s, i) => ({
            label: s.chosen.token,
            score: s.total,
            title: `Шаг ${i + 1}: ${prefixLabel(s.prefix)} → ${s.chosen.token}`,
          }))

  /* --- Пояснение к шагу --- */
  let story = ''
  if (gStep) {
    const alt = gStep.options.find((_, i) => i !== gStep.chosenIndex)
    story = `argmax по p(токен | префикс) выбирает «${gStep.chosen.token}» (p = ${fmt(gStep.chosen.prob)}). ${
      alt ? `Следующий по вероятности вариант — «${alt.token}» (${fmt(alt.prob)}), но жадный его не рассматривает. ` : ''
    }Жадный не заглядывает вперёд: его итог Σ ln p = ${fmt(gStep.total)}.`
  } else if (bStep) {
    const top = bStep.rows[0]
    const dropped = bStep.rows.filter((r) => !r.kept).length
    story = top.carried
      ? `Лучший кандидат шага — уже готовая гипотеза «${phrase(top.parent)}» с Σ ln p = ${fmt(top.total)}: EOS не добавляет к оценке ничего, гипотеза просто остаётся в луче. Отброшено кандидатов: ${dropped}.`
      : `Лучший кандидат шага: «${prefixLabel(top.parent)}» + «${top.token}» → Σ ln p = ${
          top.parent.length ? `${fmt(top.parentLogp)} + (${fmt(top.logp as number)})` : `ln p(${top.token} | ⟨BOS⟩)`
        } = ${fmt(top.total)}. В луч прошли ${bStep.kept.length} из ${bStep.rows.length} кандидатов, отброшено ${dropped}.`
  } else if (sStep) {
    story = `Температура T = ${num(temperature, 2)} пересчитывает вероятности, top-k = ${topK} и top-p = ${num(topP, 2)} отсекают хвост, затем жребий u выбирает «${sStep.chosen.token}». При seed = ${seed} и тех же настройках выборка повторится в точности.`
  }

  /* --- Контекст для инспектора дерева --- */
  const stepCtx: string[] = gStep
    ? gStep.prefix
    : bStep
      ? (bStep.beamIn.find((h) => !h.finished)?.tokens ?? bStep.beamIn[0]?.tokens ?? [])
      : sStep
        ? sStep.prefix
        : []
  const inspectTokens = inspect === null ? stepCtx : inspect === '' ? [] : inspect.split(' ')
  const inspectEnded = inspectTokens.length > 0 && inspectTokens[inspectTokens.length - 1] === EOS
  const inspectBranch = !inspectEnded && isBranch(inspectTokens)
  const inspectOpts: Option[] = inspectEnded
    ? []
    : dist(inspectTokens).map(([token, prob]) => ({ token, prob, logp: Math.log(prob) }))
  const inspectMax = Math.max(...inspectOpts.map((o) => o.prob), 0.0001)

  /* --- Подстановка чисел в формулы --- */
  let formulaMain: ReactNode = null
  let formulaSub: ReactNode = null
  if (gStep) {
    const top = gStep.chosen
    formulaMain = (
      <>
        <div className="dec10-frow">
          w<sub>t</sub> = argmax<sub>w ∈ V</sub> p(w | w<sub>&lt;t</sub>)
        </div>
        <div className="dec10-frow">
          score(w<sub>1..t</sub>) = Σ<sub>j=1..t</sub> ln p(w<sub>j</sub> | w<sub>&lt;j</sub>)
        </div>
      </>
    )
    formulaSub = (
      <>
        <div className="dec10-fsub">
          <span>Контекст</span>
          <code>{prefixLabel(gStep.prefix)}</code>
        </div>
        <div className="dec10-fsub">
          <span>argmax</span>
          <code>
            {'{'}
            {gStep.options.map((o) => `${o.token}: ${fmt(o.prob)}`).join('; ')}
            {'}'} → {top.token}
          </code>
        </div>
        <div className="dec10-fsub">
          <span>Оценка</span>
          <code>
            ln {fmt(top.prob)} = {fmt(top.logp)}; Σ ln p = {fmt(gStep.total)}
          </code>
        </div>
      </>
    )
  } else if (bStep) {
    const top = bStep.rows[0]
    formulaMain = (
      <>
        <div className="dec10-frow">
          score(w<sub>1..t</sub>) = Σ<sub>j=1..t</sub> ln p(w<sub>j</sub> | w<sub>&lt;j</sub>)
        </div>
        <div className="dec10-frow">
          B<sub>t</sub> = Top<sub>B</sub> {'{'} (w<sub>&lt;t</sub>·w, score(w<sub>&lt;t</sub>) + ln p(w | w<sub>&lt;t</sub>)) {'}'}
        </div>
        <div className="dec10-frow dec10-frow-note">EOS не раскрывается, но остаётся в луче со своей оценкой.</div>
      </>
    )
    formulaSub = top.carried ? (
      <>
        <div className="dec10-fsub">
          <span>Лучший шаг</span>
          <code>
            «{phrase(top.parent)}» уже готова: Σ ln p = {fmt(top.total)} (EOS добавляет ln 1 = 0)
          </code>
        </div>
        <div className="dec10-fsub">
          <span>Луч</span>
          <code>
            B = {beamWidth}: {bStep.kept.map((h) => `«${phrase(h.tokens)}» ${fmt(h.logp)}`).join('; ')}
          </code>
        </div>
      </>
    ) : (
      <>
        <div className="dec10-fsub">
          <span>Кандидат</span>
          <code>
            {prefixLabel(top.parent)} + {top.token}
          </code>
        </div>
        <div className="dec10-fsub">
          <span>Подстановка</span>
          <code>
            {top.parent.length
              ? `score = (${fmt(top.parentLogp)}) + (${fmt(top.logp as number)}) = ${fmt(top.total)}`
              : `score = ln p(${top.token} | ⟨BOS⟩) = ${fmt(top.total)}`}
          </code>
        </div>
        <div className="dec10-fsub">
          <span>Отбор</span>
          <code>
            в луч B = {beamWidth} прошли: {bStep.kept.map((h) => `«${phrase(h.tokens)}»`).join(', ')}
          </code>
        </div>
      </>
    )
  } else if (sStep) {
    const tK = sStep.options.slice(0, sStep.topK).map((o) => o.token)
    formulaMain = (
      <>
        <div className="dec10-frow">
          q<sub>i</sub> = p<sub>i</sub>
          <sup>1/T</sup> / Σ<sub>j</sub> p<sub>j</sub>
          <sup>1/T</sup>
        </div>
        <div className="dec10-frow">
          top-k: оставить k вариантов с наибольшим q<sub>i</sub>; top-p: m = min {'{'} m : Σ<sub>i=1..m</sub> r<sub>i</sub> ≥ p {'}'}, r<sub>i</sub> = q<sub>i</sub> / Σ<sub>j∈K</sub> q<sub>j</sub>
        </div>
        <div className="dec10-frow">
          w<sub>t</sub> = min {'{'} i : Σ<sub>j≤i</sub> q′<sub>j</sub> &gt; u {'}'}, u ~ U[0, 1) из mulberry32(seed)
        </div>
      </>
    )
    formulaSub = (
      <>
        <div className="dec10-fsub">
          <span>Контекст</span>
          <code>{prefixLabel(sStep.prefix)}</code>
        </div>
        <div className="dec10-fsub">
          <span>top-k = {topK}</span>
          <code>оставлены: {tK.join(', ')}</code>
        </div>
        <div className="dec10-fsub">
          <span>top-p = {num(topP, 2)}</span>
          <code>ядро: {sStep.kept.join(', ')}</code>
        </div>
        <div className="dec10-fsub">
          <span>Жребий</span>
          <code>
            {sStep.u === null ? `один вариант → ${sStep.chosen.token} без броска` : `u = ${sStep.u.toFixed(6)} → ${sStep.chosen.token}`}
          </code>
        </div>
      </>
    )
  }

  const cheat = cheatFor(view)
  const cheatOrder: View[] = ['greedy', 'beam', 'sample']

  return (
    <div className="dec10">
      <div className="dec10-head">
        <div>
          <h1>
            Стратегии генерации текста <span className="badge">L10 · Трансформеры</span>
          </h1>
          <p className="dec10-lead">
            Почему самое вероятное слово не всегда ведёт к самой вероятной фразе? Сравните жадный поиск,
            лучевой поиск (beam search) и случайную выборку на одном дереве. Вероятности заданы вручную.
          </p>
        </div>
        <div className="dec10-links">
          <a className="secondary" href="#lab/l10">
            <Workflow size={16} aria-hidden="true" />
            L10
          </a>
          <a className="secondary" href="#lab/l10/news">
            <Sparkles size={16} aria-hidden="true" />
            Новости L10
          </a>
          <a className="secondary" href="#lab/l09/text">
            <Workflow size={16} aria-hidden="true" />
            L09 · Генерация текста
          </a>
          <a className="secondary" href="#course/9/4">
            <BookOpen size={16} aria-hidden="true" />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l10">
            <CircleCheck size={16} aria-hidden="true" />
            Упражнения
          </a>
        </div>
      </div>

      {/* Мгновенный результат */}
      <section className="dec10-insight" aria-label="Сравнение результатов">
        <div className="dec10-insight-lead">
          <span className="dec10-kicker">
            <Sparkles size={14} aria-hidden="true" />
            Учебное дерево · {VIEW_META[view].name} · шаг {safeStep + 1} из {stepCount}
          </span>
          <p>{insightText}</p>
        </div>
        <div className="dec10-ins-cards">
          <button
            type="button"
            className="dec10-ins-card dec10-ins-greedy"
            aria-pressed={view === 'greedy'}
            onClick={() => pickView('greedy')}
            title="Показать жадный поиск"
          >
            <span className="dec10-ins-name">Жадный · argmax</span>
            <b className="dec10-ins-phrase">{phrase(greedy.tokens)}</b>
            <small>
              Σ ln p = {fmt(greedy.total)} · P = {fmtP(greedy.prob)} · {greedy.steps.length} шагов
            </small>
          </button>
          <button
            type="button"
            className="dec10-ins-card dec10-ins-beam"
            aria-pressed={view === 'beam'}
            onClick={() => pickView('beam')}
            title="Показать beam search"
          >
            <span className="dec10-ins-name">Beam · B = {beamWidth}</span>
            <b className="dec10-ins-phrase">{phrase(beam.tokens)}</b>
            <small>
              Σ ln p = {fmt(beam.total)} · P = {fmtP(beam.prob)} · {beam.steps.length} шагов
            </small>
          </button>
          <button
            type="button"
            className="dec10-ins-card dec10-ins-sample"
            aria-pressed={view === 'sample'}
            onClick={() => pickView('sample')}
            title="Показать сэмплирование"
          >
            <span className="dec10-ins-name">
              Выборка · T = {num(temperature, 2)}, k = {topK}, p = {num(topP, 2)}
            </span>
            <b className="dec10-ins-phrase">{phrase(sample.tokens)}</b>
            <small>
              Σ ln p = {fmt(sample.total)} · P = {fmtP(sample.prob)} · seed = {seed}
            </small>
          </button>
        </div>
      </section>

      <div className="dec10-grid">
        {/* Настройки */}
        <section className="panel dec10-card dec10-side" aria-label="Настройки декодирования">
          <div className="panel-head">
            <SlidersHorizontal size={19} aria-hidden="true" />
            <h2>Настройки</h2>
            <button
              type="button"
              className="icon"
              title="Сбросить настройки и шаг"
              aria-label="Сбросить настройки и шаг"
              onClick={resetAll}
            >
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="dec10-sidebody">
            <section className="dec10-field">
              <span className="dec10-label">Метод декодирования</span>
              <div className="dec10-seg" role="group" aria-label="Метод декодирования">
                {cheatOrder.map((v) => (
                  <button
                    key={v}
                    type="button"
                    className={`dec10-seg-${v}`}
                    aria-pressed={view === v}
                    onClick={() => pickView(v)}
                  >
                    {VIEW_META[v].short}
                  </button>
                ))}
              </div>
              <small className="dec10-note">{VIEW_META[view].hint}</small>
            </section>

            <section className={`dec10-field dec10-field-beam${view === 'beam' ? ' dec10-field-on' : ''}`}>
              <div className="dec10-field-head">
                <span className="dec10-label">Beam search · ширина B</span>
                <span className="dec10-len">B = {beamWidth}</span>
              </div>
              <div className="dec10-beam-btns" role="group" aria-label="Ширина луча B">
                {[1, 2, 3, 4, 5].map((b) => (
                  <button key={b} type="button" aria-pressed={beamWidth === b} onClick={() => changeBeam(b)}>
                    {b}
                  </button>
                ))}
              </div>
              <small className="dec10-note">
                {beamWidth === 1
                  ? 'B = 1 — это в точности жадный поиск: в луче остаётся один лучший кандидат.'
                  : `На каждом шаге раскрываются все активные гипотезы, в луч проходят ${beamWidth} лучших по Σ ln p. Готовые гипотезы с EOS занимают место в луче и не раскрываются.`}
              </small>
            </section>

            <section className={`dec10-field dec10-field-sample${view === 'sample' ? ' dec10-field-on' : ''}`}>
              <div className="dec10-field-head">
                <span className="dec10-label">Выборка</span>
                <span className="dec10-len">seed = {seed}</span>
              </div>
              <div className="dec10-range-row">
                <span className="dec10-range-label">Температура T</span>
                <input
                  className="dec10-range"
                  type="range"
                  min={MIN_TEMPERATURE}
                  max={MAX_TEMPERATURE}
                  step={0.05}
                  value={temperature}
                  aria-label="Температура T"
                  style={{ '--p': `${((temperature - MIN_TEMPERATURE) / (MAX_TEMPERATURE - MIN_TEMPERATURE)) * 100}%` } as CSSProperties}
                  onChange={(e) => changeTemp(Number(e.target.value))}
                />
                <b className="dec10-range-val">{num(temperature, 2)}</b>
              </div>
              <div className="dec10-range-hint">
                <span>0.1 · почти жадный</span>
                <span>2.0 · разнообразно</span>
              </div>

              <div className="dec10-range-row">
                <span className="dec10-range-label">top-k</span>
                <input
                  className="dec10-range"
                  type="range"
                  min={1}
                  max={MAX_TOP_K}
                  step={1}
                  value={topK}
                  aria-label="top-k"
                  style={{ '--p': `${((topK - 1) / (MAX_TOP_K - 1)) * 100}%` } as CSSProperties}
                  onChange={(e) => changeTopK(Number(e.target.value))}
                />
                <b className="dec10-range-val">k = {topK}</b>
              </div>
              <div className="dec10-range-hint">
                <span>1 · только argmax</span>
                <span>{MAX_TOP_K} · все варианты</span>
              </div>

              <div className="dec10-range-row">
                <span className="dec10-range-label">top-p · nucleus</span>
                <input
                  className="dec10-range"
                  type="range"
                  min={MIN_TOP_P}
                  max={1}
                  step={0.05}
                  value={topP}
                  aria-label="top-p (nucleus)"
                  style={{ '--p': `${((topP - MIN_TOP_P) / (1 - MIN_TOP_P)) * 100}%` } as CSSProperties}
                  onChange={(e) => changeTopP(Number(e.target.value))}
                />
                <b className="dec10-range-val">{num(topP, 2)}</b>
              </div>
              <div className="dec10-range-hint">
                <span>0.1 · узкое ядро</span>
                <span>1.0 · без отсечения</span>
              </div>

              <div className="dec10-seedrow">
                <span className="dec10-range-label">seed</span>
                <button type="button" className="dec10-stepbtn" aria-label="Уменьшить seed" onClick={() => changeSeed(seed - 1)}>
                  −
                </button>
                <NumField value={seed} onChange={changeSeed} min={0} max={SEED_LIMIT} step={1} label="Seed генератора mulberry32" />
                <button type="button" className="dec10-stepbtn" aria-label="Увеличить seed" onClick={() => changeSeed(seed + 1)}>
                  +
                </button>
                <button
                  type="button"
                  className="dec10-mini"
                  title="Детерминированно сменить seed"
                  onClick={() => changeSeed((seed * 37 + 11) % (SEED_LIMIT + 1))}
                >
                  другой
                </button>
              </div>

              <div className="dec10-chips" role="group" aria-label="Пресеты выборки">
                {SAMPLE_PRESETS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    aria-pressed={temperature === p.temperature && topK === p.topK && topP === p.topP}
                    title={`T = ${num(p.temperature, 2)}, k = ${p.topK}, p = ${num(p.topP, 2)}`}
                    onClick={() => applyPreset(p)}
                  >
                    {p.name}
                  </button>
                ))}
              </div>
              <small className="dec10-note">
                Порядок: температура → top-k → top-p → нормировка → бросок u. Seed задаёт поток mulberry32; при тех же настройках выборка повторяется.
              </small>
            </section>

            <div className="dec10-tip">
              <Lightbulb size={14} aria-hidden="true" />
              <span>
                Дерево ручное и маленькое (не обученная GPT): в каждом узле сумма вероятностей равна 1, а EOS завершает фразу — поэтому длина фразы переменная.
              </span>
            </div>
          </div>
        </section>

        {/* Ход декодирования */}
        <section className="panel dec10-card dec10-stage" aria-label="Ход декодирования по шагам">
          <div className="panel-head">
            <Workflow size={19} aria-hidden="true" />
            <h2>Ход декодирования</h2>
            <span className={`dec10-pill dec10-pill-${view}`}>
              шаг {safeStep + 1} из {stepCount} · {VIEW_META[view].short}
            </span>
          </div>
          <div className="dec10-stagebody">
            {gStep && (
              <>
                <div className="dec10-context">
                  <span className="dec10-context-label">Префикс</span>
                  <PrefixChips tokens={gStep.prefix} tone="g" />
                  <ArrowRight size={15} className="dec10-ctx-arrow" aria-hidden="true" />
                  <Tok token={gStep.chosen.token} tone="dec10-tc-g" />
                </div>
                <GreedyBars st={gStep} />
              </>
            )}

            {bStep && (
              <>
                <div className="dec10-context">
                  <span className="dec10-context-label">Луч</span>
                  <span className="dec10-note">B = {beamWidth}: из кандидатов шага в луч проходят B лучших по Σ ln p; отброшенные в таблице ниже.</span>
                </div>
                <BeamStage st={bStep} width={beamWidth} />
              </>
            )}

            {sStep && (
              <>
                <div className="dec10-context">
                  <span className="dec10-context-label">Префикс</span>
                  <PrefixChips tokens={sStep.prefix} tone="s" />
                  <ArrowRight size={15} className="dec10-ctx-arrow" aria-hidden="true" />
                  <Tok token={sStep.chosen.token} tone="dec10-tc-s" />
                </div>
                <SampleStage st={sStep} seed={seed} />
              </>
            )}

            <p className="dec10-story">
              <Lightbulb size={15} aria-hidden="true" />
              <span>{story}</span>
            </p>

            <div className="dec10-play">
              <div className="dec10-play-btns">
                <button type="button" className="dec10-btn" onClick={() => stepBy(-1)} disabled={safeStep === 0}>
                  <StepBack aria-hidden="true" />
                  Назад
                </button>
                <button
                  type="button"
                  className="dec10-btn dec10-btn-accent"
                  onClick={() => stepBy(1)}
                  disabled={safeStep >= stepCount - 1}
                >
                  Вперёд
                  <StepForward aria-hidden="true" />
                </button>
                <button type="button" className={`dec10-btn${playing ? ' dec10-btn-live' : ''}`} onClick={togglePlay}>
                  {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
                  {playing ? 'Пауза' : 'Проиграть'}
                </button>
                <button type="button" className="dec10-btn" onClick={replay} title="Повторить с первого шага">
                  <Repeat aria-hidden="true" />
                  Повтор
                </button>
              </div>
              <div className="dec10-slider-row">
                <span>Шаг</span>
                <input
                  className="dec10-slider"
                  type="range"
                  min={0}
                  max={stepCount - 1}
                  step={1}
                  value={safeStep}
                  aria-label="Выбранный шаг"
                  style={{ '--p': `${stepCount > 1 ? (safeStep / (stepCount - 1)) * 100 : 0}%` } as CSSProperties}
                  onChange={(e) => pickStep(Number(e.target.value))}
                />
                <b>
                  {safeStep + 1} / {stepCount}
                </b>
              </div>
            </div>

            <div className="dec10-stepchips" role="group" aria-label="Выбор шага">
              {stepChips.map((c, i) => (
                <button
                  key={i}
                  type="button"
                  className="dec10-stepchip"
                  aria-pressed={i === safeStep}
                  title={c.title}
                  onClick={() => pickStep(i)}
                >
                  <span>шаг {i + 1}</span>
                  <b>{c.label}</b>
                  <small>{fmt(c.score, 2)}</small>
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Таблица кандидатов */}
        <section className="panel dec10-card dec10-tablecard" aria-label="Таблица кандидатов шага">
          <div className="panel-head">
            <ListTree size={19} aria-hidden="true" />
            <h2>Кандидаты шага</h2>
            <span className="dec10-pill">
              {view === 'greedy' && 'альтернативы и argmax'}
              {view === 'beam' && `луч и отбрасывание · B = ${beamWidth}`}
              {view === 'sample' && `top-k = ${topK} · top-p = ${num(topP, 2)}`}
            </span>
          </div>
          <div className="dec10-tablebody">
            {gStep && <GreedyTable st={gStep} />}
            {bStep && <BeamTable st={bStep} width={beamWidth} />}
            {sStep && <SampleTable st={sStep} />}
            <p className="dec10-note dec10-table-note">
              {view === 'greedy' &&
                'Жадный сравнивает только p следующего токена при текущем префиксе. Последний столбец «Σ ln p, если выбрать» показывает, какой была бы итоговая оценка при выборе этой альтернативы.'}
              {view === 'beam' &&
                'Строки отсортированы по Σ ln p = score(префикс) + ln p(токен | префикс). Первые B строк остаются в луче (ранг 1…B), остальные отбрасываются. «— готово» — гипотеза уже завершилась EOS и переносится в следующий луч без раскрытия.'}
              {view === 'sample' &&
                'q(T) — распределение после температуры. «После top-k» — вероятность внутри k отобранных вариантов; «После top-p» — внутри ядра (минимального префикса с накопленной массой ≥ p); Cum — накопленная вероятность ядра, с которой сравнивается u.'}
            </p>
          </div>
        </section>

        {/* Пояснения формул */}
        <section className="panel dec10-card dec10-formulas" aria-label="Пояснения формул">
          <div className="panel-head">
            <Target size={19} aria-hidden="true" />
            <h2>Пояснения формул</h2>
            <span className="dec10-pill">
              шаг {safeStep + 1} · {VIEW_META[view].short}
            </span>
          </div>
          <div className="dec10-formulabody">
            <div className={`dec10-formula-main dec10-fm-${view}`}>
              <div className="dec10-formula-title">
                <span className="dec10-formula-badge">{VIEW_META[view].short}</span>
                Формулы и подстановка чисел
              </div>
              <div className="dec10-frows">{formulaMain}</div>
              <div className="dec10-fsubs">{formulaSub}</div>
            </div>
            <div className="dec10-cheat">
              {cheatOrder.map((v) => (
                <div key={v} className={`dec10-cheatcard dec10-cheat-${v}${view === v ? ' dec10-cheatcard-on' : ''}`}>
                  <span className="dec10-cheat-name">{cheat[v].name}</span>
                  <p>{cheat[v].text}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Дерево вероятностей */}
        <section className="panel dec10-card dec10-treecard" aria-label="Учебное дерево условных вероятностей">
          <div className="panel-head">
            <GitBranch size={19} aria-hidden="true" />
            <h2>Учебное дерево вероятностей</h2>
            <span className="dec10-pill">
              ручное · контекстов: {TREE_CONTEXTS} · узлов: {treeNodes}
            </span>
          </div>
          <div className="dec10-treebody">
            <div className="dec10-inspect">
              <div className="dec10-inspect-head">
                <span className="dec10-kicker">p(· | префикс)</span>
                <div className="dec10-inspect-prefix">
                  <PrefixChips tokens={inspectTokens} />
                </div>
                {inspect !== null && (
                  <button type="button" className="dec10-mini" onClick={() => setInspect(null)}>
                    К контексту шага
                  </button>
                )}
              </div>
              {inspectEnded ? (
                <p className="dec10-note">EOS завершает фразу — после него дерево не продолжается.</p>
              ) : (
                <>
                  <div className="dec10-inspect-opts">
                    {inspectOpts.map((o) => (
                      <div key={o.token} className="dec10-inspect-opt">
                        <span className={`dec10-ins-tok${o.token === EOS ? ' dec10-ins-tok-eos' : ''}`}>{o.token}</span>
                        <div className="dec10-bar">
                          <i className="dec10-bar-fill dec10-bar-violet" style={{ width: `${(o.prob / inspectMax) * 100}%` }} />
                        </div>
                        <b>{fmt(o.prob)}</b>
                        <small>ln {fmt(o.logp)}</small>
                      </div>
                    ))}
                  </div>
                  <p className="dec10-note">
                    {inspectBranch
                      ? `Ветвление: ${inspectOpts.length} вариантов продолжения, сумма p = 1.`
                      : 'Лист дерева: единственное продолжение — EOS с вероятностью 1.'}
                  </p>
                </>
              )}
              <div className="dec10-tree-legend">
                <span>
                  <i className="dec10-leg-dot dec10-leg-g" /> путь жадного
                </span>
                <span>
                  <i className="dec10-leg-dot dec10-leg-b" /> путь beam
                </span>
                <span>
                  <i className="dec10-leg-dot dec10-leg-s" /> путь выборки
                </span>
              </div>
              <p className="dec10-note">
                Кликните по узлу, чтобы увидеть распределение p(· | этот префикс). Дерево не обучено на корпусе: это ручная таблица условных вероятностей для честного сравнения алгоритмов.
              </p>
            </div>
            <div className="dec10-tree-main">
              <div className="dec10-tree" tabIndex={0}>
                <TreeBranch
                  node={tree}
                  paths={{ g: greedy.tokens, b: beam.tokens, s: sample.tokens }}
                  inspect={inspect === null ? keyOf(stepCtx) : inspect}
                  onInspect={toggleInspect}
                />
              </div>
            </div>
          </div>
        </section>

        {/* Python */}
        <details className="panel dec10-card dec10-code">
          <summary className="dec10-code-summary">
            <span className="dec10-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · автономный скрипт с теми же результатами
            </span>
            <button
              type="button"
              className="dec10-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L10-decoding.py')
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="dec10-code-chevron" aria-hidden="true" />
          </summary>
          <div className="dec10-code-body">
            <p className="dec10-note">
              Скрипт содержит то же учебное дерево, жадный поиск, beam search, сэмплирование и PRNG mulberry32. Он печатает сводку по всем трём методам и подробную таблицу выбранного шага. Нужен только стандартный Python 3;
              запуск из папки ML Studio: <code>.venv\Scripts\python.exe L10-decoding.py</code>
            </p>
            <pre className="dec10-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
