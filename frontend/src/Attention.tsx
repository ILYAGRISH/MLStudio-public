import { Fragment, useEffect, useMemo, useState, type CSSProperties } from 'react'
import {
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Download,
  Eye,
  Grid3x3,
  Info,
  Lightbulb,
  Newspaper,
  Pause,
  Play,
  RotateCcw,
  Sigma,
  SlidersHorizontal,
  Sparkles,
  StepBack,
  StepForward,
  Workflow,
} from 'lucide-react'
import { download } from './api'
import { cellStyle, Pipeline, RowFlow } from './AttentionDiagrams'
import {
  buildPython,
  clampIndex,
  CROSS_PRESETS,
  DEFAULT_CROSS_PRESET,
  DEFAULT_CROSS_QUERY,
  DEFAULT_CROSS_SOURCE,
  DEFAULT_SELF_PRESET,
  DEFAULT_SELF_TEXT,
  fmt,
  HEAD_META,
  MAX_WORDS,
  MIN_WORDS,
  norm,
  numberOfVisible,
  parseWords,
  runAttention,
  SELF_PRESETS,
  tokenize,
  topKey,
  vec,
  type CrossPreset,
  type HeadCount,
  type Mode,
  type SelfPreset,
} from './attentionMath'
import './attention.css'

/* ---------- Мелкие компоненты ---------- */

function VecChips({
  values,
  digits = 3,
  tone = 'violet',
}: {
  values: number[]
  digits?: number
  tone?: 'blue' | 'violet' | 'green' | 'slate'
}) {
  return (
    <div className={`att10-vchips att10-vc-${tone}`}>
      {values.map((v, i) => (
        <span key={i}>{fmt(v, digits)}</span>
      ))}
    </div>
  )
}

const sameWords = (a: string[], b: string[]) =>
  a.length === b.length && a.every((w, i) => w.toLowerCase() === b[i].toLowerCase())

const findSelfPreset = (words: string[]) =>
  SELF_PRESETS.find((p) => sameWords(tokenize(p.text), words))?.id ?? 'custom'

const findCrossPreset = (q: string[], kv: string[]) =>
  CROSS_PRESETS.find((p) => sameWords(tokenize(p.query), q) && sameWords(tokenize(p.source), kv))?.id ?? 'custom'

const errorText = (count: number) => {
  if (count < MIN_WORDS) return `Нужно хотя бы ${MIN_WORDS} слова, сейчас ${count}. Показан последний корректный текст.`
  if (count > MAX_WORDS) return `Не больше ${MAX_WORDS} слов, сейчас ${count}. Показан последний корректный текст.`
  return ''
}

/* ---------- Главная страница ---------- */

export default function Attention() {
  /* Текст: отдельное состояние для self- и cross-режима */
  const [mode, setMode] = useState<Mode>('self')
  const [textSelf, setTextSelf] = useState(DEFAULT_SELF_TEXT)
  const [tokensSelf, setTokensSelf] = useState<string[]>(() => tokenize(DEFAULT_SELF_TEXT))
  const [selfPreset, setSelfPreset] = useState(DEFAULT_SELF_PRESET)

  const [textQ, setTextQ] = useState(DEFAULT_CROSS_QUERY)
  const [textKV, setTextKV] = useState(DEFAULT_CROSS_SOURCE)
  const [qTokens, setQTokens] = useState<string[]>(() => tokenize(DEFAULT_CROSS_QUERY))
  const [kvTokens, setKvTokens] = useState<string[]>(() => tokenize(DEFAULT_CROSS_SOURCE))
  const [crossPreset, setCrossPreset] = useState(DEFAULT_CROSS_PRESET)

  /* Переключатели модели */
  const [heads, setHeads] = useState<HeadCount>(2)
  const [mask, setMask] = useState(true)
  const [pos, setPos] = useState(true)

  /* Выбор в матрице и воспроизведение */
  const [activeHead, setActiveHead] = useState(0)
  const [row, setRow] = useState(SELF_PRESETS[0].row)
  const [col, setCol] = useState(SELF_PRESETS[0].col)
  const [playing, setPlaying] = useState(false)
  const [step, setStep] = useState(5)

  const res = useMemo(
    () =>
      runAttention({
        mode,
        qTokens: mode === 'self' ? tokensSelf : qTokens,
        kvTokens: mode === 'self' ? tokensSelf : kvTokens,
        heads,
        pos,
        mask: mode === 'self' && mask,
      }),
    [mode, tokensSelf, qTokens, kvTokens, heads, pos, mask],
  )

  const nq = res.qTokens.length
  const nk = res.kvTokens.length
  const safeRow = clampIndex(row, nq)
  const safeCol = clampIndex(col, nk)
  const hIdx = Math.min(activeHead, res.heads - 1)
  const head = res.headList[hIdx]
  const otherHead = res.headList.find((h) => h.index !== hIdx)
  const top = topKey(head, safeRow)
  const vis = numberOfVisible(head, safeRow)
  const qTok = res.qTokens[safeRow]
  const kTok = res.kvTokens[safeCol]
  const selectedBlocked = head.blocked[safeRow][safeCol]
  const selfCount = parseWords(textSelf).length
  const qCount = parseWords(textQ).length
  const kvCount = parseWords(textKV).length

  const pyCode = useMemo(
    () => buildPython(res, { heads, pos, row: safeRow, col: safeCol, head: hIdx }),
    [res, heads, pos, safeRow, safeCol, hIdx],
  )

  /* Автопроигрывание запросов */
  useEffect(() => {
    if (!playing) return
    if (safeRow >= nq - 1) {
      setPlaying(false)
      return
    }
    const id = window.setTimeout(() => {
      setRow((r) => Math.min(nq - 1, clampIndex(r, nq) + 1))
    }, 950)
    return () => window.clearTimeout(id)
  }, [playing, safeRow, nq])

  /* ---------- Обработчики ---------- */

  const applySelfText = (raw: string) => {
    setTextSelf(raw)
    setPlaying(false)
    const words = parseWords(raw)
    if (words.length < MIN_WORDS || words.length > MAX_WORDS) return
    setTokensSelf(words)
    setSelfPreset(findSelfPreset(words))
    setRow((r) => clampIndex(r, words.length))
    setCol((c) => clampIndex(c, words.length))
    setStep(1)
  }

  const applyCrossQuery = (raw: string) => {
    setTextQ(raw)
    setPlaying(false)
    const words = parseWords(raw)
    if (words.length < MIN_WORDS || words.length > MAX_WORDS) return
    setQTokens(words)
    setCrossPreset(findCrossPreset(words, kvTokens))
    setRow((r) => clampIndex(r, words.length))
    setStep(1)
  }

  const applyCrossSource = (raw: string) => {
    setTextKV(raw)
    setPlaying(false)
    const words = parseWords(raw)
    if (words.length < MIN_WORDS || words.length > MAX_WORDS) return
    setKvTokens(words)
    setCrossPreset(findCrossPreset(qTokens, words))
    setCol((c) => clampIndex(c, words.length))
    setStep(1)
  }

  const chooseMode = (next: Mode) => {
    if (next === mode) return
    setMode(next)
    setPlaying(false)
    setActiveHead(0)
    setStep(4)
    if (next === 'self') {
      setRow((r) => clampIndex(r, tokensSelf.length))
      setCol((c) => clampIndex(c, tokensSelf.length))
    } else {
      setRow((r) => clampIndex(r, qTokens.length))
      setCol((c) => clampIndex(c, kvTokens.length))
    }
  }

  const chooseSelfPreset = (p: SelfPreset) => {
    const words = tokenize(p.text)
    setTextSelf(p.text)
    setTokensSelf(words)
    setSelfPreset(p.id)
    setRow(p.row)
    setCol(p.col)
    setPlaying(false)
    setStep(1)
  }

  const chooseCrossPreset = (p: CrossPreset) => {
    const q = tokenize(p.query)
    const kv = tokenize(p.source)
    setTextQ(p.query)
    setTextKV(p.source)
    setQTokens(q)
    setKvTokens(kv)
    setCrossPreset(p.id)
    setRow(p.row)
    setCol(p.col)
    setPlaying(false)
    setStep(1)
  }

  const chooseHeads = (h: HeadCount) => {
    setHeads(h)
    setActiveHead(0)
    setPlaying(false)
    setStep(2)
  }

  const pickRow = (i: number) => {
    setPlaying(false)
    setRow(clampIndex(i, nq))
    setStep(5)
  }

  const pickCol = (j: number) => {
    setCol(clampIndex(j, nk))
    setStep(5)
  }

  const pickCell = (i: number, j: number) => {
    setPlaying(false)
    setRow(clampIndex(i, nq))
    setCol(clampIndex(j, nk))
    setStep(5)
  }

  const pickHead = (h: number) => {
    setActiveHead(h)
    setStep(2)
  }

  const stepBy = (delta: number) => {
    setPlaying(false)
    setRow(clampIndex(safeRow + delta, nq))
    setStep(5)
  }

  const togglePlay = () => {
    if (playing) {
      setPlaying(false)
      return
    }
    if (safeRow >= nq - 1) setRow(0)
    setPlaying(true)
  }

  const resetPlay = () => {
    setPlaying(false)
    setRow(0)
    setCol(0)
    setStep(5)
  }

  const resetAll = () => {
    setMode('self')
    setTextSelf(DEFAULT_SELF_TEXT)
    setTokensSelf(tokenize(DEFAULT_SELF_TEXT))
    setSelfPreset(DEFAULT_SELF_PRESET)
    setTextQ(DEFAULT_CROSS_QUERY)
    setTextKV(DEFAULT_CROSS_SOURCE)
    setQTokens(tokenize(DEFAULT_CROSS_QUERY))
    setKvTokens(tokenize(DEFAULT_CROSS_SOURCE))
    setCrossPreset(DEFAULT_CROSS_PRESET)
    setHeads(2)
    setMask(true)
    setPos(true)
    setActiveHead(0)
    setRow(SELF_PRESETS[0].row)
    setCol(SELF_PRESETS[0].col)
    setPlaying(false)
    setStep(5)
  }

  /* ---------- Тексты и числа выбранной строки ---------- */

  const presetName =
    mode === 'self'
      ? selfPreset === 'custom'
        ? 'Свой текст'
        : (SELF_PRESETS.find((p) => p.id === selfPreset)?.name ?? '')
      : crossPreset === 'custom'
        ? 'Свой текст'
        : (CROSS_PRESETS.find((p) => p.id === crossPreset)?.name ?? '')

  const modeLabel = mode === 'self' ? 'self-attention' : 'cross-attention'
  const headsLabel = res.heads === 2 ? '2 головы' : '1 голова'

  let insight = `Запрос «${qTok}» (строка ${safeRow + 1} из ${nq}) в голове ${hIdx + 1} сильнее всего смотрит на «${res.kvTokens[top]}» — вес α = ${fmt(head.weights[safeRow][top], 2)}. `
  if (mode === 'cross') {
    insight += `Декодеру доступен весь исходный текст. Число ключей: ${nk}.`
  } else if (res.causal) {
    insight += `Из ${nk} ключей строке видны ${vis}: слова правее запроса закрыты маской будущего.`
  } else {
    insight += `Маска выключена: видны все ключи (${nk}), независимо от позиции запроса.`
  }

  const rawDot = (j: number) => head.Q[safeRow].reduce((s, x, i) => s + x * head.K[j][i], 0)
  const visibleIdx = head.blocked[safeRow].map((b, j) => ({ b, j })).filter((x) => !x.b).map((x) => x.j)
  const scoreSel = head.scores[safeRow][safeCol]
  const dotSel = rawDot(safeCol)
  const sumExpr =
    visibleIdx.length > 1
      ? `(${visibleIdx.map((j) => fmt(head.exps[safeRow][j])).join(' + ')})`
      : fmt(head.exps[safeRow][visibleIdx[0]])
  const weightedTerms = visibleIdx
    .map((j) => `${fmt(head.weights[safeRow][j])}·${vec(head.V[j], 2)}`)
    .join(' + ')

  let story = `В голове ${hIdx + 1} максимум строки — «${res.kvTokens[top]}» с весом ${fmt(head.weights[safeRow][top], 2)}. `
  if (selectedBlocked) {
    story += `Выбранный ключ «${kTok}» закрыт маской будущего (j = ${safeCol + 1} > i = ${safeRow + 1}), поэтому его вес ровно 0. `
  } else if (res.causal) {
    story +=
      nk - vis > 0
        ? `Маска будущего отсекла ${nk - vis} из ${nk} ключей — они правее запроса, поэтому сумма весов по видимым словам равна 1. `
        : 'Запрос в последней строке видит все ключи: слов правее него нет. '
  } else if (mode === 'cross') {
    story += 'Здесь запросы декодера сравниваются со всеми ключами источника без маски будущего. '
  }
  if (res.heads === 2) story += 'Вторая голова считает свои q, k и v и даёт вторую половину итогового вектора. '
  story += pos
    ? 'Синусоидальное PE добавлено к эмбеддингам, поэтому оценки слегка зависят от позиции слова.'
    : 'PE выключено: оценки зависят только от эмбеддингов слов.'

  const sliderPct = nq > 1 ? (safeRow / (nq - 1)) * 100 : 0
  const selfHint =
    selfPreset === 'custom'
      ? 'Свой текст: от 2 до 10 слов через пробел.'
      : (SELF_PRESETS.find((p) => p.id === selfPreset)?.hint ?? '')
  const crossHint =
    crossPreset === 'custom'
      ? 'Свои тексты: от 2 до 10 слов в каждом поле.'
      : (CROSS_PRESETS.find((p) => p.id === crossPreset)?.hint ?? '')
  const selfErr = errorText(selfCount)
  const qErr = errorText(qCount)
  const kvErr = errorText(kvCount)

  return (
    <div className="att10">
      <div className="att10-head">
        <div>
          <h1>
            Внимание трансформера <span className="badge">L10 · Трансформеры</span>
          </h1>
          <p className="att10-lead">
            Выберите слово в строке матрицы и посмотрите, как оно распределяет внимание между словами в столбцах.
            Для наглядности эмбеддинги и веса заданы вручную. Обучить модель можно на новостях BBC.
          </p>
          <div className="att10-terms">
            <span>Термины:</span>
            <a href="#course/glossary/attention">внимание</a>
            <a href="#course/glossary/self-attention">self-attention</a>
            <a href="#course/glossary/cross-attention">cross-attention</a>
            <a href="#course/glossary/multi-head-attention">multi-head</a>
            <a href="#course/glossary/positional-encoding">позиционное кодирование</a>
          </div>
        </div>
        <div className="att10-links">
          <a className="secondary" href="#lab/l10/news">
            <Newspaper size={16} />
            Классификация BBC
          </a>
          <a className="secondary" href="#lab/l10/generation">
            <Workflow size={16} />
            Генерация
          </a>
          <a className="secondary" href="#lab/l10/vit">
            <Eye size={16} />
            ViT
          </a>
          <a className="secondary" href="#course/9/2">
            <BookOpen size={16} />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l10">
            <CircleCheck size={16} />
            Упражнения
          </a>
        </div>
      </div>

      {/* Мгновенный результат */}
      <section className="att10-insight" aria-label="Главный результат выбранной строки">
        <div className="att10-insight-lead">
          <span className="att10-kicker">
            <Sparkles size={14} aria-hidden="true" />
            {presetName} · {modeLabel} · {headsLabel} · {pos ? 'PE вкл' : 'PE выкл'}
            {res.causal ? ' · маска вкл' : ''}
          </span>
          <p>{insight}</p>
        </div>
        <div className="att10-ins-cards" style={{ '--cards': res.heads + 1 } as CSSProperties}>
          {res.headList.map((h) => {
            const t = topKey(h, safeRow)
            return (
              <button
                key={h.index}
                type="button"
                className={`att10-ins-card att10-ins-h${h.index + 1}`}
                aria-pressed={hIdx === h.index}
                onClick={() => pickHead(h.index)}
                title={`Показать матрицу головы ${h.index + 1}`}
              >
                <span className="att10-ins-name">{HEAD_META[h.index].short}</span>
                <b>{fmt(h.weights[safeRow][t], 2)}</b>
                <small>→ «{res.kvTokens[t]}»</small>
              </button>
            )
          })}
          <div className="att10-ins-card att10-ins-out">
            <span className="att10-ins-name">Выход · ‖out‖</span>
            <b>{fmt(norm(res.concatOut[safeRow]), 2)}</b>
            <small>{res.heads === 2 ? 'склейка 2 голов, d = 4' : 'одна голова, d = 4'}</small>
          </div>
        </div>
      </section>

      <div className="att10-grid">
        {/* Настройки */}
        <section className="panel att10-card att10-side" aria-label="Настройки внимания">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Настройки</h2>
            <button type="button" className="icon" title="Сбросить все настройки" aria-label="Сбросить все настройки" onClick={resetAll}>
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="att10-sidebody">
            <section className="att10-field">
              <span className="att10-label">Режим внимания</span>
              <div className="att10-seg" role="group" aria-label="Режим внимания">
                <button type="button" aria-pressed={mode === 'self'} onClick={() => chooseMode('self')}>
                  Self-attention
                </button>
                <button type="button" aria-pressed={mode === 'cross'} onClick={() => chooseMode('cross')}>
                  Cross-attention
                </button>
              </div>
              <small className="att10-note">
                {mode === 'self'
                  ? 'Слова одного предложения смотрят друг на друга: Q, K и V берутся из одного текста.'
                  : 'Запросы декодера (Q) смотрят на слова источника (K и V): длины текстов могут различаться.'}
              </small>
            </section>

            {mode === 'self' ? (
              <section className="att10-field">
                <div className="att10-field-head">
                  <span className="att10-label">Текст</span>
                  <span className="att10-count">слов: {res.qTokens.length}</span>
                </div>
                <div className="att10-chips" role="group" aria-label="Пресеты текста">
                  {SELF_PRESETS.map((p) => (
                    <button key={p.id} type="button" aria-pressed={selfPreset === p.id} onClick={() => chooseSelfPreset(p)}>
                      {p.name}
                    </button>
                  ))}
                </div>
                <small className="att10-note">{selfHint}</small>
                <textarea
                  className="att10-text"
                  rows={2}
                  spellCheck={false}
                  autoComplete="off"
                  aria-label="Текст для self-attention"
                  placeholder="например: кот спит на коврике"
                  value={textSelf}
                  onChange={(e) => applySelfText(e.target.value)}
                />
                {selfErr && <small className="att10-err">{selfErr}</small>}
              </section>
            ) : (
              <>
                <section className="att10-field">
                  <div className="att10-field-head">
                    <span className="att10-label">Текст</span>
                    <span className="att10-count">запросов: {res.qTokens.length}</span>
                  </div>
                  <div className="att10-chips" role="group" aria-label="Пресеты cross-attention">
                    {CROSS_PRESETS.map((p) => (
                      <button key={p.id} type="button" aria-pressed={crossPreset === p.id} onClick={() => chooseCrossPreset(p)}>
                        {p.name}
                      </button>
                    ))}
                  </div>
                  <small className="att10-note">{crossHint}</small>
                </section>
                <section className="att10-field">
                  <div className="att10-field-head">
                    <span className="att10-label">Запросы декодера · Q</span>
                    <span className="att10-count">слов: {qCount}</span>
                  </div>
                  <textarea
                    className="att10-text"
                    rows={2}
                    spellCheck={false}
                    autoComplete="off"
                    aria-label="Текст запросов декодера"
                    placeholder="например: кот спит"
                    value={textQ}
                    onChange={(e) => applyCrossQuery(e.target.value)}
                  />
                  {qErr && <small className="att10-err">{qErr}</small>}
                </section>
                <section className="att10-field">
                  <div className="att10-field-head">
                    <span className="att10-label">Источник · K и V</span>
                    <span className="att10-count">слов: {kvCount}</span>
                  </div>
                  <textarea
                    className="att10-text"
                    rows={2}
                    spellCheck={false}
                    autoComplete="off"
                    aria-label="Текст источника для ключей и значений"
                    placeholder="например: the cat is sleeping"
                    value={textKV}
                    onChange={(e) => applyCrossSource(e.target.value)}
                  />
                  {kvErr && <small className="att10-err">{kvErr}</small>}
                </section>
              </>
            )}

            <section className="att10-field">
              <span className="att10-label">Механизмы</span>
              <div className="att10-switchrow">
                <div className="att10-switchtext">
                  <b>Маска будущего</b>
                  <small>
                    {mode === 'cross'
                      ? 'в cross-attention не нужна: видны все слова источника'
                      : 'запрещает запросу смотреть на слова правее него'}
                  </small>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={res.causal}
                  aria-label="Маска будущего"
                  title={mode === 'cross' ? 'В cross-attention маска не применяется' : 'Включить или выключить маску будущего'}
                  disabled={mode === 'cross'}
                  onClick={() => {
                    setMask((m) => !m)
                    setPlaying(false)
                    setStep(4)
                  }}
                >
                  <i />
                </button>
              </div>
              <div className="att10-switchrow">
                <div className="att10-switchtext">
                  <b>Синусоидальная позиция</b>
                  <small>PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(…)</small>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={pos}
                  aria-label="Синусоидальное позиционное кодирование"
                  title="Добавить или убрать синусоидальное позиционное кодирование"
                  onClick={() => {
                    setPos((v) => !v)
                    setPlaying(false)
                    setStep(1)
                  }}
                >
                  <i />
                </button>
              </div>
            </section>

            <section className="att10-field">
              <span className="att10-label">Головы внимания</span>
              <div className="att10-seg" role="group" aria-label="Число голов внимания">
                {([1, 2] as HeadCount[]).map((h) => (
                  <button key={h} type="button" aria-pressed={heads === h} onClick={() => chooseHeads(h)}>
                    {h} {h === 1 ? 'голова' : 'головы'}
                  </button>
                ))}
              </div>
              <small className="att10-note">
                {heads === 2
                  ? 'd_head = 2. Голова 1 — ролевая, голова 2 — реляционная (действие ↔ существо, место ↔ место); выходы склеиваются в d = 4.'
                  : 'd_head = 4. Одна ролевая голова: слова смотрят на слова той же роли; выход уже имеет длину d = 4.'}
              </small>
            </section>

            <div className="att10-tip">
              <Info size={15} aria-hidden="true" />
              <span>
                <b>Учебная модель.</b> Эмбеддинги (4 числа: кто, действие, место, служебное) и веса W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>{' '}
                заданы вручную и детерминированно. Это не обученный трансформер — зато каждое число можно пересчитать вручную и сверить с torch.
              </span>
            </div>
          </div>
        </section>

        {/* Матрица внимания */}
        <section className="panel att10-card att10-matrixcard" aria-label="Матрица внимания">
          <div className="panel-head att10-mhead">
            <Grid3x3 size={19} />
            <h2>Матрица внимания α</h2>
            {res.heads === 2 && (
              <div className="att10-tabs" role="tablist" aria-label="Голова внимания">
                {res.headList.map((h) => (
                  <button
                    key={h.index}
                    type="button"
                    role="tab"
                    aria-selected={hIdx === h.index}
                    className={`att10-tab att10-tab-h${h.index + 1}${hIdx === h.index ? ' att10-tab-on' : ''}`}
                    title={HEAD_META[h.index].essence}
                    onClick={() => pickHead(h.index)}
                  >
                    {HEAD_META[h.index].short}
                  </button>
                ))}
              </div>
            )}
            <span className="att10-pill">
              строка {safeRow + 1} · «{qTok}»
            </span>
          </div>
          <div className="att10-mbody">
            <div className="att10-matrixwrap">
            <div className="att10-matrix" style={{ '--n': nk } as CSSProperties} role="group" aria-label="Матрица весов внимания: строки — запросы, столбцы — ключи">
              <div className="att10-mx-corner">
                запрос ↓<br />
                ключ →
              </div>
              {res.kvTokens.map((t, j) => (
                <button
                  key={`c-${j}`}
                  type="button"
                  className={`att10-mx-colhead${j === safeCol ? ' att10-csel' : ''}`}
                  title={`Ключ ${j + 1}: «${t}». Нажмите, чтобы выбрать столбец.`}
                  onClick={() => pickCol(j)}
                >
                  <span className="att10-mx-idx">{j + 1}</span>
                  <span className="att10-mx-word">{t}</span>
                </button>
              ))}
              {res.qTokens.map((qt, i) => (
                <Fragment key={`r-${i}`}>
                  <button
                    type="button"
                    className={`att10-mx-rowhead${i === safeRow ? ' att10-rsel' : ''}`}
                    title={`Запрос ${i + 1}: «${qt}». Нажмите, чтобы выбрать строку.`}
                    onClick={() => pickRow(i)}
                  >
                    <span className="att10-mx-idx">{i + 1}</span>
                    <span className="att10-mx-word">{qt}</span>
                  </button>
                  {res.kvTokens.map((kt, j) => {
                    const w = head.weights[i][j]
                    const blocked = head.blocked[i][j]
                    const label = blocked
                      ? `«${qt}» → «${kt}»: запрещено маской будущего, вес 0`
                      : `«${qt}» → «${kt}»: вес α = ${fmt(w)}`
                    return (
                      <button
                        key={`x-${i}-${j}`}
                        type="button"
                        className={`att10-mx-cell${blocked ? ' att10-mx-masked' : ''}${i === safeRow ? ' att10-rsel' : ''}${j === safeCol ? ' att10-csel' : ''}`}
                        style={cellStyle(w, blocked)}
                        title={label}
                        aria-label={label}
                        onClick={() => pickCell(i, j)}
                      >
                        {blocked ? '×' : fmt(w, 2)}
                      </button>
                    )
                  })}
                </Fragment>
              ))}
            </div>
            </div>

            <div className="att10-mfoot">
              <div className="att10-legend" aria-hidden="true">
                <span>вес α</span>
                <i className="att10-leg-grad" />
                <span>0</span>
                <span>1</span>
                <span className="att10-leg-mask">
                  <i />
                  маска будущего
                </span>
              </div>
              <div className="att10-mread">
                <span>
                  q<sub>{safeRow + 1}</sub> = {vec(head.Q[safeRow], 2)}
                </span>
                <span>
                  out<sub>{safeRow + 1}</sub> = {vec(res.concatOut[safeRow], 2)}
                </span>
              </div>
            </div>
            <p className="att10-note att10-mnote">
              Строки — запросы (кто смотрит), столбцы — ключи (на кого смотрят). Кликните по ячейке, строке или столбцу: выбранная строка
              обведена янтарным, столбец — синим. Сумма весов в строке по разрешённым ключам равна 1.
            </p>
          </div>
        </section>

        {/* Схема строки */}
        <section className="panel att10-card att10-flowcard" aria-label="Схема выбранной строки">
          <div className="panel-head att10-mhead">
            <Workflow size={19} />
            <h2>Схема строки</h2>
            <span className="att10-pill">
              запрос {safeRow + 1} из {nq} · «{qTok}» · голова {hIdx + 1}
            </span>
          </div>
          <div className="att10-flowbody">
            <Pipeline activeStep={step} causal={res.causal} cross={mode === 'cross'} onPick={setStep} />
            <div className="att10-svgwrap">
              <RowFlow res={res} headIndex={hIdx} row={safeRow} col={safeCol} onPickCol={pickCol} onStep={setStep} />
            </div>
            <div className="att10-play">
              <div className="att10-play-btns">
                <button type="button" className="att10-btn" onClick={() => stepBy(-1)} disabled={safeRow === 0}>
                  <StepBack aria-hidden="true" />
                  Назад
                </button>
                <button type="button" className="att10-btn att10-btn-accent" onClick={() => stepBy(1)} disabled={safeRow >= nq - 1}>
                  Вперёд
                  <StepForward aria-hidden="true" />
                </button>
                <button type="button" className={`att10-btn${playing ? ' att10-btn-live' : ''}`} onClick={togglePlay}>
                  {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
                  {playing ? 'Пауза' : 'Проиграть'}
                </button>
                <button type="button" className="att10-btn" onClick={resetPlay} title="Сброс к первому запросу">
                  <RotateCcw aria-hidden="true" />
                  Сброс
                </button>
              </div>
              <div className="att10-slider-row">
                <span>Запрос</span>
                <input
                  className="att10-slider"
                  type="range"
                  min={0}
                  max={Math.max(0, nq - 1)}
                  step={1}
                  value={safeRow}
                  aria-label="Выбранный запрос"
                  style={{ '--p': `${sliderPct}%` } as CSSProperties}
                  onChange={(e) => pickRow(Number(e.target.value))}
                />
                <b>
                  {safeRow + 1} / {nq}
                </b>
              </div>
            </div>
          </div>
        </section>

        {/* Расчёт */}
        <section className="panel att10-card att10-calc" aria-label="Подробный расчёт выбранной строки">
          <div className="panel-head att10-mhead">
            <Sigma size={19} />
            <h2>Расчёт выбранной строки</h2>
            <span className="att10-pill">
              «{qTok}» → «{kTok}» · голова {hIdx + 1} из {res.heads}
            </span>
          </div>
          <div className="att10-calcbody">
            <div className="att10-known">
              <div className="att10-kn att10-kn-blue">
                <span className="att10-kn-label">
                  x<sub>{safeRow + 1}</sub> · вход запроса
                </span>
                <VecChips values={res.X_q[safeRow]} tone="blue" />
                <small>
                  {pos
                    ? `эмбеддинг ${vec(res.E_q[safeRow], 2)} + PE(${safeRow})`
                    : `эмбеддинг «${qTok}», PE выключено`}
                </small>
              </div>
              <div className="att10-kn att10-kn-violet">
                <span className="att10-kn-label">
                  q<sub>{safeRow + 1}</sub> = x·W<sub>Q{hIdx + 1}</sub>
                  <sup>ᵀ</sup> · запрос
                </span>
                <VecChips values={head.Q[safeRow]} tone="violet" />
                <small>d_head = {head.dh} · √d = {head.dh === 4 ? '2' : `√${head.dh}`}</small>
              </div>
              <div className="att10-kn att10-kn-green">
                <span className="att10-kn-label">
                  k<sub>{safeCol + 1}</sub> = x·W<sub>K{hIdx + 1}</sub>
                  <sup>ᵀ</sup> · ключ «{kTok}»
                </span>
                <VecChips values={head.K[safeCol]} tone="green" />
                <small>{mode === 'cross' ? 'из источника' : `позиция ${safeCol}`} · выбранный столбец</small>
              </div>
            </div>

            <div className="att10-tablewrap">
              <div className="att10-tablescroll">
              <table className="att10-table">
                <thead>
                  <tr>
                    <th>№</th>
                    <th>ключ</th>
                    <th>
                      k<sub>j</sub>
                    </th>
                    <th>
                      q<sub>{safeRow + 1}</sub>·k<sub>j</sub>
                    </th>
                    <th>
                      s = q·k<sub>j</sub> / √{head.dh}
                    </th>
                    <th>
                      e<sup>s</sup>
                    </th>
                    <th>α</th>
                  </tr>
                </thead>
                <tbody>
                  {res.kvTokens.map((word, j) => {
                    const blocked = head.blocked[safeRow][j]
                    const w = head.weights[safeRow][j]
                    return (
                      <tr
                        key={j}
                        className={`${j === safeCol ? 'att10-tr-sel' : ''}${blocked ? ' att10-tr-masked' : ''}`}
                        onClick={() => pickCol(j)}
                      >
                        <td>{j + 1}</td>
                        <td>
                          <button
                            type="button"
                            className="att10-keybtn"
                            onClick={(e) => {
                              e.stopPropagation()
                              pickCol(j)
                            }}
                          >
                            {word}
                          </button>
                        </td>
                        <td className="att10-td-vec">{vec(head.K[j], 3)}</td>
                        <td>{fmt(rawDot(j))}</td>
                        <td>{fmt(head.scores[safeRow][j])}</td>
                        <td>{blocked ? '—' : fmt(head.exps[safeRow][j])}</td>
                        <td className="att10-td-w">{blocked ? '0 · маска' : fmt(w)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              </div>
              <p className="att10-note">
                Голова {hIdx + 1} · d_head = {head.dh}. Кликните по слову-ключу, чтобы выбрать столбец.
                {res.heads === 2 && ' Вторая голова считается так же, её веса и выход показаны в подстановке.'}
              </p>
            </div>

            <div className="att10-fbox">
              <div className="att10-fbox-title">
                <span>
                  Подстановка: запрос «{qTok}» → ключ «{kTok}» · голова {hIdx + 1}
                </span>
                <span className="att10-fbox-tag">s = q·k / √{head.dh}</span>
              </div>

              {selectedBlocked ? (
                <div className="att10-eq att10-eq-mask">
                  <b>Маска будущего.</b> Ключ «{kTok}» стоит правее запроса (j = {safeCol + 1} &gt; i = {safeRow + 1}), поэтому перед softmax
                  оценка s<sub>{safeRow + 1},{safeCol + 1}</sub> = {fmt(scoreSel)} заменяется на −∞, а вес α<sub>{safeRow + 1},{safeCol + 1}</sub> = 0.
                  Без маски этот ключ получил бы ненулевой вес.
                </div>
              ) : (
                <>
                  <div className="att10-eq">
                    s<sub>{safeRow + 1},{safeCol + 1}</sub> = q<sub>{safeRow + 1}</sub>·k<sub>{safeCol + 1}</sub> / √{head.dh} = {fmt(dotSel)} /{' '}
                    {head.dh === 4 ? '2' : `√${head.dh}`} = <b>{fmt(scoreSel)}</b>
                  </div>
                  <div className="att10-eq">
                    α<sub>{safeRow + 1},{safeCol + 1}</sub> = e<sup>{fmt(scoreSel)}</sup> / Σ<sub>k</sub> e<sup>s</sup> ={' '}
                    {fmt(head.exps[safeRow][safeCol])} / {sumExpr} = {fmt(head.exps[safeRow][safeCol])} / {fmt(head.rowSums[safeRow])} ={' '}
                    <b>{fmt(head.weights[safeRow][safeCol])}</b>
                  </div>
                </>
              )}

              <div className="att10-eq">
                head<sub>{hIdx + 1}</sub> = Σ<sub>j</sub> α<sub>{safeRow + 1},j</sub>·v<sub>j</sub> = {weightedTerms} ={' '}
                <b>{vec(head.out[safeRow], 3)}</b>
              </div>

              {res.heads === 2 && otherHead && (
                <div className="att10-eq att10-eq-other">
                  <b>Голова {otherHead.index + 1}:</b> α = ({otherHead.weights[safeRow].map((w) => fmt(w)).join('; ')}) · V ={' '}
                  <b>{vec(otherHead.out[safeRow], 3)}</b>{' '}
                  <button type="button" className="att10-linkbtn" onClick={() => pickHead(otherHead.index)}>
                    показать в матрице
                  </button>
                </div>
              )}

              <div className="att10-eq att10-eq-final">
                Выход = concat({res.headList.map((h) => `head${h.index + 1}`).join(', ')}) = <b>{vec(res.concatOut[safeRow], 3)}</b>
                <span className="att10-eq-note">
                  {res.heads === 2 ? ' · склейка двух голов по 2 числа' : ' · одна голова, 4 числа'} · без выходной проекции W<sub>O</sub>
                </span>
              </div>
            </div>

            <p className="att10-story">
              <Lightbulb size={15} aria-hidden="true" />
              <span>{story}</span>
            </p>
          </div>
        </section>

        {/* Python */}
        <details className="panel att10-card att10-code">
          <summary className="att10-code-summary">
            <span className="att10-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · torch для текущих настроек
            </span>
            <button
              type="button"
              className="att10-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L10-attention.py')
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="att10-code-chevron" aria-hidden="true" />
          </summary>
          <div className="att10-code-body">
            <p className="att10-note">
              Автономный скрипт: подставляет текущие слова, эмбеддинги, веса и переключатели, вручную считает Q, K, V, softmax(QKᵀ/√d), маску и
              выход, печатает ту же таблицу и подстановку, а затем сверяет результат с <code>torch.nn.MultiheadAttention</code> (allclose, atol=1e-6).
              Запуск из папки ML Studio: <code>.venv-nn\Scripts\python.exe L10-attention.py</code>
            </p>
            <pre className="att10-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
