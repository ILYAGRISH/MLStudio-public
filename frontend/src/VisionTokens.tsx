import { useMemo, useState } from 'react'
import {
  ArrowRight,
  BookOpen,
  Boxes,
  Check,
  ChevronDown,
  CircleCheck,
  Code2,
  Copy,
  Download,
  Eraser,
  FlaskConical,
  Grid3x3,
  Info,
  Layers,
  Lightbulb,
  ListTree,
  MousePointerClick,
  Pencil,
  Sigma,
  Sparkles,
  Trash2,
  Workflow,
} from 'lucide-react'
import { download } from './api'
import {
  ALL_TOKEN_STATS,
  DEFAULT_PATCHES,
  DEFAULT_PATCH_SIZE,
  DEFAULT_PRESET,
  DIGIT_PRESETS,
  DIM,
  HEAD_DIM,
  PE_SCALE,
  PIXEL_LEVELS,
  PATCH_SIZES,
  SEED,
  buildPython,
  clamp,
  fmt,
  fmtInt,
  patchCoords,
  patchWord,
  presetPixels,
  queryIndexFor,
  runVisionDemo,
  tokenLabel,
  topTokens,
  type PatchSize,
  type PresetId,
  type QueryMode,
} from './visionTokenMath'
import {
  AttentionMapCanvas,
  AttentionMatrixCanvas,
  CostCards,
  DigitEditorCanvas,
  FlatStrip,
  PatchPreview,
  PositionGrid,
  ValueChips,
  heatCss,
  signedTint,
} from './VisionTokensViews'
import './visiontokens.css'

const PY_FILENAME = 'L10-vision-tokens.py'

export default function VisionTokens() {
  const [pixels, setPixels] = useState<number[]>(() => presetPixels(DEFAULT_PRESET))
  const [preset, setPreset] = useState<PresetId | 'custom'>(DEFAULT_PRESET)
  const [patchSize, setPatchSize] = useState<PatchSize>(DEFAULT_PATCH_SIZE)
  const [selectedPatch, setSelectedPatch] = useState<number>(DEFAULT_PATCHES[DEFAULT_PATCH_SIZE])
  const [queryMode, setQueryMode] = useState<QueryMode>('cls')
  const [tool, setTool] = useState<'brush' | 'eraser'>('brush')
  const [brush, setBrush] = useState(2)
  const [showGrid, setShowGrid] = useState(true)
  const [copied, setCopied] = useState(false)

  const demo = useMemo(() => runVisionDemo(pixels, patchSize), [pixels, patchSize])
  const safeSelected = clamp(selectedPatch, 0, demo.patchCount - 1)
  const queryIndex = queryIndexFor(queryMode, safeSelected)
  const row = demo.attn[queryIndex]
  const selected = demo.patches[safeSelected]
  const stats = ALL_TOKEN_STATS[patchSize]

  const queryName = queryMode === 'cls' ? '[CLS]' : `патч #${safeSelected}`
  const top5 = useMemo(() => topTokens(row, 5), [row])
  const topCalc = useMemo(() => topTokens(row, Math.min(6, demo.tokenCount)), [row, demo.tokenCount])
  const maxWeight = Math.max(...row)
  const maxPatchWeight = Math.max(...row.slice(1))
  const clsWeight = row[0]
  const scoreMax = Math.max(...demo.scores[queryIndex])
  const rowSum = row.reduce((a, b) => a + b, 0)
  const matrixMax = useMemo(() => {
    let mx = 0
    for (const r of demo.attn) for (const v of r) if (v > mx) mx = v
    return mx
  }, [demo])

  const pyCode = useMemo(
    () => buildPython({ pixelsInt: pixels, patchSize, queryMode, selectedPatch: safeSelected }),
    [pixels, patchSize, queryMode, safeSelected],
  )

  const story = useMemo(() => {
    const patchTop = topTokens(row, 5)
      .filter((j) => j > 0)
      .slice(0, 3)
    const patchSum = row.slice(1).reduce((a, b) => a + b, 0)
    if (queryMode === 'cls') {
      const list = patchTop.map((j) => `патч #${j - 1} (α = ${fmt(row[j])})`).join(', ')
      return (
        `[CLS] сильнее всего смотрит на ${list}. На все ${demo.patchCount} ${patchWord(demo.patchCount)} приходится ${fmt(patchSum)} внимания, ` +
        `на сам [CLS] — ${fmt(clsWeight)}. [CLS] нет в пикселях: это добавленный токен-«сводка», который собирает информацию через внимание.`
      )
    }
    const p = demo.patches[safeSelected]
    const others = topTokens(row, 6)
      .filter((j) => j > 0 && j !== safeSelected + 1)
      .slice(0, 3)
    const list = others.map((j) => `патч #${j - 1} (α = ${fmt(row[j])})`).join(', ')
    return (
      `Патч #${safeSelected} (строка ${p.row + 1}, столбец ${p.col + 1}) сильнее всего обращает внимание на ${list || 'соседние токены'}; ` +
      `на сам себя — α = ${fmt(row[safeSelected + 1])}, на [CLS] — ${fmt(clsWeight)}. Запрос q = W_Q·z + b_Q зависит от содержимого патча и его позиции; ` +
      `это механизм одного учебного слоя, а не объяснение цифры.`
    )
  }, [queryMode, row, demo, safeSelected, clsWeight])

  const changePatchSize = (next: PatchSize) => {
    setPatchSize(next)
    setSelectedPatch(DEFAULT_PATCHES[next])
  }
  const choosePreset = (id: PresetId) => {
    setPixels(presetPixels(id))
    setPreset(id)
  }
  const handleDraw = (next: number[]) => {
    setPixels(next)
    setPreset('custom')
  }
  const clearCanvas = () => {
    setPixels(new Array<number>(demo.pixelsInt.length).fill(0))
    setPreset('custom')
  }
  const pickTokenAsQuery = (tokenIndex: number) => {
    if (tokenIndex <= 0) {
      setQueryMode('cls')
      return
    }
    setSelectedPatch(clamp(tokenIndex - 1, 0, demo.patchCount - 1))
    setQueryMode('patch')
  }
  const copyPython = async () => {
    try {
      await navigator.clipboard.writeText(pyCode)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      /* буфер обмена может быть недоступен — тогда поможет скачивание */
    }
  }

  return (
    <div className="vit10">
      <div className="vit10-head">
        <div>
          <h1>
            Vision Transformer: патчи, токены и внимание <span className="badge">L10 · Трансформеры</span>
          </h1>
          <p className="vit10-lead">
            Нарисуйте цифру на поле 28×28. Посмотрите, как ViT превращает фрагменты изображения в токены,
            и сравните, куда направлено внимание токена [CLS] и выбранного патча.
          </p>
          <div className="vit10-terms">
            <span>Термины:</span>
            <a href="#course/glossary/vit">Vision Transformer</a>
            <a href="#course/glossary/self-attention">Самовнимание</a>
            <a href="#course/glossary/positional-encoding">Позиционное кодирование</a>
            <a href="#course/glossary/attention">Внимание</a>
          </div>
        </div>
        <nav className="vit10-links" aria-label="Навигация по L10">
          <a className="secondary" href="#lab/l10">
            <Layers size={16} aria-hidden="true" />
            L10 · Трансформеры
          </a>
          <a className="secondary" href="#lab/l08">
            <Boxes size={16} aria-hidden="true" />
            L08 · Свёрточные сети
          </a>
          <a className="secondary" href="#course/9/5">
            <BookOpen size={16} aria-hidden="true" />
            Теория · §5
          </a>
          <a className="secondary" href="#course/exercises/l10">
            <CircleCheck size={16} aria-hidden="true" />
            Упражнения L10
          </a>
        </nav>
      </div>

      <div className="vit10-warn" role="note">
        <FlaskConical size={17} aria-hidden="true" />
        <span>
          <b>Учебная демонстрация, а не обученный классификатор.</b> Здесь один слой самовнимания с детерминированными весами (seed {SEED}): он
          показывает механику Vision Transformer, но не распознаёт цифру и не выдаёт класс.
        </span>
      </div>

      {/* Первый экран: оригинал, патчи и внимание бок о бок */}
      <section className="panel vit10-card vit10-hero" aria-label="Оригинал, патчи и карта внимания">
        <div className="vit10-hero-bar">
          <div className="vit10-control">
            <span className="vit10-control-label">Размер патча P</span>
            <div className="vit10-seg vit10-seg-p" role="group" aria-label="Размер патча">
              {PATCH_SIZES.map((p) => {
                const g = 28 / p
                const count = g * g
                return (
                  <button key={p} type="button" aria-pressed={patchSize === p} onClick={() => changePatchSize(p)}>
                    <b>P = {p}</b>
                    <small>
                      {g}×{g} · {count} {patchWord(count)}
                    </small>
                  </button>
                )
              })}
            </div>
          </div>
          <div className="vit10-control">
            <span className="vit10-control-label">Запрос внимания</span>
            <div className="vit10-seg vit10-seg-q" role="group" aria-label="Токен запроса">
              <button type="button" aria-pressed={queryMode === 'cls'} onClick={() => setQueryMode('cls')}>
                [CLS]
              </button>
              <button type="button" aria-pressed={queryMode === 'patch'} onClick={() => setQueryMode('patch')}>
                патч #{safeSelected}
              </button>
            </div>
          </div>
          <span className="vit10-pill vit10-pill-hero">
            N = {demo.tokenCount} · N² = {fmtInt(stats.pairs)}
          </span>
        </div>

        <div className="vit10-stage">
          <div className="vit10-vis">
            <div className="vit10-vis-head">
              <div>
                <b>Оригинал 28×28</b>
                <small>рисуйте мышкой или пальцем</small>
              </div>
              <label className="vit10-check">
                <input type="checkbox" checked={showGrid} onChange={(event) => setShowGrid(event.target.checked)} />
                <span>сетка</span>
              </label>
            </div>
            <div className="vit10-canvas-wrap">
              <DigitEditorCanvas
                pixels={pixels}
                patchSize={patchSize}
                selectedPatch={safeSelected}
                showGrid={showGrid}
                tool={tool}
                brush={brush}
                onPixels={handleDraw}
              />
            </div>
            <div className="vit10-tools">
              <div className="vit10-tool-seg" role="group" aria-label="Инструмент рисования">
                <button type="button" aria-pressed={tool === 'brush'} onClick={() => setTool('brush')}>
                  <Pencil size={14} aria-hidden="true" />
                  Кисть
                </button>
                <button type="button" aria-pressed={tool === 'eraser'} onClick={() => setTool('eraser')}>
                  <Eraser size={14} aria-hidden="true" />
                  Ластик
                </button>
              </div>
              <div className="vit10-size-seg" role="group" aria-label="Толщина кисти">
                <span>Толщина</span>
                {[1, 2, 3].map((s) => (
                  <button
                    key={s}
                    type="button"
                    aria-pressed={brush === s}
                    onClick={() => setBrush(s)}
                    title={`Толщина кисти ${s}`}
                  >
                    {s}
                  </button>
                ))}
              </div>
              <button type="button" className="vit10-mini" onClick={clearCanvas} title="Очистить поле">
                <Trash2 size={13} aria-hidden="true" />
                Очистить
              </button>
            </div>
            <div className="vit10-presets" role="group" aria-label="Готовые примеры цифр">
              <span>Примеры:</span>
              {DIGIT_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={preset === p.id}
                  onClick={() => choosePreset(p.id)}
                  title={`Готовая цифра ${p.label}`}
                >
                  {p.label}
                </button>
              ))}
              {preset === 'custom' && <em className="vit10-custom-tag">своё</em>}
            </div>
          </div>

          <div className="vit10-vis">
            <div className="vit10-vis-head">
              <div>
                <b>
                  Патчи {patchSize}×{patchSize} и внимание
                </b>
                <small>запрос: {queryName} → все токены</small>
              </div>
              <span className="vit10-mini-tag">{queryMode === 'cls' ? 'CLS' : `Q = #${safeSelected}`}</span>
            </div>
            <div className="vit10-canvas-wrap">
              <AttentionMapCanvas
                demo={demo}
                queryIndex={queryIndex}
                selectedPatch={safeSelected}
                queryMode={queryMode}
                onSelectPatch={(p) => setSelectedPatch(clamp(p, 0, demo.patchCount - 1))}
              />
            </div>
            <div className="vit10-heat-row">
              <span className="vit10-heat-label">мало</span>
              <span className="vit10-heatbar" style={{ background: heatCss() }} aria-hidden="true" />
              <span className="vit10-heat-label">много</span>
              <span className="vit10-heat-max">
                max α по патчам = {fmt(maxPatchWeight)} · на [CLS] {fmt(clsWeight)}
              </span>
            </div>
            <p className="vit10-patch-tip">
              <MousePointerClick size={13} aria-hidden="true" />
              Клик по патчу на карте выбирает его. Чтобы смотреть внимание из патча, переключите запрос на «патч».
            </p>
          </div>

          <div className="vit10-summary">
            <div className="vit10-metrics">
              <div className="vit10-metric">
                <small>Токенов N</small>
                <b>{demo.tokenCount}</b>
                <span>
                  1 [CLS] + {demo.patchCount} {patchWord(demo.patchCount)}
                </span>
              </div>
              <div className="vit10-metric">
                <small>Пар внимания N²</small>
                <b>{fmtInt(stats.pairs)}</b>
                <span>
                  матрица {demo.tokenCount}×{demo.tokenCount}
                </span>
              </div>
              <div className="vit10-metric">
                <small>Умножений N²·d</small>
                <b>{fmtInt(stats.qk)}</b>
                <span>d = {DIM} · только QKᵀ</span>
              </div>
              <div className="vit10-metric vit10-metric-wide">
                <small>Пар против 784²</small>
                <b>в {fmtInt(Math.round(stats.ratio))} раз</b>
                <span>меньше, чем 784² = {fmtInt(stats.pixelPairs)}</span>
              </div>
            </div>

            <div className="vit10-top">
              <div className="vit10-top-head">
                <b>Куда смотрит {queryName}</b>
                <small>топ-5 токенов</small>
              </div>
              <div className="vit10-top-list">
                {top5.map((idx, rank) => {
                  const w = row[idx]
                  const isQuery = idx === queryIndex
                  return (
                    <button
                      key={idx}
                      type="button"
                      className={`vit10-top-row${isQuery ? ' is-query' : ''}`}
                      onClick={() => {
                        if (idx === 0) setQueryMode('cls')
                        else setSelectedPatch(idx - 1)
                      }}
                      title={idx === 0 ? 'Токен [CLS]' : `Патч #${idx - 1}: строка ${demo.patches[idx - 1].row + 1}, столбец ${demo.patches[idx - 1].col + 1}`}
                    >
                      <span className="vit10-top-rank">{rank + 1}</span>
                      <span className="vit10-top-name">{tokenLabel(idx)}</span>
                      <span className="vit10-top-bar" aria-hidden="true">
                        <i style={{ width: `${Math.max(4, (w / maxWeight) * 100)}%` }} />
                      </span>
                      <b>{fmt(w)}</b>
                    </button>
                  )
                })}
              </div>
            </div>

            <p className="vit10-story">
              <Lightbulb size={14} aria-hidden="true" />
              <span>{story}</span>
            </p>
          </div>
        </div>
      </section>

      <div className="vit10-grid">
        {/* Токены и веса внимания */}
        <aside className="panel vit10-card vit10-side" aria-label="Токены и веса внимания">
          <div className="panel-head">
            <ListTree size={19} aria-hidden="true" />
            <h2>Токены и внимание</h2>
            <span className="vit10-pill">N = {demo.tokenCount}</span>
          </div>
          <div className="vit10-sidebody">
            <p className="vit10-note">
              Запрос: <b>{queryName}</b>. Числа — веса α из строки запроса; их сумма по всем токенам равна 1.
            </p>
            <div className="vit10-token-list" role="group" aria-label="Токены и веса внимания из выбранного запроса">
              {Array.from({ length: demo.tokenCount }, (_, idx) => {
                const w = row[idx]
                const isQuery = idx === queryIndex
                const isSel = idx === safeSelected + 1
                const coords = idx === 0 ? null : patchCoords(patchSize, idx - 1)
                return (
                  <button
                    key={idx}
                    type="button"
                    className={`vit10-token-row${isQuery ? ' is-query' : ''}${isSel ? ' is-sel' : ''}`}
                    aria-pressed={isQuery}
                    onClick={() => pickTokenAsQuery(idx)}
                    title={
                      idx === 0
                        ? 'Смотреть внимание из [CLS]'
                        : `Патч #${idx - 1}: строка ${coords!.row + 1}, столбец ${coords!.col + 1}. Нажмите, чтобы смотреть внимание из него`
                    }
                  >
                    <span className="vit10-token-name">{idx === 0 ? '[CLS]' : `#${idx - 1}`}</span>
                    <span className="vit10-token-bar" aria-hidden="true">
                      <i style={{ width: `${Math.max(3, (w / maxWeight) * 100)}%` }} />
                    </span>
                    <b className="vit10-token-val">{fmt(w)}</b>
                  </button>
                )
              })}
            </div>
            <div className="vit10-sidefoot">
              <Info size={14} aria-hidden="true" />
              <span>
                Клик по строке делает токен запросом. [CLS] — дополнительный токен-«сводка»: он добавлен к патчам и собирает информацию только
                через внимание.
              </span>
            </div>
          </div>
        </aside>

        {/* Распрямление и проекция */}
        <section className="panel vit10-card vit10-patchpanel" aria-label="Распрямление и проекция выбранного патча">
          <div className="panel-head">
            <Grid3x3 size={19} aria-hidden="true" />
            <h2>Патч → токен: распрямление и проекция</h2>
            <span className="vit10-pill">
              патч #{safeSelected} · P = {patchSize}
            </span>
          </div>
          <div className="vit10-patchbody">
            <p className="vit10-patch-intro">
              Изображение 28×28 режется на патчи {patchSize}×{patchSize} без перекрытия: сетка {demo.grid}×{demo.grid}, всего {demo.patchCount}{' '}
              {patchWord(demo.patchCount)}. Выбран патч <b>#{safeSelected}</b> — строка {selected.row + 1}, столбец {selected.col + 1}. Его пиксели (hex
              0…F, то есть 0…{PIXEL_LEVELS} из {PIXEL_LEVELS}) распрямляются в вектор длины P² = {patchSize * patchSize}.
            </p>

            <div className="vit10-patchflow">
              <div className="vit10-patchstep">
                <div className="vit10-step-title">
                  <span>1</span>
                  <b>
                    Патч {patchSize}×{patchSize}
                  </b>
                  <small>строки × столбцы</small>
                </div>
                <PatchPreview patch={selected} patchSize={patchSize} />
                <p className="vit10-note">Фиолетовая рамка на оригинале и карте отмечает этот патч.</p>
              </div>

              <span className="vit10-flow-arrow" aria-hidden="true">
                <ArrowRight size={18} />
              </span>

              <div className="vit10-patchstep vit10-patchstep-flat">
                <div className="vit10-step-title">
                  <span>2</span>
                  <b>Распрямление x_p</b>
                  <small>длина P² = {patchSize * patchSize}</small>
                </div>
                <FlatStrip patch={selected} patchSize={patchSize} />
                <code className="vit10-flathex" title="Hex-строка распрямлённого патча (0…F)">
                  {selected.flatHex}
                </code>
                <p className="vit10-note">
                  Прокрутите полосу: элементы идут по строкам патча, k = a·P + b; hex-цифра 0…F — значение пикселя от 0 до {PIXEL_LEVELS}.
                </p>
              </div>

              <span className="vit10-flow-arrow" aria-hidden="true">
                <ArrowRight size={18} />
              </span>

              <div className="vit10-patchstep">
                <div className="vit10-step-title">
                  <span>3</span>
                  <b>Проекция и токен</b>
                  <small>E = W_patch·x_p + b</small>
                </div>
                <div className="vit10-veclabel">
                  <span>
                    E<sub>p</sub> = W_patch·x_p + b_patch
                  </span>
                  <small>
                    W_patch: {DIM}×{patchSize * patchSize}
                  </small>
                </div>
                <ValueChips values={selected.proj} scale={1.1} label="E" />
                <div className="vit10-veclabel">
                  <span>
                    PE<sub>{safeSelected + 1}</sub> — позиция патча в последовательности
                  </span>
                  <small>+</small>
                </div>
                <ValueChips values={selected.pos} scale={PE_SCALE} label="PE" />
                <div className="vit10-veclabel">
                  <span>
                    z<sub>{safeSelected + 1}</sub> = E<sub>p</sub> + PE<sub>{safeSelected + 1}</sub> — токен патча
                  </span>
                  <small>=</small>
                </div>
                <ValueChips values={selected.token} scale={1.1} label="z" />
              </div>
            </div>

            <div className="vit10-formula-strip">
              <span>
                <b>Размерности:</b> x<sub>p</sub> ∈ R<sup>{patchSize * patchSize}</sup> → W<sub>patch</sub> ({DIM}×{patchSize * patchSize}) → E<sub>p</sub> ∈ R
                <sup>{DIM}</sup>; после прибавления PE<sub>{safeSelected + 1}</sub> получаем токен z<sub>{safeSelected + 1}</sub> ∈ R<sup>{DIM}</sup>.
              </span>
              <span>
                <b>Важно:</b> W<sub>patch</sub>, cls и PE здесь заданы детерминированно (seed {SEED}) и не обучались; E<sub>p</sub> — учебный вектор признаков
                патча, а не «смысл цифры».
              </span>
            </div>

            <div className="vit10-clscard">
              <div className="vit10-cls-copy">
                <b>[CLS] — дополнительный токен-«сводка»</b>
                <p className="vit10-note">
                  В пикселях его нет: к последовательности из {demo.patchCount} {patchWord(demo.patchCount)} слева добавляется вектор cls, к нему
                  прибавляется PE(0). В настоящем ViT [CLS] обучается, а к его выходу прикрепляют классификатор; здесь он просто первый запрос и
                  полноправный участник внимания (токен 0).
                </p>
              </div>
              <div className="vit10-cls-vec">
                <div className="vit10-veclabel">
                  <span>
                    z<sub>0</sub> = cls + PE<sub>0</sub>
                  </span>
                  <small>позиция 0</small>
                </div>
                <ValueChips values={demo.tokens[0]} scale={1.1} label="[CLS]" />
              </div>
            </div>
          </div>
        </section>

        {/* Один слой самовнимания */}
        <section className="panel vit10-card vit10-calcpanel" aria-label="Один слой самовнимания">
          <div className="panel-head">
            <Sigma size={19} aria-hidden="true" />
            <h2>Один слой самовнимания: Q, K, V → softmax</h2>
            <span className="vit10-pill">запрос: {queryName}</span>
          </div>
          <div className="vit10-calcbody">
            <div className="vit10-qkv">
              <div className="vit10-qkv-card">
                <b>Q — query, запрос</b>
                <small>Что я ищу у других токенов: q = W_Q·z + b_Q. Запрос задаёт строка матрицы внимания.</small>
              </div>
              <div className="vit10-qkv-card">
                <b>K — key, ключ</b>
                <small>Чем токен может поделиться: k = W_K·z + b_K. Скалярное произведение q·k_j — оценка близости.</small>
              </div>
              <div className="vit10-qkv-card">
                <b>V — value, значение</b>
                <small>Что токен реально передаёт: v = W_V·z + b_V. Выход запроса — взвешенная сумма значений.</small>
              </div>
            </div>

            <div className="vit10-calc-grid">
              <div className="vit10-scores">
                <div className="vit10-subhead">
                  <b>Оценки и веса для запроса {queryName}</b>
                  <small>
                    s<sub>j</sub> = q·k<sub>j</sub> / √d<sub>k</sub>, α<sub>j</sub> = softmax<sub>j</sub>(s)
                  </small>
                </div>

                <div className="vit10-queryvec">
                  <div className="vit10-veclabel">
                    <span>
                      q = W_Q·z<sub>{queryIndex}</sub> + b_Q
                    </span>
                    <small>d_k = {HEAD_DIM}</small>
                  </div>
                  <ValueChips values={demo.q[queryIndex]} scale={2} label="q" />
                </div>

                <table className="vit10-scoretable">
                  <thead>
                    <tr>
                      <th>токен</th>
                      <th>оценка s</th>
                      <th>exp(s − max)</th>
                      <th>вес α</th>
                      <th aria-hidden="true">доля</th>
                    </tr>
                  </thead>
                  <tbody>
                    {topCalc.map((idx) => {
                      const w = row[idx]
                      const expShift = Math.exp(demo.scores[queryIndex][idx] - scoreMax)
                      const isQuery = idx === queryIndex
                      return (
                        <tr key={idx} className={isQuery ? 'is-query' : ''}>
                          <td>
                            <span className="vit10-score-token">{tokenLabel(idx)}</span>
                          </td>
                          <td>{fmt(demo.scores[queryIndex][idx])}</td>
                          <td>{fmt(expShift)}</td>
                          <td>
                            <b>{fmt(w)}</b>
                          </td>
                          <td>
                            <span className="vit10-score-bar" aria-hidden="true">
                              <i style={{ width: `${Math.max(4, (w / maxWeight) * 100)}%` }} />
                            </span>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>

                <p className="vit10-note">
                  Показаны {topCalc.length} токенов с наибольшим весом; полный список из {demo.tokenCount} токенов — в панели «Токены и внимание».
                  Сумма α по всем токенам: <b>{fmt(rowSum, 4)}</b>. Вычитание max(s) = {fmt(scoreMax)} не меняет softmax, но защищает экспоненту от
                  переполнения.
                </p>

                <div className="vit10-ctx">
                  <div className="vit10-veclabel">
                    <span>
                      Выход запроса: C = Σ<sub>j</sub> α<sub>j</sub>·v<sub>j</sub>
                    </span>
                    <small>взвешенная сумма значений</small>
                  </div>
                  <ValueChips values={demo.context[queryIndex]} scale={1.1} label="C" />
                </div>
              </div>

              <div className="vit10-matrixbox">
                <div className="vit10-subhead">
                  <b>Матрица внимания N×N</b>
                  <small>
                    {demo.tokenCount}×{demo.tokenCount} = {fmtInt(stats.pairs)} пар
                  </small>
                </div>
                <AttentionMatrixCanvas demo={demo} queryIndex={queryIndex} onPickQuery={pickTokenAsQuery} />
                <p className="vit10-note">
                  Строка i — запрос, столбец j — ключ. Яркость = α<sub>ij</sub> (шкала от 0 до максимума матрицы {fmt(matrixMax)}). Фиолетовая рамка —
                  текущий запрос; клик по строке выбирает новый запрос. Каждая строка softmax считается независимо и в сумме даёт 1.
                </p>
              </div>
            </div>

            <p className="vit10-story vit10-story-calc">
              <Sparkles size={15} aria-hidden="true" />
              <span>
                В настоящем блоке ViT после внимания идут residual-связь, LayerNorm, MLP и ещё много слоёв; здесь показан ровно один слой и одна голова
                с d<sub>k</sub> = {HEAD_DIM}, чтобы каждое число можно было пересчитать вручную и сверить с Python-скриптом.
              </span>
            </p>
          </div>
        </section>

        {/* Позиционное кодирование */}
        <section className="panel vit10-card vit10-pospanel" aria-label="Позиционное кодирование">
          <div className="panel-head">
            <Workflow size={19} aria-hidden="true" />
            <h2>Позиционное кодирование</h2>
            <span className="vit10-pill">
              N = {demo.tokenCount} · d = {DIM}
            </span>
          </div>
          <div className="vit10-posbody">
            <p className="vit10-pos-lead">
              Самовнимание не знает порядка токенов: без позиций перестановка патчей дала бы те же веса. Поэтому к каждому токену прибавляется
              фиксированный синусоидальный вектор PE (в реальном ViT его чаще делают обучаемым или двумерным):
            </p>
            <div className="vit10-formula">
              PE(pos, 2k) = {PE_SCALE}·sin(pos / 10000<sup>2k/d</sup>), &nbsp; PE(pos, 2k+1) = {PE_SCALE}·cos(pos / 10000<sup>2k/d</sup>), &nbsp; d ={' '}
              {DIM}, k = 0…3
            </div>

            <PositionGrid demo={demo} selectedPatch={safeSelected} />

            <div className="vit10-pos-legend">
              <span>
                <i style={{ background: signedTint(-PE_SCALE, PE_SCALE).background }} />
                −{PE_SCALE}
              </span>
              <span>
                <i style={{ background: signedTint(0, PE_SCALE).background }} />0
              </span>
              <span>
                <i style={{ background: signedTint(PE_SCALE, PE_SCALE).background }} />+{PE_SCALE}
              </span>
              <span className="vit10-pos-legend-note">
                столбцы: C = [CLS] (pos 0), затем патчи 0…{demo.patchCount - 1} по строкам сетки {demo.grid}×{demo.grid}; фиолетовая рамка — столбец
                выбранного патча
              </span>
            </div>

            <div className="vit10-pos-examples">
              <div>
                <div className="vit10-veclabel">
                  <span>PE([CLS]) = PE(0)</span>
                  <small>pos = 0</small>
                </div>
                <ValueChips values={demo.posEmbed[0]} scale={PE_SCALE} label="PE(0)" />
              </div>
              <div>
                <div className="vit10-veclabel">
                  <span>
                    PE(патч #{safeSelected}) = PE({safeSelected + 1})
                  </span>
                  <small>pos = {safeSelected + 1}</small>
                </div>
                <ValueChips values={demo.posEmbed[safeSelected + 1]} scale={PE_SCALE} label="PE(p)" />
              </div>
            </div>

            <p className="vit10-note">
              Позиции: 0 — у [CLS], 1…{demo.patchCount} — у патчей в порядке слева направо и сверху вниз. При смене P меняется и число позиций, и
              сами векторы PE. Готовые токены z = E + PE показаны в панели «Патч → токен».
            </p>
          </div>
        </section>

        {/* Количество токенов и цена N² */}
        <section className="panel vit10-card vit10-costpanel" aria-label="Количество токенов и цена N²">
          <div className="panel-head">
            <Layers size={19} aria-hidden="true" />
            <h2>Сколько токенов и почём N²</h2>
            <span className="vit10-pill">
              P = {patchSize} → N = {demo.tokenCount}
            </span>
          </div>
          <div className="vit10-costbody">
            <div className="vit10-cost-formulas">
              <div>
                <span>Токены</span>
                <b>N = 1 + (28 / P)²</b>
                <small>1 [CLS] + (28/P)² патчей</small>
              </div>
              <div>
                <span>Пары внимания</span>
                <b>N²</b>
                <small>матрица оценок и весов N×N; softmax по каждой строке</small>
              </div>
              <div>
                <span>Умножения слоя</span>
                <b>M·P²·d + 3·N·d² + 2·N²·d</b>
                <small>
                  M = (28/P)²; M·P²·d = 784·d = {fmtInt(stats.proj)} при d = {DIM}
                </small>
              </div>
            </div>

            <CostCards patchSize={patchSize} onPick={changePatchSize} />

            <div className="vit10-cost-explain">
              <p>
                <b>Почему N² — главная цена.</b> Каждый токен-запрос сравнивается с каждым токеном-ключом: матрица QKᵀ имеет размер N×N, к ней
                применяется softmax, и ещё раз N×N весов умножается на V. Поэтому и время, и память слоя растут как N² = (1 + (28/P)²)².
              </p>
              <p>
                <b>Что меняет размер патча.</b> Крупный патч P = 14 даёт всего 2×2 = 4 патча и N = 5 токенов: пар в 100 раз меньше, чем при P = 4
                (N = 50), но каждый токен описывает большой кусок изображения и мелкие детали смешиваются. Мелкий патч P = 4 видит детали лучше, но
                платит N² = 2500 пар. Проекция патчей при этом стоит одинаково: 784·d = {fmtInt(stats.proj)} умножений-сложений при любом P, ведь
                каждый пиксель умножается на d весов ровно один раз.
              </p>
              <p>
                <b>Сравнение с попиксельным вниманием.</b> Если бы токенами были все 784 пикселя, матрица внимания имела бы 784² ={' '}
                {fmtInt(stats.pixelPairs)} пар. При P = {patchSize} пар всего {fmtInt(stats.pairs)} — в {fmtInt(Math.round(stats.ratio))} раз меньше. В
                реальном ViT d больше (например, 768), голов и слоёв много, поэтому выигрыш от разумного размера патча ещё важнее; здесь d = {DIM} и
                одна голова, чтобы числа можно было пересчитать вручную.
              </p>
            </div>
          </div>
        </section>

        {/* Python */}
        <details className="panel vit10-card vit10-code">
          <summary className="vit10-code-summary">
            <span className="vit10-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · PyTorch для текущего состояния
            </span>
            <button
              type="button"
              className="vit10-code-btn"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                void copyPython()
              }}
              title="Скопировать скрипт"
            >
              {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
              {copied ? 'Скопировано' : 'Копировать'}
            </button>
            <button
              type="button"
              className="vit10-code-btn"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), PY_FILENAME)
              }}
              title="Скачать .py"
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="vit10-code-chevron" aria-hidden="true" />
          </summary>
          <div className="vit10-code-body">
            <p className="vit10-note">
              Скрипт создаёт настоящий слой на PyTorch (<code>nn.Linear</code>, <code>[CLS]</code>, позиционное кодирование, <code>Q/K/V</code>,{' '}
              <code>softmax</code>), подставляет текущую картинку 28×28, <code>P = {patchSize}</code>, выбранный патч <code>#{safeSelected}</code> и запрос{' '}
              <code>{queryName}</code> и печатает те же числа, что на странице (float64). Запуск из папки ML Studio:{' '}
              <code>.venv-nn\Scripts\python.exe -X utf8 {PY_FILENAME}</code>. Это не обученный классификатор.
            </p>
            <pre className="vit10-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
