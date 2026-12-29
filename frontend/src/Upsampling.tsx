import { useMemo, useState, type CSSProperties } from 'react'
import {
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Download,
  Eye,
  Grid3x3,
  Info,
  Layers,
  Lightbulb,
  RotateCcw,
  Sigma,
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
  clamp,
  cloneGrid,
  cloneKernels,
  DEFAULT_INPUT_ID,
  DEFAULT_KERNEL_SIZE,
  DEFAULT_KERNELS,
  DEFAULT_SELECTION,
  fmtNum,
  INPUT_EXAMPLES,
  inspectSelection,
  KERNEL_SIZES,
  METHOD_META,
  METHOD_ORDER,
  plural,
  runUpsampling,
  type Cell,
  type Grid,
  type InputExample,
  type KernelSize,
  type MethodId,
} from './upsamplingMath'
import { HeatLegend, HeatMap, heatBackground, heatInk, MiniBlock, MiniHeat, UNetDiagram } from './UpsamplingViews'
import './upsampling.css'

const FILENAME = 'L11-upsampling.py'

const CARD_CODE: Record<MethodId, (k: KernelSize, pad: number) => string> = {
  nearest: () => 'nn.Upsample(scale_factor=2, mode="nearest")',
  bilinear: () => 'F.interpolate(…, mode="bilinear", align_corners=False)',
  unpool: () => 'F.max_unpool2d(p, indices, kernel_size=2, stride=2)',
  convtranspose: (k, pad) => `ConvTranspose2d(stride=2, ядро ${k}×${k}, padding=${pad})`,
}

export default function Upsampling() {
  const [grid, setGrid] = useState<Grid>(() => cloneGrid(INPUT_EXAMPLES[0].grid))
  const [presetId, setPresetId] = useState<string>(DEFAULT_INPUT_ID)
  const [kernelSize, setKernelSize] = useState<KernelSize>(DEFAULT_KERNEL_SIZE)
  const [kernels, setKernels] = useState<Record<KernelSize, Grid>>(() => cloneKernels(DEFAULT_KERNELS))
  const [kDraft, setKDraft] = useState<Record<string, string>>({})
  const [sel, setSel] = useState<Cell>(() => ({ ...DEFAULT_SELECTION }))
  const [step, setStep] = useState(0)

  const res = useMemo(() => runUpsampling(grid, kernelSize, kernels[kernelSize]), [grid, kernelSize, kernels])
  const info = useMemo(() => inspectSelection(res, sel.row, sel.col), [res, sel.row, sel.col])
  const pyCode = useMemo(() => buildPython(res, sel.row, sel.col), [res, sel.row, sel.col])

  const r = sel.row
  const c = sel.col
  const method = METHOD_ORDER[step]
  const pad = res.pad
  const kernel = kernels[kernelSize]
  const preset = INPUT_EXAMPLES.find((p) => p.id === presetId)
  const presetName = preset ? preset.name : 'Свой вход'
  const presetHint = preset ? preset.hint : 'Свой вход: целые числа 0…9. MaxPool возьмёт максимум в каждом окне 2×2.'

  /* ---------- Действия ---------- */

  const chooseExample = (p: InputExample) => {
    setGrid(cloneGrid(p.grid))
    setPresetId(p.id)
  }

  const changeInput = (row: number, col: number, raw: string) => {
    const parsed = raw === '' ? 0 : Number(raw)
    const value = clamp(Number.isFinite(parsed) ? Math.round(parsed) : 0, 0, 9)
    setGrid((prev) => prev.map((line, i) => (i === row ? line.map((v, j) => (j === col ? value : v)) : line)))
    setPresetId('custom')
  }

  const dropKernelDraft = (key: string) => {
    setKDraft((prev) => {
      if (!(key in prev)) return prev
      const next = { ...prev }
      delete next[key]
      return next
    })
  }

  const changeKernel = (a: number, b: number, raw: string) => {
    const key = `${kernelSize}-${a}-${b}`
    setKDraft((prev) => ({ ...prev, [key]: raw }))
    const normalized = raw.trim().replace(',', '.')
    // Промежуточные состояния при наборе («-», «0.», «-0.») не считаем ошибкой — ждём число.
    if (normalized === '' || !Number.isFinite(Number(normalized)) || /^[+-]?\.?$/.test(normalized)) return
    const value = clamp(Math.round(Number(normalized) * 10000) / 10000, -2, 2)
    setKernels((prev) => ({
      ...prev,
      [kernelSize]: prev[kernelSize].map((line, i) => (i === a ? line.map((v, j) => (j === b ? value : v)) : line)),
    }))
  }

  const pickCell = (row: number, col: number, methodIndex: number) => {
    setSel({ row, col })
    setStep(methodIndex)
  }

  const resetAll = () => {
    setGrid(cloneGrid(INPUT_EXAMPLES[0].grid))
    setPresetId(DEFAULT_INPUT_ID)
    setKernelSize(DEFAULT_KERNEL_SIZE)
    setKernels(cloneKernels(DEFAULT_KERNELS))
    setKDraft({})
    setSel({ ...DEFAULT_SELECTION })
    setStep(0)
  }

  /* ---------- Подстановка выбранного пикселя ---------- */

  const nI = info.nearest.i
  const nJ = info.nearest.j
  const nVal = info.nearest.value

  const bil = info.bilinear
  const br = bil.row
  const bc = bil.col
  const bilMarks = bil.terms.map((t) => `${t.i},${t.j}`)
  const bilWeightsText = bil.terms.map((t) => fmtNum(t.w, 3)).join(', ')

  const u = info.unpool
  const uValue = res.pooled[u.i][u.j]
  const uWindow: Grid = [
    [0, 0],
    [0, 0],
  ]
  uWindow[u.blockRow][u.blockCol] = uValue
  const uWinSel = `${r - 2 * u.i},${c - 2 * u.j}`

  const ct = info.conv.terms
  const pConvMarks = [...new Set(ct.map((t) => `${t.i},${t.j}`))]
  const kConvMarks = [...new Set(ct.map((t) => `${t.a},${t.b}`))]

  const argmaxMarks: string[] = []
  for (let i = 0; i < res.pooled.length; i++) {
    for (let j = 0; j < res.pooled[0].length; j++) argmaxMarks.push(`${res.maxRows[i][j]},${res.maxCols[i][j]}`)
  }

  /* ---------- Текст главного баннера ---------- */

  let insight = ''
  if (method === 'nearest') {
    insight = `Шаг 1 из 4 · Nearest: y[${r},${c}] = p[${nI},${nJ}] = ${fmtNum(nVal)}. Каждый пиксель карты 4×4 просто растянут в окно 2×2 — границы остаются ступенчатыми, новых деталей не возникает.`
  } else if (method === 'bilinear') {
    const k = bil.terms.length
    insight = `Шаг 2 из 4 · Bilinear (align_corners=False): y[${r},${c}] = ${fmtNum(bil.value, 4)} — интерполяция по ${k} ${k === 1 ? 'соседу' : 'соседям'} карты p с весами ${bilWeightsText}. Переходы сглаживаются, но детали, потерянные MaxPool, не возвращаются.`
  } else if (method === 'unpool') {
    insight = u.hit
      ? `Шаг 3 из 4 · MaxUnpool: y[${r},${c}] = p[${u.i},${u.j}] = ${fmtNum(u.value)} — значение вернулось ровно на место максимума (индекс ${u.savedIndex} в карте 8×8). Остальные три клетки этого окна 2×2 остались нулями.`
      : `Шаг 3 из 4 · MaxUnpool: y[${r},${c}] = 0 — максимум окна (${u.i},${u.j}) равен p[${u.i},${u.j}] = ${fmtNum(uValue)}, но сохранённый индекс ${u.savedIndex} указывает на клетку (${u.argRow},${u.argCol}). В выбранной клетке MaxUnpool оставляет ноль.`
  } else {
    const n = ct.length
    insight = `Шаг 4 из 4 · ConvTranspose2d (${kernelSize}×${kernelSize}, padding=${pad}): y[${r},${c}] = ${n === 0 ? '0' : `сумма ${plural(n, 'вклада', 'вкладов', 'вкладов')}`} p·K = ${fmtNum(info.conv.value, 4)}. Ядро обучаемое, но работает только с картой p (4×4), а не с потерянными деталями входа.`
  }

  const insCards: { id: MethodId; value: number; sub: string }[] = [
    { id: 'nearest', value: info.values.nearest, sub: `p[${nI}, ${nJ}]` },
    { id: 'bilinear', value: info.values.bilinear, sub: plural(bil.terms.length, 'сосед', 'соседа', 'соседей') },
    { id: 'unpool', value: info.values.unpool, sub: u.hit ? 'по индексу' : 'не максимум окна' },
    { id: 'convtranspose', value: info.values.convtranspose, sub: plural(ct.length, 'вклад', 'вклада', 'вкладов') },
  ]

  const calcTags: Record<MethodId, string> = {
    nearest: '1 вход',
    bilinear: plural(bil.terms.length, 'сосед', 'соседа', 'соседей'),
    unpool: u.hit ? `индекс ${u.savedIndex}` : 'не максимум окна',
    convtranspose: plural(ct.length, 'вклад', 'вклада', 'вкладов'),
  }

  const footNote: Record<MethodId, string> = {
    nearest: 'каждый пиксель p → окно 2×2',
    bilinear: 'align_corners=False · до 4 соседей',
    unpool: `${res.nonzeroUnpool} ненулевых из ${res.inputCount}`,
    convtranspose: `ядро ${kernelSize}×${kernelSize} · сумма вкладов`,
  }

  return (
    <div className="up11">
      <div className="up11-head">
        <div>
          <h1>
            Upsampling: как вернуть разрешение <span className="badge">L11 · Сегментация</span>
          </h1>
          <p className="up11-lead">
            MaxPool 2×2 сжимает карту 8×8 до 4×4. Посмотрите, как четыре способа поднимают её обратно до 8×8: nearest, bilinear с{' '}
            <code>align_corners=False</code>, MaxUnpool с сохранёнными индексами и ConvTranspose2d со stride 2. Кликните по выходному
            пикселю — увидите, из каких входов он собран, и сверьте числа с PyTorch.
          </p>
          <div className="up11-terms">
            <span>Термины:</span>
            <a href="#course/glossary/upsampling">upsampling</a>
            <a href="#course/glossary/pooling">pooling</a>
            <a href="#course/glossary/transposed-conv">транспонированная свёртка</a>
            <a href="#course/glossary/unet">U-Net</a>
            <a href="#course/glossary/segmentation">сегментация</a>
          </div>
        </div>
        <div className="up11-links">
          <a className="secondary" href="#lab/l11">
            <Layers size={16} aria-hidden="true" />
            Маски
          </a>
          <a className="secondary" href="#lab/l11/detection">
            <Target size={16} aria-hidden="true" />
            Детекция
          </a>
          <a className="secondary" href="#lab/l11/photo">
            <Eye size={16} aria-hidden="true" />
            Mask R-CNN
          </a>
          <a className="secondary" href="#course/10/1">
            <BookOpen size={16} aria-hidden="true" />
            Теория
          </a>
          <a className="secondary" href="#course/exercises/l11">
            <CircleCheck size={16} aria-hidden="true" />
            Упражнения
          </a>
        </div>
      </div>

      {/* Мгновенный результат */}
      <section className="up11-insight" aria-label="Значения выбранного пикселя по четырём методам">
        <div className="up11-insight-lead">
          <span className="up11-kicker">
            <Sparkles size={14} aria-hidden="true" />
            {presetName} · шаг {step + 1} из 4 · {METHOD_META[method].short} · ядро {kernelSize}×{kernelSize}
          </span>
          <p>{insight}</p>
        </div>
        <div className="up11-ins-cards">
          {insCards.map((card, idx) => (
            <button
              key={card.id}
              type="button"
              data-m={card.id}
              className="up11-ins-card"
              aria-pressed={step === idx}
              title={`Шаг ${idx + 1}: ${METHOD_META[card.id].title}`}
              onClick={() => setStep(idx)}
            >
              <span className="up11-ins-name">{METHOD_META[card.id].short}</span>
              <b>{fmtNum(card.value, 2)}</b>
              <small>{card.sub}</small>
            </button>
          ))}
        </div>
      </section>

      <div className="up11-grid">
        {/* Вход и настройки */}
        <section className="panel up11-card up11-side" aria-label="Вход и настройки">
          <div className="panel-head">
            <SlidersHorizontal size={19} aria-hidden="true" />
            <h2>Вход и настройки</h2>
            <button
              type="button"
              className="icon"
              title="Сбросить всё: вход, ядро, пиксель и шаг"
              aria-label="Сбросить всё"
              onClick={resetAll}
            >
              <RotateCcw size={16} aria-hidden="true" />
            </button>
          </div>
          <div className="up11-sidebody">
            <section className="up11-field">
              <div className="up11-fieldhead">
                <span className="up11-label">Карта энкодера · 8×8</span>
                <span className="up11-count">64 значения</span>
              </div>
              <div className="up11-chips" role="group" aria-label="Примеры входа">
                {INPUT_EXAMPLES.map((p) => (
                  <button key={p.id} type="button" aria-pressed={presetId === p.id} onClick={() => chooseExample(p)}>
                    {p.name}
                  </button>
                ))}
                {!preset && <span className="up11-custom">свой вход</span>}
              </div>
              <small className="up11-note">{presetHint}</small>
              <div className="up11-ingrid" style={{ '--n': 8 } as CSSProperties} role="group" aria-label="Редактируемая карта 8×8">
                {grid.map((line, row) =>
                  line.map((v, col) => (
                    <input
                      key={`${row}-${col}`}
                      className="up11-icell"
                      type="number"
                      min={0}
                      max={9}
                      step={1}
                      inputMode="numeric"
                      aria-label={`x[${row},${col}]`}
                      title={`x[${row},${col}] = ${v}`}
                      value={v}
                      style={{ background: heatBackground(v, res.poolBounds), color: heatInk(v, res.poolBounds) }}
                      onFocus={(e) => e.currentTarget.select()}
                      onChange={(e) => changeInput(row, col, e.target.value)}
                    />
                  )),
                )}
              </div>
              <small className="up11-note">
                Клик по клетке — ввести целое число 0…9 (индексация с 0, как в PyTorch). MaxPool возьмёт максимум в каждом окне 2×2 и
                сохранит его индекс.
              </small>
            </section>

            <section className="up11-field">
              <div className="up11-fieldhead">
                <span className="up11-label">После MaxPool 2×2 · 4×4</span>
                <span className="up11-count">общий вход p</span>
              </div>
              <div className="up11-poolrow">
                <MiniHeat values={res.pooled} bounds={res.poolBounds} ariaLabel="Карта p 4×4 после MaxPool" className="up11-pool" />
                <div className="up11-pooltext">
                  <b>p[i,j] = max окна 2×2</b>
                  <small>
                    {res.pooledCount} значений из {res.inputCount}. Для каждого окна сохранён индекс максимума — он нужен MaxUnpool2d.
                    Все четыре способа получают одну и ту же карту p.
                  </small>
                </div>
              </div>
            </section>

            <section className="up11-field">
              <div className="up11-fieldhead">
                <span className="up11-label">Ядро ConvTranspose2d</span>
                <span className="up11-count">stride = 2</span>
              </div>
              <div className="up11-krow">
                <div className="up11-seg" role="group" aria-label="Размер ядра">
                  {KERNEL_SIZES.map((k) => (
                    <button key={k} type="button" aria-pressed={kernelSize === k} onClick={() => setKernelSize(k)}>
                      {k}×{k}
                    </button>
                  ))}
                </div>
                <span className="up11-kmeta">padding {pad} · выход 8×8</span>
              </div>
              <div className="up11-kgrid" style={{ '--n': kernelSize } as CSSProperties} role="group" aria-label={`Редактируемое ядро ${kernelSize}×${kernelSize}`}>
                {kernel.map((line, a) =>
                  line.map((v, b) => (
                    <input
                      key={`${kernelSize}-${a}-${b}`}
                      className="up11-kcell"
                      type="text"
                      inputMode="decimal"
                      aria-label={`K[${a},${b}]`}
                      title={`K[${a},${b}] = ${v} (от −2 до 2)`}
                      value={kDraft[`${kernelSize}-${a}-${b}`] ?? String(v)}
                      style={{ background: heatBackground(v, res.kernelBounds), color: heatInk(v, res.kernelBounds) }}
                      onFocus={(e) => e.currentTarget.select()}
                      onChange={(e) => changeKernel(a, b, e.target.value)}
                      onBlur={() => dropKernelDraft(`${kernelSize}-${a}-${b}`)}
                    />
                  )),
                )}
              </div>
              <small className="up11-note">
                Ядро кратно stride: 2×2 с padding 0 или 4×4 с padding 1 — обе дают ровно 8×8. Значения −2…2. Каждый вход p[i,j]
                раскладывает ядро в окно со сдвигом 2; перекрытия складываются, padding обрезает внешний край.
              </small>
            </section>
          </div>
        </section>

        {/* Четыре теплокарты */}
        <section className="panel up11-card up11-heatcard" aria-label="Сравнение четырёх способов upsampling">
          <div className="panel-head">
            <Grid3x3 size={19} aria-hidden="true" />
            <h2>Четыре способа: 4×4 → 8×8</h2>
            <span className="up11-pill">
              y[{r}, {c}] · {METHOD_META[method].short}
            </span>
          </div>
          <div className="up11-heatbody">
            <div className="up11-heatgrid">
              {METHOD_ORDER.map((id, idx) => (
                <article key={id} data-m={id} className={`up11-method${step === idx ? ' up11-on' : ''}`}>
                  <button
                    type="button"
                    className="up11-method-head"
                    aria-pressed={step === idx}
                    title={`Шаг ${idx + 1}: ${METHOD_META[id].title}`}
                    onClick={() => setStep(idx)}
                  >
                    <span className="up11-method-name">{METHOD_META[id].title}</span>
                    <code className="up11-method-code">{CARD_CODE[id](kernelSize, pad)}</code>
                  </button>
                  <HeatMap
                    values={res.outputs[id]}
                    bounds={res.bounds}
                    selected={sel}
                    onPick={(row, col) => pickCell(row, col, idx)}
                    ariaLabel={`Теплокарта ${METHOD_META[id].short}: 8×8`}
                  />
                  <div className="up11-method-foot">
                    <span>{footNote[id]}</span>
                  </div>
                </article>
              ))}
            </div>
            <div className="up11-heatfoot">
              <HeatLegend bounds={res.bounds} />
              <div className="up11-legend-marks" aria-hidden="true">
                <span>
                  <i className="up11-sw-sel" /> выбранный пиксель
                </span>
                <span>
                  <i className="up11-sw-mark" /> участвует во вкладе
                </span>
              </div>
            </div>
            <p className="up11-note">
              Все четыре карты нарисованы в одной цветовой шкале, поэтому светлые и тёмные клетки сравнимы напрямую. Клик по любой
              ячейке выбирает выходной пиксель y[r, c] и делает метод активным шагом; выбранная клетка обведена тёмным кольцом во всех
              четырёх картах.
            </p>
          </div>
        </section>

        {/* Шаги */}
        <section className="panel up11-stepbar" aria-label="Шаги по методам">
          <div className="up11-stepinfo">
            <span className="up11-stepbadge">Шаг {step + 1} из 4</span>
            <b>{METHOD_META[method].title}</b>
          </div>
          <div className="up11-stepbtns">
            <button
              type="button"
              className="up11-btn"
              onClick={() => setStep((s) => Math.max(0, s - 1))}
              disabled={step === 0}
              title="Предыдущий метод"
            >
              <StepBack size={15} aria-hidden="true" />
              Назад
            </button>
            <button
              type="button"
              className="up11-btn up11-btn-accent"
              onClick={() => setStep((s) => Math.min(METHOD_ORDER.length - 1, s + 1))}
              disabled={step === METHOD_ORDER.length - 1}
              title="Следующий метод"
            >
              Вперёд
              <StepForward size={15} aria-hidden="true" />
            </button>
            <button type="button" className="up11-btn" onClick={resetAll} title="Сбросить вход, ядро, выбранный пиксель и шаг">
              <RotateCcw size={14} aria-hidden="true" />
              Сброс
            </button>
          </div>
        </section>

        {/* Подстановка */}
        <section className="panel up11-card up11-calc" aria-label="Численная подстановка для выбранного пикселя">
          <div className="panel-head">
            <Sigma size={19} aria-hidden="true" />
            <h2>
              Подстановка для пикселя y[{r}, {c}]
            </h2>
            <span className="up11-pill">шаг {step + 1}: {METHOD_META[method].short}</span>
          </div>
          <div className="up11-calcbody">
            <div className="up11-calcs">
              {/* Nearest */}
              <article data-m="nearest" className={`up11-cc${step === 0 ? ' up11-on' : ''}`}>
                <button
                  type="button"
                  className="up11-cc-head"
                  aria-pressed={step === 0}
                  title="Шаг 1: Nearest"
                  onClick={() => setStep(0)}
                >
                  <span className="up11-cc-name">Nearest</span>
                  <span className="up11-cc-tag">{calcTags.nearest}</span>
                </button>
                <div className="up11-cc-body">
                  <div className="up11-calc-visual">
                    <MiniBlock caption="p · 4×4, вход">
                      <MiniHeat
                        values={res.pooled}
                        bounds={res.poolBounds}
                        marks={[`${nI},${nJ}`]}
                        dimUnmarked
                        ariaLabel="Вход p"
                        className="up11-pmini"
                      />
                    </MiniBlock>
                  </div>
                  <div className="up11-eq">
                    <b>
                      y[{r},{c}]
                    </b>{' '}
                    = p[⌊{r}/2⌋, ⌊{c}/2⌋] = p[{nI},{nJ}] = <b>{fmtNum(nVal)}</b>
                  </div>
                  <p className="up11-explain">
                    Nearest копирует один пиксель p в каждую клетку окна 2×2: строка r → ⌊r/2⌋, столбец c → ⌊c/2⌋. Карта 4×4 просто
                    растянута в 4 раза по площади — ступеньки видны, новых значений нет.
                  </p>
                </div>
              </article>

              {/* Bilinear */}
              <article data-m="bilinear" className={`up11-cc${step === 1 ? ' up11-on' : ''}`}>
                <button
                  type="button"
                  className="up11-cc-head"
                  aria-pressed={step === 1}
                  title="Шаг 2: Bilinear"
                  onClick={() => setStep(1)}
                >
                  <span className="up11-cc-name">Bilinear · align_corners=False</span>
                  <span className="up11-cc-tag">{calcTags.bilinear}</span>
                </button>
                <div className="up11-cc-body">
                  <div className="up11-calc-visual">
                    <MiniBlock caption="p · 4×4, соседи с весами">
                      <MiniHeat
                        values={res.pooled}
                        bounds={res.poolBounds}
                        marks={bilMarks}
                        dimUnmarked
                        ariaLabel="Соседи p"
                        className="up11-pmini"
                      />
                    </MiniBlock>
                  </div>
                  <div className="up11-eq up11-eq-axes">
                    <div>
                      строка: s<sub>r</sub> = max(0, 0.5·({r} + 0.5) − 0.5) = {fmtNum(br.raw, 3)} → s<sub>r</sub> = {fmtNum(br.src, 3)}; r₀ ={' '}
                      {br.i0}, r₁ = {br.i1}, λ<sub>r</sub> = {fmtNum(br.lam, 3)}
                    </div>
                    <div>
                      столбец: s<sub>c</sub> = max(0, 0.5·({c} + 0.5) − 0.5) = {fmtNum(bc.raw, 3)} → s<sub>c</sub> = {fmtNum(bc.src, 3)}; c₀ ={' '}
                      {bc.i0}, c₁ = {bc.i1}, λ<sub>c</sub> = {fmtNum(bc.lam, 3)}
                    </div>
                  </div>
                  <div className="up11-terms" aria-label="Слагаемые билинейной интерполяции">
                    {bil.terms.map((t) => {
                      const pv = res.pooled[t.i][t.j]
                      return (
                        <span key={`${t.i},${t.j}`} className="up11-term">
                          {fmtNum(t.w, 4)}·p[{t.i},{t.j}] = {fmtNum(t.w, 4)}·{fmtNum(pv)} = <b>{fmtNum(t.w * pv, 4)}</b>
                        </span>
                      )
                    })}
                  </div>
                  <div className="up11-eq up11-eq-final">
                    y[{r},{c}] = Σ w·p = {bil.terms.map((t) => fmtNum(t.w * res.pooled[t.i][t.j], 4)).join(' + ')} ={' '}
                    <b>{fmtNum(bil.value, 4)}</b>
                  </div>
                  <p className="up11-explain">
                    align_corners=False переводит выходную координату в дробную координату входа s = 0.5·(o + 0.5) − 0.5 (отрицательные
                    значения обрезаются нулём). По каждой оси берутся два соседа с весами (1 − λ) и λ; если на краю r₀ = r₁, веса
                    складываются в один. Переходы сглаживаются, но детали, потерянные MaxPool, не возвращаются.
                  </p>
                </div>
              </article>

              {/* MaxUnpool */}
              <article data-m="unpool" className={`up11-cc${step === 2 ? ' up11-on' : ''}`}>
                <button
                  type="button"
                  className="up11-cc-head"
                  aria-pressed={step === 2}
                  title="Шаг 3: MaxUnpool"
                  onClick={() => setStep(2)}
                >
                  <span className="up11-cc-name">MaxUnpool2d · индексы MaxPool</span>
                  <span className="up11-cc-tag">{calcTags.unpool}</span>
                </button>
                <div className="up11-cc-body">
                  <div className="up11-calc-visual">
                    <MiniBlock caption={`p · клетка (${u.i},${u.j})`}>
                      <MiniHeat
                        values={res.pooled}
                        bounds={res.poolBounds}
                        marks={[`${u.i},${u.j}`]}
                        dimUnmarked
                        ariaLabel="Вход p"
                        className="up11-pmini"
                      />
                    </MiniBlock>
                    <MiniBlock caption={`окно 2×2 блока (${u.i},${u.j})`}>
                      <MiniHeat
                        values={uWindow}
                        bounds={res.poolBounds}
                        marks={[uWinSel]}
                        ariaLabel="Окно 2×2 после MaxUnpool"
                        className="up11-wmini"
                      />
                    </MiniBlock>
                  </div>
                  {u.hit ? (
                    <div className="up11-eq">
                      <b>
                        y[{r},{c}]
                      </b>{' '}
                      = p[{u.i},{u.j}] = <b>{fmtNum(u.value)}</b> — сохранённый максимум окна 2×2. Индекс MaxPool: {u.savedIndex} →
                      позиция ({u.argRow}, {u.argCol}).
                    </div>
                  ) : (
                    <div className="up11-eq">
                      <b>
                        y[{r},{c}]
                      </b>{' '}
                      = <b>0</b> — максимум окна p[{u.i},{u.j}] = {fmtNum(uValue)} лежит в клетке ({u.argRow}, {u.argCol}) с индексом{' '}
                      {u.savedIndex}; выбранная клетка не он.
                    </div>
                  )}
                  <p className="up11-explain">
                    MaxUnpool2d не восстанавливает карту, а раскладывает {res.pooledCount} значений p обратно по сохранённым индексам
                    максимумов: в каждом окне 2×2 занята одна клетка, три другие — нули ({res.nonzeroUnpool} ненулевых из{' '}
                    {res.inputCount}). Поэтому после MaxUnpool2d в U-Net ставят обычную свёртку, которая заполняет пропуски.
                  </p>
                </div>
              </article>

              {/* ConvTranspose */}
              <article data-m="convtranspose" className={`up11-cc${step === 3 ? ' up11-on' : ''}`}>
                <button
                  type="button"
                  className="up11-cc-head"
                  aria-pressed={step === 3}
                  title="Шаг 4: ConvTranspose2d"
                  onClick={() => setStep(3)}
                >
                  <span className="up11-cc-name">
                    ConvTranspose2d · stride 2, ядро {kernelSize}×{kernelSize}, padding {pad}
                  </span>
                  <span className="up11-cc-tag">{calcTags.convtranspose}</span>
                </button>
                <div className="up11-cc-body">
                  <div className="up11-calc-visual">
                    <MiniBlock caption="p · 4×4, входы">
                      <MiniHeat
                        values={res.pooled}
                        bounds={res.poolBounds}
                        marks={pConvMarks}
                        dimUnmarked
                        ariaLabel="Входы p"
                        className="up11-pmini"
                      />
                    </MiniBlock>
                    <MiniBlock caption={`K · ${kernelSize}×${kernelSize}, веса`}>
                      <MiniHeat
                        values={kernel}
                        bounds={res.kernelBounds}
                        marks={kConvMarks}
                        dimUnmarked
                        ariaLabel="Ядро K"
                        className={`up11-kmini${kernelSize === 2 ? ' up11-kmini2' : ''}`}
                      />
                    </MiniBlock>
                  </div>
                  <div className="up11-terms" aria-label="Вклады в выбранный пиксель">
                    {ct.map((t) => (
                      <span key={`${t.i}-${t.j}-${t.a}-${t.b}`} className="up11-term">
                        p[{t.i},{t.j}]·K[{t.a},{t.b}] = {fmtNum(t.input)}·{fmtNum(t.weight, 4)} = <b>{fmtNum(t.contrib, 4)}</b>
                      </span>
                    ))}
                  </div>
                  <div className="up11-eq up11-eq-final">
                    y[{r},{c}] = Σ p·K = {ct.length > 0 ? ct.map((t) => fmtNum(t.contrib, 4)).join(' + ') : '0'} ={' '}
                    <b>{fmtNum(info.conv.value, 4)}</b>
                  </div>
                  <p className="up11-explain">
                    ConvTranspose2d идёт по каждому входу p[i,j] и раскладывает ядро K в окно со сдвигом stride = 2: вклад p[i,j]·K[a,b]
                    попадает в y[2i − padding + a, 2j − padding + b]. В выбранную клетку{' '}
                    {ct.length === 1 ? 'попадает 1 вклад' : `попадает ${plural(ct.length, 'вклад', 'вклада', 'вкладов')}`}; они
                    складываются. Ядро обучаемое — узор может стать контрастнее, но о деталях, потерянных внутри окон 2×2, карта p ничего
                    не знает.
                  </p>
                </div>
              </article>
            </div>

            <p className="up11-story">
              <Lightbulb size={15} aria-hidden="true" />
              <span>
                Во всех четырёх картах обведена одна и та же клетка y[{r}, {c}]. Фиолетовая рамка в мини-сетках показывает, какие
                именно входы p (или клетки ядра K) дают вклад в выбранный пиксель; бледные клетки в расчёт не входят. Клик по заголовку
                карточки или по числу в баннере переключает шаг.
              </span>
            </p>
          </div>
        </section>

        {/* U-Net */}
        <section className="panel up11-card up11-unet" aria-label="Принцип U-Net и skip-связи">
          <div className="panel-head">
            <Workflow size={19} aria-hidden="true" />
            <h2>U-Net: зачем skip-связи</h2>
            <span className="up11-pill">сжатие ×2 → подъём ×2 → concat</span>
          </div>
          <div className="up11-unetbody">
            <div className="up11-svgwrap">
              <UNetDiagram />
            </div>
            <div className="up11-unetlive">
              <div className="up11-unetgrp">
                <MiniBlock caption={`E · 8×8; обведены ${res.pooledCount} максимумов`}>
                  <MiniHeat
                    values={res.input}
                    bounds={res.poolBounds}
                    marks={argmaxMarks}
                    ariaLabel="Карта энкодера E с обведёнными максимумами окон"
                    showValues={false}
                    className="up11-umini"
                  />
                </MiniBlock>
                <span className="up11-arrowtxt" aria-hidden="true">
                  MaxPool 2×2 →
                </span>
                <MiniBlock caption="p · 4×4 — 16 значений">
                  <MiniHeat values={res.pooled} bounds={res.poolBounds} ariaLabel="Карта p после MaxPool" className="up11-umini" />
                </MiniBlock>
                <span className="up11-arrowtxt" aria-hidden="true">
                  MaxUnpool →
                </span>
                <MiniBlock caption={`${res.nonzeroUnpool} ненулевых из ${res.inputCount}`}>
                  <MiniHeat
                    values={res.outputs.unpool}
                    bounds={res.poolBounds}
                    ariaLabel="Карта после MaxUnpool"
                    showValues={false}
                    className="up11-umini"
                  />
                </MiniBlock>
              </div>
              <ul className="up11-unetnotes">
                <li>
                  <b>MaxPool теряет детали.</b> Из {res.inputCount} значений E в p остаётся {res.pooledCount} максимумов — по одному на
                  окно 2×2. Остальные {res.inputCount - res.pooledCount} значений исчезают навсегда.
                </li>
                <li>
                  <b>Upsampling меняет только размер.</b> Nearest дублирует p, bilinear смешивает соседей, MaxUnpool возвращает{' '}
                  {res.nonzeroUnpool} ненулевых клеток из {res.inputCount}, ConvTranspose2d раскладывает p ядром. Ни один способ не знает,
                  что было в E кроме максимумов окон.
                </li>
                <li>
                  <b>Skip-связь возвращает детали.</b> Карта энкодера E (8×8) копируется в декодер и конкатенируется по каналам с
                  поднятой картой: [up(p); E]. Следующая свёртка снова видит, где внутри каждого окна 2×2 проходила граница.
                </li>
              </ul>
            </div>
          </div>
        </section>

        {/* Python */}
        <details className="panel up11-card up11-code">
          <summary className="up11-code-summary">
            <span className="up11-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · torch для текущих значений
            </span>
            <button
              type="button"
              className="up11-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), FILENAME)
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="up11-code-chevron" aria-hidden="true" />
          </summary>
          <div className="up11-code-body">
            <p className="up11-note">
              Автономный скрипт: подставляет текущий вход 8×8, ядро {kernelSize}×{kernelSize} (padding {pad}) и выбранный пиксель y[{r},{' '}
              {c}], вручную повторяет MaxPool, nearest, bilinear (align_corners=False), MaxUnpool2d и ConvTranspose2d, сверяет каждый
              результат с PyTorch через <code>assert</code> и печатает те же карты и подстановку. Запуск из папки ML Studio:{' '}
              <code>{'.venv-nn\\Scripts\\python.exe ' + FILENAME}</code>
            </p>
            <pre className="up11-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>

      <p className="up11-source">
        <Info size={14} aria-hidden="true" />
        <span>
          По материалам L11 «Сегментация и детектирование»: интерполяция и nn.Upsample, MaxUnpooling, Transposed convolution (stride,
          padding, ядро кратно stride) и U-Net со skip-связями. Вход 8×8 → MaxPool 2×2 → p 4×4 → выход 8×8 у всех четырёх методов
          одинаковый; индексация с 0, как в PyTorch.
        </span>
      </p>
    </div>
  )
}
