import { useMemo, useState, type CSSProperties } from 'react'
import {
  BookOpen,
  Brush,
  ChevronDown,
  CircleCheck,
  Code2,
  Download,
  Eraser,
  Grid3x3,
  Image as ImageIcon,
  Info,
  Layers,
  Maximize2,
  MousePointer2,
  RotateCcw,
  ScanSearch,
  Sigma,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { download } from './api'
import {
  BRUSH_P,
  buildPython,
  computeSeg,
  EPS,
  fmt,
  getPreset,
  PRESETS,
  THRESHOLD_STEPS,
  TYPE_MEANING,
  type PresetId,
  type Tool,
} from './segmentationMath'
import { MaskGrid, type GridKind } from './SegmentationViews'
import './segmentation.css'

/* Подстановка BCE для одной ячейки: t — эталон 0/1, v — вероятность 0..1. */
function bceCellExpr(t: number, v: number): string {
  const low = v <= EPS
  const high = v >= 1 - EPS
  if (t === 1) {
    if (high) return '−ln(1 − ε), p → 1 − ε'
    if (low) return '−ln ε, p → ε'
    return `−ln ${fmt(v, 2)}`
  }
  if (high) return '−ln ε, p → 1 − ε'
  if (low) return '−ln(1 − ε), p → ε'
  return `−ln(1 − ${fmt(v, 2)})`
}

export default function Segmentation() {
  const [presetId, setPresetId] = useState<PresetId>('l11')
  const base = getPreset(presetId)
  const { rows, cols } = base

  const [y, setY] = useState<number[]>(() => [...base.y])
  const [p, setP] = useState<number[]>(() => [...base.p])
  const [threshold, setThreshold] = useState(0.5)
  const [tool, setTool] = useState<Tool>('select')
  const [edited, setEdited] = useState(false)
  const [sel, setSel] = useState(base.cell)

  const res = useMemo(() => computeSeg(y, p, threshold), [y, p, threshold])
  const safeSel = Math.min(Math.max(sel, 0), res.n - 1)
  const selRow = Math.floor(safeSel / cols) + 1
  const selCol = (safeSel % cols) + 1
  const selType = res.cells[safeSel]
  const selY = y[safeSel]
  const selP = p[safeSel]
  const selM = res.pred[safeSel]
  const thrTxt = fmt(threshold, 2)
  const precTxt = res.precisionDefined ? fmt(res.precision) : '—'
  const recTxt = res.recallDefined ? fmt(res.recall) : '—'
  const presetLabel = edited ? `${base.name} · изменён` : base.name
  const selMeaning = TYPE_MEANING[selType]

  const pyCode = useMemo(
    () => buildPython(y, p, rows, cols, threshold, safeSel),
    [y, p, rows, cols, threshold, safeSel],
  )

  const sweep = useMemo(() => {
    const list = Array.from(new Set([...THRESHOLD_STEPS, Number(threshold.toFixed(2))])).sort((a, b) => a - b)
    return list.map((t) => ({ t, r: computeSeg(y, p, t) }))
  }, [y, p, threshold])

  /* ---------- Действия ---------- */

  const choosePreset = (id: PresetId) => {
    const pr = getPreset(id)
    setPresetId(id)
    setY([...pr.y])
    setP([...pr.p])
    setThreshold(0.5)
    setTool('select')
    setSel(pr.cell)
    setEdited(false)
  }

  const resetAll = () => {
    choosePreset(presetId)
  }

  const paint = (kind: GridKind, index: number, value: number) => {
    if (kind !== 'gt' && kind !== 'conf') return
    const current = kind === 'gt' ? y[index] : p[index]
    if (current === value) return
    if (kind === 'gt') setY((prev) => prev.map((v, i) => (i === index ? value : v)))
    else setP((prev) => prev.map((v, i) => (i === index ? value : v)))
    setEdited(true)
  }

  /* ---------- Тексты ---------- */

  const toolNote =
    tool === 'select'
      ? 'Клик или касание по любой сетке выбирает ячейку: её значения и вклад в метрики показываются ниже.'
      : tool === 'brush'
        ? 'Кисть по «Эталон y» ставит y = 1, по «Уверенность p» — p = 0.90 (уверенный объект).'
        : 'Ластик по «Эталон y» ставит y = 0, по «Уверенность p» — p = 0.00 (уверенный фон).'

  let insight: string
  if (res.masksEmpty) {
    insight = `При θ = ${thrTxt} обе бинарные маски пусты: TP = FP = FN = 0. Поэтому IoU и Dice дают 0/0 → 1 по соглашению, а precision и recall не определены (—). По вероятностям без порога: soft IoU = ${fmt(res.softIou)}, Jaccard loss = ${fmt(res.jaccardLoss)}, BCE = ${fmt(res.bce, 4)}.`
  } else if (res.fp === 0 && res.fn === 0) {
    insight = `При θ = ${thrTxt} прогноз совпал с эталоном: TP = ${res.tp}, FP = FN = 0, IoU = Dice = 1.000. `
    insight +=
      res.jaccardLoss > 1e-9
        ? `Но вероятности не идеальны (не равны ровно 0 и 1): soft IoU = ${fmt(res.softIou)}, Jaccard loss = ${fmt(res.jaccardLoss)}, soft Dice = ${fmt(res.softDice)}, BCE = ${fmt(res.bce, 4)} — region-based потери штрафуют за неуверенность.`
        : `Вероятности тоже идеальны: soft IoU = 1.000, Jaccard loss = 0.000, BCE = ${fmt(res.bce, 4)}.`
  } else {
    insight = `При θ = ${thrTxt}: TP = ${res.tp}, FP = ${res.fp}, FN = ${res.fn}, TN = ${res.tn}; IoU = ${fmt(res.iou)}, Dice = ${fmt(res.dice)}, precision = ${precTxt}, recall = ${recTxt}. Без порога, по вероятностям: soft IoU = ${fmt(res.softIou)}, Jaccard loss = ${fmt(res.jaccardLoss)}, soft Dice = ${fmt(res.softDice)}, BCE = ${fmt(res.bce, 4)}.`
  }

  const zeroNow: string[] = []
  if (res.masksEmpty) zeroNow.push('обе бинарные маски пусты → IoU и Dice = 0/0 → 1')
  if (!res.precisionDefined) zeroNow.push('TP + FP = 0 → precision не определено (—)')
  if (!res.recallDefined) zeroNow.push('TP + FN = 0 → recall не определено (—)')
  if (res.softUnionZero) zeroNow.push('Σp + Σy = 0 → soft IoU и soft Dice = 0/0 → 1')

  const gridProps = {
    rows,
    cols,
    y,
    p,
    pred: res.pred,
    cells: res.cells,
    threshold,
    selected: safeSel,
    tool,
    onSelect: (idx: number) => setSel(idx),
  }

  return (
    <div className="seg11">
      <div className="seg11-head">
        <div>
          <h1>
            Сегментация: маски и метрики <span className="badge">L11 · Сегментация и детекция</span>
          </h1>
          <p className="seg11-lead">
            Эталон y и уверенности p заданы вручную: выберите пример, нарисуйте маски кистью или ластиком и подвиньте порог θ.
            Четыре сетки показывают эталон, уверенности, бинарный прогноз и ошибки TP/FP/FN/TN, а ниже те же числа подставляются в
            IoU, Dice, precision/recall, soft Dice, Jaccard loss и BCE. Это не обучение модели — только ручной расчёт.
          </p>
          <div className="seg11-terms">
            <span>Термины:</span>
            <a href="#course/glossary/segmentation">семантическая сегментация</a>
            <a href="#course/glossary/detection">детекция</a>
          </div>
        </div>
        <div className="seg11-links" role="navigation" aria-label="Разделы лаборатории L11">
          <a className="secondary" href="#lab/l11/detection">
            <ScanSearch size={16} aria-hidden="true" />
            Рамки и NMS
          </a>
          <a className="secondary" href="#lab/l11/upsampling">
            <Maximize2 size={16} aria-hidden="true" />
            Увеличение карт
          </a>
          <a className="secondary" href="#lab/l11/photo">
            <ImageIcon size={16} aria-hidden="true" />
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
      <section className="seg11-insight" aria-label="Главный результат текущих масок">
        <div className="seg11-insight-top">
          <span className="seg11-kicker">
            <Sparkles size={14} aria-hidden="true" />
            {presetLabel} · θ = {thrTxt} · ручной ввод, без обучения
          </span>
          <p className="seg11-insight-text">{insight}</p>
        </div>
        <div className="seg11-cards">
          <div className="seg11-ic seg11-ic-iou" title="IoU при текущем пороге: TP / (TP + FP + FN)">
            <span className="seg11-ic-name">IoU</span>
            <b>{fmt(res.iou)}</b>
            <small>{res.masksEmpty ? '0/0 → 1 · обе маски пусты' : 'TP / (TP + FP + FN)'}</small>
          </div>
          <div className="seg11-ic seg11-ic-dice" title="Dice = F1 при текущем пороге: 2TP / (2TP + FP + FN)">
            <span className="seg11-ic-name">Dice · F1</span>
            <b>{fmt(res.dice)}</b>
            <small>2TP / (2TP + FP + FN)</small>
          </div>
          <div className="seg11-ic seg11-ic-softdice" title="Soft Dice по вероятностям p, без порога">
            <span className="seg11-ic-name">Soft Dice</span>
            <b>{fmt(res.softDice)}</b>
            <small>2Σp·y / (Σp + Σy), без порога</small>
          </div>
          <div className="seg11-ic seg11-ic-jaccard" title="Jaccard loss = 1 − soft IoU по вероятностям p">
            <span className="seg11-ic-name">Jaccard loss</span>
            <b>{fmt(res.jaccardLoss)}</b>
            <small>1 − soft IoU, по p</small>
          </div>
          <div className="seg11-ic seg11-ic-bce" title="BCE по вероятностям p, среднее по пикселям">
            <span className="seg11-ic-name">BCE</span>
            <b>{fmt(res.bce, 4)}</b>
            <small>среднее по N = {res.n} px</small>
          </div>
        </div>
      </section>

      <div className="seg11-layout">
        {/* Настройки */}
        <section className="panel seg11-card seg11-side" aria-label="Настройки масок и порога">
          <div className="panel-head">
            <SlidersHorizontal size={19} aria-hidden="true" />
            <h2>Настройки</h2>
            <button
              type="button"
              className="icon"
              title="Сбросить пример и порог"
              aria-label="Сбросить пример и порог"
              onClick={resetAll}
            >
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="seg11-sidebody">
            <section className="seg11-field">
              <div className="seg11-field-head">
                <span className="seg11-label">Пример</span>
                <span className="seg11-count">
                  {rows}×{cols}
                </span>
              </div>
              <div className="seg11-chips" role="group" aria-label="Примеры масок">
                {PRESETS.map((pr) => (
                  <button key={pr.id} type="button" aria-pressed={presetId === pr.id} onClick={() => choosePreset(pr.id)}>
                    {pr.name}
                  </button>
                ))}
              </div>
              <small className="seg11-note">
                {base.hint}
                {edited && ' Вы изменили маски вручную — кнопка сброса вернёт исходный пример.'}
              </small>
            </section>

            <section className="seg11-field">
              <span className="seg11-label">Инструмент</span>
              <div className="seg11-seg" role="group" aria-label="Инструмент для работы с сеткой">
                <button type="button" aria-pressed={tool === 'select'} onClick={() => setTool('select')}>
                  <MousePointer2 aria-hidden="true" />
                  Выбор
                </button>
                <button type="button" aria-pressed={tool === 'brush'} onClick={() => setTool('brush')}>
                  <Brush aria-hidden="true" />
                  Кисть
                </button>
                <button type="button" aria-pressed={tool === 'eraser'} onClick={() => setTool('eraser')}>
                  <Eraser aria-hidden="true" />
                  Ластик
                </button>
              </div>
              <small className="seg11-note">{toolNote}</small>
            </section>

            <section className="seg11-field">
              <div className="seg11-field-head">
                <span className="seg11-label">Порог вероятности θ</span>
                <span className="seg11-count">p ≥ θ → 1</span>
              </div>
              <div className="seg11-slider-row">
                <input
                  className="seg11-slider"
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={threshold}
                  aria-label="Порог вероятности θ"
                  style={{ '--p': `${threshold * 100}%` } as CSSProperties}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                />
                <b>{thrTxt}</b>
              </div>
              <div className="seg11-thr-chips" role="group" aria-label="Быстрый выбор порога">
                {THRESHOLD_STEPS.map((v) => (
                  <button
                    key={v}
                    type="button"
                    aria-pressed={Math.abs(threshold - v) < 1e-9}
                    onClick={() => setThreshold(v)}
                  >
                    {fmt(v, 2)}
                  </button>
                ))}
              </div>
              <small className="seg11-note">
                Пиксель считается объектом, если p не меньше θ. Порог меняет бинарную маску M и счётчики TP/FP/FN/TN; soft-оценки и BCE
                от порога не зависят.
              </small>
            </section>

            <div className="seg11-tip">
              <Info size={15} aria-hidden="true" />
              <span>
                <b>Это не обучение модели.</b> Маски y и вероятности p заданы вручную: готовым примером или кистью. Мы только считаем
                метрики и потери — веса нейросети не меняются.
              </span>
            </div>

            <button type="button" className="seg11-reset" onClick={resetAll}>
              <RotateCcw size={15} aria-hidden="true" />
              Сбросить пример и порог
            </button>
          </div>
        </section>

        {/* Сетки */}
        <section className="panel seg11-card seg11-canvas" aria-label="Сетки эталона, уверенности, прогноза и ошибок">
          <div className="panel-head">
            <Grid3x3 size={19} aria-hidden="true" />
            <h2>Маски и ошибки на сетке</h2>
            <span className="seg11-pill">
              θ = {thrTxt} · M = 1: {res.posPred} из {res.n} px
            </span>
          </div>
          <div className="seg11-canvasbody">
            <div className="seg11-grids">
              <article className="seg11-gcard">
                <div className="seg11-ghead">
                  <span className="seg11-gtitle">
                    <i className="seg11-gdot seg11-gdot-gt" aria-hidden="true" />
                    Эталон y
                  </span>
                  <span className="seg11-gmeta">объект: {res.posGt} px</span>
                </div>
                <MaskGrid
                  {...gridProps}
                  kind="gt"
                  onPaint={(idx, value) => paint('gt', idx, value)}
                  brushValue={1}
                  eraseValue={0}
                />
                <div className="seg11-gfoot">1 — объект, 0 — фон. Рисуется кистью и ластиком.</div>
              </article>

              <article className="seg11-gcard">
                <div className="seg11-ghead">
                  <span className="seg11-gtitle">
                    <i className="seg11-gdot seg11-gdot-p" aria-hidden="true" />
                    Уверенность p
                  </span>
                  <span className="seg11-gmeta">Σp = {fmt(res.sumP, 2)}</span>
                </div>
                <MaskGrid
                  {...gridProps}
                  kind="conf"
                  onPaint={(idx, value) => paint('conf', idx, value)}
                  brushValue={BRUSH_P}
                  eraseValue={0}
                />
                <div className="seg11-gfoot seg11-pgradwrap" aria-hidden="true">
                  <span>p = 0</span>
                  <i className="seg11-pgrad" />
                  <span>p = 1</span>
                </div>
              </article>

              <article className="seg11-gcard">
                <div className="seg11-ghead">
                  <span className="seg11-gtitle">
                    <i className="seg11-gdot seg11-gdot-pred" aria-hidden="true" />
                    Прогноз M
                  </span>
                  <span className="seg11-gmeta">объект: {res.posPred} px</span>
                </div>
                <MaskGrid {...gridProps} kind="pred" />
                <div className="seg11-gfoot">M = 1, если p ≥ {thrTxt}; иначе 0. Только чтение.</div>
              </article>

              <article className="seg11-gcard">
                <div className="seg11-ghead">
                  <span className="seg11-gtitle">
                    <i className="seg11-gdot seg11-gdot-ov" aria-hidden="true" />
                    Наложение ошибок
                  </span>
                  <span className="seg11-gmeta">всего {res.n} px</span>
                </div>
                <MaskGrid {...gridProps} kind="overlay" />
                <div className="seg11-gfoot seg11-counts">
                  <span className="seg11-cnt seg11-cnt-tp">TP {res.tp}</span>
                  <span className="seg11-cnt seg11-cnt-fp">FP {res.fp}</span>
                  <span className="seg11-cnt seg11-cnt-fn">FN {res.fn}</span>
                  <span className="seg11-cnt seg11-cnt-tn">TN {res.tn}</span>
                </div>
              </article>
            </div>

            <div className="seg11-readout" aria-live="polite">
              <span className="seg11-readout-title">
                Ячейка ({selRow}, {selCol})
              </span>
              <span className="seg11-rc">y = {selY}</span>
              <span className="seg11-rc">p = {fmt(selP, 2)}</span>
              <span className="seg11-rc">
                M = {selM} при θ = {thrTxt}
              </span>
              <span className={`seg11-rc seg11-rc-${selType.toLowerCase()}`}>{selType}</span>
              <span className="seg11-rc seg11-rc-meaning">{selMeaning}</span>
              <span className="seg11-rc">вклад в BCE: {fmt(res.terms[safeSel], 4)}</span>
            </div>

            <p className="seg11-note">
              Клик или касание по ячейке выбирает её во всех четырёх сетках. Кисть и ластик работают на сетках «Эталон y» (1 / 0) и
              «Уверенность p» (p = 0.90 / 0.00); «Прогноз M» и «Наложение ошибок» доступны только для выбора ячеек.
            </p>
          </div>
        </section>

        {/* Подстановка */}
        <section className="panel seg11-card seg11-calc" aria-label="Подстановка метрик и потерь">
          <div className="panel-head">
            <Sigma size={19} aria-hidden="true" />
            <h2>Подстановка: метрики и потери</h2>
            <span className="seg11-pill">
              θ = {thrTxt} · N = {res.n}
            </span>
          </div>
          <div className="seg11-calcbody">
            <div className="seg11-eq seg11-eq-sel">
              <b>
                Ячейка ({selRow}, {selCol}):
              </b>{' '}
              y = {selY}, p = {fmt(selP, 2)}, M = {selM} при θ = {thrTxt} → <b>{selType}</b> — {selMeaning}. Вклад в BCE:{' '}
              {bceCellExpr(selY, selP)} = <b>{fmt(res.terms[safeSel], 4)}</b>.
            </div>

            <div className="seg11-calcgrid">
              <div className="seg11-cmwrap">
                <table className="seg11-cm" aria-label="Матрица ошибок: строки — эталон y, столбцы — прогноз M">
                  <thead>
                    <tr>
                      <th scope="col">y ↓ / M →</th>
                      <th scope="col">M = 0</th>
                      <th scope="col">M = 1</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <th scope="row">y = 0</th>
                      <td className={`seg11-cm-tn${selType === 'TN' ? ' seg11-cm-hi' : ''}`}>
                        <span>TN</span>
                        <b>{res.tn}</b>
                      </td>
                      <td className={`seg11-cm-fp${selType === 'FP' ? ' seg11-cm-hi' : ''}`}>
                        <span>FP</span>
                        <b>{res.fp}</b>
                      </td>
                    </tr>
                    <tr>
                      <th scope="row">y = 1</th>
                      <td className={`seg11-cm-fn${selType === 'FN' ? ' seg11-cm-hi' : ''}`}>
                        <span>FN</span>
                        <b>{res.fn}</b>
                      </td>
                      <td className={`seg11-cm-tp${selType === 'TP' ? ' seg11-cm-hi' : ''}`}>
                        <span>TP</span>
                        <b>{res.tp}</b>
                      </td>
                    </tr>
                  </tbody>
                </table>
                <p className="seg11-note">
                  Как <code>confusion_matrix(y, M, labels=[0, 1])</code>. Подсвечена четверть выбранной ячейки ({selType}).
                </p>
              </div>

              <div className="seg11-eqs">
                <div className="seg11-eq">
                  <span className="seg11-eqname">IoU</span> (коэффициент Жаккарда) = TP / (TP + FP + FN) ={' '}
                  {res.iouZero ? (
                    <>
                      0 / 0 → <b>1.000</b> <span className="seg11-eqnote">(обе маски пусты — соглашение)</span>
                    </>
                  ) : (
                    <>
                      {res.tp} / ({res.tp} + {res.fp} + {res.fn}) = {res.tp} / {res.tp + res.fp + res.fn} = <b>{fmt(res.iou)}</b>
                    </>
                  )}
                </div>
                <div className="seg11-eq">
                  <span className="seg11-eqname">Dice</span> = 2TP / (2TP + FP + FN) ={' '}
                  {res.diceZero ? (
                    <>
                      0 / 0 → <b>1.000</b> <span className="seg11-eqnote">(обе маски пусты — соглашение)</span>
                    </>
                  ) : (
                    <>
                      {2 * res.tp} / ({2 * res.tp} + {res.fp} + {res.fn}) = {2 * res.tp} / {2 * res.tp + res.fp + res.fn} ={' '}
                      <b>{fmt(res.dice)}</b>
                    </>
                  )}
                  <span className="seg11-eqnote"> · Dice = F1 = 2·IoU / (1 + IoU) ≥ IoU: IoU строже штрафует за ошибки</span>
                </div>
                <div className="seg11-eq">
                  <span className="seg11-eqname">Precision</span> = TP / (TP + FP) ={' '}
                  {res.precisionDefined ? (
                    <>
                      {res.tp} / ({res.tp} + {res.fp}) = {res.tp} / {res.tp + res.fp} = <b>{fmt(res.precision)}</b>
                    </>
                  ) : (
                    <>
                      0 / 0 <span className="seg11-eqnote">— не определено: модель не предсказала ни одного объекта (в коде 0)</span>
                    </>
                  )}
                  <span className="seg11-eqnote"> · точность: доля верных среди предсказанных пикселей объекта</span>
                </div>
                <div className="seg11-eq">
                  <span className="seg11-eqname">Recall</span> = TP / (TP + FN) ={' '}
                  {res.recallDefined ? (
                    <>
                      {res.tp} / ({res.tp} + {res.fn}) = {res.tp} / {res.tp + res.fn} = <b>{fmt(res.recall)}</b>
                    </>
                  ) : (
                    <>
                      0 / 0 <span className="seg11-eqnote">— не определено: в эталоне нет объекта (в коде 0)</span>
                    </>
                  )}
                  <span className="seg11-eqnote"> · полнота: доля найденных пикселей объекта</span>
                </div>
              </div>
            </div>

            <div className="seg11-sweep">
              <div className="seg11-sweep-head">
                <span className="seg11-subhead">Влияние порога θ</span>
                <span className="seg11-eqnote">нажмите на значение θ в строке, чтобы применить его</span>
              </div>
              <div className="seg11-sweepwrap">
                <table className="seg11-sweeptable" aria-label="Метрики при разных порогах">
                  <thead>
                    <tr>
                      <th scope="col">θ</th>
                      <th scope="col">M = 1, px</th>
                      <th scope="col">TP</th>
                      <th scope="col">FP</th>
                      <th scope="col">FN</th>
                      <th scope="col">IoU</th>
                      <th scope="col">Precision</th>
                      <th scope="col">Recall</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sweep.map(({ t, r }) => {
                      const cur = Math.abs(t - threshold) < 1e-9
                      return (
                        <tr key={t} className={cur ? 'seg11-sweep-cur' : ''}>
                          <td>
                            <button
                              type="button"
                              aria-pressed={cur}
                              title={`Применить порог θ = ${fmt(t, 2)}`}
                              onClick={() => setThreshold(t)}
                            >
                              {fmt(t, 2)}
                            </button>
                          </td>
                          <td>{r.posPred}</td>
                          <td>{r.tp}</td>
                          <td>{r.fp}</td>
                          <td>{r.fn}</td>
                          <td>
                            <b>{fmt(r.iou)}</b>
                          </td>
                          <td title={r.precisionDefined ? undefined : 'TP + FP = 0: precision не определено'}>
                            {r.precisionDefined ? fmt(r.precision) : '—'}
                          </td>
                          <td title={r.recallDefined ? undefined : 'TP + FN = 0: recall не определено'}>
                            {r.recallDefined ? fmt(r.recall) : '—'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <p className="seg11-note">
                Порог меняет только бинарную маску M и счётчики TP/FP/FN/TN. Чем ниже θ, тем больше пикселей признано объектом (обычно
                выше recall, но больше FP); чем выше θ — тем строже прогноз (обычно выше precision, но больше FN). Soft IoU, Jaccard loss,
                soft Dice и BCE от θ не зависят.
              </p>
            </div>

            <div className="seg11-eqgroup">
              <div className="seg11-subhead">
                Region-based loss: soft-оценки по вероятностям p{' '}
                <span className="seg11-eqnote">— без порога, дифференцируемы по p</span>
              </div>
              <div className="seg11-eq seg11-eq-soft">
                |A ∩ B| = Σ p·y = <b>{fmt(res.inter)}</b> · |A| = Σ p = <b>{fmt(res.sumP)}</b> · |B| = Σ y ={' '}
                <b>{fmt(res.sumY)}</b>
              </div>
              <div className="seg11-eq seg11-eq-soft">
                <span className="seg11-eqname">Soft IoU</span> = |A ∩ B| / (|A| + |B| − |A ∩ B|) ={' '}
                {res.softUnionZero ? (
                  <>
                    0 / 0 → <b>1.000</b> <span className="seg11-eqnote">(Σp = Σy = 0 — обе маски пусты)</span>
                  </>
                ) : (
                  <>
                    {fmt(res.inter)} / ({fmt(res.sumP)} + {fmt(res.sumY)} − {fmt(res.inter)}) = {fmt(res.inter)} / {fmt(res.softUnion)} ={' '}
                    <b>{fmt(res.softIou)}</b>
                  </>
                )}
                <span className="seg11-eqnote">
                  {' '}
                  · Jaccard loss = 1 − soft IoU = 1 − {fmt(res.softIou)} = <b>{fmt(res.jaccardLoss)}</b>
                </span>
              </div>
              <div className="seg11-eq seg11-eq-soft">
                <span className="seg11-eqname">Soft Dice</span> = 2·|A ∩ B| / (|A| + |B|) ={' '}
                {res.softDiceZero ? (
                  <>
                    0 / 0 → <b>1.000</b> <span className="seg11-eqnote">(Σp + Σy = 0)</span>
                  </>
                ) : (
                  <>
                    {fmt(2 * res.inter)} / ({fmt(res.sumP)} + {fmt(res.sumY)}) = {fmt(2 * res.inter)} / {fmt(res.sumP + res.sumY)} ={' '}
                    <b>{fmt(res.softDice)}</b>
                  </>
                )}
                <span className="seg11-eqnote">
                  {' '}
                  · Dice loss = 1 − soft Dice = 1 − {fmt(res.softDice)} = <b>{fmt(res.diceLoss)}</b>
                </span>
              </div>
            </div>

            <div className="seg11-eqgroup">
              <div className="seg11-subhead">
                Distribution-based loss: BCE по вероятностям p <span className="seg11-eqnote">— среднее по пикселям</span>
              </div>
              <div className="seg11-eq seg11-eq-bce">
                <span className="seg11-eqname">BCE</span> = −(1/N) · Σ [y·ln p + (1 − y)·ln(1 − p)] = (1/{res.n}) ·{' '}
                {fmt(res.bceSum, 4)} = <b>{fmt(res.bce, 4)}</b>
                <span className="seg11-eqnote">
                  {' '}
                  · p клиппится в [ε, 1 − ε], ε = 1e-7: иначе при p = 0 и y = 1 или p = 1 и y = 0 получаем ln 0 = −∞. BCEWithLogitsLoss
                  применяет сигмоиду сам, BCELoss ждёт уже вероятности p.
                </span>
              </div>
            </div>

            <div className="seg11-zero">
              <Info size={15} aria-hidden="true" />
              <div>
                <b>Нулевые знаменатели.</b> IoU и Dice дают 0/0, только если пусты обе маски: по соглашению считаем 0/0 = 1 (полное
                совпадение). Precision даёт 0/0, когда модель не предсказала ни одного объекта (TP + FP = 0); recall — когда в эталоне
                нет объекта (TP + FN = 0). Такие значения не определены: в интерфейсе показываем «—», а в Python-скрипте возвращаем 0.0.
                В sklearn <code>jaccard_score</code> на пустых масках вернёт 0 с предупреждением — фиксируйте соглашение явно.
                <div className="seg11-zero-now">
                  {zeroNow.length > 0
                    ? `Сейчас: ${zeroNow.join('; ')}.`
                    : 'Сейчас все знаменатели ненулевые — метрики определены однозначно.'}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Типы сегментации и Mask R-CNN */}
        <section className="panel seg11-card seg11-types" aria-label="Semantic, instance и panoptic сегментация; переход к Mask R-CNN">
          <div className="panel-head">
            <Layers size={19} aria-hidden="true" />
            <h2>От бинарной маски к реальным снимкам</h2>
            <span className="seg11-pill">semantic · instance · panoptic</span>
          </div>
          <div className="seg11-typesbody">
            <div className="seg11-tcards">
              <div className="seg11-tcard seg11-tc-sem">
                <b>
                  Semantic <small>семантическая</small>
                </b>
                <p>
                  Каждый пиксель получает один класс. Объекты одного класса не разделяются: две машины рядом — одна общая маска
                  «машина».
                </p>
                <span className="seg11-tcard-tag">пиксель → класс</span>
              </div>
              <div className="seg11-tcard seg11-tc-ins">
                <b>
                  Instance <small>по экземплярам</small>
                </b>
                <p>
                  Каждый объект получает отдельную маску и класс: две машины — две разные маски. Обычно строится поверх детекции рамок,
                  как Mask R-CNN.
                </p>
                <span className="seg11-tcard-tag">объект → маска + класс</span>
              </div>
              <div className="seg11-tcard seg11-tc-pan">
                <b>
                  Panoptic <small>всё изображение</small>
                </b>
                <p>
                  Объединяет оба подхода: считаемые объекты (things) — по экземплярам, фон (stuff: небо, дорога) — по классам, без
                  перекрытий.
                </p>
                <span className="seg11-tcard-tag">stuff + things</span>
              </div>
            </div>

            <div className="seg11-mrcnn">
              <div className="seg11-mrcnn-title">
                <ScanSearch size={16} aria-hidden="true" />
                Переход к реальным снимкам: Mask R-CNN
              </div>
              <ol className="seg11-steps">
                <li>
                  <b>Backbone + FPN</b> (обычно ResNet) строит многоуровневую карту признаков снимка.
                </li>
                <li>
                  <b>RPN</b> предлагает рамки-кандидаты и оценивает, есть ли в них объект.
                </li>
                <li>
                  <b>RoIAlign</b> вырезает признаки из каждой рамки, сохраняя точные координаты.
                </li>
                <li>
                  <b>Головы</b> предсказывают класс, уточняют рамку и строят свою бинарную маску (например, 28×28) внутри рамки — ту же
                  задачу, что и здесь, но для каждого объекта; голова маски использует сигмоиду и попиксельную BCE.
                </li>
                <li>
                  <b>Порог и NMS:</b> порог по вероятностям маски отделяет объект от фона, а NMS убирает дублирующиеся рамки.
                </li>
              </ol>
              <p className="seg11-note">
                На этой странице сетка {rows}×{cols}, один класс и ручные вероятности p: мы не обучаем сеть, а разбираем метрики. В Mask
                R-CNN признаки, рамки и маски считает обученная модель на реальном фото, а маска каждого объекта оценивается теми же
                IoU/Dice и soft-потерями.
              </p>
              <div className="seg11-typeslinks">
                <a href="#lab/l11/detection">Рамки и NMS</a>
                <a href="#lab/l11/upsampling">Увеличение карт (FPN)</a>
                <a href="#lab/l11/photo">Mask R-CNN</a>
              </div>
            </div>
          </div>
        </section>

        {/* Python */}
        <details className="panel seg11-card seg11-code">
          <summary className="seg11-code-summary">
            <span className="seg11-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · метрики для текущих масок
            </span>
            <button
              type="button"
              className="seg11-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L11-segmentation.py')
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="seg11-code-chevron" aria-hidden="true" />
          </summary>
          <div className="seg11-code-body">
            <p className="seg11-note">
              Автономный скрипт без зависимостей: подставляет текущие y, p, порог θ и выбранную ячейку, печатает матрицу ошибок, IoU,
              Dice, precision/recall, soft IoU, Jaccard loss, soft Dice, Dice loss и BCE с тем же клиппингом ε = 1e-7. Модель не
              обучается. Запуск из папки ML Studio: <code>.venv-nn\Scripts\python.exe L11-segmentation.py</code>
            </p>
            <pre className="seg11-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
