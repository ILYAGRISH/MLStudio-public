import { useState } from 'react'
import { Code2, FlaskConical } from 'lucide-react'
import './segmentationexercise.css'

type Seg11Box = { x1: number; y1: number; x2: number; y2: number }
type Seg11NmsBox = Seg11Box & { id: string; score: number }
type Seg11GtBox = Seg11Box & { id: string }
type Seg11PredBox = Seg11Box & { id: string; score: number }
type Seg11MaskReport = {
  kind: 'segmentation'
  task: 'mask-iou' | 'dice'
  height: number
  width: number
  gt: number[][]
  pred: number[][]
  code: string
}

export type SegmentationReport =
  | (Seg11MaskReport & { task: 'mask-iou' })
  | (Seg11MaskReport & { task: 'dice' })
  | {
      kind: 'segmentation'
      task: 'nms'
      iou_threshold: number
      width: number
      height: number
      boxes: Seg11NmsBox[]
      code: string
    }
  | {
      kind: 'segmentation'
      task: 'detection-recall'
      iou_threshold: number
      width: number
      height: number
      gt: Seg11GtBox[]
      predictions: Seg11PredBox[]
      code: string
    }

const seg11Ru = (value: number, digits = 2) =>
  Number.isFinite(value) ? value.toFixed(digits).replace('.', ',') : '—'

function seg11IoU(a: Seg11Box, b: Seg11Box) {
  const interX = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1))
  const interY = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1))
  const intersection = interX * interY
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1)
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1)
  const union = areaA + areaB - intersection
  return union > 0 ? intersection / union : 0
}

type Seg11MaskLayer = 'overlay' | 'gt' | 'pred'

function Seg11MaskGrid({
  report,
  layer,
  selected,
  select,
}: {
  report: Seg11MaskReport
  layer: Seg11MaskLayer
  selected: number | null
  select: (index: number) => void
}) {
  const { gt, pred, height, width } = report
  const rows = Math.max(height, gt.length, pred.length)
  const cols = Math.max(width, ...gt.map((row) => row.length), ...pred.map((row) => row.length))
  const cells = []
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const truth = Boolean(gt[r]?.[c])
      const guess = Boolean(pred[r]?.[c])
      let kind: 'tp' | 'fp' | 'fn' | 'tn' | 'gt' | 'pred' | 'none' = 'none'
      if (layer === 'gt') kind = truth ? 'gt' : 'none'
      else if (layer === 'pred') kind = guess ? 'pred' : 'none'
      else if (truth && guess) kind = 'tp'
      else if (guess) kind = 'fp'
      else if (truth) kind = 'fn'
      else kind = 'tn'
      const index = r * cols + c
      const meaning =
        kind === 'tp'
          ? 'в обеих масках'
          : kind === 'fp'
            ? 'только прогноз'
            : kind === 'fn' || kind === 'gt'
              ? 'только истина'
              : kind === 'pred'
                ? 'только прогноз'
                : kind === 'tn'
                  ? 'фон'
                  : 'пусто'
      cells.push(
        <button
          type="button"
          key={index}
          className={
            'seg11-cell' +
            (kind === 'none' ? ' seg11-cell-empty' : ` seg11-cell-${kind}`) +
            (selected === index ? ' seg11-cell-selected' : '')
          }
          aria-label={`Строка ${r + 1}, столбец ${c + 1}: ${meaning}`}
          aria-pressed={selected === index}
          onClick={() => select(index)}
        />,
      )
    }
  }
  return (
    <div
      className="seg11-mask-grid"
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      role="group"
      aria-label={`Сетка масок ${rows} на ${cols}`}
    >
      {cells}
    </div>
  )
}

function Seg11MaskView({
  report,
  mode,
}: {
  report: Seg11MaskReport
  mode: 'iou' | 'dice'
}) {
  const [layer, setLayer] = useState<Seg11MaskLayer>('overlay')
  const [showCounts, setShowCounts] = useState(false)
  const [selected, select] = useState<number | null>(null)
  const { gt, pred, height, width } = report
  const rows = Math.max(height, gt.length, pred.length)
  const cols = Math.max(width, ...gt.map((row) => row.length), ...pred.map((row) => row.length))
  let tp = 0
  let fp = 0
  let fn = 0
  let gtTotal = 0
  let predTotal = 0
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const truth = Boolean(gt[r]?.[c])
      const guess = Boolean(pred[r]?.[c])
      if (truth) gtTotal += 1
      if (guess) predTotal += 1
      if (truth && guess) tp += 1
      else if (guess) fp += 1
      else if (truth) fn += 1
    }
  }
  const selectedCell = (() => {
    if (selected === null) return null
    const r = Math.floor(selected / cols)
    const c = selected % cols
    const truth = Boolean(gt[r]?.[c])
    const guess = Boolean(pred[r]?.[c])
    const label = truth && guess
      ? 'пересечение TP — клетка есть в обеих масках'
      : truth
        ? 'FN — клетка есть только в истинной маске'
        : guess
          ? 'FP — клетка есть только в прогнозе'
          : 'фон — клетки нет ни в одной маске'
    return { r, c, label }
  })()
  const formula =
    mode === 'iou'
      ? 'IoU = |T ∩ P| / |T ∪ P| = TP / (TP + FP + FN) · 100%'
      : 'Dice = 2|A ∩ B| / (|A| + |B|) = 2·TP / (2·TP + FP + FN) · 100%'
  const goal = mode === 'iou' ? 'IoU' : 'Dice'
  return (
    <div className="seg11-view">
      <div className="seg11-formula">{formula}</div>
      <div className="seg11-switch" role="group" aria-label="Слой отображения масок">
        <button type="button" aria-pressed={layer === 'overlay'} onClick={() => setLayer('overlay')}>
          Наложение
        </button>
        <button type="button" aria-pressed={layer === 'gt'} onClick={() => setLayer('gt')}>
          Истина
        </button>
        <button type="button" aria-pressed={layer === 'pred'} onClick={() => setLayer('pred')}>
          Прогноз
        </button>
      </div>
      <div className="seg11-mask-layout">
        <div className="seg11-mask-wrap">
          <Seg11MaskGrid report={report} layer={layer} selected={selected} select={select} />
        </div>
        <div className="seg11-side">
          <div className="seg11-legend">
            <span>
              <i className="seg11-swatch seg11-swatch-tp" /> TP — в обеих масках
            </span>
            <span>
              <i className="seg11-swatch seg11-swatch-fn" /> истина / FN
            </span>
            <span>
              <i className="seg11-swatch seg11-swatch-fp" /> прогноз / FP
            </span>
            <span>
              <i className="seg11-swatch seg11-swatch-tn" /> фон
            </span>
          </div>
          <div className="seg11-detail seg11-detail-stack" aria-live="polite">
            <div>
              <small>Пикселей в истине</small>
              <b>{showCounts ? gtTotal : '?'}</b>
            </div>
            <div>
              <small>Пикселей в прогнозе</small>
              <b>{showCounts ? predTotal : '?'}</b>
            </div>
            <div>
              <small>Пересечение TP</small>
              <b>{showCounts ? tp : '?'}</b>
            </div>
            <div className="seg11-detail-goal">
              <small>{goal} в целых процентах</small>
              <b>? %</b>
            </div>
          </div>
          {selectedCell && (
            <div className="seg11-cell-info" aria-live="polite">
              <b>
                ({selectedCell.r + 1}; {selectedCell.c + 1})
              </b>{' '}
              {selectedCell.label}
            </div>
          )}
        </div>
      </div>
      <div className="seg11-actions">
        <button
          type="button"
          className="seg11-toggle"
          aria-pressed={showCounts}
          onClick={() => setShowCounts((value) => !value)}
        >
          {showCounts ? 'Скрыть подсчёт клеток' : 'Показать подсчёт клеток'}
        </button>
      </div>
      <p className="seg11-note">
        Голубые клетки относятся к истинной разметке, оранжевые — к прогнозу, а зелёные — к их
        пересечению. Нажмите на клетку, чтобы увидеть её тип. Для ответа посчитайте TP, FP и FN,
        затем подставьте их в формулу; объединение IoU равно TP + FP + FN.
      </p>
    </div>
  )
}

function Seg11NmsView({ report }: { report: Extract<SegmentationReport, { task: 'nms' }> }) {
  const { boxes, iou_threshold: threshold, width, height } = report
  const [selected, select] = useState<string | null>(boxes[0]?.id ?? null)
  const active = boxes.find((box) => box.id === selected) ?? null
  const pad = 5
  if (!boxes.length) return <p className="message">Рамки не заданы.</p>
  return (
    <div className="seg11-view">
      <div className="seg11-formula">
        NMS: выбираем max confidence, удаляем рамки с IoU &gt; {seg11Ru(threshold, 2)}
      </div>
      <div className="seg11-det-layout">
        <div className="seg11-canvas-wrap">
          <svg
            className="seg11-canvas"
            viewBox={`${-pad} ${-pad} ${width + pad * 2} ${height + pad * 2}`}
            role="img"
            aria-label={`Поле рамок ${width} на ${height}: ${boxes.map((box) => box.id).join(', ')}`}
          >
            <rect x={0} y={0} width={width} height={height} className="seg11-canvas-bg" />
            {[20, 40, 60, 80, 100].map((line) => (
              <g key={line} className="seg11-gridline">
                <line x1={line} y1={0} x2={line} y2={height} />
                <line x1={0} y1={line} x2={width} y2={line} />
              </g>
            ))}
            {boxes.map((box) => {
              const isActive = box.id === selected
              const value = active && active.id !== box.id ? seg11IoU(active, box) : null
              const over = value !== null && value > threshold
              return (
                <g
                  key={box.id}
                  className={
                    'seg11-box' +
                    (isActive ? ' seg11-box-active' : '') +
                    (over ? ' seg11-box-over' : '')
                  }
                  role="button"
                  tabIndex={0}
                  aria-label={`Рамка ${box.id}, уверенность ${seg11Ru(box.score, 2)}${
                    value !== null ? `, IoU с ${active?.id} ${seg11Ru(value, 3)}` : ''
                  }`}
                  aria-pressed={isActive}
                  onClick={() => select(box.id)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault()
                      select(box.id)
                    }
                  }}
                >
                  <rect
                    x={box.x1}
                    y={box.y1}
                    width={box.x2 - box.x1}
                    height={box.y2 - box.y1}
                    rx={1.5}
                  />
                  <text x={box.x1 + 2} y={box.y1 + 9}>
                    {box.id}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>
        <div className="seg11-side">
          <div className="seg11-detail seg11-detail-stack" aria-live="polite">
            <div>
              <small>Рамок всего</small>
              <b>{boxes.length}</b>
            </div>
            <div>
              <small>Порог IoU</small>
              <b>{seg11Ru(threshold, 2)}</b>
            </div>
            <div>
              <small>Выбрана</small>
              <b>{active ? active.id : '—'}</b>
            </div>
            <div className="seg11-detail-goal">
              <small>Останется после NMS</small>
              <b>? рамок</b>
            </div>
          </div>
          {active && (
            <div className="seg11-cell-info" aria-live="polite">
              <b>{active.id}</b>: confidence {seg11Ru(active.score, 2)} · координаты (
              {active.x1}; {active.y1})–({active.x2}; {active.y2}) · площадь{' '}
              {(active.x2 - active.x1) * (active.y2 - active.y1)}.
            </div>
          )}
          <div className="seg11-legend seg11-legend-inline">
            <span>
              <i className="seg11-swatch seg11-swatch-fp" /> IoU выше порога с выбранной
            </span>
          </div>
        </div>
      </div>
      <div className="seg11-box-list" role="group" aria-label="Кандидаты на NMS">
        {boxes.map((box) => {
          const isActive = box.id === selected
          const value = active && active.id !== box.id ? seg11IoU(active, box) : null
          return (
            <button
              type="button"
              key={box.id}
              className={'seg11-box-row' + (isActive ? ' seg11-box-row-active' : '')}
              aria-pressed={isActive}
              onClick={() => select(box.id)}
            >
              <span className="seg11-box-id">{box.id}</span>
              <small>confidence {seg11Ru(box.score, 2)}</small>
              {value !== null && (
                <b className={value > threshold ? 'seg11-over' : 'seg11-under'}>
                  IoU {seg11Ru(value, 3)}
                </b>
              )}
            </button>
          )
        })}
      </div>
      <p className="seg11-note">
        Нажмите на рамку на поле или в списке: для выбранной рамки показаны IoU с остальными.
        Уверенности в списке идут в исходном порядке — сначала отсортируйте рамки по убыванию
        confidence. На каждом шаге самая уверенная из оставшихся попадает в результат, а все
        рамки с IoU строго больше {seg11Ru(threshold, 2)} к ней удаляются.
      </p>
    </div>
  )
}

function Seg11RecallView({
  report,
}: {
  report: Extract<SegmentationReport, { task: 'detection-recall' }>
}) {
  const { gt, predictions, iou_threshold: threshold, width, height } = report
  const [selected, select] = useState<string | null>(null)
  const active = predictions.find((box) => box.id === selected) ?? null
  const pad = 5
  if (!gt.length || !predictions.length)
    return <p className="message">Рамки детектора или GT не заданы.</p>
  return (
    <div className="seg11-view">
      <div className="seg11-formula">
        Жадный матчинг: рамки по confidence ↓, GT уникален, порог IoU ≥ {seg11Ru(threshold, 2)}
      </div>
      <div className="seg11-det-layout">
        <div className="seg11-canvas-wrap">
          <svg
            className="seg11-canvas"
            viewBox={`${-pad} ${-pad} ${width + pad * 2} ${height + pad * 2}`}
            role="img"
            aria-label={`Поле детекции: ${gt.length} истинных объектов и ${predictions.length} предсказаний`}
          >
            <rect x={0} y={0} width={width} height={height} className="seg11-canvas-bg" />
            {[20, 40, 60, 80, 100].map((line) => (
              <g key={line} className="seg11-gridline">
                <line x1={line} y1={0} x2={line} y2={height} />
                <line x1={0} y1={line} x2={width} y2={line} />
              </g>
            ))}
            {gt.map((box) => (
              <g key={box.id} className="seg11-gt">
                <rect
                  x={box.x1}
                  y={box.y1}
                  width={box.x2 - box.x1}
                  height={box.y2 - box.y1}
                  rx={1.5}
                />
                <text x={box.x1 + 2} y={box.y1 + 9}>
                  {box.id}
                </text>
              </g>
            ))}
            {predictions.map((box) => {
              const isActive = box.id === selected
              return (
                <g
                  key={box.id}
                  className={'seg11-pred' + (isActive ? ' seg11-pred-active' : '')}
                  role="button"
                  tabIndex={0}
                  aria-label={`Предсказание ${box.id}, уверенность ${seg11Ru(box.score, 2)}`}
                  aria-pressed={isActive}
                  onClick={() => select(box.id)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault()
                      select(box.id)
                    }
                  }}
                >
                  <rect
                    x={box.x1}
                    y={box.y1}
                    width={box.x2 - box.x1}
                    height={box.y2 - box.y1}
                    rx={1.5}
                  />
                  <text x={box.x2 - 2} y={box.y1 + 9} textAnchor="end">
                    {box.id}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>
        <div className="seg11-side">
          <div className="seg11-detail seg11-detail-stack" aria-live="polite">
            <div>
              <small>Истинных объектов</small>
              <b>{gt.length}</b>
            </div>
            <div>
              <small>Предсказаний</small>
              <b>{predictions.length}</b>
            </div>
            <div>
              <small>Выбрана рамка</small>
              <b>{active ? active.id : '—'}</b>
            </div>
            <div className="seg11-detail-goal">
              <small>Recall в целых процентах</small>
              <b>? %</b>
            </div>
          </div>
          <div className="seg11-gt-list" aria-live="polite">
            <small>IoU выбранной рамки с GT (порог {seg11Ru(threshold, 2)})</small>
            {gt.map((box) => {
              const value = active ? seg11IoU(active, box) : null
              return (
                <div className="seg11-gt-row" key={box.id}>
                  <span className="seg11-gt-id">{box.id}</span>
                  <b
                    className={
                      value === null ? undefined : value >= threshold ? 'seg11-over' : 'seg11-under'
                    }
                  >
                    {value === null ? '—' : seg11Ru(value, 3)}
                  </b>
                </div>
              )
            })}
          </div>
        </div>
      </div>
      <div className="seg11-pred-list" role="group" aria-label="Предсказанные рамки">
        {predictions.map((box) => (
          <button
            type="button"
            key={box.id}
            className={'seg11-pred-row' + (box.id === selected ? ' seg11-pred-row-active' : '')}
            aria-pressed={box.id === selected}
            onClick={() => select(box.id)}
          >
            <span className="seg11-pred-id">{box.id}</span>
            <small>confidence {seg11Ru(box.score, 2)}</small>
          </button>
        ))}
      </div>
      <p className="seg11-note">
        Зелёные пунктирные рамки — истинные объекты, сплошные — предсказания детектора. Нажмите на
        предсказание, чтобы увидеть его IoU с каждым GT. При матчинге каждая рамка по очереди (от
        большей уверенности к меньшей) занимает лучший свободный GT с IoU не меньше порога; уже
        занятый GT повторно не засчитывается. Полнота — доля уникально найденных GT.
      </p>
    </div>
  )
}

function meta(report: SegmentationReport) {
  if (report.task === 'mask-iou')
    return `Сегментация · маска ${report.height}×${report.width} · IoU = TP / (TP + FP + FN) · ответ в процентах`
  if (report.task === 'dice')
    return `Сегментация · маска ${report.height}×${report.width} · Dice = 2·TP / (2·TP + FP + FN) · ответ в процентах`
  if (report.task === 'nms')
    return `Детекция · рамок: ${report.boxes.length} · NMS · порог IoU = ${seg11Ru(report.iou_threshold, 2)}`
  return `Детекция · GT: ${report.gt.length} · предсказаний: ${report.predictions.length} · жадный матчинг · порог IoU = ${seg11Ru(report.iou_threshold, 2)}`
}

function labLink(report: SegmentationReport) {
  if (report.task === 'mask-iou' || report.task === 'dice')
    return { href: '#lab/l11', label: 'Лаборатория L11' }
  return { href: '#lab/l11/detection', label: 'L11 · детекция' }
}

export function SegmentationExercise({
  run,
  report,
}: {
  run: { title: string }
  report: SegmentationReport
}) {
  const [code, show] = useState(false)
  const link = labLink(report)
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-seg11">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href={link.href}>
            <FlaskConical size={15} />
            {link.label}
          </a>
          <button
            type="button"
            className="link"
            aria-expanded={code}
            onClick={() => show(!code)}
          >
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{meta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'mask-iou' ? (
            <Seg11MaskView report={report} mode="iou" />
          ) : report.task === 'dice' ? (
            <Seg11MaskView report={report} mode="dice" />
          ) : report.task === 'nms' ? (
            <Seg11NmsView report={report} />
          ) : (
            <Seg11RecallView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
