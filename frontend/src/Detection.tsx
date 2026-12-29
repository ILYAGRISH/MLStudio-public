import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import {
  ArrowUp,
  BarChart3,
  BookOpen,
  ChevronDown,
  CircleCheck,
  Code2,
  Copy,
  Download,
  Grid3x3,
  Image as ImageIcon,
  Info,
  Layers,
  Lightbulb,
  RotateCcw,
  Scissors,
  Sigma,
  SlidersHorizontal,
  Sparkles,
  Target,
  Trash2,
} from 'lucide-react'
import { download } from './api'
import {
  buildPython,
  clamp,
  cloneBoxes,
  DEFAULT_CONF,
  DEFAULT_IOU_MATCH,
  DEFAULT_IOU_NMS,
  DUPLICATE_PRED,
  evaluateThresholds,
  fitBox,
  fmt,
  greedyMatch,
  IMG,
  inputNum,
  intersect,
  iouMatrix,
  LECTURE_GT,
  LECTURE_PRED,
  meanOf,
  round2,
  runNms,
  sortPreds,
  type Box,
} from './detectionMath'
import { PhotoStage, PrChart, type BoxSel, type PredVisual } from './DetectionViews'
import './detection.css'

type Preset = 'lecture' | 'dups' | 'custom'

function plural(n: number, one: string, few: string, many: string) {
  const m10 = n % 10
  const m100 = n % 100
  if (m10 === 1 && m100 !== 11) return one
  if (m10 >= 2 && m10 <= 4 && (m100 < 10 || m100 >= 20)) return few
  return many
}

function groupNum(v: number, digits = 2) {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  const [a, b] = s.split('.')
  const sign = a.startsWith('-') ? '-' : ''
  const int = sign ? a.slice(1) : a
  return sign + int.replace(/\B(?=(\d{3})+(?!\d))/g, ' ') + (b ? '.' + b : '')
}

/** Текстовое поле для чисел: не мешает вводить «12.» и запятую, коммитит валидные значения сразу. */
function NumInput({
  value,
  onCommit,
  label,
  digits = 2,
  className,
}: {
  value: number
  onCommit: (v: number) => void
  label: string
  digits?: number
  className?: string
}) {
  const [draft, setDraft] = useState(() => inputNum(value, digits))
  const focused = useRef(false)
  useEffect(() => {
    if (!focused.current) setDraft(inputNum(value, digits))
  }, [value, digits])
  return (
    <input
      className={className ?? 'det11-num'}
      type="text"
      inputMode="decimal"
      autoComplete="off"
      spellCheck={false}
      aria-label={label}
      value={draft}
      onFocus={(e) => {
        focused.current = true
        e.currentTarget.select()
      }}
      onChange={(e) => {
        const raw = e.target.value.replace(',', '.').replace(/[^\d.\-]/g, '')
        setDraft(raw)
        if (raw.trim() === '' || raw === '-' || raw === '.' || raw === '-.') return
        const v = Number(raw)
        if (Number.isFinite(v)) onCommit(v)
      }}
      onBlur={() => {
        focused.current = false
        setDraft(inputNum(value, digits))
      }}
    />
  )
}

export default function Detection() {
  const [gt, setGt] = useState<Box[]>(() => cloneBoxes(LECTURE_GT))
  const [preds, setPreds] = useState<Box[]>(() => cloneBoxes(LECTURE_PRED))
  const [preset, setPreset] = useState<Preset>('lecture')
  const [selected, setSelected] = useState<BoxSel | null>({ kind: 'pred', id: 'p1' })
  const [pair, setPair] = useState<{ gtId: string; predId: string }>({ gtId: 'g1', predId: 'p1' })

  const [conf, setConf] = useState(DEFAULT_CONF)
  const [iouMatch, setIouMatch] = useState(DEFAULT_IOU_MATCH)
  const [nmsOn, setNmsOn] = useState(false)
  const [iouNms, setIouNms] = useState(DEFAULT_IOU_NMS)

  /* ---------- Расчёт ---------- */

  const nms = useMemo(() => runNms(preds, iouNms, nmsOn), [preds, iouNms, nmsOn])

  const opCandidates = useMemo(
    () => nms.kept.filter((p) => (p.conf ?? 0) >= conf - 1e-12),
    [nms.kept, conf],
  )
  const operating = useMemo(() => greedyMatch(gt, opCandidates, iouMatch), [gt, opCandidates, iouMatch])

  const apRows = useMemo(() => evaluateThresholds(gt, nms.kept), [gt, nms.kept])
  const ap50Row = apRows[0]
  const ap50 = ap50Row?.ap ?? 0
  const apMean = useMemo(() => meanOf(apRows.map((r) => r.ap)), [apRows])
  const curve50 = ap50Row?.curve ?? { points: [], steps: [], samples: [], ap: 0, maxRecall: 0 }

  const matrix = useMemo(() => iouMatrix(gt, preds), [gt, preds])

  const pyCode = useMemo(
    () => buildPython({ gt, preds, conf, iouMatch, nmsOn, iouNms }),
    [gt, preds, conf, iouMatch, nmsOn, iouNms],
  )

  /* ---------- Статусы для фото ---------- */

  const predStatus: Record<string, PredVisual> = {}
  nms.kept.forEach((p) => {
    if ((p.conf ?? 0) < conf - 1e-12) predStatus[p.id] = 'low'
  })
  operating.rows.forEach((r) => {
    predStatus[r.predId] = r.status
  })
  preds.forEach((p) => {
    if (nms.suppressed[p.id]) predStatus[p.id] = 'suppressed'
    else if (!predStatus[p.id]) predStatus[p.id] = 'low'
  })
  const gtMatched = useMemo(() => new Set(operating.matchedGtIds), [operating.matchedGtIds])

  /* ---------- Подписи и выбранный элемент ---------- */

  const predLabel = (id: string) => {
    const i = preds.findIndex((p) => p.id === id)
    return i >= 0 ? `P${i + 1}` : 'P?'
  }
  const gtLabel = (id: string | null) => {
    if (!id) return '—'
    const i = gt.findIndex((g) => g.id === id)
    return i >= 0 ? `GT${i + 1}` : 'GT?'
  }

  const selectedBox: Box | null = selected
    ? selected.kind === 'gt'
      ? (gt.find((g) => g.id === selected.id) ?? null)
      : (preds.find((p) => p.id === selected.id) ?? null)
    : null
  const selectedIndex = selected
    ? selected.kind === 'gt'
      ? gt.findIndex((g) => g.id === selected.id)
      : preds.findIndex((p) => p.id === selected.id)
    : -1
  const selectedName =
    selected && selectedIndex >= 0 ? `${selected.kind === 'gt' ? 'GT' : 'P'}${selectedIndex + 1}` : ''

  const bestPred = useMemo(() => sortPreds(preds)[0] ?? null, [preds])
  const dupSource = selected?.kind === 'pred' && selectedBox ? selectedBox : bestPred

  /* ---------- Действия с рамками ---------- */

  const handleGeomChange = useCallback((kind: 'gt' | 'pred', id: string, geom: { x: number; y: number; w: number; h: number }) => {
    if (kind === 'gt') setGt((gs) => gs.map((g) => (g.id === id ? { ...g, ...geom } : g)))
    else setPreds((ps) => ps.map((p) => (p.id === id ? { ...p, ...geom } : p)))
    setPreset('custom')
  }, [])

  const handleSelect = (sel: BoxSel | null) => {
    setSelected(sel)
    if (sel) {
      if (sel.kind === 'gt') setPair((p) => ({ ...p, gtId: sel.id }))
      else setPair((p) => ({ ...p, predId: sel.id }))
    }
  }

  const editGeom = (field: 'x' | 'y' | 'w' | 'h', value: number) => {
    if (!selected || !selectedBox) return
    const next = { x: selectedBox.x, y: selectedBox.y, w: selectedBox.w, h: selectedBox.h, [field]: value }
    handleGeomChange(selected.kind, selected.id, fitBox(next.x, next.y, next.w, next.h))
  }

  const editConf = (raw: string) => {
    if (!selected || selected.kind !== 'pred') return
    if (raw.trim() === '') return
    const v = Number(raw)
    if (!Number.isFinite(v)) return
    const c = round2(clamp(v, 0, 1))
    setPreds((ps) => ps.map((p) => (p.id === selected.id ? { ...p, conf: c } : p)))
    setPreset('custom')
  }

  const addDuplicate = () => {
    if (!dupSource) return
    const nx = dupSource.x + 10 <= IMG.width - dupSource.w ? dupSource.x + 10 : Math.max(0, dupSource.x - 10)
    const ny = dupSource.y + 8 <= IMG.height - dupSource.h ? dupSource.y + 8 : Math.max(0, dupSource.y - 8)
    const maxNum = preds.reduce((m, p) => Math.max(m, Number(p.id.replace(/\D/g, '')) || 0), 0)
    const id = `p${maxNum + 1}`
    const dup: Box = {
      ...dupSource,
      id,
      x: round2(nx),
      y: round2(ny),
      conf: round2(Math.max(0.01, (dupSource.conf ?? 0.5) * 0.9)),
    }
    setPreds((ps) => [...ps, dup])
    setSelected({ kind: 'pred', id })
    setPair((p) => ({ ...p, predId: id }))
    setPreset('custom')
  }

  const removeSelected = () => {
    if (!selected) return
    if (selected.kind === 'gt') setGt((gs) => gs.filter((g) => g.id !== selected.id))
    else setPreds((ps) => ps.filter((p) => p.id !== selected.id))
    setSelected(null)
    setPreset('custom')
  }

  const applyPreset = (which: 'lecture' | 'dups') => {
    setGt(cloneBoxes(LECTURE_GT))
    setPreds(cloneBoxes(which === 'lecture' ? LECTURE_PRED : DUPLICATE_PRED))
    setPreset(which)
    setSelected({ kind: 'pred', id: 'p1' })
    setPair({ gtId: 'g1', predId: 'p1' })
  }

  const resetAll = () => {
    setConf(DEFAULT_CONF)
    setIouMatch(DEFAULT_IOU_MATCH)
    setNmsOn(false)
    setIouNms(DEFAULT_IOU_NMS)
    applyPreset('lecture')
  }

  /* ---------- Пара для расчёта пересечения ---------- */

  const pairGt = gt.find((g) => g.id === pair.gtId) ?? gt[0] ?? null
  const pairPred = preds.find((p) => p.id === pair.predId) ?? preds[0] ?? null
  const pairDetail = pairGt && pairPred ? intersect(pairGt, pairPred) : null

  const pickPair = (gtId: string, predId: string) => {
    setPair({ gtId, predId })
    setSelected({ kind: 'pred', id: predId })
  }

  /* ---------- Тексты ---------- */

  const suppressedCount = Object.keys(nms.suppressed).length
  const kicker = `Рабочая точка · conf ≥ ${fmt(conf, 2)} · IoU match ≥ ${fmt(iouMatch, 2)} · NMS ${
    nmsOn ? `вкл · IoU > ${fmt(iouNms, 2)}` : 'выкл'
  }`

  let insight = `TP ${operating.tp}, FP ${operating.fp}, FN ${operating.fn}: Precision ${fmt(operating.precision, 3)}, Recall ${fmt(
    operating.recall,
    3,
  )}. AP@.50 = ${fmt(ap50, 3)} и AP@[.50:.95] = ${fmt(apMean, 3)} учитывают ${nms.kept.length} ${plural(
    nms.kept.length,
    'рамку',
    'рамки',
    'рамок',
  )} после NMS и не зависят от порога confidence.`
  if (nmsOn && suppressedCount > 0) {
    insight += ` NMS подавил ${suppressedCount} ${plural(suppressedCount, 'рамку', 'рамки', 'рамок')}.`
  }
  if (!nmsOn && preset === 'dups') {
    insight += ' Дубли пока не подавлены — включите NMS и сравните AP.'
  }
  if (opCandidates.length === 0) {
    insight += ' Порог confidence отсекает все прогнозы: в рабочей точке остались только FN.'
  }

  const presetHint =
    preset === 'lecture'
      ? '2 GT — точные рамки из разметки COCO 60855 (класс 53, яблоко). 3 прогноза — придуманные в лекции вручную рамки с confidence 0.70, 0.80 и 0.75; это не выход обученной модели.'
      : preset === 'dups'
        ? 'К P1 и P2 добавлены дубли со сдвигом +10/+8 px и confidence × 0.9. Включите «Жадный NMS» и сравните AP и число FP.'
        : 'Рамки изменены вручную. Кнопка сброса в заголовке настроек вернёт пример лекции и пороги по умолчанию.'

  const confPct = `${(conf * 100).toFixed(1)}%`
  const matchPct = `${(((iouMatch - 0.5) / 0.45) * 100).toFixed(1)}%`
  const nmsPct = `${(((iouNms - 0.05) / 0.9) * 100).toFixed(1)}%`

  return (
    <div className="det11">
      <div className="det11-head">
        <div>
          <h1>
            Детекция: IoU, NMS и AP <span className="badge">L11 · Детекция</span>
          </h1>
          <p className="det11-lead">
            Разберём оценку детектора на реальном фото COCO 60855 (яблоки, 500×399): 2 точных ground truth и 3 прогноза из лекции.
            Двигайте рамки, включайте NMS и смотрите, как пересечение превращается в TP, FP и FN, а ранжированный список — в PR-кривую и AP.
          </p>
        </div>
        <div className="det11-links">
          <a className="secondary" href="#lab/l11">
            <Layers size={16} />
            Маски
          </a>
          <a className="secondary" href="#lab/l11/photo">
            <ImageIcon size={16} />
            Mask R-CNN
          </a>
          <a className="secondary" href="#lab/l11/upsampling">
            <ArrowUp size={16} />
            Upsampling
          </a>
          <a className="secondary" href="#course/10/2">
            <BookOpen size={16} />
            Лекция
          </a>
          <a className="secondary" href="#course/exercises/l11">
            <CircleCheck size={16} />
            Упражнения
          </a>
        </div>
      </div>

      {/* Короткий итог */}
      <section className="det11-insight" aria-label="Итог рабочей точки">
        <div className="det11-insight-lead">
          <span className="det11-kicker">
            <Sparkles size={14} aria-hidden="true" />
            {kicker}
          </span>
          <p>{insight}</p>
        </div>
        <div className="det11-ins-cards">
          <div className="det11-ins-card det11-ins-ap50">
            <span className="det11-ins-name">AP@.50</span>
            <b>{fmt(ap50, 3)}</b>
            <small>101 точка · IoU 0.50</small>
          </div>
          <div className="det11-ins-card det11-ins-apm">
            <span className="det11-ins-name">AP@[.50:.95]</span>
            <b>{fmt(apMean, 3)}</b>
            <small>среднее по 10 порогам IoU</small>
          </div>
          <div className="det11-ins-card det11-ins-prec">
            <span className="det11-ins-name">Precision</span>
            <b>{fmt(operating.precision, 3)}</b>
            <small>TP / (TP + FP)</small>
          </div>
          <div className="det11-ins-card det11-ins-rec">
            <span className="det11-ins-name">Recall</span>
            <b>{fmt(operating.recall, 3)}</b>
            <small>TP / (TP + FN)</small>
          </div>
        </div>
      </section>

      <div className="det11-grid">
        {/* Левый столбец: рамки и пороги */}
        <section className="panel det11-card det11-side" aria-label="Рамки и пороги">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Рамки и пороги</h2>
            <button type="button" className="icon" title="Сбросить всё к примеру лекции" aria-label="Сбросить всё к примеру лекции" onClick={resetAll}>
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="det11-sidebody">
            <section className="det11-field">
              <div className="det11-field-head">
                <span className="det11-label">Данные</span>
                <span className="det11-count">COCO 60855</span>
              </div>
              <div className="det11-chips" role="group" aria-label="Набор рамок">
                <button type="button" aria-pressed={preset === 'lecture'} onClick={() => applyPreset('lecture')}>
                  Лекция · 3 рамки
                </button>
                <button type="button" aria-pressed={preset === 'dups'} onClick={() => applyPreset('dups')}>
                  Дубли · 5 рамок
                </button>
              </div>
              <small className="det11-note">{presetHint}</small>
            </section>

            <section className="det11-field">
              <div className="det11-field-head">
                <span className="det11-label">Порог confidence</span>
                <span className="det11-count">conf ≥ {fmt(conf, 2)}</span>
              </div>
              <input
                className="det11-range"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={conf}
                aria-label="Порог confidence для рабочей точки"
                style={{ '--p': confPct } as CSSProperties}
                onChange={(e) => setConf(Number(e.target.value))}
              />
              <div className="det11-scaleticks" aria-hidden="true">
                <span>0.00</span>
                <span>0.50</span>
                <span>1.00</span>
              </div>
              <small className="det11-note">
                Отбирает прогнозы для рабочей точки: TP/FP/FN, Precision и Recall зависят от него. На AP не влияет — AP сам перебирает пороги
                confidence.
              </small>
            </section>

            <section className="det11-field">
              <div className="det11-field-head">
                <span className="det11-label">Порог IoU сопоставления</span>
                <span className="det11-count">IoU ≥ {fmt(iouMatch, 2)}</span>
              </div>
              <input
                className="det11-range"
                type="range"
                min={0.5}
                max={0.95}
                step={0.05}
                value={iouMatch}
                aria-label="Порог IoU для сопоставления прогноза с GT"
                style={{ '--p': matchPct } as CSSProperties}
                onChange={(e) => setIouMatch(Number(e.target.value))}
              />
              <div className="det11-scaleticks" aria-hidden="true">
                <span>0.50</span>
                <span>0.75</span>
                <span>0.95</span>
              </div>
              <small className="det11-note">
                Прогноз становится TP, только если IoU с ещё свободным GT не ниже порога. AP@.50 и AP@[.50:.95] считаются при фиксированных порогах
                COCO и от этого ползунка не зависят.
              </small>
            </section>

            <section className="det11-field">
              <div className="det11-switchrow">
                <div className="det11-switchtext">
                  <b>Жадный NMS</b>
                  <small>подавляет пересекающиеся дубли до порога confidence</small>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={nmsOn}
                  aria-label="Жадный NMS"
                  title="Включить или выключить жадный NMS"
                  onClick={() => setNmsOn((v) => !v)}
                >
                  <i />
                </button>
              </div>
              <div className={`det11-nms-slider${nmsOn ? '' : ' det11-dim'}`}>
                <div className="det11-field-head">
                  <span className="det11-label">Порог IoU NMS</span>
                  <span className="det11-count">IoU &gt; {fmt(iouNms, 2)}</span>
                </div>
                <input
                  className="det11-range"
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  value={iouNms}
                  disabled={!nmsOn}
                  aria-label="Порог IoU для NMS"
                  style={{ '--p': nmsPct } as CSSProperties}
                  onChange={(e) => setIouNms(Number(e.target.value))}
                />
              </div>
              <small className="det11-note">
                Сортировка по confidence ↓; рамка подавляется, если её IoU с более уверенной рамкой того же класса строго больше порога.
              </small>
            </section>

            <section className="det11-field det11-inspector">
              <div className="det11-field-head">
                <span className="det11-label">Выбранная рамка</span>
                {selected && selectedBox && (
                  <span className={`det11-selbadge ${selected.kind === 'gt' ? 'det11-selbadge-gt' : 'det11-selbadge-pred'}`}>
                    {selectedName} · {selected.kind === 'gt' ? 'ground truth' : 'прогноз'}
                  </span>
                )}
              </div>
              {selected && selectedBox ? (
                <>
                  <div className="det11-coords">
                    {(['x', 'y', 'w', 'h'] as const).map((f) => (
                      <label key={f} className="det11-input">
                        <span>{f.toUpperCase()}</span>
                        <NumInput value={selectedBox[f]} onCommit={(v) => editGeom(f, v)} label={`${f.toUpperCase()} рамки ${selectedName}`} />
                      </label>
                    ))}
                  </div>
                  {selected.kind === 'pred' && (
                    <div className="det11-confedit">
                      <div className="det11-field-head">
                        <span className="det11-label">confidence</span>
                        <b>{fmt(selectedBox.conf ?? 0, 2)}</b>
                      </div>
                      <div className="det11-confrow">
                        <input
                          className="det11-range"
                          type="range"
                          min={0}
                          max={1}
                          step={0.01}
                          value={selectedBox.conf ?? 0}
                          aria-label={`confidence рамки ${selectedName}`}
                          style={{ '--p': `${(selectedBox.conf ?? 0) * 100}%` } as CSSProperties}
                          onChange={(e) => editConf(e.target.value)}
                        />
                        <NumInput
                          className="det11-num det11-confnum"
                          value={selectedBox.conf ?? 0}
                          digits={2}
                          onCommit={(v) => editConf(String(v))}
                          label={`confidence рамки ${selectedName} числом`}
                        />
                      </div>
                    </div>
                  )}
                  <div className="det11-actions">
                    <button
                      type="button"
                      className="det11-btn"
                      onClick={addDuplicate}
                      disabled={!dupSource}
                      title="Добавить почти совпадающую копию со сдвигом +10/+8 px и confidence × 0.9"
                    >
                      <Copy size={15} aria-hidden="true" />
                      Дубликат {dupSource ? predLabel(dupSource.id) : ''}
                    </button>
                    <button type="button" className="det11-btn det11-btn-danger" onClick={removeSelected}>
                      <Trash2 size={15} aria-hidden="true" />
                      Удалить
                    </button>
                  </div>
                  <small className="det11-note">
                    Тяните рамку за тело, размер — за 8 квадратных маркеров на фото. Координаты задаются в формате XYWH в пикселях фото 500×399.
                  </small>
                </>
              ) : (
                <div className="det11-empty">
                  Кликните по рамке на фото или по строке в таблице — здесь появятся её координаты, confidence и кнопки «Дубликат» и «Удалить».
                </div>
              )}
            </section>

            <div className="det11-tip">
              <Info size={15} aria-hidden="true" />
              <span>
                <b>Рамки из лекции — ручные.</b> GT взяты из аннотаций COCO для фото 60855, а 3 прогноза придуманы в лекции вручную как
                иллюстрация (conf 0.70, 0.80, 0.75). Это не результат обученного детектора — зато каждое число можно пересчитать и сверить с
                Python.
              </span>
            </div>
          </div>
        </section>

        {/* Фото */}
        <section className="panel det11-card det11-photocard" aria-label="Фото с рамками">
          <div className="panel-head det11-mhead">
            <ImageIcon size={19} />
            <h2>Фото COCO 60855 · яблоки</h2>
            <span className="det11-pill">
              500 × 399 · GT {gt.length} · прогнозов {preds.length}
            </span>
          </div>
          <div className="det11-photobody">
            <PhotoStage
              gt={gt}
              preds={preds}
              selected={selected}
              predStatus={predStatus}
              gtMatched={gtMatched}
              confThreshold={conf}
              onSelect={handleSelect}
              onChange={handleGeomChange}
            />
            <div className="det11-legend" aria-label="Легенда рамок">
              <span>
                <i className="det11-sw det11-sw-gt" /> GT совпала
              </span>
              <span>
                <i className="det11-sw det11-sw-fn" /> GT пропущена (FN)
              </span>
              <span>
                <i className="det11-sw det11-sw-tp" /> прогноз TP
              </span>
              <span>
                <i className="det11-sw det11-sw-fp" /> прогноз FP
              </span>
              <span>
                <i className="det11-sw det11-sw-off" /> подавлена NMS / ниже conf
              </span>
              <span>
                <i className="det11-sw det11-sw-sel" /> выбрана: маркеры размера
              </span>
            </div>
            <p className="det11-note det11-photohint">
              <Info size={14} aria-hidden="true" />
              <span>
                Кликните по рамке, чтобы выбрать. Тяните за тело, чтобы двигать, и за квадратные маркеры, чтобы менять размер. Цвет прогноза
                показывает его роль в текущей рабочей точке, цвет GT — найдена она или осталась FN.
              </span>
            </p>
          </div>
        </section>

        {/* Сопоставление и метрики */}
        <section className="panel det11-card det11-matchcard" aria-label="Сопоставление и метрики">
          <div className="panel-head det11-mhead">
            <Target size={19} />
            <h2>Сопоставление и метрики</h2>
            <span className="det11-pill">
              conf ≥ {fmt(conf, 2)} · IoU ≥ {fmt(iouMatch, 2)}
            </span>
          </div>
          <div className="det11-matchbody">
            <div className="det11-stats">
              <div className="det11-stat det11-stat-tp">
                <span>TP</span>
                <b>{operating.tp}</b>
                <small>true positive</small>
              </div>
              <div className="det11-stat det11-stat-fp">
                <span>FP</span>
                <b>{operating.fp}</b>
                <small>false positive</small>
              </div>
              <div className="det11-stat det11-stat-fn">
                <span>FN</span>
                <b>{operating.fn}</b>
                <small>false negative</small>
              </div>
              <div className="det11-stat det11-stat-prec">
                <span>Precision</span>
                <b>{fmt(operating.precision, 3)}</b>
                <small>TP / (TP + FP)</small>
              </div>
              <div className="det11-stat det11-stat-rec">
                <span>Recall</span>
                <b>{fmt(operating.recall, 3)}</b>
                <small>TP / (TP + FN)</small>
              </div>
            </div>

            <div className="det11-formularow">
              <code>
                Precision = TP/(TP+FP) = {operating.tp}/({operating.tp}+{operating.fp}) = {fmt(operating.precision, 3)}
              </code>
              <code>
                Recall = TP/(TP+FN) = {operating.tp}/({operating.tp}+{operating.fn}) = {fmt(operating.recall, 3)}
              </code>
            </div>

            <div className="det11-tablewrap">
              <div className="det11-tablescroll">
                <table className="det11-table">
                  <thead>
                    <tr>
                      <th>№</th>
                      <th>рамка</th>
                      <th>conf</th>
                      <th title="IoU с выбранным GT для TP или лучший IoU с любым GT для FP">IoU</th>
                      <th>итог</th>
                      <th>почему</th>
                    </tr>
                  </thead>
                  <tbody>
                    {operating.rows.length ? (
                      operating.rows.map((row) => (
                        <tr
                          key={row.predId}
                          className={selected?.kind === 'pred' && selected.id === row.predId ? 'det11-tr-sel' : ''}
                          onClick={() => handleSelect({ kind: 'pred', id: row.predId })}
                        >
                          <td>{row.rank}</td>
                          <td>
                            <b>{predLabel(row.predId)}</b>
                          </td>
                          <td>{fmt(row.conf, 2)}</td>
                          <td>{fmt(row.iou, 3)}</td>
                          <td>
                            <span className={`det11-chip ${row.status === 'TP' ? 'det11-chip-tp' : 'det11-chip-fp'}`}>{row.status}</span>
                          </td>
                          <td className="det11-td-reason">{row.reason}</td>
                        </tr>
                      ))
                    ) : (
                      <tr className="det11-tr-empty">
                        <td colSpan={6}>
                          {preds.length === 0
                            ? 'Прогнозов нет — добавьте дубликат или сбросьте пример лекции.'
                            : `При conf ≥ ${fmt(conf, 2)} не осталось прогнозов после NMS: все они отсечены порогом confidence.`}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            {operating.freeGtIds.length > 0 && (
              <div className="det11-fnrow">
                <span>FN — свободные GT:</span>
                {operating.freeGtIds.map((id) => (
                  <button key={id} type="button" className="det11-fnchip" onClick={() => handleSelect({ kind: 'gt', id })}>
                    {gtLabel(id)}
                  </button>
                ))}
              </div>
            )}

            <p className="det11-note">
              Сначала — сортировка прогнозов по confidence ↓. Каждый прогноз по очереди забирает лучший <b>свободный</b> GT того же класса с IoU ≥
              порога; занятый GT повторно не используется, поэтому дубль с меньшим score становится FP. FN — GT, оставшиеся свободными. Кликните по
              строке, чтобы выбрать рамку на фото.
            </p>
          </div>
        </section>

        {/* PR-кривая и AP по порогам */}
        <div className="det11-duo">
          <section className="panel det11-card det11-prcard" aria-label="PR-кривая">
            <div className="panel-head det11-mhead">
              <BarChart3 size={19} />
              <h2>PR-кривая</h2>
              <span className="det11-pill">AP@.50 = {fmt(ap50, 3)}</span>
            </div>
            <div className="det11-prbody">
              <div className="det11-chartwrap">
                <PrChart curve={curve50} operating={{ precision: operating.precision, recall: operating.recall }} />
              </div>
              <div className="det11-legend det11-legend-pr" aria-hidden="true">
                <span>
                  <i className="det11-sw det11-sw-prraw" /> сырая ломаная по рангу
                </span>
                <span>
                  <i className="det11-sw det11-sw-printerp" /> сглаженная p(r), 101 точка
                </span>
                <span>
                  <i className="det11-sw det11-sw-oppoint" /> рабочая точка
                </span>
              </div>
              <p className="det11-note">
                Сырая кривая соединяет точки после каждой рамки из отсортированного списка (TP/FP при IoU 0.50). Сглаженная точность{' '}
                <b>p(r) = max precision</b> среди точек с recall ≥ r; её 101 значение при r = 0.00, 0.01, …, 1.00 усредняются и дают AP@.50 (если
                recall r недостижим, вклад 0). Учитываются все {nms.kept.length} {plural(nms.kept.length, 'рамка', 'рамки', 'рамок')} после NMS —
                порог confidence в AP не входит. Чёрная точка — рабочая точка (conf ≥ {fmt(conf, 2)}, IoU ≥ {fmt(iouMatch, 2)}).
              </p>
            </div>
          </section>

          <section className="panel det11-card det11-apcard" aria-label="AP по порогам IoU">
            <div className="panel-head det11-mhead">
              <Sigma size={19} />
              <h2>AP по порогам IoU</h2>
              <span className="det11-pill">AP@[.50:.95] = {fmt(apMean, 3)}</span>
            </div>
            <div className="det11-apbody">
              <div className="det11-ap-list" role="table" aria-label="AP при порогах IoU от 0.50 до 0.95">
                {apRows.map((r) => (
                  <div
                    key={r.threshold}
                    className={`det11-ap-row${Math.abs(r.threshold - 0.5) < 1e-9 ? ' det11-ap-row50' : ''}`}
                    role="row"
                    title={`IoU ${r.threshold.toFixed(2)}: TP=${r.tp}, FP=${r.fp}, FN=${r.fn}, AP=${r.ap.toFixed(4)}`}
                  >
                    <span className="det11-ap-thr" role="cell">
                      IoU {r.threshold.toFixed(2)}
                    </span>
                    <span className="det11-ap-bar" role="cell">
                      <i style={{ width: `${Math.max(0, Math.min(1, r.ap)) * 100}%` }} />
                    </span>
                    <b className="det11-ap-val" role="cell">
                      {fmt(r.ap, 3)}
                    </b>
                  </div>
                ))}
              </div>
              <div className="det11-ap-mean">
                <span>AP@[.50:.95] = среднее 10 порогов</span>
                <b>{fmt(apMean, 3)}</b>
              </div>
              <p className="det11-note">
                Каждая строка — AP при своём пороге IoU (та же 101-точечная интерполяция, все выжившие после NMS прогнозы). Порог сопоставления
                рабочей точки слева на эти значения не влияет — здесь фиксированные пороги COCO 0.50, 0.55, …, 0.95.
              </p>
            </div>
          </section>
        </div>

        {/* Пояснение AP / confidence / mAP */}
        <section className="panel det11-card det11-explaincard" aria-label="AP, confidence и mAP по классам">
          <div className="panel-head det11-mhead">
            <Lightbulb size={19} />
            <h2>AP, confidence и mAP по классам</h2>
            <span className="det11-pill">три разные вещи</span>
          </div>
          <div className="det11-explainbody">
            <div className="det11-explain">
              <div>
                <h3>Порог confidence ≠ AP</h3>
                <p>
                  Ползунок confidence задаёт <b>рабочую точку</b>: какие прогнозы мы показываем и считаем TP/FP/FN. Precision и Recall зависят от
                  него. AP@.50 и AP@[.50:.95] считаются по всем прогнозам после NMS с их confidence: кривая сама перебирает пороги, поэтому
                  движение ползунка не меняет AP.
                </p>
              </div>
              <div>
                <h3>Что такое 101 точка</h3>
                <p>
                  Для каждого r = 0.00, 0.01, …, 1.00 берём p(r) = max precision среди точек PR-кривой с recall ≥ r (или 0, если таких нет) и
                  усредняем 101 число. <b>AP@.50</b> — это AP при IoU 0.50. <b>AP@[.50:.95]</b> — среднее AP по десяти порогам IoU от 0.50 до
                  0.95 с шагом 0.05.
                </p>
              </div>
              <div>
                <h3>mAP по классам — честно</h3>
                <p>
                  В многоклассовой детекции AP считают <b>отдельно для каждого класса</b>: TP/FP/FN определяются только среди рамок своего
                  класса, а прогнозы других классов данный класс не штрафуют. Затем AP усредняют по классам — это и есть mAP (mean over
                  classes). Здесь класс один — яблоко (id 53), поэтому усреднять по классам нечего: AP = mAP<sub>classes</sub>. Число
                  AP@[.50:.95] тоже иногда называют mAP, но это среднее по порогам IoU, а не по классам; основная метрика COCO усредняет и по
                  классам, и по порогам.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* NMS */}
        <section className="panel det11-card det11-nmscard" aria-label="Жадный NMS по шагам">
          <div className="panel-head det11-mhead">
            <Scissors size={19} />
            <h2>Жадный NMS</h2>
            <span className="det11-pill">{nmsOn ? `вкл · подавляет при IoU > ${fmt(iouNms, 2)}` : 'выключен'}</span>
          </div>
          <div className="det11-nmsbody">
            <div className="det11-sortblock">
              <span className="det11-label">Сортировка по confidence ↓</span>
              <div className="det11-rchips">
                {nms.sorted.length ? (
                  nms.sorted.map((p, i) => {
                    const sup = nms.suppressed[p.id]
                    let cls = 'det11-rc-plain'
                    let title = 'NMS выключен — рамка допущена к сопоставлению'
                    if (sup) {
                      cls = 'det11-rc-drop'
                      title = `Подавлена ${predLabel(sup.byId)}: IoU ${fmt(sup.iou, 3)} > ${fmt(iouNms, 2)}`
                    } else if (nmsOn) {
                      if ((p.conf ?? 0) < conf - 1e-12) {
                        cls = 'det11-rc-low'
                        title = `Выжила после NMS, но conf ${fmt(p.conf ?? 0, 2)} < ${fmt(conf, 2)} — отсечена в рабочей точке`
                      } else {
                        cls = 'det11-rc-keep'
                        title = 'Выжила после NMS и проходит порог confidence'
                      }
                    }
                    return (
                      <span key={p.id} className={`det11-rchip ${cls}`} title={title}>
                        <b>{i + 1}</b>
                        {predLabel(p.id)}
                        <small>{fmt(p.conf ?? 0, 2)}</small>
                      </span>
                    )
                  })
                ) : (
                  <span className="det11-note">Прогнозов нет.</span>
                )}
              </div>
              <div className="det11-rlegend" aria-hidden="true">
                <span>
                  <i className="det11-sw det11-sw-tp" /> выжила и прошла conf
                </span>
                <span>
                  <i className="det11-sw det11-sw-off" /> подавлена NMS
                </span>
                <span>
                  <i className="det11-sw det11-sw-low" /> выжила, но ниже conf
                </span>
              </div>
            </div>

            {nmsOn ? (
              <>
                {nms.steps.length > 0 ? (
                  <div className="det11-nms-steps">
                    {nms.steps.map((st) => (
                      <div key={st.step} className="det11-nms-step">
                        <div className="det11-nms-stephead">
                          <span className="det11-stepno">Шаг {st.step}</span>
                          <b>{predLabel(st.keptId)}</b>
                          <span className="det11-mono">conf {fmt(st.conf, 2)}</span>
                          <span className="det11-arrow" aria-hidden="true">
                            →
                          </span>
                          <span className="det11-chip det11-chip-keep">оставляем</span>
                        </div>
                        {st.suppressed.length ? (
                          st.suppressed.map((sp) => {
                            const cand = preds.find((p) => p.id === sp.predId)
                            return (
                              <div key={sp.predId} className="det11-nms-sup">
                                <b>{predLabel(sp.predId)}</b>
                                <span className="det11-mono">conf {fmt(cand?.conf ?? 0, 2)}</span>
                                <span>
                                  IoU({predLabel(st.keptId)}, {predLabel(sp.predId)}) = <b>{fmt(sp.iou, 3)}</b> &gt; {fmt(iouNms, 2)}
                                </span>
                                <span className="det11-arrow" aria-hidden="true">
                                  →
                                </span>
                                <span className="det11-chip det11-chip-drop">подавлена</span>
                              </div>
                            )
                          })
                        ) : (
                          <div className="det11-nms-none">пересечений с оставшимися выше {fmt(iouNms, 2)} нет — никого не подавляем</div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="det11-empty">Прогнозов нет — шагов NMS нет.</div>
                )}
                <div className="det11-nms-result">
                  <b>
                    Выжили после NMS ({nms.kept.length} из {preds.length}):
                  </b>{' '}
                  {nms.kept.length ? nms.kept.map((p) => `${predLabel(p.id)} (${fmt(p.conf ?? 0, 2)})`).join(', ') : 'никто'}
                </div>
                <p className="det11-note">
                  На каждом шаге берём самую уверенную из оставшихся рамок и удаляем все оставшиеся рамки того же класса с IoU строго больше{' '}
                  {fmt(iouNms, 2)}. NMS применяется ко всем прогнозам до порога confidence: выжившие с conf &lt; {fmt(conf, 2)} отсекаются только в
                  рабочей точке, но участвуют в AP.
                </p>
              </>
            ) : (
              <div className="det11-nmsoff">
                <Info size={15} aria-hidden="true" />
                <span>
                  <b>NMS выключен.</b> Все {preds.length} {plural(preds.length, 'прогноз', 'прогноза', 'прогнозов')} допущены к сопоставлению.
                  {preset === 'dups'
                    ? ' В примере с дублями это даёт лишние FP: включите тумблер «Жадный NMS» слева.'
                    : ' Если добавить дубликат рамки, он не будет подавлен и станет лишним FP.'}
                </span>
              </div>
            )}
          </div>
        </section>

        {/* IoU и пересечение */}
        <section className="panel det11-card det11-ioucard" aria-label="Матрица IoU и расчёт пересечения">
          <div className="panel-head det11-mhead">
            <Grid3x3 size={19} />
            <h2>Пересечение и IoU</h2>
            <span className="det11-pill">
              {pairGt && pairPred ? `${gtLabel(pairGt.id)} ∩ ${predLabel(pairPred.id)}` : 'нужны GT и прогноз'}
            </span>
          </div>
          <div className="det11-ioubody">
            {gt.length && preds.length ? (
              <div className="det11-iou-grid">
                <div className="det11-iou-left">
                  <div className="det11-iou-scroll">
                    <div
                      className="det11-iou-matrix"
                      style={{ '--n': preds.length } as CSSProperties}
                      role="group"
                      aria-label="Матрица IoU: строки — GT, столбцы — прогнозы"
                    >
                      <div className="det11-iou-corner">
                        GT ↓
                        <br />
                        прогноз →
                      </div>
                      {preds.map((p, pi) => (
                        <button
                          key={p.id}
                          type="button"
                          className={`det11-iou-colhead${pairPred?.id === p.id ? ' det11-iou-hsel' : ''}`}
                          title={`${predLabel(p.id)}: conf ${fmt(p.conf ?? 0, 2)}. Нажмите, чтобы выбрать прогноз.`}
                          onClick={() => {
                            setPair((pr) => ({ ...pr, predId: p.id }))
                            setSelected({ kind: 'pred', id: p.id })
                          }}
                        >
                          <b>{predLabel(p.id)}</b>
                          <small>
                            {pi + 1} · {fmt(p.conf ?? 0, 2)}
                          </small>
                        </button>
                      ))}
                      {gt.map((g, gi) => (
                        <Fragment key={g.id}>
                          <button
                            type="button"
                            className={`det11-iou-rowhead${pairGt?.id === g.id ? ' det11-iou-hsel' : ''}`}
                            title={`${gtLabel(g.id)}. Нажмите, чтобы выбрать GT.`}
                            onClick={() => {
                              setPair((pr) => ({ ...pr, gtId: g.id }))
                              setSelected({ kind: 'gt', id: g.id })
                            }}
                          >
                            <b>{gtLabel(g.id)}</b>
                          </button>
                          {preds.map((p, pi) => {
                            const v = matrix[gi][pi].iou
                            const isSel = pairGt?.id === g.id && pairPred?.id === p.id
                            const pass = v >= iouMatch - 1e-12 && v > 0
                            const alpha = 0.05 + v * 0.42
                            return (
                              <button
                                key={p.id}
                                type="button"
                                className={`det11-iou-cell${isSel ? ' det11-iou-sel' : ''}${pass ? ' det11-iou-pass' : ''}`}
                                style={{ background: `rgba(104, 71, 238, ${alpha.toFixed(3)})`, color: v > 0.42 ? '#fff' : '#2a2f4a' }}
                                title={`IoU(${gtLabel(g.id)}, ${predLabel(p.id)}) = ${v.toFixed(4)}`}
                                aria-pressed={isSel}
                                onClick={() => pickPair(g.id, p.id)}
                              >
                                {fmt(v, 3)}
                              </button>
                            )
                          })}
                        </Fragment>
                      ))}
                    </div>
                  </div>
                  <p className="det11-note">
                    Кликните по ячейке, строке или столбцу: выбранная пара подсвечена, а её пересечение расписано справа. Белая точка в углу ячейки —
                    IoU ≥ порога сопоставления {fmt(iouMatch, 2)}.
                  </p>
                </div>

                {pairGt && pairPred && pairDetail ? (
                  <div className="det11-calc">
                    <div className="det11-calc-head">
                      <div>
                        <span className="det11-calc-title">
                          {gtLabel(pairGt.id)} ∩ {predLabel(pairPred.id)}
                        </span>
                        <small>пересечение и объединение в пикселях фото</small>
                      </div>
                      <span className={`det11-iou-badge${pairDetail.iou >= iouMatch - 1e-12 && pairDetail.iou > 0 ? ' det11-iou-badge-ok' : ''}`}>
                        IoU = {fmt(pairDetail.iou, 4)}
                      </span>
                    </div>
                    <div className="det11-xyxy">
                      <div>
                        <span>{gtLabel(pairGt.id)}</span>
                        <code>
                          [{fmt(pairDetail.a.x1, 2)}, {fmt(pairDetail.a.y1, 2)}, {fmt(pairDetail.a.x2, 2)}, {fmt(pairDetail.a.y2, 2)}]
                        </code>
                      </div>
                      <div>
                        <span>{predLabel(pairPred.id)}</span>
                        <code>
                          [{fmt(pairDetail.b.x1, 2)}, {fmt(pairDetail.b.y1, 2)}, {fmt(pairDetail.b.x2, 2)}, {fmt(pairDetail.b.y2, 2)}]
                        </code>
                      </div>
                    </div>
                    <div className="det11-eqlist">
                      <div className="det11-eq">
                        x1 = max({fmt(pairDetail.a.x1, 2)}, {fmt(pairDetail.b.x1, 2)}) = <b>{fmt(pairDetail.ix1, 2)}</b>; y1 = max(
                        {fmt(pairDetail.a.y1, 2)}, {fmt(pairDetail.b.y1, 2)}) = <b>{fmt(pairDetail.iy1, 2)}</b>
                      </div>
                      <div className="det11-eq">
                        x2 = min({fmt(pairDetail.a.x2, 2)}, {fmt(pairDetail.b.x2, 2)}) = <b>{fmt(pairDetail.ix2, 2)}</b>; y2 = min(
                        {fmt(pairDetail.a.y2, 2)}, {fmt(pairDetail.b.y2, 2)}) = <b>{fmt(pairDetail.iy2, 2)}</b>
                      </div>
                      <div className="det11-eq">
                        w = max(0, {fmt(pairDetail.ix2, 2)} − {fmt(pairDetail.ix1, 2)}) = <b>{fmt(pairDetail.iw, 2)}</b>; h = max(0,{' '}
                        {fmt(pairDetail.iy2, 2)} − {fmt(pairDetail.iy1, 2)}) = <b>{fmt(pairDetail.ih, 2)}</b>
                      </div>
                      <div className="det11-eq">
                        S<sub>∩</sub> = w · h = {fmt(pairDetail.iw, 2)} · {fmt(pairDetail.ih, 2)} = <b>{groupNum(pairDetail.inter)} px²</b>
                      </div>
                      <div className="det11-eq">
                        S<sub>GT</sub> = {fmt(pairGt.w, 2)} · {fmt(pairGt.h, 2)} = {groupNum(pairDetail.areaA)}; S<sub>P</sub> = {fmt(pairPred.w, 2)} ·{' '}
                        {fmt(pairPred.h, 2)} = {groupNum(pairDetail.areaB)}
                      </div>
                      <div className="det11-eq">
                        S<sub>∪</sub> = S<sub>GT</sub> + S<sub>P</sub> − S<sub>∩</sub> = {groupNum(pairDetail.areaA)} +{' '}
                        {groupNum(pairDetail.areaB)} − {groupNum(pairDetail.inter)} = <b>{groupNum(pairDetail.union)} px²</b>
                      </div>
                      <div className="det11-eq det11-eq-final">
                        IoU = S<sub>∩</sub> / S<sub>∪</sub> = {groupNum(pairDetail.inter)} / {groupNum(pairDetail.union)} ={' '}
                        <b>{fmt(pairDetail.iou, 4)}</b>
                        <span className="det11-eq-note">
                          {' '}
                          · {pairDetail.overlap ? 'пересечение есть' : 'пересечения нет'} ·{' '}
                          {pairDetail.iou >= iouMatch - 1e-12 && pairDetail.iou > 0 ? '≥' : '<'} порога {fmt(iouMatch, 2)}
                        </span>
                      </div>
                    </div>
                    <div className="det11-ioubar" aria-hidden="true">
                      <i style={{ width: `${Math.max(0, Math.min(1, pairDetail.iou)) * 100}%` }} />
                      <span>{fmt(pairDetail.iou * 100, 1)}% объединения — пересечение</span>
                    </div>
                  </div>
                ) : null}
              </div>
            ) : (
              <div className="det11-empty">
                Для матрицы IoU нужны хотя бы один GT и один прогноз. Добавьте дубликат или сбросьте пример лекции.
              </div>
            )}
          </div>
        </section>

        {/* Python */}
        <details className="panel det11-card det11-code">
          <summary className="det11-code-summary">
            <span className="det11-code-title">
              <Code2 size={17} aria-hidden="true" />
              Python · автономный расчёт текущих рамок
            </span>
            <button
              type="button"
              className="det11-code-dl"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L11-detection.py')
              }}
            >
              <Download size={14} aria-hidden="true" />
              Скачать .py
            </button>
            <ChevronDown size={17} className="det11-code-chevron" aria-hidden="true" />
          </summary>
          <div className="det11-code-body">
            <p className="det11-note">
              Автономный скрипт без зависимостей: подставляет текущие {gt.length} GT и {preds.length}{' '}
              {plural(preds.length, 'прогноз', 'прогноза', 'прогнозов')}, пороги conf ≥ {fmt(conf, 2)}, IoU match ≥ {fmt(iouMatch, 2)}, NMS{' '}
              {nmsOn ? `вкл (IoU > ${fmt(iouNms, 2)})` : 'выкл'}. Печатает матрицу IoU, сортировку, шаги NMS, сопоставление, TP/FP/FN, Precision и
              Recall, ранжированный список для AP@.50, саму AP@.50 и таблицу AP по порогам 0.50…0.95 с 101-точечной интерполяцией. Запуск:{' '}
              <code>python L11-detection.py</code>
            </p>
            <pre className="det11-pre" tabIndex={0}>
              {pyCode}
            </pre>
          </div>
        </details>
      </div>
    </div>
  )
}
