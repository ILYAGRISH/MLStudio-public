import { useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as ReactPointerEvent } from 'react'
import {
  BookOpen, ChevronDown, CircleCheck, Code2, Download, GitCompareArrows, Info, Layers, Lightbulb, Pause, Pickaxe,
  Play, RotateCcw, Sigma, SlidersHorizontal, Sparkles, StepForward, Target, Workflow,
} from 'lucide-react'
import { download } from './api'
import {
  anchorTriplet, applyGradientStep, buildPython, CLASSES, clonePoints, DEFAULT_PRESET, dist, EPS, fmt, getPreset,
  knnHits, mineHard, movePoint, PRESETS, rankNeighbors, ROLES, ROLE_KEYS, tripletGrad, X_LIM, Y_LIM,
  type Metric, type Pt, type Role, type Triplet,
} from './metricLearningMath'
import './metricLearning.css'

const VIEW_W = 640
const VIEW_H = 460
const sx = (x: number) => ((x + 5) / 10) * VIEW_W
const sy = (y: number) => ((3.6 - y) / 7.2) * VIEW_H
const clip = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
const X_TICKS = [-4, -3, -2, -1, 1, 2, 3, 4]
const Y_TICKS = [-3, -2, -1, 1, 2, 3]
const mName = (m: Metric) => (m === 'l2' ? 'L2' : 'cos')
const cTxt = (c: number) => (c < 0 ? `(${fmt(c)})` : fmt(c))
const R_META = (r: Role) => ({ '--rc': ROLES[r].color, '--rbg': ROLES[r].bg }) as CSSProperties
const BADGE: Record<Role, { dx: number; dy: number }> = { a: { dx: 13, dy: -12 }, p: { dx: -13, dy: -12 }, n: { dx: -13, dy: 12 } }

export default function MetricLearning() {
  const base = getPreset(DEFAULT_PRESET)
  const [presetId, setPresetId] = useState(base.id)
  const [points, setPoints] = useState<Pt[]>(() => clonePoints(base.points))
  const [tri, setTri] = useState<Triplet>(() => ({ ...base.triplet }))
  const [metric, setMetric] = useState<Metric>(base.metric)
  const [margin, setMargin] = useState(base.margin)
  const [lr, setLr] = useState(base.lr)
  const [role, setRole] = useState<Role>('a')
  const [playing, setPlaying] = useState(false)
  const [steps, setSteps] = useState(0)
  const [notice, setNotice] = useState('')
  const [dragId, setDragId] = useState<number | null>(null)
  const drag = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null)

  const preset = getPreset(presetId)
  const g = useMemo(() => tripletGrad(points, tri, metric, margin), [points, tri, metric, margin])
  const neighbors = useMemo(() => rankNeighbors(points, tri.a, metric), [points, tri.a, metric])
  const pyCode = useMemo(() => buildPython(points, tri, metric, margin, lr), [points, tri, metric, margin, lr])
  const A = points[tri.a]
  const P = points[tri.p]
  const N = points[tri.n]
  const loss = g.loss
  const gap = g.dan - g.dap
  const cosAP = 1 - dist(A, P, 'cos')
  const cosAN = 1 - dist(A, N, 'cos')
  const dapCos = dist(A, P, 'cos')
  const danCos = dist(A, N, 'cos')
  const nbMax = neighbors[neighbors.length - 1]?.dist ?? 1
  const hits3 = knnHits(neighbors, 3)
  const rmeta = ROLES[role]
  const activeIdx = tri[role]
  const activePt = points[activeIdx]
  const cosZero = metric === 'cos' && [A, P, N].some((q) => Math.hypot(q.x, q.y) <= EPS)
  const cards = [
    { k: 'a', name: `d(A,P) · ${mName(metric)}`, val: g.dap, sub: `cos ${fmt(cosAP)} · d_cos ${fmt(dapCos)}` },
    { k: 'n', name: `d(A,N) · ${mName(metric)}`, val: g.dan, sub: `cos ${fmt(cosAN)} · d_cos ${fmt(danCos)}` },
    {
      k: loss <= 0 ? 'ok' : 'loss', name: 'Triplet loss', val: loss,
      sub: loss > 0 ? `m − зазор = ${fmt(margin - gap)}` : `зазор ${fmt(gap)} ≥ m = ${fmt(margin, 2)}`,
    },
  ]

  /* ---------- Действия ---------- */

  const resetRun = () => { setPlaying(false); setSteps(0) }

  const choosePreset = (id: string) => {
    const p = getPreset(id)
    setPresetId(p.id); setPoints(clonePoints(p.points)); setTri({ ...p.triplet }); setMetric(p.metric)
    setMargin(p.margin); setLr(p.lr); setRole('a'); resetRun(); setNotice('')
  }

  const editPoints = (next: (prev: Pt[]) => Pt[]) => { setPoints(next); resetRun(); setNotice('') }

  const setAnchor = (id: number) => {
    setTri(anchorTriplet(points, tri, id, metric)); resetRun(); setNotice('')
  }

  const assignPoint = (id: number) => {
    if (role === 'a') return setAnchor(id)
    if (role === 'p') {
      if (id === tri.a || points[id].cls !== A.cls) {
        return setNotice(`P — positive — должен быть из класса «${CLASSES[A.cls].name}» и не совпадать с A.`)
      }
      setTri((t) => ({ ...t, p: id }))
    } else {
      if (points[id].cls === A.cls) return setNotice(`N — negative — нужен из другого класса, а не из «${CLASSES[A.cls].name}».`)
      setTri((t) => ({ ...t, n: id }))
    }
    resetRun(); setNotice('')
  }

  const pickNeighbor = (index: number, same: boolean) => {
    if (same) { setTri((t) => ({ ...t, p: index })); setRole('p'); setNotice('') }
    else { setTri((t) => ({ ...t, n: index })); setRole('n'); setNotice(`Сосед «${points[index].name}» выбран как N: он из чужого класса.`) }
    resetRun()
  }

  const mine = () => {
    const hard = mineHard(points, tri.a, metric)
    setTri({ a: tri.a, p: hard.p, n: hard.n }); setRole('a'); resetRun()
    setNotice(`Hard mining: P = ${points[hard.p].name} — самый далёкий «свой»; N = ${points[hard.n].name} — самый близкий «чужой».`)
  }

  const togglePlay = () => { setNotice(''); setPlaying((v) => !v) }

  const stepOnce = () => {
    if (loss <= 0) return
    setPoints((prev) => applyGradientStep(prev, tri, metric, margin, lr)); setSteps((s) => s + 1); setNotice('')
  }

  useEffect(() => {
    if (!playing) return
    if (loss <= 0) { setPlaying(false); return }
    const timer = window.setTimeout(() => {
      setPoints((prev) => applyGradientStep(prev, tri, metric, margin, lr)); setSteps((s) => s + 1)
    }, 360)
    return () => window.clearTimeout(timer)
  }, [playing, loss, points, tri, metric, margin, lr])

  /* ---------- Перетаскивание и выбор точек ---------- */

  const pointDown = (e: ReactPointerEvent<SVGGElement>, id: number) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { id, x: e.clientX, y: e.clientY, moved: false }
    setDragId(id)
  }

  const pointMove = (e: ReactPointerEvent<SVGGElement>) => {
    const d = drag.current
    if (!d) return
    if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) > 3) d.moved = true
    if (!d.moved) return
    const svg = e.currentTarget.ownerSVGElement
    if (!svg) return
    const r = svg.getBoundingClientRect()
    const x = -5 + ((e.clientX - r.left) / r.width) * 10
    const y = 3.6 - ((e.clientY - r.top) / r.height) * 7.2
    editPoints((prev) => movePoint(prev, d.id, x, y))
  }

  const pointUp = (e: ReactPointerEvent<SVGGElement>) => {
    const d = drag.current
    drag.current = null; setDragId(null)
    if (!d) return
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
    if (!d.moved) assignPoint(d.id)
  }

  const pointCancel = () => { drag.current = null; setDragId(null) }

  /* ---------- Тексты и геометрия графика ---------- */

  let insight = `A «${A.name}» должен быть ближе к P «${P.name}» (d = ${fmt(g.dap)}), чем к N «${N.name}» (d = ${fmt(g.dan)}), с зазором не меньше ${fmt(margin, 2)}. `
  if (loss > 0) {
    insight += `Сейчас зазор ${fmt(gap)} меньше отступа, поэтому loss = ${fmt(loss)} > 0. `
    if (cosZero) {
      insight += 'Один из векторов нулевой: для cos принято cos = 0 и градиент 0, поэтому шаг не сдвинет точки — уберите точку из (0; 0). '
    } else if (g.dap <= EPS && g.dan <= EPS) {
      insight += 'd(A,P) = d(A,N) = 0: все три точки совпали, loss = m, а субградиент равен нулю — шаг их не сдвинет, раздвиньте точки. '
    } else if (g.dap <= EPS) insight += metric === 'l2'
      ? 'd(A,P) = 0: субградиент нормы в нуле равен 0, поэтому P пока стоит, а A и N расходятся. '
      : 'd_cos(A,P) = 0: направления совпали, градиент здесь нулевой — A и N меняют направление. '
    else if (g.dan <= EPS) insight += 'd(A,N) = 0: вклад расстояния до N в нуле берём равным 0. '
    else insight += metric === 'l2'
      ? 'Шаг градиента приблизит P к A и оттолкнёт N. '
      : 'Шаг градиента повернёт P к A по направлению, а N — от A. '
  } else {
    insight += `Зазор ${fmt(gap)} уже не меньше отступа ${fmt(margin, 2)}, поэтому loss = 0 и градиент нулевой: тройка разделена. `
  }

  const ga = `(${fmt(g.ga[0])}; ${fmt(g.ga[1])})`
  const gp = `(${fmt(g.gp[0])}; ${fmt(g.gp[1])})`
  const gn = `(${fmt(g.gn[0])}; ${fmt(g.gn[1])})`
  const ax = sx(A.x), ay = sy(A.y), px = sx(P.x), py = sy(P.y), nx = sx(N.x), ny = sy(N.y)
  const apDx = px - ax, apDy = py - ay, apLen = Math.hypot(apDx, apDy) || 1
  const anDx = nx - ax, anDy = ny - ay, anLen = Math.hypot(anDx, anDy) || 1
  const apLab = apLen < 25
    ? { x: clip(ax, 38, 602), y: clip(ay - 29, 16, 444) }
    : { x: clip((ax + px) / 2 - (apDy / apLen) * 13, 38, 602), y: clip((ay + py) / 2 + (apDx / apLen) * 13, 16, 444) }
  const anLab = anLen < 25
    ? { x: clip(nx + 38, 38, 602), y: clip(ny - 1, 16, 444) }
    : { x: clip((ax + nx) / 2 + (anDy / anLen) * 13, 38, 602), y: clip((ay + ny) / 2 - (anDx / anLen) * 13, 16, 444) }
  const roleAt = (i: number): Role | null => (i === tri.a ? 'a' : i === tri.p ? 'p' : i === tri.n ? 'n' : null)

  return (
    <div className="ml12">
      <div className="ml12-head">
        <div>
          <h1>Metric learning <span className="badge">L12 · Обучение представлений</span></h1>
          <p className="ml12-lead">
            Эмбеддинги хороши, когда свои объекты в них рядом, а чужие — далеко. Перетаскивайте точки, выбирайте триплет
            A–P–N и уменьшайте triplet loss градиентом. Это учебные 2D-векторы, а не обученная сеть.
          </p>
        </div>
        <div className="ml12-links">
          <a className="secondary" href="#lab/l12/ae"><Layers size={16} />AE · MNIST</a>
          <a className="secondary" href="#lab/l12/vae"><Sparkles size={16} />VAE</a>
          <a className="secondary" href="#lab/l12/cvae"><Workflow size={16} />CVAE</a>
          <a className="secondary" href="#lab/l12/clip"><Target size={16} />CLIP</a>
          <a className="secondary" href="#course/11/1"><BookOpen size={16} />Теория</a>
          <a className="secondary" href="#course/exercises/l12"><CircleCheck size={16} />Упражнения</a>
        </div>
      </div>

      <section className="ml12-insight" aria-label="Главный результат тройки">
        <div className="ml12-insight-lead">
          <span className="ml12-kicker"><Sparkles size={14} aria-hidden="true" />Пример «{preset.name}» · {mName(metric)} · отступ {fmt(margin, 2)}</span>
          <p>{insight}</p>
        </div>
        <div className="ml12-ins-cards">
          {cards.map((c) => (
            <div key={c.k} className={`ml12-ins-card ml12-ins-${c.k}`}>
              <span className="ml12-ins-name">{c.name}</span>
              <b>{fmt(c.val)}</b>
              <small>{c.sub}</small>
            </div>
          ))}
        </div>
      </section>

      <div className="ml12-grid">
        {/* Управление */}
        <section className="panel ml12-card ml12-side" aria-label="Настройки обучения">
          <div className="panel-head ml12-mhead">
            <SlidersHorizontal size={19} />
            <h2>Управление</h2>
            <button type="button" className="icon" title="Сбросить пример" aria-label="Сбросить пример" onClick={() => choosePreset(presetId)}>
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="ml12-sidebody">
            <section className="ml12-field">
              <span className="ml12-label">Ручные примеры</span>
              <div className="ml12-chips" role="group" aria-label="Примеры троек">
                {PRESETS.map((p) => (
                  <button key={p.id} type="button" aria-pressed={presetId === p.id} onClick={() => choosePreset(p.id)}>{p.name}</button>
                ))}
              </div>
              <small className="ml12-note">{preset.hint}</small>
            </section>

            <section className="ml12-field">
              <div className="ml12-field-head">
                <span className="ml12-label">Тройка A · P · N</span>
                <span className="ml12-count">клик по точке → {rmeta.letter}</span>
              </div>
              <div className="ml12-roles" role="group" aria-label="Роли и выбор точек">
                {ROLE_KEYS.map((r) => {
                  const meta = ROLES[r]
                  const options = points.map((_, i) => i).filter((i) => r === 'a' ||
                    (r === 'p' ? i !== tri.a && points[i].cls === A.cls : points[i].cls !== A.cls))
                  return (
                    <div key={r} className={`ml12-role${role === r ? ' ml12-role-on' : ''}`} style={R_META(r)}>
                      <button type="button" className="ml12-rbadge" aria-pressed={role === r} title={`${meta.letter} — ${meta.name} (${meta.ru}). Сделать роль активной для клика по графику.`}
                        onClick={() => { setRole(r); setNotice('') }}>{meta.letter}</button>
                      <select className="ml12-select" aria-label={`${meta.name}: точка для роли ${meta.letter}`} title={`${meta.name} (${meta.ru})`} value={tri[r]}
                        onChange={(e) => {
                          const id = Number(e.target.value)
                          if (r === 'a') setAnchor(id)
                          else { setTri((t) => ({ ...t, [r]: id })); resetRun(); setNotice('') }
                        }}>
                        {options.map((i) => <option key={i} value={i}>{points[i].name} · {CLASSES[points[i].cls].name}</option>)}
                      </select>
                    </div>
                  )
                })}
              </div>
              <small className="ml12-note">A — anchor (якорь), P — positive (тот же класс), N — negative (другой класс).</small>
              {notice && <div className="ml12-notice" role="status"><Lightbulb size={14} aria-hidden="true" /><span>{notice}</span></div>}
            </section>

            <section className="ml12-field ml12-coords">
              <div className="ml12-field-head">
                <span className="ml12-label">Координаты {rmeta.letter} · {activePt.name}</span>
                <span className="ml12-count">вручную</span>
              </div>
              {(['x', 'y'] as const).map((axis) => {
                const v = activePt[axis]
                const lim = axis === 'x' ? X_LIM : Y_LIM
                return (
                  <label key={axis} className="ml12-slrow">
                    <span>{axis.toUpperCase()}</span>
                    <input className="ml12-range" type="range" min={-lim} max={lim} step={0.05} value={v} aria-label={`Координата ${axis} точки ${activePt.name}`}
                      style={{ '--p': `${((v + lim) / (2 * lim)) * 100}%` } as CSSProperties}
                      onChange={(e) => {
                        const nv = Number(e.target.value)
                        editPoints((prev) => movePoint(prev, activeIdx, axis === 'x' ? nv : prev[activeIdx].x, axis === 'y' ? nv : prev[activeIdx].y))
                      }} />
                    <b>{fmt(v, 2)}</b>
                  </label>
                )
              })}
            </section>

            <section className="ml12-field">
              <span className="ml12-label">Расстояние в triplet loss</span>
              <div className="ml12-seg" role="group" aria-label="Метрика расстояния">
                {(['l2', 'cos'] as Metric[]).map((m) => (
                  <button key={m} type="button" aria-pressed={metric === m}
                    onClick={() => { if (m !== metric) { setMetric(m); resetRun(); setNotice('') } }}>
                    {m === 'l2' ? 'L2 · евклидово' : 'cos · 1 − cos'}
                  </button>
                ))}
              </div>
              <div className="ml12-sliders">
                <label className="ml12-slrow">
                  <span>Отступ m</span>
                  <input className="ml12-range" type="range" min={0} max={2} step={0.05} value={margin} aria-label="Отступ margin"
                    style={{ '--p': `${(margin / 2) * 100}%` } as CSSProperties}
                    onChange={(e) => { setMargin(Number(e.target.value)); resetRun(); setNotice('') }} />
                  <b>{fmt(margin, 2)}</b>
                </label>
                <label className="ml12-slrow">
                  <span>Шаг η</span>
                  <input className="ml12-range" type="range" min={0.01} max={0.2} step={0.01} value={lr} aria-label="Скорость обучения"
                    style={{ '--p': `${((lr - 0.01) / 0.19) * 100}%` } as CSSProperties}
                    onChange={(e) => { setLr(Number(e.target.value)); setPlaying(false) }} />
                  <b>{fmt(lr, 2)}</b>
                </label>
              </div>
              <small className="ml12-note">
                {metric === 'l2' ? 'L2: d = ‖x − y‖₂. Растёт линейно с расстоянием на графике.'
                  : 'cos: d = 1 − cos(x, y) ∈ [0, 2]. Важны направления векторов, а не длины.'}
              </small>
            </section>

            <div className="ml12-actions">
              <button type="button" className="ml12-btn ml12-btn-accent" disabled={loss <= 0} onClick={stepOnce}>
                <StepForward size={15} aria-hidden="true" />Шаг градиента
              </button>
              <button type="button" className={`ml12-btn${playing ? ' ml12-btn-live' : ''}`} disabled={loss <= 0 && !playing} onClick={togglePlay}>
                {playing ? <Pause size={15} aria-hidden="true" /> : <Play size={15} aria-hidden="true" />}{playing ? 'Пауза' : 'Запустить'}
              </button>
              <button type="button" className="ml12-btn" onClick={mine} title="Выбрать самый далёкий свой P и самый близкий чужой N">
                <Pickaxe size={15} aria-hidden="true" />Hard mining
              </button>
              <button type="button" className="ml12-btn" onClick={() => choosePreset(presetId)} title="Вернуть пример в исходное состояние">
                <RotateCcw size={15} aria-hidden="true" />Сброс
              </button>
            </div>

            <div className="ml12-siam">
              <span className="ml12-siam-title"><GitCompareArrows size={15} aria-hidden="true" />Аналогия с сиамской сетью</span>
              <div className="ml12-siam-diagram" aria-hidden="true">
                <span>x<sub>A</sub></span><i>→</i><b>f<sub>θ</sub>(·)</b><i>→</i><em>z<sub>A</sub></em>
                <span>x<sub>P</sub></span><i>→</i><b>f<sub>θ</sub>(·)</b><i>→</i><em>z<sub>P</sub></em>
              </div>
              <p>
                Два объекта проходят через один и тот же энкодер f<sub>θ</sub> с общими весами, а loss сравнивает их эмбеддинги.
                Здесь энкодер уже «заморожен»: z — это точки на графике, и мы двигаем их напрямую.
              </p>
            </div>
            <div className="ml12-tip">
              <Info size={15} aria-hidden="true" />
              <span><b>Учебные векторы.</b> Это не обученная сеть: настоящий энкодер и поиск по MNIST — отдельно в <a href="#lab/l12/ae">AE · MNIST</a>.</span>
            </div>
          </div>
        </section>

        {/* График эмбеддингов */}
        <section className="panel ml12-card ml12-chart" aria-label="Двумерные эмбеддинги">
          <div className="panel-head ml12-mhead">
            <Workflow size={19} />
            <h2>Эмбеддинги на плоскости</h2>
            <span className="ml12-pill">клик → {rmeta.name} · {rmeta.letter}</span>
          </div>
          <div className="ml12-chartbody">
            <div className="ml12-legend" aria-hidden="true">
              {CLASSES.map((c) => <span key={c.name}><i className="ml12-dot" style={{ background: c.color }} />{c.name}</span>)}
              {ROLE_KEYS.map((r) => <span key={r}><i className="ml12-ring" style={{ borderColor: ROLES[r].color }} />{ROLES[r].letter} · {ROLES[r].name}</span>)}
            </div>
            <div className="ml12-plotwrap">
              <svg className={`ml12-svg${dragId !== null ? ' ml12-dragging' : ''}`} viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} role="group"
                aria-label="Двумерное пространство эмбеддингов: точки трёх классов, линии от anchor к positive и negative">
                {X_TICKS.map((t) => <line key={`gx${t}`} className="ml12-gridline" x1={sx(t)} y1="0" x2={sx(t)} y2={VIEW_H} />)}
                {Y_TICKS.map((t) => <line key={`gy${t}`} className="ml12-gridline" x1="0" y1={sy(t)} x2={VIEW_W} y2={sy(t)} />)}
                <line className="ml12-axis" x1={sx(0)} y1="0" x2={sx(0)} y2={VIEW_H} />
                <line className="ml12-axis" x1="0" y1={sy(0)} x2={VIEW_W} y2={sy(0)} />
                {X_TICKS.map((t) => <text key={`tx${t}`} className="ml12-tick" x={sx(t)} y={VIEW_H - 6} textAnchor="middle">{t}</text>)}
                {Y_TICKS.map((t) => <text key={`ty${t}`} className="ml12-tick" x="7" y={sy(t) - 4}>{t}</text>)}
                {g.dap > EPS && <line className="ml12-line-ap" x1={ax} y1={ay} x2={px} y2={py} />}
                {g.dan > EPS && <line className="ml12-line-an" x1={ax} y1={ay} x2={nx} y2={ny} />}
                <text className="ml12-linelabel ml12-ll-ap" x={apLab.x} y={apLab.y} textAnchor="middle">d(A,P) = {fmt(g.dap)}</text>
                <text className="ml12-linelabel ml12-ll-an" x={anLab.x} y={anLab.y} textAnchor="middle">d(A,N) = {fmt(g.dan)}</text>
                {points.map((p, i) => {
                  const cx = sx(p.x), cy = sy(p.y), r = roleAt(i), rm = r ? ROLES[r] : null
                  const labelDx = r === 'a' ? -16 : r === 'p' ? 16 : 0
                  const labelDy = r === 'n' && (Math.hypot(cx - ax, cy - ay) < 8 || Math.hypot(cx - px, cy - py) < 8) ? 40 : 25
                  return (
                    <g key={i} className={`ml12-pt${dragId === i ? ' ml12-pt-drag' : ''}`} role="button" tabIndex={0}
                      aria-label={`${p.name}, класс ${CLASSES[p.cls].name}${rm ? `, роль ${rm.name}` : ''}. Клик — выбрать как ${rmeta.letter}.`}
                      onPointerDown={(e) => pointDown(e, i)} onPointerMove={pointMove} onPointerUp={pointUp} onPointerCancel={pointCancel}
                      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); assignPoint(i) } }}>
                      {rm && <circle className="ml12-pt-ring" cx={cx} cy={cy} r={r === 'a' ? 18 : 15.5} style={{ stroke: rm.color }} />}
                      <circle className="ml12-pt-dot" cx={cx} cy={cy} r={9.5} style={{ fill: CLASSES[p.cls].color }} />
                      {r && rm && <>
                        <circle className="ml12-pt-badge" cx={cx + BADGE[r].dx} cy={cy + BADGE[r].dy} r={8.5} style={{ fill: rm.color }} />
                        <text className="ml12-pt-badgetext" x={cx + BADGE[r].dx} y={cy + BADGE[r].dy + 3.6} textAnchor="middle">{rm.letter}</text>
                      </>}
                      <text className="ml12-ptlabel" x={cx + labelDx} y={cy + labelDy} textAnchor="middle" style={{ fill: CLASSES[p.cls].color }}>{p.name}</text>
                    </g>
                  )
                })}
              </svg>
            </div>
            <p className="ml12-note ml12-chartnote">
              Тяните любую точку мышью или пальцем. Клик без перетаскивания назначает её активной роли{' '}
              <b>{rmeta.letter} · {rmeta.name}</b>; активную роль можно сменить кнопками A, P, N слева.
            </p>
          </div>
        </section>

        {/* Расчёт */}
        <section className="panel ml12-card ml12-calc" aria-label="Расчёт расстояний, loss и градиента">
          <div className="panel-head ml12-mhead">
            <Sigma size={19} />
            <h2>Расчёт triplet loss</h2>
            <span className="ml12-pill">{mName(metric)} · m = {fmt(margin, 2)}</span>
          </div>
          <div className="ml12-body">
            <div className="ml12-vecs">
              {ROLE_KEYS.map((r) => {
                const p = points[tri[r]]
                return (
                  <div key={r} className="ml12-vec" style={R_META(r)}>
                    <div className="ml12-vec-top"><span className="ml12-vlabel">{ROLES[r].letter} · {ROLES[r].name}</span><span className="ml12-vname">{p.name}</span></div>
                    <div className="ml12-vchips"><span>x = {fmt(p.x, 2)}</span><span>y = {fmt(p.y, 2)}</span></div>
                  </div>
                )
              })}
            </div>

            {([['P', P, g.dap], ['N', N, g.dan]] as const).map(([L, Q, d]) => (
              <div key={L} className="ml12-eq">
                {metric === 'l2'
                  ? <>d(A,{L}) = ‖A − {L}‖₂ = √(({fmt(A.x - Q.x)})² + ({fmt(A.y - Q.y)})²) = <b>{fmt(d)}</b></>
                  : <>d_cos(A,{L}) = 1 − (A·{L})/(‖A‖‖{L}‖) = 1 − {cTxt(L === 'P' ? cosAP : cosAN)} = <b>{fmt(d)}</b></>}
              </div>
            ))}
            <div className="ml12-eq ml12-eq-cos">
              cos(A,P) = {fmt(cosAP)} → d_cos = {fmt(dapCos)} · cos(A,N) = {fmt(cosAN)} → d_cos = {fmt(danCos)}
              {metric === 'l2' && <span className="ml12-eq-note"> · для сравнения</span>}
            </div>
            <div className={`ml12-eq ml12-eq-loss${loss <= 0 ? ' ml12-eq-ok' : ''}`}>
              L = max(0, d(A,P) − d(A,N) + m) = max(0, {fmt(g.dap)} − {fmt(g.dan)} + {fmt(margin, 2)}) = max(0, {fmt(margin - gap)}) = <b>{fmt(loss)}</b>
              <span className="ml12-eq-note"> · {loss > 0 ? 'градиент активен' : 'max сработал: loss = 0'}</span>
            </div>

            {(cosZero || g.dap <= EPS || g.dan <= EPS) && (
              <div className="ml12-zero-note">
                <b>Нули и вырожденные случаи.</b> {g.dap <= EPS && 'd(A,P) = 0: '}{g.dan <= EPS && 'd(A,N) = 0: '}{cosZero && 'есть нулевой вектор: '}
                {metric === 'l2' ? 'субградиент ‖x − y‖₂ в нуле берём равным (0; 0) — без деления на ноль.'
                  : cosZero ? 'для cos при ‖x‖ = 0 принято cos = 0 и градиент 0, поэтому шаг не сдвинет эту точку — уберите её из (0; 0).'
                    : 'при совпадающих направлениях cos = ±1, а градиент d_cos в такой точке равен нулю.'}
              </div>
            )}

            {loss > 0 ? (
              <div className="ml12-gradbox">
                <div className="ml12-grad-head">
                  <span>Градиент: ∂L/∂x = ∂d(A,P)/∂x − ∂d(A,N)/∂x</span>
                  <small>η = {fmt(lr, 2)} · шагов: {steps}</small>
                </div>
                <div className="ml12-grads">
                  <span className="ml12-grad" style={R_META('a')}><b>A</b> {ga}</span>
                  <span className="ml12-grad" style={R_META('p')}><b>P</b> {gp}</span>
                  <span className="ml12-grad" style={R_META('n')}><b>N</b> {gn}</span>
                </div>
                <small className="ml12-note">
                  Шаг: x ← x − η·∇ₓL для A, P и N; остальные точки неподвижны.
                  {metric === 'l2' ? ' L2: ∇ₓd(x,y) = (x−y)/‖x−y‖.' : ' cos: ∇ₓd = cos·x/‖x‖² − y/(‖x‖‖y‖).'}{' '}
                  При d = 0 субградиент L2 равен 0; если совпали все три точки, loss = m и шаг их не сдвинет — раздвиньте точки.
                </small>
              </div>
            ) : (
              <div className="ml12-gradbox ml12-grad-ok">
                <b>Градиент равен (0; 0) у всех трёх точек.</b> Loss уже 0, шаг ничего не изменит. Увеличьте отступ m
                или передвиньте N ближе к A, чтобы снова получить L &gt; 0.
              </div>
            )}
          </div>
        </section>

        {/* Соседи и mining */}
        <section className="panel ml12-card ml12-neigh" aria-label="Ранжирование соседей и hard mining">
          <div className="panel-head ml12-mhead">
            <Layers size={19} />
            <h2>Соседи A и mining</h2>
            <span className="ml12-pill">{mName(metric)} · {A.name}</span>
          </div>
          <div className="ml12-body">
            <div className="ml12-nb-sum">
              <span className={`ml12-stat${hits3 >= 2 ? ' ml12-stat-good' : ' ml12-stat-bad'}`}>своих в топ-3: {hits3} из 3</span>
              <span className="ml12-stat">лидер: {points[neighbors[0]?.index]?.name} · {fmt(neighbors[0]?.dist ?? 0)}</span>
            </div>
            <div className="ml12-nb-list" aria-label="Соседи anchor по возрастанию расстояния">
              {neighbors.map((nb, k) => {
                const q = points[nb.index], onP = nb.index === tri.p, onN = nb.index === tri.n
                return (
                  <button key={nb.index} type="button"
                    className={`ml12-nb ${nb.same ? 'ml12-nb-same' : 'ml12-nb-other'}${onP ? ' ml12-nb-on-p' : ''}${onN ? ' ml12-nb-on-n' : ''}`}
                    title={`${q.name}: ${nb.same ? 'свой класс' : 'чужой класс'}, d = ${fmt(nb.dist)}. Клик — выбрать как ${nb.same ? 'P' : 'N'}.`}
                    onClick={() => pickNeighbor(nb.index, nb.same)}>
                    <span className="ml12-nb-rank">{k + 1}</span>
                    <i className="ml12-dot" style={{ background: CLASSES[q.cls].color }} />
                    <span className="ml12-nb-name">{q.name}</span>
                    <span className="ml12-nb-bar" aria-hidden="true"><i style={{ width: `${Math.max(0, Math.min(100, (nb.dist / (nbMax || 1)) * 100))}%` }} /></span>
                    <b>{fmt(nb.dist)}</b>
                  </button>
                )
              })}
            </div>
            <p className="ml12-note ml12-nb-note">
              Клик по соседу назначает его в P (свой класс, зелёная подсветка) или N (чужой, красная). <b>Hard mining</b>{' '}
              берёт самый далёкий свой P и самый близкий чужой N — это самые трудные примеры для текущего A.
            </p>
          </div>
        </section>

        {/* Python */}
        <details className="panel ml12-card ml12-code">
          <summary className="ml12-code-summary">
            <span className="ml12-code-title"><Code2 size={17} aria-hidden="true" />Python · текущие значения, только стандартная библиотека</span>
            <button type="button" className="ml12-code-dl" onClick={(event) => {
              event.preventDefault(); event.stopPropagation()
              download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L12-metric-learning.py')
            }}><Download size={14} aria-hidden="true" />Скачать .py</button>
            <ChevronDown size={17} className="ml12-code-chevron" aria-hidden="true" />
          </summary>
          <div className="ml12-code-body">
            <p className="ml12-note">
              Автономный скрипт без зависимостей: подставляет текущие точки, тройку, метрику, отступ и шаг обучения, печатает
              L2, cos, loss и градиент, проверяет градиент центральной разностью и делает один шаг. Запуск:{' '}
              <code>python L12-metric-learning.py</code>
            </p>
            <pre className="ml12-pre" tabIndex={0}>{pyCode}</pre>
          </div>
        </details>
      </div>
    </div>
  )
}
