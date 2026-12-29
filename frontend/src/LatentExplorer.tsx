import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type PointerEvent as RPointerEvent, type ReactNode } from 'react'
import { Brush, Dices, Eraser, Image as ImageIcon, Info, Layers, LoaderCircle, Play, RotateCcw, SlidersHorizontal, Sparkles, TriangleAlert } from 'lucide-react'
import { api } from './api'
import { Digit } from './DigitCanvas'
import './latentExplorer.css'

export { Digit } from './DigitCanvas'

export type LatentVariant = 'ae' | 'vae' | 'cvae'
export type LatentPreview = { label: number; image: number[]; reconstruction: number[]; z: number[]; mse: number }
export type LatentExplorerProps = { runId: string; variant: LatentVariant; latent: number; preview: LatentPreview[]; disabled: boolean; onBusy: (value: boolean) => void }

type Neighbor = { label: number; image: number[]; distance: number }
type PredictResponse = { input: number[]; reconstruction: number[]; mu: number[]; sigma: number[]; decoded: number[]; interpolation: number[][]; generated: number[][]; transfer: number[][]; neighbors: Neighbor[]; mse: number }
type Snapshot = { sig: string; a: number; b: number; label: number; noise: number; seed: number; isDraw: boolean; clean: number[]; appliedZ: number[] | null; data: PredictResponse }

const VARIANT: Record<LatentVariant, string> = { ae: 'AE', vae: 'VAE', cvae: 'CVAE' }
const BLACK = new Array<number>(784).fill(0)
const fmt = (v: number, d = 3) => Number.isFinite(v) ? (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toLocaleString('ru', { minimumFractionDigits: d, maximumFractionDigits: d }) : '—'
const fmtZ = (v: number) => String(Number(v.toFixed(3)))
const Z_LIMIT = 100

function Panel({ icon, title, sub, aside, children, label, bodyClass = '' }: { icon: ReactNode; title: ReactNode; sub: ReactNode; aside?: ReactNode; children: ReactNode; label: string; bodyClass?: string }) {
  return (
    <section className="panel le12-panel" aria-label={label}>
      <div className="le12-head"><div><h2>{icon}{title}</h2><div className="le12-sub">{sub}</div></div>{aside}</div>
      <div className={`le12-body ${bodyClass}`}>{children}</div>
    </section>
  )
}

function Picker({ title, hint, value, preview, disabled, onPick }: { title: string; hint: string; value: number; preview: LatentPreview[]; disabled: boolean; onPick: (label: number) => void }) {
  return (
    <div className="le12-picker">
      <div className="le12-picker-head"><b>{title}</b><span>{hint}</span></div>
      <div className="le12-picks">
        {preview.map((p) => (
          <button key={p.label} type="button" className={`le12-pick ${value === p.label ? 'is-active' : ''}`} disabled={disabled} aria-pressed={value === p.label} aria-label={`${title}: цифра ${p.label}`} onClick={() => onPick(p.label)}>
            <span className="le12-pick-img"><Digit image={p.image} /></span>
            <span className="le12-pick-num">{p.label}</span>
          </button>
        ))}
      </div>
    </div>
  )
}
function Vector({ name, values, tone }: { name: string; values: number[]; tone: 'mu' | 'sigma' }) {
  return (
    <div className={`le12-vector is-${tone}`}>
      <div className="le12-vector-head"><b>{name}</b><span>{values.length} знач.</span></div>
      <div className="le12-vrow">{values.length ? values.map((v, i) => <span key={i} className="le12-vchip" title={`${name}[${i}] = ${v}`}><i>{i}</i>{fmt(v, 3)}</span>) : <span className="le12-hint">пусто</span>}</div>
    </div>
  )
}
function Tile({ image, title, note }: { image: number[]; title: ReactNode; note: ReactNode }) {
  return <figure className="le12-fig"><div className="le12-tile is-md"><Digit image={image} /></div><figcaption><b>{title}</b><span>{note}</span></figcaption></figure>
}
function Strip({ images, captions, compact, empty }: { images: number[][]; captions?: ReactNode[]; compact?: boolean; empty: string }) {
  if (!images.length) return <p className="le12-empty">{empty}</p>
  return (
    <div className={`le12-strip ${compact ? 'is-compact' : ''}`} style={{ '--le12-cols': Math.min(images.length, 10) } as CSSProperties}>
      {images.map((img, i) => (
        <figure key={i} className="le12-cell"><div className="le12-tile"><Digit image={img} /></div>{captions?.[i] !== undefined && <figcaption>{captions[i]}</figcaption>}</figure>
      ))}
    </div>
  )
}
export default function LatentExplorer({ runId, variant, latent, preview, disabled, onBusy }: LatentExplorerProps) {
  const [a, setA] = useState(0)
  const [b, setB] = useState(1)
  const [label, setLabel] = useState(0)
  const [noise, setNoise] = useState(0.2)
  const [seed, setSeed] = useState('42')
  const [mode, setMode] = useState<'example' | 'draw'>('example')
  const [brush, setBrush] = useState(1.4)
  const [drawVersion, setDrawVersion] = useState(0)
  const [hasInk, setHasInk] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Snapshot | null>(null)
  const [zText, setZText] = useState<string[]>([])
  const [zBase, setZBase] = useState<string[]>([])
  const locked = disabled || busy
  const byLabel = useMemo(() => new Map(preview.map((p) => [p.label, p])), [preview])
  const digits = useMemo(() => { const list: LatentPreview[] = []; for (let d = 0; d < 10; d++) { const p = byLabel.get(d); if (p) list.push(p) } return list }, [byLabel])
  const parsedSeed = /^\d+$/.test(seed.trim()) && Number(seed) <= 1000000 ? Number(seed) : null
  const sig = [runId, variant, a, b, label, noise, seed.trim(), mode, drawVersion].join('|')
  const stale = result !== null && result.sig !== sig
  const r = result?.data ?? null
  const canManual = r !== null && r.mu.length === latent
  const src = byLabel.get(a)
  const emptyDraw = mode === 'draw' && !hasInk
  const gridRef = useRef(new Uint8Array(784))
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const offRef = useRef<HTMLCanvasElement | null>(null)
  const drawingRef = useRef(false)
  const lastRef = useRef<[number, number] | null>(null)
  const brushRef = useRef(brush)
  brushRef.current = brush
  const reqRef = useRef(0)
  const busyRef = useRef(false)
  const onBusyRef = useRef(onBusy)
  onBusyRef.current = onBusy
  useEffect(() => () => { reqRef.current += 1; if (busyRef.current) { busyRef.current = false; onBusyRef.current(false) } }, [])
  const paint = useCallback(() => {
    const canvas = canvasRef.current, off = offRef.current ?? (offRef.current = document.createElement('canvas'))
    off.width = 28; off.height = 28
    const octx = off.getContext('2d'), ctx = canvas?.getContext('2d')
    if (!canvas || !octx || !ctx) return
    const img = octx.createImageData(28, 28), g = gridRef.current
    for (let i = 0; i < 784; i++) { const v = g[i]; img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255 }
    octx.putImageData(img, 0, 0)
    ctx.imageSmoothingEnabled = false
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height)
  }, [])
  useEffect(() => { if (mode === 'draw') paint() }, [mode, paint])
  function stamp(x: number, y: number) {
    const g = gridRef.current, rad = brushRef.current, R = Math.ceil(rad), cx = Math.floor(x), cy = Math.floor(y)
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      const px = cx + dx, py = cy + dy
      if (px < 0 || px > 27 || py < 0 || py > 27) continue
      const d = Math.hypot(px + 0.5 - x, py + 0.5 - y)
      if (d > rad + 0.5) continue
      const v = Math.round(255 * Math.max(0, Math.min(1, (rad + 0.5 - d) / Math.max(0.8, rad)))), i = py * 28 + px
      if (v > g[i]) g[i] = v
    }
  }
  const at = (e: RPointerEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect()
    return [((e.clientX - rect.left) / rect.width) * 28, ((e.clientY - rect.top) / rect.height) * 28]
  }
  function down(e: RPointerEvent<HTMLCanvasElement>) {
    if (locked || (e.pointerType === 'mouse' && e.button !== 0)) return
    e.preventDefault()
    e.currentTarget.setPointerCapture(e.pointerId)
    const p = at(e)
    drawingRef.current = true; lastRef.current = p
    stamp(p[0], p[1]); paint()
  }
  function move(e: RPointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current || !lastRef.current) return
    e.preventDefault()
    const [x, y] = at(e), [lx, ly] = lastRef.current
    const steps = Math.max(1, Math.ceil(Math.hypot(x - lx, y - ly) / 0.35))
    for (let s = 1; s <= steps; s++) stamp(lx + ((x - lx) * s) / steps, ly + ((y - ly) * s) / steps)
    lastRef.current = [x, y]; paint()
  }
  function up(e: RPointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return
    drawingRef.current = false; lastRef.current = null
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
    setHasInk(gridRef.current.some((v) => v > 0)); setDrawVersion((v) => v + 1)
  }
  function clearDrawing() {
    gridRef.current.fill(0); paint(); setHasInk(false); setDrawVersion((v) => v + 1)
  }

  const parsedZ = useMemo(() => {
    if (latent <= 0 || zText.length !== latent) return null
    const vals: number[] = []
    for (const t of zText) {
      const raw = t.trim().replace(',', '.'), v = raw === '' ? NaN : Number(raw)
      if (!Number.isFinite(v) || v < -Z_LIMIT || v > Z_LIMIT) return null
      vals.push(v)
    }
    return vals
  }, [zText, latent])
  const zDirty = zText.some((t, i) => t.trim() !== zBase[i])

  function pickA(d: number) {
    setA(d)
    if (variant === 'cvae') setLabel(d)
  }

  async function run(z: number[] | null) {
    if (locked) return
    const draw = mode === 'draw', drawing = Array.from(gridRef.current)
    if (draw && !drawing.some((v) => v > 0)) { setError('Сначала нарисуйте цифру на холсте.'); return }
    if (parsedSeed === null) { setError('Seed должен быть целым числом от 0 до 1 000 000.'); return }
    const clean = draw ? drawing : byLabel.get(a)?.image ?? BLACK
    const body = { a, b, label, noise, seed: parsedSeed, image: draw ? drawing : null, z }
    const snap: Omit<Snapshot, 'data'> = { sig, a, b, label, noise, seed: parsedSeed, isDraw: draw, clean, appliedZ: z }
    const id = ++reqRef.current
    setBusy(true); busyRef.current = true; onBusyRef.current(true); setError('')
    try {
      const data = await api<PredictResponse>(`latent/${runId}/predict`, body)
      if (id !== reqRef.current) return
      setResult({ ...snap, data })
      const next = z ? [...zText] : data.mu.map(fmtZ)
      setZText(next); setZBase(next)
    } catch (err) {
      if (id === reqRef.current) setError(err instanceof Error ? err.message : 'Не удалось выполнить запрос.')
    } finally {
      if (id === reqRef.current) { busyRef.current = false; setBusy(false); onBusyRef.current(false) }
    }
  }
  function applyZ() { if (parsedZ && !stale && !locked) void run(parsedZ) }
  function resetZ() {
    if (!result || stale || locked) return
    if (result.appliedZ !== null) { void run(null); return }
    const muText = result.data.mu.map(fmtZ)
    setZText(muText); setZBase(muText)
  }

  const headTag = <span className="le12-tag is-selected">{VARIANT[variant]} · размер кода {latent}</span>
  const zHint = parsedZ === null ? `z должен состоять из чисел от −${Z_LIMIT} до ${Z_LIMIT}.` : zDirty ? 'Изменения z ещё не применены — нажмите «Применить z».' : result?.appliedZ ? 'Декодировано по вашему z.' : 'Измените одну координату и посмотрите, как изменится цифра.'

  return (
    <div className="le12-page">
      <section className="panel le12-panel le12-setup" aria-label="Применить лучшую модель">
        <div className="le12-head">
          <div>
            <h2><Sparkles size={18} />Применить лучшую модель {headTag}</h2>
            <div className="le12-sub">
              Выберите цифру A (вход), цифру B (цель интерполяции), шум и seed.{' '}
              {variant === 'cvae' ? 'Для реконструкции используется класс A, для интерполяции и редактирования кода — выбранная метка.' : variant === 'vae' ? 'VAE предсказывает среднее μ и стандартное отклонение σ. Для восстановления используем μ.' : 'Попробуйте найти уровень шума, при котором цифру уже трудно узнать.'}
            </div>
          </div>
        </div>
        <div className="le12-setup-body">
          <div className="le12-col">
            <Picker title="Цифра A" hint={mode === 'draw' ? 'метка вашего рисунка' : 'вход · валидация'} value={a} preview={digits} disabled={locked} onPick={pickA} />
            <Picker title="Цифра B" hint="цель интерполяции · валидация" value={b} preview={digits} disabled={locked} onPick={setB} />
          </div>
          <div className="le12-col">
            <div className="le12-mode" role="tablist" aria-label="Источник цифры A">
              <button type="button" role="tab" aria-selected={mode === 'example'} className={mode === 'example' ? 'is-active' : ''} disabled={locked} onClick={() => setMode('example')}><ImageIcon size={14} />Пример A</button>
              <button type="button" role="tab" aria-selected={mode === 'draw'} className={mode === 'draw' ? 'is-active' : ''} disabled={locked} onClick={() => setMode('draw')}><Brush size={14} />Свой рисунок</button>
            </div>
            {mode === 'example' ? (
              <div className="le12-source">
                <figure>
                  <div className="le12-tile is-lg"><Digit image={src?.image ?? BLACK} /></div>
                  <figcaption><b>Цифра {a}</b><span>оригинал</span></figcaption>
                </figure>
                {src && (
                  <figure>
                    <div className="le12-tile is-lg"><Digit image={src.reconstruction} /></div>
                    <figcaption><b>Реконструкция модели</b><span>MSE {fmt(src.mse, 4)}</span></figcaption>
                  </figure>
                )}
                <p className="le12-hint"><Info size={13} />Справа — результат на чистой цифре. Нажмите «Применить», чтобы сравнить с зашумлённой.</p>
              </div>
            ) : (
              <div className="le12-draw">
                <canvas ref={canvasRef} className="le12-canvas" width={280} height={280} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} aria-label="Холст 28 на 28 для рисования цифры A" />
                <div className="le12-draw-side">
                  <div className="le12-ctrl">
                    <div className="le12-ctrl-head"><span><Brush size={13} />Кисть</span><b>{fmt(brush, 1)}</b></div>
                    <input type="range" min={0.8} max={3} step={0.1} value={brush} disabled={locked} aria-label="Размер кисти" onChange={(e) => setBrush(Number(e.target.value))} />
                  </div>
                  <button type="button" className="secondary le12-btn-sm" disabled={locked} onClick={clearDrawing}><Eraser size={14} />Очистить</button>
                  <p className="le12-hint">Рисуйте мышью или пальцем: холст 28×28, пиксели 0–255, фон чёрный. {hasInk ? 'Рисунок готов — нажмите «Применить».' : 'Нарисуйте цифру.'}</p>
                  {variant === 'cvae' && <p className="le12-hint">Для реконструкции рисунка выберите его класс в строке «Цифра A» (сейчас {a}).</p>}
                </div>
              </div>
            )}
          </div>
        </div>
        <div className="le12-params">
          <div className="le12-ctrl">
            <div className="le12-ctrl-head"><span>Шум на входе</span><b>{fmt(noise, 2)}</b></div>
            <input type="range" min={0} max={0.8} step={0.05} value={noise} disabled={locked} aria-label="Шум на входе" onChange={(e) => setNoise(Number(e.target.value))} />
            <div className="le12-scale"><span>0</span><span>0,8</span></div>
          </div>
          <div className="le12-ctrl">
            <label className="le12-ctrl-head" htmlFor="le12-seed"><span>Seed</span><span className="le12-hint">0…1 000 000</span></label>
            <div className="le12-seedrow">
              <input id="le12-seed" type="number" min={0} max={1000000} step={1} value={seed} disabled={locked} onChange={(e) => setSeed(e.target.value)} />
              <button type="button" className="secondary le12-btn-sm" disabled={locked} title="Случайный seed" aria-label="Случайный seed" onClick={() => setSeed(String(Math.floor(Math.random() * 1000001)))}><Dices size={14} /></button>
            </div>
          </div>
          {variant === 'cvae' && (
            <div className="le12-ctrl">
              <label className="le12-ctrl-head" htmlFor="le12-label"><span>Метка класса</span><span className="le12-hint">CVAE</span></label>
              <select id="le12-label" value={label} disabled={locked} onChange={(e) => setLabel(Number(e.target.value))}>
                {Array.from({ length: 10 }, (_, i) => <option key={i} value={i}>{i}</option>)}
              </select>
            </div>
          )}
          <div className="le12-run">
            <button type="button" className="primary le12-apply" disabled={locked || emptyDraw || parsedSeed === null} onClick={() => void run(null)}>
              {busy ? <LoaderCircle className="le12-spin" size={17} /> : <Play size={17} />}
              {busy ? 'Считаю…' : stale ? 'Обновить результат' : 'Применить'}
            </button>
            <span className="le12-hint">{parsedSeed === null ? 'Seed — целое число 0…1 000 000.' : emptyDraw ? 'Нарисуйте цифру на холсте.' : 'Используются веса лучшей эпохи.'}</span>
          </div>
        </div>
      </section>

      {error && <div className="le12-alert is-error" role="alert"><TriangleAlert size={16} /><div><b>Запрос не выполнен</b><small>{error}</small></div></div>}

      {!result && (
        <section className="panel le12-panel le12-idle" aria-live="polite">
          {busy ? <LoaderCircle className="le12-spin" size={22} /> : <Sparkles size={22} />}
          <div><b>{busy ? 'Модель считает результат…' : 'Результат появится после «Применить»'}</b>
            <p>Сравните восстановленную цифру с оригиналом, найдите похожие цифры и проследите переход от A к B.</p></div>
        </section>
      )}

      {result && stale && (
        <div className="le12-alert is-warning" role="status"><TriangleAlert size={16} /><div><b>Вводы изменились — результат устарел</b>
          <small>Ниже показан расчёт для прежних настроек: A = {result.a}{result.isDraw ? ' (свой рисунок)' : ''}, B = {result.b}{variant === 'cvae' ? `, метка = ${result.label}` : ''}, шум = {fmt(result.noise, 2)}, seed = {result.seed}{result.appliedZ ? ', ручной z' : ''}. Нажмите «Применить», чтобы получить новый результат.</small></div>
        </div>
      )}

      {result && r && (
        <div className={`le12-results ${stale ? 'is-stale' : ''}`} aria-busy={busy}>
          <Panel label="Вход и реконструкция" icon={<ImageIcon size={18} />} title="Вход и реконструкция"
            sub={<>{variant === 'cvae' ? `CVAE: A = ${result.a}${result.isDraw ? ' (свой рисунок)' : ''}, метка для интерполяции — ${result.label}.` : `${VARIANT[variant]}: ${result.isDraw ? 'свой рисунок вместо примера A' : `A = ${result.a}`}, B = ${result.b}, шум ${fmt(result.noise, 2)}.`} MSE — между реконструкцией и чистым оригиналом A.</>}
            aside={<span className="le12-tag is-mse">MSE {fmt(r.mse, 4)}</span>}>
            <div className="le12-recon">
              <Tile image={result.clean} title={`Оригинал · ${result.isDraw ? 'ваш рисунок' : `цифра ${result.a}`}`} note="без шума" />
              <Tile image={r.input} title="Вход с шумом" note={result.noise === 0 ? 'шум 0 — совпадает с оригиналом' : `шум ${fmt(result.noise, 2)}`} />
              <Tile image={r.reconstruction} title="Реконструкция" note={`по коду входа · seed ${result.seed}${variant === 'cvae' ? ` · метка ${result.a}` : ''}`} />
            </div>
          </Panel>

          <Panel label="Код модели" icon={<Layers size={18} />} title={variant === 'ae' ? 'Скрытый код' : 'Параметры распределения: μ и σ'}
            sub={variant === 'ae' ? 'Энкодер вычисляет один вектор z. Можно передать декодеру изменённый код.' : 'При обучении z = μ + σ·ε, где ε — стандартный нормальный шум. Здесь декодер получает μ или ваш вектор z.'}
            aside={canManual && <span className={`le12-tag ${result.appliedZ ? 'is-selected' : ''}`}>{result.appliedZ ? 'Ваш вектор z' : 'Код энкодера'}</span>}
            bodyClass={`le12-code ${canManual ? '' : 'is-single'}`}>
            <div className="le12-vectors">
              <Vector name={variant === 'ae' ? 'z' : 'μ'} values={r.mu} tone="mu" />
              {r.sigma.length > 0 && <Vector name="σ" values={r.sigma} tone="sigma" />}
            </div>
            {canManual && (
              <div className="le12-manual">
                <div className="le12-manual-head"><b><SlidersHorizontal size={14} /> Ручное редактирование z</b><span className="le12-hint">{latent} знач., от −{Z_LIMIT} до {Z_LIMIT}</span></div>
                <div className="le12-zgrid">
                  {zText.map((v, i) => (
                    <label key={i} className="le12-zfield">
                      <span>z{i}</span>
                      <input type="number" step={0.1} min={-Z_LIMIT} max={Z_LIMIT} value={v} disabled={locked || stale} aria-label={`Координата z ${i}`} onChange={(e) => setZText((prev) => prev.map((t, j) => (j === i ? e.target.value : t)))} />
                    </label>
                  ))}
                </div>
                <div className="le12-manual-actions">
                  <button type="button" className="primary le12-btn-sm" disabled={locked || stale || !zDirty || parsedZ === null} onClick={applyZ}><Play size={14} />Применить z</button>
                  <button type="button" className="secondary le12-btn-sm" disabled={locked || stale || (!zDirty && result.appliedZ === null)} onClick={resetZ}><RotateCcw size={14} />Сбросить код</button>
                </div>
                <p className={`le12-hint ${parsedZ === null ? 'is-warn' : ''}`}>{zHint}</p>
                <div className="le12-decoded">
                  <div className="le12-tile is-md"><Digit image={r.decoded} /></div>
                  <div><b>Выход декодера</b><span>{result.appliedZ ? 'ваш вектор z' : 'код энкодера'}{variant === 'cvae' && ` · метка ${result.label}`}</span></div>
                </div>
              </div>
            )}
          </Panel>

          <Panel label="Соседи по коду" icon={<Sparkles size={18} />} title="Соседи по коду" sub="5 ближайших примеров из train по расстоянию L2 между кодом входа и кодами обучающей выборки.">
            <Strip compact images={r.neighbors.map((n) => n.image)} empty="Соседи не найдены."
              captions={r.neighbors.map((n) => <><b>цифра {n.label}</b><i>L2 = {fmt(n.distance, 3)}</i></>)} />
          </Panel>

          <Panel label="Интерполяция" icon={<Layers size={18} />} title="Интерполяция: код A → код B"
            sub={<>На концах — восстановленные изображения по кодам входа и цифры {result.b}. Между ними — линейная смесь кодов.{variant === 'cvae' ? ` Метка для всех девяти изображений — ${result.label}.` : ''}</>}>
            <Strip images={r.interpolation} empty="Интерполяция не вернулась." captions={r.interpolation.map((_, i) => (i === 0 ? '0 · A' : i === 8 ? '8 · B' : String(i)))} />
          </Panel>

          <Panel label="Генерация" icon={<Sparkles size={18} />} title="Генерация из z ~ N(0, 1)"
            sub={variant === 'cvae' ? `Один случайный z (seed ${result.seed}) и 10 классов 0..9 — подписи показывают класс.` : `10 изображений декодера при случайном z ~ N(0, 1) (seed ${result.seed})${variant === 'ae' ? '; у AE латент не нормирован, поэтому выборка может быть шумной.' : '.'}`}>
            <Strip images={r.generated} captions={r.generated.map((_, i) => (variant === 'cvae' ? String(i) : `#${i + 1}`))} empty={variant === 'ae' ? 'Для AE генерация из случайного z не предусмотрена: декодер обучен только на кодах энкодера.' : 'Модель не вернула изображения для генерации.'} />
          </Panel>

          {(variant === 'cvae' || r.transfer.length > 0) && (
            <Panel label="Перенос стиля" icon={<Sparkles size={18} />} title="Перенос стиля (CVAE)" sub="Код входа mu(A) остаётся прежним, а метка класса меняется на 0..9 — так меняется начертание цифры; подписи показывают класс.">
              <Strip images={r.transfer} captions={r.transfer.map((_, i) => String(i))} empty="Перенос стиля доступен только для CVAE." />
            </Panel>
          )}
        </div>
      )}
    </div>
  )
}
