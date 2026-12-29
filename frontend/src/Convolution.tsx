import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import {
  ArrowRight,
  BookOpen,
  BrainCircuit,
  CircleCheck,
  Grid3x3,
  Layers,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  StepBack,
  StepForward,
} from 'lucide-react'
import { api } from './api'
import ConvolutionCode from './ConvolutionCode'
import { clamp, convolve, interestingWindow, poolMap, poolSize, type Grid, type PoolMode } from './convolutionMath'
import './convolution.css'

type Sample = { label: number; pixels: number[][] }
type Preset = 'sobelX' | 'sobelY' | 'sharpen' | 'blur' | 'custom'
type Rgb = [number, number, number]

const KERNELS: Record<Exclude<Preset, 'custom'>, { name: string; m: Grid }> = {
  sobelX: { name: 'Собель X', m: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  sobelY: { name: 'Собель Y', m: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  sharpen: { name: 'Резкость', m: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  blur: { name: 'Размытие', m: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
}
const PRESETS: Exclude<Preset, 'custom'>[] = ['sobelX', 'sobelY', 'sharpen', 'blur']
const ALL_PRESETS: Preset[] = [...PRESETS, 'custom']

const EXAMPLE: Grid = [
  [0, 0, 1, 0, 0],
  [0, 1, 1, 0, 0],
  [1, 0, 1, 0, 0],
  [0, 0, 1, 0, 0],
  [0, 1, 1, 1, 0],
]
const EMPTY28: Grid = Array.from({ length: 28 }, () => Array<number>(28).fill(0))

const POS = '#e8552d'
const NEG = '#2b6ee6'
const ZERO = '#f5f6fb'
const INK = '#1c2033'
const toRgb = (hex: string): Rgb => [
  parseInt(hex.slice(1, 3), 16),
  parseInt(hex.slice(3, 5), 16),
  parseInt(hex.slice(5, 7), 16),
]
const C = { zero: toRgb(ZERO), pos: toRgb(POS), neg: toRgb(NEG), imgBg: toRgb('#f4f5fb'), imgInk: toRgb(INK) }
const cssRgb = (c: Rgb) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`
const blend = (a: Rgb, b: Rgb, t: number): Rgb => {
  const k = clamp(t, 0, 1)
  return [Math.round(a[0] + (b[0] - a[0]) * k), Math.round(a[1] + (b[1] - a[1]) * k), Math.round(a[2] + (b[2] - a[2]) * k)]
}

function heatColor(v: number, scale: number) {
  const t = scale > 0 && Number.isFinite(v) ? clamp(v / scale, -1, 1) : 0
  return cssRgb(t >= 0 ? blend(C.zero, C.pos, t) : blend(C.zero, C.neg, -t))
}
function heatInk(v: number, scale: number) {
  const t = scale > 0 && Number.isFinite(v) ? clamp(v / scale, -1, 1) : 0
  return t < -0.55 ? '#ffffff' : INK
}
function grayRgb(v: number) {
  return blend(C.imgBg, C.imgInk, clamp(v, 0, 1))
}
function fmt(v: number, digits = 3) {
  if (!Number.isFinite(v)) return '0'
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}
function inputText(v: number) {
  return Number.isFinite(v) ? String(+v.toFixed(3)) : '0'
}
const gridStyle = (rows: number, cols: number): CSSProperties => ({
  gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
  gridTemplateRows: `repeat(${rows}, minmax(0, 1fr))`,
})
const maxAbs = (m: Grid) => {
  let top = 0
  for (const line of m) for (const v of line) top = Math.max(top, Math.abs(v) || 0)
  return top
}

function DigitThumb({ pixels }: { pixels: Grid }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const h = pixels.length
  const w = pixels[0]?.length ?? h
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const img = ctx.createImageData(w, h)
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const color = grayRgb(pixels[r]?.[c] ?? 0)
        const i = (r * w + c) * 4
        img.data[i] = color[0]
        img.data[i + 1] = color[1]
        img.data[i + 2] = color[2]
        img.data[i + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [pixels, h, w])
  return <canvas ref={ref} width={w} height={h} className="cv6-thumb" aria-hidden="true" />
}

function ImageScale({ note }: { note: string }) {
  return (
    <div className="cv6-scale">
      <div className="cv6-gradient" style={{ background: `linear-gradient(90deg, ${cssRgb(C.imgBg)}, ${cssRgb(C.imgInk)})` }} />
      <div className="cv6-scalelabels">
        <span>0 — фон</span>
        <span>1 — штрих</span>
      </div>
      <small>{note}</small>
    </div>
  )
}

function DivergingScale({ max, note }: { max: number; note: string }) {
  return (
    <div className="cv6-scale">
      <div className="cv6-gradient" style={{ background: `linear-gradient(90deg, ${NEG}, ${ZERO} 50%, ${POS})` }} />
      <div className="cv6-scalelabels">
        <span>{max > 0 ? '−' + fmt(max, 2) : '0'}</span>
        <span>0</span>
        <span>{max > 0 ? '+' + fmt(max, 2) : '0'}</span>
      </div>
      <small>{note}</small>
    </div>
  )
}

function MiniMatrix({
  title,
  values,
  mode,
  scale,
  padMask,
}: {
  title: string
  values: Grid
  mode: 'pixels' | 'heat'
  scale: number
  padMask?: boolean[][]
}) {
  return (
    <div className="cv6-matwrap">
      <span className="cv6-mattitle">{title}</span>
      <div className="cv6-mat">
        {values.map((line, i) =>
          line.map((v, j) => {
            const pad = padMask?.[i]?.[j] ?? false
            if (pad) {
              return (
                <span key={`${i}-${j}`} className="cv6-mcell cv6-mpad" title="Нуль padding — за пределами изображения">
                  0
                </span>
              )
            }
            const background = mode === 'pixels' ? cssRgb(grayRgb(v)) : heatColor(v, scale)
            const color = mode === 'pixels' ? (v > 0.6 ? '#ffffff' : INK) : heatInk(v, scale)
            return (
              <span key={`${i}-${j}`} className="cv6-mcell" style={{ background, color }}>
                {fmt(v)}
              </span>
            )
          }),
        )}
      </div>
    </div>
  )
}

export default function Convolution() {
  const [samples, setSamples] = useState<Sample[] | null>(null)
  const [failed, setFailed] = useState(false)
  const [mode, setMode] = useState<'mnist' | 'example'>('mnist')
  const [digit, setDigit] = useState(0)

  useEffect(() => {
    let alive = true
    api<Sample[]>('convolution')
      .then((data) => {
        if (!alive) return
        const valid = Array.isArray(data)
          ? data.filter(
              (s): s is Sample =>
                !!s && typeof s.label === 'number' && Array.isArray(s.pixels) && s.pixels.length > 0 && Array.isArray(s.pixels[0]),
            )
          : []
        if (!valid.length) throw new Error('empty')
        setSamples(valid)
        const five = valid.findIndex((s) => s.label === 5)
        setDigit(five >= 0 ? five : 0)
      })
      .catch(() => {
        if (!alive) return
        setFailed(true)
        setMode((m) => (m === 'mnist' ? 'example' : m))
      })
    return () => {
      alive = false
    }
  }, [])

  const norm = useMemo(
    () =>
      samples
        ? samples.map((s) => ({
            label: s.label,
            pixels: s.pixels.map((line) => line.map((v) => clamp(v / 255, 0, 1))),
          }))
        : null,
    [samples],
  )
  const digitIndex = norm && norm.length ? clamp(digit, 0, norm.length - 1) : 0
  const current = norm && norm.length ? norm[digitIndex] : undefined
  const image: Grid = mode === 'example' ? EXAMPLE : current ? current.pixels : EMPTY28
  const loading = mode === 'mnist' && !current
  const ih = image.length
  const iw = image[0]?.length ?? ih

  const [preset, setPreset] = useState<Preset>('sobelX')
  const [kernel, setKernel] = useState<Grid>(() => KERNELS.sobelX.m.map((line) => [...line]))
  const [stride, setStride] = useState(1)
  const [padding, setPadding] = useState(0)
  const [relu, setRelu] = useState(false)
  const [pmode, setPmode] = useState<PoolMode>('max')
  const [playing, setPlaying] = useState(false)
  const [pos, setPos] = useState({ row: 0, col: 0 })
  const [poolPos, setPoolPos] = useState({ row: 0, col: 0 })

  const { before, after, rows: outRows, cols: outCols, padded } = useMemo(
    () => convolve(image, kernel, stride, padding, relu),
    [image, kernel, stride, padding, relu],
  )
  const row = clamp(pos.row, 0, Math.max(0, outRows - 1))
  const col = clamp(pos.col, 0, Math.max(0, outCols - 1))

  const auto = useMemo(
    () => interestingWindow(image, stride, padding, outRows, outCols),
    [image, stride, padding, outRows, outCols],
  )
  useEffect(() => {
    setPos(auto)
    setPlaying(false)
  }, [auto])

  useEffect(() => {
    if (!playing || outRows <= 0 || outCols <= 0) return
    const id = window.setInterval(() => {
      setPos((p) => {
        const total = outRows * outCols
        const index = (clamp(p.row, 0, outRows - 1) * outCols + clamp(p.col, 0, outCols - 1) + 1) % total
        return { row: Math.floor(index / outCols), col: index % outCols }
      })
    }, 300)
    return () => window.clearInterval(id)
  }, [playing, outRows, outCols])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return
      const target = e.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable))
        return
      const dr = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0
      const dc = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
      if (!dr && !dc) return
      e.preventDefault()
      setPlaying(false)
      setPos((p) => ({
        row: clamp(p.row + dr, 0, Math.max(0, outRows - 1)),
        col: clamp(p.col + dc, 0, Math.max(0, outCols - 1)),
      }))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [outRows, outCols])

  const pools = useMemo(() => poolMap(after, pmode), [after, pmode])
  const poolRows = poolSize(outRows)
  const poolCols = poolSize(outCols)
  const pr = clamp(poolPos.row, 0, Math.max(0, poolRows - 1))
  const pc = clamp(poolPos.col, 0, Math.max(0, poolCols - 1))
  useEffect(() => {
    setPoolPos((p) => (p.row === pr && p.col === pc ? p : { row: pr, col: pc }))
  }, [pr, pc])

  const kMax = useMemo(() => maxAbs(kernel), [kernel])
  const mapMax = useMemo(() => maxAbs(after), [after])
  const poolMax = useMemo(() => maxAbs(pools), [pools])

  const result = before[row]?.[col] ?? 0
  const shown = after[row]?.[col] ?? 0

  const winPixels: Grid = []
  const winWeights: Grid = []
  const winProds: Grid = []
  const winPad: boolean[][] = []
  for (let i = 0; i < 3; i++) {
    const pLine: number[] = []
    const wLine: number[] = []
    const prLine: number[] = []
    const padLine: boolean[] = []
    for (let j = 0; j < 3; j++) {
      const paddedRow = row * stride + i
      const paddedCol = col * stride + j
      const rr = paddedRow - padding
      const cc = paddedCol - padding
      const isPad = rr < 0 || rr >= ih || cc < 0 || cc >= iw
      const pixel = padded[paddedRow]?.[paddedCol] ?? 0
      const weight = kernel[i]?.[j] ?? 0
      pLine.push(pixel)
      wLine.push(weight)
      prLine.push(pixel * weight)
      padLine.push(isPad)
    }
    winPixels.push(pLine)
    winWeights.push(wLine)
    winProds.push(prLine)
    winPad.push(padLine)
  }
  const hasPad = winPad.some((line) => line.some(Boolean))
  const prodMax = Math.max(maxAbs(winProds), 1e-9)

  const poolBlock: Grid = []
  if (poolRows > 0 && poolCols > 0) {
    for (let i = 0; i < 2; i++) {
      const line: number[] = []
      for (let j = 0; j < 2; j++) line.push(after[pr * 2 + i]?.[pc * 2 + j] ?? 0)
      poolBlock.push(line)
    }
  }
  const poolVals = poolBlock.flat()
  const poolValue = pools[pr]?.[pc] ?? 0
  const poolFormula = poolVals.length
    ? pmode === 'max'
      ? `max(${poolVals.map((v) => fmt(v, 2)).join('; ')}) = ${fmt(poolValue, 2)}`
      : `(${poolVals.map((v) => fmt(v, 2)).join(' + ')}) / 4 = ${fmt(poolValue, 2)}`
    : ''

  const atStart = row === 0 && col === 0
  const atEnd = row >= outRows - 1 && col >= outCols - 1

  const stop = () => setPlaying(false)
  const pick = (r: number, c: number) => {
    stop()
    setPos({ row: r, col: c })
  }
  const step = (dir: 1 | -1) => {
    stop()
    setPos((p) => {
      const r = clamp(p.row, 0, Math.max(0, outRows - 1))
      const c = clamp(p.col, 0, Math.max(0, outCols - 1))
      if (dir === 1) return c < outCols - 1 ? { row: r, col: c + 1 } : r < outRows - 1 ? { row: r + 1, col: 0 } : { row: r, col: c }
      return c > 0 ? { row: r, col: c - 1 } : r > 0 ? { row: r - 1, col: outCols - 1 } : { row: r, col: c }
    })
  }
  const resetWalk = () => {
    stop()
    setPos({ row: 0, col: 0 })
  }
  const choosePreset = (p: Preset) => {
    setPreset(p)
    if (p !== 'custom') setKernel(KERNELS[p].m.map((line) => [...line]))
  }
  const setWeight = (i: number, j: number, raw: string) => {
    const parsed = raw.trim() === '' ? 0 : Number(raw)
    const next = Number.isFinite(parsed) ? parsed : 0
    setPreset('custom')
    setKernel((k) => k.map((line, r) => line.map((w, c) => (r === i && c === j ? next : w))))
  }
  const resetSettings = () => {
    setPreset('sobelX')
    setKernel(KERNELS.sobelX.m.map((line) => [...line]))
    setStride(1)
    setPadding(0)
    setRelu(false)
    setPmode('max')
    stop()
  }
  const chooseSource = (next: 'mnist' | 'example') => {
    if (next === 'mnist' && !norm) return
    stop()
    setMode(next)
  }

  const windowStyle: CSSProperties = {
    left: `${((col * stride - padding) / iw) * 100}%`,
    top: `${((row * stride - padding) / ih) * 100}%`,
    width: `${(3 / iw) * 100}%`,
    height: `${(3 / ih) * 100}%`,
  }
  const poolWindowStyle: CSSProperties | undefined =
    poolRows > 0 && poolCols > 0
      ? {
          left: `${((pc * 2) / outCols) * 100}%`,
          top: `${((pr * 2) / outRows) * 100}%`,
          width: `${(2 / outCols) * 100}%`,
          height: `${(2 / outRows) * 100}%`,
        }
      : undefined

  return (
    <div className="cv6">
      <div className="cv6-head">
        <div>
          <h1>
            Свёртка по шагам <span className="badge">L06 · Свёртка</span>
          </h1>
          <p className="cv6-lead">
            Как фильтр 3×3 скользит по изображению: выберите цифру и элемент карты признаков, чтобы увидеть его расчёт по шагам.
          </p>
        </div>
        <div className="cv6-links">
          <a className="secondary" href="#course/5/1">
            <BookOpen size={16} />
            Теория
          </a>
          <a className="secondary" href="#lab/l06/cnn">
            <BrainCircuit size={16} />
            Обучить CNN
          </a>
          <a className="secondary" href="#course/exercises/l06">
            <CircleCheck size={16} />
            Упражнения
          </a>
        </div>
      </div>

      <div className="cv6-grid">
        <section className="panel cv6-card cv6-side" aria-label="Настройки свёртки">
          <div className="panel-head">
            <SlidersHorizontal size={19} />
            <h2>Настройки</h2>
            <button type="button" className="icon" title="Сбросить настройки" aria-label="Сбросить настройки" onClick={resetSettings}>
              <RotateCcw size={16} />
            </button>
          </div>
          <div className="cv6-controls">
            <div className="cv6-field">
              <span className="cv6-label">Изображение</span>
              <div className="cv6-seg cv6-seg-wide" role="group" aria-label="Источник изображения">
                <button
                  type="button"
                  aria-pressed={mode === 'mnist'}
                  disabled={!norm}
                  title={!norm ? (failed ? 'MNIST недоступен' : 'Загружаем MNIST…') : undefined}
                  onClick={() => chooseSource('mnist')}
                >
                  MNIST 28×28
                </button>
                <button type="button" aria-pressed={mode === 'example'} onClick={() => chooseSource('example')}>
                  Пример 5×5
                </button>
              </div>
              {mode === 'mnist' ? (
                norm && norm.length ? (
                  <div className="cv6-digits">
                    {norm.map((s, i) => (
                      <button
                        key={i}
                        type="button"
                        className="cv6-digit"
                        aria-pressed={i === digitIndex}
                        title={`Цифра ${s.label}`}
                        onClick={() => {
                          setDigit(i)
                          stop()
                        }}
                      >
                        <DigitThumb pixels={s.pixels} />
                        <span>{s.label}</span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <small className="cv6-note">{failed ? 'MNIST недоступен — показан учебный пример.' : 'Загружаем цифры MNIST…'}</small>
                )
              ) : (
                <small className="cv6-note">
                  {failed && norm === null
                    ? 'MNIST не загрузился — показан встроенный пример 5×5 из нулей и единиц.'
                    : 'Матрица 5×5 из нулей и единиц: удобно считать вручную, данные не нужны.'}
                </small>
              )}
            </div>

            <div className="cv6-field">
              <span className="cv6-label">Ядро 3×3</span>
              <div className="cv6-chips" role="group" aria-label="Пресеты ядра">
                {ALL_PRESETS.map((p) => (
                  <button key={p} type="button" aria-pressed={preset === p} onClick={() => choosePreset(p)}>
                    {p === 'custom' ? 'Свои' : KERNELS[p].name}
                  </button>
                ))}
              </div>
              <div className="cv6-board cv6-kernel">
                <div className="cv6-gridcells cv6-kgrid" style={gridStyle(3, 3)}>
                  {kernel.map((line, i) =>
                    line.map((w, j) => (
                      <input
                        key={`${i}-${j}`}
                        className="cv6-kin"
                        type="number"
                        step={0.25}
                        inputMode="decimal"
                        aria-label={`Вес ядра, строка ${i + 1}, столбец ${j + 1}`}
                        value={inputText(w)}
                        style={{ background: heatColor(w, kMax), color: heatInk(w, kMax) }}
                        onChange={(e) => setWeight(i, j, e.target.value)}
                      />
                    )),
                  )}
                </div>
              </div>
              <DivergingScale max={kMax} note="вес: синий «−», оранжевый «+»" />
              <small className="cv6-note">Любое число можно изменить — ядро переключится на «Свои».</small>
            </div>

            <div className="cv6-field">
              <span className="cv6-label">Параметры свёртки</span>
              <div className="cv6-params">
                <div className="cv6-param">
                  <span>Шаг (stride)</span>
                  <div className="cv6-seg" role="group" aria-label="Шаг свёртки">
                    {[1, 2].map((s) => (
                      <button key={s} type="button" aria-pressed={stride === s} onClick={() => setStride(s)}>
                        {s}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="cv6-param">
                  <span>Padding нулями</span>
                  <div className="cv6-seg" role="group" aria-label="Padding нулями">
                    {[0, 1].map((p) => (
                      <button key={p} type="button" aria-pressed={padding === p} onClick={() => setPadding(p)}>
                        {p}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="cv6-param">
                  <span>ReLU (отрицательные → 0)</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={relu}
                    aria-label="Применить ReLU"
                    onClick={() => setRelu((v) => !v)}
                  >
                    <i />
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="panel cv6-card cv6-stagecard" aria-label="Схема свёртки">
          <div className="panel-head">
            <Layers size={19} />
            <h2>Свёртка по шагам</h2>
            <span className="cv6-pill">{loading ? 'Загружаем MNIST…' : `y[${row}][${col}] = ${fmt(shown, 2)}`}</span>
          </div>
          <div className="cv6-stage">
            <div className="cv6-viz cv6-viz-input">
              <div className="cv6-vizhead">
                <b>Вход</b>
                <span>
                  {ih}×{iw}
                </span>
              </div>
              <div className="cv6-board">
                <div className="cv6-gridcells cv6-pixels" style={gridStyle(ih, iw)}>
                  {image.map((line, r) =>
                    line.map((v, c) => (
                      <div key={`${r}-${c}`} className="cv6-px" style={{ background: cssRgb(grayRgb(v)) }} />
                    )),
                  )}
                </div>
                <div className="cv6-window" style={windowStyle} title="Текущее окно 3×3" />
              </div>
              <ImageScale note={mode === 'mnist' ? 'MNIST: пиксели ÷ 255' : 'пример уже в 0…1'} />
            </div>

            <div className="cv6-arrow" aria-hidden="true">
              <ArrowRight size={20} />
            </div>

            <div className="cv6-viz cv6-viz-kernel">
              <div className="cv6-vizhead">
                <b>Фильтр 3×3</b>
                <span>{preset === 'custom' ? 'свои веса' : KERNELS[preset].name}</span>
              </div>
              <div className="cv6-board">
                <div className="cv6-gridcells cv6-kgrid" style={gridStyle(3, 3)}>
                  {kernel.map((line, i) =>
                    line.map((w, j) => (
                      <div key={`${i}-${j}`} className="cv6-kcell" style={{ background: heatColor(w, kMax), color: heatInk(w, kMax) }}>
                        {inputText(w)}
                      </div>
                    )),
                  )}
                </div>
              </div>
              <DivergingScale max={kMax} note="вес: синий «−», оранжевый «+»" />
            </div>

            <div className="cv6-arrow" aria-hidden="true">
              <ArrowRight size={20} />
            </div>

            <div className="cv6-viz cv6-viz-map">
              <div className="cv6-vizhead">
                <b>Карта признаков</b>
                <span>
                  {outRows}×{outCols}
                  {relu ? ' · ReLU' : ''}
                </span>
              </div>
              <div className="cv6-board">
                <div className="cv6-gridcells cv6-mapgrid" style={gridStyle(outRows, outCols)}>
                  {after.map((line, r) =>
                    line.map((v, c) => (
                      <button
                        key={`${r}-${c}`}
                        type="button"
                        tabIndex={-1}
                        className={r === row && c === col ? 'sel' : undefined}
                        style={{ background: heatColor(v, mapMax) }}
                        title={`y[${r}][${c}] = ${fmt(v)}${relu ? ` (до ReLU: ${fmt(before[r]?.[c] ?? 0)})` : ''}`}
                        aria-label={`Элемент карты, строка ${r}, столбец ${c}: ${fmt(v)}`}
                        onClick={() => pick(r, c)}
                      />
                    )),
                  )}
                </div>
                {poolWindowStyle && <div className="cv6-poolwin" style={poolWindowStyle} title="Окно pooling 2×2" />}
              </div>
              <DivergingScale max={mapMax} note="отклик: синий «−», оранжевый «+»" />
            </div>
          </div>

          <div className="cv6-play">
            <button type="button" className="cv6-btn" onClick={() => step(-1)} disabled={atStart}>
              <StepBack />
              Назад
            </button>
            <button type="button" className="cv6-btn cv6-accent" onClick={() => step(1)} disabled={atEnd}>
              Вперёд
              <StepForward />
            </button>
            <button type="button" className={`cv6-btn${playing ? ' cv6-live' : ''}`} onClick={() => setPlaying((v) => !v)}>
              {playing ? <Pause /> : <Play />}
              {playing ? 'Пауза' : 'Автопроход'}
            </button>
            <button type="button" className="cv6-btn" onClick={resetWalk}>
              <RotateCcw />
              Сброс
            </button>
            <span className="cv6-pos">
              строка {row}, столбец {col}
            </span>
          </div>
          <div className="cv6-hint">
            Кликайте по карте признаков или используйте клавиши ← ↑ ↓ →. Фиолетовая рамка — текущее окно 3×3 на входе, тёмная — выбранное число на карте.
          </div>
        </section>

        <section className="panel cv6-card cv6-calc" aria-label="Пошаговый расчёт">
          <div className="panel-head">
            <Layers size={19} />
            <h2>Пошаговый расчёт</h2>
            <span className="cv6-pill">
              строка {row}, столбец {col}
            </span>
          </div>
          <div className="cv6-calcbody">
            <div className="cv6-mats">
              <MiniMatrix title="Пиксели 3×3" values={winPixels} mode="pixels" scale={1} padMask={winPad} />
              <span className="cv6-op" aria-hidden="true">
                ×
              </span>
              <MiniMatrix title="Веса 3×3" values={winWeights} mode="heat" scale={kMax} />
              <span className="cv6-op" aria-hidden="true">
                =
              </span>
              <MiniMatrix title="Произведения" values={winProds} mode="heat" scale={prodMax} />
            </div>
            <div className="cv6-summary">
              <div className="cv6-sum">
                <span>Сумма произведений — до ReLU</span>
                <b>{fmt(result)}</b>
                <small>y = Σ (пиксель × вес)</small>
              </div>
              <div className="cv6-sum cv6-sum-after">
                <span>Значение после ReLU</span>
                <b>{fmt(shown)}</b>
                <small>{relu ? `max(0; ${fmt(result)}) = ${fmt(shown)}` : 'ReLU выключена — значение не меняется'}</small>
              </div>
              <div className="cv6-sizeformula">
                H<sub>out</sub> = ⌊(H + 2·p − k) / s⌋ + 1 = ⌊({ih} + 2·{padding} − 3) / {stride}⌋ + 1 = <b>{outRows}</b>; W<sub>out</sub> = <b>{outCols}</b> → карта{' '}
                <b>
                  {outRows}×{outCols}
                </b>
              </div>
            </div>
            {hasPad && (
              <p className="cv6-note">Клетки в пунктирной рамке — нули padding: они добавляются к окну 3×3 за пределами изображения.</p>
            )}
            <p className="cv6-note">
              Свёртка считается как кросс-корреляция (как Conv2d в PyTorch, без переворота ядра).{' '}
              {mode === 'mnist' ? 'Пиксели MNIST разделены на 255.' : 'Учебный пример уже в диапазоне 0…1.'} Нумерация строк и столбцов — с нуля.
            </p>
          </div>
        </section>

        <section className="panel cv6-card cv6-poolcard" aria-label="Пулинг 2×2">
          <div className="panel-head">
            <Grid3x3 size={19} />
            <h2>Пулинг 2×2</h2>
            <div className="cv6-seg cv6-seg-sm" role="group" aria-label="Тип пулинга">
              {(['max', 'avg'] as PoolMode[]).map((m) => (
                <button key={m} type="button" aria-pressed={pmode === m} onClick={() => setPmode(m)}>
                  {m === 'max' ? 'Max' : 'Avg'}
                </button>
              ))}
            </div>
          </div>
          {poolRows > 0 && poolCols > 0 ? (
            <div className="cv6-poolbody">
              <div className="cv6-viz cv6-poolviz">
                <div className="cv6-vizhead">
                  <b>{pmode === 'max' ? 'Max-pooling' : 'Average pooling'}</b>
                  <span>
                    {poolRows}×{poolCols}
                  </span>
                </div>
                <div className="cv6-board">
                  <div className="cv6-gridcells cv6-mapgrid" style={gridStyle(poolRows, poolCols)}>
                    {pools.map((line, r) =>
                      line.map((v, c) => (
                        <button
                          key={`${r}-${c}`}
                          type="button"
                          tabIndex={-1}
                          className={r === pr && c === pc ? 'sel' : undefined}
                          style={{ background: heatColor(v, poolMax) }}
                          title={`${pmode === 'max' ? 'max' : 'avg'}[${r}][${c}] = ${fmt(v)}`}
                          aria-label={`Пулинг, строка ${r}, столбец ${c}: ${fmt(v)}`}
                          onClick={() => setPoolPos({ row: r, col: c })}
                        />
                      )),
                    )}
                  </div>
                </div>
                <DivergingScale max={poolMax} note="отклик после pooling: синий «−», оранжевый «+»" />
              </div>
              <div className="cv6-poolexpl">
                <p>
                  {pmode === 'max'
                    ? 'Max-pooling оставляет в каждом окне 2×2 самый сильный отклик — максимум из четырёх чисел.'
                    : 'Average pooling заменяет окно 2×2 средним арифметическим четырёх значений.'}{' '}
                  Окна идут с шагом 2 и не перекрываются, поэтому карта уменьшается вдвое; неполная полоса у края отбрасывается.
                </p>
                <div className="cv6-poolcalc">
                  <div className="cv6-poolwin-grid" aria-label="Значения выбранного окна 2×2">
                    {poolBlock.map((line, i) =>
                      line.map((v, j) => (
                        <span
                          key={`${i}-${j}`}
                          style={{ background: heatColor(v, poolMax), color: heatInk(v, poolMax) }}
                          title={`Карта признаков, строка ${pr * 2 + i}, столбец ${pc * 2 + j}: ${fmt(v)}`}
                        >
                          {fmt(v, 2)}
                        </span>
                      )),
                    )}
                  </div>
                  <code className="cv6-poolformula">{poolFormula}</code>
                </div>
                <p className="cv6-note">
                  Окно 2×2 на карте признаков выделено пунктиром. Размер: ⌊{outRows}/2⌋ × ⌊{outCols}/2⌋ = {poolRows}×{poolCols}.
                  {outRows % 2 === 1 || outCols % 2 === 1 ? ' Неполные окна у края не учитываются.' : ''}
                </p>
              </div>
            </div>
          ) : (
            <div className="cv6-poolbody cv6-poolempty">
              Карта {outRows}×{outCols} меньше 2×2: полных окон 2×2 нет, результат pooling — 0×0.
            </div>
          )}
        </section>

        <div className="cv6-codewrap">
          <ConvolutionCode
            pixels={image}
            kernel={kernel}
            stride={stride}
            padding={padding}
            relu={relu}
            pool={pmode}
            row={row}
            col={col}
          />
        </div>
      </div>
    </div>
  )
}
