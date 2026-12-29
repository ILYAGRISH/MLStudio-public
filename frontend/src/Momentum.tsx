import { createContext, useContext, useEffect, useState, type PointerEvent, type ReactNode } from 'react'
import { ExternalLink, Maximize2, Pause, Play, RotateCcw } from 'lucide-react'
import './momentum.css'

// G. Goh, Why Momentum Really Works (Distill, 2017), opening experiment.
// f(x,y) = (1-x)^2 + 20(3y-x^2)^2. The minimum is at (1, 1/3).
const steps = 150
const defaults = { x: -1.21, y: 0.853, alpha: 0.003, beta: 0.74, step: steps, playing: false }
type Settings = typeof defaults
const X = (x: number) => (x + 2) * 225
const Y = (y: number) => (1.1 - y) * 225
const format = (n: number, digits: number) => n.toFixed(digits).replace('.', ',')

function trajectory({ x, y, alpha, beta, step }: Settings) {
  let vx = 0
  let vy = 0
  const points = [{ x, y }]
  for (let i = 0; i < step; i++) {
    const r = 3 * y - x * x
    vx = beta * vx - alpha * (2 * (x - 1) - 80 * x * r)
    vy = beta * vy - alpha * 120 * r
    x += vx
    y += vy
    points.push({ x, y })
    if (Math.max(Math.abs(x), Math.abs(y)) > 20) break
  }
  return points
}

// Solve f(x,y) = level for y. Each closed path follows the two branches.
const contours = [300, 225, 170, 125, 90, 65, 46, 32, 22, 15, 10, 7, 5, 3.5, 2, 1, 0.45, 0.15, 0.04].map(
  (level) => {
    const r = Math.sqrt(level)
    const points = Array.from({ length: 480 }, (_, i) => {
      const t = (i * Math.PI) / 240
      const x = 1 + r * Math.cos(t)
      const y = (x * x + (r * Math.sin(t)) / Math.sqrt(20)) / 3
      return `${X(x).toFixed(1)},${Y(y).toFixed(1)}`
    })
    return <polygon key={level} points={points.join(' ')} />
  },
)

const State = createContext<{ settings: Settings; change: (values: Partial<Settings>) => void } | null>(null)

// Keep the lecture and the full-size gallery in sync without re-rendering the notebook.
export function MomentumProvider({ children }: { children: ReactNode }) {
  const [settings, set] = useState(defaults)
  useEffect(() => {
    if (!settings.playing) return
    const timer = window.setInterval(() => {
      set((s) => ({ ...s, step: s.step + 1, playing: s.step + 1 < steps }))
    }, 50)
    return () => clearInterval(timer)
  }, [settings.playing])
  const change = (values: Partial<Settings>) => set((s) => ({ ...s, playing: false, ...values }))
  return <State.Provider value={{ settings, change }}>{children}</State.Provider>
}

export function Momentum({ expand }: { expand?: (node: HTMLElement) => void }) {
  const { settings, change } = useContext(State)!
  const { x, y, alpha, beta, step, playing } = settings
  const points = trajectory(settings)
  const end = points[points.length - 1]
  const outside = Math.abs(end.x) > 2 || end.y > 1.1 || end.y < -0.4
  const loss = (1 - end.x) ** 2 + 20 * (3 * end.y - end.x ** 2) ** 2
  function drag(e: PointerEvent<SVGSVGElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    const fraction = (v: number) => Math.min(0.98, Math.max(0.02, v))
    change({
      x: fraction((e.clientX - rect.left) / rect.width) * 4 - 2,
      y: 1.1 - fraction((e.clientY - rect.top) / rect.height) * 1.5,
    })
  }
  return (
    <span className="momentum" data-original={expand ? 'momentum' : undefined}>
      <span className="momentum-bar">
        <strong>Спуск с инерцией</strong>
        <button onClick={() => change(defaults)} title="Сбросить настройки">
          <RotateCcw size={15} /> Сбросить
        </button>
        {expand && (
          <button title="Открыть в галерее" onClick={(e) => expand(e.currentTarget.closest('.momentum')!)}>
            <Maximize2 size={16} />
          </button>
        )}
      </span>
      <svg
        className="momentum-plot"
        viewBox="0 0 900 337.5"
        aria-label="Траектория спуска. Нажмите на график или перетащите стартовую точку."
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId)
          drag(e)
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) drag(e)
        }}
      >
        <g fill="#5184a8" fillOpacity=".04" stroke="#b2cbdc" strokeWidth="1">
          {contours}
        </g>
        <polyline
          points={points.map((p) => `${X(p.x)},${Y(p.y)}`).join(' ')}
          fill="none"
          stroke="#e26712"
          strokeWidth="2.2"
          strokeLinejoin="round"
        />
        {points.map((p, i) => (
          <circle key={i} cx={X(p.x)} cy={Y(p.y)} r="2.4" fill="#e26712" />
        ))}
        <circle cx={X(1)} cy={Y(1 / 3)} r="9" stroke="#116251" strokeWidth="3" fill="none" />
        <circle cx={X(x)} cy={Y(y)} r="11" fill="#6847ee" stroke="white" strokeWidth="3" />
        {!outside && (
          <circle cx={X(end.x)} cy={Y(end.y)} r="6" fill="#e26712" stroke="white" strokeWidth="2" />
        )}
      </svg>
      <span className="momentum-key">
        <span>Старт</span>
        <span>Траектория</span>
        <span>Минимум</span>
        <b>{outside ? 'За пределами графика' : `Потери: ${format(loss, 5)}`}</b>
      </span>
      <span className="momentum-controls">
        <label>
          Шаг α <b>{format(alpha, 4)}</b>
          <input
            type="range"
            aria-label="Шаг α"
            min="0"
            max="0.006"
            step="0.0001"
            value={alpha}
            onChange={(e) => change({ alpha: +e.target.value })}
          />
        </label>
        <label>
          Momentum β <b>{format(beta, 2)}</b>
          <input
            type="range"
            aria-label="Momentum β"
            min="0"
            max="0.99"
            step="0.01"
            value={beta}
            onChange={(e) => change({ beta: +e.target.value })}
          />
        </label>
      </span>
      <span className="momentum-bar">
        <button
          className="primary"
          onClick={() => change({ playing: !playing, step: step === steps ? 0 : step })}
        >
          {playing ? <Pause size={15} /> : <Play size={15} />} {playing ? 'Пауза' : 'Запуск'}
        </button>
        <input
          type="range"
          aria-label="Итерация"
          min="0"
          max={steps}
          value={step}
          onChange={(e) => change({ step: +e.target.value })}
        />
        <b>
          {step} / {steps}
        </b>
      </span>
      <small>
        Перетащите стартовую точку. Сравните β = 0 и β = 0,99: при большой инерции траектория может проскочить
        минимум.
      </small>
      {!expand && (
        <a href="https://distill.pub/2017/momentum/" target="_blank" rel="noreferrer">
          Gabriel Goh · Why Momentum Really Works, Distill (2017) <ExternalLink size={13} />
        </a>
      )}
    </span>
  )
}
