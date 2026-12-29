import { useState } from 'react'
import { Code2, FlaskConical } from 'lucide-react'
import './representationexercise.css'

export type RepresentationReport =
  | {
      kind: 'representation'
      task: 'triplet-loss'
      anchor: number[]
      positive: number[]
      negative: number[]
      margin: number
      code: string
    }
  | {
      kind: 'representation'
      task: 'cosine-search'
      image: number[]
      texts: { label: string; vector: number[] }[]
      code: string
    }
  | {
      kind: 'representation'
      task: 'reconstruction'
      height: number
      width: number
      image: number[][]
      logits: number[][]
      code: string
    }
  | {
      kind: 'representation'
      task: 'reparameterization'
      mu: number[]
      log_var: number[]
      epsilon: number[]
      target: number
      code: string
    }

const rep12Ru = (value: number, digits = 2) =>
  Number.isFinite(value) ? value.toFixed(digits).replace('.', ',') : '—'

function rep12Cos(a: number[], b: number[]) {
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return na > 0 && nb > 0 ? dot / Math.sqrt(na * nb) : 0
}

const rep12Sigmoid = (value: number) => 1 / (1 + Math.exp(-value))
const rep12Bar = (value: number, min: number, max: number) =>
  Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))

function Rep12Vector({
  label,
  values,
  tone,
}: {
  label: string
  values: number[]
  tone: 'anchor' | 'positive' | 'negative' | 'image' | 'text'
}) {
  return (
    <div className={`rep12-vec rep12-vec-${tone}`}>
      <small>{label}</small>
      <div className="rep12-chips">
        {values.map((value, i) => (
          <span key={i}>{rep12Ru(value, 1)}</span>
        ))}
      </div>
    </div>
  )
}

function Rep12TripletView({
  report,
}: {
  report: Extract<RepresentationReport, { task: 'triplet-loss' }>
}) {
  const { anchor, positive, negative, margin } = report
  const [show, reveal] = useState(false)
  if (!anchor.length || !positive.length || !negative.length)
    return <p className="message">Эмбеддинги триплета не заданы.</p>
  const cosPos = rep12Cos(anchor, positive)
  const cosNeg = rep12Cos(anchor, negative)
  return (
    <div className="rep12-view">
      <div className="rep12-formula">
        Triplet Loss = max(0, d(a, p) − d(a, n) + margin), d(x, y) = 1 − cos(x, y)
      </div>
      <div className="rep12-triad">
        <Rep12Vector label="anchor · a" values={anchor} tone="anchor" />
        <Rep12Vector label="positive · p" values={positive} tone="positive" />
        <Rep12Vector label="negative · n" values={negative} tone="negative" />
      </div>
      <div className="rep12-bars">
        <div className="rep12-bar-row">
          <span>cos(a, p)</span>
          <div className="rep12-track" aria-hidden="true">
            <i
              className="rep12-fill rep12-fill-pos"
              style={{ width: `${rep12Bar(cosPos, -1, 1)}%` }}
            />
          </div>
          <b>{show ? rep12Ru(cosPos, 4) : '?'}</b>
        </div>
        <div className="rep12-bar-row">
          <span>cos(a, n)</span>
          <div className="rep12-track" aria-hidden="true">
            <i
              className="rep12-fill rep12-fill-neg"
              style={{ width: `${rep12Bar(cosNeg, -1, 1)}%` }}
            />
          </div>
          <b>{show ? rep12Ru(cosNeg, 4) : '?'}</b>
        </div>
      </div>
      <div className="rep12-detail">
        <div>
          <small>margin</small>
          <b>{rep12Ru(margin, 1)}</b>
        </div>
        <div className="rep12-goal">
          <small>Triplet Loss в сотых</small>
          <b>?</b>
        </div>
      </div>
      <div className="rep12-actions">
        <button type="button" className="rep12-toggle" aria-pressed={show} onClick={() => reveal(!show)}>
          {show ? 'Скрыть косинусы' : 'Показать косинусы'}
        </button>
      </div>
      <p className="rep12-note">
        Шкала баров идёт от −1 до 1. Косинус — это скалярное произведение, делённое на произведение длин
        векторов. Затем перейдите к косинусным расстояниям d = 1 − cos и подставьте их в формулу потерь:
        позитив должен быть ближе к якорю, чем негатив, с зазором margin.
      </p>
    </div>
  )
}

function Rep12CosineView({
  report,
}: {
  report: Extract<RepresentationReport, { task: 'cosine-search' }>
}) {
  const { image, texts } = report
  const [show, reveal] = useState(false)
  if (!image.length || !texts.length) return <p className="message">Эмбеддинги CLIP не заданы.</p>
  const scored = texts.map((item) => ({ label: item.label, vector: item.vector, cos: rep12Cos(image, item.vector) }))
  let best = 0
  scored.forEach((item, i) => {
    if (item.cos > scored[best].cos) best = i
  })
  return (
    <div className="rep12-view">
      <div className="rep12-formula">cos(image, text) = (image · text) / (‖image‖ · ‖text‖)</div>
      <div className="rep12-clip-layout">
        <Rep12Vector label="изображение" values={image} tone="image" />
        <div className="rep12-text-list">
          {scored.map((item, i) => (
            <div
              key={item.label}
              className={'rep12-text-card' + (show && i === best ? ' rep12-best' : '')}
            >
              <Rep12Vector label={item.label} values={item.vector} tone="text" />
              <div className="rep12-track" aria-hidden="true">
                <i
                  className="rep12-fill rep12-fill-img"
                  style={{ width: `${rep12Bar(item.cos, -1, 1)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="rep12-detail">
        <div>
          <small>Текстов в словаре</small>
          <b>{texts.length}</b>
        </div>
        <div className="rep12-goal">
          <small>Лучший косинус в сотых</small>
          <b>{show ? rep12Ru(scored[best].cos * 100, 0) : '?'}</b>
        </div>
      </div>
      <div className="rep12-actions">
        <button type="button" className="rep12-toggle" aria-pressed={show} onClick={() => reveal(!show)}>
          {show ? 'Скрыть косинусы' : 'Показать косинусы'}
        </button>
      </div>
      <p className="rep12-note">
        CLIP сравнивает нормированные эмбеддинги: близость равна косинусу угла между ними. Векторы на
        входе не нормированы, поэтому длина каждого вектора важна только в знаменателе. Максимальный
        косинус указывает выбранный текст; для ответа переведите его в сотые.
      </p>
    </div>
  )
}

function Rep12ReconstructionView({
  report,
}: {
  report: Extract<RepresentationReport, { task: 'reconstruction' }>
}) {
  const { image, logits, height, width } = report
  const [show, reveal] = useState(false)
  if (!image.length || !logits.length) return <p className="message">Сетка восстановления не задана.</p>
  const recon = logits.map((row) => row.map((value) => rep12Sigmoid(value)))
  const errors = image.map((row, r) => row.map((value, c) => (recon[r][c] - value) ** 2))
  const rows = Math.max(height, image.length)
  const cols = Math.max(width, ...image.map((row) => row.length))
  return (
    <div className="rep12-view">
      <div className="rep12-formula">MSE(x, σ(r)) = (1 / N) · Σ (σ(rᵢ) − xᵢ)², σ(r) = 1 / (1 + e⁻ʳ)</div>
      <div className="rep12-pixel-layout">
        <div className="rep12-pixel-panel">
          <small>Вход x</small>
          <div className="rep12-pixel-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            {Array.from({ length: rows }).map((_, r) =>
              Array.from({ length: cols }).map((__, c) => {
                const value = image[r]?.[c] ?? 0
                return (
                  <span
                    key={`${r}-${c}`}
                    className="rep12-pixel"
                    style={{ backgroundColor: `rgba(86, 54, 214, ${0.08 + Math.max(0, Math.min(1, value)) * 0.55})` }}
                  >
                    {rep12Ru(value, 1)}
                  </span>
                )
              }),
            )}
          </div>
        </div>
        <div className="rep12-pixel-panel">
          <small>Восстановление σ(r)</small>
          <div className="rep12-pixel-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            {Array.from({ length: rows }).map((_, r) =>
              Array.from({ length: cols }).map((__, c) => {
                const value = recon[r]?.[c] ?? 0
                return (
                  <span
                    key={`${r}-${c}`}
                    className="rep12-pixel"
                    style={{ backgroundColor: `rgba(46, 158, 107, ${0.08 + Math.max(0, Math.min(1, value)) * 0.55})` }}
                  >
                    {rep12Ru(value, 2)}
                  </span>
                )
              }),
            )}
          </div>
        </div>
      </div>
      {show && (
        <div className="rep12-pixel-panel">
          <small>Квадраты ошибок (σ(r) − x)² по пикселям</small>
          <div className="rep12-pixel-grid" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            {Array.from({ length: rows }).map((_, r) =>
              Array.from({ length: cols }).map((__, c) => (
                <span key={`${r}-${c}`} className="rep12-pixel rep12-pixel-err">
                  {rep12Ru(errors[r]?.[c] ?? 0, 3)}
                </span>
              )),
            )}
          </div>
        </div>
      )}
      <div className="rep12-detail">
        <div>
          <small>Пикселей N</small>
          <b>{rows * cols}</b>
        </div>
        <div className="rep12-goal">
          <small>MSE в тысячных</small>
          <b>?</b>
        </div>
      </div>
      <div className="rep12-actions">
        <button type="button" className="rep12-toggle" aria-pressed={show} onClick={() => reveal(!show)}>
          {show ? 'Скрыть ошибки по пикселям' : 'Показать ошибки по пикселям'}
        </button>
      </div>
      <p className="rep12-note">
        Декодер выдаёт логиты r — сначала к каждому применяется сигмоида, чтобы восстановление попало в
        диапазон от 0 до 1. Ошибка MSE усредняет квадраты отклонений по всем пикселям; затем переведите
        результат в тысячные и округлите.
      </p>
    </div>
  )
}

function Rep12ReparamView({
  report,
}: {
  report: Extract<RepresentationReport, { task: 'reparameterization' }>
}) {
  const { mu, log_var: logVar, epsilon, target } = report
  const [selected, select] = useState(target >= 0 && target < mu.length ? target : 0)
  const [show, reveal] = useState(false)
  if (!mu.length || !logVar.length || !epsilon.length)
    return <p className="message">Параметры VAE не заданы.</p>
  const index = Math.min(Math.max(selected, 0), mu.length - 1)
  const sigma = Math.exp(0.5 * logVar[index])
  const z = mu[index] + sigma * epsilon[index]
  return (
    <div className="rep12-view">
      <div className="rep12-formula">σ = exp(0,5 · log_var), z = μ + σ · ε, ε ~ N(0, 1)</div>
      <div className="rep12-switch" role="group" aria-label="Координата латентного вектора">
        {mu.map((_, i) => (
          <button
            type="button"
            key={i}
            aria-pressed={i === index}
            onClick={() => select(i)}
          >
            z{String(i + 1)}
            {i === target ? ' ★' : ''}
          </button>
        ))}
      </div>
      <div className="rep12-detail rep12-detail-four">
        <div>
          <small>μ{index + 1}</small>
          <b>{rep12Ru(mu[index], 4)}</b>
        </div>
        <div>
          <small>log_var{index + 1}</small>
          <b>{rep12Ru(logVar[index], 4)}</b>
        </div>
        <div>
          <small>ε{index + 1}</small>
          <b>{rep12Ru(epsilon[index], 4)}</b>
        </div>
        <div>
          <small>σ{index + 1}</small>
          <b>{show ? rep12Ru(sigma, 4) : '?'}</b>
        </div>
      </div>
      <div className="rep12-bars">
        <div className="rep12-bar-row">
          <span>z{index + 1} = μ + σ·ε</span>
          <div className="rep12-track" aria-hidden="true">
            <i
              className="rep12-fill rep12-fill-img"
              style={{ width: `${rep12Bar(z, -3, 3)}%` }}
            />
          </div>
          <b>{show ? rep12Ru(z, 4) : '?'}</b>
        </div>
      </div>
      <div className="rep12-detail">
        <div>
          <small>Координат всего</small>
          <b>{mu.length}</b>
        </div>
        <div className="rep12-goal">
          <small>z{target + 1} в сотых</small>
          <b>?</b>
        </div>
      </div>
      <div className="rep12-actions">
        <button type="button" className="rep12-toggle" aria-pressed={show} onClick={() => reveal(!show)}>
          {show ? 'Скрыть σ и z' : 'Показать σ и z'}
        </button>
      </div>
      <p className="rep12-note">
        Вместо семплирования прямо из N(μ, σ²) VAE берёт стандартный шум ε и детерминированно сдвигает
        и масштабирует его — через это преобразование проходит градиент. Выберите координату и посчитайте
        σ = exp(0,5·log_var), затем z = μ + σ·ε. Для ответа нужна координата z{target + 1}, отмеченная ★.
      </p>
    </div>
  )
}

function rep12Meta(report: RepresentationReport) {
  if (report.task === 'triplet-loss')
    return `Metric learning · триплет эмбеддингов · margin = ${rep12Ru(report.margin, 1)} · ответ в сотых`
  if (report.task === 'cosine-search')
    return `CLIP · изображение и ${report.texts.length} текста · косинусный поиск · ответ в сотых`
  if (report.task === 'reconstruction')
    return `Автоэнкодер · сетка ${report.height}×${report.width} · MSE(x, σ(r)) · ответ в тысячных`
  return `VAE · репараметризация · ${report.mu.length} координаты · z = μ + σ·ε · ответ в сотых`
}

function rep12Link(report: RepresentationReport) {
  if (report.task === 'triplet-loss') return { href: '#lab/l12', label: 'Лаборатория L12' }
  if (report.task === 'cosine-search') return { href: '#lab/l12/clip', label: 'L12 · CLIP' }
  if (report.task === 'reconstruction') return { href: '#lab/l12/ae', label: 'L12 · автоэнкодер' }
  return { href: '#lab/l12/vae', label: 'L12 · VAE' }
}

export function RepresentationExercise({
  run,
  report,
}: {
  run: { title: string }
  report: RepresentationReport
}) {
  const [code, show] = useState(false)
  const link = rep12Link(report)
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-rep12">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href={link.href}>
            <FlaskConical size={15} />
            {link.label}
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{rep12Meta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'triplet-loss' ? (
            <Rep12TripletView report={report} />
          ) : report.task === 'cosine-search' ? (
            <Rep12CosineView report={report} />
          ) : report.task === 'reconstruction' ? (
            <Rep12ReconstructionView report={report} />
          ) : (
            <Rep12ReparamView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
