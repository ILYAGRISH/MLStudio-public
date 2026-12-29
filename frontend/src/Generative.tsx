import { useEffect, useMemo, useState } from 'react'
import { BookOpen, Download, Pause, Play, RotateCcw, StepForward } from 'lucide-react'
import { download } from './api'
import { normal, parabola, parabolaCode, random, type Point } from './generativeMath'
import { Diffusion, GenerationMetrics } from './GenerationDemos'
import FashionLab from './FashionLab'
import ImageLab from './ImageLab'
import './latentLab.css'
import './generative.css'

const pages = [
  ['', 'GAN на параболе', 'Генеративные модели'],
  ['gan', 'DCGAN и cGAN', 'Генерация одежды с GAN'],
  ['metrics', 'IS и FID', 'Как измерить качество генерации'],
  ['diffusion', 'Диффузия', 'Как шум меняет изображение'],
  ['ddpm', 'Обучить DDPM', 'Диффузия на Fashion-MNIST'],
  ['images', 'Свои изображения', 'Свои изображения'],
  ['prompt', 'Текст → PNG', 'Генерация по описанию'],
]

export default function Generative({page}: {page: string; route?: string}) {
  const index = pages.findIndex(p => p[0] === page)
  return <section className="latent-lab gen13">
    <div>
      <h1>{pages[index][2]} <span className="badge">{index>=5 ? 'L13.1 · Практикум' : index ? 'L13 · Генеративные модели' : 'L13'}</span></h1>
      <div className="latent-row gen13-links">
        {(index>=5 ? [pages[0],...pages.slice(5)] : pages).map(([path,title]) => <a key={path} className={path === page ? 'primary' : 'secondary'}
          aria-current={path === page ? 'page' : undefined} href={'#lab/l13' + (path ? '/' + path : '')}>{title}</a>)}
        <a className="secondary" href={'#course/12/' + (index >= 3 ? 3 : 2)}><BookOpen /> Лекция</a>
        <a className="secondary" href="#course/exercises/l13">Упражнения</a>
      </div>
    </div>
    {index>=5 ? <ImageLab text={page==='prompt'} /> : page === '' ? <Parabola /> : page === 'metrics' ? <GenerationMetrics /> :
      page === 'diffusion' ? <Diffusion /> : <FashionLab ddpm={page === 'ddpm'} />}
  </section>
}

const fmt = (n: number) => n.toLocaleString('ru-RU', {maximumFractionDigits: 4})
function Cloud({points, target, scale = 1.4}: {points: Point[]; target?: boolean; scale?: number}) {
  const X = (x: number) => 235 + x * 207 / scale
  const Y = (y: number) => (target ? 178 : 123) - y * (target ? 125 : 103 / scale)
  const ticks = target ? [-1,-.5,0,.5,1] : [-2,0,2]
  return <svg viewBox="0 0 464 258" className="gen13-plot" aria-hidden="true">
    {ticks.map(x => <g key={x}>
      <path d={`M${X(x)} 10V228`} stroke={x ? '#e5e8f2' : '#b4bad2'} />
      <text x={X(x)} y={247} textAnchor="middle">{fmt(x)}</text>
    </g>)}
    {(target ? [-.25,0,.5,1,1.25] : ticks).map(y => <g key={y}>
      <path d={`M32 ${Y(y)}H450`} stroke={y ? '#e5e8f2' : '#b4bad2'} />
      <text x={29} y={Y(y)+4} textAnchor="end">{fmt(y)}</text>
    </g>)}
    {target && <path d={`M${X(-1)} ${Y(1)}Q${X(0)} ${Y(-1)} ${X(1)} ${Y(1)}`}
      stroke="#0ca88f" strokeWidth="5" fill="none" />}
    {points.map(([x,y],i) => <circle key={i} cx={X(x)} cy={Y(y)} r={target ? 3 : 2.4} fill="#6945ec" opacity=".55" />)}
  </svg>
}

function Parabola() {
  const [seed, setSeed] = useState(42)
  const [ds, setD] = useState(2), [gs, setG] = useState(1)
  const [playing, play] = useState(false)
  const [model, replace] = useState(() => parabola(seed, ds, gs))
  const [result, display] = useState(model.snapshot)
  function reset(s = seed, d = ds, g = gs) {
    play(false)
    setSeed(s); setD(d); setG(g)
    const next = parabola(s,d,g)
    replace(next); display(next.snapshot())
  }
  function advance(n: number) {
    model.advance(n)
    display(model.snapshot())
  }
  useEffect(() => {
    if (!playing) return
    const end = model.snapshot().round + 1000
    const id = window.setInterval(() => {
      model.advance(10)
      const state = model.snapshot()
      display(state)
      if (state.round >= end) play(false)
    }, 40)
    return () => window.clearInterval(id)
  }, [playing, model])
  const code = parabolaCode(seed, ds, gs, result.round)
  return <>
    <section className="panel gen13-card">
      <div className="latent-row latent-between">
        <h2>Выучить формулу или распределение?</h2>
        <strong className="gen13-tag">Раунд {fmt(result.round)}</strong>
      </div>
      <p>Настоящие точки: x равномерно распределён от −1 до 1, y = x². Обе сети получают одинаковый шум.
        Нажмите «Обучить» и сравните, какую часть параболы они заполнят.</p>
      <div className="latent-row gen13-controls">
        <button className="primary" onClick={() => play(!playing)}>{playing ? <><Pause /> Пауза</> : <><Play /> Обучить · +1 000</>}</button>
        <button className="secondary" disabled={playing} onClick={() => advance(1)}><StepForward /> +1</button>
        <button className="secondary" disabled={playing} onClick={() => advance(100)}>+100</button>
        <button className="secondary" onClick={() => reset()}><RotateCcw /> Сброс</button>
        <label>Seed <input type="number" min={0} max={1000000} value={seed}
          onChange={e => reset(Math.min(1e6, Math.max(0, Math.trunc(+e.target.value))))} /></label>
        {['D','G'].map((name,i) => <label key={name}>Шагов {name} <select value={i ? gs : ds}
          onChange={e => i ? reset(seed,ds,+e.target.value) : reset(seed,+e.target.value,gs)}>
          {[1,2,3,5].map(v => <option key={v}>{v}</option>)}</select></label>)}
      </div>
      <div className="gen13-pair">
        {[result.naive,result.gan].map((sample,i) => <section key={i}>
          <h3>{i ? 'GAN · генератор против дискриминатора' : 'Наивный подход · минимум |y − x²|'}</h3>
          <Cloud points={sample.points} target />
          <div className="gen13-stats">
            <span>Ошибка<b>{fmt(sample.error)}</b></span>
            <span>Разброс σ(x)<b>{fmt(sample.std)}</b></span>
            <span>Покрытие<b>{sample.coverage} / 10</b></span>
          </div>
        </section>)}
      </div>
      <div className="latent-row gen13-legend"><i /> Генерация · 200 точек <i /> Целевая парабола
        <span>Потери D: {result.round ? fmt(result.dLoss) : '—'} · G: {result.round ? fmt(result.gLoss) : '—'}</span></div>
      <p>Одна точка (0, 0) даёт нулевую ошибку, но почти никакого разнообразия. Для сравнения делим ось x на 10 участков:
        участок занят, если хотя бы одна точка попала в него с ошибкой |y − x²| ≤ 0,12. Целевой σ(x) ≈ 0,577.</p>
      <details><summary>Что происходит за раунд</summary>
        <p>Дискриминатор D различает 64 настоящие и 64 сгенерированные точки по признакам x, y, x², xy, y².
          Его потеря — сумма средних −ln D(real) и −ln(1 − D(fake)). Затем замораживаем D:
          генератор G получает градиент −ln D(G(z)) через него. Наивная сеть получает тот же z и минимизирует среднее |y − x²|.</p>
        <p>G и наивная сеть: 1 → 16 → 2, D: 5 → 24 → 1, скрытая активация tanh. Adam: шаг 0,002 для G и 0,005 для D.
          Смена seed или числа шагов начинает опыт заново. Если G выдаёт однотипные точки, это признак коллапса мод.</p>
      </details>
      <details onToggle={e => { if (e.currentTarget.open) play(false) }}><summary>Python · воспроизвести {result.round} раундов</summary>
        <button className="secondary" onClick={() => download(new Blob([code]), 'L13-parabola.py')}><Download /> Скачать .py</button>
        <pre>{code}</pre>
      </details>
    </section>
    <BoxMuller />
  </>
}

function BoxMuller() {
  const [seed, change] = useState(42)
  const pairs = useMemo(() => {
    const rng = random(seed)
    return Array.from({length: 900}, () => normal(rng))
  }, [seed])
  const [u,v,x,y] = pairs[0]
  return <section className="panel gen13-card">
    <div className="latent-row latent-between"><h2>Преобразование Бокса — Мюллера</h2>
      <button className="secondary" onClick={() => change(seed+1)}>Новый шум · seed {seed}</button></div>
    <p>Откуда берётся нормальный шум? Берём две независимые величины U₁ и U₂ из (0, 1).
      Радиус r = √(−2 ln U₁), угол θ = 2πU₂. Тогда X = r cos θ, Y = r sin θ.</p>
    <div className="gen13-pair">
      <div><h3>Равномерно · 4U − 2 для масштаба</h3>
        <Cloud points={pairs.map(([a,b]) => [4*a-2,4*b-2])} scale={3.5} /></div>
      <div><h3>Нормально · N(0, 1)</h3><Cloud points={pairs.map(p => p.slice(2))} scale={3.5} /></div>
    </div>
    <p>Первая пара из 900: ({fmt(u)}; {fmt(v)}) → ({fmt(x)}; {fmt(y)}). <a href="#course/12/0">К началу лекции →</a></p>
    <details><summary>Python · те же пары</summary><pre>{`import numpy as np
state = ${seed}
def uniform():
    global state
    state = (1664525*state+1013904223) % 2**32
    return (state+.5) / 2**32
u, v = np.array([(uniform(), uniform()) for _ in range(900)]).T
r = np.sqrt(-2*np.log(u))
print(np.c_[r*np.cos(2*np.pi*v), r*np.sin(2*np.pi*v)])`}</pre></details>
  </section>
}
