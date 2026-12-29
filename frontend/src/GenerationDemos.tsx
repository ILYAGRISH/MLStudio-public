import { useEffect, useMemo, useState } from 'react'
import { Dices, Download, Pause, Play } from 'lucide-react'
import { api, download } from './api'
import { Digit } from './DigitCanvas'
import { random, normal } from './generativeMath'

export const clothes = ['Футболка', 'Брюки', 'Пуловер', 'Платье', 'Пальто', 'Сандалия', 'Рубашка', 'Кроссовка', 'Сумка', 'Ботинок']
export const fmt = (x: number) => x.toLocaleString('ru-RU', {maximumFractionDigits: 5})

export function Python({code, name}: {code: string; name: string}) {
  return <details><summary>Код эксперимента · Python</summary>
    <button className="secondary" onClick={() => download(new Blob([code]), `L13-${name}.py`)}><Download /> Скачать .py</button>
    <pre>{code}</pre>
  </details>
}

function Slider({name, min, max, step, value, set}: {
  name: string; min: number; max: number; step: number; value: number; set: (n: number) => void
}) {
  return <label className="gen13-slider">{name} <b>{fmt(value)}</b>
    <input type="range" min={min} max={max} step={step} value={value} onChange={e => set(+e.target.value)} />
  </label>
}

export function GenerationMetrics() {
  const [confidence, setConfidence] = useState(.93)
  const [count, setCount] = useState(4)
  const [shift, setShift] = useState(.7)
  const [scale, setScale] = useState(.6)
  const rows = Array.from({length: 4}, (_,i) => i < count ? [confidence,1-confidence] : [1-confidence,confidence])
  const means = [0,1].map(k => rows.reduce((a,p) => a+p[k]/4,0))
  const kl = rows.map(row => row.reduce((s,p,j) => s + (p ? p*Math.log(p/means[j]) : 0),0))
  const score = Math.exp(kl.reduce((s,x) => s+x/4,0))
  const fd = shift**2 + (1-scale)**2
  function curve(mu: number, sigma: number) {
    return Array.from({length: 301}, (_,i) => {
      const x = (i-150)/30
      const y = Math.exp(-.5*((x-mu)/sigma)**2)/sigma
      return `${i*1.6},${183-145*y*Math.min(1,scale)}`
    }).join(' ')
  }
  return <>
    <div className="gen13-pair">
      <section className="panel gen13-card">
        <div className="latent-row latent-between"><h2>Inception Score ↑</h2><strong className="gen13-tag">IS = {fmt(score)}</strong></div>
        <p>Учебный классификатор различает два класса. Что произойдёт, если четыре очень чётких изображения окажутся одинаковыми?</p>
        <div className="latent-row gen13-legend"><i /> Сумка <i /> Ботинок</div>
        {[...rows,means].map(([p,q],i) => <div key={i} className="gen13-bar">
          <span>{i === 4 ? 'Среднее' : `Объект ${i+1}`}</span>
          <div><div style={{width:`${p*100}%`}} /></div><b>{fmt(p)} / {fmt(q)}</b>
        </div>)}
        <Slider name="Уверенность" min={.5} max={1} step={.01} value={confidence} set={setConfidence} />
        <Slider name="Сумок из четырёх" min={0} max={4} step={1} value={count} set={setCount} />
        <p>IS = exp(среднее KL(p(y|x) ‖ p(y))). Вклад объектов: {kl.map(fmt).join('; ')}.
          Максимум здесь равен 2: уверенные ответы и равные доли классов. IS не сравнивает объекты с реальными.</p>
        <button className="secondary" onClick={() => {setCount(count === 2 ? 4 : 2); setConfidence(1)}}>
          {count === 2 ? 'Оставить один класс' : 'Сбалансировать классы'}</button>
      </section>
      <section className="panel gen13-card">
        <div className="latent-row latent-between"><h2>Расстояние Фреше ↓</h2><strong className="gen13-tag">FD = {fmt(fd)}</strong></div>
        <p>В FID сравнивают статистики признаков сети Inception. Разберём формулу на одном признаке с нормальным распределением.</p>
        <div className="latent-row gen13-legend"><i /> Генерация <i /> Реальные данные</div>
        <svg viewBox="0 0 480 210" className="gen13-plot" role="img" aria-label="Плотности признака">
          {[-4,-2,0,2,4].map(x => <g key={x}><path stroke="#d9dfed" d={`M${240+x*48} 15V183`} />
            <text x={240+x*48} y={201} textAnchor="middle">{x}</text></g>)}
          <polyline points={curve(0,1)} stroke="#0ca88f" strokeWidth="4" fill="none" />
          <polyline points={curve(shift,scale)} stroke="#6945ec" strokeWidth="3" strokeDasharray="6 3" fill="none" />
        </svg>
        <Slider name="Среднее генерации μ" min={-2} max={2} step={.05} value={shift} set={setShift} />
        <Slider name="Стандартное отклонение σ" min={.1} max={2} step={.05} value={scale} set={setScale} />
        <p>FD = (μ − 0)² + (σ − 1)² = {fmt(shift**2)} + {fmt((1-scale)**2)}.
          Нулевое расстояние означает совпадение первых двух моментов. В общем случае этого мало для совпадения распределений.</p>
        <button className="secondary" onClick={() => {setShift(0);setScale(1)}}>Совместить распределения</button>
      </section>
    </div>
    <section className="panel gen13-card">
      <h2>Сравнение моделей на Fashion-MNIST</h2>
      <p>Здесь оба примера учебные. При обучении <a href="#lab/l13/gan">DCGAN и cGAN</a> считаем многомерное расстояние Фреше
        по 49 средним яркостям блоков 4×4. Это позволяет оценить форму и разнообразие без загрузки Inception.
        Значения нельзя сравнивать с опубликованным FID.</p>
      <Python name="metrics" code={`import math
rows = ${JSON.stringify(rows)}
mean = [sum(col)/len(rows) for col in zip(*rows)]
kl = [sum(p*math.log(p/q) for p,q in zip(row,mean) if p) for row in rows]
print("IS", math.exp(sum(kl)/len(kl)))
mu, sigma = ${shift}, ${scale}
print("FD", mu**2 + (sigma-1)**2)`} />
    </section>
  </>
}

function schedule(cosine: boolean) {
  const alpha = [1]
  const f = (i: number) => Math.cos((i/1000+.008)/1.008*Math.PI/2)**2
  for (let i=1; i<=1000; i++) {
    const beta = cosine ? Math.min(.999, 1-f(i)/f(i-1)) : .0001 + .0199*(i-1)/999
    alpha.push(alpha[i-1]*(1-beta))
  }
  return alpha
}
const linear = schedule(false), cosine = schedule(true)

export function Diffusion() {
  const [images, load] = useState<number[][]>([])
  const [error, fail] = useState('')
  const [item, choose] = useState(9), [seed, setSeed] = useState(42)
  const [t, setTime] = useState(400), [cos, setCos] = useState(true)
  const [playing, play] = useState(false), [delta, setDelta] = useState(.1)
  useEffect(() => {
    api<{pixels:number[][]}[]>('generative/examples').then(v => load(v.map(x => x.pixels.flat()))).catch(e => fail(e.message))
  }, [])
  useEffect(() => {
    if (!playing || t === 1000) return
    const timer = window.setTimeout(() => setTime(Math.min(1000,t+10)), 65)
    return () => window.clearTimeout(timer)
  }, [playing,t])
  const [eps, residual] = useMemo(() => {
    const rng = random(seed), pairs = Array.from({length:784},() => normal(rng))
    return [pairs.map(p => p[2]), pairs.map(p => p[3])]
  },[seed])
  if (!images.length) return <div className="panel gen13-card">{error || 'Загрузка Fashion-MNIST…'}</div>
  const a = (cos ? cosine : linear)[t], signal = Math.sqrt(a), noise = Math.sqrt(1-a)
  const x = images[item].map(p => p/127.5-1)
  const noisy = x.map((v,i) => signal*v + noise*eps[i])
  const estimate = noisy.map((v,i) => (v-noise*(eps[i]+delta*residual[i]))/signal)
  const mse = estimate.reduce((s,v,i) => s+(v-x[i])**2,0)/784
  const stop = (v: number) => { play(false); setTime(v) }
  const paths = [linear,cosine].map(arr => arr.map((v,i) => `${26+i*.52},${165-150*v}`).join(' '))
  return <section className="panel gen13-card">
    <div className="latent-row latent-between"><h2>Прямой процесс · Fashion-MNIST</h2>
      <div className="latent-row gen13-controls">
        <select aria-label="Предмет" value={item} onChange={e => choose(+e.target.value)}>
          {clothes.map((name,i) => <option value={i} key={i}>{name}</option>)}
        </select>
        <button className="secondary" onClick={() => setSeed(seed+1)}><Dices /> Шум · {seed}</button>
      </div>
    </div>
    <p>Выберите предмет и меняйте t. При одном seed шум ε закреплён, чтобы было видно влияние расписания.
      Кадры вычисляются сразу из оригинала, а не цепочкой друг из друга.</p>
    <div className="gen13-noise">
      {[x,eps,noisy,estimate].map((values,i) => <figure key={i}>
        <Digit image={values.map(v => 127.5*(1+v))} />
        <figcaption>{['Оригинал x₀','Шум ε',`Смесь x${'ₜ'} · ${t}`,'Оценка x₀'][i]}</figcaption>
      </figure>)}
    </div>
    <div className="gen13-pair">
      <div className="gen13-stack">
        <div className="latent-row">
          <button className="primary" onClick={() => {if (t === 1000) setTime(0); play(!playing || t === 1000)}}>
            {playing && t < 1000 ? <><Pause /> Пауза</> : <><Play /> Зашумить</>}</button>
          <button className="secondary" onClick={() => stop(0)}>К началу</button>
        </div>
        <Slider name="Шаг t" value={t} min={0} max={1000} step={1} set={stop} />
        <div className="latent-row">{['Линейное β','Косинусное'].map((v,i) =>
          <button key={v} className={cos === !!i ? 'primary':'secondary'} onClick={() => setCos(!!i)}>{v}</button>)}</div>
        <Slider name="Ошибка оценки шума · σ" min={0} max={.5} step={.01} value={delta} set={setDelta} />
        <strong>MSE до обрезки яркости: {fmt(mse)}</strong>
      </div>
      <div className="gen13-stack">
        <h3>Доля сигнала ᾱₜ = ∏ (1 − βᵢ)</h3>
        <svg viewBox="0 0 570 194" className="gen13-plot" role="img" aria-label="Сравнение расписаний">
          {[0,.5,1].map(v => <g key={v}><path d={`M26 ${165-150*v}h520`} stroke="#d9dfed"/>
            <text y={169-150*v}>{fmt(v)}</text><text x={26+520*v} y={186} textAnchor="middle">{v*1000}</text></g>)}
          {paths.map((d,i) => <polyline key={i} points={d} fill="none" stroke={i ? '#0ca88f':'#6945ec'} strokeWidth={cos === !!i ? 4:2}/>)}
          <path d={`M${26+t*.52} 10V165`} stroke="#202137" strokeDasharray="4 4"/>
          <circle cx={26+t*.52} cy={165-150*a} r="5" fill="#202137" />
        </svg>
        <div className="latent-row gen13-legend"><i /> Линейное · {fmt(linear[t])} <i /> Косинусное · {fmt(cosine[t])}</div>
      </div>
    </div>
    <div className="gen13-note">xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε = {fmt(signal)} · x₀ + {fmt(noise)} · ε</div>
    <p>В этом опыте мы знаем ε и намеренно добавляем к нему ошибку. Оценку x₀ получаем, вычитая предсказанный шум с его весом и деля на √ᾱₜ.
      На поздних шагах даже небольшая ошибка усиливается. В <a href="#lab/l13/ddpm">обучаемой DDPM</a> шум предсказывает U-Net.</p>
    <Python name="diffusion" code={`import numpy as np
x = np.array(${JSON.stringify(images[item])})/127.5-1
state = ${seed}
def uniform():
    global state
    state = (1664525*state+1013904223) % 2**32
    return (state+.5)/2**32
u,v = np.array([(uniform(),uniform()) for _ in x]).T
r = np.sqrt(-2*np.log(u))
eps, error = r*np.cos(2*np.pi*v), r*np.sin(2*np.pi*v)
f = np.cos((np.arange(1001)/1000+.008)/1.008*np.pi/2)**2
beta = ${cos ? 'np.minimum(.999,1-f[1:]/f[:-1])':'np.linspace(.0001,.02,1000)'}
a = np.prod(1-beta[:${t}])
xt = np.sqrt(a)*x + np.sqrt(1-a)*eps
estimate = (xt-np.sqrt(1-a)*(eps+${delta}*error))/np.sqrt(a)
print("alpha_bar", a, "MSE", np.mean((x-estimate)**2))`} />
  </section>
}
