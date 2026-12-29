import { useEffect, useState } from 'react'
import { api } from './api'

type Ice = {
  features: string[]
  count: number
  grid: number[]
  individual: number[]
  others: number[][]
  average: number[]
  observed: {x: number; y: number}
}
const number = (value: number, digits: number) => value.toLocaleString('ru-RU', {maximumFractionDigits: digits})

function Curves({data}: {data: Ice}) {
  const xs = [...data.grid, data.observed.x]
  const ys = [...data.individual, ...data.average, ...data.others.flat(), data.observed.y]
  const minX = Math.min(...xs), maxX = Math.max(...xs)
  const minY = Math.min(...ys), maxY = Math.max(...ys)
  const x = (value: number) => 56 + 490 * (value - minX) / (maxX - minX || 1)
  const y = (value: number) => 182 - 154 * (value - minY) / (maxY - minY || 1)
  const line = (values: number[]) => values.map((value, i) => `${x(data.grid[i])},${y(value)}`).join(' ')
  return <svg viewBox="0 0 580 232" role="img" aria-label="Кривые индивидуального отклика и среднего отклика леса"
    style={{width: '100%', maxHeight: 350, display: 'block'}}>
    {[0, 1, 2, 3, 4].map(i => {
      const value = minY + (maxY - minY) * i / 4
      return <g key={i} fill="#49516a" fontSize="11">
        <line x1="56" x2="546" y1={y(value)} y2={y(value)} stroke="#e6e7f2" />
        <text x="49" y={y(value)+4} textAnchor="end">{number(value, 1)}</text>
      </g>
    })}
    <path d="M56 24V182H546" fill="none" stroke="#848bad" />
    {data.others.map((values, i) => <polyline key={i} points={line(values)} fill="none" stroke="#c8c6e1" />)}
    <polyline points={line(data.average)} fill="none" stroke="#15806c" strokeWidth="2" strokeDasharray="5 3" />
    <polyline points={line(data.individual)} fill="none" stroke="#6742ed" strokeWidth="3" />
    <circle cx={x(data.observed.x)} cy={y(data.observed.y)} r="5" fill="#6742ed">
      <title>Исходная строка: {number(data.observed.x, 3)} → {number(data.observed.y, 2)}</title>
    </circle>
    <g fill="#49516a" fontSize="11">
      <text x="56" y="198">{number(minX, 2)}</text>
      <text x="546" y="198" textAnchor="end">{number(maxX, 2)}</text>
      <text x="301" y="222" textAnchor="middle">Значение выбранного признака</text>
      <text x="56" y="16">Прогноз модели</text>
    </g>
  </svg>
}

export function ExplainabilityIce() {
  const [feature, selectFeature] = useState(2)
  const [example, selectExample] = useState(1)
  const [data, setData] = useState<Ice>()
  const [reported, setReported] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    api<Ice>(`explainability/ice?feature=${feature}&example=${example}`)
      .then(result => {if (active) {setData(result); setReported(`${feature}:${example}`); setError('')}})
      .catch(err => {if (active) setError(err.message)})
    return () => {active = false}
  }, [feature, example])

  return <section className="panel" style={{padding: '18px 22px', marginTop: 16}}>
    <h2>ICE · как прогноз меняется при замене одного признака</h2>
    <p>Возьмите строку из тестовой части Diabetes. Меняем только выбранный признак; остальные значения остаются
      прежними. Фиолетовая линия — эта строка, серые — другие строки, зелёный пунктир — средний отклик 36 строк.</p>
    {error && <p role="alert">{error}</p>}
    {data ? <>
      <div style={{display:'flex',gap:12,flexWrap:'wrap',marginBottom:8}}>
        <label>Признак <select value={feature} onChange={e => selectFeature(+e.target.value)}>
          {data.features.map((name, i) => <option key={name} value={i}>{name}</option>)}
        </select></label>
        <label>Тестовая строка <select value={example} onChange={e => selectExample(+e.target.value)}>
          {Array.from({length: data.count}, (_, i) => <option key={i}>{i+1}</option>)}
        </select></label>
      </div>
      {reported === `${feature}:${example}` ? <Curves data={data} /> :
        !error && <p role="status">Обновляем кривую отклика…</p>}
      <p><small>Точка показывает прогноз для исходной строки. Сетка построена по 5–95% квантилям обучения.
        При зависимых признаках подстановка может создать неправдоподобную комбинацию: это отклик модели, а не причинный эффект.</small></p>
    </> : !error && <p role="status">Считаем отклик случайного леса…</p>}
  </section>
}
