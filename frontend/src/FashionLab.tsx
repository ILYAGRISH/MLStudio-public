import { useEffect, useRef, useState } from 'react'
import { Code2, Dices, Download, History, Play, SlidersHorizontal, Sparkles, Square } from 'lucide-react'
import { api, download } from './api'
import { Digit } from './DigitCanvas'
import { clothes, fmt } from './GenerationDemos'
import {
  RUN_TOOLS,
  RunNotFound,
  resolveRequestedRun,
  runHref,
  runJournalHref,
  useRunLocation,
} from './runNavigation'

type Variant = 'dcgan' | 'cgan' | 'ddpm'
type Config = {architecture: 'generative'; variant: Variant; limit: number; epochs: number; rate: number;
  steps: number; device: string; seed: number; spectral: boolean}
type Epoch = {epoch: number; loss: number; discriminator: number | null; validation: number}
type Frame = {image: number[]; t: number}
type Sample = {images: number[][]; frames: Frame[]}
type Result = {history: Epoch[]; originals: number[][]; preview: number[][]; frames: Frame[]; validation: number;
  best_epoch: number; test: {score: number} | null; device: string; params: number}
const statuses = {running:'Обучение', testing:'Финальный тест', error:'Ошибка', cancelled:'Остановлено', done:'Готово'}
const titles = {dcgan:'DCGAN', cgan:'cGAN', ddpm:'DDPM'}
type Run = {id: string; config: Config; result: Result | null; created: string; status: keyof typeof statuses;
  error: string; checkpoint: boolean}
type State = {ready: boolean; reason: string; busy: {title: string; href: string} | null; runs: Run[]}
const active = (run: Run) => run.status === 'running' || run.status === 'testing'
const seedValue = (n: number) => Math.min(1e6,Math.max(0, Math.trunc(n)))

function Curve({result, ddpm}: {result: Result; ddpm: boolean}) {
  const [selection, select] = useState<number>()
  const rows = result.history
  const index = selection ?? rows.length - 1, current = rows[index]
  const curves = ddpm ? ['loss','validation'] as const : ['loss','discriminator','validation'] as const
  const colors = {loss:'#6847ee',discriminator:'#ea9249',validation:'#0ca88f'}
  const labels = {loss:ddpm ? 'MSE шума' : 'Потери G', discriminator:'Потери D', validation:ddpm ? 'MSE валидации' : 'FD₄₉'}
  const high = Math.max(.00001,...rows.flatMap(row => curves.map(k => row[k] ?? 0))) * 1.05
  const x = (i: number) => 75 + i*535/Math.max(rows.length-1,1)
  const y = (v: number) => 155-v*140/high
  return <div className="latent-curve">
    <div className="latent-row latent-between"><h3>Эпоха {current.epoch} из {rows.length}</h3>
      <small>Лучшие веса · эпоха {result.best_epoch}</small></div>
    <svg viewBox="0 0 635 182" onPointerMove={e => {
      const r=e.currentTarget.getBoundingClientRect()
      select(Math.round(Math.max(0,Math.min(1,((e.clientX-r.left)/r.width*635-75)/535))*(rows.length-1)))
    }} onPointerLeave={() => select(undefined)}>
      {[0,.5,1].map(v => <g key={v}><path stroke="#e3e5f0" d={`M75 ${y(high*v)}H610`} />
        <text textAnchor="end" x="68" y={y(high*v)+4}>{fmt(high*v)}</text></g>)}
      {rows.map((row,i) => i === rows.length-1 || (i%Math.ceil(rows.length/8)===0 && i < rows.length-Math.ceil(rows.length/8)) ?
        <text key={i} x={x(i)} y="176" textAnchor="middle">{row.epoch}</text> : null)}
      <path d={`M${x(index)} 12V155`} stroke="#aab0c5" strokeDasharray="4 4"/>
      {curves.map(k => <g key={k}>
        <polyline points={rows.map((row,i) => `${x(i)},${y(row[k]!)}`).join(' ')} fill="none" stroke={colors[k]} strokeWidth="3"/>
        <circle cx={x(index)} cy={y(current[k]!)} r="5" fill={colors[k]} />
      </g>)}
    </svg>
    <div className="latent-row">{curves.map(k => <span key={k}><i style={{background:colors[k]}} /> {labels[k]}: <b>{fmt(current[k]!)}</b></span>)}</div>
  </div>
}

function Gallery({images, names}: {images: number[][]; names?: string[]}) {
  return <div className="latent-preview gen13-gallery">{images.map((image,i) =>
    <figure key={i} title={names?.[i]}><Digit image={image} />{names && <figcaption>{names[i]}</figcaption>}</figure>)}</div>
}

function Trace({frames}: {frames: Frame[]}) {
  const [index, setIndex] = useState(7)
  return <div className="gen13-stack">
    <h3>Обратный процесс · первый образец</h3>
    <div className="latent-frames gen13-frames">
      {frames.map(({image,t},i) => <button key={i} onClick={() => setIndex(i)} aria-pressed={index===i}>
        <Digit image={image} />{t}</button>)}
    </div>
    <div className="latent-row gen13-trace">
      <Digit image={frames[index].image} />
      <label>Шаг t = {frames[index].t} · от шума к изображению
        <input type="range" value={index} min={0} max={frames.length-1} onChange={e => setIndex(+e.target.value)}/>
        <small>Показаны 11 состояний. Веса U-Net одни и те же для всех t.</small>
      </label>
    </div>
  </div>
}

function Inference({run, locked, pending}: {run: Run; locked: boolean; pending: (b: boolean) => void}) {
  const {variant, steps} = run.config
  const [seed, change] = useState(run.config.seed+1 > 1e6 ? 0 : run.config.seed+1)
  const [label, pick] = useState(-1)
  const [solver, solve] = useState('ddpm')
  const [sample, show] = useState<(Sample & {title:string; label:number})>()
  const [busy, working] = useState(false)
  const [error, fail] = useState('')
  async function generate() {
    pending(true); working(true); fail('')
    try {
      const out = await api<Sample>(`generative/${run.id}/predict`, {seed, label:label < 0 ? null : label, solver})
      show({...out,label,title:`Seed ${seed}` + (variant==='ddpm' ? ` · ${solver.toUpperCase()}` : '')})
    } catch(e) { fail((e as Error).message) }
    finally { pending(false); working(false) }
  }
  return <section className="panel gen13-card">
    <h2>Генерация из нового шума · {titles[variant]}</h2>
    <p>{variant==='cgan' ? 'Сравните все метки при одном и том же z или выберите предмет и получите десять вариантов с разными z.' :
      variant==='ddpm' ? 'В DDPM на промежуточных шагах добавляется случайный шум. Для сравнения DDIM проходит укороченную сетку без дополнительного шума. При одинаковом seed стартовая картинка совпадает.' :
        'Для каждого образца берём 64 независимых числа из стандартного нормального распределения. DCGAN не получает метку класса.'}</p>
    <div className="latent-row gen13-controls">
      <label>Seed <input min={0} max={1000000} type="number" value={seed} onChange={e => change(seedValue(+e.target.value))}/></label>
      <button className="secondary" onClick={() => change((seed+1)%1000001)}><Dices /> Другой шум</button>
      {variant==='cgan' && <select aria-label="Класс генерации" value={label} onChange={e => pick(+e.target.value)}>
        <option value="-1">Все классы · один z</option>{clothes.map((v,i) => <option key={i} value={i}>{v}</option>)}</select>}
      {variant==='ddpm' && <select aria-label="Метод генерации" value={solver} onChange={e => solve(e.target.value)}>
        <option value="ddpm">DDPM · {steps} шагов</option><option value="ddim">DDIM · 20 шагов</option></select>}
      <button className="primary" disabled={locked} onClick={generate}><Sparkles /> {busy ? 'Генерируем…' : 'Сгенерировать'}</button>
    </div>
    {error && <div role="alert" className="latent-alert">{error}</div>}
    {sample && <>
      <h3>{sample.title}</h3>
      <Gallery images={sample.images} names={variant==='cgan' ? sample.label < 0 ? clothes : Array(10).fill(clothes[sample.label]) : undefined}/>
      {!!sample.frames.length && <Trace frames={sample.frames} />}
    </>}
  </section>
}

export default function FashionLab({ddpm}: {ddpm: boolean; route?: string}) {
  const [cfg, set] = useState<Config>({architecture:'generative', variant:ddpm?'ddpm':'cgan',
    limit:10000, epochs:5, rate:.0002, steps:100, seed:42, device:'auto', spectral:true})
  const [id, select] = useState('')
  const [state, load] = useState<State>()
  const [pending, setPending] = useState(false)
  const [error, fail] = useState('')
  const [code, show] = useState('')
  const [confirm, ask] = useState(false)
  const codeBox = useRef<HTMLDivElement>(null)
  const runNav = useRunLocation()
  const journalHref = runJournalHref(ddpm ? RUN_TOOLS.l13ddpm : RUN_TOOLS.l13gan)
  const runs = state?.runs.filter(r => (r.config.variant === 'ddpm') === ddpm) ?? []
  const explicitRun = runNav.hasRunParam
  const requestedRun = explicitRun ? resolveRequestedRun(runs, runNav.requestedId) : undefined
  const run = explicitRun
    ? (requestedRun ?? null)
    : (runs.find(r => r.id===id) ?? runs.find(r => r.config.variant===cfg.variant))
  const missingRun = explicitRun && Boolean(state) && !requestedRun
  const loadFailed = !state && Boolean(error)
  const result = run?.result
  const running = state?.runs.find(active)
  const locked = !!running || pending || !state?.ready || !!state?.busy
  const score = ddpm ? 'MSE шума' : 'FD₄₉'
  useEffect(() => {
    if (pending) return
    let disposed = false, timer: number, generation = 0
    async function refresh() {
      window.clearTimeout(timer)
      const version = ++generation
      try {
        const next = await api<State>('generative')
        if (disposed || version !== generation) return
        load(next)
        if (next.busy || next.runs.some(active)) timer = window.setTimeout(refresh, 1250)
      } catch(e) { if (!disposed) fail((e as Error).message) }
    }
    refresh()
    window.addEventListener('focus', refresh)
    return () => {disposed=true; window.clearTimeout(timer); window.removeEventListener('focus',refresh)}
  },[pending])
  useEffect(() => { if (code) codeBox.current?.scrollIntoView({block:'nearest'}) }, [code])
  function update(changes: Partial<Config>) {
    set(prev => ({...prev, ...changes}))
    show(''); fail(''); ask(false)
  }
  function choose(r: Run) {select(r.id);runNav.selectRun(r.id);update(r.config)}
  async function act(action: 'new'|'test'|'resume'|'cancel'|'code') {
    fail(''); setPending(true); ask(false)
    try {
      if (action === 'code') {
        show(code ? '' : (await api<{code:string}>('neural/code',cfg)).code)
        return
      }
      const next = await api<Run>(action==='new'?'neural':`neural/${run!.id}/${action}`,action==='new'?cfg:{})
      load(prev => prev && ({...prev,runs:[next,...prev.runs.filter(r => r.id!==next.id)]}))
      choose(next)
    } catch(e) { fail((e as Error).message) }
    finally {setPending(false)}
  }
  function field(key: 'epochs'|'steps'|'limit'|'rate', title: string, values: number[]) {
    return <label>{title}<select value={cfg[key]} onChange={e => update({[key]:+e.target.value})}>
      {[...new Set([...values,cfg[key]])].map(v => <option value={v} key={v}>{fmt(v)}</option>)}
    </select></label>
  }
  return <>
    <p>{ddpm ? 'U-Net видит зашумлённый снимок и номер шага. Она предсказывает добавленный шум, чтобы затем шаг за шагом получить предмет из случайной картинки.' :
      'Генератор увеличивает карту 7×7 до 28×28, а дискриминатор учится отличать результат от снимков Fashion-MNIST. В cGAN обе сети получают ещё и метку предмета.'}</p>
    {(error || state?.reason) && <div className="latent-alert" role="alert">{error || state?.reason}</div>}
    {state?.busy && <a className="latent-alert" href={state.busy.href}>Выполняется {state.busy.title} →</a>}
    {running && running.id!==run?.id && <a className="latent-alert" onClick={() => choose(running)}
      href={runHref(running.config.variant==='ddpm'?'lab/l13/ddpm':'lab/l13/gan', running.id)}>Активный запуск: {titles[running.config.variant]} →</a>}
    <div className="latent-columns">
      <div className="panel latent-settings">
        <h2><SlidersHorizontal size={18}/> Новое обучение</h2>
        {!ddpm && <div className="latent-row">{(['dcgan','cgan'] as const).map(v =>
          <button key={v} disabled={pending} className={cfg.variant===v?'primary':'secondary'}
            onClick={() => {select('');runNav.clearRun();update({variant:v})}}>{titles[v]}</button>)}</div>}
        <fieldset className="latent-fields" disabled={pending}>
          {field('limit','Примеров',[1000,5000,10000,25000,50000])}
          {field('epochs','Эпох',[1,2,5,10,15,20,30])}
          {field('rate','Шаг Adam',[.00005,.0001,.0002,.0005,.001,.002])}
          {ddpm ? field('steps','Шагов T',[50,100,200]) :
            <label>Спектр. норма<select value={+cfg.spectral} onChange={e => update({spectral:!!+e.target.value})}>
              <option value="1">Да</option><option value="0">Нет</option></select></label>}
          <label>Seed<input type="number" min={0} max={1e6} value={cfg.seed} onChange={e => update({seed:seedValue(+e.target.value)})}/></label>
          <label>Устройство<select value={cfg.device} onChange={e => update({device:e.target.value})}>
            <option value="auto">Авто</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
        </fieldset>
        <p>{ddpm ? 'Косинусное расписание. Для генерации берём сглаженные веса U-Net (EMA).' :
          'Спектральная нормализация ограничивает усиление сигнала в слоях дискриминатора.'}</p>
        <button className="primary" disabled={locked} onClick={() => act('new')}><Play /> Обучить {titles[cfg.variant]}</button>
        <button className="secondary" disabled={pending} onClick={() => act('code')}><Code2 /> {code?'Скрыть Python':'Код обучения'}</button>
        <h2><History size={18}/> Запуски</h2>
        {!missingRun && <div className="latent-history">
          {!runs.length && <small>Здесь появятся сохранённые модели.</small>}
          {runs.map(r => <button key={r.id} aria-pressed={run?.id===r.id} disabled={pending} onClick={() => choose(r)}>
            <b>{titles[r.config.variant]} · {new Date(r.created).toLocaleString('ru-RU')}</b>
            <span>{r.result?.test?'Тест выполнен':statuses[r.status]} · эпох: {r.result?.history.length ?? 0}</span>
          </button>)}
        </div>}
      </div>
      <section className="panel latent-results">
        {missingRun ? <RunNotFound
          runId={runNav.requestedId}
          journalHref={journalHref}
          labHref={runNav.labHref}
        /> : loadFailed ? <RunNotFound
          kind="error"
          runId={runNav.requestedId}
          error={error}
          journalHref={journalHref}
          labHref={runNav.labHref}
        /> : !run ? <div className="latent-empty">
          <h2>{ddpm?'Шум → U-Net → изображение':'Шум → генератор → изображение'}</h2>
          <p>Запустите обучение. После первой эпохи появятся образцы, график потерь и сохранённые веса.</p>
        </div> : <>
          <div className="latent-row latent-between">
            <h2>{titles[run.config.variant]} · {statuses[run.status]} · эпох: {result?.history.length ?? 0}</h2>
            {active(run) && <button className="secondary" disabled={pending} onClick={() => act('cancel')}><Square /> Остановить</button>}
            <small>Обучение: {fmt(run.config.limit)} · шаг {fmt(run.config.rate)} · seed {run.config.seed}
              {ddpm ? ` · T = ${run.config.steps}` : ` · спектральная норма: ${run.config.spectral?'да':'нет'}`}</small>
          </div>
          {run.error && <div className="latent-alert">{run.error}</div>}
          {result && <>
            <h3>Оригиналы · Fashion-MNIST</h3>
            <Gallery images={result.originals} names={clothes}/>
            <h3>Генерация · лучшая эпоха {result.best_epoch}</h3>
            <Gallery images={result.preview} names={run.config.variant==='cgan'?clothes:undefined}/>
            <p>{run.config.variant==='cgan'?'Один и тот же шум и десять разных меток. Подписи обозначают запрошенный класс.':
              'Классы не задаются. Порядок сгенерированных предметов не связан с оригиналами.'}</p>
            <Curve key={run.id} result={result} ddpm={ddpm}/>
            <strong>Валидация · {score} = {fmt(result.validation)}{result.test && ` · Тест = ${fmt(result.test.score)}`}</strong>
            <p>{ddpm?'Для выбора весов сравниваем предсказанный и настоящий шум на 10 000 снимках. Шаги и шум фиксированы по эпохам.' :
              <>Выбираем минимум <a href="#lab/l13/metrics">расстояния Фреше</a> между 1 000 реальных и 1 000 созданных изображений по яркости 49 блоков. Это упрощённая метрика, не Inception FID.</>}</p>
            <small>{result.device} · {fmt(result.params)} параметров {ddpm?'U-Net':'генератора'} · 10 000 изображений в резерве для теста</small>
            {!active(run) && run.checkpoint && !result.test && <div className="latent-row">
              <button className="secondary" disabled={locked} onClick={() => act('resume')}>Продолжить · +{run.config.epochs} эпох</button>
              <button className="secondary" disabled={locked} onClick={() => ask(!confirm)}>Финальный тест</button>
            </div>}
            {confirm && <div className="latent-alert">
              <p>После оценки лучших весов продолжение и повторный тест станут недоступны.</p>
              <div className="latent-row"><button className="primary" disabled={locked} onClick={() => act('test')}>Выполнить тест</button>
                <button className="secondary" onClick={() => ask(false)}>Отмена</button></div>
            </div>}
          </>}
        </>}
      </section>
    </div>
    {result && result.frames.length > 0 && <section className="panel gen13-card"><Trace frames={result.frames}/></section>}
    {result && run?.checkpoint && <Inference key={`${run.id}-${result.best_epoch}`} run={run} locked={locked} pending={setPending} />}
    {code && <div className="panel latent-code" ref={codeBox}>
      <div className="latent-row latent-between"><h2>Python · настройки нового обучения</h2>
        <button className="secondary" onClick={() => download(new Blob([code]),`L13-${cfg.variant}.py`)}><Download /> Скачать .py</button></div>
      <p>Запускайте из корня проекта в .venv-nn. Скрипт сохранит лучшие веса в generator.pt и образцы в sample.pgm.</p>
      <pre>{code}</pre>
    </div>}
  </>
}
