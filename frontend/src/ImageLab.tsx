import { useEffect, useRef, useState } from 'react'
import { Dices, Download, FolderOpen, History, Play, SlidersHorizontal, Sparkles, Square, Upload } from 'lucide-react'
import { api } from './api'
import { fmt } from './GenerationDemos'
import {
  RUN_TOOLS,
  RunNotFound,
  resolveRequestedRun,
  runHref,
  runJournalHref,
  useRunLocation,
} from './runNavigation'
import './imageLab.css'

type Dataset = {id:string; title:string; rows:number; duplicates:number; classes:string[]; counts:number[]
  splits:{train:number;validation:number;test:number}}
const names = {dcgan:'DCGAN',cgan:'cGAN',vae:'VAE',ddpm:'DDPM',lora:'LoRA'}
type Variant = keyof typeof names
const descriptions = {
  dcgan:'Генерация из случайного шума без выбора класса.',
  cgan:'Генерация по метке. Для каждого класса нужна своя подпапка.',
  vae:'Кодирование и восстановление изображений. Новые варианты получаются из нормального шума.',
  ddpm:'U-Net учится предсказывать шум. При генерации можно выбрать DDPM или ускоренный DDIM.',
  lora:'Дообучение слоёв внимания Stable Diffusion 1.5. Базовые веса остаются замороженными. Нужна CUDA.',
}
const metrics = {dcgan:'FD по блокам',cgan:'FD по блокам',vae:'MSE + β × KL',ddpm:'MSE шума',lora:'MSE шума в скрытом пространстве'}
const defaults = {size:32, channels:3, steps:100, flip:false, spectral:true, seed:42, beta:.001, batch:32,
  epochs:5, rate:.0002, device:'auto', caption:'a photo of sks {class}', rank:4}
type Config = typeof defaults & {variant:Variant; dataset:string}
type Epoch = {epoch:number; loss:number; discriminator?:number; validation:number}
type Report = {history:Epoch[]; title:string; classes:string[]; best_epoch:number; validation:number;
  test:{score:number}|null; preview:string[]; params:number; device:string; allocated?:number}
const statuses = {running:'Обучение',testing:'Тестирование',cancelled:'Остановлено',done:'Готово',error:'Ошибка'}
type Run = {id:string; config:Config; result:Report|null; created:string; checkpoint:boolean; status:keyof typeof statuses; error:string}
type State = {datasets:Dataset[]; runs:Run[]; ready:boolean; sd:boolean; reason:string; busy:{href:string;title:string}|null}
type Output = {images:string[]; device:string; seconds:number; allocated?:number; title:string}
const active = (r:Run) => ['running','testing'].includes(r.status)
const clampSeed = (n:number) => Math.max(0,Math.min(1e6,Math.floor(n)))
const setup = 'Для локальной Stable Diffusion и LoRA запустите install-l13-1.bat. Веса займут около 2,75 ГБ.'

function UploadSet({onLoad}: {onLoad:(ds:Dataset)=>void}) {
  const [files,setFiles] = useState<File[]>([])
  const [title,name] = useState('')
  const [busy,working] = useState(false)
  const [error,fail] = useState('')
  const folder = useRef<HTMLInputElement>(null), archive = useRef<HTMLInputElement>(null)
  function select(input:HTMLInputElement) {
    const list = Array.from(input.files ?? []).filter(f => /\.(png|jpe?g|webp|zip)$/i.test(f.name))
    input.value=''
    fail(!list.length?'Выберите JPEG, PNG, WebP или ZIP.':list.length>1000?'Больше 1 000 файлов — упакуйте папку в ZIP.':'')
    setFiles(list)
    const first=list[0]
    if (first) name(first.webkitRelativePath?.split('/')[0] || first.name.replace(/\.[^.]+$/,''))
  }
  async function submit() {
    working(true); fail('')
    try {
      const data=new FormData()
      data.append('title',title)
      data.append('paths',JSON.stringify(files.map(f=>f.webkitRelativePath || f.name)))
      files.forEach(f=>data.append('files',f))
      const ds=await api<Dataset>('images/upload',data)
      setFiles([]); name(''); onLoad(ds)
    } catch(e) {fail((e as Error).message)}
    finally {working(false)}
  }
  return <section className="panel gen13-card">
    <div className="latent-row latent-between"><h2>Загрузить свой набор</h2>
      <a href="/api/images/example.zip" download="shapes.zip"><Download size={15}/> Пример ZIP · 3 класса</a></div>
    <p>Папка или ZIP: <code>цветы/розы/01.jpg</code>, <code>цветы/пионы/02.jpg</code>. Имя папки над файлом станет классом.
      Можно выбрать отдельные снимки без классов. Для каждого класса нужны минимум 3 разных изображения.</p>
    <div className="latent-row">
      <input hidden ref={folder} type="file" multiple {...{webkitdirectory:''}} onChange={e=>select(e.target)}/>
      <input hidden ref={archive} type="file" multiple accept=".jpg,.jpeg,.png,.webp,.zip" onChange={e=>select(e.target)}/>
      <button className="secondary" disabled={busy} onClick={()=>folder.current?.click()}><FolderOpen/> Выбрать папку</button>
      <button className="secondary" disabled={busy} onClick={()=>archive.current?.click()}><Upload/> ZIP или снимки</button>
      {!!files.length && <><input className="im-title" aria-label="Название набора" value={title} maxLength={100}
        placeholder="Название набора" onChange={e=>name(e.target.value)}/>
        <button className="primary" disabled={busy||!title.trim()||files.length>1000} onClick={submit}>
          {busy?'Проверяем…':`Добавить · файлов: ${files.length}`}</button></>}
    </div>
    <small>JPEG, PNG, WebP · до 16 МиБ на снимок, 512 МиБ суммарно. До 1 000 файлов или 5 000 в ZIP.
      Копии сохраняются локально в storage/datasets. Дубликаты внутри класса исключаются.</small>
    {error && <div className="latent-alert" role="alert">{error}</div>}
  </section>
}

function Pictures({urls, title, large=false}: {urls:string[];title:string;large?:boolean}) {
  return <div className={'im-pictures'+(large?' im-large':'')}>
    {urls.map((src,i)=><a key={i} href={src} download={`${title}-${i+1}.png`}>
      <img src={src} alt={`Вариант ${i+1}`}/><span><Download size={14}/> PNG {i+1}</span>
    </a>)}
  </div>
}

function TrainingHistory({report,variant}: {report:Report;variant:Variant}) {
  const rows=report.history
  const [index,select]=useState<number>()
  const current=rows[index ?? rows.length-1] ?? rows[rows.length-1]
  const max=Math.max(.000001,...rows.map(e=>e.validation))
  const x=(epoch:number)=>20+(epoch-1)*480/Math.max(1,rows.length-1)
  const y=(v:number)=>112-v*100/max
  return <div className="gen13-stack">
    <div className="latent-row latent-between"><h3>Валидация · {metrics[variant]}</h3>
      <span className="gen13-tag">Лучшая эпоха {report.best_epoch} · {fmt(report.validation)}</span></div>
    <svg className="im-curve" viewBox="0 0 520 126" aria-label="Ошибка на валидации по эпохам">
      {[12,62,112].map(y=><path key={y} d={`M20 ${y}H500`} stroke="#dce2f0"/>)}
      <polyline points={rows.map(r=>`${x(r.epoch)},${y(r.validation)}`).join(' ')} fill="none" stroke="#0ca88f" strokeWidth="3"/>
      <circle cx={x(current.epoch)} cy={y(current.validation)} r="5" fill="#6742ed"/>
    </svg>
    <label>Эпоха {current.epoch} / {rows.length} · валидация {fmt(current.validation)} · {current.discriminator!=null ?
      `G ${fmt(current.loss)} · D ${fmt(current.discriminator)}`:`обучение ${fmt(current.loss)}`}
      <input type="range" min="1" max={rows.length} disabled={rows.length===1} value={current.epoch} onChange={e=>select(+e.target.value-1)}/>
    </label>
    <small>{report.device} · {fmt(report.params)} обучаемых параметров {report.allocated!=null && `· пик PyTorch ${report.allocated} ГиБ`}</small>
    {variant.endsWith('gan') && <small>FD сравнивает распределения средних яркостей по 4×4 областям на канал.
      На маленьких наборах оценка нестабильна. Это не Inception FID.</small>}
    {report.test && <strong>Финальный тест: {fmt(report.test.score)}</strong>}
  </div>
}

function Synthesis({text, run, adapters, locked, working, initialAdapter, onModelChange}: {
  text:boolean;run?:Run;adapters:Run[];locked:boolean;working:(value:boolean)=>void;
  initialAdapter?:string;onModelChange?:(model:string)=>void
}) {
  const [model,pick]=useState(()=>initialAdapter ?? sessionStorage.getItem('mlstudio:next-adapter') ?? 'sd15')
  useEffect(()=>{sessionStorage.removeItem('mlstudio:next-adapter')},[])
  useEffect(()=>{if(initialAdapter)pick(initialAdapter)},[initialAdapter])
  const [seed,setSeed]=useState(42), [count,setCount]=useState(text?1:6)
  const [prompt,describe]=useState('A small wooden cabin beside a mountain lake, morning mist, watercolor, soft sunlight')
  const [negative,avoid]=useState('blur, text, watermark')
  const [size,resize]=useState(512), [steps,change]=useState(25), [guidance,guide]=useState(7.5)
  const [strength,adjust]=useState(1), [label,choose]=useState(-1), [solver,solve]=useState('ddim')
  const [busy,setBusy]=useState(false), [error,fail]=useState('')
  const [result,show]=useState<Output>()
  const adapted=adapters.find(a=>a.id===model)
  const classes=run?.result?.classes ?? []
  const variant=run?.config.variant
  async function generate() {
    working(true);setBusy(true);fail('')
    const start=performance.now()
    try {
      const output=await api<Output>('images/generate',{model:text?model:run?.id,seed,count,prompt,negative,steps,size,
        guidance,strength,label:label<0?null:label,solver})
      show({...output,seconds:Math.round((performance.now()-start)/10)/100,title:`Seed ${seed} · ${text ? `${adapted?.result?.title ?? 'SD 1.5'} · ${prompt}` :
        variant==='cgan'?classes[label]??'По очереди':variant==='ddpm'?solver.toUpperCase():names[variant!]}`})
    } catch(e) {fail((e as Error).message)}
    finally {working(false);setBusy(false)}
  }
  return <section className="panel gen13-card im-synthesis">
    <div className="latent-row latent-between"><h2>{text?'Stable Diffusion 1.5':'Генерация · лучшие веса'}</h2>
      {text && <a href="#lab/l13/images">Обучить свой адаптер LoRA →</a>}</div>
    <fieldset disabled={busy} className="gen13-stack">
      {text && <>
        <p>Опишите предмет, окружение, освещение и стиль. Эта модель лучше понимает английский. Генерация работает локально.</p>
        <label>Модель<select value={model} onChange={e=>{
          const value=e.target.value
          pick(value)
          onModelChange?.(value)
        }}>
          <option value="sd15">Stable Diffusion 1.5 · базовая</option>
          {adapters.map(a=><option key={a.id} value={a.id}>LoRA · {a.result?.title} · {new Date(a.created).toLocaleString('ru-RU')}</option>)}
        </select></label>
        {adapted && <div className="gen13-note">Описание при обучении: {adapted.config.caption} · классы: {adapted.result?.classes.join(', ')}</div>}
        <label>Что нарисовать<textarea value={prompt} maxLength={500} rows={3} onChange={e=>describe(e.target.value)}/></label>
        <label>Что исключить<input value={negative} maxLength={500} onChange={e=>avoid(e.target.value)}/></label>
      </>}
      <div className="latent-fields im-fields">
        {variant==='cgan' && <label>Класс<select value={label} onChange={e=>choose(+e.target.value)}>
          <option value="-1">По очереди</option>{classes.map((c,i)=><option key={i} value={i}>{c}</option>)}</select></label>}
        {variant==='ddpm' && <label>Метод<select value={solver} onChange={e=>solve(e.target.value)}>
          <option value="ddim">DDIM · 20</option><option value="ddpm">DDPM · {run?.config.steps}</option></select></label>}
        <label>Вариантов<select value={count} onChange={e=>setCount(+e.target.value)}>
          {(text?[1,2,4]:[1,3,6,9,12]).map(n=><option key={n}>{n}</option>)}</select></label>
        <label>Seed<input type="number" value={seed} min={0} max={1e6} onChange={e=>setSeed(clampSeed(+e.target.value))}/></label>
        {text && <>
          <label>Размер<select value={size} onChange={e=>resize(+e.target.value)}>
            {[256,384,512].map(v=><option key={v} value={v}>{v}×{v}</option>)}</select></label>
          <label>Шагов · {steps}<input type="range" min={5} max={60} value={steps} onChange={e=>change(+e.target.value)}/></label>
          <label>Вес текста · {fmt(guidance)}<input type="range" min={1} max={18} step={.5} value={guidance} onChange={e=>guide(+e.target.value)}/></label>
          {adapted && <label>Вес LoRA · {fmt(strength)}<input type="range" min={0} max={1.5} step={.05} value={strength} onChange={e=>adjust(+e.target.value)}/></label>}
        </>}
      </div>
      <div className="latent-row">
        <button className="primary" disabled={locked || (text && !prompt.trim())} onClick={generate}><Sparkles/>{busy?'Генерируем…':'Сгенерировать'}</button>
        <button className="secondary" onClick={()=>setSeed(Math.floor(Math.random()*1e6))}><Dices/> Другой шум</button>
        <small>Сохраните нужные PNG до ухода со страницы.</small>
      </div>
    </fieldset>
    {busy && <p role="status">Загружаем веса и создаём изображения. После завершения видеопамять освободится.</p>}
    {error && <div className="latent-alert" role="alert">{error}</div>}
    {result && <>
      <strong>{result.title}</strong>
      <small>{result.device} · {fmt(result.seconds)} с, включая загрузку модели {result.allocated!=null && `· пик памяти тензоров PyTorch ${fmt(result.allocated)} ГиБ`}</small>
      <Pictures urls={result.images} title={`MLStudio-${Date.now()}`} large={text}/>
    </>}
  </section>
}

export default function ImageLab({text}: {text:boolean; route?: string}) {
  const [state,load]=useState<State>()
  const [id,select]=useState(''), [dataset,pick]=useState('')
  const [cfg,set]=useState<typeof defaults & {variant:Variant}>({...defaults,variant:'dcgan'})
  const [error,fail]=useState(''), [pending,working]=useState(false), [confirm,ask]=useState(false)
  const [revision,refresh]=useState(0)
  const runNav=useRunLocation()
  const journalHref=runJournalHref(text?RUN_TOOLS.l13prompt:RUN_TOOLS.l13images)
  const sets=state?.datasets??[], runs=state?.runs??[]
  const explicitRun=runNav.hasRunParam
  const requestedRun=explicitRun?resolveRequestedRun(runs,runNav.requestedId):undefined
  const ds=(requestedRun?sets.find(d=>d.id===requestedRun.config.dataset):undefined)
    ?? sets.find(d=>d.id===dataset)
    ?? (explicitRun?undefined:sets[0])
  const promptAdapters=runs.filter(r=>r.config.variant==='lora'&&r.checkpoint&&r.result)
  const requestedAdapter=explicitRun&&text?resolveRequestedRun(promptAdapters,runNav.requestedId):undefined
  const run=explicitRun
    ?(requestedRun??null)
    :(runs.find(r=>r.id===id)??runs.find(r=>r.config.dataset===ds?.id))
  const missingRun=!text&&explicitRun&&Boolean(state)&&!requestedRun
  const missingAdapter=text&&explicitRun&&Boolean(state)&&!requestedAdapter
  const loadFailed=!state&&Boolean(error)
  const current=runs.find(active)
  const result=run?.result
  const locked=!!current||!!state?.busy||!state?.ready||pending
  const lora=cfg.variant==='lora'
  useEffect(()=>{
    if (pending) return
    let closed=false,timer:number,seq=0
    async function update() {
      clearTimeout(timer)
      const version=++seq
      try {
        const next=await api<State>('images')
        if(closed||version!==seq)return
        load(next)
        if(next.busy||next.runs.some(active))timer=window.setTimeout(update,1500)
      } catch(e) {if(!closed)fail((e as Error).message)}
    }
    update();window.addEventListener('focus',update)
    return ()=>{closed=true;clearTimeout(timer);window.removeEventListener('focus',update)}
  },[pending,revision])
  function change(data:Partial<typeof cfg>) {set(prev=>({...prev,...data}));ask(false);fail('')}
  function choose(key:string) {
    pick(key);select('');ask(false);fail('')
    const nextRun=state?.runs.find(r=>r.config.dataset===key)
    if(nextRun) runNav.selectRun(nextRun.id)
    else runNav.clearRun()
  }
  function view(r:Run) {pick(r.config.dataset);select(r.id);change(r.config);runNav.selectRun(r.id)}
  function variant(v:Variant) {
    change({variant:v,size:v==='lora'?512:32,channels:3,device:v==='lora'?'cuda':'auto',
      rate:v==='lora'?.0001:v==='vae'?.001:.0002,epochs:v==='lora'?1:5})
  }
  async function action(mode:string) {
    if(mode==='train'&&!ds){fail('Набор данных изображений не найден. Загрузите набор заново.');return}
    working(true);fail('');ask(false)
    try {
      const r=await api<Run>(mode==='train'?'images/train':`neural/${run!.id}/${mode}`,mode==='train'?{...cfg,dataset:ds!.id}:{})
      load(prev=>prev&&({...prev,runs:[r,...prev.runs.filter(v=>v.id!==r.id)]}))
      view(r)
    } catch(e) {fail((e as Error).message)}
    finally {working(false)}
  }
  function field(key:'size'|'channels'|'steps'|'epochs'|'batch'|'rate'|'beta'|'rank', title:string, values:number[]) {
    return <label>{title}<select value={cfg[key]} onChange={e=>change({[key]:+e.target.value})}>
      {[...new Set([...values,cfg[key]])].map(v=><option value={v} key={v}>
        {key==='channels'?(v===1?'Серый':'RGB'):key==='size'?`${v}×${v}`:fmt(v)}</option>)}
    </select></label>
  }
  return <div className="im-lab gen13-stack">
    {(error||state?.reason) && <div className="latent-alert" role="alert">{error||state?.reason}</div>}
    {state?.busy && <a className="latent-alert" href={state.busy.href}>Выполняется {state.busy.title} →</a>}
    {current && (text||current.id!==run?.id) && <a className="latent-alert" href={runHref('lab/l13/images', current.id)} onClick={()=>view(current)}>
      Выполняется {names[current.config.variant]} · открыть запуск →</a>}
    {state && !state.sd && (text||lora) && <div className="latent-alert">{setup}</div>}
    {text ? (missingAdapter ? <RunNotFound
        runId={runNav.requestedId}
        journalHref={journalHref}
        labHref={runNav.labHref}
      /> : loadFailed ? <RunNotFound
        kind="error"
        runId={runNav.requestedId}
        error={error}
        journalHref={journalHref}
        labHref={runNav.labHref}
      /> : state ? <Synthesis text locked={locked||!state.sd} working={working}
        adapters={promptAdapters}
        initialAdapter={explicitRun?requestedAdapter?.id:undefined}
        onModelChange={model=>{if(model==='sd15')runNav.clearRun();else runNav.selectRun(model)}}/> : null) : missingRun ? <RunNotFound
        runId={runNav.requestedId}
        journalHref={journalHref}
        labHref={runNav.labHref}
      /> : loadFailed ? <RunNotFound
        kind="error"
        runId={runNav.requestedId}
        error={error}
        journalHref={journalHref}
        labHref={runNav.labHref}
      /> : <>
      <UploadSet onLoad={added=>{choose(added.id);refresh(v=>v+1)}}/>
      {!ds&&run&&<div className="latent-alert">Исходный набор изображений недоступен, но сохранённый запуск можно просмотреть.</div>}
      {(ds||run)&&<>
        {ds&&<section className="panel gen13-card">
          <div className="latent-row latent-between">
            <h2>Данные · {ds.rows} изображений</h2>
            <select className="im-select" aria-label="Набор изображений" value={ds.id} disabled={pending} onChange={e=>choose(e.target.value)}>
              {sets.map(s=><option key={s.id} value={s.id}>{s.title} · {s.rows}</option>)}</select>
          </div>
          <div className="im-classes">{ds.classes.map((name,i)=><figure key={i}>
            <img src={`/api/images/preview/${ds.id}/${i}`} alt={name} loading="lazy"/>
            <figcaption>{name} · {ds.counts[i]}</figcaption></figure>)}</div>
          <small>Обучение: {ds.splits.train} · Валидация: {ds.splits.validation} · Тест: {ds.splits.test}
            {' '}· Дубликатов исключено: {ds.duplicates}. Изображения обрезаются до квадрата по центру.</small>
        </section>}
        <div className="latent-columns">
          {ds?<section className="panel latent-settings">
            <h2><SlidersHorizontal size={18}/> Новое обучение</h2>
            <fieldset className="gen13-stack" disabled={pending}>
              <label>Модель<select value={cfg.variant} onChange={e=>variant(e.target.value as Variant)}>
                {(Object.keys(names) as Variant[]).map(v=><option value={v} key={v}>{names[v]}</option>)}</select></label>
              <p>{descriptions[cfg.variant]}</p>
              <div className="latent-fields">
                {field('size','Размер',lora?[256,512]:[32,64])}
                {lora?field('rank','Ранг LoRA',[4,8,16]):field('channels','Цвет',[3,1])}
                {field('epochs','Эпох',[1,2,5,10,20,50,100])}
                {field('rate','Шаг Adam',lora?[.00001,.00005,.0001,.0002]:[.0001,.0002,.0005,.001,.002])}
                {!lora && field('batch','Пакет',[8,16,32,64])}
                {cfg.variant==='ddpm'&&field('steps','Шагов T',[50,100,200])}
                {cfg.variant==='vae'&&field('beta','Вес KL · β',[.0001,.0005,.001,.005,.01])}
                <label>Seed<input type="number" value={cfg.seed} min={0} max={1e6} onChange={e=>change({seed:clampSeed(+e.target.value)})}/></label>
                {!lora && <label>Устройство<select value={cfg.device} onChange={e=>change({device:e.target.value})}>
                  <option value="auto">Авто</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>}
              </div>
              {lora&&<><label>Описание для обучения<textarea value={cfg.caption} maxLength={240} onChange={e=>change({caption:e.target.value})}/></label>
                <small>{'{class}'} заменяется именем подпапки. Используйте те же ключевые слова при генерации. Шагов за эпоху: {ds.splits.train}.</small></>}
              <label className="im-check"><input type="checkbox" checked={cfg.flip} onChange={e=>change({flip:e.target.checked})}/>Отражать по горизонтали · 50%</label>
              {cfg.variant.endsWith('gan') && <label className="im-check"><input type="checkbox" checked={cfg.spectral}
                onChange={e=>change({spectral:e.target.checked})}/>Спектральная нормализация</label>}
              <button className="primary" onClick={()=>action('train')} disabled={locked||!ds||(lora&&!state?.sd)}><Play/> Обучить {names[cfg.variant]}</button>
            </fieldset>
          </section>:<section className="panel latent-settings">
            <h2><SlidersHorizontal size={18}/> Новое обучение</h2>
            <p className="latent-alert">Исходный набор изображений не найден. Загрузите набор заново или вернитесь к сохранённому запуску.</p>
          </section>}
          <section className="panel latent-results">
            <div className="latent-row latent-between"><h2><History size={17}/> История набора</h2>
              {run && active(run) && <button className="secondary" disabled={pending} onClick={()=>action('cancel')}><Square/> Остановить</button>}
            </div>
            {run ? <>
              <select aria-label="Запуск модели" value={run.id} disabled={pending}
                onChange={e=>view(runs.find(r=>r.id===e.target.value)!)}>
                {runs.filter(r=>!ds||r.config.dataset===ds.id).map(r=><option key={r.id} value={r.id}>
                  {names[r.config.variant]} · {new Date(r.created).toLocaleString('ru-RU')} · {statuses[r.status]}</option>)}
              </select>
              <strong>{names[run.config.variant]} · {statuses[run.status]} · эпох: {result?.history.length??0}</strong>
              <small>{run.config.size}×{run.config.size} · {run.config.channels===3?'RGB':'Серый'} · seed {run.config.seed} · шаг {fmt(run.config.rate)}</small>
              {run.error && <div className="latent-alert">{run.error}</div>}
              {result && <>
                {!!result.preview.length && <Pictures urls={result.preview} title={`preview-${run.id}`}/>}
                <TrainingHistory key={run.id} report={result} variant={run.config.variant}/>
                {!active(run)&&!result.test&&<div className="latent-row">
                  <button className="secondary" disabled={locked} onClick={()=>action('resume')}>Продолжить · +{run.config.epochs} эпох</button>
                  <button className="secondary" disabled={locked} onClick={()=>ask(!confirm)}>Финальный тест</button>
                </div>}
                {confirm&&<div className="latent-alert"><p>После теста продолжить обучение и повторить тест нельзя.</p>
                  <div className="latent-row"><button className="primary" disabled={locked} onClick={()=>action('test')}>Выполнить тест</button>
                    <button className="secondary" onClick={()=>ask(false)}>Отмена</button></div></div>}
                {run.config.variant==='lora'&&<div className="latent-row">
                  <a className="primary" href={runHref('lab/l13/prompt',run.id)} onClick={()=>sessionStorage.setItem('mlstudio:next-adapter',run.id)}>Применить LoRA</a>
                  <a className="secondary" href={`/api/images/adapter/${run.id}`} download><Download/> Адаптер</a></div>}
              </>}
            </> : <p>Выберите модель и запустите обучение. После первой эпохи здесь появятся сохранённые веса и оценка на валидации.</p>}
          </section>
        </div>
        {run?.checkpoint && result && run.config.variant!=='lora' &&
          <Synthesis key={`${run.id}-${result.best_epoch}`} text={false} run={run} adapters={[]} locked={locked} working={working}/>}
      </>}
    </>}
  </div>
}
