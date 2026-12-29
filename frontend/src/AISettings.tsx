import { useEffect, useId, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  Check, ChevronDown, CircleCheck, KeyRound, Plus, RotateCcw, Settings2,
  Sparkles, Trash2, X,
} from 'lucide-react'
import { AIModelParameters, modelIssue } from './AIModelParameters'
import {
  DEFAULT_PERSONALIZATION,
  DETAIL_OPTIONS,
  HINT_OPTIONS,
  LANGUAGE_OPTIONS,
  ML_LEVEL_OPTIONS,
  PYTHON_LEVEL_OPTIONS,
  type Personalization,
} from './aiContext'
import { getArchiveState, setArchiveEnabled } from './aiArchive'
import './aiSettings.css'

const providers = {
  ollama: ['Ollama', 'http://127.0.0.1:11434/v1'],
  'llama-cpp': ['llama.cpp', 'http://127.0.0.1:8080/v1'],
  'lm-studio': ['LM Studio', 'http://127.0.0.1:1234/v1'],
  polza: ['Polza AI', 'https://polza.ai/api/v1'],
} as const
type Provider = keyof typeof providers
type LlamaLaunch = {executable:string;model_file:string;gpu_layers:number;context:number}
type LlamaStatus = 'stopped'|'starting'|'running'|'failed'|'external'|'managed-elsewhere'
const llamaLabels:Record<LlamaStatus,string> = {
  stopped:'Сервер остановлен', starting:'Сервер загружает модель…', running:'Сервер запущен',
  failed:'Сервер завершился. Подробности: storage/llama-server.log',
  external:'Порт занят внешним процессом. ML Studio его не останавливает.',
  'managed-elsewhere':'ML Studio запустила сервер из другого профиля.',
}
const launchDefaults:LlamaLaunch = {executable:'',model_file:'',gpu_layers:20,context:2048}
type Profile = {id:string;name:string;provider:Provider;url:string;model:string;temperature:number;max_tokens:number;context_tokens:number;llama_launch?:LlamaLaunch|null}
type Config = {enabled:boolean;active_id:string;profiles:Profile[];personalization:Personalization}

function normalizeConfig(data: Config): Config {
  return { ...data, personalization: { ...DEFAULT_PERSONALIZATION, ...(data.personalization ?? {}) } }
}
const samePersonalization = (value?: Personalization) =>
  JSON.stringify({ ...DEFAULT_PERSONALIZATION, ...(value ?? {}) }) === JSON.stringify(DEFAULT_PERSONALIZATION)
type Credential = {configured:boolean;available:boolean}
type LoadedModel = {id:string;name:string}
type Usage = {
  cpu:number
  ram:{percent:number;used:number;total:number}
  gpus:{name:string;percent:number|null;used_mib:number|null;total_mib:number|null}[]
}

async function request<T>(path:string, method='GET', body?:unknown):Promise<T> {
  const response = await fetch(`/api/assistant/${path}`, {
    method, cache:'no-store',
    headers:method==='GET'?undefined:{'Content-Type':'application/json','X-MLStudio':'ai-settings'},
    body: body===undefined?undefined:JSON.stringify(body),
  })
  const data = await response.json()
  if(!response.ok) {
    const detail=typeof data.detail==='string'?data.detail:data.detail?.[0]?.msg
    throw Error(detail||'Не удалось выполнить действие.')
  }
  return data
}

const gib = new Intl.NumberFormat('ru-RU',{maximumFractionDigits:1})
const percent = (value:number|null|undefined)=>value==null?'—':`${Math.round(value)}%`
const memory = (used:number,total:number,units:number)=>`${gib.format(used/units)} / ${gib.format(total/units)} ГиБ`

function ResourceUsage() {
  const [usage,setUsage]=useState<Usage>()
  const [failed,setFailed]=useState(false)
  useEffect(()=>{
    const controller=new AbortController()
    let timer:number
    async function refresh() {
      try {
        const response=await fetch('/api/assistant/usage',{cache:'no-store',signal:controller.signal})
        if(!response.ok)throw Error()
        const data:Usage=await response.json()
        if(!controller.signal.aborted){setUsage(data);setFailed(false)}
      } catch {
        if(!controller.signal.aborted){setUsage(undefined);setFailed(true)}
      } finally {
        if(!controller.signal.aborted)timer=window.setTimeout(refresh,3000)
      }
    }
    void refresh()
    return ()=>{controller.abort();window.clearTimeout(timer)}
  },[])
  return <div className="ai-resources" role="group" aria-label="Загрузка компьютера"
    title={failed?'Не удалось получить показатели ML Studio':'Загрузка компьютера, на котором запущена ML Studio'}>
    <div><b>CPU</b> <span>{percent(usage?.cpu)}</span></div>
    <div title={percent(usage?.ram.percent)}><b>ОЗУ</b> {usage?memory(usage.ram.used,usage.ram.total,1024**3):'—'}
    </div>
    {usage?.gpus.length?usage.gpus.map((gpu,i)=><div key={i} title={gpu.name}>
      <b>{usage.gpus.length>1?`GPU ${i+1}`:'GPU'}</b> <span>{percent(gpu.percent)}</span>
      {gpu.used_mib!=null&&gpu.total_mib!=null&&<> · <b>VRAM</b> {memory(gpu.used_mib,gpu.total_mib,1024)}</>}
    </div>):<div title="Данные GPU доступны при наличии nvidia-smi"><b>GPU</b> <span>—</span>
    </div>}
  </div>
}

const tabs = ['Подключение','Персонализация','Параметры модели','Архив'] as const
type Tab = typeof tabs[number]

type ArchiveSetting = {enabled:boolean;saved:boolean}
type ArchiveStatus = 'loading'|'ready'|'error'

function ArchivePanel({archive,status,error,busy,onToggle,onRetry}:{
  archive?:ArchiveSetting
  status:ArchiveStatus
  error?:string
  busy:boolean
  onToggle:(enabled:boolean)=>void
  onRetry:()=>void
}) {
  return <div className="ai-archive">
    <label className="ai-switch ai-archive-switch">
      <input type="checkbox" role="switch" aria-label="Сохранять диалоги на этом компьютере"
        checked={archive?.enabled??false} disabled={busy||status!=='ready'}
        onChange={event=>onToggle(event.target.checked)}/>
      <span>Сохранять диалоги на этом компьютере</span>
    </label>
    {status==='ready'&&archive?<>
      <p className="ai-archive-state" role="status">
        {archive.enabled===archive.saved
          ?(archive.enabled?'Сохранение включено.':'Сохранение выключено.')
          :(archive.enabled
            ?'Сохранение включится после нажатия «Сохранить».'
            :'Сохранение выключится после нажатия «Сохранить»; уже сохранённые диалоги останутся.')}
      </p>
      <ul className="ai-archive-notes">
        <li>В архив попадают только завершённые пары «вопрос — ответ» вместе с приложенными материалами: выделением, фрагментами и определениями справочника. Незаконченные, остановленные и ошибочные ответы не сохраняются.</li>
        <li>Выключение останавливает новую запись, но не удаляет уже сохранённые диалоги: они остаются на этом компьютере до явной очистки в истории.</li>
        <li>После повторного включения задним числом ничего не добавится: сохраняться будут только новые завершённые пары.</li>
        <li>Архив хранится локально в ML Studio и не отправляется провайдеру модели.</li>
      </ul>
    </>:status==='error'?<div className="ai-archive-unavailable" role="alert">
      <strong>Архив недоступен</strong>
      <p>{error||'Не удалось получить состояние архива.'}</p>
      <p>Переключатель заблокирован, чтобы не менять архив вслепую. Остальные настройки можно менять и сохранять как обычно.</p>
      <button type="button" className="secondary" disabled={busy} onClick={onRetry}>Проверить снова</button>
    </div>:<p className="ai-archive-state" role="status">Проверяем состояние архива…</p>}
  </div>
}

function Preferences({value,update}:{value:Personalization;update:(patch:Partial<Personalization>)=>void}) {
  function group<K extends keyof Personalization>(
    field:K, title:string, options:readonly (readonly [Personalization[K],string])[],
  ) {
    return <div className="ai-preference" role="radiogroup" aria-label={title}>
      <span>{title}</span>
      <div className="ai-segments">
        {options.map(([id,label])=><label key={id}>
          <input type="radio" name={field} value={id} checked={value[field]===id}
            onChange={()=>update({[field]:id})}/>
          <span>{label}</span>
        </label>)}
      </div>
    </div>
  }
  return <div className="ai-preferences">
    {group('python_level','Уровень Python',PYTHON_LEVEL_OPTIONS)}
    {group('ml_level','Уровень ML',ML_LEVEL_OPTIONS)}
    {group('detail','Подробность',DETAIL_OPTIONS)}
    {group('language','Язык ответа',LANGUAGE_OPTIONS)}
    <div className="ai-pref-divider">Использовать в объяснениях</div>
    {group('analogies','Аналогии',HINT_OPTIONS)}
    {group('math','Математику',HINT_OPTIONS)}
    {group('examples','Примеры',HINT_OPTIONS)}
    <button className="ai-text-action" disabled={samePersonalization(value)}
      onClick={()=>update(DEFAULT_PERSONALIZATION)}><RotateCcw size={15}/>Восстановить по умолчанию</button>
  </div>
}

function SettingsForm({close}:{close:()=>void}) {
  const id=useId()
  const [tab,setTab]=useState<Tab>('Подключение')
  const [editing,setEditing]=useState(false)
  const [editingKey,setEditingKey]=useState(false)
  const [catalog,setCatalog]=useState(false)
  const catalogButton=useRef<HTMLButtonElement>(null)
  const [config,change]=useState<Config>()
  const [saved,remember]=useState<Config>()
  const [archive,setArchive]=useState<ArchiveSetting>()
  const [archiveStatus,setArchiveStatus]=useState<ArchiveStatus>('loading')
  const [archiveError,setArchiveError]=useState<string>()
  const [credential,setCredential]=useState<Credential>()
  const [key,setKey]=useState('')
  const [models,setModels]=useState<string[]>([])
  const [loaded,setLoaded]=useState<LoadedModel[]>()
  const [llamaStatus,setLlamaStatus]=useState<LlamaStatus>()
  const [filter,setFilter]=useState('')
  const [busy,work]=useState(false)
  const [notice,show]=useState<{text:string;error?:boolean}>()

  useEffect(()=>{
    let current=true
    request<Config>('settings').then(data=>{if(current){const normalized=normalizeConfig(data);change(normalized);remember(normalized)}})
      .catch(error=>{if(current)show({text:error.message,error:true})})
    return ()=>{current=false}
  },[])
  useEffect(()=>{
    let current=true
    getArchiveState().then(state=>{
      if(!current)return
      setArchive({enabled:state.enabled,saved:state.enabled})
      setArchiveStatus('ready')
      setArchiveError(undefined)
    }).catch(error=>{
      if(!current)return
      setArchive(undefined)
      setArchiveStatus('error')
      setArchiveError((error as Error).message||'Не удалось получить состояние архива.')
    })
    return ()=>{current=false}
  },[])
  async function retryArchive() {
    setArchiveStatus('loading');setArchiveError(undefined);show(undefined)
    try {
      const state=await getArchiveState()
      setArchive({enabled:state.enabled,saved:state.enabled})
      setArchiveStatus('ready')
    } catch(error) {
      setArchive(undefined)
      setArchiveStatus('error')
      setArchiveError((error as Error).message||'Не удалось получить состояние архива.')
    }
  }
  function toggleArchive(enabled:boolean) {
    setArchive(prev=>prev?{...prev,enabled}:prev)
    show(undefined)
  }
  async function saveArchiveSetting():Promise<string|undefined> {
    if(!archive||archive.enabled===archive.saved)return undefined
    try {
      const state=await setArchiveEnabled(archive.enabled)
      setArchive({enabled:state.enabled,saved:state.enabled})
      setArchiveError(undefined)
      return undefined
    } catch(error) {
      const message=(error as Error).message||'Не удалось изменить настройку архива.'
      setArchive(prev=>prev?{...prev,enabled:prev.saved}:prev)
      return message
    }
  }
  const profile=config?.profiles.find(item=>item.id===config.active_id)
  const provider=profile?.provider
  useEffect(()=>{
    if(!profile||provider!=='llama-cpp'||llamaStatus!=='starting')return
    let current=true
    let timer:number
    const refresh=async()=>{
      try {
        const data=await request<{status:LlamaStatus}>('llama/status','POST',profile)
        if(!current)return
        setLlamaStatus(data.status)
        if(data.status==='starting')timer=window.setTimeout(refresh,1500)
      } catch(error) {
        if(current){setLlamaStatus(undefined);show({text:(error as Error).message,error:true})}
      }
    }
    timer=window.setTimeout(refresh,1000)
    return ()=>{current=false;window.clearTimeout(timer)}
  },[profile,provider,llamaStatus])
  useEffect(()=>{
    if(provider!=='polza')return
    let current=true
    request<Credential>('credential').then(data=>{if(current)setCredential(data)})
      .catch(()=>{if(current)setCredential({configured:false,available:false})})
    return ()=>{current=false}
  },[provider])

  function revise(values:Partial<Profile>, reset=false) {
    change(prev=>prev&&({...prev,profiles:prev.profiles.map(item=>item.id===profile?.id?{...item,...values}:item)}))
    show(undefined)
    if(reset)resetConnection()
  }
  function revisePersonalization(values:Partial<Personalization>) {
    if(!config)return
    show(undefined)
    change({...config,personalization:{...DEFAULT_PERSONALIZATION,...config.personalization,...values}})
  }
  function resetConnection() {
    setCatalog(false);setEditingKey(false)
    setModels([]);setLoaded(undefined);setLlamaStatus(undefined);setFilter('');setKey('');show(undefined)
  }
  function select(id:string) {
    change(prev=>prev&&({...prev,active_id:id}))
    setEditing(false)
    resetConnection()
  }
  function add() {
    if(!config||!profile)return
    const id=crypto.randomUUID()
    change({...config,active_id:id,profiles:[...config.profiles,{...profile,id,name:`${profile.name.slice(0,72)} (копия)`}]})
    setEditing(true)
    resetConnection()
  }
  async function action(callback:()=>Promise<void>) {
    work(true);show(undefined)
    try {await callback()} catch(error){show({text:(error as Error).message,error:true})}
    finally {work(false)}
  }
  if(!config||!profile)return <div className="ai-settings-loading">
    <span role="status">{notice?.text??'Загружаем настройки…'}</span>
    <button className="icon" aria-label="Закрыть настройки" onClick={close}><X size={18}/></button>
  </div>
  const archiveDirty=!!archive&&archive.enabled!==archive.saved
  const settingsDirty=JSON.stringify(config)!==JSON.stringify(saved)
  const dirty=settingsDirty||archiveDirty
  const checkEnabled=config.enabled&&saved?.enabled
  const search=filter.trim().toLowerCase()
  const matching=models.filter(model=>model.toLowerCase().includes(search))
  const launch=profile.llama_launch??launchDefaults
  const profilePersonalization=config.personalization??DEFAULT_PERSONALIZATION
  const ownServer=llamaStatus==='running'||llamaStatus==='starting'
  const invalid=config.profiles.find(item=>modelIssue(item))
  const checkModels=(openCatalog:boolean)=>action(async()=>{
    const data=await request<{models:string[]}>('models','POST',profile)
    setModels(data.models);setFilter('')
    setCatalog(openCatalog&&data.models.length>0)
    show({text:data.models.length?`Сервер доступен. Моделей: ${data.models.length}.`:'Сервер доступен, список моделей пуст.'})
  })
  function setLaunch(values:Partial<LlamaLaunch>) {
    revise({llama_launch:{...launch,...values}})
  }
  function hideCatalog() {
    setCatalog(false)
    catalogButton.current?.focus({preventScroll:true})
  }
  return <div className="ai-settings-form" onKeyDown={event=>{
    if(event.key==='Escape'&&catalog&&tab==='Подключение'&&checkEnabled) {
      event.preventDefault()
      event.stopPropagation()
      hideCatalog()
    }
  }}>
    <div className="ai-heading">
      <Sparkles size={21} aria-hidden="true"/>
      <h2>Настройки ИИ-помощника</h2>
      <label className="ai-switch">
        {config.enabled?'Включён':'Выключен'}
        <input type="checkbox" role="switch" aria-label="Включить ИИ-помощника" checked={config.enabled} disabled={busy}
          onChange={event=>{change({...config,enabled:event.target.checked});show(undefined)}}/>
      </label>
      <button className="icon" aria-label="Закрыть настройки" onClick={close}><X size={19}/></button>
    </div>
    <div className="ai-settings-tabs" role="tablist" aria-label="Разделы настроек" onKeyDown={event=>{
      const index=tabs.indexOf(tab)
      const next={ArrowRight:(index+1)%tabs.length,ArrowLeft:(index+tabs.length-1)%tabs.length,
        Home:0,End:tabs.length-1}[event.key]
      if(next===undefined)return
      event.preventDefault()
      event.currentTarget.querySelectorAll('button')[next].focus()
      setTab(tabs[next])
    }}>
      {tabs.map((name,index)=><button key={name} role="tab" autoFocus={index===0} aria-selected={name===tab}
        id={`${id}-tab-${index}`} aria-controls={`${id}-panel`} tabIndex={name===tab?0:-1}
        onClick={()=>setTab(name)}>{name}</button>)}
    </div>
    <div key={tab} className="ai-settings-content" role="tabpanel" id={`${id}-panel`}
      aria-labelledby={`${id}-tab-${tabs.indexOf(tab)}`}>
    <fieldset disabled={busy} className="ai-fields">
      {tab==='Персонализация'?<Preferences value={profilePersonalization} update={revisePersonalization}/>:
       tab==='Параметры модели'?<AIModelParameters profile={profile} revise={revise}/>:
       tab==='Архив'?<ArchivePanel archive={archive} status={archiveStatus} error={archiveError}
         busy={busy} onToggle={toggleArchive} onRetry={()=>{void retryArchive()}}/>:
      <div className="ai-connection">
      {!checkEnabled&&<p role="status" className="ai-connection-hint">
        {config.enabled
          ?'Нажмите «Сохранить», чтобы выбрать модель из списка и проверить подключение.'
          :'Для выбора модели из списка и проверки подключения включите помощника вверху справа и нажмите «Сохранить».'}
      </p>}
      <div className="ai-profile-block">
      <div className="ai-profile-line">
        <label>Профиль подключения<select value={profile.id} onChange={event=>select(event.target.value)}>
          {config.profiles.map(item=><option key={item.id} value={item.id}>{item.name||'Без названия'}</option>)}
        </select></label>
        <button className="secondary" aria-label="Добавить профиль" title="Создать копию профиля"
          disabled={config.profiles.length>=24} onClick={add}><Plus/></button>
        <button className="secondary" aria-label="Настроить профиль" aria-expanded={editing}
          title="Переименовать или убрать профиль" onClick={()=>setEditing(!editing)}><Settings2/></button>
      </div>
      <small className="ai-profile-note">
        Сохранение настроек не меняет профиль начатого диалога. Чтобы сменить его, нажмите «Новый диалог» и выберите профиль над перепиской.
      </small>
      </div>
      {editing&&<div className="ai-profile-edit">
        <label>Название профиля<input autoFocus value={profile.name} maxLength={80}
          onChange={event=>revise({name:event.target.value})}/></label>
        <button className="secondary" disabled={config.profiles.length<=1||ownServer} onClick={()=>{
          const profiles=config.profiles.filter(item=>item.id!==profile.id)
          change({...config,active_id:profiles[0].id,profiles})
          setEditing(false);resetConnection()
        }}><Trash2/>Убрать профиль</button>
      </div>}
      <label>Провайдер<select value={profile.provider} disabled={ownServer} onChange={event=>{
        const next=event.target.value as Provider
        revise({provider:next,url:providers[next][1],model:next==='polza'?'openai/gpt-4o':''},true)
      }}>
        {Object.entries(providers).map(([id,[label]])=><option key={id} value={id}>{label}{id==='polza'?' · облако':' · локально'}</option>)}
      </select></label>
      <div className="ai-model-entry">
        <label>Модель<input value={profile.model} placeholder="Укажите идентификатор модели"
          maxLength={200} onChange={event=>revise({model:event.target.value})}/></label>
        <button className="icon" ref={catalogButton} aria-label="Модели сервера" title="Выбрать модель из каталога провайдера"
          aria-expanded={catalog&&!!checkEnabled} disabled={!checkEnabled} onClick={()=>{
            if(!models.length)void checkModels(true)
            else {setCatalog(!catalog);setFilter('')}
          }}><ChevronDown size={17}/></button>
      </div>
      {catalog&&checkEnabled&&<div className="ai-model-catalog">
        <input autoFocus type="search" placeholder="Поиск модели" aria-label="Поиск модели"
          value={filter} onChange={event=>setFilter(event.target.value)}/>
        <div>
          {!matching.length&&<small>Нет совпадений</small>}
          {matching.map(model=><button key={model} onClick={()=>{revise({model});hideCatalog()}}>
            {model}{model===profile.model&&<Check size={15}/>}
          </button>)}
        </div>
      </div>}
      {provider==='polza'&&<div className="ai-api-key">
        <div className="ai-row">
          <KeyRound size={16}/>API-ключ
          {credential?.configured&&<span className="ai-key-saved"><CircleCheck size={14}/>Ключ сохранён</span>}
          <button className="ai-text-action" disabled={!credential?.available}
            aria-expanded={editingKey} onClick={()=>{setEditingKey(!editingKey);setKey('')}}>
            {editingKey?'Скрыть':credential?.configured?'Изменить':'Добавить'}
          </button>
        </div>
        {credential?.available===false&&<small>Хранилище Windows недоступно.</small>}
        {editingKey&&<>
          <input type="password" aria-label="Ключ Polza AI" autoFocus autoComplete="new-password"
            value={key} placeholder="Введите API-ключ" onChange={event=>setKey(event.target.value)}/>
          <small>Ключ сохраняется отдельно в Windows для всех профилей Polza AI.</small>
          <div className="ai-row">
            <button className="secondary" disabled={!key.trim()||!credential?.available}
              onClick={()=>action(async()=>{setCredential(await request('credential','PUT',{key}));setKey('');setEditingKey(false);show({text:'Ключ сохранён.'})})}>Сохранить ключ</button>
            {credential?.configured&&<button className="secondary" onClick={()=>action(async()=>{
              setCredential(await request('credential','PUT',{key:null}));setKey('');setEditingKey(false);show({text:'Ключ удалён.'})
            })}>Удалить ключ</button>}
          </div>
        </>}
      </div>}
      <details key={profile.id}>
        <summary>Дополнительные настройки подключения</summary>
        <label>Адрес API<input value={profile.url} readOnly={provider==='polza'||ownServer} maxLength={250}
          onChange={event=>revise({url:event.target.value},true)}/></label>
      </details>
      {(provider==='ollama'||provider==='lm-studio')&&<details key={`loaded-${profile.id}`}>
        <summary>Модели в памяти сервера</summary>
        <div className="ai-row">
          <button className="secondary" onClick={()=>action(async()=>{
            const data=await request<{models:LoadedModel[]}>('loaded','POST',profile)
            setLoaded(data.models)
          })}>Обновить список загруженных</button>
        </div>
        {loaded?.length===0&&<small>На этом сервере нет загруженных моделей.</small>}
        {loaded?.map(model=><div className="ai-loaded-model" key={model.id}>
          <span>{model.name}{model.name!==model.id&&<small>{model.id}</small>}</span>
          <button className="secondary" aria-label={`Выгрузить ${model.id}`} onClick={()=>{
            if(!window.confirm(`Выгрузить «${model.id}» из памяти ${providers[provider][0]}? Файлы останутся на диске.`))return
            void action(async()=>{
              const data=await request<{models:LoadedModel[];loaded:boolean}>('unload','POST',{profile,instance_id:model.id})
              setLoaded(data.models)
              show(data.loaded
                ?{text:'Сервер пока показывает модель в памяти. Дождитесь ответа текущего запроса и обновите список.'}
                :{text:`Модель «${model.id}» больше не загружена.`})
            })
          }}>Выгрузить</button>
        </div>)}
      </details>}
      {provider==='llama-cpp'&&<details key={`llama-${profile.id}`}>
        <summary>Управление сервером llama.cpp</summary>
        <label>Путь к llama-server.exe<input value={launch.executable} maxLength={1024} disabled={ownServer}
          placeholder={'C:\\llama.cpp\\llama-server.exe'} onChange={event=>setLaunch({executable:event.target.value})}/></label>
        <label>Путь к весам GGUF<input value={launch.model_file} maxLength={1024} disabled={ownServer}
          onChange={event=>setLaunch({model_file:event.target.value})}/></label>
        <div className="ai-row">
          <label>Слоёв на GPU<input type="number" value={launch.gpu_layers} min={0} max={999} disabled={ownServer}
            onChange={event=>setLaunch({gpu_layers:+event.target.value})}/></label>
          <label>Контекст сервера<input type="number" value={launch.context} min={512} max={131072} disabled={ownServer}
            onChange={event=>setLaunch({context:+event.target.value})}/></label>
        </div>
        <div className="ai-row">
          <button className="secondary" onClick={()=>action(async()=>{
            setLlamaStatus((await request<{status:LlamaStatus}>('llama/status','POST',profile)).status)
          })}>Проверить состояние</button>
          <button className="secondary" disabled={!checkEnabled||settingsDirty||!launch.executable.trim()||!launch.model_file.trim()||
            ownServer||llamaStatus==='external'||llamaStatus==='managed-elsewhere'} onClick={()=>action(async()=>{
              setLlamaStatus((await request<{status:LlamaStatus}>('llama/start','POST',profile)).status)
            })}>Запустить</button>
          <button className="secondary" disabled={!ownServer} onClick={()=>action(async()=>{
            setLlamaStatus((await request<{status:LlamaStatus}>('llama/stop','POST',profile)).status)
          })}>Остановить</button>
        </div>
        <small>{llamaStatus?llamaLabels[llamaStatus]:'После заполнения путей сохраните настройки. Внешний сервер можно использовать как прежде.'}</small>
      </details>}
      <div className="ai-row ai-connection-tests">
        <button className="secondary" disabled={!checkEnabled} onClick={()=>checkModels(false)}>Проверить подключение</button>
        <button className="secondary" disabled={!checkEnabled||!profile.model.trim()} onClick={()=>action(async()=>{
          if(provider==='polza'&&!window.confirm('Отправить в Polza AI только тестовую фразу «Ответь одним словом: готов.»? Запрос может быть платным.'))return
          const data=await request<{text:string}>('probe','POST',profile)
          show({text:`Ответ модели: ${data.text}`})
        })}>Тестовый ответ</button>
      </div>
      </div>}
    </fieldset>
    </div>
    {provider!=='polza'&&<ResourceUsage/>}
    {invalid&&(tab!=='Параметры модели'||profile!==invalid)?
      <button className="ai-settings-error" disabled={busy} onClick={()=>{if(profile!==invalid)select(invalid.id);setTab('Параметры модели')}}>
        {invalid.name}: {modelIssue(invalid)} Исправить →
      </button>:
      busy?<div className="ai-settings-notice" role="status">Выполняется запрос…</div>:
      notice&&<div className={notice.error?'ai-settings-error':'ai-settings-notice'} role={notice.error?'alert':'status'}>{notice.text}</div>}
    <div className="ai-settings-footer">
      <button className="secondary" onClick={close}>{dirty||key?'Отмена':'Закрыть'}</button>
      <button className="primary" disabled={!dirty||busy||!!invalid} onClick={()=>action(async()=>{
        // Saving only the archive must not overwrite settings that another tab may have changed,
        // reset the assistant dialog, or trigger provider/key requests.
        if(archiveDirty&&!settingsDirty&&!key) {
          const archiveProblem=await saveArchiveSetting()
          show(archiveProblem
            ?{text:`Не удалось сохранить настройки архива: ${archiveProblem}`,error:true}
            :{text:'Настройки архива сохранены.'})
          return
        }
        const data=normalizeConfig(await request<Config>('settings','PUT',config))
        remember(data);change(data)
        // Archive state lives in its own API and must not block saving the other settings.
        const archiveProblem=await saveArchiveSetting()
        window.dispatchEvent(new CustomEvent('mlstudio:ai-settings',{detail:data}))
        show(archiveProblem
          ?{text:`Остальные настройки сохранены, но параметр архива не изменён: ${archiveProblem}`,error:true}
          :{text:'Настройки сохранены.'})
      })}>Сохранить</button>
    </div>
  </div>
}

export function AISettingsButton({compact=false}:{compact?:boolean}) {
  const dialog=useRef<HTMLDialogElement>(null)
  const [open,setOpen]=useState(false)
  return <>
    <button className={compact?'icon':'link'} title="Настройки ИИ-помощника" aria-label="Настройки ИИ-помощника"
      onClick={()=>{setOpen(true);dialog.current?.showModal()}}>
      <Settings2 size={compact?20:16}/> {!compact&&'Настройки ИИ'}
    </button>
    {createPortal(<dialog ref={dialog} className="ai-settings-dialog" aria-label="Настройки ИИ-помощника"
      onClose={()=>setOpen(false)}>
      {open&&<SettingsForm close={()=>dialog.current?.close()}/>}
    </dialog>,document.body)}
  </>
}
