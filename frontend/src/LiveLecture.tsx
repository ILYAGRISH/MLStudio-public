import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Play, RotateCcw, ChevronsRight, Lightbulb, X, Sparkles, Square } from 'lucide-react'
import { api } from './api'
import { inlineCode, type Explanation } from './StaticCode'
import { useAiBridge } from './aiBridge'
import {
  buildChangesDraft,
  buildLineExplanationDraft,
  buildOutputDraft,
  buildSourceDraft,
  functionAt,
  withCodePreset,
  type CodePreset,
  type DraftOutcome,
} from './codeAi'
import { CodeAiCellMenu, CodeAiCursorMenu } from './CodeAiMenus'
import { LiveCodeEditor, type LineHelpEntry, type SelectionMenuAction } from './LiveCodeEditor'
import './liveLecture.css'

type CellMenuAction = 'explain' | 'steps' | 'experiment' | 'changes' | 'custom'
type CursorMenuAction = 'line' | 'group' | 'function'

type Codes = Record<number,string>
type LiveCells = {
  codes:Codes
  notes:Record<number,string>
  explanations:Explanations
  installed?:boolean
  installer?:string
}
type LiveOutput = {text?:string; image?:string; mime?:string; stderr?:boolean}
type Result = {ok:boolean; count:number; outputs:LiveOutput[]; code:string}
type RunError = {id:number|null; message:string; code:string}
type CellsStatus = 'loading'|'ready'|'error'

const IMAGE_MIMES = new Set(['image/png','image/jpeg','image/svg+xml'])
function imageMime(mime?:string) {
  const normalized=typeof mime==='string'?mime.trim().toLowerCase():''
  if(IMAGE_MIMES.has(normalized))return normalized
  if(normalized==='image/jpg')return 'image/jpeg'
  return 'image/png'
}
const KERNEL_REMINDER_MUTED_KEY='mlstudio:kernel-install-reminder-muted'
const kernelReminderShown=new Set<string>()
let kernelReminderMutedFallback=false
function kernelReminderMuted() {
  try {
    if(typeof window!=='undefined'&&window.sessionStorage)return window.sessionStorage.getItem(KERNEL_REMINDER_MUTED_KEY)==='1'
  } catch { /* sessionStorage can be unavailable */ }
  return kernelReminderMutedFallback
}
function setKernelReminderMuted(value:boolean) {
  kernelReminderMutedFallback=value
  try {
    if(typeof window!=='undefined'&&window.sessionStorage){
      if(value)window.sessionStorage.setItem(KERNEL_REMINDER_MUTED_KEY,'1')
      else window.sessionStorage.removeItem(KERNEL_REMINDER_MUTED_KEY)
    }
  } catch { /* sessionStorage can be unavailable */ }
}
function kernelInstallCommand(installer:string) {
  return /^[.\\/]/.test(installer)?installer:`.\\${installer}`
}
function KernelInstallDialog({lecture,installer,open,onClose}:{
  lecture:string; installer:string; open:boolean; onClose:()=>void
}) {
  const ref=useRef<HTMLDialogElement>(null)
  const titleId=useId()
  const leadId=useId()
  const [muted,setMuted]=useState(kernelReminderMuted)
  const command=kernelInstallCommand(installer)
  const closeRef=useRef(onClose)
  closeRef.current=onClose
  useEffect(()=>{
    const dialog=ref.current
    if(!dialog)return
    if(open){
      if(!dialog.open){
        try { dialog.showModal() } catch { closeRef.current(); return }
      }
      dialog.querySelector<HTMLElement>('[data-autofocus]')?.focus({preventScroll:true})
    }else if(dialog.open){
      dialog.close()
    }
  },[open])
  useEffect(()=>()=>{if(ref.current?.open)ref.current.close()},[])
  return createPortal(
    <dialog ref={ref} className="live-install-dialog" aria-labelledby={titleId} aria-describedby={leadId}
      onCancel={event=>{event.preventDefault();onClose()}}
      onClose={()=>{if(open)onClose()}}
      onClick={event=>{if(event.target===event.currentTarget)onClose()}}
    >
      <div className="live-install-dialog-head">
        <div>
          <h2 id={titleId}>Ядро Jupyter для {lecture} не установлено</h2>
          <p id={leadId} className="live-install-dialog-lead">
            Читать лекцию, редактировать код и пользоваться подсказками можно и без ядра.
            Запуск кода требует локального Jupyter.
          </p>
        </div>
        <button type="button" className="icon live-install-dialog-close" aria-label="Закрыть предупреждение о ядре" title="Закрыть" onClick={onClose}>
          <X size={18} aria-hidden="true"/>
        </button>
      </div>
      <div className="live-install-dialog-body">
        <p>Чтобы установить ядро, выполните в PowerShell из папки запущенной копии ML Studio:</p>
        <pre className="live-install-command" aria-label="Команда установки ядра"><code>{command}</code></pre>
        <p>После установки нажмите <kbd>F5</kbd>, чтобы обновить страницу.</p>
        <label className="live-install-mute">
          <input type="checkbox" checked={muted} onChange={event=>{
            const value=event.target.checked
            setMuted(value)
            setKernelReminderMuted(value)
          }}/>
          <span>Не напоминать в этой вкладке</span>
        </label>
      </div>
      <div className="live-install-dialog-actions">
        <button type="button" className="primary" data-autofocus onClick={onClose}>Продолжить без запуска</button>
      </div>
    </dialog>,
    document.body,
  )
}
type EditorCursor = {id:number; start:number; end:number}
type Explanations = Record<number,Explanation[]>
type MarkdownBlock = {
  id: string
  cell: number
  block: number
  language: string
  code: string
  explanations: Explanation[]
}
type MarkdownBlocks = Record<string,MarkdownBlock>

function loadEdits(key:string):Codes {
  try {
    const parsed:unknown=JSON.parse(localStorage.getItem(key)||'{}')
    if(!parsed||typeof parsed!=='object'||Array.isArray(parsed))return {}
    const edits:Codes={}
    for(const [id,value] of Object.entries(parsed))
      if(/^\d+$/.test(id)&&typeof value==='string')edits[Number(id)]=value
    return edits
  } catch { return {} }
}

async function send(index:number, code:string, log?:(text:string)=>void):Promise<Result>
async function send(index:number, code?:undefined):Promise<null>
async function send(index:number, code?:string, log?:(text:string)=>void):Promise<Result|null> {
  const response=await fetch(`/api/live/${index}/run${log?'?stream=true':''}`,{method:'POST',headers:{'Content-Type':'application/json','X-MLStudio':'live'},
    body:JSON.stringify({code})})
  if(!response.ok||!log){
    let data:unknown=null
    try { data=await response.json() } catch { /* Fallback below for non-JSON errors. */ }
    const detail=data&&typeof data==='object'&&'detail' in data&&typeof (data as {detail?:unknown}).detail==='string'
      ? (data as {detail:string}).detail : ''
    if(!response.ok){
      const error=new Error(detail||`Не удалось выполнить ячейку (ответ сервера ${response.status}).`) as Error&{status?:number}
      error.status=response.status
      throw error
    }
    if(code===undefined)return null
    if(data==null) throw Error('Сервер не вернул результат выполнения.')
    return data as Result
  }
  if(!response.body) throw Error('Сервер не открыл поток выполнения.')
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending=''
  try {
    while(true){
      const {done,value}=await reader.read()
      if(done) throw Error('Поток завершился без результата.')
      const lines=(pending+value).split('\n')
      pending=lines.pop()!
      for(const line of lines){
        if(!line.trim())continue
        const event=JSON.parse(line) as {text?:string;error?:string;result?:Result}
        if(event.error)throw Error(event.error)
        if(event.result)return event.result
        if(event.text)log(event.text)
      }
    }
  } finally {
    await reader.cancel()
  }
}

async function interruptKernel(index:number) {
  return fetch(`/api/live/${index}/interrupt`,{method:'POST',headers:{'X-MLStudio':'live'}})
}

function lastErrorLine(outputs:LiveOutput[]) {
  const source=[...outputs].reverse().find(output=>output.stderr&&output.text?.trim())?.text
    ?? [...outputs].reverse().find(output=>output.text?.trim())?.text
    ?? ''
  const lines=source.trim().split(/\r?\n/).map(line=>line.trimEnd()).filter(Boolean)
  return lines.at(-1) ?? ''
}

function Running({message,log,stop,onInterrupt,interrupting,notice,interruptible=true,allowStop=false}:{
  message:string; log:string; stop:()=>void; onInterrupt:()=>void; interrupting:boolean; notice:string;
  interruptible?:boolean; allowStop?:boolean
}) {
  const [started]=useState(Date.now)
  const [elapsed,setElapsed]=useState(0)
  const output=useRef<HTMLPreElement>(null)
  useEffect(()=>{
    const interval=window.setInterval(()=>setElapsed(Math.floor((Date.now()-started)/1000)),1000)
    return ()=>clearInterval(interval)
  },[started])
  useEffect(()=>{
    if(output.current)output.current.scrollTop=output.current.scrollHeight
  },[log])
  return <div className="live-running">
    <div role="status"><span className="live-spinner" aria-hidden="true"/> {message}</div>
    <small>Прошло {Math.floor(elapsed/60)}:{String(elapsed%60).padStart(2,'0')}</small>
    {(interruptible||allowStop)&&<div className="live-running-actions">
      {interruptible&&<button type="button" className="secondary live-interrupt" disabled={interrupting} onClick={onInterrupt}>
        <Square size={13} aria-hidden="true"/> {interrupting?'Прерываем…':'Прервать вычисление'}
      </button>}
      {allowStop&&<button type="button" className="link" onClick={stop}>Остановить после ячейки</button>}
    </div>}
    {notice&&<small className="live-interrupt-note" role="status">{notice}</small>}
    {log&&<pre className="output" aria-label="Журнал вычислений" ref={output}>{log}</pre>}
  </div>
}

export function GitHubExplanationNote({ staticBlock = false }: { staticBlock?: boolean }) {
  return (
    <small className={`course-github-caveat${staticBlock ? ' is-static' : ''}`}>
      Если в пояснении упомянут сохранённый вывод, это пример из учебного комплекта. В файле
      GitHub его нет; ваш результат может отличаться.
    </small>
  )
}

export function useLectureKernel(index:number, chapter:number, github=false) {
  const enabled=index>=0&&index<=14
  const lecture=`L${String(index+1).padStart(2,'0')}`
  const key=`mlstudio:${lecture}:edits`
  const bridge=useAiBridge()
  const aiEnabled=Boolean(bridge?.enabled)
  const [original,load]=useState<Codes>({})
  const [notes,annotate]=useState<Record<number,string>>({})
  const [explanations,explain]=useState<Explanations>({})
  const [markdownBlocks,explainMarkdown]=useState<MarkdownBlocks>({})
  const [installed,setInstalled]=useState(true)
  const [installer,setInstaller]=useState('install-live.bat')
  const [installDialogOpen,setInstallDialogOpen]=useState(false)
  const [installAutoPending,setInstallAutoPending]=useState(false)
  const [dialogBlockTick,setDialogBlockTick]=useState(0)
  const [cellsStatus,setCellsStatus]=useState<CellsStatus>('loading')
  const [batchRun,setBatchRun]=useState(false)
  const [selectedLine,chooseLine]=useState<{id:number;line:number}>()
  const [log,writeLog]=useState('')
  const [editState,setEditState]=useState<{key:string;values:Codes}>(()=>({key,values:loadEdits(key)}))
  const edits=editState.key===key?editState.values:loadEdits(key)
  const editsRef=useRef(edits)
  editsRef.current=edits
  const [results,show]=useState<Record<number,Result>>({})
  const [progress,status]=useState('')
  const [runError,fail]=useState<RunError|null>(null)
  const [target,select]=useState<number>()
  const [activeCursor,setActiveCursor]=useState<EditorCursor|null>(null)
  const [storageWarning,setStorageWarning]=useState<number|null>(null)
  const [interrupting,setInterrupting]=useState(false)
  const [interruptNotice,setInterruptNotice]=useState('')
  const [busyElsewhere,setBusyElsewhere]=useState(false)
  const stop=useRef(false)
  const session=useRef(0)
  useEffect(()=>{
    const current=++session.current
    let active=true
    stop.current=true
    setEditState(prev=>prev.key===key?prev:{key,values:loadEdits(key)})
    load({}); annotate({}); explain({}); explainMarkdown({})
    setInstalled(true); setInstaller('install-live.bat'); setCellsStatus('loading'); setBatchRun(false)
    setInstallDialogOpen(false); setInstallAutoPending(false)
    chooseLine(undefined); writeLog(''); show({}); status(''); fail(null); select(undefined); setActiveCursor(null); setStorageWarning(null)
    setInterrupting(false); setInterruptNotice(''); setBusyElsewhere(false)
    if(enabled){
      api<LiveCells>(`live/${index}/cells`)
        .then(data=>{
          if(!active||session.current!==current)return
          const missing=data.installed===false
          load(data.codes??{}); annotate(data.notes??{}); explain(data.explanations??{})
          setInstalled(!missing)
          setInstaller(data.installer||'install-live.bat')
          setCellsStatus('ready')
          if(missing&&!kernelReminderMuted()&&!kernelReminderShown.has(lecture))setInstallAutoPending(true)
        })
        .catch(e=>{if(active&&session.current===current){setCellsStatus('error');fail({id:null,message:(e as Error).message,code:''})}})
      if(index===0||index>=3) api<{blocks:MarkdownBlocks}>(`course/${index}/markdown-explanations`)
        .then(({blocks})=>{if(active&&session.current===current)explainMarkdown(blocks??{})})
        .catch(e=>{if(active&&session.current===current&&index>=3)fail({id:null,message:(e as Error).message,code:''})})
    }
    return ()=>{active=false;stop.current=true;session.current++}
  },[enabled,index,chapter])
  useEffect(()=>{
    if(!installAutoPending||installed!==false||cellsStatus!=='ready')return
    if(installDialogOpen||kernelReminderMuted()||kernelReminderShown.has(lecture)){
      setInstallAutoPending(false)
      return
    }
    if(document.querySelector('dialog[open]')){
      const retry=()=>{if(!document.querySelector('dialog[open]'))setDialogBlockTick(value=>value+1)}
      const observer=new MutationObserver(retry)
      observer.observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['open']})
      document.addEventListener('close',retry,true)
      return ()=>{
        observer.disconnect()
        document.removeEventListener('close',retry,true)
      }
    }
    kernelReminderShown.add(lecture)
    setInstallAutoPending(false)
    setInstallDialogOpen(true)
  },[installAutoPending,installed,cellsStatus,lecture,installDialogOpen,dialogBlockTick])
  function edit(id:number,value:string,base:string) {
    const next={...editsRef.current,[id]:value}
    if(value===base) delete next[id]
    editsRef.current=next
    setEditState({key,values:next})
    try {
      localStorage.setItem(key,JSON.stringify(next))
      setStorageWarning(null)
    } catch {
      setStorageWarning(id)
    }
  }
  function captureCursor(id:number, field:HTMLTextAreaElement) {
    const start=field.selectionStart ?? 0
    const end=field.selectionEnd ?? 0
    setActiveCursor(prev=>{
      if(prev&&prev.id===id&&prev.start===start&&prev.end===end)return prev
      return {id,start,end}
    })
  }
  function clearCursor(id?:number) {
    setActiveCursor(prev=>!prev||(id!=null&&prev.id!==id)?prev:null)
  }
  function dispatchOutcome(outcome:DraftOutcome, cell:number, action:string, line?:number) {
    if(!bridge||!bridge.enabled)return
    if(outcome.ok){
      bridge.request({kind:'draft',lecture:index,chapter,cell,line:line??null,draft:outcome.draft,question:outcome.question,context:outcome.context,focusEnd:true,action})
    } else {
      bridge.request({kind:'notice',lecture:index,chapter,cell,message:outcome.error})
    }
  }
  async function interruptCurrent() {
    const token=session.current
    stop.current=true
    setInterrupting(true)
    setInterruptNotice('')
    try {
      const response=await interruptKernel(index)
      if(session.current!==token)return
      if(response.ok){
        setBusyElsewhere(false); fail(null)
        setInterruptNotice('Сигнал прерывания отправлен. Следующие ячейки запускаться не будут.')
      } else if(response.status===409){
        setBusyElsewhere(false); fail(null)
        setInterruptNotice('На этой лекции ядро уже не выполняет ячейку. Если вычисление идёт в другой лекции, дождитесь его завершения.')
      } else {
        let detail=''
        try {
          const data=await response.json() as {detail?:unknown}
          if(typeof data?.detail==='string')detail=data.detail
        } catch { /* Keep the status-based fallback. */ }
        setInterruptNotice(`Не удалось прервать вычисление${detail?`: ${detail}`:` (ответ сервера ${response.status})`}. Следующие ячейки запускаться не будут.`)
      }
    } catch(e) {
      if(session.current===token)
        setInterruptNotice(`Не удалось отправить сигнал прерывания: ${(e as Error).message}. Следующие ячейки запускаться не будут.`)
    } finally {
      if(session.current===token)setInterrupting(false)
    }
  }
  function startConfirmation(id:number, ids:number[]) {
    const baseFor=(n:number)=>original[n]??''
    const changed=ids.filter(n=>{
      const value=editsRef.current[n]
      return value!=null&&value!==baseFor(n)
    })
    const list=changed.slice(0,12).map(n=>`№${n}`).join(', ')
    const changedText=changed.length
      ? `${changed.length} (${list}${changed.length>12?', …':''}) — будут выполнены ваши правки.`
      : 'нет.'
    return confirm(
      `Запустить с начала лекции ${lecture}: ${ids.length} яч. (по №${id}) и очистить ядро Jupyter?\n\n`+
      `Изменённые ячейки: ${changedText}\n\n`+
      'Локальное выполнение на этом компьютере: возможны загрузки данных и моделей с весами, выполнение может занять долгое время.'
    )
  }
  async function run(id?:number,through=false) {
    if(!enabled||progress||!installed||cellsStatus!=='ready')return
    if(id!=null&&original[id]==null)return
    const token=session.current
    const ids=through?Object.keys(original).map(Number).filter(n=>n<=id!).sort((a,b)=>a-b):id==null?[]:[id]
    // Run only the versions present at confirmation, even if a later cell is edited meanwhile.
    const submittedEdits=editsRef.current
    if(through&&!startConfirmation(id!,ids))return
    if(id==null&&!confirm('Сбросить ядро Jupyter? Переменные и показанные результаты будут очищены, ваш код сохранится.'))return
    stop.current=false
    setInterrupting(false); setInterruptNotice(''); setBusyElsewhere(false); setBatchRun(through)
    select(id);fail(null);status(through||id==null?'Перезапуск…':'Выполняется…')
    let runningId:number|undefined=id
    let runningCode=''
    try {
      if(through||id==null){await send(index);show({})}
      for(const [i,n] of ids.entries()){
        if(stop.current||session.current!==token)break
        writeLog('')
        status(`Выполняется ячейка №${n} · ${i+1} из ${ids.length}`)
        const code=submittedEdits[n]??original[n]
        runningId=n
        runningCode=code
        const result=await send(index,code,text=>{if(session.current===token)writeLog(prev=>(prev+text).slice(-18000))})
        if(session.current!==token)return
        show(prev=>({...prev,[n]:{...result,code}}))
        if(!result.ok){
          const last=lastErrorLine(result.outputs)
          fail({id:n,message:`Ошибка в ячейке №${n}.${last?` ${last}`:''}`,code})
          break
        }
        if(stop.current)break
      }
    }catch(e){
      if(session.current!==token)return
      const error=e as Error&{status?:number}
      const failedId=runningId??id??null
      if(error.status===409){
        setBusyElsewhere(true)
        fail({id:failedId,message:'Ядро Jupyter занято (409): возможно, ещё выполняется ячейка в другом разделе или лекции. Кнопка «Прервать вычисление» отправит сигнал прерывания для текущей лекции.',code:runningCode})
      } else {
        const message=failedId!=null&&!error.message.startsWith(`Ошибка в ячейке №${failedId}`)
          ? `Ошибка в ячейке №${failedId}. ${error.message}` : error.message
        fail({id:failedId,message,code:runningCode})
      }
    }
    finally{if(session.current===token){status('');writeLog('');select(undefined);setBatchRun(false)}}
  }
  const command=kernelInstallCommand(installer)
  const bar=<>
    <div className="live-bar">
      <b>Python · Jupyter</b>
      <button className="secondary" disabled={!!progress||!installed||cellsStatus!=='ready'} onClick={()=>run()}><RotateCcw/> Сбросить ядро</button>
      <small>Локальное ядро {lecture} сохраняет переменные между разделами; запуск в другой лекции очистит ядро.
        Изменения сохраняются в этом браузере. Ctrl + Enter — запуск.</small>
      {installed===false&&<div className="live-install-hint" role="note">
        <span>Ядро Jupyter для {lecture} не установлено. Чтение, редактор и подсказки доступны; запуск кода — <code>{command}</code> из папки ML Studio, затем F5.</span>
        <button type="button" className="secondary live-install-open" onClick={()=>{
          setInstallAutoPending(false)
          kernelReminderShown.add(lecture)
          setInstallDialogOpen(true)
        }}>Инструкция</button>
      </div>}
      {index===2&&<small>Обучение ансамблей, Optuna и TabNet может занять несколько минут на ячейку.</small>}
      {enabled&&progress&&target==null&&<Running message={progress} log={log} stop={()=>{stop.current=true}} onInterrupt={interruptCurrent} interrupting={interrupting} notice={interruptNotice} interruptible={false} allowStop={false}/>}
      {busyElsewhere&&!progress&&<div className="live-busy-actions">
        <button type="button" className="secondary live-interrupt" disabled={interrupting} onClick={interruptCurrent}>
          <Square size={13} aria-hidden="true"/> {interrupting?'Прерываем…':'Прервать вычисление'}
        </button>
        <small>Возможно, ядро занято вычислением из другого раздела или другой лекции.</small>
      </div>}
      {(progress||runError)&&<div className="live-status" role="status">{progress||runError?.message}</div>}
      {!progress&&interruptNotice&&<div className="live-interrupt-note" role="status">{interruptNotice}</div>}
    </div>
    {installed===false&&cellsStatus==='ready'&&<KernelInstallDialog
      lecture={lecture}
      installer={installer}
      open={installDialogOpen}
      onClose={()=>setInstallDialogOpen(false)}
    />}
  </>
  function markdownBlock(cell:number,code:string) {
    const normalized=(text:string)=>text.replace(/\r\n?/g,'\n').replace(/\n+$/,'')
    const codeText=normalized(code)
    return Object.values(markdownBlocks).find(block=>block.cell===cell&&normalized(block.code)===codeText)
  }
  function cell(id:number,source:string,author:ReactNode){
    const authorNode=github?null:author
    if(!enabled)return <><pre>{source}</pre>{authorNode}</>
    if(cellsStatus==='loading'&&original[id]==null)return <><pre>{source}</pre>{authorNode}</>
    const base=original[id]??source
    const code=edits[id]??base, result=results[id]
    const canRunCell=cellsStatus==='ready'&&installed&&original[id]!=null
    const runBlockedTitle=!installed?'Сначала установите локальное ядро':cellsStatus==='loading'?'Загружаем карту кода лекции…':cellsStatus==='error'?'Код лекции не загружен: запуск недоступен':original[id]==null?'Ячейка отсутствует в загруженной карте кода':undefined
    const lines=code.split('\n')
    const groups=explanations[id]??[]
    const lineHelp=new Map<number,LineHelpEntry>()
    const originalLines=base.split('\n')
    for(const group of groups){
      const block=originalLines.slice(group.start,group.end+1)
      const matches=(start:number)=>block.every((line,i)=>lines[start+i]===line)
      let start=group.start
      if(!matches(start)){
        const candidates=lines.flatMap((_,i)=>matches(i)?[i]:[])
        if(candidates.length!==1)continue
        start=candidates[0]
      }
      block.forEach((line,i)=>{
        if(line.trim()&&!line.trimStart().startsWith('#'))
          lineHelp.set(start+i,{group,originalLine:group.start+i,start,end:start+block.length-1})
      })
    }
    const selected=selectedLine?.id===id?selectedLine.line:undefined
    const help=selected==null?undefined:lineHelp.get(selected)
    // The pilot explains its local version; other lectures explain the notebook text.
    const notebookCommand=help&&base!==source&&index!==1&&index!==2
      ? source.split('\n').slice(help.group.start,help.group.end+1).join('\n')
      : undefined
    const editorCommand=help?lines.slice(help.start,help.end+1).join('\n'):''
    const adaptedCommand=notebookCommand!=null&&notebookCommand!==editorCommand
    const edited=code!==base
    const cursorState=aiEnabled&&activeCursor?.id===id?activeCursor:undefined
    const cursor=cursorState?(()=>{
      const min=Math.max(0,Math.min(code.length,Math.min(cursorState.start,cursorState.end)))
      const max=Math.max(0,Math.min(code.length,Math.max(cursorState.start,cursorState.end)))
      const selectionText=max>min?code.slice(min,max):''
      const startLine=code.slice(0,min).split('\n').length-1
      const endLine=max>min?code.slice(0,Math.max(min,max-1)).split('\n').length-1:startLine
      return {min,max,selectionText,startLine,endLine}
    })():null
    const selectedText=cursor?.selectionText??''
    const hasSelection=selectedText.trim()!==''
    const activeLine=cursor?.startLine??null
    const activeLineText=activeLine!=null?(lines[activeLine]??''):''
    const groupAt=activeLine!=null?lineHelp.get(activeLine):undefined
    const fnAt=aiEnabled&&activeLine!=null?functionAt(code,activeLine):null
    const groupLabel=groupAt&&groupAt.start!==groupAt.end?`Команда · строки ${groupAt.start+1}–${groupAt.end+1}`:undefined
    const functionLabel=fnAt?`Функция ${fnAt.name}`:undefined
    function askScope(scope:'line'|'group'|'function', preset:CodePreset='explain') {
      if(!bridge)return
      if(scope==='line'){
        if(activeLine==null||activeLineText.trim()==='')return
        const outcome=buildSourceDraft({lecture:index,chapter,cell:id,scope:'line',code:activeLineText,startLine:activeLine,endLine:activeLine,edited})
        dispatchOutcome(withCodePreset(outcome,preset),id,`line:${activeLine}`,activeLine+1)
      }else if(scope==='group'){
        if(!groupAt)return
        const groupCode=lines.slice(groupAt.start,groupAt.end+1).join('\n')
        const outcome=buildSourceDraft({lecture:index,chapter,cell:id,scope:'group',code:groupCode,startLine:groupAt.start,endLine:groupAt.end,edited})
        dispatchOutcome(withCodePreset(outcome,preset),id,`group:${groupAt.start}:${groupAt.end}`,activeLine!=null?activeLine+1:groupAt.start+1)
      }else if(scope==='function'){
        if(!fnAt)return
        const fnCode=lines.slice(fnAt.start,fnAt.end+1).join('\n')
        const outcome=buildSourceDraft({lecture:index,chapter,cell:id,scope:'function',code:fnCode,startLine:fnAt.start,endLine:fnAt.end,functionName:fnAt.name,edited})
        dispatchOutcome(withCodePreset(outcome,preset),id,`function:${fnAt.name}:${fnAt.start}:${fnAt.end}`,activeLine!=null?activeLine+1:fnAt.start+1)
      }
    }
    function askCellMenu(action:CellMenuAction) {
      if(!bridge)return
      if(action==='changes'){
        const outcome=buildChangesDraft({lecture:index,chapter,cell:id,originalCode:base,currentCode:code,selection:null})
        dispatchOutcome(outcome,id,'changes')
        return
      }
      const outcome=buildSourceDraft({lecture:index,chapter,cell:id,scope:'cell',code,startLine:0,endLine:Math.max(0,lines.length-1),edited})
      dispatchOutcome(withCodePreset(outcome,action),id,`cell:${action}`)
    }
    function askSelectionMenu(action:SelectionMenuAction) {
      if(!bridge||!cursor)return
      if(action==='line'||action==='group'||action==='function'){askScope(action);return}
      if(!hasSelection)return
      const outcome=buildSourceDraft({lecture:index,chapter,cell:id,scope:'selection',code:selectedText,startLine:cursor.startLine,endLine:cursor.endLine,edited})
      dispatchOutcome(withCodePreset(outcome,action),id,`selection:${action}:${cursor.min}:${cursor.max}`,cursor.startLine+1)
    }
    function askCursorMenu(action:CursorMenuAction) { askScope(action) }
    function askCard(preset:'detail'|'example'|'custom') {
      if(!bridge||!help)return
      const lineCode=lines.slice(help.start,help.end+1).join('\n')
      const outcome=buildLineExplanationDraft({lecture:index,cell:id,code:lineCode,startLine:help.start,endLine:help.end,edited,selectedLine:selected??help.start})
      dispatchOutcome(withCodePreset(outcome,preset),id,`detail:${preset}:${help.start}:${help.end}`,(selected??help.start)+1)
    }
    function askOutput(value:Result, output:LiveOutput, outputIndex:number) {
      if(!bridge||!output.text?.trim())return
      dispatchOutcome(buildOutputDraft({lecture:index,chapter,cell:id,output:{text:output.text,stderr:output.stderr},outputIndex,outputsCount:value.outputs.length,result:{code:value.code,ok:value.ok,count:value.count},currentCode:code}),id,`output:${outputIndex}`)
    }
    function askRunError(error:RunError) {
      if(!bridge||!error.message.trim())return
      dispatchOutcome(buildOutputDraft({lecture:index,chapter,cell:id,output:{text:error.message,stderr:true},outputIndex:0,outputsCount:1,result:{code:error.code,ok:false},currentCode:code}),id,'run-error')
    }
    const stale=result?result.code!==code:false
    const runErrorHasOutputAi=Boolean(result&&runError&&result.code===runError.code&&result.outputs.some(o=>!!o.text?.trim()&&(o.stderr||!result.ok)))
    const selectionMenu=aiEnabled&&cursor&&hasSelection?{
      start:cursor.min,end:cursor.max,line:cursor.startLine+1,groupLabel,functionLabel,onAsk:askSelectionMenu,
    }:null
    const cursorMenuVisible=aiEnabled&&cursor!=null&&!hasSelection&&code.trim()!==''&&activeLine!=null&&(activeLineText.trim()!==''||groupLabel!=null||functionLabel!=null)
    // Reserve the hint/quick-ask row for every AI-enabled cell even while the
    // cursor action is hidden, so focusing or selecting with the mouse never
    // shifts the editor vertically. The cursor action itself exists only for
    // the one last-active editor cell.
    const hintRow=(groups.length>0||aiEnabled)&&<div className="live-editor-meta">
      {groups.length>0&&<small className="live-line-hint">Нажмите на выделенный номер строки. Подсказки относятся к исходной команде.</small>}
      {aiEnabled&&<div className="live-cursor-ai">
        {cursorMenuVisible&&activeLine!=null&&<CodeAiCursorMenu line={activeLine+1} groupLabel={groupLabel} functionLabel={functionLabel} onAsk={askCursorMenu}/>}
      </div>}
    </div>
    const editor=<LiveCodeEditor
      cellId={id}
      code={code}
      label={`Python №${id}`}
      lines={lines}
      lineHelp={lineHelp}
      selectedLine={selected}
      onSelectLine={line=>{chooseLine(line==null?undefined:{id,line});clearCursor()}}
      onChange={(value,field)=>{edit(id,value,base);if(aiEnabled)captureCursor(id,field)}}
      onCursor={field=>{if(aiEnabled)captureCursor(id,field)}}
      onRun={canRunCell?()=>run(id):undefined}
      selectionMenu={selectionMenu}
    />
    const explanation=help&&<section className="live-explanation live-help-card" role="region" aria-label="Пояснение к коду">
      <div className="live-help-head">
        <span className="live-help-icon" aria-hidden="true"><Lightbulb size={18}/></span>
        <div className="live-help-heading">
          <b className="live-help-title">{help.start===help.end?`Строка ${help.start+1}`:`Команда · строки ${help.start+1}–${help.end+1}`}</b>
          {edited&&<small className="live-help-edited">Код ячейки изменён — пояснение относится к исходной команде и сопоставлено с её текущим положением.</small>}
        </div>
        <button type="button" className="live-help-close" aria-label="Закрыть пояснение" title="Закрыть пояснение" onClick={()=>chooseLine(undefined)}><X size={18} aria-hidden="true"/></button>
      </div>
      {github&&<GitHubExplanationNote/>}
      {adaptedCommand&&<small className="live-help-edited">
        {aiEnabled
          ? 'Ниже — исходная команда из лекции и пояснение к ней. Для запуска и вопроса ИИ используется локальная версия в редакторе.'
          : 'Ниже — исходная команда из лекции и пояснение к ней. Для запуска используется локальная версия в редакторе.'}
      </small>}
      <pre className="live-help-command" aria-label="Текст команды"><code>{adaptedCommand?notebookCommand:editorCommand}</code></pre>
      <p className="live-help-summary">{inlineCode(help.group.summary)}</p>
      {!!help.group.details[help.originalLine]?.length&&<details className="live-help-details" open>
        <summary>Подробности строки {(selected??help.start)+1}</summary>
        <ul>{help.group.details[help.originalLine].map(text=><li key={text}>{inlineCode(text)}</li>)}</ul>
      </details>}
      {aiEnabled&&<div className="live-help-ai">
        <span className="live-help-ai-label"><Sparkles size={15} aria-hidden="true"/> ИИ</span>
        <div className="live-help-ai-actions">
          <button type="button" className="secondary live-help-ai-btn" title="Подготовить черновик подробного объяснения команды (без отправки)" onClick={()=>askCard('detail')}>Подробнее</button>
          <button type="button" className="secondary live-help-ai-btn" title="Подготовить черновик объяснения на примере (без отправки)" onClick={()=>askCard('example')}>На примере</button>
          <button type="button" className="secondary live-help-ai-btn" title="Подготовить черновик своего вопроса о команде (без отправки)" onClick={()=>askCard('custom')}>Свой вопрос</button>
        </div>
      </div>}
    </section>
    return <div className="live-cell">
      <div className="live-tools">
        {enabled&&<>
          <button className="primary" disabled={!!progress||!canRunCell} title={runBlockedTitle} onClick={()=>run(id)}><Play/> Запустить</button>
          <button className="secondary" disabled={!!progress||!canRunCell} title={runBlockedTitle} onClick={()=>run(id,true)}><ChevronsRight/> С начала по эту ячейку</button>
        </>}
        <button className="secondary" disabled={!!progress||!edited} onClick={()=>{edit(id,base,base);clearCursor(id)}}>Восстановить</button>
        <small>№{id} {edited?'· изменено':''}</small>
        {aiEnabled&&<CodeAiCellMenu edited={edited} disabled={!code.trim()} onAsk={askCellMenu}/>}
      </div>
      {notes[id]&&<small className="live-local-note">Локальная версия · {notes[id]}</small>}
      {storageWarning===id&&<small className="live-storage-warning" role="alert">Не удалось сохранить изменения в браузере — правки останутся в памяти и пропадут при уходе из раздела.</small>}
      {hintRow}
      {editor}
      {explanation}
      {enabled&&target===id&&progress&&<Running message={progress} log={log} stop={()=>{stop.current=true}} onInterrupt={interruptCurrent} interrupting={interrupting} notice={interruptNotice} allowStop={batchRun}/>}
      {enabled&&runError?.id===id&&<div className="live-run-error-wrap">
        <p className="live-error live-run-error">{runError.message}{runError.code&&runError.code!==code?' · сообщение относится к коду, отправленному при запуске; код изменён.':''}</p>
        {aiEnabled&&!runErrorHasOutputAi&&<button type="button" className="secondary live-output-ai" title="Подготовить черновик вопроса по ошибке выполнения (без отправки)" onClick={()=>askRunError(runError)}>Спросить ИИ об ошибке</button>}
      </div>}
      {result&&<div className="live-result" data-stale={stale?'true':undefined}>
        <div className="live-result-head">
          <b>[{result.count}] {result.ok?'Выполнено':'Ошибка'}</b>
          {stale&&<div className="live-stale" role="status">Вывод устарел: код изменён после запуска. Показан результат для кода, отправленного при запуске.</div>}
        </div>
        {result.outputs.map((o,i)=>o.image?<img key={i} alt="График Python" src={`data:${imageMime(o.mime)};base64,${o.image}`}/>:
          <div className="live-output" key={i}>
            <pre className={o.stderr?'output live-error':'output'}>{o.text}</pre>
            {aiEnabled&&!!o.text?.trim()&&<button type="button" className="secondary live-output-ai" title="Подготовить черновик вопроса по этому выводу (без отправки)" onClick={()=>askOutput(result,o,i)}>{o.stderr?'Спросить ИИ об ошибке':'Спросить ИИ о выводе'}</button>}
          </div>)}
      </div>}
      {!github&&<details className="live-author" key={result?'ran':'initial'} open={!result}>
        <summary>Авторский результат</summary>
        {code!==source&&<small className="live-author-note">
          {base!==source
            ? 'Авторский результат относится к оригинальному коду лекции из ноутбука, а не к локальной версии или вашим правкам в редакторе — это не вывод текущего кода.'
            : 'Относится к исходному коду лекции; текущий код в редакторе отличается от него — это не вывод текущего кода.'}
        </small>}
        {authorNode}
      </details>}
      {(base!==source||edited)&&<details className="live-original-code" open={base!==source}>
        <summary>{base!==source?'Оригинал кода лекции':'Исходный код лекции'}</summary>
        <pre className="live-original-source">{source}</pre>
      </details>}
    </div>
  }
  return {enabled,loading:enabled&&cellsStatus==='loading',bar,cell,markdownBlock}
}
