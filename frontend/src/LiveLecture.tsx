import { Fragment, useCallback, useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { Play, RotateCcw, ChevronsRight, Lightbulb, X, Sparkles, Square } from 'lucide-react'
import { api } from './api'
import { lectureSetup, type LectureSetupStep } from './lectureSetup'
import { useLectureInstall, type LectureSetupInfo, type LectureMaterials } from './useLectureInstall'
import { LectureGitHubSources, type GitHubSourceChoice } from './GitHubSources'
import { Cifar10PythonPanel, usesCifar10Python } from './Cifar10Python'
import { L10AttentionLink, L10AttentionPanel } from './L10Attention'
import {
  L05TemplatesChoice, L05_WEIGHT_FILES, L05_TEMPLATE_CELLS, L05_RESERVE_UNAVAILABLE_MESSAGE,
  isL05TemplateCell, isL05WeightStep, parseL05Templates, readL05TemplateChoice,
  writeL05TemplateChoice, type L05TemplateChoice as L05Choice, type L05Templates,
} from './L05Templates'
import {
  L06Weights, l06SelectionAccuracyText, l06SelectionAvailability, l06SelectionIssue,
  l06SelectionLabel, l06SelectionShortIssue, l06SelectionTarget,
  readL06WeightSelection, writeL06WeightSelection, type L06WeightSelection,
} from './L06Weights'
import {
  L13DdpmCellPanel, L13DdpmChoice, L13_DDPM_CELLS, L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE,
  isL13DdpmCell, parseL13DdpmCells, parseL13DdpmStatus, readL13DdpmChoice,
  writeL13DdpmChoice, type L13DdpmChoice as L13Choice, type L13DdpmStatus, type L13DdpmTemplates,
} from './L13DdpmAnalog'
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
  setup?:{packages?:unknown; files?:unknown; assets?:unknown} | null
  l05_templates?:unknown
  l13_ddpm?:unknown
}
type LiveSetup = LectureSetupInfo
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
const SETUP_REMINDER_MUTED_KEY='mlstudio:lecture-setup-reminder-muted'
const setupReminderShown=new Set<string>()
let setupReminderMutedFallback=false
function setupReminderMuted() {
  try {
    if(typeof window!=='undefined'&&window.sessionStorage)return window.sessionStorage.getItem(SETUP_REMINDER_MUTED_KEY)==='1'
  } catch { /* sessionStorage can be unavailable */ }
  return setupReminderMutedFallback
}
function setSetupReminderMuted(value:boolean) {
  setupReminderMutedFallback=value
  try {
    if(typeof window!=='undefined'&&window.sessionStorage){
      if(value)window.sessionStorage.setItem(SETUP_REMINDER_MUTED_KEY,'1')
      else window.sessionStorage.removeItem(SETUP_REMINDER_MUTED_KEY)
    }
  } catch { /* sessionStorage can be unavailable */ }
}
function normalizeLiveSetup(value:unknown):LiveSetup|null {
  if(!value||typeof value!=='object')return null
  const raw=value as {packages?:unknown;files?:unknown;assets?:unknown;l06?:unknown}
  if(!Array.isArray(raw.packages)||!Array.isArray(raw.files))return null
  const packages=raw.packages.filter((item):item is string=>typeof item==='string')
  const files=raw.files.filter((item):item is string=>typeof item==='string')
  if(packages.length!==raw.packages.length||files.length!==raw.files.length)return null
  const assets=Array.isArray(raw.assets)?raw.assets.filter((item):item is string=>typeof item==='string'):undefined
  let l06:LectureSetupInfo['l06']
  if(raw.l06!==undefined&&raw.l06!==null){
    if(typeof raw.l06!=='object'||Array.isArray(raw.l06))return null
    const rawL06=raw.l06 as Record<string,unknown>
    const bool=(item:unknown):item is boolean=>typeof item==='boolean'
    const acc=(item:unknown):item is number|null=>item===null||(typeof item==='number'&&Number.isFinite(item)&&item>=0&&item<=1)
    if(!bool(rawL06.reserve_available)||!bool(rawL06.reserve_ready)||!acc(rawL06.reserve_accuracy)
      ||!(rawL06.trained_file===null||typeof rawL06.trained_file==='string')
      ||!acc(rawL06.trained_accuracy)||!bool(rawL06.dataset_ready))return null
    l06={
      reserve_available:rawL06.reserve_available,
      reserve_ready:rawL06.reserve_ready,
      reserve_accuracy:rawL06.reserve_accuracy,
      trained_file:rawL06.trained_file,
      trained_accuracy:rawL06.trained_accuracy,
      dataset_ready:rawL06.dataset_ready,
    }
  }
  return {
    packages,files,
    ...(assets?{assets}:{}),
    ...(l06?{l06}:{}),
  }
}
type StepCheck = {
  ready:boolean
  unknown:boolean
  kernelMissing:boolean
  needsKernel:boolean
  missingPackages:string[]
  missingFiles:string[]
  customStatus?:{kind:'missing'|'unknown'|'conflict';label:string;text:string}
}
type SetupStepEntry = {step:LectureSetupStep; number:number; later:boolean; check:StepCheck}
type SetupEvaluation = {
  start:SetupStepEntry[]
  later:SetupStepEntry[]
  setupAvailable:boolean
  missingPackages:string[]
  missingFiles:string[]
  kernelMissing:boolean
  startReady:boolean
}
function actionBlockedName(name:string) {
  return /\.(py|sh)$/i.test(name)||/^manual$/i.test(name)
}
function actionButtonLabel(action:string, needsKernel:boolean, installed:boolean) {
  if(action.startsWith('install:'))return needsKernel&&!installed?'Установить Jupyter и библиотеки':'Установить библиотеки'
  if(action.startsWith('asset:'))return actionBlockedName(action.slice('asset:'.length))?null:'Скачать файл'
  if(action.startsWith('data:'))return 'Подготовить данные'
  return null
}
function SetupVenvCompact() {
  return <small className="live-setup-venv-compact">Библиотеки — в <code>.venv-live</code>; системный Python не меняется.</small>
}
function extraAssetCommand(lecture:string, name:string) {
  return `.\\.venv\\Scripts\\python.exe -m tools.live_assets ${lecture} --fetch ${name}`
}
function checkSetupStep(step:LectureSetupStep, position:number, installed:boolean, setup:LiveSetup|null, ready:boolean, ignoreAuthorFile=false):StepCheck {
  const needsKernel=position===0
  if(!ready)return {ready:false,unknown:true,kernelMissing:false,needsKernel,missingPackages:[],missingFiles:[]}
  if(!setup)return {
    ready:false,unknown:true,kernelMissing:needsKernel&&installed!==true,needsKernel,
    missingPackages:[],missingFiles:[],
  }
  const missingPackages=(step.packages??[]).filter(name=>!setup.packages.includes(name))
  const missingFiles=(step.files??[]).filter(name=>{
    if(ignoreAuthorFile&&name==='2layer.pt')return false
    return !setupFilePresent(name,setup)
  })
  const kernelMissing=needsKernel&&installed!==true
  return {
    ready:!missingPackages.length&&!missingFiles.length&&!kernelMissing,
    unknown:false,kernelMissing,needsKernel,missingPackages,missingFiles,
  }
}
function uniqueNames(names:string[]) { return [...new Set(names)] }
function setupFilePresent(name:string, setup:LiveSetup) {
  if(setup.files.includes(name))return true
  return name==='annotations_trainval2017.zip'&&setup.files.includes('annotations/instances_val2017.json')
}
function evaluateLectureSetup(index:number, installed:boolean, setup:LiveSetup|null, ready:boolean, selection:L06WeightSelection, materials:LectureMaterials|null=null, l05ReserveSelected=false):SetupEvaluation {
  const materialStatus=new Map((materials?.github??[]).map(item=>[item.name,item.status]))
  const steps=lectureSetup(index).map((step,position)=>{
    const l06WeightStep=index===5&&(step.action==='asset:2layer.pt'||((step.files??[]).includes('2layer.pt')))
    const alternative=l06WeightStep&&Boolean(setup?.l06)&&selection.kind!=='author'
    const check=checkSetupStep(step,position,installed,setup,ready,alternative)
    if(setup&&ready){
      const files=step.files??[]
      const verified=files.filter(name=>materialStatus.get(name)==='verified')
      if(verified.length){
        check.missingFiles=check.missingFiles.filter(name=>!verified.includes(name))
        if(!check.kernelMissing&&check.missingPackages.length===0&&check.missingFiles.length===0){
          check.ready=true
          check.unknown=false
        }
      }
      const conflicts=files.filter(name=>materialStatus.get(name)==='conflict')
      if(conflicts.length){
        check.missingFiles=check.missingFiles.filter(name=>!conflicts.includes(name))
        check.ready=false
        check.unknown=false
        check.customStatus={
          kind:'conflict',label:'Конфликт',
          text:`Конфликт файла ${conflicts.join(', ')}: локальная копия отличается от версии GitHub и не перезаписывается.`,
        }
      }
    }
    if(l06WeightStep&&setup?.l06&&ready&&selection.kind!=='author'){
      const availability=l06SelectionAvailability(selection,setup)
      if(availability==='missing'){
        check.ready=false
        check.unknown=false
        check.customStatus={
          kind:'missing',label:'Не хватает',
          text:selection.kind==='reserve'
            ?'Не хватает: выбранный резервный файл 2layer-mlstudio.pt недоступен.'
            :`Не хватает: выбранный файл ${selection.file} недоступен.`,
        }
      }else if(availability==='unknown'){
        check.ready=false
        check.unknown=true
        check.customStatus={
          kind:'unknown',label:'Наличие не проверено',
          text:`Наличие выбранного файла ${selection.file} не проверено: сервер сообщает только о последнем результате обучения (другой файл или сведений нет).`,
        }
      }
    }
    return {
      step,
      number:position+1,
      later:Boolean(step.later),
      check,
    }
  })
  const visibleSteps=index===4&&l05ReserveSelected
    ?steps.filter(item=>!isL05WeightStep(item.step))
    :steps
  const start=visibleSteps.filter(item=>!item.later)
  const later=visibleSteps.filter(item=>item.later)
  const setupAvailable=ready&&setup!==null
  const missingPackages=setupAvailable?uniqueNames(start.flatMap(item=>item.check.missingPackages)):[]
  const missingFiles=setupAvailable?uniqueNames(start.flatMap(item=>item.check.missingFiles)):[]
  const kernelMissing=ready&&installed!==true
  const startReady=setupAvailable&&!kernelMissing&&missingPackages.length===0&&missingFiles.length===0&&start.every(item=>item.check.ready)
  return {start,later,setupAvailable,missingPackages,missingFiles,kernelMissing,startReady}
}
function missingParts(check:StepCheck) {
  const parts:string[]=[]
  if(check.kernelMissing)parts.push('ядро Jupyter')
  if(check.missingPackages.length)parts.push(`пакеты: ${check.missingPackages.join(', ')}`)
  if(check.missingFiles.length)parts.push(`файлы: ${check.missingFiles.join(', ')}`)
  return parts
}
function setupKernelStatus(ready:boolean, installed:boolean, cellsStatus:CellsStatus) {
  if(!ready)return cellsStatus==='loading'?'Проверяем подготовку…':'Не удалось проверить подготовку'
  return installed?'Ядро Jupyter установлено':'Ядро Jupyter не установлено'
}
function setupConditionSummary(evaluation:SetupEvaluation, ready:boolean, installed:boolean, cellsStatus:CellsStatus, l06Issue?:string|null) {
  if(!ready)return cellsStatus==='loading'
    ? 'Проверяем ядро, пакеты и файлы…'
    : 'Сервер не ответил — состояние подготовки неизвестно. Инструкция ниже остаётся доступной.'
  if(!evaluation.setupAvailable){
    return 'Сервер не передал сведения о пакетах и файлах (старая версия). Перезапустите сервер, чтобы проверить библиотеки и условия первого примера.'
  }
  const parts:string[]=[]
  if(!installed)parts.push('ядро Jupyter')
  if(evaluation.missingPackages.length)parts.push(`пакеты: ${evaluation.missingPackages.join(', ')}`)
  if(evaluation.missingFiles.length)parts.push(`файлы: ${evaluation.missingFiles.join(', ')}`)
  if(parts.length)return `Для первого примера не хватает: ${parts.join('; ')}.${l06Issue?` ${l06Issue}`:''}`
  if(l06Issue)return l06Issue
  if(installed)return 'Для первого примера нужные пакеты и файлы найдены. Это проверка по именам; запуск кода не выполнялся.'
  return 'Для первого примера не хватает: ядро Jupyter.'
}
function setupBannerStatus(evaluation:SetupEvaluation, ready:boolean, installed:boolean, cellsStatus:CellsStatus, l06ShortIssue?:string|null) {
  if(!ready)return cellsStatus==='loading'?'Проверяем подготовку…':'Не удалось проверить подготовку'
  const kernel=installed?'Ядро Jupyter установлено':'Ядро Jupyter не установлено'
  if(!evaluation.setupAvailable)return `${kernel} · библиотеки не проверены: перезапустите сервер`
  const missing:string[]=[]
  if(evaluation.missingPackages.length)missing.push(`пакеты: ${evaluation.missingPackages.join(', ')}`)
  if(evaluation.missingFiles.length)missing.push(`файлы: ${evaluation.missingFiles.join(', ')}`)
  if(missing.length)return `${kernel} · для первого примера не хватает: ${missing.join('; ')}${l06ShortIssue?` · ${l06ShortIssue}`:''}`
  if(l06ShortIssue)return `${kernel} · ${l06ShortIssue}`
  if(!installed)return kernel
  return `${kernel} · для первого примера нужные пакеты и файлы найдены`
}
function stepStatus(entry:SetupStepEntry, ready:boolean, cellsStatus:CellsStatus) {
  const check=entry.check
  const requirements=(entry.step.packages?.length??0)+(entry.step.files?.length??0)
  if(!check.needsKernel&&requirements===0)return {kind:'info' as const,label:'Справка',text:''}
  if(check.customStatus)return check.customStatus
  if(!ready)return {
    kind:'unknown' as const,
    label:cellsStatus==='loading'?'Проверяем…':'Не проверено',
    text:'',
  }
  if(check.unknown){
    const parts=missingParts(check)
    return {
      kind:parts.length?'missing' as const:'unknown' as const,
      label:parts.length?'Не установлено':'Не проверено',
      text:parts.length?`Не установлено: ${parts.join('; ')}.`:'',
    }
  }
  if(check.ready){
    if(check.needsKernel&&requirements===0)return {kind:'ready' as const,label:'Готово',text:''}
    return {kind:'ready' as const,label:'Готово',text:''}
  }
  return {kind:'missing' as const,label:'Не хватает',text:`Не хватает: ${missingParts(check).join('; ')}.`}
}
async function copySetupCommand(text:string) {
  try {
    if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(text);return true}
  } catch { /* fallback below */ }
  try {
    const area=document.createElement('textarea')
    area.value=text
    area.setAttribute('readonly','')
    area.style.position='fixed'
    area.style.opacity='0'
    document.body.appendChild(area)
    area.select()
    const ok=document.execCommand('copy')
    area.remove()
    return ok
  } catch { return false }
}
function LectureSetupDialog({index,lecture,open,onClose,installed,cellsStatus,evaluation,setup,install,weightSelection,onWeightSelectionChange,editedCells,l05TemplatesAvailable,l05Selection,onL05SelectionChange,l05ReserveSelected,editedL05Cells,l13Status,l13Selection,onL13SelectionChange,editedL13Cells}:{
  index:number; lecture:string; open:boolean; onClose:()=>void; installed:boolean; cellsStatus:CellsStatus;
  evaluation:SetupEvaluation; setup:LiveSetup|null; install:ReturnType<typeof useLectureInstall>;
  weightSelection:L06WeightSelection; onWeightSelectionChange:(selection:L06WeightSelection)=>void; editedCells:number[];
  l05TemplatesAvailable:boolean; l05Selection:L05Choice; onL05SelectionChange:(choice:L05Choice)=>void;
  l05ReserveSelected:boolean; editedL05Cells:number[];
  l13Status:L13DdpmStatus|null; l13Selection:L13Choice; onL13SelectionChange:(choice:L13Choice)=>void; editedL13Cells:number[]
}) {
  const ref=useRef<HTMLDialogElement>(null)
  const titleId=useId()
  const leadId=useId()
  const [muted,setMuted]=useState(setupReminderMuted)
  const [copied,setCopied]=useState('')
  const [sourceChoices,setSourceChoices]=useState<Record<string, GitHubSourceChoice>>({})
  const closeRef=useRef(onClose)
  closeRef.current=onClose
  const ready=cellsStatus==='ready'
  const kernelText=setupKernelStatus(ready,installed,cellsStatus)
  const l05Unavailable=l05Selection==='reserve'&&!l05TemplatesAvailable
  const summaryBase=setupConditionSummary(evaluation,ready,installed,cellsStatus,l06SelectionIssue(weightSelection,setup))
  const summary=l05Unavailable&&ready
    ? `${summaryBase} ${L05_RESERVE_UNAVAILABLE_MESSAGE}`
    : summaryBase
  const busy=install.busy
  const legacy=ready&&!evaluation.setupAvailable
  const allSteps=evaluation.start.concat(evaluation.later)
  const knownActions=new Set(allSteps.map(item=>item.step.action).filter((action):action is string=>!!action))
  const githubNames=new Set([
    ...(install.materials?.github??[]).map(item=>item.name),
    ...(install.materials
      ?Object.entries(sourceChoices).filter(([,choice])=>choice==='github').map(([name])=>name)
      :[]),
  ])
  const showL05Choice=index===4&&ready&&(l05TemplatesAvailable||l05Selection==='reserve')
  const extraAssets=evaluation.setupAvailable&&setup?.assets
    ? setup.assets.filter(name=>
        !actionBlockedName(name)
        && !(index===4&&l05ReserveSelected&&L05_WEIGHT_FILES.has(name))
        && !setupFilePresent(name,setup)
        && !knownActions.has(`asset:${name}`))
    : []
  const visibleExtraAssets=extraAssets.filter(name=>!githubNames.has(name))
  const hasLater=evaluation.later.length>0||visibleExtraAssets.length>0
  const seenCommands=new Set<string>()
  const rawCommands=[
    ...allSteps.filter(item=>item.step.command).map(item=>({
      key:`cmd-${item.number}`, title:`${item.number}. ${item.step.title}`, command:item.step.command!,
    })),
    ...extraAssets.map(name=>({
      key:`extra-cmd-${name}`, title:`Дополнительный файл: ${name}`, command:extraAssetCommand(lecture,name),
    })),
  ]
  const expCommands=rawCommands.filter(item=>{
    const key=item.command.trim()
    if(seenCommands.has(key))return false
    seenCommands.add(key)
    return true
  })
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
  useEffect(()=>{setSourceChoices({})},[index])
  useEffect(()=>{if(!open)setSourceChoices({})},[open])
  function actionButton(action:string, needsKernel:boolean) {
    const label=actionButtonLabel(action,needsKernel,installed)
    if(!label)return null
    const disabled=busy||!install.available
    const running=busy&&install.action===action
    return <button type="button" className="secondary live-setup-action" disabled={disabled}
      title={!install.available?'Автоматическая установка недоступна':busy?'Дождитесь завершения текущей операции':undefined}
      onClick={()=>{if(disabled)return;install.start(action)}}>
      {running?'Выполняется…':label}
    </button>
  }
  function renderStep(entry:SetupStepEntry) {
    const status=stepStatus(entry,ready,cellsStatus)
    const key=`step-${entry.number}`
    const isL06WeightStep=index===5&&entry.step.action==='asset:2layer.pt'&&Boolean(setup?.l06)
    const githubHandled=Boolean(
      (entry.step.files??[]).some(name=>githubNames.has(name))
      || (entry.step.action?.startsWith('asset:')&&githubNames.has(entry.step.action.slice('asset:'.length)))
    )
    const actionNode=!isL06WeightStep&&!githubHandled&&evaluation.setupAvailable&&entry.step.action&&status.kind==='missing'
      ? actionButton(entry.step.action,entry.check.needsKernel)
      : null
    return <article key={key} className={`live-setup-step is-${status.kind}`}>
      <div className="live-setup-step-head">
        <h4>{entry.number}. {entry.step.title}</h4>
        <span className={`live-setup-step-status is-${status.kind}`}>{status.label}</span>
      </div>
      <p className="live-setup-step-detail">{entry.step.detail}</p>
      {status.text&&<p className="live-setup-step-status-text">{status.text}</p>}
      {isL06WeightStep
        ? <L06Weights setup={setup} installed={installed} install={install} selection={weightSelection}
            onSelectionChange={onWeightSelectionChange} editedCells={editedCells}/>
        : actionNode&&<div className="live-setup-step-actions">{actionNode}</div>}
    </article>
  }
  const l05ChoiceNode=showL05Choice?<L05TemplatesChoice
    available={l05TemplatesAvailable}
    selected={l05Selection}
    unavailable={l05Unavailable}
    editedCells={editedL05Cells}
    onSelect={onL05SelectionChange}
  />:null
  const showL13Choice=index===12&&ready
  const l13ChoiceNode=showL13Choice?<L13DdpmChoice
    status={l13Status}
    selected={l13Selection}
    onSelect={onL13SelectionChange}
    install={install}
    editedCells={editedL13Cells}
  />:null
  return createPortal(
    <dialog ref={ref} className="live-install-dialog live-setup-dialog" aria-labelledby={titleId} aria-describedby={leadId}
      onCancel={event=>{event.preventDefault();onClose()}}
      onClose={()=>{if(open)onClose()}}
      onClick={event=>{if(event.target===event.currentTarget)onClose()}}
    >
      <div className="live-install-dialog-head">
        <div>
          <h2 id={titleId}>Подготовка к лекции {lecture}</h2>
          <p id={leadId} className={`live-install-dialog-lead live-setup-kernel-status is-${ready?(installed?'ready':'missing'):'unknown'}`}>
            {kernelText}
          </p>
        </div>
        <button type="button" className="icon live-install-dialog-close" aria-label="Закрыть инструкцию по подготовке" title="Закрыть" onClick={onClose}>
          <X size={18} aria-hidden="true"/>
        </button>
      </div>
      <div className="live-setup-install-bar">
        <div className="live-setup-install-state" aria-live="polite">
          {busy
            ? <span className="live-setup-install-message is-busy" role="status"><span className="live-spinner" aria-hidden="true"/> {install.message||'Выполняется подготовка…'} Закрытие окна не останавливает установку.</span>
            : legacy
              ? <span className="live-setup-install-message is-warning" role="alert">{install.message||'Автоматическая установка из приложения недоступна. Перезапустите приложение после обновления; команды PowerShell для опытных остаются ниже.'}</span>
              : install.message
                ? <span className={`live-setup-install-message ${install.error?'is-error':'is-success'}`} role={install.error?'alert':'status'}>{install.message}</span>
                : null}
        </div>
        <button type="button" className="secondary live-setup-refresh" disabled={busy} onClick={()=>install.refresh()}>Проверить снова</button>
      </div>
      <div className="live-install-dialog-body">
        <p className="live-setup-summary">{summary}</p>
        <p className="live-setup-shared">Библиотеки для Python-ячеек всех 15 лекций этой установки ставятся в общее виртуальное окружение <code>.venv-live</code>. Системный Python и другие окружения ML Studio не меняются; данные, веса, архивы и иллюстрации сохраняются отдельно.</p>
        {install.materials&&evaluation.setupAvailable&&<LectureGitHubSources
          materials={install.materials}
          busy={busy}
          available={install.available}
          activeAction={install.action}
          choices={sourceChoices}
          onChoice={(name,choice)=>setSourceChoices(prev=>({...prev,[name]:choice}))}
          onStart={install.start}
        />}
        {open&&ready&&usesCifar10Python(index)&&<Cifar10PythonPanel index={index} install={install}/>}
        <p className="live-setup-action-note">Кнопки подготовки устанавливают выбранную группу библиотек только в это окружение. Для загрузки могут понадобиться интернет и несколько гигабайт свободного места. Ячейки сами не запустятся.</p>
        <section className="live-setup-section" aria-label="С чего начать">
          <h3>С чего начать</h3>
          {evaluation.start.length
            ? evaluation.start.map((entry,position)=>{
                const node=renderStep(entry)
                return index===4&&position===0&&l05ChoiceNode
                  ? <Fragment key={`l05-wrap-${entry.number}`}>{node}{l05ChoiceNode}</Fragment>
                  : index===12&&position===0&&l13ChoiceNode
                    ? <Fragment key={`l13-wrap-${entry.number}`}>{node}{l13ChoiceNode}</Fragment>
                    : node
              })
            : <>{l05ChoiceNode}{l13ChoiceNode}<p>Шаги подготовки не заданы.</p></>}
        </section>
        {hasLater&&<details className="live-setup-later">
          <summary>Для следующих примеров</summary>
          {evaluation.later.length>0&&<div className="live-setup-steps">{evaluation.later.map(renderStep)}</div>}
          {visibleExtraAssets.length>0&&<div className="live-setup-extra-assets">
            <h4>Дополнительные файлы</h4>
            <div className="live-setup-extra-list">
              {visibleExtraAssets.map(name=><div key={name} className="live-setup-extra-row">
                <span className="live-setup-extra-name">{name}</span>
                {actionButton(`asset:${name}`,false)}
              </div>)}
            </div>
          </div>}
        </details>}
        <details className="live-setup-experienced">
          <summary>Команды PowerShell для опытных</summary>
          <div className="live-setup-exp-instructions">
            <p>Откройте папку запущенной копии ML Studio — ту, где лежит <code>start.bat</code>. Щёлкните по адресной строке Проводника, введите <code>powershell</code> и нажмите Enter.</p>
            <p>После копирования вставьте команду в PowerShell и нажмите Enter. Выполняйте по порядку только недостающее. После установки нажмите <kbd>F5</kbd>; если старое ядро не видит новый модуль, нажмите «Сбросить ядро» — переменные в ядре будут потеряны.</p>
            <p>Ничего не запускается и не устанавливается автоматически.</p>
          </div>
          {expCommands.length>0
            ? <div className="live-setup-exp-list">
                {expCommands.map(item=><div key={item.key} className="live-setup-exp-item">
                  <b>{item.title}</b>
                  <pre className="live-install-command" aria-label={`Команда PowerShell: ${item.title}`}><code>{item.command}</code></pre>
                  <button type="button" className="secondary live-setup-copy" onClick={async()=>{
                    const ok=await copySetupCommand(item.command)
                    setCopied(ok?item.key:`${item.key}-error`)
                  }}>{copied===item.key?'Скопировано':copied===`${item.key}-error`?'Не удалось':'Скопировать'}</button>
                </div>)}
              </div>
            : <p>Команды для этой лекции не заданы.</p>}
        </details>
      </div>
      <div className="live-install-dialog-actions">
        <label className="live-install-mute">
          <input type="checkbox" checked={muted} onChange={event=>{
            const value=event.target.checked
            setMuted(value)
            setSetupReminderMuted(value)
          }}/>
          <span>Не напоминать в этой вкладке</span>
        </label>
        <button type="button" className="primary" data-autofocus onClick={onClose}>{ready&&installed?'Перейти к лекции':'Продолжить без запуска'}</button>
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
  const [setup,setSetup]=useState<LiveSetup|null>(null)
  const [weightSelection,setWeightSelectionState]=useState<L06WeightSelection>(readL06WeightSelection)
  const [l05Choice,setL05ChoiceState]=useState<L05Choice>(()=>index===4?readL05TemplateChoice():'author')
  const [l05Templates,setL05Templates]=useState<L05Templates|null>(null)
  const [l13Choice,setL13ChoiceState]=useState<L13Choice>(()=>index===12?readL13DdpmChoice():'author')
  const [l13Status,setL13Status]=useState<L13DdpmStatus|null>(null)
  const [l13Templates,setL13Templates]=useState<L13DdpmTemplates|null>(null)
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
  const [l05RunBlockedNotice,setL05RunBlockedNotice]=useState('')
  const [l13RunBlockedNotice,setL13RunBlockedNotice]=useState('')
  const [target,select]=useState<number>()
  const [activeCursor,setActiveCursor]=useState<EditorCursor|null>(null)
  const [storageWarning,setStorageWarning]=useState<number|null>(null)
  const [interrupting,setInterrupting]=useState(false)
  const [interruptNotice,setInterruptNotice]=useState('')
  const [busyElsewhere,setBusyElsewhere]=useState(false)
  const stop=useRef(false)
  const session=useRef(0)
  const updateLectureSetup=useCallback((nextInstalled:boolean,nextSetup:LectureSetupInfo)=>{
    setInstalled(nextInstalled)
    setSetup(normalizeLiveSetup(nextSetup))
  },[])
  const setWeightSelection=useCallback((next:L06WeightSelection)=>{
    setWeightSelectionState(next)
    writeL06WeightSelection(next)
  },[])
  const setL05Choice=useCallback((next:L05Choice)=>{
    if(index!==4)return
    setL05ChoiceState(next)
    setL05RunBlockedNotice('')
    writeL05TemplateChoice(next)
  },[index])
  const setL13Choice=useCallback((next:L13Choice)=>{
    if(index!==12)return
    setL13ChoiceState(next)
    setL13RunBlockedNotice('')
    writeL13DdpmChoice(next)
  },[index])
  const refreshL13Status=useCallback(()=>{
    if(index!==12)return
    api<unknown>('live/12/ddpm-analog')
      .then(data=>setL13Status(parseL13DdpmStatus(data)))
      .catch(()=>setL13Status(null))
  },[index])
  const editedWeightCells=[10,12].filter(id=>edits[id]!=null)
  const editedL05Cells=L05_TEMPLATE_CELLS.filter(id=>edits[id]!=null)
  const editedL13Cells=L13_DDPM_CELLS.filter(id=>edits[id]!=null)
  function adaptL06Code(cellId:number, raw:string) {
    if(index!==5||(cellId!==10&&cellId!==12)||!setup?.l06)return raw
    const target=l06SelectionTarget(weightSelection,setup)
    return target?raw.split('2layer.pt').join(target):raw
  }
  const l05ReserveSelected=index===4&&l05Choice==='reserve'
  const l05ReserveActive=l05ReserveSelected&&l05Templates!==null
  const l05ReserveUnavailable=l05ReserveSelected&&l05Templates===null&&cellsStatus==='ready'
  function adaptL05Code(cellId:number, raw:string) {
    if(index!==4||!l05ReserveActive||!l05Templates)return raw
    if(cellId!==15&&cellId!==16&&cellId!==19)return raw
    return l05Templates.codes[String(cellId) as '15'|'16'|'19']
  }
  const l13ReserveSelected=index===12&&l13Choice==='reserve'
  const l13ReserveActive=l13ReserveSelected&&Boolean(l13Status?.available)&&l13Templates!==null
  const l13ReserveUnavailable=l13ReserveSelected&&cellsStatus==='ready'&&(!l13Status?.available||l13Templates===null)
  function adaptL13Code(cellId:number, raw:string) {
    if(index!==12||!l13ReserveActive||!l13Templates)return raw
    if(cellId!==332&&cellId!==333&&cellId!==335)return raw
    return l13Templates.codes[String(cellId) as '332'|'333'|'335']
  }
  function adaptSelectedCode(cellId:number, raw:string) {
    return adaptL13Code(cellId,adaptL06Code(cellId,adaptL05Code(cellId,raw)))
  }
  const install=useLectureInstall(index,installDialogOpen,updateLectureSetup)
  useEffect(()=>{
    if(index===12&&!install.busy)refreshL13Status()
  },[index,install.busy,install.message,refreshL13Status])
  useEffect(()=>{
    const current=++session.current
    let active=true
    stop.current=true
    setEditState(prev=>prev.key===key?prev:{key,values:loadEdits(key)})
    load({}); annotate({}); explain({}); explainMarkdown({})
    setL05Templates(null)
    setL05ChoiceState(index===4?readL05TemplateChoice():'author')
    setL05RunBlockedNotice('')
    setL13Templates(null)
    setL13Status(null)
    setL13ChoiceState(index===12?readL13DdpmChoice():'author')
    setL13RunBlockedNotice('')
    setInstalled(true); setSetup(null); setCellsStatus('loading'); setBatchRun(false)
    setInstallDialogOpen(false); setInstallAutoPending(false)
    chooseLine(undefined); writeLog(''); show({}); status(''); fail(null); select(undefined); setActiveCursor(null); setStorageWarning(null)
    setInterrupting(false); setInterruptNotice(''); setBusyElsewhere(false)
    if(enabled){
      api<LiveCells>(`live/${index}/cells`)
        .then(data=>{
          if(!active||session.current!==current)return
          const missing=data.installed===false
          load(data.codes??{}); annotate(data.notes??{}); explain(data.explanations??{})
          setL05Templates(index===4?parseL05Templates(data.l05_templates):null)
          const l13=index===12?parseL13DdpmCells(data.l13_ddpm):null
          setL13Templates(l13?.templates??null)
          if(index===12)setL13Status(l13?.status??null)
          setInstalled(!missing)
          setSetup(normalizeLiveSetup(data.setup))
          setCellsStatus('ready')
          if(!setupReminderMuted()&&!setupReminderShown.has(lecture))setInstallAutoPending(true)
        })
        .catch(e=>{if(active&&session.current===current){setCellsStatus('error');fail({id:null,message:(e as Error).message,code:''})}})
      if(index===0||index>=3) api<{blocks:MarkdownBlocks}>(`course/${index}/markdown-explanations`)
        .then(({blocks})=>{if(active&&session.current===current)explainMarkdown(blocks??{})})
        .catch(e=>{if(active&&session.current===current&&index>=3)fail({id:null,message:(e as Error).message,code:''})})
    }
    return ()=>{active=false;stop.current=true;session.current++}
  },[enabled,index,chapter])
  useEffect(()=>{
    if(!installAutoPending||cellsStatus!=='ready')return
    if(installDialogOpen||setupReminderMuted()||setupReminderShown.has(lecture)){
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
    setupReminderShown.add(lecture)
    setInstallAutoPending(false)
    setInstallDialogOpen(true)
  },[installAutoPending,cellsStatus,lecture,installDialogOpen,dialogBlockTick])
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
    const baseFor=(n:number)=>adaptSelectedCode(n,original[n]??'')
    const changed=ids.filter(n=>{
      const value=editsRef.current[n]
      return value!=null&&value!==baseFor(n)
    })
    const list=changed.slice(0,12).map(n=>`№${n}`).join(', ')
    const changedText=changed.length
      ? `${changed.length} (${list}${changed.length>12?', …':''}) — будут выполнены ваши правки.`
      : 'нет.'
    const reserveNotes:string[]=[]
    if(index===4&&l05ReserveActive)reserveNotes.push('В лекции включён резерв ML Studio L05: №15, №16, №19 — используются шаблоны резерва (ручные правки приоритетнее).')
    if(index===12&&l13ReserveActive)reserveNotes.push('В лекции включён резерв ML Studio L13: №332, №333, №335 — используются локальные адаптации аналога (ручные правки приоритетнее).')
    const reserveText=reserveNotes.length?reserveNotes.join('\n\n')+'\n\n':''
    return confirm(
      `Запустить с начала лекции ${lecture}: ${ids.length} яч. (по №${id}) и очистить ядро Jupyter?\n\n`+
      `Изменённые ячейки: ${changedText}\n\n`+
      reserveText+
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
    if(l05ReserveUnavailable&&ids.some(n=>isL05TemplateCell(n)&&submittedEdits[n]==null)){
      setL05RunBlockedNotice(L05_RESERVE_UNAVAILABLE_MESSAGE)
      return
    }
    if(l05RunBlockedNotice)setL05RunBlockedNotice('')
    if(l13ReserveUnavailable&&ids.some(n=>isL13DdpmCell(n)&&submittedEdits[n]==null)){
      setL13RunBlockedNotice(L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE)
      return
    }
    if(l13RunBlockedNotice)setL13RunBlockedNotice('')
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
        const code=submittedEdits[n]??adaptSelectedCode(n,original[n])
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
  function openSetupDialog() {
    setInstallAutoPending(false)
    setupReminderShown.add(lecture)
    setInstallDialogOpen(true)
  }
  const l06ShortIssue=index===5&&setup?.l06?l06SelectionShortIssue(weightSelection,setup):null
  const l05ShortIssue=l05ReserveUnavailable?L05_RESERVE_UNAVAILABLE_MESSAGE:null
  const l13ShortIssue=l13ReserveUnavailable?L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE:null
  const setupIssue=[l06ShortIssue,l05ShortIssue,l13ShortIssue].filter(Boolean).join(' · ')||null
  const setupEvaluation=evaluateLectureSetup(index,installed,setup,cellsStatus==='ready',weightSelection,install.materials,l05ReserveSelected)
  const setupBannerText=setupBannerStatus(setupEvaluation,cellsStatus==='ready',installed,cellsStatus,setupIssue)
  const bar=<>
    <div className="live-install-hint live-setup-banner" role="note">
      <div className="live-setup-banner-copy">
        <b>Подготовка к лекции {lecture}</b>
        <span>{setupBannerText}</span>
        <span className="live-setup-venv-note">Библиотеки устанавливаются в виртуальное окружение <code>.venv-live</code>. Системный Python не меняется.</span>
      </div>
      <button type="button" className="secondary live-install-open" aria-haspopup="dialog" title="Выбрать библиотеки и материалы для установки" onClick={openSetupDialog}>Установить</button>
    </div>
    <div className="live-bar">
      <b>Python · Jupyter</b>
      <button className="secondary" disabled={!!progress||!installed||cellsStatus!=='ready'} onClick={()=>run()}><RotateCcw/> Сбросить ядро</button>
      <small>Локальное ядро {lecture} сохраняет переменные между разделами; запуск в другой лекции очистит ядро.
        Изменения сохраняются в этом браузере. Ctrl + Enter — запуск.</small>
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
      {!progress&&l05RunBlockedNotice&&<div className="live-busy-actions l05-run-blocked">
        <span className="l05-warning" role="alert">{l05RunBlockedNotice}</span>
        <button type="button" className="secondary live-setup-error-open" aria-haspopup="dialog" title="Выбрать библиотеки и материалы для установки" onClick={openSetupDialog}>Установить</button>
        <SetupVenvCompact/>
      </div>}
      {!progress&&l13RunBlockedNotice&&<div className="live-busy-actions l13-run-blocked">
        <span className="l05-warning" role="alert">{l13RunBlockedNotice}</span>
        <button type="button" className="secondary live-setup-error-open" aria-haspopup="dialog" title="Выбрать библиотеки и материалы для установки" onClick={openSetupDialog}>Установить</button>
        <SetupVenvCompact/>
      </div>}
    </div>
    <LectureSetupDialog
      index={index}
      lecture={lecture}
      open={installDialogOpen}
      onClose={()=>setInstallDialogOpen(false)}
      installed={installed}
      cellsStatus={cellsStatus}
      evaluation={setupEvaluation}
      setup={setup}
      install={install}
      weightSelection={weightSelection}
      onWeightSelectionChange={setWeightSelection}
      editedCells={editedWeightCells}
      l05TemplatesAvailable={l05Templates!==null}
      l05Selection={l05Choice}
      onL05SelectionChange={setL05Choice}
      l05ReserveSelected={l05ReserveSelected}
      editedL05Cells={editedL05Cells}
      l13Status={l13Status}
      l13Selection={l13Choice}
      onL13SelectionChange={setL13Choice}
      editedL13Cells={editedL13Cells}
    />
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
    const rawBase=original[id]??source
    const hasUserEdit=edits[id]!=null
    const base=adaptSelectedCode(id,rawBase)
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
    const edited=hasUserEdit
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
    const l06Info=setup?.l06
    const l06RelatedCell=index===5&&Boolean(l06Info)&&(id===10||id===12||id===14)
    const l06WeightCell=index===5&&Boolean(l06Info)&&(id===10||id===12)
    const l06IsAlternative=weightSelection.kind!=='author'
    const l06Target=l06RelatedCell?l06SelectionTarget(weightSelection,setup):null
    const l06Issue=l06RelatedCell?l06SelectionIssue(weightSelection,setup):null
    const l06AccText=l06RelatedCell?l06SelectionAccuracyText(weightSelection):null
    const l06CellNotice=l06RelatedCell&&<div className="l06-cell-note" role="note">
      <b>Выбранные веса L06: {l06SelectionLabel(weightSelection)}.</b>
      {l06AccText&&<span>{l06AccText}</span>}
      <span>После смены весов повторите №8 → №10 → №12 → №14; старые результаты не относятся к новому источнику.</span>
      {l06Issue&&<span className="l06-warning">{l06Issue}</span>}
      {l06WeightCell&&l06IsAlternative&&l06Target&&hasUserEdit&&<span className="l06-warning">Ваши правки в этой ячейке в приоритете: подстановка имени файла весов не применена. Чтобы применить выбранные веса, нажмите «Восстановить» — правки в этой ячейке будут заменены локальной основой.</span>}
      {l06WeightCell&&l06IsAlternative&&l06Target&&!hasUserEdit&&<span>В локальной версии №{id} литерал <code>2layer.pt</code> заменён на <code>{l06Target}</code>; авторский оригинал — ниже.</span>}
      {l06WeightCell&&!l06IsAlternative&&<span>Используются авторские веса 2layer.pt; альтернативу можно выбрать в шаге весов.</span>}
    </div>
    const l05WeightCell=index===4&&(id===15||id===16||id===19)
    const l05ReserveCell=l05WeightCell&&l05ReserveActive
    const l05UnavailableCell=l05WeightCell&&l05ReserveUnavailable
    const l10AttentionCell=index===9&&id===44
    const l10AttentionLink=index===9&&(id===53||id===54||id===55)
    const l13CellSelected=index===12&&isL13DdpmCell(id)
    const l13CellNotice=index===12&&id===332&&<L13DdpmCellPanel
      status={l13Status}
      selected={l13Choice}
      onSelect={setL13Choice}
      onOpenSetup={openSetupDialog}
      editedCells={editedL13Cells}
      templatesAvailable={l13Templates!==null}
    />
    const l13AdaptedNotice=l13CellSelected&&(l13ReserveActive||l13ReserveUnavailable)&&<div className="l13-ddpm-cell-note" role="note">
      {l13ReserveActive
        ? <><b>Резерв ML Studio L13 · №{id}.</b><span>Используется локальный адаптер аналога (не оригинальный архив МГУ); построчные пояснения относятся к авторскому коду. Ваши правки в этой ячейке приоритетнее.</span></>
        : <><b>Резерв ML Studio L13 · №{id} недоступен.</b><span className="l05-warning">{L13_DDPM_RESERVE_UNAVAILABLE_MESSAGE}</span></>}
    </div>
    const l05CellNotice=(l05ReserveCell||l05UnavailableCell)&&<div className="l05-cell-note" role="note">
      {l05ReserveCell
        ? <>
            <b>Веса L05: резерв ML Studio · шаблон №{id}.</b>
            <span>Это аналог кода для проверенного локального резерва; построчное объяснение относится к оригиналу лекции и может не совпадать с этим кодом.</span>
            {hasUserEdit
              ? <span className="l05-warning">Ваши правки в этой ячейке в приоритете: шаблон резерва не заменяет ваш текст. «Восстановить» вернёт шаблон резерва.</span>
              : <span>Используйте №15 → №16 → №19. Файлы весов не скачиваются и не меняются; выбор резерва ничего не запускает.</span>}
          </>
        : <>
            <b>Веса L05: ранее выбранный резерв ML Studio недоступен.</b>
            <span className="l05-warning">{L05_RESERVE_UNAVAILABLE_MESSAGE}</span>
            {hasUserEdit&&<span>Ваши правки в этой ячейке сохранены.</span>}
          </>}
    </div>
    const runErrorHasOutputAi=Boolean(result&&runError&&result.code===runError.code&&result.outputs.some(o=>!!o.text?.trim()&&(o.stderr||!result.ok)))
    const moduleNotFoundError=Boolean(runError&&runError.id===id&&(
      /ModuleNotFoundError\b|No module named/i.test(runError.message)
      ||(result&&result.code===runError.code&&result.outputs.some(o=>
        o.stderr&&/ModuleNotFoundError\b|No module named/i.test(o.text??'')))
    ))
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
      {l05ReserveCell&&<small className="live-help-edited">Аналог для резерва ML Studio: построчное объяснение относится к оригиналу лекции и может не совпадать с этим кодом.</small>}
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
      {l10AttentionCell&&<L10AttentionPanel/>}
      {l10AttentionLink&&<div className="l10-att-link-row"><L10AttentionLink/></div>}
      {l13CellNotice}
      {l13AdaptedNotice}
      {l06CellNotice}
      {l05CellNotice}
      {hintRow}
      {editor}
      {explanation}
      {enabled&&target===id&&progress&&<Running message={progress} log={log} stop={()=>{stop.current=true}} onInterrupt={interruptCurrent} interrupting={interrupting} notice={interruptNotice} allowStop={batchRun}/>}
      {enabled&&runError?.id===id&&<div className="live-run-error-wrap">
        <p className="live-error live-run-error">{runError.message}{runError.code&&runError.code!==code?' · сообщение относится к коду, отправленному при запуске; код изменён.':''}</p>
        {moduleNotFoundError&&<button type="button" className="secondary live-output-ai live-setup-error-open" aria-haspopup="dialog" title="Выбрать библиотеки и материалы для установки" onClick={openSetupDialog}>Установить</button>}
        {moduleNotFoundError&&<SetupVenvCompact/>}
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
      {(base!==source||edited||(l06WeightCell&&l06IsAlternative))&&<details className="live-original-code" open={base!==source}>
        <summary>{base!==source?'Оригинал кода лекции':'Исходный код лекции'}</summary>
        <pre className="live-original-source">{source}</pre>
      </details>}
    </div>
  }
  return {enabled,loading:enabled&&cellsStatus==='loading',bar,cell,markdownBlock}
}
