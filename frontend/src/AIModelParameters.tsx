import { useId, useState } from 'react'
import { CircleAlert, Info, Sparkles, TriangleAlert } from 'lucide-react'
import {
  budgetSnapshot, formatPercent, formatTokens, parseDraft, recommendBudget,
  type ModelBudgetProfile, type ModelBudgetRevision,
} from './aiModelBudget'
import './aiModelParameters.css'

export { modelIssue } from './aiModelBudget'

function InfoTip({ label, children }: { label: string; children: string }) {
  const id = useId()
  const [open, setOpen] = useState(false)
  return <span className="aimp-tip" onMouseEnter={()=>setOpen(true)} onMouseLeave={()=>setOpen(false)}>
    <button type="button" aria-label={`Подсказка: ${label}`} aria-describedby={id}
      onClick={()=>setOpen(true)} onFocus={()=>setOpen(true)} onBlur={()=>setOpen(false)}
      onKeyDown={event=>{
        if (event.key==='Escape' && open) {
          event.preventDefault()
          event.stopPropagation()
          setOpen(false)
        }
      }}><Info size={15}/></button>
    <span role="tooltip" id={id} hidden={!open}>{children}</span>
  </span>
}

type NumericFieldProps = {
  label: string
  tip: string
  value: number
  invalid: boolean
  decimal?: boolean
  change: (value: number) => void
}

function NumericField({ label, tip, value, invalid, decimal=false, change }: NumericFieldProps) {
  const id = useId()
  const [draft, setDraft] = useState<{text:string; value:number}>()
  const formatted = Number.isFinite(value) ? String(value).replace('.', ',') : ''
  return <div className={decimal?'aimp-temp':'aimp-field'}>
    <div className="aimp-label">
      <label htmlFor={id}>{label}</label>
      <InfoTip label={label}>{tip}</InfoTip>
    </div>
    <div className="aimp-input-wrap">
      <input id={id} type="text" inputMode={decimal?'decimal':'numeric'} autoComplete="off"
        value={draft&&Object.is(value,draft.value)?draft.text:formatted} aria-invalid={invalid||undefined} maxLength={12}
        onBlur={()=>setDraft(undefined)}
        onChange={event=>{
          const next = parseDraft(event.target.value, decimal)
          if (!next) return
          setDraft(next)
          change(next.value)
        }}/>
      {!decimal&&<span>токенов</span>}
    </div>
  </div>
}

type Props = { profile: ModelBudgetProfile; revise: (values: ModelBudgetRevision) => void }

export function AIModelParameters({ profile, revise }: Props) {
  const snapshot = budgetSnapshot(profile)
  const sliderValue = Number.isFinite(profile.temperature) ? Math.min(2, Math.max(0, profile.temperature)) : 0
  const plan = recommendBudget(profile)
  const portions = [
    { name:'Ввод', amount:snapshot.input, share:snapshot.inputShare },
    { name:'Ответ', amount:snapshot.response, share:snapshot.responseShare },
  ]
  return <section className="aimp" aria-label="Параметры модели">
    <div className="aimp-head">
      <strong title={profile.name}>{profile.name.trim() || 'Без названия'}</strong>
      <span title={profile.model}>{profile.model.trim() || 'Модель не выбрана'}</span>
    </div>
    <div>
      <NumericField label="Температура" decimal value={profile.temperature} invalid={snapshot.temperatureInvalid}
        tip="При низкой температуре ответы предсказуемее, при высокой — разнообразнее. Для разбора кода попробуйте 0,3."
        change={temperature=>revise({temperature})}/>
      <div className="aimp-slider-row">
        <span>0 · Точнее</span>
        <input type="range" min={0} max={2} step={0.01} value={sliderValue} aria-label="Температура от 0 до 2"
          style={{background:`linear-gradient(90deg, var(--violet) ${sliderValue*50}%, #e6e3f5 0)`}}
          onChange={event=>revise({temperature:event.target.valueAsNumber})}/>
        <span>Творчески · 2</span>
      </div>
    </div>
    <div className="aimp-tokens">
      <NumericField label="Окно контекста" value={profile.context_tokens} invalid={snapshot.windowInvalid}
        tip="Общий лимит для вопроса, инструкции, истории, материалов и ответа. Укажите от 512 до 131 072 токенов в пределах возможностей сервера."
        change={context_tokens=>revise({context_tokens})}/>
      <NumericField label="Лимит ответа" value={profile.max_tokens} invalid={snapshot.responseInvalid}
        tip="На ответ резервируется от 64 до 8 192 токенов. Чем больше резерв, тем меньше места останется для вопроса и материалов."
        change={max_tokens=>revise({max_tokens})}/>
    </div>
    <div className="aimp-budget" aria-live="polite">
      <div className="aimp-bar" aria-hidden="true">
        {portions.map(({name,share})=><span key={name} style={{width:`${share*100}%`}}/>)}
      </div>
      <div className="aimp-legend">
        {portions.map(({name,amount,share})=><div key={name}>
          {name} <strong>{snapshot.hasBasis?`${formatTokens(amount)} ток.`:'—'}</strong>
          {snapshot.hasBasis&&<span>· {formatPercent(share)}</span>}
        </div>)}
      </div>
      {snapshot.issue&&<div className="aimp-alert error" role="alert">
        <CircleAlert size={16}/>{snapshot.issue}
      </div>}
      {snapshot.tight&&<div className="aimp-alert" role="status">
        <TriangleAlert size={16}/>
        <span>Мало места для вопроса. Уменьшите лимит ответа до <b>{formatTokens(plan.max_tokens)}</b> токенов.</span>
      </div>}
    </div>
    <div className="aimp-recommendation">
      <button className="ai-text-action" onClick={()=>revise(plan)}>
        <Sparkles size={16}/>Рекомендуемые значения
      </button>
      <small>Температура 0,3 · ответ до {formatTokens(plan.max_tokens)} ток.
        {snapshot.windowInvalid&&` · окно ${formatTokens(plan.context_tokens)} ток.`}
      </small>
    </div>
  </section>
}
