import { useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { ArrowRight, X } from 'lucide-react'
import { terms, termPath } from './terms'

export default function QuickTerm({ id, close }: { id: string; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const term = terms.find((t) => t.id === id)
  useEffect(() => {
    dialog.current?.showModal()
  }, [])
  if (!term) return null
  return createPortal(
    <dialog ref={dialog} onClose={close} aria-label={term.title}>
      <div className="row spread">
        <h2 className="grow">{term.title}</h2>
        <button className="icon" aria-label="Закрыть" onClick={() => dialog.current?.close()}>
          <X size={18} />
        </button>
      </div>
      <small>{term.alias}</small>
      <p>{term.definition}</p>
      <p>
        <b>Пример.</b> {term.example}
      </p>
      <a className="link" href={termPath + id} target="_blank" rel="noreferrer">
        Справочник в новой вкладке <ArrowRight size={15} />
      </a>
    </dialog>,
    document.body,
  )
}
