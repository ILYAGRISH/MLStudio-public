import { lazy, Suspense, useState } from 'react'
import { CircleHelp } from 'lucide-react'

const QuickTerm = lazy(() => import('./QuickTerm'))

export function TermHelp({ id, label }: { id: string; label: string }) {
  const [open, show] = useState(false)
  return (
    <>
      <button
        className="term-help"
        aria-haspopup="dialog"
        title={'Что такое ' + label + '?'}
        onClick={() => show(true)}
      >
        {label}
        <CircleHelp size={13} />
      </button>
      {open && (
        <Suspense fallback="…">
          <QuickTerm id={id} close={() => show(false)} />
        </Suspense>
      )}
    </>
  )
}
