import { createContext, useContext, useMemo, useRef, useState, type ReactNode } from 'react'
import type { DraftContextItem } from './aiContext'

export type AiDraftRequest = {
  kind: 'draft'
  lecture: number
  chapter: number
  cell: number | null
  line?: number | null
  draft: string
  question?: string
  context?: DraftContextItem[]
  focusEnd?: boolean
  action?: string
}

export type AiNoticeRequest = {
  kind: 'notice'
  lecture: number
  chapter: number
  cell: number | null
  message: string
}

export type AiBridgeRequest = AiDraftRequest | AiNoticeRequest

export type AiBridgeValue = {
  enabled: boolean
  setEnabled: (value: boolean) => void
  request: (request: AiBridgeRequest) => void
  setHandler: (handler: ((request: AiBridgeRequest) => void) | null) => void
}

const AiBridgeContext = createContext<AiBridgeValue | null>(null)

export function AiBridgeProvider({ children }: { children: ReactNode }) {
  const [enabled, setEnabled] = useState(false)
  const handlerRef = useRef<((request: AiBridgeRequest) => void) | null>(null)
  const value = useMemo<AiBridgeValue>(
    () => ({
      enabled,
      setEnabled,
      request: (request) => handlerRef.current?.(request),
      setHandler: (handler) => {
        handlerRef.current = handler
      },
    }),
    [enabled],
  )
  return <AiBridgeContext.Provider value={value}>{children}</AiBridgeContext.Provider>
}

export function useAiBridge() {
  return useContext(AiBridgeContext)
}
