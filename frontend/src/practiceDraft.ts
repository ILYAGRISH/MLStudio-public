import type { ComparisonSettings, Config, Dataset, TableConfig, Tuning } from './api'
import { rememberPracticeDataset, rememberPracticeSettings } from './practiceContext'

export type DraftSlot = 'main' | 'tree'
export type DraftModes = { comparison?: ComparisonSettings; tuning?: Tuning }

export type LoadedDraft = {
  config: TableConfig
  modes: DraftModes
  updated: number
  transfer?: Config
}

type StoredDraft = LoadedDraft & {
  version: 2
  dataset: string
  slot: DraftSlot
  writer?: string
  baseUpdated?: number
}

const PREFIX = 'ml-studio:practice-draft:v2:'
const ACTIVE_PREFIX = 'ml-studio:practice-active:v2:'
const TAB_KEY = 'ml-studio:practice-tab'
const estimators = ['baseline', 'linear', 'tree', 'forest', 'boost']

const key = (slot: DraftSlot, dataset: string) => `${PREFIX}${slot}:${dataset}`
const tabPrefix = (tab: string) => `${PREFIX}tab:${tab}:`
const tabKey = (tab: string, slot: DraftSlot, dataset: string) =>
  `${tabPrefix(tab)}${slot}:${dataset}`

function tabId(): string {
  try {
    let id = sessionStorage.getItem(TAB_KEY)
    if (!id) {
      id = Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10)
      sessionStorage.setItem(TAB_KEY, id)
    }
    return id
  } catch {
    return 'tab'
  }
}

function storageFor(remember: boolean): Storage | undefined {
  try {
    return remember ? localStorage : sessionStorage
  } catch {
    return undefined
  }
}

// Last shared timestamp this tab has seen for a draft key. Used to avoid
// silently overwriting edits made by another tab in remembered mode.
const seen = new Map<string, number>()
const conflicts = new Set<string>()

const conflictKey = (dataset: string, slot: DraftSlot) => `${slot}:${dataset}`

export function draftConflict(dataset: string, slot: DraftSlot) {
  return conflicts.has(conflictKey(dataset, slot))
}

const validComparison = (value: unknown): value is ComparisonSettings => {
  if (!value || typeof value !== 'object') return false
  const item = value as Record<string, unknown>
  return (
    typeof item.metric === 'string' &&
    ['f1', 'accuracy', 'mae', 'rmse'].includes(item.metric) &&
    typeof item.folds === 'number' &&
    Number.isInteger(item.folds) &&
    item.folds >= 2 &&
    item.folds <= 10
  )
}

const validTuning = (value: unknown): value is Tuning => {
  if (!validComparison(value)) return false
  const item = value as unknown as Record<string, unknown>
  return (
    typeof item.method === 'string' &&
    ['grid', 'random', 'optuna'].includes(item.method) &&
    typeof item.trials === 'number' &&
    Number.isFinite(item.trials) &&
    item.trials >= 1 &&
    typeof item.timeout === 'number' &&
    Number.isFinite(item.timeout) &&
    item.timeout >= 1
  )
}

const validConfig = (value: unknown, ds: Dataset): value is TableConfig => {
  if (!value || typeof value !== 'object') return false
  const config = value as Record<string, unknown>
  if (config.version !== 2 || config.algorithm !== 'table') return false
  if (config.dataset !== ds.id) return false
  if (config.task !== 'classification' && config.task !== 'regression') return false
  if (typeof config.target !== 'string' || !ds.columns.includes(config.target)) return false
  if (!Array.isArray(config.features) || !config.features.every((item) => typeof item === 'string'))
    return false
  if (config.features.some((item) => !ds.columns.includes(item) || item === config.target)) return false
  if (new Set(config.features).size !== config.features.length) return false
  if (
    !Array.isArray(config.categorical) ||
    !config.categorical.every(
      (item) => typeof item === 'string' && (config.features as string[]).includes(item),
    )
  )
    return false
  if (typeof config.estimator !== 'string' || !estimators.includes(config.estimator)) return false
  if (typeof config.impute !== 'string' || !['median', 'mean', 'most_frequent'].includes(config.impute))
    return false
  if (
    typeof config.category_impute !== 'string' ||
    !['most_frequent', 'constant'].includes(config.category_impute)
  )
    return false
  if (typeof config.scale !== 'boolean') return false
  if (typeof config.depth !== 'number' || !Number.isFinite(config.depth)) return false
  if (typeof config.test !== 'number' || !Number.isFinite(config.test) || config.test < 10 || config.test > 50)
    return false
  if (typeof config.seed !== 'number' || !Number.isFinite(config.seed)) return false
  if (config.top_k !== undefined && typeof config.top_k !== 'number') return false
  if (config.interactions !== undefined && typeof config.interactions !== 'boolean') return false
  if (config.comparison && !validComparison(config.comparison)) return false
  if (config.tuning && !validTuning(config.tuning)) return false
  if (config.comparison && config.tuning) return false
  return true
}

const modesFrom = (value: unknown, config: TableConfig): DraftModes => {
  const raw = value && typeof value === 'object' ? (value as Record<string, unknown>) : {}
  const modes: DraftModes = {}
  if (validComparison(raw.comparison)) modes.comparison = raw.comparison
  if (validTuning(raw.tuning)) modes.tuning = raw.tuning
  if (config.comparison) modes.comparison = config.comparison
  if (config.tuning) modes.tuning = config.tuning
  return modes
}

const readRaw = (storage: Storage | undefined, storageKey: string): Partial<StoredDraft> | undefined => {
  if (!storage) return undefined
  try {
    const raw = storage.getItem(storageKey)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as unknown
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return undefined
    return parsed as Partial<StoredDraft>
  } catch {
    return undefined
  }
}

const writeRaw = (storage: Storage | undefined, storageKey: string, value: unknown) => {
  if (!storage) return false
  try {
    storage.setItem(storageKey, JSON.stringify(value))
    return true
  } catch {
    return false
  }
}

const sameDraftContent = (left: Partial<StoredDraft>, right: StoredDraft) =>
  JSON.stringify({
    config: left.config,
    modes: left.modes ?? {},
    transfer: left.transfer ?? null,
  }) ===
  JSON.stringify({
    config: right.config,
    modes: right.modes,
    transfer: right.transfer ?? null,
  })

const readCurrentDraft = (dataset: string, slot: DraftSlot): Partial<StoredDraft> | undefined => {
  const remember = rememberPracticeSettings()
  const storage = storageFor(remember)
  if (!storage) return undefined
  if (remember) {
    const override = readRaw(storage, tabKey(tabId(), slot, dataset))
    if (override) return override
  }
  return readRaw(storage, key(slot, dataset))
}

export function isTableConfigForDataset(value: unknown, ds: Dataset): value is TableConfig {
  return validConfig(value, ds)
}

export function sanitizeModes(value: unknown, config: TableConfig): DraftModes {
  return modesFrom(value, config)
}

export function activeSlot(dataset: string): DraftSlot {
  try {
    const remember = rememberPracticeSettings()
    const storage = storageFor(remember)
    return storage?.getItem(ACTIVE_PREFIX + dataset) === 'tree' ? 'tree' : 'main'
  } catch {
    return 'main'
  }
}

export function setActiveSlot(dataset: string, slot: DraftSlot) {
  try {
    const storage = storageFor(rememberPracticeSettings())
    storage?.setItem(ACTIVE_PREFIX + dataset, slot)
  } catch {
    // storage may be unavailable
  }
}

export function loadDraft(ds: Dataset, slot: DraftSlot): LoadedDraft | undefined {
  const remember = rememberPracticeSettings()
  const storage = storageFor(remember)
  if (!storage) return undefined
  let parsed: Partial<StoredDraft> | undefined
  if (remember) {
    parsed = readRaw(storage, tabKey(tabId(), slot, ds.id))
    if (parsed && !validConfig(parsed.config, ds)) {
      try {
        storage.removeItem(tabKey(tabId(), slot, ds.id))
      } catch {
        // ignore
      }
      parsed = undefined
    }
    if (parsed) {
      seen.set(conflictKey(ds.id, slot), typeof parsed.baseUpdated === 'number' ? parsed.baseUpdated : 0)
      conflicts.add(conflictKey(ds.id, slot))
    }
  }
  if (!parsed) {
    const baseKey = key(slot, ds.id)
    parsed = readRaw(storage, baseKey)
    if (parsed && !validConfig(parsed.config, ds)) {
      try {
        storage.removeItem(baseKey)
      } catch {
        // ignore
      }
      parsed = undefined
    }
    if (parsed) {
      if (remember) seen.set(conflictKey(ds.id, slot), typeof parsed.updated === 'number' ? parsed.updated : 0)
      conflicts.delete(conflictKey(ds.id, slot))
    }
  }
  if (!parsed) return undefined
  const config = parsed.config as TableConfig
  const transfer =
    parsed.transfer && typeof parsed.transfer === 'object' && parsed.transfer.algorithm === 'tree'
      ? parsed.transfer
      : undefined
  return {
    config,
    modes: modesFrom(parsed.modes, config),
    updated: typeof parsed.updated === 'number' ? parsed.updated : 0,
    ...(transfer ? { transfer } : {}),
  }
}

export function saveDraft(
  config: TableConfig,
  slot: DraftSlot,
  modes: DraftModes,
  transfer?: Config | null,
) {
  if (config.algorithm !== 'table') return
  const remember = rememberPracticeSettings()
  const storage = storageFor(remember)
  if (!storage) return
  try {
    let storedTransfer: Config | undefined
    if (transfer === null) storedTransfer = undefined
    else if (transfer !== undefined) storedTransfer = transfer
    else {
      const previous = readCurrentDraft(config.dataset, slot)
      if (previous?.transfer && typeof previous.transfer === 'object' && previous.transfer.algorithm === 'tree')
        storedTransfer = previous.transfer as Config
    }
    const baseKey = key(slot, config.dataset)
    const stored: StoredDraft = {
      version: 2,
      dataset: config.dataset,
      slot,
      updated: Date.now(),
      config,
      modes,
      ...(storedTransfer ? { transfer: storedTransfer } : {}),
    }
    if (!remember) {
      storage.setItem(baseKey, JSON.stringify(stored))
      setActiveSlot(config.dataset, slot)
      rememberPracticeDataset(config.dataset)
      return
    }
    const tab = tabId()
    const marker = conflictKey(config.dataset, slot)
    const base = readRaw(storage, baseKey)
    const lastSeen = seen.get(marker)
    const foreignNewer =
      !!base &&
      base.writer !== tab &&
      (lastSeen === undefined ||
        (typeof base.updated === 'number' && base.updated > lastSeen) ||
        (lastSeen === 0 && typeof base.updated === 'number' && base.updated > 0))
    if (foreignNewer && base && !sameDraftContent(base, stored)) {
      // Keep both versions: shared remembered draft stays untouched, this tab
      // continues in its own override slot and can be revisited after F5.
      const override: StoredDraft = { ...stored, writer: tab, baseUpdated: lastSeen ?? 0 }
      writeRaw(storage, tabKey(tab, slot, config.dataset), override)
      conflicts.add(marker)
      try {
        window.dispatchEvent(
          new CustomEvent('ml-studio:practice-conflict', {
            detail: { dataset: config.dataset, slot, updated: base.updated },
          }),
        )
      } catch {
        // ignore unavailable CustomEvent
      }
      return
    }
    const shared: StoredDraft = { ...stored, writer: tab }
    storage.setItem(baseKey, JSON.stringify(shared))
    try {
      storage.removeItem(tabKey(tab, slot, config.dataset))
    } catch {
      // ignore
    }
    seen.set(marker, shared.updated)
    conflicts.delete(marker)
    setActiveSlot(config.dataset, slot)
    rememberPracticeDataset(config.dataset)
  } catch {
    // quota or restricted storage must not break the form
  }
}

export function clearDraft(dataset: string, slot: DraftSlot) {
  const remember = rememberPracticeSettings()
  const storage = storageFor(remember)
  const targets = [key(slot, dataset)]
  if (remember) targets.push(tabKey(tabId(), slot, dataset))
  for (const storageKey of targets) {
    try {
      storage?.removeItem(storageKey)
    } catch {
      // ignore unavailable storage
    }
  }
  conflicts.delete(conflictKey(dataset, slot))
}

export function clearDraftTransfer(dataset: string, slot: DraftSlot) {
  const remember = rememberPracticeSettings()
  const storage = storageFor(remember)
  if (!storage) return
  const keys = [key(slot, dataset)]
  if (remember) keys.push(tabKey(tabId(), slot, dataset))
  for (const storageKey of keys) {
    const parsed = readRaw(storage, storageKey)
    if (!parsed || !parsed.config) continue
    try {
      delete parsed.transfer
      storage.setItem(storageKey, JSON.stringify(parsed))
    } catch {
      // ignore unavailable storage
    }
  }
}

export function clearDrafts(dataset: string) {
  clearDraft(dataset, 'main')
  clearDraft(dataset, 'tree')
  setActiveSlot(dataset, 'main')
}

function ourKeys(storage: Storage, prefix: string): string[] {
  const keys: string[] = []
  try {
    for (let index = 0; index < storage.length; index += 1) {
      const name = storage.key(index)
      if (name && (name.startsWith(prefix) || name.startsWith(ACTIVE_PREFIX))) keys.push(name)
    }
  } catch {
    // ignore
  }
  return keys
}

/**
 * Turn on remembered settings for this tab without mixing storages:
 * copy only our session drafts into localStorage, then remove our session keys.
 * If localStorage already has a newer draft for the same table/slot, it is kept
 * and the session draft is stored as this tab's override instead of overwriting.
 */
export function mirrorSessionDrafts() {
  const local = storageFor(true)
  const session = storageFor(false)
  if (!local || !session) return
  try {
    const tab = tabId()
    for (const name of ourKeys(session, PREFIX)) {
      const value = readRaw(session, name)
      if (!value || !value.config || !value.dataset || !value.slot) continue
      const baseKey = key(value.slot as DraftSlot, value.dataset)
      const suffix = name.slice(PREFIX.length)
      const isTabKey = suffix.startsWith('tab:')
      const localBase = readRaw(local, baseKey)
      if (!localBase || (typeof localBase.updated === 'number' && typeof value.updated === 'number' && localBase.updated <= value.updated)) {
        writeRaw(local, baseKey, { ...value, writer: tab })
      } else if (!sameDraftContent(localBase, value as StoredDraft)) {
        writeRaw(local, isTabKey ? name : tabKey(tab, value.slot as DraftSlot, value.dataset), {
          ...value,
          writer: tab,
          baseUpdated: typeof localBase.updated === 'number' ? localBase.updated : 0,
        })
        conflicts.add(conflictKey(value.dataset, value.slot as DraftSlot))
      }
      session.removeItem(name)
    }
    for (const name of ourKeys(session, ACTIVE_PREFIX)) {
      const value = session.getItem(name)
      if (value !== null && local.getItem(name) === null) local.setItem(name, value)
      session.removeItem(name)
    }
  } catch {
    // ignore unavailable storage
  }
}

/**
 * Turn off remembered settings: keep this tab's latest drafts in sessionStorage
 * for F5/back, then remove only our draft keys from localStorage.
 */
export function clearRememberedDrafts() {
  const local = storageFor(true)
  const session = storageFor(false)
  if (!local) return
  try {
    const tab = tabId()
    if (session) {
      const keys = ourKeys(local, PREFIX)
      const sharedByDataset = new Map<string, Partial<StoredDraft>>()
      for (const name of keys) {
        const value = readRaw(local, name)
        if (!value || !value.config || !value.dataset || !value.slot) continue
        const isThisTab = name.startsWith(tabPrefix(tab))
        if (name.startsWith(PREFIX + 'tab:') && !isThisTab) continue
        const baseKey = key(value.slot as DraftSlot, value.dataset)
        if (isThisTab) {
          writeRaw(session, baseKey, { ...value, writer: undefined, baseUpdated: undefined })
        } else {
          const existing = session.getItem(baseKey)
          const current = existing ? readRaw(session, baseKey) : undefined
          if (!current || (typeof value.updated === 'number' && typeof current.updated === 'number' && value.updated >= current.updated)) {
            sharedByDataset.set(baseKey, value)
          }
        }
      }
      for (const [baseKey, value] of sharedByDataset) {
        if (!session.getItem(baseKey)) writeRaw(session, key(value.slot as DraftSlot, value.dataset!), value)
      }
      for (const name of ourKeys(local, ACTIVE_PREFIX)) {
        const value = local.getItem(name)
        if (value !== null && session.getItem(name) === null) session.setItem(name, value)
      }
    }
    // Clear only our draft/active keys in localStorage, never foreign app data.
    for (const name of ourKeys(local, PREFIX)) local.removeItem(name)
    for (const name of ourKeys(local, ACTIVE_PREFIX)) local.removeItem(name)
    conflicts.clear()
  } catch {
    // ignore unavailable storage
  }
}

export function availableDraft(ds: Dataset): { slot: DraftSlot; draft: LoadedDraft } | undefined {
  const preferred = activeSlot(ds.id)
  if (preferred === 'tree') {
    const tree = loadDraft(ds, 'tree')
    if (tree) return { slot: 'tree', draft: tree }
  }
  const main = loadDraft(ds, 'main')
  if (main) return { slot: 'main', draft: main }
  if (preferred !== 'tree') {
    const tree = loadDraft(ds, 'tree')
    if (tree) return { slot: 'tree', draft: tree }
  }
  return undefined
}

export function latestDraft(datasets: Dataset[]): { dataset: string; slot: DraftSlot; draft: LoadedDraft } | undefined {
  try {
    const remember = rememberPracticeSettings()
    const storage = storageFor(remember)
    if (!storage) return undefined
    const tab = tabId()
    const ids = new Set<string>()
    const keys: string[] = []
    for (let index = 0; index < storage.length; index += 1) {
      const name = storage.key(index)
      if (!name || !name.startsWith(PREFIX)) continue
      if (remember && name.startsWith(PREFIX + 'tab:') && !name.startsWith(tabPrefix(tab))) continue
      keys.push(name)
    }
    for (const name of keys) {
      const value = readRaw(storage, name)
      if (typeof value?.dataset === 'string') ids.add(value.dataset)
    }
    let best: { dataset: string; slot: DraftSlot; draft: LoadedDraft } | undefined
    for (const id of ids) {
      const ds = datasets.find((item) => item.id === id)
      if (!ds) continue
      const preferred = activeSlot(id)
      let slot: DraftSlot = preferred
      let draft = loadDraft(ds, slot)
      if (!draft && slot !== 'main') {
        slot = 'main'
        draft = loadDraft(ds, slot)
      }
      if (!draft && preferred === 'main') {
        slot = 'tree'
        draft = loadDraft(ds, slot)
      }
      if (!draft) continue
      if (!best || draft.updated > best.draft.updated) best = { dataset: id, slot, draft }
    }
    return best
  } catch {
    return undefined
  }
}
