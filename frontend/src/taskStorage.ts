import type { Dataset, Model, TableConfig } from './api'
import type { DraftModes, DraftSlot } from './practiceDraft'
import { isTableConfigForDataset, sanitizeModes } from './practiceDraft'

const RUN_PREFIX = 'ml-studio:practice-run:v2:'
const TASK_WORK_PREFIX = 'ml-studio:practice-task-work:v2:'
const COPY_PREFIX = 'ml-studio:practice-copy:v2:'
const JOB_TASK_PREFIX = 'ml-studio:practice-job-task:v2:'

export type RunScope =
  | { kind: 'dataset'; dataset: string; slot: DraftSlot }
  | { kind: 'task'; taskId: string }
  | { kind: 'copy'; modelId: string }

export function runScopeKey(scope: RunScope) {
  if (scope.kind === 'dataset') return `dataset:${scope.slot}:${scope.dataset}`
  if (scope.kind === 'task') return `task:${scope.taskId}`
  return `copy:${scope.modelId}`
}

export type StoredRunRef = { run_id: string; config: TableConfig; savedAt: number }

export function rememberRunRef(scope: RunScope, runId: string, config: TableConfig) {
  try {
    const stored: StoredRunRef = { run_id: runId, config, savedAt: Date.now() }
    sessionStorage.setItem(RUN_PREFIX + runScopeKey(scope), JSON.stringify(stored))
  } catch {
    // sessionStorage may be unavailable
  }
}

export function readRunRef(scope: RunScope): StoredRunRef | undefined {
  try {
    const raw = sessionStorage.getItem(RUN_PREFIX + runScopeKey(scope))
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Partial<StoredRunRef>
    if (typeof parsed.run_id !== 'string' || !parsed.run_id) return undefined
    return {
      run_id: parsed.run_id,
      config: (parsed.config ?? {}) as TableConfig,
      savedAt: typeof parsed.savedAt === 'number' ? parsed.savedAt : 0,
    }
  } catch {
    return undefined
  }
}

export function clearRunRef(scope: RunScope) {
  try {
    sessionStorage.removeItem(RUN_PREFIX + runScopeKey(scope))
  } catch {
    // ignore
  }
}

export type TaskWork = { name: string; config: TableConfig; modes: DraftModes; revision: number; updated: number }

export type LoadedTaskWork = {
  name: string
  config: TableConfig
  modes: DraftModes
  revision: number
  stale: boolean
}

export function saveTaskWork(taskId: string, revision: number, name: string, config: TableConfig, modes: DraftModes) {
  try {
    const stored: TaskWork = { name, config, modes, revision, updated: Date.now() }
    sessionStorage.setItem(TASK_WORK_PREFIX + taskId, JSON.stringify(stored))
  } catch {
    // ignore quota/storage errors
  }
}

export function loadTaskWork(
  taskId: string,
  revision: number,
  ds: Dataset,
): LoadedTaskWork | undefined {
  try {
    const raw = sessionStorage.getItem(TASK_WORK_PREFIX + taskId)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Partial<TaskWork>
    if (!isTableConfigForDataset(parsed.config, ds)) {
      sessionStorage.removeItem(TASK_WORK_PREFIX + taskId)
      return undefined
    }
    const storedRevision = typeof parsed.revision === 'number' ? parsed.revision : 0
    return {
      name: typeof parsed.name === 'string' && parsed.name.trim() ? parsed.name : '',
      config: parsed.config,
      modes: sanitizeModes(parsed.modes, parsed.config),
      revision: storedRevision,
      stale: storedRevision !== revision,
    }
  } catch {
    return undefined
  }
}

export function clearTaskWork(taskId: string) {
  try {
    sessionStorage.removeItem(TASK_WORK_PREFIX + taskId)
  } catch {
    // ignore
  }
}

export type CopyDraft = { config: TableConfig; modes: DraftModes; updated: number }

export function saveCopyDraft(modelId: string, config: TableConfig, modes: DraftModes) {
  try {
    const stored: CopyDraft = { config, modes, updated: Date.now() }
    sessionStorage.setItem(COPY_PREFIX + modelId, JSON.stringify(stored))
  } catch {
    // ignore
  }
}

export function loadCopyDraft(modelId: string, ds: Dataset): { config: TableConfig; modes: DraftModes } | undefined {
  try {
    const raw = sessionStorage.getItem(COPY_PREFIX + modelId)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Partial<CopyDraft>
    if (!isTableConfigForDataset(parsed.config, ds)) {
      sessionStorage.removeItem(COPY_PREFIX + modelId)
      return undefined
    }
    return { config: parsed.config, modes: sanitizeModes(parsed.modes, parsed.config) }
  } catch {
    return undefined
  }
}

export function clearCopyDraft(modelId: string) {
  try {
    sessionStorage.removeItem(COPY_PREFIX + modelId)
  } catch {
    // ignore
  }
}

export function rememberJobTask(jobId: string, taskId: string) {
  try {
    sessionStorage.setItem(JOB_TASK_PREFIX + jobId, taskId)
  } catch {
    // ignore
  }
}

export function jobTaskId(jobId: string): string | undefined {
  try {
    return sessionStorage.getItem(JOB_TASK_PREFIX + jobId) || undefined
  } catch {
    return undefined
  }
}

/** Copy a saved table model configuration into an independent editable draft. */
export function copyModelDraft(model: Model, ds: Dataset): { config: TableConfig; modes: DraftModes } | undefined {
  const cfg = model.config
  if (cfg.algorithm !== 'table') return undefined
  if (!isTableConfigForDataset(cfg, ds)) return undefined
  const clone: TableConfig = {
    ...cfg,
    features: [...cfg.features],
    categorical: [...cfg.categorical],
    comparison: cfg.comparison ? { ...cfg.comparison } : cfg.comparison,
    tuning: cfg.tuning ? { ...cfg.tuning } : cfg.tuning,
  }
  return { config: clone, modes: sanitizeModes({}, clone) }
}
