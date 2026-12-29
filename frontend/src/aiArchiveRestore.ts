// AI-06.1: pure helpers for explicitly continuing a dialog from the local archive.
// Reading or viewing an archive dialog never calls these; only an explicit continue does.
import {
  CONTEXT_MAX_CONTENT_CHARS,
  CONTEXT_MAX_ITEMS,
  CONTEXT_MAX_TOTAL_CHARS,
  buildHistoryPairs,
  type DraftContextItem,
  type HistoryPair,
} from './aiContext'
import type { ArchiveDetail } from './aiArchive'
import type { SelectionPlace } from './lectureSelection'

// Explicit mirror of the backend chat limits (see backend/ai_settings.py).
export const ARCHIVE_MAX_MESSAGES = 40
export const ARCHIVE_MAX_MESSAGE_CHARS = 8000
export const ARCHIVE_MAX_TOTAL_CHARS = 24000

export type ArchiveProfileRef = { id: string; identity: string; mode: 'local' | 'cloud' }

export type ArchiveRestoredMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  place?: SelectionPlace
  status?: 'done'
  model?: string
  mode?: 'local' | 'cloud'
}

export type ArchiveCompatibility =
  | { ok: true; profile: ArchiveProfileRef }
  | { ok: false; reason: string }

export function checkArchiveCompatibility(
  chat: Pick<ArchiveDetail, 'lecture' | 'profile_id' | 'identity' | 'mode'>,
  lecture: number,
  profiles: readonly ArchiveProfileRef[],
  assistantEnabled: boolean,
): ArchiveCompatibility {
  if (!assistantEnabled) {
    return {
      ok: false,
      reason: 'ИИ-помощник выключен. Продолжить архивный диалог нельзя; можно прочитать его или начать новый диалог после включения.',
    }
  }
  if (chat.lecture !== lecture) {
    return {
      ok: false,
      reason: `Диалог сохранён для другой лекции (L${String(chat.lecture + 1).padStart(2, '0')}). Продолжить его здесь нельзя; доступны чтение и новый диалог.`,
    }
  }
  const profile = profiles.find((item) => item.id === chat.profile_id)
  if (!profile) {
    return {
      ok: false,
      reason: 'Профиль этого диалога недоступен в текущих настройках. Доступны чтение архива и новый диалог.',
    }
  }
  if (profile.identity !== chat.identity) {
    return {
      ok: false,
      reason: 'Параметры профиля этого диалога изменились. Продолжить его можно только на прежнем профиле; доступны чтение и новый диалог.',
    }
  }
  if (profile.mode !== chat.mode) {
    return {
      ok: false,
      reason: 'Режим профиля этого диалога изменился. Продолжить его можно только в прежнем режиме; доступны чтение и новый диалог.',
    }
  }
  return { ok: true, profile }
}

export function archiveRestoreMessages(detail: ArchiveDetail): ArchiveRestoredMessage[] {
  const messages: ArchiveRestoredMessage[] = []
  const turns = Array.isArray(detail.turns) ? detail.turns : []
  for (const turn of turns) {
    // Only complete done pairs become current history; never restore half a pair.
    if (!turn || turn.status !== 'done') continue
    if (
      typeof turn.user_id !== 'string' ||
      !turn.user_id ||
      typeof turn.assistant_id !== 'string' ||
      !turn.assistant_id ||
      typeof turn.question !== 'string' ||
      !turn.question.trim() ||
      typeof turn.answer !== 'string' ||
      !turn.answer.trim()
    ) {
      continue
    }
    messages.push({
      id: turn.user_id,
      role: 'user',
      content: turn.question,
      place: turn.place ?? undefined,
    })
    messages.push({
      id: turn.assistant_id,
      role: 'assistant',
      content: turn.answer,
      status: 'done',
      model: detail.model,
      mode: detail.mode,
    })
  }
  return messages
}

export type ArchiveAttachmentResult =
  | { ok: true; fragments: DraftContextItem[] }
  | { ok: false; message: string }

export function archiveAttachmentFragments(
  attachments: readonly DraftContextItem[],
): ArchiveAttachmentResult {
  if (attachments.length > CONTEXT_MAX_ITEMS) {
    return {
      ok: false,
      message: `Выбрано вложений: ${attachments.length}, это больше лимита ${CONTEXT_MAX_ITEMS}. Снимите лишние вложения; автоматически они не обрезаются.`,
    }
  }
  const fragments: DraftContextItem[] = []
  let total = 0
  for (const item of attachments) {
    if (!item || typeof item.content !== 'string' || !item.content.trim()) {
      return {
        ok: false,
        message: 'Среди выбранных вложений есть пустое. Снимите его или выберите другое вложение.',
      }
    }
    if (item.content.length > CONTEXT_MAX_CONTENT_CHARS) {
      return {
        ok: false,
        message: `Вложение «${item.title || 'без названия'}» длиннее ${CONTEXT_MAX_CONTENT_CHARS.toLocaleString('ru-RU')} символов и не помещается в контекст. Оно не обрезается автоматически.`,
      }
    }
    total += item.content.length
    if (total > CONTEXT_MAX_TOTAL_CHARS) {
      return {
        ok: false,
        message: `Суммарный объём выбранных вложений больше ${CONTEXT_MAX_TOTAL_CHARS.toLocaleString('ru-RU')} символов. Снимите часть вложений; они не обрезаются автоматически.`,
      }
    }
    // Selected archive attachments become ordinary editable AI-05 fragments.
    // Saved glossary definitions or snapshots are never reinserted automatically.
    fragments.push({
      kind: 'fragment',
      title: item.title || 'Вложение из архива',
      source: item.source || 'из архива',
      content: item.content,
    })
  }
  return { ok: true, fragments }
}

export type ArchiveHistoryPlan = {
  excludedPairIds: string[]
  excludedPairCount: number
  selectedPairCount: number
}

function fitsArchiveLimits(pairs: readonly HistoryPair[], draftQuestion: string) {
  // Reserve one message for the next question: backend allows history + question <= 40.
  if (pairs.length * 2 + 1 > ARCHIVE_MAX_MESSAGES) return false
  for (const pair of pairs) {
    if (
      pair.user.content.length > ARCHIVE_MAX_MESSAGE_CHARS ||
      pair.assistant.content.length > ARCHIVE_MAX_MESSAGE_CHARS
    ) {
      return false
    }
  }
  // Reserve one character for the next non-empty question so a restored dialog can still be continued.
  const questionChars = draftQuestion.trim() ? draftQuestion.length : 1
  const total =
    pairs.reduce(
      (sum, pair) => sum + pair.user.content.length + pair.assistant.content.length,
      0,
    ) + questionChars
  return total <= ARCHIVE_MAX_TOTAL_CHARS
}

export function archiveHistoryPlan(
  messages: readonly ArchiveRestoredMessage[],
  draftQuestion: string,
): ArchiveHistoryPlan {
  const included = [...buildHistoryPairs([...messages])]
  const excludedPairIds: string[] = []
  while (included.length > 0 && !fitsArchiveLimits(included, draftQuestion)) {
    const dropped = included.shift()
    if (!dropped) break
    excludedPairIds.push(dropped.id)
  }
  return {
    excludedPairIds,
    excludedPairCount: excludedPairIds.length,
    selectedPairCount: included.length,
  }
}
