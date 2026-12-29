import { useEffect, useState } from 'react'
import { Bookmark, BookmarkCheck, X } from 'lucide-react'
import { api } from './api'

type Section = { lecture: number; chapter: number }

function useBookmarks() {
  const [items, set] = useState<Section[]>([])
  const [busy, wait] = useState(true)
  const [error, fail] = useState('')
  async function refresh(change?: Section & { active: boolean }) {
    wait(true)
    fail('')
    try {
      set(await api<Section[]>('bookmarks', change))
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  useEffect(() => {
    refresh()
  }, [])
  return { items, busy, error, refresh }
}

export function BookmarkButton({ lecture, chapter }: Section) {
  const { items, busy, error, refresh } = useBookmarks()
  const active = items.some((i) => i.lecture === lecture && i.chapter === chapter)
  return (
    <div className="course-bookmark">
      <button
        className="link"
        disabled={busy}
        aria-pressed={active}
        onClick={() => refresh({ lecture, chapter, active: !active })}
      >
        {active ? <BookmarkCheck size={16} /> : <Bookmark size={16} />}
        {active ? 'В закладках' : 'В закладки'}
      </button>
      {error && <p role="alert">{error}</p>}
    </div>
  )
}

export function BookmarkList({ lessons }: { lessons: { title: string; chapters: { title: string }[] }[] }) {
  const { items, busy, error, refresh } = useBookmarks()
  const visible = items.filter((i) => lessons[i.lecture]?.chapters[i.chapter])
  return (
    <>
      {error && (
        <p role="alert" className="message error">
          {error}
        </p>
      )}
      {!!visible.length && (
        <details className="panel course-bookmarks">
          <summary>Закладки · {visible.length}</summary>
          {visible.map(({ lecture, chapter }) => {
            const lesson = lessons[lecture],
              title = lesson.chapters[chapter].title
            return (
              <div className="row spread" key={`${lecture}/${chapter}`}>
                <a href={`#course/${lecture}/${chapter}`}>
                  <small>
                    L{String(lecture + 1).padStart(2, '0')} · {lesson.title}
                  </small>
                  {title}
                </a>
                <button
                  className="icon"
                  disabled={busy}
                  aria-label={`Удалить закладку: ${title}`}
                  onClick={() => refresh({ lecture, chapter, active: false })}
                >
                  <X size={16} />
                </button>
              </div>
            )
          })}
        </details>
      )}
    </>
  )
}
