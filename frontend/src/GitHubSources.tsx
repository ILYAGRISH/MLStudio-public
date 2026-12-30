import type { LectureMaterials } from './useLectureInstall'

export type GitHubSourceChoice = 'original' | 'github'

const FILE_PURPOSES: Record<string, string> = {
  'universal_approximation.mp4': '№59 · Видео об универсальной аппроксимации',
  'cat.png': '№100–102 · Изображение для увеличения',
  'checkpoint.pth': '№111–113 · Веса агента',
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} Б`
  const units = ['КБ', 'МБ', 'ГБ']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2
  return `${value.toLocaleString('ru-RU', { maximumFractionDigits: digits })} ${units[unit]}`
}

export function LectureGitHubSources({
  materials,
  busy,
  available,
  activeAction,
  choices,
  onChoice,
  onStart,
}: {
  materials: LectureMaterials
  busy: boolean
  available: boolean
  activeAction: string | null
  choices: Record<string, GitHubSourceChoice>
  onChoice: (name: string, choice: GitHubSourceChoice) => void
  onStart: (action: string) => void
}) {
  const entries = materials.github
  const names = new Set(entries.map((entry) => entry.name))
  const orphans = Object.keys(choices).filter((name) => choices[name] === 'github' && !names.has(name))
  if (!entries.length && !orphans.length) return null

  return <section className="live-setup-sources" aria-label="Выбор источника файлов">
    <div className="live-setup-sources-head">
      <b>Источники файлов</b>
      <span>Выберите вручную: само ничего не скачивается.</span>
    </div>
    <div className="live-setup-sources-list">
      {entries.map((entry) => {
        const size = formatBytes(entry.bytes)
        const purpose = FILE_PURPOSES[entry.name]
        const title = <div className="live-github-title">
          <code className="live-github-name">{entry.name}</code>
          {purpose && <span className="live-github-purpose">{purpose}</span>}
          {entry.status === 'verified' && <span className="live-github-badge is-verified">Проверено</span>}
          {entry.status === 'conflict' && <span className="live-github-badge is-conflict">Конфликт</span>}
        </div>
        const sizeLine = <span className="live-github-size">на GitHub: {size}</span>
        if (entry.status === 'verified') {
          return <div key={entry.name} className="live-github-row is-verified">
            <div className="live-github-main">
              {title}
              {sizeLine}
              <span className="live-github-meta">
                Локальный файл проверен по SHA-256 и совпадает с GitHub авторов курса · EPC-MSU/EduNet-content.
                {' '}Скачивание не требуется.
              </span>
            </div>
          </div>
        }
        if (entry.status === 'conflict') {
          return <div key={entry.name} className="live-github-row is-conflict">
            <div className="live-github-main">
              {title}
              {sizeLine}
              <span className="live-github-warning">
                Не удалось подтвердить совпадение с GitHub. Локальный файл сохранён без изменений.
              </span>
            </div>
          </div>
        }
        const choice: GitHubSourceChoice = choices[entry.name] ?? 'original'
        const action = choice === 'github' ? entry.action : `asset:${entry.name}`
        const running = busy && activeAction === action
        const disabled = busy || !available
        const titleText = !available
          ? 'Автоматическая подготовка недоступна'
          : busy ? 'Дождитесь завершения текущей операции' : undefined
        return <div key={entry.name} className="live-github-row is-missing">
          <div className="live-github-main">
            {title}
            {sizeLine}
          </div>
          <div className="live-github-controls">
            <div className="live-github-choice" role="group" aria-label={`Источник файла ${entry.name}`}>
              <button type="button"
                className={`secondary live-source-option${choice === 'original' ? ' is-active' : ''}`}
                aria-pressed={choice === 'original'}
                disabled={busy}
                onClick={() => onChoice(entry.name, 'original')}>
                Из первоисточника
              </button>
              <button type="button"
                className={`secondary live-source-option${choice === 'github' ? ' is-active' : ''}`}
                aria-pressed={choice === 'github'}
                disabled={busy}
                onClick={() => onChoice(entry.name, 'github')}>
                С GitHub
              </button>
            </div>
            <button type="button" className="secondary live-setup-action"
              disabled={disabled}
              title={titleText}
              aria-label={`Скачать файл ${entry.name} ${choice === 'github' ? 'с GitHub' : 'из первоисточника'}`}
              onClick={() => { if (!disabled) onStart(action) }}>
              {running ? 'Выполняется…' : 'Скачать файл'}
            </button>
          </div>
          <div className="live-github-current-source" role="status">
            {choice === 'github'
              ? 'GitHub авторов курса · EPC-MSU/EduNet-content'
              : 'Первоисточник · edunet.kea.su'}
          </div>
        </div>
      })}
      {orphans.map((name) => <div key={`orphan-${name}`} className="live-github-row is-conflict">
        <div className="live-github-main">
          <div className="live-github-title">
            <code className="live-github-name">{name}</code>
            {FILE_PURPOSES[name] && <span className="live-github-purpose">{FILE_PURPOSES[name]}</span>}
          </div>
          <span className="live-github-warning">
            Копии на GitHub авторов курса · EPC-MSU/EduNet-content больше нет.
            {' '}Скачивание из первоисточника автоматически не запускается.
          </span>
          <div className="live-github-controls">
            <button type="button" className="secondary live-source-option" disabled={busy}
              onClick={() => onChoice(name, 'original')}>
              Выбрать первоисточник
            </button>
          </div>
        </div>
      </div>)}
    </div>
  </section>
}
