import { useState, type SyntheticEvent } from 'react'
import { ChevronDown, Cloud, ExternalLink, Laptop } from 'lucide-react'
import { COLAB_HOME_URL, DATASPHERE_URL, manualNotebookPath, safeColabUrl } from './cloudLinks'
import { hardwareForLecture, READ_ONLY_HARDWARE, type HardwareTier } from './lectureHardware'

type LectureCloudFields = {
  colab_url?: string
  notebook_name?: string
}

type CloudSidebarState = { index: number; open: boolean }
let cloudSidebarState: CloudSidebarState | null = null

function initialCloudSidebarState(index: number): CloudSidebarState {
  if (cloudSidebarState?.index === index) return cloudSidebarState
  cloudSidebarState = { index, open: false }
  return cloudSidebarState
}

function gpuLabel(vram: number, mode: 'none' | 'optional' | 'recommended', recommended: boolean) {
  if (!vram) return 'не нужна'
  if (!recommended || mode === 'none') return 'не нужна'
  return mode === 'optional' ? `${vram} ГБ (опционально)` : `${vram} ГБ`
}

function TierTable({ minimal, recommended, gpuMode }: {
  minimal: HardwareTier
  recommended: HardwareTier
  gpuMode: 'none' | 'optional' | 'recommended'
}) {
  const rows: [string, string, string][] = [
    ['Ядра CPU', String(minimal.cpu), String(recommended.cpu)],
    ['Оперативная память', `${minimal.ram} ГБ`, `${recommended.ram} ГБ`],
    ['Видеопамять GPU', gpuLabel(minimal.vram, gpuMode, false), gpuLabel(recommended.vram, gpuMode, true)],
    ['Место на диске', `≈${minimal.disk} ГБ`, `≈${recommended.disk} ГБ`],
  ]
  return (
    <div className="hardware-grid" role="table" aria-label="Минимум и рекомендуется">
      <div className="hardware-row hardware-head" role="row">
        <span role="columnheader">Параметр</span>
        <span role="columnheader">Минимум</span>
        <span role="columnheader">Рекомендуется</span>
      </div>
      {rows.map(([label, min, rec]) => (
        <div className="hardware-row" role="row" key={label}>
          <span role="rowheader">{label}</span>
          <span role="cell">{min}</span>
          <span role="cell">{rec}</span>
        </div>
      ))}
    </div>
  )
}

export function LectureSidebarInfo({ index, lesson }: { index: number; lesson: LectureCloudFields }) {
  const item = hardwareForLecture(index)
  const code = item?.id ?? `L${String(index + 1).padStart(2, '0')}`
  const colab = safeColabUrl(lesson.colab_url)
  const notebookPath = manualNotebookPath(lesson.notebook_name, code)
  const [cloudState, setCloudState] = useState<CloudSidebarState>(() => initialCloudSidebarState(index))
  const cloudOpen = cloudState.index === index && cloudState.open
  const handleCloudToggle = (event: SyntheticEvent<HTMLDetailsElement>) => {
    const next = { index, open: event.currentTarget.open }
    cloudSidebarState = next
    setCloudState(next)
  }

  return (
    <div className="lecture-sidebar-info">
      {item && (
        <details className="lecture-info-box">
          <summary>
            <span className="lecture-info-title"><Laptop size={15} aria-hidden="true" />Требования к компьютеру</span>
            <ChevronDown className="lecture-info-chevron" size={15} aria-hidden="true" />
          </summary>
          <div className="lecture-info-body">
            <p className="lecture-info-note">
              Ориентиры, не измерения и не гарантия. Минимум подходит не для всех ячеек.
            </p>
            <TierTable minimal={item.minimal} recommended={item.recommended} gpuMode={item.gpuMode} />
            <p className="lecture-info-note">
              Диск — свободно с учётом общего окружения; по лекциям не суммируется.
            </p>
            <div className="lecture-hardware-modes">
              <p>
                <b>Чтение без запуска:</b> {READ_ONLY_HARDWARE.minimal.cpu} ядра, {READ_ONLY_HARDWARE.minimal.ram} ГБ RAM,
                GPU не нужен, {READ_ONLY_HARDWARE.minimal.disk} ГБ свободно; желательно {READ_ONLY_HARDWARE.recommended.cpu} ядра,{' '}
                {READ_ONLY_HARDWARE.recommended.ram} ГБ, {READ_ONLY_HARDWARE.recommended.disk} ГБ.
              </p>
              <p><b>Первые и типовые примеры на CPU:</b> {item.firstCpu}.</p>
              <p><b>Самые тяжёлые:</b> {item.heavy}.</p>
              {item.note && <p className="lecture-info-warning">{item.note}</p>}
            </div>
          </div>
        </details>
      )}
      <details
        className="lecture-info-box cloud-box"
        open={cloudOpen}
        onToggle={handleCloudToggle}
      >
        <summary>
          <span id={`cloud-title-${code}`} className="lecture-info-title">
            <Cloud size={15} aria-hidden="true" />Запуск в облаке
          </span>
          <ChevronDown className="lecture-info-chevron" size={15} aria-hidden="true" />
        </summary>
        <div className="lecture-info-body cloud-body">
        <div className="cloud-actions">
          {colab ? (
            <a href={colab} target="_blank" rel="noopener noreferrer">
              Открыть в Google Colab <ExternalLink size={13} aria-hidden="true" />
            </a>
          ) : (
            <span className="cloud-link disabled" aria-disabled="true">Google Colab: ссылка недоступна</span>
          )}
          <a href={DATASPHERE_URL} target="_blank" rel="noopener noreferrer">
            Яндекс DataSphere <ExternalLink size={13} aria-hidden="true" />
          </a>
        </div>
        <p className="lecture-info-note">
          Colab открывает оригинал лекции. В DataSphere вручную импортируйте уже установленный файл{' '}
          <code>{notebookPath}</code>.
        </p>
        <p className="lecture-info-note">
          Облачные ресурсы могут быть платными, GPU не гарантирован; локальные изменения и данные сами не передаются.
        </p>
        <details className="cloud-fallback">
          <summary>Ссылка на лекцию не работает?</summary>
          <p className="lecture-info-note">
            <a href={COLAB_HOME_URL} target="_blank" rel="noopener noreferrer">
              Загрузить свой ноутбук в Colab
            </a>
          </p>
          <p className="lecture-info-note">
            Если ссылка на лекцию не работает, в Colab выберите «Файл → Загрузить блокнот» или вкладку «Загрузить»
            и укажите файл <code>{notebookPath}</code>.
          </p>
          <p className="lecture-info-note">
            Файлы данных подключаются отдельно; правки редактора ML Studio в исходный .ipynb не записываются.
          </p>
        </details>
        </div>
      </details>
    </div>
  )
}
