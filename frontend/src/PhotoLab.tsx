import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ChangeEvent } from 'react'
import {
  BookOpen,
  CircleCheck,
  Code2,
  Download,
  Image as ImageIcon,
  Info,
  Layers,
  List,
  LoaderCircle,
  Lock,
  MousePointer2,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  Target,
  TriangleAlert,
  Upload,
  X,
} from 'lucide-react'
import { api, download } from './api'
import PhotoCanvas, { decodePhotoResult, drawPhoto, type DrawInput, type ViewMode } from './PhotoCanvas'
import {
  binarize,
  compareMasks,
  CONF_MAX,
  CONF_MIN,
  countOnes,
  DEFAULT_OPACITY,
  DEFAULT_PIXEL,
  DEFAULT_SAMPLE_ID,
  DEFAULT_SCORE,
  encodeGrayPng,
  EPS,
  FALLBACK_SAMPLES,
  fileTypeError,
  hitTest,
  MAX_FILE_BYTES,
  MAX_FILE_PIXELS,
  maskToGray,
  orInto,
  PIXEL_MAX,
  PIXEL_MIN,
  type CodeResponse,
  type DecodedResult,
  type L11State,
  type PhotoResult,
} from './photoMath'
import './photoLab.css'

type Source =
  | { kind: 'sample'; id: number }
  | { kind: 'file'; file: File; url: string; width: number; height: number }

type Phase = 'idle' | 'example' | 'analyzing'

const INSTANCE_PALETTE = [
  '#e5484d',
  '#2f7df6',
  '#12a594',
  '#f2a007',
  '#8e4ec6',
  '#e93d82',
  '#0ea5e9',
  '#65a30d',
  '#f97316',
  '#6e56cf',
  '#0d9488',
  '#d97706',
  '#db2777',
  '#2563eb',
  '#7c3aed',
  '#16a34a',
  '#dc2626',
  '#0891b2',
  '#ca8a04',
  '#9333ea',
]
const CLASS_PALETTE = [
  '#6847ee',
  '#0f9b73',
  '#d97706',
  '#2563eb',
  '#db2777',
  '#0891b2',
  '#65a30d',
  '#c026d3',
  '#dc2626',
  '#4f46e5',
]

const failure = (e: unknown) =>
  e instanceof Error && e.message ? e.message : 'Не удалось выполнить запрос. Попробуйте ещё раз.'

function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return '—'
  const s = v.toFixed(digits)
  return Number(s) === 0 ? (0).toFixed(digits) : s
}

const fmtInt = (v: number) => (Number.isFinite(v) ? Math.round(v).toLocaleString('ru-RU') : '—')

const fmtBytes = (v: number) =>
  v >= 1024 * 1024
    ? `${(v / (1024 * 1024)).toFixed(2).replace('.', ',')} МиБ`
    : `${(v / 1024).toFixed(1).replace('.', ',')} КБ`

function plural(n: number, one: string, few: string, many: string): string {
  const m10 = n % 10
  const m100 = n % 100
  if (m10 === 1 && m100 !== 11) return one
  if (m10 >= 2 && m10 <= 4 && (m100 < 10 || m100 >= 20)) return few
  return many
}

const coord = (v: number) => (Number.isFinite(v) ? String(Math.round(v * 10) / 10) : '0')

const modeLabel = (m: ViewMode) =>
  m === 'instances' ? 'Экземпляры' : m === 'classes' ? 'По классам' : 'Ошибки TP/FP/FN'

const deviceLabel = (device: string) => {
  const d = (device || '').toLowerCase()
  if (d.includes('cuda')) return 'CUDA'
  if (d.includes('cpu')) return 'CPU'
  return device || '—'
}

function measureImageFile(file: File): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file)
    const img = new Image()
    img.onload = () => {
      URL.revokeObjectURL(url)
      if (!img.naturalWidth || !img.naturalHeight) reject(new Error('Пустое изображение.'))
      else resolve({ width: img.naturalWidth, height: img.naturalHeight })
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('Не удалось прочитать изображение.'))
    }
    img.src = url
  })
}

export default function PhotoLab() {
  /* ---------- Состояние сервера ---------- */
  const [info, setInfo] = useState<L11State | null>(null)
  const [infoLoading, setInfoLoading] = useState(true)
  const [infoError, setInfoError] = useState('')

  /* ---------- Выбранное изображение и результат ---------- */
  const [source, setSource] = useState<Source | null>(null)
  const [result, setResult] = useState<PhotoResult | null>(null)
  const [decoded, setDecoded] = useState<DecodedResult | null>(null)
  const [decoding, setDecoding] = useState(false)
  const [decodeError, setDecodeError] = useState('')
  const [decodeNonce, setDecodeNonce] = useState(0)
  const [phase, setPhase] = useState<Phase>('idle')
  const [error, setError] = useState('')
  const [brokenPreview, setBrokenPreview] = useState<string | null>(null)

  /* ---------- Параметры отображения ---------- */
  const [confidence, setConfidence] = useState(DEFAULT_SCORE)
  const [pixelThreshold, setPixelThreshold] = useState(DEFAULT_PIXEL)
  const [opacity, setOpacity] = useState(DEFAULT_OPACITY)
  const [showBoxes, setShowBoxes] = useState(true)
  const [mode, setMode] = useState<ViewMode>('instances')
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null)
  const [saving, setSaving] = useState<'overlay' | 'mask' | null>(null)

  /* ---------- Код Python ---------- */
  const [code, setCode] = useState('')
  const [codeLoading, setCodeLoading] = useState(false)
  const [codeError, setCodeError] = useState('')
  const [codeNonce, setCodeNonce] = useState(0)

  /* ---------- Ссылки для отмены устаревших ответов ---------- */
  const seqRef = useRef(0)
  const filePickRef = useRef(0)
  const codeSeqRef = useRef(0)
  const sampleCacheRef = useRef<Map<number, PhotoResult | null>>(new Map())
  const fileUrlRef = useRef<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  /* ---------- Выбор примера ---------- */
  const chooseSample = useCallback((id: number) => {
    filePickRef.current++
    const token = ++seqRef.current
    if (fileUrlRef.current) {
      URL.revokeObjectURL(fileUrlRef.current)
      fileUrlRef.current = null
    }
    setError('')
    setDecodeError('')
    setSource({ kind: 'sample', id })
    setMode('instances')
    setSelectedIdx(null)
    setBrokenPreview(null)
    const cache = sampleCacheRef.current
    if (cache.has(id)) {
      const cached = cache.get(id) ?? null
      setDecoded(null)
      /* Новый объект-обёртка, чтобы эффект декодирования сработал даже при повторном клике по примеру. */
      setResult(cached ? { ...cached } : null)
      setDecoding(!!cached)
      setPhase('idle')
      return
    }
    setDecoded(null)
    setResult(null)
    setDecoding(false)
    setPhase('example')
    api<PhotoResult | null>('l11/examples/' + id)
      .then((res) => {
        if (token !== seqRef.current) return
        cache.set(id, res ?? null)
        setDecoded(null)
        setResult(res ?? null)
        setDecoding(!!res)
        setPhase('idle')
      })
      .catch((err) => {
        if (token !== seqRef.current) return
        setPhase('idle')
        setError(failure(err))
      })
  }, [])

  /* ---------- Первичная загрузка состояния L11 ---------- */
  useEffect(() => {
    let cancelled = false
    setInfoLoading(true)
    setInfoError('')
    api<L11State>('l11')
      .then((s) => {
        if (cancelled) return
        setInfo(s)
        setInfoLoading(false)
        const list = s.samples && s.samples.length ? s.samples : FALLBACK_SAMPLES
        const first = list.find((x) => x.id === DEFAULT_SAMPLE_ID) ?? list[0]
        if (first) chooseSample(first.id)
      })
      .catch((e) => {
        if (cancelled) return
        setInfoError(failure(e))
        setInfoLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [chooseSample])

  /* ---------- Очистка при уходе со страницы ---------- */
  useEffect(
    () => () => {
      seqRef.current++
      filePickRef.current++
      codeSeqRef.current++
      if (fileUrlRef.current) {
        URL.revokeObjectURL(fileUrlRef.current)
        fileUrlRef.current = null
      }
    },
    [],
  )

  const retryInitial = useCallback(() => {
    setInfoLoading(true)
    setInfoError('')
    api<L11State>('l11')
      .then((s) => {
        setInfo(s)
        setInfoLoading(false)
        const list = s.samples && s.samples.length ? s.samples : FALLBACK_SAMPLES
        const first = list.find((x) => x.id === DEFAULT_SAMPLE_ID) ?? list[0]
        if (first) chooseSample(first.id)
      })
      .catch((e) => {
        setInfoError(failure(e))
        setInfoLoading(false)
      })
  }, [chooseSample])

  const refreshInfo = useCallback(() => {
    setInfoLoading(true)
    setInfoError('')
    api<L11State>('l11')
      .then((s) => {
        setInfo(s)
        setInfoLoading(false)
      })
      .catch((e) => {
        setInfoError(failure(e))
        setInfoLoading(false)
      })
  }, [])

  /* Пока модель не готова или устройство занято, тихо опрашиваем статус, чтобы разблокироваться самим. */
  const needsStatus = !!info && (!info.ready || !!info.busy)
  useEffect(() => {
    if (!needsStatus) return
    const timer = window.setInterval(() => {
      api<L11State>('l11')
        .then((s) => setInfo(s))
        .catch(() => {})
    }, 2500)
    return () => window.clearInterval(timer)
  }, [needsStatus])

  /* ---------- Декодирование результата (фото + маски) ---------- */
  useEffect(() => {
    if (!result) {
      setDecoded(null)
      setDecoding(false)
      setDecodeError('')
      return
    }
    let cancelled = false
    setDecoding(true)
    setDecodeError('')
    decodePhotoResult(result)
      .then((d) => {
        if (cancelled) return
        setDecoded(d)
        setSelectedIdx(null)
        setDecoding(false)
      })
      .catch(() => {
        if (cancelled) return
        setDecoded(null)
        setDecoding(false)
        setDecodeError('Не удалось декодировать изображение или маски результата.')
      })
    return () => {
      cancelled = true
    }
  }, [result, decodeNonce])

  /* ---------- Своё фото: проверка и превью ---------- */
  const chooseFile = useCallback(async (file: File) => {
    const pick = ++filePickRef.current
    setError('')
    const typeError = fileTypeError(file)
    if (typeError) {
      setError(`${typeError} Файл «${file.name}» не отправлен.`)
      return
    }
    if (file.size === 0) {
      setError('Файл пустой — выберите другое изображение.')
      return
    }
    if (file.size > MAX_FILE_BYTES) {
      setError(`Файл «${file.name}» весит ${fmtBytes(file.size)} — больше лимита 10 МиБ.`)
      return
    }
    let dims: { width: number; height: number }
    try {
      dims = await measureImageFile(file)
    } catch {
      if (pick === filePickRef.current) {
        setError('Не удалось прочитать изображение. Выберите файл JPEG, PNG или WebP.')
      }
      return
    }
    if (pick !== filePickRef.current) return
    const px = dims.width * dims.height
    if (px > MAX_FILE_PIXELS) {
      setError(
        `Фото ${dims.width}×${dims.height} — это ${(px / 1e6).toFixed(1).replace('.', ',')} Мп, больше лимита 24 Мп.`,
      )
      return
    }
    /* Валидный файл отменяет устаревшие запросы и становится текущим источником. */
    seqRef.current++
    if (fileUrlRef.current) URL.revokeObjectURL(fileUrlRef.current)
    const url = URL.createObjectURL(file)
    fileUrlRef.current = url
    setSource({ kind: 'file', file, url, width: dims.width, height: dims.height })
    setDecoded(null)
    setResult(null)
    setDecoding(false)
    setDecodeError('')
    setMode('instances')
    setSelectedIdx(null)
    setBrokenPreview(null)
    setPhase('idle')
  }, [])

  const onFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files && e.target.files[0] ? e.target.files[0] : null
    e.target.value = ''
    if (file) void chooseFile(file)
  }

  /* ---------- Распознавание (пример или своё фото) ---------- */
  const locked = !info || !info.ready || !!info.busy

  const analyze = useCallback(() => {
    if (!source || !info || !info.ready || info.busy || phase !== 'idle') return
    const current = source
    const token = ++seqRef.current
    setError('')
    setDecodeError('')
    setPhase('analyzing')
    const form = new FormData()
    if (current.kind === 'sample') form.append('sample', String(current.id))
    else form.append('file', current.file, current.file.name)
    api<PhotoResult>('l11/analyze', form)
      .then((res) => {
        if (token !== seqRef.current) return
        if (current.kind === 'sample') sampleCacheRef.current.set(current.id, res)
        setDecoded(null)
        setResult(res)
        setDecoding(true)
        setSelectedIdx(null)
        setPhase('idle')
      })
      .catch((err) => {
        if (token !== seqRef.current) return
        setPhase('idle')
        setError(failure(err))
      })
  }, [source, info, phase])

  /* ---------- Производные данные для масок ---------- */
  const samples = useMemo(
    () => (info ? (info.samples && info.samples.length ? info.samples : FALLBACK_SAMPLES) : []),
    [info],
  )

  const width = decoded?.width ?? 0
  const height = decoded?.height ?? 0
  const pixels = width * height

  const sorted = useMemo(
    () =>
      decoded
        ? decoded.objects
            .map((o, idx) => ({ ...o, idx }))
            .sort((a, b) => b.score - a.score)
        : [],
    [decoded],
  )

  const visible = useMemo(() => sorted.filter((o) => o.score >= confidence - EPS), [sorted, confidence])

  const binaries = useMemo(
    () => (decoded ? decoded.objects.map((o) => binarize(o.conf, pixelThreshold)) : []),
    [decoded, pixelThreshold],
  )

  const classColors = useMemo(() => {
    const map = new Map<number, string>()
    for (const o of sorted) {
      if (!map.has(o.category)) map.set(o.category, CLASS_PALETTE[map.size % CLASS_PALETTE.length])
    }
    return map
  }, [sorted])

  /** Объединения масок по классам: все видимые экземпляры одного category → одна маска. */
  const classUnions = useMemo(() => {
    if (!decoded) return []
    const map = new Map<
      number,
      { category: number; name: string; count: number; mask: Uint8Array; color: string }
    >()
    for (const o of visible) {
      let group = map.get(o.category)
      if (!group) {
        group = {
          category: o.category,
          name: o.name,
          count: 0,
          mask: new Uint8Array(pixels),
          color: classColors.get(o.category) ?? CLASS_PALETTE[0],
        }
        map.set(o.category, group)
      }
      const bin = binaries[o.idx]
      if (bin) orInto(group.mask, bin)
      group.count++
    }
    return [...map.values()].sort((a, b) => b.count - a.count || a.category - b.category)
  }, [decoded, visible, binaries, pixels, classColors])

  const reference = decoded?.result.reference ?? result?.reference ?? null

  /** Живые метрики: объединение всех видимых масок класса reference.category против reference.mask. */
  const compareData = useMemo(() => {
    const ref = decoded?.result.reference ?? null
    const refMask = decoded?.referenceMask ?? null
    if (!decoded || !ref || !refMask) return null
    const union = new Uint8Array(pixels)
    let instances = 0
    for (const o of visible) {
      if (o.category !== ref.category) continue
      instances++
      const bin = binaries[o.idx]
      if (bin) orInto(union, bin)
    }
    const stats = compareMasks(union, refMask)
    return { category: ref.category, union, referenceMask: refMask, stats, instances }
  }, [decoded, visible, binaries, pixels])

  const activeMode: ViewMode =
    mode === 'compare' && !compareData ? 'instances' : mode

  /* ---------- Выделение экземпляра ---------- */
  useEffect(() => {
    if (!decoded) {
      if (selectedIdx !== null) setSelectedIdx(null)
      return
    }
    if (selectedIdx !== null && visible.some((o) => o.idx === selectedIdx)) return
    setSelectedIdx(visible[0]?.idx ?? null)
  }, [decoded, visible, selectedIdx])

  const selectedObj = useMemo(
    () => (selectedIdx === null ? null : (visible.find((o) => o.idx === selectedIdx) ?? null)),
    [selectedIdx, visible],
  )
  const activeSelected = selectedObj ? selectedObj.idx : null

  const selectedArea = useMemo(() => {
    if (activeSelected === null) return 0
    const mask = binaries[activeSelected]
    return mask ? countOnes(mask) : 0
  }, [activeSelected, binaries])

  const rowColor = useCallback(
    (o: { idx: number; category: number }) =>
      activeMode === 'classes'
        ? (classColors.get(o.category) ?? CLASS_PALETTE[0])
        : INSTANCE_PALETTE[o.idx % INSTANCE_PALETTE.length],
    [activeMode, classColors],
  )

  const handlePick = useCallback(
    (x: number, y: number) => {
      if (!decoded) return
      const layers = visible.map((o) => ({ idx: o.idx, mask: binaries[o.idx] }))
      const hit = hitTest(layers, x, y, decoded.width, decoded.height, activeSelected)
      if (hit !== null) setSelectedIdx(hit)
    },
    [decoded, visible, binaries, activeSelected],
  )

  /* ---------- Входные данные для canvas и скачивания наложения ---------- */
  const drawInput: DrawInput | null = useMemo(() => {
    if (!decoded) return null
    return {
      width: decoded.width,
      height: decoded.height,
      image: decoded.image,
      layers: visible.map((o) => ({
        idx: o.idx,
        category: o.category,
        name: o.name,
        label: o.label,
        score: o.score,
        box: o.box,
        binary: binaries[o.idx],
        color: INSTANCE_PALETTE[o.idx % INSTANCE_PALETTE.length],
      })),
      selected: activeSelected,
      mode: activeMode,
      opacity,
      showBoxes,
      classUnion: classUnions,
      compare: compareData
        ? { union: compareData.union, reference: compareData.referenceMask, category: compareData.category }
        : null,
    }
  }, [
    decoded,
    visible,
    binaries,
    activeSelected,
    activeMode,
    opacity,
    showBoxes,
    classUnions,
    compareData,
  ])

  /* ---------- Скачивание наложения и ч/б маски ---------- */
  const fileTag = source && source.kind === 'sample' ? `coco_${source.id}` : 'photo'

  const saveOverlay = () => {
    if (!drawInput || saving) return
    const canvas = document.createElement('canvas')
    drawPhoto(canvas, drawInput)
    const name = `mask_rcnn_${fileTag}_${activeMode}.png`
    setSaving('overlay')
    canvas.toBlob((blob) => {
      setSaving(null)
      if (!blob) {
        setError('Не удалось сохранить наложение.')
        return
      }
      download(blob, name)
    }, 'image/png')
  }

  const saveMask = async () => {
    if (!decoded || !selectedObj || saving) return
    const idx = selectedObj.idx
    const bin = binaries[idx]
    if (!bin) return
    const w = decoded.width
    const h = decoded.height
    const name = `mask_rcnn_${fileTag}_object_${idx + 1}.png`
    setSaving('mask')
    try {
      const png = await encodeGrayPng(maskToGray(bin), w, h)
      download(new Blob([png], { type: 'image/png' }), name)
    } catch {
      setError('Не удалось сохранить ч/б маску.')
    } finally {
      setSaving(null)
    }
  }

  /* ---------- Python-код текущих настроек (с отменой устаревших ответов) ---------- */
  const codeSample = source && source.kind === 'sample' ? source.id : 0
  const hasInfo = info !== null

  useEffect(() => {
    if (!hasInfo) return
    const token = ++codeSeqRef.current
    setCodeLoading(true)
    setCodeError('')
    const timer = window.setTimeout(() => {
      api<CodeResponse>(
        `l11/code?sample=${codeSample}&score=${confidence.toFixed(2)}&threshold=${pixelThreshold.toFixed(2)}`,
      )
        .then((res) => {
          if (token !== codeSeqRef.current) return
          setCode(typeof res?.code === 'string' ? res.code : '')
          setCodeLoading(false)
        })
        .catch((e) => {
          if (token !== codeSeqRef.current) return
          setCode('')
          setCodeError(failure(e))
          setCodeLoading(false)
        })
    }, 260)
    return () => window.clearTimeout(timer)
  }, [hasInfo, codeSample, confidence, pixelThreshold, codeNonce])

  const downloadCode = () => {
    if (!code) return
    const name = codeSample ? `mask_rcnn_coco_${codeSample}.py` : 'mask_rcnn_photo.py'
    download(new Blob([code], { type: 'text/x-python;charset=utf-8' }), name)
  }

  /* ---------- Сброс настроек вида ---------- */
  const resetView = () => {
    setConfidence(DEFAULT_SCORE)
    setPixelThreshold(DEFAULT_PIXEL)
    setOpacity(DEFAULT_OPACITY)
    setShowBoxes(true)
    setMode('instances')
  }

  /* ---------- Тексты и флаги для фото ---------- */
  const sampleUrl =
    source && source.kind === 'sample'
      ? (samples.find((s) => s.id === source.id)?.url ?? `/api/l11/photos/${source.id}`)
      : null
  const previewSrc = decoded
    ? null
    : result
      ? result.image
      : source && source.kind === 'file'
        ? source.url
        : sampleUrl
  const previewOk = !!previewSrc && brokenPreview !== previewSrc
  const stageBusy = phase === 'example' || phase === 'analyzing' || decoding
  const stageText =
    phase === 'analyzing'
      ? result
        ? 'Пересчитываем маски Mask R-CNN…'
        : 'Mask R-CNN распознаёт объекты…'
      : phase === 'example'
        ? 'Загружаем сохранённый результат…'
        : decoding
          ? 'Декодируем маски…'
          : ''
  const connectReason = !info
    ? ''
    : !info.ready
      ? info.reason || 'распознавание сейчас недоступно'
      : info.busy
        ? `ресурсы заняты: ${info.busy.title}`
        : ''

  let hintText = ''
  if (!stageBusy && !decoded) {
    if (result && decodeError) {
      hintText = 'Маски результата не декодированы — нажмите «Повторить декодирование» в сообщении выше.'
    } else if (previewSrc && !previewOk) {
      hintText = 'Превью не загрузилось, но файл можно отправить на распознавание.'
    } else if (source && locked) {
      hintText = `Распознавание недоступно: ${connectReason}.`
    } else if (source && source.kind === 'file') {
      hintText = 'Фото выбрано, но ещё не отправлено. Нажмите «Распознать» — файл не сохраняется на сервере.'
    } else if (source) {
      hintText = 'Для этого примера результата ещё нет. Нажмите «Распознать».'
    }
  }

  const canAnalyze = !!source && !locked && phase === 'idle'
  const confPct = `${((confidence - CONF_MIN) / (CONF_MAX - CONF_MIN)) * 100}%`
  const pixPct = `${((pixelThreshold - PIXEL_MIN) / (PIXEL_MAX - PIXEL_MIN)) * 100}%`
  const analyzeLabel = analyzingLabel(phase, result)
  const alertError = error || decodeError || infoError

  const header = (
    <div className="photo11-head">
      <div>
        <h1>
          Mask R-CNN: маски объектов <span className="badge">L11 · Фото</span>
        </h1>
        <p className="photo11-lead">
          Выберите пример COCO или своё фото: Mask R-CNN ResNet50 FPN найдёт до 20 объектов с рамками и отдельными
          попиксельными масками. Двигайте пороги confidence и пикселей, сравнивайте экземпляры, объединение по классам
          и ошибки относительно эталона COCO.
        </p>
      </div>
      <div className="photo11-links">
        <a className="secondary" href="#lab/l11" title="Лаборатория L11: сегментация">
          <Layers size={16} aria-hidden="true" />
          L11
        </a>
        <a className="secondary" href="#lab/l11/detection" title="L11: детекция, IoU, NMS и AP">
          <ScanSearch size={16} aria-hidden="true" />
          Детекция
        </a>
        <a className="secondary" href="#course/10/3" title="L11 · Instance Segmentation">
          <BookOpen size={16} aria-hidden="true" />
          Сегментация экземпляров
        </a>
        <a className="secondary" href="#course/10/5" title="L11 · Promptable Detection and Segmentation">
          <BookOpen size={16} aria-hidden="true" />
          Сегментация по подсказке
        </a>
        <a className="secondary" href="#course/exercises/l11" title="Упражнения L11">
          <CircleCheck size={16} aria-hidden="true" />
          Упражнения
        </a>
      </div>
    </div>
  )

  if (!info) {
    return (
      <div className="photo11">
        {header}
        <section className="panel photo11-statepanel">
          {infoError ? (
            <>
              <TriangleAlert size={22} aria-hidden="true" />
              <div>
                <h2>Не удалось получить состояние L11</h2>
                <p>{infoError}</p>
              </div>
              <button type="button" className="primary" onClick={retryInitial} disabled={infoLoading}>
                {infoLoading ? (
                  <LoaderCircle className="photo11-spin" size={16} aria-hidden="true" />
                ) : (
                  <RefreshCw size={16} aria-hidden="true" />
                )}
                Повторить
              </button>
            </>
          ) : (
            <>
              <LoaderCircle className="photo11-spin" size={22} aria-hidden="true" />
              <div>
                <h2>Проверяем готовность Mask R-CNN…</h2>
                <p>Спрашиваем сервер о модели, доступных примерах и занятости устройства.</p>
              </div>
            </>
          )}
        </section>
      </div>
    )
  }

  const classesWord = plural(classUnions.length, 'класс', 'класса', 'классов')
  const objectsWord = plural(visible.length, 'объект', 'объекта', 'объектов')
  const classSummary = classUnions.length
    ? classUnions.map((g) => `${g.name} ×${g.count}`).join(', ')
    : ''

  return (
    <div className="photo11">
      {header}

      {/* Блокировка, занятость и ошибки */}
      <div className="photo11-alerts">
        {(!info.ready || info.busy) && (
          <div className="photo11-alert photo11-alert-lock" role="status">
            <Lock size={17} aria-hidden="true" />
            <div className="photo11-alert-text">
              {!info.ready && (
                <p>
                  <b>Распознавание заблокировано.</b> {info.reason || 'Модель Mask R-CNN сейчас не готова.'}
                </p>
              )}
              {info.busy && (
                <p>
                  <b>Устройство занято:</b> {info.busy.title}. Новое распознавание и загрузка фото недоступны, пока
                  задача не завершится.{' '}
                  <a href={info.busy.href} className="photo11-alert-link">
                    Перейти к занятию
                  </a>
                </p>
              )}
            </div>
            <button type="button" className="photo11-alert-btn" onClick={refreshInfo} disabled={infoLoading}>
              <RefreshCw size={14} className={infoLoading ? 'photo11-spin' : ''} aria-hidden="true" />
              Обновить статус
            </button>
          </div>
        )}
        {alertError && (
          <div className="photo11-alert photo11-alert-err" role="alert">
            <TriangleAlert size={17} aria-hidden="true" />
            <div className="photo11-alert-text">
              <p>{alertError}</p>
            </div>
            {decodeError && (
              <button
                type="button"
                className="photo11-alert-btn"
                onClick={() => setDecodeNonce((n) => n + 1)}
              >
                <RefreshCw size={14} aria-hidden="true" />
                Повторить декодирование
              </button>
            )}
            {(error || infoError) && (
              <button
                type="button"
                className="photo11-iconbtn"
                title="Скрыть сообщение"
                aria-label="Скрыть сообщение"
                onClick={() => {
                  setError('')
                  setInfoError('')
                }}
              >
                <X size={15} aria-hidden="true" />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Основная рабочая область: фото + список результатов */}
      <section className="panel photo11-main" aria-label="Распознавание фото">
        <div className="photo11-toolbar">
          <div className="photo11-samples" role="group" aria-label="Примеры и своё фото">
            {samples.map((s) => {
              const on = source?.kind === 'sample' && source.id === s.id
              return (
                <button
                  key={s.id}
                  type="button"
                  className="photo11-sample"
                  aria-pressed={on}
                  title={s.source ? `${s.title} · ${s.source}` : s.title}
                  onClick={() => chooseSample(s.id)}
                >
                  <ImageIcon size={14} aria-hidden="true" />
                  <span>{s.title}</span>
                  <small>{s.id}</small>
                </button>
              )
            })}
            <input
              ref={fileInputRef}
              className="photo11-file"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              aria-label="Выбрать своё фото"
              onChange={onFileChange}
            />
            <button
              type="button"
              className="photo11-sample photo11-upload"
              aria-pressed={source?.kind === 'file'}
              disabled={locked}
              title={
                locked
                  ? `Недоступно: ${connectReason}`
                  : 'JPEG, PNG или WebP до 10 МиБ и 24 Мп. Пользовательские фото не сохраняются.'
              }
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={14} aria-hidden="true" />
              <span>Своё фото</span>
            </button>
          </div>
          <div className="photo11-toolbar-actions">
            {decoded && result && (
              <span className="photo11-pill" title={`Устройство: ${result.device}`}>
                {width}×{height} px · {visible.length} из {sorted.length} · {deviceLabel(result.device)}
              </span>
            )}
            <button
              type="button"
              className="primary photo11-run"
              onClick={analyze}
              disabled={!canAnalyze}
              title={
                locked
                  ? `Недоступно: ${connectReason}`
                  : !source
                    ? 'Сначала выберите пример или своё фото'
                    : phase !== 'idle'
                      ? 'Дождитесь завершения текущего запроса'
                      : 'Отправить изображение на распознавание Mask R-CNN'
              }
            >
              {phase !== 'idle' ? (
                <LoaderCircle className="photo11-spin" size={16} aria-hidden="true" />
              ) : result ? (
                <RefreshCw size={16} aria-hidden="true" />
              ) : (
                <Sparkles size={16} aria-hidden="true" />
              )}
              {analyzeLabel}
            </button>
          </div>
        </div>

        <div className="photo11-work">
          {/* Фото */}
          <div className="photo11-photocol">
            <div className="photo11-stagewrap">
              {decoded && drawInput ? (
                <PhotoCanvas
                  {...drawInput}
                  onPick={handlePick}
                  ariaLabel={`Фото с масками Mask R-CNN: видимых объектов ${visible.length}${
                    selectedObj ? `, выбран ${selectedObj.name}` : ''
                  }`}
                />
              ) : previewOk ? (
                <img
                  className="photo11-preview"
                  src={previewSrc ?? ''}
                  alt="Фото для распознавания"
                  draggable={false}
                  onError={() => setBrokenPreview(previewSrc ?? null)}
                />
              ) : (
                <div className="photo11-nopreview">
                  <ImageIcon size={30} aria-hidden="true" />
                  <span>
                    {previewSrc
                      ? 'Не удалось загрузить превью'
                      : source
                        ? 'Здесь появится фото с масками'
                        : 'Выберите пример или загрузите своё фото'}
                  </span>
                </div>
              )}
              {stageBusy && (
                <div className="photo11-stage-overlay" role="status" aria-live="polite">
                  <span className="photo11-stage-chip">
                    <LoaderCircle className="photo11-spin" size={17} aria-hidden="true" />
                    {stageText}
                  </span>
                </div>
              )}
              {!stageBusy && hintText && (
                <div className="photo11-stage-hint">
                  <Info size={14} aria-hidden="true" />
                  <span>{hintText}</span>
                </div>
              )}
            </div>

            <div className="photo11-viewbar">
              <div className="photo11-modes" role="tablist" aria-label="Слой визуализации">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === 'instances'}
                  className={activeMode === 'instances' ? 'photo11-mode-on' : ''}
                  disabled={!decoded}
                  title="Отдельная маска и цвет для каждого экземпляра"
                  onClick={() => setMode('instances')}
                >
                  Экземпляры
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === 'classes'}
                  className={activeMode === 'classes' ? 'photo11-mode-on' : ''}
                  disabled={!decoded}
                  title="Объединить маски всех экземпляров одного класса"
                  onClick={() => setMode('classes')}
                >
                  По классам
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeMode === 'compare'}
                  className={activeMode === 'compare' ? 'photo11-mode-on' : ''}
                  disabled={!compareData}
                  title={
                    compareData
                      ? 'Показать ошибки TP/FP/FN относительно reference.mask'
                      : 'Сравнение доступно только для примеров с эталоном COCO'
                  }
                  onClick={() => setMode('compare')}
                >
                  Ошибки TP/FP/FN
                </button>
              </div>
              <div className="photo11-boxes">
                <span>Рамки</span>
                <button
                  type="button"
                  role="switch"
                  aria-checked={showBoxes}
                  aria-label="Показать или скрыть рамки"
                  title="Показать или скрыть рамки и подписи"
                  disabled={!decoded}
                  onClick={() => setShowBoxes((v) => !v)}
                >
                  <i />
                </button>
              </div>
            </div>

            {decoded && activeMode === 'compare' && compareData && reference ? (
              <div className="photo11-legend" aria-label="Легенда ошибок">
                <span>
                  <i className="photo11-sw photo11-sw-tp" />
                  TP — совпало с эталоном
                </span>
                <span>
                  <i className="photo11-sw photo11-sw-fp" />
                  FP — лишние пиксели прогноза
                </span>
                <span>
                  <i className="photo11-sw photo11-sw-fn" />
                  FN — эталон не покрыт
                </span>
                <span className="photo11-legend-note">
                  Сравнение объединения класса «{reference.name}» с reference.mask; рамки и белый контур — видимые
                  экземпляры.
                </span>
              </div>
            ) : decoded && activeMode === 'classes' ? (
              <div className="photo11-legend" aria-label="Легенда классов">
                {classUnions.length ? (
                  classUnions.map((g) => (
                    <span key={g.category}>
                      <i className="photo11-sw" style={{ background: g.color }} />
                      {g.name} ×{g.count}
                    </span>
                  ))
                ) : (
                  <span className="photo11-legend-note">Нет видимых объектов.</span>
                )}
                <span className="photo11-legend-note">
                  Один цвет и одна маска на класс: границы между экземплярами потеряны, белый контур — только у
                  выбранного.
                </span>
              </div>
            ) : decoded ? (
              <div className="photo11-legend" aria-label="Легенда экземпляров">
                <span>
                  <i className="photo11-sw photo11-sw-sel" />
                  белый контур — выбранный экземпляр
                </span>
                <span>
                  <i className="photo11-sw photo11-sw-multi" />
                  свой цвет у каждого экземпляра
                </span>
                <span className="photo11-legend-note">
                  Клик по маске на фото выбирает экземпляр; остальные приглушаются.
                </span>
              </div>
            ) : null}
          </div>

          {/* Пороги и список результатов */}
          <aside className="photo11-side">
            <div className="photo11-controls">
              <div className="photo11-controls-head">
                <span>
                  <SlidersHorizontal size={15} aria-hidden="true" />
                  Пороги и вид
                </span>
                <button
                  type="button"
                  className="photo11-iconbtn"
                  title="Сбросить пороги и вид"
                  aria-label="Сбросить пороги и вид"
                  onClick={resetView}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                </button>
              </div>

              <div className="photo11-slider">
                <label className="photo11-slider-head" htmlFor="photo11-conf">
                  <span>Порог confidence</span>
                  <b>≥ {fmt(confidence, 2)}</b>
                </label>
                <input
                  id="photo11-conf"
                  className="photo11-range"
                  type="range"
                  min={CONF_MIN}
                  max={CONF_MAX}
                  step={0.01}
                  value={confidence}
                  disabled={!decoded}
                  style={{ '--p': confPct } as CSSProperties}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                />
                <div className="photo11-ticks" aria-hidden="true">
                  <span>0.10</span>
                  <span>0.50</span>
                  <span>1.00</span>
                </div>
              </div>

              <div className="photo11-slider">
                <label className="photo11-slider-head" htmlFor="photo11-pixel">
                  <span>Порог пикселей маски</span>
                  <b>≥ {fmt(pixelThreshold, 2)}</b>
                </label>
                <input
                  id="photo11-pixel"
                  className="photo11-range"
                  type="range"
                  min={PIXEL_MIN}
                  max={PIXEL_MAX}
                  step={0.01}
                  value={pixelThreshold}
                  disabled={!decoded}
                  style={{ '--p': pixPct } as CSSProperties}
                  onChange={(e) => setPixelThreshold(Number(e.target.value))}
                />
                <div className="photo11-ticks" aria-hidden="true">
                  <span>0.05</span>
                  <span>0.50</span>
                  <span>1.00</span>
                </div>
              </div>

              <div className="photo11-slider">
                <label className="photo11-slider-head" htmlFor="photo11-opacity">
                  <span>Прозрачность масок</span>
                  <b>{Math.round(opacity * 100)}%</b>
                </label>
                <input
                  id="photo11-opacity"
                  className="photo11-range"
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={opacity}
                  disabled={!decoded}
                  style={{ '--p': `${opacity * 100}%` } as CSSProperties}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                />
              </div>

              <small className="photo11-note">
                Пиксель маски активен при R/255 ≥ {fmt(pixelThreshold, 2)}. Ниже 0.10 confidence не опускается: сервер
                возвращает только объекты со score ≥ 0.10 (top-20).
              </small>
            </div>

            <div className="photo11-results">
              <div className="photo11-results-head">
                <span>
                  <List size={15} aria-hidden="true" />
                  Результаты
                </span>
                <span className="photo11-count">
                  {decoded ? `${visible.length} из ${sorted.length}` : '—'}
                </span>
              </div>
              {decoded ? (
                visible.length ? (
                  <ol className="photo11-list">
                    {visible.map((o, i) => {
                      const on = activeSelected === o.idx
                      return (
                        <li key={o.idx}>
                          <button
                            type="button"
                            className={`photo11-row${on ? ' photo11-row-sel' : ''}`}
                            aria-pressed={on}
                            title={`Выбрать экземпляр: ${o.name} (${o.label}), score ${fmt(o.score, 3)}`}
                            onClick={() => setSelectedIdx(o.idx)}
                          >
                            <span className="photo11-row-num">{i + 1}</span>
                            <i className="photo11-dot" style={{ background: rowColor(o) }} />
                            <span className="photo11-row-text">
                              <b>{o.name}</b>
                              <small>
                                {o.label} · category {o.category}
                              </small>
                            </span>
                            <span className="photo11-row-score">{fmt(o.score, 2)}</span>
                          </button>
                        </li>
                      )
                    })}
                  </ol>
                ) : sorted.length === 0 ? (
                  <div className="photo11-empty">Модель не нашла объектов со score ≥ 0.10.</div>
                ) : (
                  <div className="photo11-empty">
                    При confidence ≥ {fmt(confidence, 2)} не осталось объектов. Опустите порог confidence.
                  </div>
                )
              ) : (
                <div className="photo11-empty">
                  {!source
                    ? 'Выберите пример или загрузите своё фото.'
                    : result && decodeError
                      ? 'Маски результата не декодированы — повторите декодирование.'
                      : stageBusy || (!!result && decoding)
                        ? 'Ждём результат распознавания…'
                        : source.kind === 'file'
                          ? 'Фото ещё не распознано — нажмите «Распознать».'
                          : 'Для примера ещё нет результата — нажмите «Распознать».'}
                </div>
              )}
              {decoded && sorted.length > visible.length && (
                <small className="photo11-note">
                  Скрыто порогом confidence: {sorted.length - visible.length}. Сервер вернул не больше 20 объектов с
                  score ≥ 0.10.
                </small>
              )}
            </div>
          </aside>
        </div>
      </section>

      {/* Выбранный экземпляр и эталон */}
      {result && (
        <div className="photo11-below">
          <section className="panel photo11-card photo11-selcard" aria-label="Выбранный экземпляр">
            <div className="panel-head photo11-mhead">
              <MousePointer2 size={19} aria-hidden="true" />
              <h2>Выбранный экземпляр</h2>
              {selectedObj && decoded && (
                <span className="photo11-pill">
                  <i className="photo11-pill-dot" style={{ background: rowColor(selectedObj) }} />
                  {selectedObj.name} · {selectedObj.label}
                </span>
              )}
            </div>
            <div className="photo11-selbody">
              {selectedObj && decoded ? (
                <>
                  <div className="photo11-facts">
                    <div className="photo11-fact">
                      <span>Класс</span>
                      <b>{selectedObj.name}</b>
                      <small>
                        {selectedObj.label} · category {selectedObj.category}
                      </small>
                    </div>
                    <div className="photo11-fact">
                      <span>Score</span>
                      <b>{fmt(selectedObj.score, 3)}</b>
                      <small>уверенность модели</small>
                    </div>
                    <div className="photo11-fact">
                      <span>Площадь маски</span>
                      <b>{fmtInt(selectedArea)} px</b>
                      <small>
                        {fmt((selectedArea / Math.max(1, pixels)) * 100, 2)}% кадра {width}×{height}
                      </small>
                    </div>
                    <div className="photo11-fact">
                      <span>Рамка XYXY</span>
                      <b>
                        [{coord(selectedObj.box[0])}, {coord(selectedObj.box[1])}, {coord(selectedObj.box[2])},{' '}
                        {coord(selectedObj.box[3])}]
                      </b>
                      <small>
                        {coord(Math.max(0, selectedObj.box[2] - selectedObj.box[0]))}×
                        {coord(Math.max(0, selectedObj.box[3] - selectedObj.box[1]))} px · пиксели {width}×{height}
                      </small>
                    </div>
                  </div>
                  <div className="photo11-formulas">
                    <code>
                      маска = R/255 ≥ {fmt(pixelThreshold, 2)} → {fmtInt(selectedArea)} px из {fmtInt(pixels)}
                    </code>
                    <code>рамка от сервера: [x1, y1, x2, y2] в пикселях изображения {width}×{height}</code>
                  </div>
                  <div className="photo11-dlrow">
                    <button
                      type="button"
                      className="secondary photo11-dl"
                      onClick={saveOverlay}
                      disabled={saving !== null}
                    >
                      <Download size={15} aria-hidden="true" />
                      {saving === 'overlay' ? 'Сохраняем…' : 'Скачать наложение'}
                    </button>
                    <button
                      type="button"
                      className="secondary photo11-dl"
                      onClick={() => void saveMask()}
                      disabled={saving !== null}
                    >
                      <Download size={15} aria-hidden="true" />
                      {saving === 'mask' ? 'Сохраняем…' : 'Скачать маску Ч/Б PNG'}
                    </button>
                  </div>
                  <p className="photo11-note">
                    Наложение сохраняется в текущем режиме «{modeLabel(activeMode)}» с текущими масками и рамками. Ч/Б
                    маска — 8-битный grayscale PNG {width}×{height}: 255 — пиксели выбранного экземпляра при пороге ≥{' '}
                    {fmt(pixelThreshold, 2)}, 0 — фон.
                  </p>
                </>
              ) : (
                <div className="photo11-empty">
                  {decoding
                    ? 'Декодируем маски результата…'
                    : !decoded
                      ? 'Результат ещё не декодирован.'
                      : 'При текущем пороге confidence нет видимых экземпляров. Опустите порог или нажмите «Пересчитать».'}
                </div>
              )}
            </div>
          </section>

          {reference ? (
            <section className="panel photo11-card photo11-refcard" aria-label="Сравнение с эталоном COCO">
              <div className="panel-head photo11-mhead">
                <Target size={19} aria-hidden="true" />
                <h2>Сравнение с эталоном COCO</h2>
                <span className="photo11-pill">
                  {reference.name} · {reference.label} · category {reference.category} · GT {reference.count}
                </span>
              </div>
              <div className="photo11-refbody">
                {compareData ? (
                  <>
                    <div className="photo11-metrics">
                      <div className="photo11-metric photo11-metric-iou">
                        <span>IoU</span>
                        <b>{fmt(compareData.stats.iou, 4)}</b>
                        <small>TP / (TP + FP + FN)</small>
                      </div>
                      <div className="photo11-metric photo11-metric-dice">
                        <span>Dice</span>
                        <b>{fmt(compareData.stats.dice, 4)}</b>
                        <small>2TP / (2TP + FP + FN)</small>
                      </div>
                      <div className="photo11-metric photo11-metric-tp">
                        <span>TP</span>
                        <b>{fmtInt(compareData.stats.tp)}</b>
                        <small>совпало, px</small>
                      </div>
                      <div className="photo11-metric photo11-metric-fp">
                        <span>FP</span>
                        <b>{fmtInt(compareData.stats.fp)}</b>
                        <small>лишнее, px</small>
                      </div>
                      <div className="photo11-metric photo11-metric-fn">
                        <span>FN</span>
                        <b>{fmtInt(compareData.stats.fn)}</b>
                        <small>пропущено, px</small>
                      </div>
                    </div>
                    <div className="photo11-formulas">
                      <code>
                        IoU = TP/(TP+FP+FN) = {fmtInt(compareData.stats.tp)}/({fmtInt(compareData.stats.tp)}+
                        {fmtInt(compareData.stats.fp)}+{fmtInt(compareData.stats.fn)}) ={' '}
                        {fmt(compareData.stats.iou, 4)}
                      </code>
                      <code>
                        Dice = 2·TP/(2·TP+FP+FN) = {fmtInt(2 * compareData.stats.tp)}/(
                        {fmtInt(2 * compareData.stats.tp)}+{fmtInt(compareData.stats.fp)}+
                        {fmtInt(compareData.stats.fn)}) = {fmt(compareData.stats.dice, 4)}
                      </code>
                    </div>
                    <div className="photo11-legend photo11-legend-ref">
                      <button
                        type="button"
                        className={`photo11-swbtn${activeMode === 'compare' ? ' photo11-swbtn-on' : ''}`}
                        aria-pressed={activeMode === 'compare'}
                        onClick={() => setMode(activeMode === 'compare' ? 'instances' : 'compare')}
                      >
                        {activeMode === 'compare' ? 'Показать маски экземпляров' : 'Показать ошибки на фото'}
                      </button>
                      <span>
                        <i className="photo11-sw photo11-sw-tp" />
                        TP — совпадение
                      </span>
                      <span>
                        <i className="photo11-sw photo11-sw-fp" />
                        FP — лишнее у прогноза
                      </span>
                      <span>
                        <i className="photo11-sw photo11-sw-fn" />
                        FN — пропуск эталона
                      </span>
                      <span>
                        <i className="photo11-sw photo11-sw-tn" />
                        TN — фон
                      </span>
                    </div>
                    <p className="photo11-note">
                      Прогноз — объединение (OR) ВСЕХ видимых масок класса «{reference.name}» (category{' '}
                      {reference.category}) после порогов: confidence ≥ {fmt(confidence, 2)} (экземпляров класса:{' '}
                      {compareData.instances}), пиксели R/255 ≥ {fmt(pixelThreshold, 2)}. Эталон reference.mask —
                      объединение всех экземпляров класса из разметки COCO ({reference.count} экз., без crowd, как в
                      ячейке 60). Совпало {fmtInt(compareData.stats.intersection)} px, объединение{' '}
                      {fmtInt(compareData.stats.union)} px. Метрика сравнивает силуэт класса целиком, а не отдельные
                      экземпляры (это не COCO AP).
                    </p>
                  </>
                ) : (
                  <div className="photo11-empty">
                    {decoding
                      ? 'Декодируем маски и эталон…'
                      : decodeError
                        ? 'Метрики недоступны: маски не декодированы.'
                        : 'Метрики появятся после загрузки результата.'}
                  </div>
                )}
              </div>
            </section>
          ) : (
            <section className="panel photo11-card photo11-refcard photo11-nogt" aria-label="Эталон отсутствует">
              <div className="panel-head photo11-mhead">
                <Info size={19} aria-hidden="true" />
                <h2>Эталона нет</h2>
                <span className="photo11-pill">{source?.kind === 'file' ? 'своё фото' : 'без GT'}</span>
              </div>
              <div className="photo11-refbody">
                <p className="photo11-p">
                  {source?.kind === 'file'
                    ? 'Для своего фото ground truth нет: пользовательские снимки не сохраняются на сервере и не сравниваются с разметкой COCO. Поэтому IoU, Dice и карта ошибок TP/FP/FN не строятся — доступны маски экземпляров, объединение по классам, площадь и координаты.'
                    : 'Для этого изображения эталон не задан, поэтому IoU, Dice и ошибки TP/FP/FN не строятся. Доступны маски экземпляров, объединение по классам, площадь и координаты.'}
                </p>
                {source?.kind === 'file' && (
                  <p className="photo11-note">
                    Файл «{source.file.name}»: {source.width}×{source.height} px, {fmtBytes(source.file.size)}. На
                    сервер он уходит только по нажатию «Распознать» и не сохраняется; результат содержит data URL
                    фото, масок и предсказания модели.
                  </p>
                )}
              </div>
            </section>
          )}
        </div>
      )}

      {/* Пояснения и Python-код */}
      <div className="photo11-duo">
        <section className="panel photo11-card photo11-explaincard" aria-label="Как это работает">
          <div className="panel-head photo11-mhead">
            <Sparkles size={19} aria-hidden="true" />
            <h2>Экземпляры, классы и выбор кликом</h2>
          </div>
          <div className="photo11-explainbody">
            <div className="photo11-explain">
              <div>
                <h3>Маска экземпляра ≠ объединение по классам</h3>
                <p>
                  Mask R-CNN выдаёт <b>отдельную маску каждому найденному объекту</b>: два человека — это две маски,
                  два прямоугольника и два разных цвета в режиме «Экземпляры». В режиме «По классам» маски всех
                  объектов одного класса объединяются побитовым OR в один силуэт: границы между экземплярами исчезают,
                  и «person ×3» превращается в одну область. Для сравнения с эталоном COCO тоже берётся объединение
                  всех масок класса.
                </p>
              </div>
              <div className="photo11-live">
                <b>Сейчас на фото:</b>{' '}
                {decoded
                  ? visible.length
                    ? `${visible.length} ${objectsWord} → ${classUnions.length} ${classesWord} после объединения: ${classSummary}.`
                    : 'видимых экземпляров нет — поднимите порог confidence или опустите порог пикселей.'
                  : 'результата пока нет.'}
              </div>
              <div>
                <h3>Клик по фото выбирает по готовым маскам, а не через SAM</h3>
                <p>
                  Клик не запускает новую нейросеть и не использует SAM. Сервер уже вернул PNG-маску каждого объекта
                  (8-битный grayscale, где R/255 — уверенность пикселя). Порог пикселей превращает её в бинарную:
                  R/255 ≥ {fmt(pixelThreshold, 2)}. Клик по фото берёт пиксель под курсором и выбирает экземпляр, чья
                  готовая маска его накрывает; если масок несколько, выбор переходит к следующему по score. Клик по
                  строке списка выбирает тот же экземпляр.
                </p>
              </div>
              <div>
                <h3>Что именно возвращает модель</h3>
                <p>
                  <b>Mask R-CNN ResNet50 FPN</b> (torchvision, COCO pretrained) сначала находит рамки и классы, затем
                  для каждой рамки предсказывает маску. Сервер оставляет top-20 объектов со score ≥ 0.10, приводит
                  изображение и маски к максимальной стороне 960 px (правильная ориентация) и сам выбирает CPU или
                  CUDA. Рамка задана в формате XYXY в пикселях этого изображения, эталонная маска бинарная 0/255.
                  Пользовательские фото не сохраняются.
                </p>
              </div>
            </div>
          </div>
        </section>

        <section className="panel photo11-card photo11-codecard" aria-label="Python-код текущих настроек">
          <div className="panel-head photo11-mhead">
            <Code2 size={19} aria-hidden="true" />
            <h2>Python-код настроек</h2>
            <span className="photo11-pill">
              {codeSample ? `sample=${codeSample}` : 'sample=0'} · score ≥ {fmt(confidence, 2)} · threshold ≥{' '}
              {fmt(pixelThreshold, 2)}
            </span>
          </div>
          <div className="photo11-codebody">
            {codeLoading ? (
              <div className="photo11-code-state">
                <LoaderCircle className="photo11-spin" size={16} aria-hidden="true" />
                Загружаем код…
              </div>
            ) : codeError ? (
              <div className="photo11-code-state photo11-code-err">
                <TriangleAlert size={15} aria-hidden="true" />
                <span>{codeError}</span>
                <button type="button" className="photo11-alert-btn" onClick={() => setCodeNonce((n) => n + 1)}>
                  <RefreshCw size={14} aria-hidden="true" />
                  Повторить
                </button>
              </div>
            ) : (
              <pre className="photo11-code" tabIndex={0}>
                <code>{code || '# Код пока недоступен'}</code>
              </pre>
            )}
            <div className="photo11-codefoot">
              <small className="photo11-note">
                Код повторяет инференс Mask R-CNN с текущими порогами;{' '}
                {source && source.kind === 'sample'
                  ? `для примера sample=${source.id}`
                  : 'для своего фото sample=0'}
                . Порог пикселей применяется к R/255 маски.
              </small>
              <button
                type="button"
                className="secondary photo11-dl"
                onClick={downloadCode}
                disabled={!code || codeLoading}
              >
                <Download size={15} aria-hidden="true" />
                Скачать .py
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}

function analyzingLabel(phase: Phase, result: PhotoResult | null): string {
  if (phase === 'analyzing') return 'Распознаём…'
  if (phase === 'example') return 'Загружаем…'
  return result ? 'Пересчитать' : 'Распознать'
}
