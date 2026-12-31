import {
  algorithms,
  defaults,
  isLine,
  type Algorithm,
  type Config,
  type Dataset,
} from './api'

export type VisionRoute = {
  family: 'vgg' | 'inception' | 'resnet' | 'resnext'
  width: 16 | 32 | 64
}

export type LabScreen =
  | 'exploration'
  | 'convolution'
  | 'optimizers'
  | 'architectures'
  | 'neural'
  | 'neural-vision'
  | 'recurrent'
  | 'forecast'
  | 'char'
  | 'attention'
  | 'news'
  | 'decoding'
  | 'vision-tokens'
  | 'segmentation'
  | 'detection'
  | 'upsampling'
  | 'photo'
  | 'metric-learning'
  | 'clip'
  | 'latent'
  | 'generative'
  | 'explainability'
  | 'reinforcement'

export type RouteMatch =
  | { view: 'catalog'; path: string; route: string }
  | {
      view: 'classic'
      path: string
      route: string
      algorithm: Algorithm
      datasetId?: string
      runId?: string
      copyId?: string
    }
  | {
      view: 'lab'
      path: string
      route: string
      screen: LabScreen
      runId?: string
      vision?: VisionRoute
      l04Method?: string
      l04DatasetId?: string
    }
  | { view: 'course'; path: string; route: string }
  | { view: 'practice'; path: string; route: string }
  | { view: 'datasets'; path: string; route: string; datasetId?: string }
  | { view: 'models'; path: string; route: string }
  | { view: 'notFound'; path: string; route: string }

const L04_METHODS = new Set([
  'kmeans',
  'dbscan',
  'isolation',
  'balance',
  'selection',
  'pca',
  'tsne',
  'umap',
])

const VISION_FAMILIES: readonly VisionRoute['family'][] = [
  'vgg',
  'inception',
  'resnet',
  'resnext',
]
const VISION_WIDTHS: readonly VisionRoute['width'][] = [16, 32, 64]

const LAB_SCREENS: Record<string, LabScreen> = {
  'lab/l05': 'neural',
  'lab/l06': 'convolution',
  'lab/l06/cnn': 'neural',
  'lab/l07': 'optimizers',
  'lab/l07/training': 'neural',
  'lab/l08': 'architectures',
  'lab/l09': 'recurrent',
  'lab/l09/forecast': 'forecast',
  'lab/l09/text': 'char',
  'lab/l10': 'attention',
  'lab/l10/news': 'news',
  'lab/l10/generation': 'decoding',
  'lab/l10/vit': 'vision-tokens',
  'lab/l11': 'segmentation',
  'lab/l11/detection': 'detection',
  'lab/l11/upsampling': 'upsampling',
  'lab/l11/photo': 'photo',
  'lab/l12': 'metric-learning',
  'lab/l12/clip': 'clip',
  'lab/l12/ae': 'latent',
  'lab/l12/vae': 'latent',
  'lab/l12/cvae': 'latent',
  'lab/l13': 'generative',
  'lab/l13/gan': 'generative',
  'lab/l13/metrics': 'generative',
  'lab/l13/diffusion': 'generative',
  'lab/l13/ddpm': 'generative',
  'lab/l13/images': 'generative',
  'lab/l13/prompt': 'generative',
  'lab/l14': 'explainability',
  'lab/l14/perturbation': 'explainability',
  'lab/l14/gradients': 'explainability',
  'lab/l15': 'reinforcement',
  'lab/l15/bandit': 'reinforcement',
  'lab/l15/bandits': 'reinforcement',
  'lab/l15/mdp': 'reinforcement',
  'lab/l15/cartpole': 'reinforcement',
}

function splitRoute(route: string) {
  const index = route.indexOf('?')
  return index === -1
    ? { path: route, query: '' }
    : { path: route.slice(0, index), query: route.slice(index + 1) }
}

function decodeSegment(value: string) {
  try {
    return decodeURIComponent(value)
  } catch {
    return null
  }
}

function datasetParam(query: string) {
  if (!query) return {}
  const params = new URLSearchParams(query)
  if (!params.has('dataset')) return {}
  return { datasetId: params.get('dataset') ?? '' }
}

function safeId(value: string | null): string | undefined {
  if (!value) return undefined
  const trimmed = value.trim()
  if (!trimmed || trimmed.length > 128) return undefined
  return /^[A-Za-z0-9._-]+$/.test(trimmed) ? trimmed : undefined
}

function runParam(query: string) {
  if (!query) return {}
  const runId = safeId(new URLSearchParams(query).get('run'))
  return runId ? { runId } : {}
}

function copyParam(query: string) {
  if (!query) return {}
  const copyId = safeId(new URLSearchParams(query).get('copy'))
  return copyId ? { copyId } : {}
}

export function routeQuery(route: string): URLSearchParams {
  const index = route.indexOf('?')
  return new URLSearchParams(index === -1 ? '' : route.slice(index + 1))
}

function notFound(route: string, rawPath: string): RouteMatch {
  return { view: 'notFound', route, path: rawPath }
}

/**
 * Parses the hash route (without the leading '#') without touching app state
 * or the network. Query strings stay in `route` so existing course/practice
 * handlers keep their filters, anchors and replaceState links working.
 */
export function parseRoute(route: string): RouteMatch {
  const { path: rawPath, query } = splitRoute(route)
  if (!rawPath) {
    if (!route) return { view: 'course', path: 'course', route: 'course' }
    return notFound(route, rawPath)
  }
  const path = rawPath.replace(/\/+$/, '')
  if (!path) return notFound(route, rawPath)
  const segments = path.split('/')
  const root = segments[0]

  if (root === 'lab') {
    if (segments.length === 1) return { view: 'catalog', path, route }
    const algorithm = segments[1]
    if (Object.hasOwn(algorithms, algorithm)) {
      if (segments.length !== 2) return notFound(route, path)
      const { datasetId } = datasetParam(query)
      const params = query ? new URLSearchParams(query) : new URLSearchParams()
      const hasRun = params.has('run')
      const hasCopy = params.has('copy')
      if (hasRun && hasCopy) return notFound(route, path)
      let runId: string | undefined
      let copyId: string | undefined
      if (hasRun) {
        runId = safeId(params.get('run'))
        if (!runId) return notFound(route, path)
      }
      if (hasCopy) {
        copyId = safeId(params.get('copy'))
        if (!copyId) return notFound(route, path)
      }
      return {
        view: 'classic',
        path,
        route,
        algorithm: algorithm as Algorithm,
        datasetId,
        ...(runId ? { runId } : {}),
        ...(copyId ? { copyId } : {}),
      }
    }
    if (segments[1] === 'l04') {
      const run = runParam(query)
      if (segments.length === 2) {
        return { view: 'lab', path, route, screen: 'exploration', ...run }
      }
      if (segments.length > 4) return notFound(route, path)
      const method = segments[2]
      if (!L04_METHODS.has(method)) return notFound(route, path)
      if (segments.length === 3) {
        return { view: 'lab', path, route, screen: 'exploration', l04Method: method, ...run }
      }
      const datasetId = decodeSegment(segments[3])
      if (!datasetId) return notFound(route, path)
      return {
        view: 'lab',
        path,
        route,
        screen: 'exploration',
        l04Method: method,
        l04DatasetId: datasetId,
        ...run,
      }
    }
    if (segments[1] === 'l08' && segments[2] === 'training') {
      const run = runParam(query)
      if (segments.length === 3) {
        return {
          view: 'lab',
          path,
          route,
          screen: 'neural-vision',
          vision: { family: 'resnet', width: 16 },
          ...run,
        }
      }
      if (segments.length !== 5) return notFound(route, path)
      const family = segments[3] as VisionRoute['family']
      const width = Number(segments[4]) as VisionRoute['width']
      if (!VISION_FAMILIES.includes(family) || !VISION_WIDTHS.includes(width))
        return notFound(route, path)
      return {
        view: 'lab',
        path,
        route,
        screen: 'neural-vision',
        vision: { family, width },
        ...run,
      }
    }
    const screen = LAB_SCREENS[path]
    if (!screen) return notFound(route, path)
    return { view: 'lab', path, route, screen, ...runParam(query) }
  }

  if (root === 'course') return { view: 'course', path, route }
  if (root === 'practice') return { view: 'practice', path, route }
  if (root === 'models') {
    // `#models`, `#models?view=saved|tool=...` and `#models/<source>/<id>`
    // all belong to the single SavedModels screen (it parses the route).
    return { view: 'models', path, route }
  }
  if (root === 'datasets') {
    if (segments.length === 1) return { view: 'datasets', path, route }
    if (segments.length !== 2) return notFound(route, path)
    const datasetId = decodeSegment(segments[1])
    if (!datasetId) return notFound(route, path)
    return { view: 'datasets', path, route, datasetId }
  }
  return notFound(route, path)
}

export function supportsClassic(algorithm: Algorithm, dataset: Dataset) {
  return isLine(algorithm) ? dataset.numeric.length >= 2 : Boolean(dataset.target)
}

export function classicHash(
  algorithm: Algorithm,
  datasetId?: string,
  extra: { run?: string; copy?: string } = {},
) {
  const parts: string[] = []
  if (datasetId !== undefined) parts.push('dataset=' + encodeURIComponent(datasetId))
  if (extra.run) parts.push('run=' + encodeURIComponent(extra.run))
  if (extra.copy) parts.push('copy=' + encodeURIComponent(extra.copy))
  return parts.length ? `lab/${algorithm}?${parts.join('&')}` : `lab/${algorithm}`
}

export function datasetHash(datasetId: string) {
  return `datasets/${encodeURIComponent(datasetId)}`
}

export function distinctShortIds(ids: string[], size = 8) {
  const tokens = new Map<string, string>()
  for (const id of ids) {
    let length = Math.min(size, id.length)
    while (
      length < id.length &&
      ids.some((other) => other !== id && other.slice(0, length) === id.slice(0, length))
    ) {
      length += 1
    }
    tokens.set(id, id.length > length ? id.slice(0, length) + '…' : id)
  }
  return tokens
}

export function withDistinctDatasetNames(datasets: Dataset[]): Dataset[] {
  const byName = new Map<string, string[]>()
  for (const dataset of datasets) {
    const ids = byName.get(dataset.name) ?? []
    ids.push(dataset.id)
    byName.set(dataset.name, ids)
  }
  const tokens = new Map<string, string>()
  for (const ids of byName.values()) {
    if (ids.length > 1) {
      for (const [id, token] of distinctShortIds(ids)) tokens.set(id, token)
    }
  }
  return datasets.map((dataset) => {
    const token = tokens.get(dataset.id)
    return token ? { ...dataset, name: `${dataset.name} · ${token}` } : dataset
  })
}

const TREE_KEY = 'ml-studio:lab-tree:'
const COURSE_SOURCE_KEY = 'ml-studio:course-source'
export type CourseSources = Partial<Record<Algorithm, string>>

export function readTreeConfig(ds: Dataset): Config | undefined {
  let parsed: unknown
  try {
    parsed = JSON.parse(sessionStorage.getItem(TREE_KEY + ds.id) ?? 'null')
  } catch {
    return undefined
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return undefined
  const record = parsed as Record<string, unknown>
  const { x, y, target, depth, leaf, criterion, test } = record
  if (record.algorithm !== 'tree' || record.dataset !== ds.id) return undefined
  if (typeof x !== 'string' || typeof y !== 'string' || typeof target !== 'string') return undefined
  if (!ds.columns.includes(target) || !ds.numeric.includes(x) || !ds.numeric.includes(y)) return undefined
  if (x === y || x === target || y === target) return undefined
  if (ds.id.includes('.') ? !ds.targets.includes(target) : target !== ds.target) return undefined
  if (
    typeof depth !== 'number' ||
    !Number.isInteger(depth) ||
    depth < 1 ||
    depth > 10 ||
    typeof leaf !== 'number' ||
    !Number.isInteger(leaf) ||
    leaf < 1 ||
    leaf > 30
  )
    return undefined
  if (criterion !== 'gini' && criterion !== 'entropy') return undefined
  if (
    typeof test !== 'number' ||
    !Number.isInteger(test) ||
    test < 10 ||
    test > 50 ||
    test % 5 !== 0
  )
    return undefined
  return {
    ...defaults(ds, 'tree'),
    x,
    y,
    target,
    depth,
    leaf,
    criterion,
    test,
  }
}

export function writeTreeConfig(config: Config) {
  if (config.algorithm !== 'tree') return
  try {
    sessionStorage.setItem(
      TREE_KEY + config.dataset,
      JSON.stringify({
        algorithm: 'tree',
        dataset: config.dataset,
        x: config.x,
        y: config.y,
        target: config.target,
        depth: config.depth,
        leaf: config.leaf,
        criterion: config.criterion,
        test: config.test,
      }),
    )
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

function validCourseSource(algorithm: Algorithm, value: unknown): value is string {
  if (typeof value !== 'string') return false
  const lecture = algorithms[algorithm].theory.split('/')[0]
  const match = /^course\/(\d+)\/\d+(?:\/[A-Za-z0-9_-]+)?(?:\?[^#]*)?$/.exec(value)
  return !!match && match[1] === lecture
}

export function readCourseSources(): CourseSources {
  try {
    const parsed = JSON.parse(sessionStorage.getItem(COURSE_SOURCE_KEY) ?? '{}')
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {}
    const next: CourseSources = {}
    for (const algorithm of Object.keys(algorithms) as Algorithm[]) {
      const value = (parsed as Record<string, unknown>)[algorithm]
      if (validCourseSource(algorithm, value)) next[algorithm] = value
    }
    return next
  } catch {
    return {}
  }
}

export function rememberCourseSource(algorithm: Algorithm, route: string): CourseSources | undefined {
  if (!validCourseSource(algorithm, route)) return undefined
  const next = { ...readCourseSources(), [algorithm]: route }
  try {
    sessionStorage.setItem(COURSE_SOURCE_KEY, JSON.stringify(next))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
  return next
}

export function theoryHref(algorithm: Algorithm, sources: CourseSources) {
  const source = sources[algorithm]
  return validCourseSource(algorithm, source)
    ? source
    : 'course/' + algorithms[algorithm].theory
}

const COURSE_RETURN_KEY = 'ml-studio:course-return:v1'
const RECENT_TOOLS_KEY = 'ml-studio:recent-tools:v1'
const CLASSIC_KEY = 'ml-studio:lab-classic:'
const CLASSIC_LAST_KEY = 'ml-studio:classic-last:v1'

function validCourseReturn(route: string) {
  return /^course\/\d+\/\d+(?:\/[A-Za-z0-9_-]+)?(?:\?[^#]*)?$/.test(route)
}

function readCourseReturns(): Record<string, string> {
  try {
    const parsed = JSON.parse(sessionStorage.getItem(COURSE_RETURN_KEY) ?? '{}')
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {}
    const result: Record<string, string> = {}
    for (const [key, value] of Object.entries(parsed as Record<string, unknown>)) {
      if (typeof value === 'string' && validCourseReturn(value)) result[key] = value
    }
    return result
  } catch {
    return {}
  }
}

export function rememberCourseReturn(toolKey: string, route: string): string | undefined {
  if (!toolKey || !validCourseReturn(route)) return undefined
  const next = { ...readCourseReturns(), [toolKey]: route }
  try {
    sessionStorage.setItem(COURSE_RETURN_KEY, JSON.stringify(next))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
  return route
}

export function readCourseReturn(toolKey: string): string | undefined {
  return readCourseReturns()[toolKey]
}

export function courseReturnLecture(route: string): number | undefined {
  const match = /^course\/(\d+)\/\d+/.exec(route)
  return match ? Number(match[1]) : undefined
}

export function theoryLectureIndex(theory: string): number | undefined {
  const match = /^course\/(\d+)\//.exec(theory)
  return match ? Number(match[1]) : undefined
}

export function readRecentTools(): string[] {
  try {
    const raw = localStorage.getItem(RECENT_TOOLS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed
      .filter((item): item is string => typeof item === 'string' && item.length > 0 && item.length <= 128)
      .slice(0, 8)
  } catch {
    return []
  }
}

export function rememberRecentTool(path: string) {
  if (!path || path.length > 128) return
  try {
    const previous = readRecentTools().filter((item) => item !== path)
    localStorage.setItem(RECENT_TOOLS_KEY, JSON.stringify([path, ...previous].slice(0, 8)))
  } catch {
    // localStorage may be unavailable in restricted browser modes
  }
}

const CLASSIC_NAMES = new Set<Algorithm>(['knn', 'tree', 'linear', 'gd'])

export function validateClassicConfig(value: unknown, ds: Dataset): Config | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const record = value as Record<string, unknown>
  const algorithm = record.algorithm
  if (typeof algorithm !== 'string' || !CLASSIC_NAMES.has(algorithm as Algorithm)) return undefined
  const algo = algorithm as Algorithm
  if (record.dataset !== ds.id) return undefined
  const { x, y, target, k, metric, scale, test, depth, leaf, criterion, rate, steps } = record
  const line = isLine(algo)
  if (typeof x !== 'string' || typeof target !== 'string') return undefined
  if (!ds.numeric.includes(x) || !ds.numeric.includes(target) || x === target) return undefined
  if (line) {
    if (y !== undefined && typeof y !== 'string') return undefined
  } else {
    if (typeof y !== 'string' || !ds.numeric.includes(y)) return undefined
    if (y === x || y === target) return undefined
    if (!ds.columns.includes(target)) return undefined
    if (ds.id.includes('.') ? !ds.targets.includes(target) : target !== ds.target) return undefined
  }
  if (algo === 'knn') {
    if (typeof k !== 'number' || !Number.isInteger(k) || k < 1 || k > 31) return undefined
    if (metric !== 'euclidean' && metric !== 'manhattan' && metric !== 'chebyshev') return undefined
    if (typeof scale !== 'boolean') return undefined
  }
  if (algo === 'tree') {
    if (typeof depth !== 'number' || !Number.isInteger(depth) || depth < 1 || depth > 10) return undefined
    if (typeof leaf !== 'number' || !Number.isInteger(leaf) || leaf < 1 || leaf > 30) return undefined
    if (criterion !== 'gini' && criterion !== 'entropy') return undefined
  }
  if (algo === 'gd') {
    if (typeof rate !== 'number' || !Number.isFinite(rate) || rate < 0.01 || rate > 1) return undefined
    if (typeof steps !== 'number' || !Number.isInteger(steps) || steps < 1 || steps > 100) return undefined
  }
  if (typeof test !== 'number' || !Number.isInteger(test) || test < 10 || test > 50 || test % 5 !== 0)
    return undefined
  const base = defaults(ds, algo)
  return {
    ...base,
    x,
    y: typeof y === 'string' ? y : base.y,
    target,
    k: typeof k === 'number' ? k : base.k,
    metric: typeof metric === 'string' ? metric : base.metric,
    scale: typeof scale === 'boolean' ? scale : base.scale,
    test,
    depth: typeof depth === 'number' ? depth : base.depth,
    leaf: typeof leaf === 'number' ? leaf : base.leaf,
    criterion: typeof criterion === 'string' ? criterion : base.criterion,
    rate: typeof rate === 'number' ? rate : base.rate,
    steps: typeof steps === 'number' ? steps : base.steps,
  }
}

function classicKey(config: Config) {
  return `${CLASSIC_KEY}${config.algorithm}:${config.dataset}`
}

export function readClassicConfig(ds: Dataset, algorithm: Algorithm): Config | undefined {
  try {
    const raw = sessionStorage.getItem(CLASSIC_KEY + algorithm + ':' + ds.id)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as unknown
    const config = validateClassicConfig(parsed, ds)
    return config && config.algorithm === algorithm ? config : undefined
  } catch {
    return undefined
  }
}

export function writeClassicConfig(config: Config) {
  try {
    sessionStorage.setItem(classicKey(config), JSON.stringify(config))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function rememberClassicLast(config: Config) {
  try {
    sessionStorage.setItem(CLASSIC_LAST_KEY, JSON.stringify({ config, updated: Date.now() }))
  } catch {
    // sessionStorage may be unavailable in restricted browser modes
  }
}

export function readClassicLast(): { config: Config; updated: number } | undefined {
  try {
    const raw = sessionStorage.getItem(CLASSIC_LAST_KEY)
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as { config?: unknown; updated?: unknown }
    if (!parsed.config || typeof parsed.config !== 'object') return undefined
    const config = parsed.config as Config
    if (typeof config.algorithm !== 'string' || !CLASSIC_NAMES.has(config.algorithm)) return undefined
    if (typeof config.dataset !== 'string') return undefined
    return { config, updated: typeof parsed.updated === 'number' ? parsed.updated : 0 }
  } catch {
    return undefined
  }
}
