import { Fragment, useMemo, useState, type CSSProperties } from 'react'
import {
  BookOpen, Check, ChevronDown, CircleCheck, Code2, Download, Grid3x3, Layers, Plus, RotateCcw, Search, Sigma,
  SlidersHorizontal, Sparkles, Target, Workflow,
} from 'lucide-react'
import { download } from './api'
import {
  BATCH, CAPTIONS, DEFAULT_SCALE, FEATURE_COLORS, FEATURES, INITIAL_IMAGES, INITIAL_TEXTS, PHOTOS, SCALE_MAX, SCALE_MIN,
  VALUE_STEP, buildPython, cloneVecs, contrastiveBatch, fmt, fmtLoss, norm, normalize, rankImages, rankTexts,
  similarityMatrix, zeroShot, zeroShotAccuracy, type SearchDir, type Vec,
} from './clipMath'
import './clipLab.css'

/* L12 · CLIP: учебная демонстрация. Векторы заданы вручную — это не обученная нейросеть. */

const DEF_TEXT_Q = 3
const DEF_IMG_Q = 2
const DEF_ZS_PHOTO = 2
const ALL_LABELS = CAPTIONS.map(() => true)
const SCALE_PRESETS = [1, 5, 10, 100]
const heat = (v: number) => `rgba(104, 71, 238, ${(0.05 + 0.55 * Math.max(0, Math.min(1, v))).toFixed(3)})`
const cssVars = (vars: Record<string, string | number>) => vars as CSSProperties

function Thumb({ i, className = '' }: { i: number; className?: string }) {
  const p = PHOTOS[i]
  return <img className={`clip12-thumb ${className}`} src={p.url} alt={`Фото: ${p.title}`} loading="lazy" />
}

function ProbRow({ rank, title, sim, prob, photo }: { rank: number; title: string; sim: number; prob: number; photo?: number }) {
  return (
    <div className={`clip12-prow${rank === 1 ? ' clip12-prow-top' : ''}`}>
      <span className="clip12-rank">{rank}</span>
      {photo !== undefined && <Thumb i={photo} />}
      <div className="clip12-pmain">
        <div className="clip12-ptop">
          <span className="clip12-pname" title={title}>{title}</span>
          <span className="clip12-psim">cos {fmt(sim, 3)}</span>
          <b className="clip12-pprob">{fmt(prob, 3)}</b>
        </div>
        <div className="clip12-track"><i style={{ width: `${prob > 0 ? Math.max(prob * 100, 1.5) : 0}%` }} /></div>
      </div>
    </div>
  )
}

export default function ClipLab() {
  const [images, setImages] = useState<Vec[]>(() => cloneVecs(INITIAL_IMAGES))
  const [texts, setTexts] = useState<Vec[]>(() => cloneVecs(INITIAL_TEXTS))
  const [scale, setScale] = useState(DEFAULT_SCALE)
  const [editKind, setEditKind] = useState<'image' | 'text'>('image')
  const [editIdx, setEditIdx] = useState(0)
  const [dir, setDir] = useState<SearchDir>('t2i')
  const [textQ, setTextQ] = useState(DEF_TEXT_Q)
  const [imgQ, setImgQ] = useState(DEF_IMG_Q)
  const [zsPhoto, setZsPhoto] = useState(DEF_ZS_PHOTO)
  const [zsLabels, setZsLabels] = useState<boolean[]>(ALL_LABELS)

  const sims = useMemo(() => similarityMatrix(images, texts), [images, texts])
  const loss = useMemo(() => contrastiveBatch(sims, scale), [sims, scale])
  const searchRows = useMemo(() => (dir === 't2i' ? rankImages(sims, textQ, scale) : rankTexts(sims, imgQ, scale)), [sims, scale, dir, textQ, imgQ])
  const zs = useMemo(() => zeroShot(sims[zsPhoto], zsLabels, scale), [sims, zsPhoto, zsLabels, scale])
  const zsAcc = useMemo(() => zeroShotAccuracy(sims, zsLabels, scale), [sims, zsLabels, scale])
  const pyCode = useMemo(
    () => buildPython({ images, texts, scale, dir, textQuery: textQ, imageQuery: imgQ, zeroPhoto: zsPhoto, zeroLabels: zsLabels }),
    [images, texts, scale, dir, textQ, imgQ, zsPhoto, zsLabels],
  )

  const selectedVec = editKind === 'image' ? images[editIdx] : texts[editIdx]
  const top = searchRows[0]
  const topTitle = dir === 't2i' ? PHOTOS[top.index].title : `«${CAPTIONS[top.index].label}»`
  const insight =
    (dir === 't2i'
      ? `Запрос «${CAPTIONS[textQ].label}» находит фото «${PHOTOS[top.index].title}» с вероятностью ${fmt(top.prob, 3)} (cos ${fmt(top.sim, 3)}).`
      : `Фото «${PHOTOS[imgQ].title}» лучше всего описывает подпись «${CAPTIONS[top.index].label}»: p = ${fmt(top.prob, 3)} (cos ${fmt(top.sim, 3)}).`) +
    (scale >= 20 ? ' При большом s softmax почти выбирает одного кандидата.'
      : scale <= 2 ? ' При малом s вероятности распределяются ровнее.'
      : ' Меняйте s — softmax станет острее или мягче.')

  const pickKind = (kind: 'image' | 'text') => { setEditKind(kind); setEditIdx(0) }
  const changeFeature = (k: number, raw: number) => {
    const v = Math.round(Math.max(0, Math.min(1, raw)) / VALUE_STEP) * VALUE_STEP
    const upd = (list: Vec[]) => list.map((vec, i) => (i === editIdx ? vec.map((x, j) => (j === k ? v : x)) : vec))
    if (editKind === 'image') setImages(upd)
    else setTexts(upd)
  }
  const toggleLabel = (j: number) =>
    setZsLabels((prev) => (prev[j] && prev.filter(Boolean).length === 1 ? prev : prev.map((x, k) => (k === j ? !x : x))))
  const resetAll = () => {
    setImages(cloneVecs(INITIAL_IMAGES)); setTexts(cloneVecs(INITIAL_TEXTS)); setScale(DEFAULT_SCALE)
    setEditKind('image'); setEditIdx(0); setDir('t2i'); setTextQ(DEF_TEXT_Q); setImgQ(DEF_IMG_Q)
    setZsPhoto(DEF_ZS_PHOTO); setZsLabels(ALL_LABELS)
  }
  const photoChips = (active: number, onPick: (i: number) => void) => PHOTOS.map((p, i) => (
    <button key={p.id} type="button" aria-pressed={active === i} onClick={() => onPick(i)}>
      <Thumb i={i} className="clip12-chip-thumb" />{p.short}
    </button>
  ))
  const textChips = (active: number, onPick: (j: number) => void) => CAPTIONS.map((c, j) => (
    <button key={c.label} type="button" aria-pressed={active === j} onClick={() => onPick(j)}>«{c.short}»</button>
  ))

  return (
    <div className="clip12">
      <div className="clip12-head">
        <div>
          <h1>CLIP: фото и текст <span className="badge">L12 · Обучение представлений</span></h1>
          <p className="clip12-lead">
            Учебная демонстрация CLIP: три настоящих фото и четыре подписи, а векторы признаков заданы вручную — это не обученная нейросеть.
            Меняйте признаки и температуру: матрица близостей, поиск, потеря и zero-shot пересчитаются сразу.
          </p>
        </div>
        <div className="clip12-links">
          <a className="secondary" href="#lab/l12"><Layers size={16} />L12</a>
          <a className="secondary" href="#lab/l12/ae"><Workflow size={16} />Автоэнкодер</a>
          <a className="secondary" href="#course/11/1"><BookOpen size={16} />Теория</a>
          <a className="secondary" href="#course/exercises/l12"><CircleCheck size={16} />Упражнения</a>
        </div>
      </div>

      <section className="clip12-insight" aria-label="Главный результат">
        <div className="clip12-insight-lead">
          <span className="clip12-kicker">
            <Sparkles size={14} aria-hidden="true" />Учебный CLIP · s = {scale} · τ = {fmt(1 / scale, 2)} · пар в батче: {BATCH}
          </span>
          <p>{insight}</p>
        </div>
        <div className="clip12-ins-cards">
          <div className="clip12-ins-card"><span className="clip12-ins-name">Поиск · лучший ответ</span><b>{fmt(top.prob, 3)}</b><small>{topTitle}</small></div>
          <div className="clip12-ins-card"><span className="clip12-ins-name">Контрастивная потеря L</span><b>{fmtLoss(loss.total)}</b><small>Lф→т {fmtLoss(loss.rowMean)} · Lт→ф {fmtLoss(loss.colMean)}</small></div>
          <div className="clip12-ins-card"><span className="clip12-ins-name">Zero-shot · верно</span><b>{zsAcc.correct} / {zsAcc.total}</b><small>по набору из {zs.count} подписей</small></div>
        </div>
      </section>

      <div className="clip12-grid">
        <div className="clip12-col">
          {/* Признаки и температура */}
          <section className="panel clip12-card clip12-editor" aria-label="Признаки и температура">
            <div className="panel-head">
              <SlidersHorizontal size={19} />
              <h2>Признаки и температура</h2>
              <button type="button" className="clip12-reset" onClick={resetAll} title="Сбросить все настройки и векторы"><RotateCcw size={14} />Сбросить</button>
            </div>
            <div className="clip12-body">
              <section className="clip12-field" aria-label="Температура">
                <div className="clip12-scalehead">
                  <span className="clip12-label">Масштаб логитов s = 1/τ</span>
                  <span className="clip12-scaleval">s = {scale} · τ = {fmt(1 / scale, 2)}</span>
                </div>
                <input
                  type="range" className="clip12-range clip12-range-scale" min={SCALE_MIN} max={SCALE_MAX} step={1} value={scale}
                  onChange={(e) => setScale(+e.target.value)} aria-label={`Масштаб логитов ${scale}`}
                  style={cssVars({ '--p': `${((scale - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)) * 100}%` })}
                />
                <div className="clip12-scalequick" role="group" aria-label="Быстрый выбор масштаба">
                  {SCALE_PRESETS.map((v) => (
                    <button key={v} type="button" aria-pressed={scale === v} onClick={() => setScale(v)}>×{v}</button>
                  ))}
                  <small>больше s — острее softmax; ×100 — как в ноутбуке</small>
                </div>
              </section>

              <div className="clip12-seg" role="group" aria-label="Тип вектора">
                <button type="button" aria-pressed={editKind === 'image'} onClick={() => pickKind('image')}>Фото · {PHOTOS.length}</button>
                <button type="button" aria-pressed={editKind === 'text'} onClick={() => pickKind('text')}>Подписи · {CAPTIONS.length}</button>
              </div>
              <div className="clip12-chips" role="group" aria-label={editKind === 'image' ? 'Выбор фото' : 'Выбор подписи'}>
                {editKind === 'image' ? photoChips(editIdx, setEditIdx) : textChips(editIdx, setEditIdx)}
              </div>
              <div className="clip12-picked">
                {editKind === 'image' ? <Thumb i={editIdx} className="clip12-picked-img" /> : <span className="clip12-quote">«{CAPTIONS[editIdx].label}»</span>}
                <div>
                  <b>{editKind === 'image' ? PHOTOS[editIdx].title : 'Текстовая подпись'}</b>
                  <small>
                    {editKind === 'image'
                      ? `верная подпись: «${CAPTIONS[editIdx].label}» · пара в батче потерь`
                      : editIdx < BATCH
                        ? `верное фото: «${PHOTOS[editIdx].title}» · пара в батче потерь`
                        : 'дополнительный класс · вне батча потерь, но участвует в поиске и zero-shot'}
                  </small>
                </div>
              </div>
              <div className="clip12-feats">
                {FEATURES.map((f, k) => (
                  <label key={f} className="clip12-feat" style={cssVars({ '--fc': FEATURE_COLORS[k] })}>
                    <span className="clip12-feat-name">{f}</span>
                    <input
                      type="range" className="clip12-range" min={0} max={1} step={VALUE_STEP} value={selectedVec[k]}
                      onChange={(e) => changeFeature(k, +e.target.value)} aria-label={`${f}: ${fmt(selectedVec[k], 2)}`}
                      style={cssVars({ '--p': `${selectedVec[k] * 100}%` })}
                    />
                    <b>{fmt(selectedVec[k], 2)}</b>
                  </label>
                ))}
              </div>
              <div className="clip12-norm">
                <span>После нормировки</span>
                <div className="clip12-vchips">
                  {normalize(selectedVec).map((x, k) => <i key={k} style={cssVars({ '--fc': FEATURE_COLORS[k] })}>{fmt(x, 2)}</i>)}
                </div>
                <small>‖v‖ = {fmt(norm(selectedVec), 3)} · cos(a, b) = (a / ‖a‖) · (b / ‖b‖)</small>
              </div>
            </div>
          </section>

          {/* Zero-shot */}
          <section className="panel clip12-card clip12-zero" aria-label="Zero-shot классификация">
            <div className="panel-head">
              <Target size={19} />
              <h2>Zero-shot: набор подписей</h2>
              <span className="clip12-pill">{zs.count} из {CAPTIONS.length} подписей</span>
            </div>
            <div className="clip12-body">
              <div className="clip12-chips" role="group" aria-label="Фото для классификации">{photoChips(zsPhoto, setZsPhoto)}</div>
              <div className="clip12-zsup">
                <Thumb i={zsPhoto} className="clip12-zsimg" />
                <div>
                  <span className="clip12-label">Фото</span>
                  <b className="clip12-zstitle">{PHOTOS[zsPhoto].title}</b>
                  <small className="clip12-note">Верная подпись: «{CAPTIONS[zsPhoto].label}». Верно {zsAcc.correct} из {zsAcc.total} фото.</small>
                </div>
              </div>
              <div className="clip12-field">
                <span className="clip12-label">Набор подписей-классов <small>нажмите, чтобы исключить или вернуть</small></span>
                <div className="clip12-chips clip12-zschips" role="group" aria-label="Набор подписей">
                  {CAPTIONS.map((c, j) => {
                    const on = zsLabels[j]
                    return (
                      <button key={c.label} type="button" aria-pressed={on} disabled={on && zs.count === 1} onClick={() => toggleLabel(j)}
                        title={on ? 'Исключить подпись из набора' : 'Вернуть подпись в набор'}>
                        {on ? <Check size={13} aria-hidden="true" /> : <Plus size={13} aria-hidden="true" />}«{c.short}»
                      </button>
                    )
                  })}
                </div>
              </div>
              <div className="clip12-rows">
                {zs.ranking.map((r, k) => <ProbRow key={r.index} rank={k + 1} title={`«${CAPTIONS[r.index].label}»`} sim={r.sim} prob={r.prob} />)}
              </div>
              <p className="clip12-note">
                Классы задаются текстами: p(класс | фото) = softmax(s · cos(фото, подпись)). Модель не дообучается; при исключении подписи softmax
                пересчитывается по оставшимся.
              </p>
            </div>
          </section>
        </div>

        <div className="clip12-col">
          {/* Матрица */}
          <section className="panel clip12-card clip12-matrix" aria-label="Матрица косинусных близостей">
            <div className="panel-head">
              <Grid3x3 size={19} />
              <h2>Матрица косинусных близостей</h2>
              <span className="clip12-pill">cos ∈ [0, 1]</span>
            </div>
            <div className="clip12-body">
              <div className="clip12-mwrap">
                <div className="clip12-mgrid" style={cssVars({ '--tn': CAPTIONS.length })}>
                  <div className="clip12-mcorner">фото ↓<br />подписи →</div>
                  {CAPTIONS.map((c, j) => (
                    <button key={c.label} type="button" className={`clip12-mcol${dir === 't2i' && textQ === j ? ' clip12-msel' : ''}`}
                      title={`Искать по подписи «${c.label}»`} onClick={() => { setDir('t2i'); setTextQ(j) }}>
                      <span className="clip12-midx">Т{j + 1}</span><span className="clip12-mword">{c.short}</span>
                    </button>
                  ))}
                  {PHOTOS.map((p, i) => (
                    <Fragment key={p.id}>
                      <button type="button" className={`clip12-mrow${dir === 'i2t' && imgQ === i ? ' clip12-msel' : ''}`}
                        title={`Искать по фото «${p.title}»`} onClick={() => { setDir('i2t'); setImgQ(i) }}>
                        <Thumb i={i} className="clip12-mthumb" /><span className="clip12-mword">{p.short}</span>
                      </button>
                      {CAPTIONS.map((c, j) => {
                        const v = sims[i][j]
                        return (
                          <div key={j} className={`clip12-cell${i === j && j < BATCH ? ' clip12-cell-match' : ''}`}
                            style={{ background: heat(v) }} title={`cos(${p.title}; ${c.label}) = ${fmt(v, 3)}`}>
                            {fmt(v, 3)}
                          </div>
                        )
                      })}
                    </Fragment>
                  ))}
                </div>
              </div>
              <div className="clip12-mfoot">
                <div className="clip12-legend">
                  <span>0</span><i className="clip12-grad" /><span>1</span>
                  <span className="clip12-leg-match"><i />пары батча (фото i ↔ подпись i)</span>
                </div>
                <span className="clip12-mhint">Клик по строке или столбцу выбирает объект в поиске.</span>
              </div>
              <p className="clip12-note">
                Каждая ячейка — косинус между нормированными векторами фото и подписи. Четвёртая подпись «{CAPTIONS[3].label}» — лишний класс:
                в потере не участвует, но доступна в поиске и zero-shot.
              </p>
            </div>
          </section>

          {/* Поиск */}
          <section className="panel clip12-card clip12-search" aria-label="Поиск в обе стороны">
            <div className="panel-head">
              <Search size={19} />
              <h2>Поиск в обе стороны</h2>
              <span className="clip12-pill">softmax(s · cos)</span>
            </div>
            <div className="clip12-body">
              <div className="clip12-seg" role="group" aria-label="Направление поиска">
                <button type="button" aria-pressed={dir === 't2i'} onClick={() => setDir('t2i')}>Текст → фото</button>
                <button type="button" aria-pressed={dir === 'i2t'} onClick={() => setDir('i2t')}>Фото → текст</button>
              </div>
              <div className="clip12-chips" role="group" aria-label="Запрос">
                {dir === 't2i' ? textChips(textQ, setTextQ) : photoChips(imgQ, setImgQ)}
              </div>
              <div className="clip12-rows">
                {searchRows.map((r, k) => (
                  <ProbRow key={r.index} rank={k + 1} photo={dir === 't2i' ? r.index : undefined} sim={r.sim} prob={r.prob}
                    title={dir === 't2i' ? PHOTOS[r.index].title : `«${CAPTIONS[r.index].label}»`} />
                ))}
              </div>
              <p className="clip12-note">
                {dir === 't2i'
                  ? `Логиты z = s · cos(подпись, фото), softmax — по ${PHOTOS.length} фото. Порядок по вероятности совпадает с порядком по косинусу.`
                  : `Логиты z = s · cos(фото, подпись), softmax — по ${CAPTIONS.length} подписям. Одна и та же матрица близостей работает в обе стороны.`}
              </p>
            </div>
          </section>

          {/* Потеря */}
          <section className="panel clip12-card clip12-loss" aria-label="Симметричная контрастивная потеря">
            <div className="panel-head">
              <Sigma size={19} />
              <h2>Симметричная контрастивная потеря</h2>
              <span className="clip12-pill">батч из {BATCH} пар</span>
            </div>
            <div className="clip12-body clip12-lossbody">
              <div className="clip12-lossintro">
                <div className="clip12-formula">
                  L = ½ (L<sub>фото→текст</sub> + L<sub>текст→фото</sub>), Z<sub>ij</sub> = s · cos(фото i, подпись j)
                </div>
                <p className="clip12-note">
                  Строки Z — softmax по {BATCH} подписям для фото i, столбцы — softmax по {BATCH} фото для подписи j; цель — диагональ.
                  Перекрёстная энтропия −log p<sub>ii</sub> растёт, когда чужие пары подходят слишком близко. Используются пары 1–3.
                </p>
              </div>
              <div className="clip12-lossstats">
                <div className="clip12-lstat"><span className="clip12-label">Фото → текст</span><b>{fmtLoss(loss.rowMean)}</b><small>пары: {loss.rows.map((x) => fmtLoss(x)).join(' · ')}</small></div>
                <div className="clip12-lstat"><span className="clip12-label">Текст → фото</span><b>{fmtLoss(loss.colMean)}</b><small>пары: {loss.cols.map((x) => fmtLoss(x)).join(' · ')}</small></div>
                <div className="clip12-lstat clip12-lstat-total"><span className="clip12-label">Итоговая L</span><b>{fmtLoss(loss.total)}</b><small>½ · ({fmtLoss(loss.rowMean)} + {fmtLoss(loss.colMean)})</small></div>
              </div>
            </div>
          </section>
        </div>

        {/* Python */}
        <details className="panel clip12-card clip12-code clip12-wide">
          <summary className="clip12-code-summary">
            <span className="clip12-code-title"><Code2 size={17} aria-hidden="true" />Python · воспроизведение расчёта</span>
            <button type="button" className="clip12-code-dl" onClick={(event) => {
              event.preventDefault(); event.stopPropagation()
              download(new Blob([pyCode], { type: 'text/x-python;charset=utf-8' }), 'L12-clip.py')
            }}>
              <Download size={14} aria-hidden="true" />Скачать .py
            </button>
            <ChevronDown size={17} className="clip12-code-chevron" aria-hidden="true" />
          </summary>
          <div className="clip12-code-body">
            <p className="clip12-note">
              Автономный скрипт на стандартной библиотеке Python: подставляет текущие векторы, масштаб s = {scale}, запрос и набор подписей, печатает
              нормировку, матрицу cos, поиск, zero-shot и симметричную потерю. Если установлен torch, сверяет результат с <code>F.normalize</code>,{' '}
              <code>F.softmax</code> и <code>F.cross_entropy</code> (atol = 1e-12). Запуск: <code>python L12-clip.py</code>
            </p>
            <pre className="clip12-pre" tabIndex={0}>{pyCode}</pre>
          </div>
        </details>
      </div>
    </div>
  )
}
