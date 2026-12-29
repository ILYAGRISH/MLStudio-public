import { Activity, Dices, LoaderCircle, Play } from 'lucide-react'
import {
  BATCH_OPTIONS,
  DEVICE_LABELS,
  DEVICE_OPTIONS,
  LAB_LINKS,
  OPTIMIZER_LABELS,
  PythonExample,
  RangeField,
  Segmented,
  STATUS_LABELS,
  VISION_FAMILIES,
  VISION_FAMILY_LABELS,
  VISION_WIDTHS,
  deviceLabel,
  formatInt,
  formatLoss,
  formatLr,
  formatMacs,
  formatRatio,
  formatSeconds,
  idLabel,
  type Architecture,
  type HistoryPoint,
  type NeuralConfig,
  type Run,
  type VisionFamily,
  type VisionWidth,
} from './VisionShared'
import './vision.css'

export const VISION_BLOCK_NOTES: Record<VisionFamily, string> = {
  vgg: 'две 3×3',
  resnet: 'две 3×3 + skip',
  resnext: 'две 3×3, groups=4 + skip',
  inception: '4 параллельные ветви',
}
export const VISION_FAMILY_DESCRIPTIONS: Record<VisionFamily, string> = {
  vgg: 'Два свёрточных слоя 3×3 подряд в каждом блоке, без остаточной связи.',
  resnet: 'После двух свёрток 3×3 прибавляем исходный вход блока, затем применяем ReLU.',
  resnext: 'Как ResNet, но обе свёртки 3×3 выполняются с groups=4 (grouped convolution) и skip-связью.',
  inception: 'Четыре параллельные ветви в каждом блоке, их выходы объединяются по каналам.',
}
export const VISION_ADAM_RATE = 0.001

export function visionDefaults(family: VisionFamily, width: VisionWidth): NeuralConfig {
  return {
    architecture: 'vision',
    family,
    hidden: width,
    epochs: 3,
    rate: VISION_ADAM_RATE,
    batch: 128,
    seed: 42,
    device: 'auto',
    limit: 10000,
  }
}

export function validateVisionConfig(cfg: NeuralConfig): string {
  if (!cfg.family || !VISION_FAMILIES.includes(cfg.family))
    return 'Выберите семейство архитектуры: VGG, ResNet, ResNeXt или Inception.'
  if (!VISION_WIDTHS.includes(cfg.hidden as VisionWidth))
    return 'Ширина каналов C должна быть 16, 32 или 64.'
  if (!Number.isInteger(cfg.epochs) || cfg.epochs < 1 || cfg.epochs > 15)
    return 'Число эпох должно быть целым от 1 до 15.'
  if (!Number.isFinite(cfg.rate) || cfg.rate < 0.00001 || cfg.rate > 1)
    return 'Скорость обучения должна быть числом от 0,00001 до 1.'
  if (!BATCH_OPTIONS.includes(cfg.batch)) return 'Размер мини-батча: 32, 64, 128 или 256.'
  if (!Number.isInteger(cfg.seed) || cfg.seed < 0 || cfg.seed > 1000000)
    return 'Seed должен быть целым числом от 0 до 1 000 000.'
  if (!DEVICE_OPTIONS.includes(cfg.device)) return 'Выберите устройство: авто, CPU или CUDA.'
  if (!Number.isInteger(cfg.limit) || cfg.limit < 1000 || cfg.limit > 50000)
    return 'Число обучающих примеров должно быть целым от 1 000 до 50 000.'
  return ''
}

export function VisionIntro({ cfg }: { cfg: NeuralConfig }) {
  const family: VisionFamily = cfg.family && VISION_FAMILIES.includes(cfg.family) ? cfg.family : 'vgg'
  const width: VisionWidth = VISION_WIDTHS.includes(cfg.hidden as VisionWidth)
    ? (cfg.hidden as VisionWidth)
    : 32
  const note = VISION_BLOCK_NOTES[family]
  const stages = [
    { tone: 'input', title: '1×28×28', kicker: 'Вход', sub: '1 канал · MNIST' },
    { tone: 'stem', title: `${width}×28×28`, kicker: 'Conv 3×3 + BN + ReLU', sub: 'stem · padding=1' },
    { tone: 'block', title: `${width}×28×28`, kicker: `Блок ширины C = ${width}`, sub: note },
    { tone: 'pool', title: `${width}×14×14`, kicker: 'MaxPool 2', sub: 'окно 2×2, шаг 2' },
    { tone: 'block', title: `${width}×14×14`, kicker: `Блок ширины C = ${width}`, sub: note },
    { tone: 'gap', title: String(width), kicker: 'Global Average Pool', sub: 'усреднение 14×14' },
    { tone: 'out', title: '10', kicker: `Linear(${width}, 10)`, sub: 'логиты → softmax' },
  ]
  return (
    <section className="panel neural-intro vision-intro">
      <div className="neural-intro-head">
        <h2>Свёрточные архитектуры для распознавания цифр</h2>
        <p>
          Учебные VGG, ResNet, ResNeXt и Inception на MNIST 28×28. Одна и та же схема с шириной каналов
          C = 16, 32 или 64 и разными блоками; сравнивайте запуски по метрикам на валидации.
        </p>
      </div>
      <div className="neural-intro-body">
        <div className="vision-diagram">
          <div
            className="vision-flow"
            role="img"
            aria-label={`Учебная схема ${VISION_FAMILY_LABELS[family]} с шириной C = ${width}: 1×28×28, Conv 3×3 + BatchNorm + ReLU, блок ширины C (${note}), MaxPool 2, блок ширины C (${note}), Global Average Pool, Linear(${width}, 10) — 10 классов`}
          >
            {stages.map((stage, index) => (
              <div className="vision-flow-item" key={stage.kicker + index}>
                {index > 0 && (
                  <span className="vision-flow-arrow" aria-hidden="true">
                    →
                  </span>
                )}
                <div className={`vision-stage is-${stage.tone}`}>
                  <b>{stage.title}</b>
                  <span>{stage.kicker}</span>
                  <small>{stage.sub}</small>
                </div>
              </div>
            ))}
          </div>
          <p className="vision-caption">
            Учебная схема: <b>1×28×28 → Conv 3×3 + BN + ReLU → блок ширины C → MaxPool 2 → блок
            ширины C → Global Average Pool → Linear(C,10)</b>. Stem и блоки сохраняют сторону карты
            (padding=1), MaxPool 2 делит её пополам, Global Average Pool превращает C×14×14 в вектор
            длины C.
          </p>
          <div className="vision-family-grid" aria-label="Доступные семейства L08">
            {VISION_FAMILIES.map((item) => (
              <div
                key={item}
                className={'vision-family-card' + (item === family ? ' is-current' : '')}
              >
                <b>{VISION_FAMILY_LABELS[item]}</b>
                <small>{VISION_BLOCK_NOTES[item]}</small>
              </div>
            ))}
          </div>
        </div>

        <div className="vision-adapt">
          <b>Учебные адаптации</b>
          <ul>
            <li>
              Ширина каналов C = 16, 32 или 64 вместо полных сетей; по два блока — до и после
              MaxPool 2.
            </li>
            <li>
              Stem 3×3 с padding=1 и BatchNorm сохраняет 28×28; блоки тоже сохраняют размер карты.
              В примерах показаны 8 карт 28×28 после ReLU stem.
            </li>
            <li>
              Global Average Pool → Linear(C, 10) вместо большого классификатора; оптимизатор только{' '}
              <b>Adam</b> с постоянной скоростью обучения {formatLr(cfg.rate)}.
            </li>
            <li>
              <b>VGG</b> — две 3×3; <b>ResNet</b> — две 3×3 и skip; <b>ResNeXt</b> — как ResNet, но
              обе 3×3 с groups=4; <b>Inception</b> — 4 параллельные ветви.
            </li>
            <li>
              По умолчанию 10 000 обучающих примеров и 3 эпохи. Сравнивайте запуски только по
              val_loss и val_accuracy на валидации; тест для выбора не используется.
            </li>
          </ul>
        </div>
        <p className="neural-intro-cta">
          <Play size={15} fill="currentColor" />
          Выберите семейство, ширину и параметры слева и нажмите «Обучить сеть» — здесь появятся
          графики, сравнение запусков L08 по валидации, примеры с картами stem и финальный тест.
        </p>
      </div>
    </section>
  )
}

export function VisionSettings({
  cfg,
  update,
  activeRun,
  crossTarget,
  ready,
  pending,
  busy,
  onStart,
}: {
  cfg: NeuralConfig
  update: (changes: Partial<NeuralConfig>) => void
  activeRun: Run | null
  crossTarget: Architecture | null
  ready: boolean
  pending: string
  busy: boolean
  onStart: () => void
}) {
  const family: VisionFamily = cfg.family && VISION_FAMILIES.includes(cfg.family) ? cfg.family : 'vgg'
  const width: VisionWidth = VISION_WIDTHS.includes(cfg.hidden as VisionWidth)
    ? (cfg.hidden as VisionWidth)
    : 32
  const rate = cfg.rate
  const rateValid = Number.isFinite(rate) && rate >= 0.00001 && rate <= 1
  const seedValid =
    Number.isFinite(cfg.seed) && Number.isInteger(cfg.seed) && cfg.seed >= 0 && cfg.seed <= 1000000

  function chooseFamily(next: VisionFamily) {
    update({ family: next, hidden: width })
  }
  function chooseWidth(next: VisionWidth) {
    update({ hidden: next })
  }
  function randomSeed() {
    update({ seed: Math.floor(Math.random() * 1000001) })
  }
  function clampSeed() {
    update({
      seed: Number.isFinite(cfg.seed) ? Math.min(1000000, Math.max(0, Math.round(cfg.seed))) : 42,
    })
  }

  return (
    <div className="study-form vision-form">
      <div className="study-group">
        <div className="study-group-head">
          <b>Семейство и ширина нового запуска</b>
          <small>выбранный запуск не меняется</small>
        </div>
        <div className="neural-field">
          <span className="neural-field-title">Семейство архитектуры</span>
          <Segmented
            label="Семейство архитектуры"
            className="vision-family-seg"
            value={family}
            options={VISION_FAMILIES}
            labels={VISION_FAMILY_LABELS}
            onChange={chooseFamily}
          />
        </div>
        <div className="neural-field">
          <span className="neural-field-title">Число каналов C</span>
          <Segmented
            label="Число каналов C"
            value={width}
            options={VISION_WIDTHS}
            labels={{ 16: 'C = 16', 32: 'C = 32', 64: 'C = 64' }}
            onChange={chooseWidth}
          />
        </div>
        <small className="study-hint">
          <b>{VISION_FAMILY_LABELS[family]}.</b> {VISION_FAMILY_DESCRIPTIONS[family]} После глобального
          усреднения классификатор получает {width} признаков.
        </small>
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Данные и обучение</b>
          <small>лимит — только обучающая выборка</small>
        </div>
        <RangeField
          label="Эпох за запуск"
          value={cfg.epochs}
          min={1}
          max={15}
          step={1}
          format={(value) => (Number.isFinite(value) ? String(Math.round(value)) : '—')}
          onChange={(epochs) => update({ epochs })}
        />
        <div className="neural-field">
          <span className="neural-field-title">Размер мини-батча</span>
          <Segmented
            label="Размер мини-батча"
            value={cfg.batch}
            options={BATCH_OPTIONS}
            onChange={(batch) => update({ batch })}
          />
        </div>
        <RangeField
          label="Примеров для обучения (limit)"
          value={cfg.limit}
          min={1000}
          max={50000}
          step={1000}
          format={formatInt}
          onChange={(limit) => update({ limit })}
        />
        <div className="study-grid-2">
          <label className="neural-field">
            <span className="neural-field-title">Seed</span>
            <div className="neural-seed-row">
              <input
                type="number"
                inputMode="numeric"
                min={0}
                max={1000000}
                step={1}
                value={Number.isFinite(cfg.seed) ? cfg.seed : ''}
                aria-invalid={!seedValid}
                aria-label="Seed"
                onChange={(e) =>
                  update({ seed: e.target.value === '' ? Number.NaN : Number(e.target.value) })
                }
                onBlur={clampSeed}
              />
              <button
                type="button"
                className="secondary"
                title="Случайный seed"
                aria-label="Случайный seed"
                onClick={randomSeed}
              >
                <Dices size={17} />
              </button>
            </div>
          </label>
          <div className="neural-field">
            <span className="neural-field-title">Устройство</span>
            <Segmented
              label="Устройство"
              value={cfg.device}
              options={DEVICE_OPTIONS}
              labels={DEVICE_LABELS}
              onChange={(device) => update({ device })}
            />
          </div>
        </div>
      </div>

      <div className="study-group">
        <div className="study-group-head">
          <b>Оптимизатор</b>
          <small>в L08 только Adam</small>
        </div>
        <div className="vision-optimizer-row">
          <span>
            <b>{OPTIMIZER_LABELS.adam}</b>
            <small>Скорость обучения постоянна. После каждой свёртки применяется BatchNorm.</small>
          </span>
        </div>
        <label className="neural-field">
          <span className="neural-field-title">Скорость обучения (lr)</span>
          <div className="study-rate-row">
            <input
              type="number"
              className="study-number"
              inputMode="decimal"
              min={0.00001}
              max={1}
              step={0.00001}
              value={Number.isFinite(rate) ? rate : ''}
              aria-invalid={!rateValid}
              aria-label="Скорость обучения (lr)"
              onChange={(e) =>
                update({ rate: e.target.value === '' ? Number.NaN : Number(e.target.value) })
              }
            />
            <span className="study-hint">от 0,00001 до 1</span>
          </div>
          <small className="study-hint">
            Рекомендуемая для Adam: <b>{formatLr(VISION_ADAM_RATE)}</b>
            {Math.abs(rate - VISION_ADAM_RATE) > 1e-12 && (
              <>
                {' · '}
                <button
                  type="button"
                  className="link"
                  onClick={() => update({ rate: VISION_ADAM_RATE })}
                >
                  Подставить
                </button>
              </>
            )}
          </small>
        </label>
      </div>

      <button
        type="button"
        className="primary neural-start study-start"
        disabled={!ready || busy || Boolean(activeRun)}
        onClick={onStart}
      >
        {pending === 'create' || activeRun ? (
          <LoaderCircle className="spin" size={18} />
        ) : (
          <Play size={17} fill="currentColor" />
        )}
        {pending === 'create'
          ? 'Запускаем…'
          : activeRun
            ? activeRun.status === 'testing'
              ? 'Идёт тест…'
              : 'Идёт обучение…'
            : 'Обучить сеть'}
      </button>
      <PythonExample config={cfg} label="Код с этими настройками" />
      {activeRun && (
        <small className="neural-form-note study-form-note">
          {crossTarget
            ? `Сейчас активен запуск в ${LAB_LINKS[crossTarget].title} — новый запуск недоступен.`
            : 'Дождитесь завершения или отмените активный запуск.'}
        </small>
      )}
      {!ready && (
        <small className="neural-form-note study-form-note">
          Запуск станет доступен, когда сервер будет готов.
        </small>
      )}
    </div>
  )
}

export function VisionCompare({
  runs,
  selectedId,
  onSelect,
}: {
  runs: Run[]
  selectedId: string | null
  onSelect: (id: string) => void
}) {
  return (
    <section className="panel study-compare vision-compare">
      <div className="panel-head">
        <Activity size={19} />
        <h2>Сравнение запусков L08 по валидации</h2>
        <span className="neural-count">{runs.length}</span>
      </div>
      <div className="study-compare-body">
        <p className="study-note">
          Сравните лучшие результаты на 10 000 валидационных примеров. Минимум потерь и максимум
          точности могут приходиться на разные эпохи. Время указано за все завершённые эпохи.
        </p>
        <div className="study-table-wrap">
          <table className="study-table study-compare-table vision-compare-table">
            <thead>
              <tr>
                <th>Сеть · C</th>
                <th>Точность</th>
                <th>Потери</th>
                <th>Параметры<br />и MAC</th>
                <th>Примеров<br />и шаг</th>
                <th>Эпохи<br />и время</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((run) => {
                const history = run.result?.history ?? []
                const elapsed = history.reduce((total, epoch) => total + epoch.seconds, 0)
                let bestLoss: HistoryPoint | null = null
                let bestAcc: HistoryPoint | null = null
                for (const point of history) {
                  if (!bestLoss || point.val_loss < bestLoss.val_loss) bestLoss = point
                  if (!bestAcc || point.val_accuracy > bestAcc.val_accuracy) bestAcc = point
                }
                const selected = run.id === selectedId
                const family = run.config.family && VISION_FAMILIES.includes(run.config.family)
                  ? run.config.family
                  : 'vgg'
                const width = run.config.hidden
                const params = run.result?.params
                const macs = run.result?.macs
                return (
                  <tr
                    key={run.id}
                    className={selected ? 'is-selected' : ''}
                    onClick={() => onSelect(run.id)}
                  >
                    <td>
                      <button
                        type="button"
                        className="link study-run-link"
                        aria-pressed={selected}
                        onClick={(e) => {
                          e.stopPropagation()
                          onSelect(run.id)
                        }}
                      >
                        {VISION_FAMILY_LABELS[family]} · {width}
                      </button>
                      <small>{idLabel(run.id)}</small>
                      {run.status !== 'done' && <small>{STATUS_LABELS[run.status]}</small>}
                    </td>
                    <td>
                      {bestAcc ? <b>{formatRatio(bestAcc.val_accuracy, 2)}</b> : '—'}
                      {bestAcc && <small>эпоха {bestAcc.epoch}</small>}
                    </td>
                    <td>
                      {bestLoss ? <b>{formatLoss(bestLoss.val_loss)}</b> : '—'}
                      {bestLoss && <small>эпоха {bestLoss.epoch}</small>}
                    </td>
                    <td>
                      <b>{params !== undefined ? formatInt(params) : '—'}</b>
                      <small>{formatMacs(macs)}</small>
                    </td>
                    <td>
                      <b>{formatInt(run.config.limit)}</b>
                      <small>lr {formatLr(run.config.rate)}</small>
                    </td>
                    <td>
                      <b>{history.length}</b>
                      <small>{history.length ? formatSeconds(elapsed) : '—'} · {deviceLabel(run)}</small>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <small className="study-hint">
          Выберите строку, чтобы посмотреть настройки, графики обучения и карты признаков.
        </small>
      </div>
    </section>
  )
}
