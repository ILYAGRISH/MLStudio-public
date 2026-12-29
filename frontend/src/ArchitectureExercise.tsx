import { useState } from 'react'
import { ArrowRight, Code2, FlaskConical } from 'lucide-react'

export type ArchitectureBranch = { name: string; channels: number }

export type ArchitectureReport =
  | {
      kind: 'architecture'
      task: 'concat'
      branches: ArchitectureBranch[]
      code: string
    }
  | {
      kind: 'architecture'
      task: 'residual-block'
      x: number[][]
      residual: number[][]
      cell: { row: number; col: number }
      code: string
    }
  | {
      kind: 'architecture'
      task: 'groups'
      in_channels: number
      out_channels: number
      kernel: number
      groups: number
      bias: boolean
      code: string
    }

function ConcatView({ report }: { report: Extract<ArchitectureReport, { task: 'concat' }> }) {
  const { branches } = report
  if (!branches.length) return <p className="message">Ветви модуля не заданы.</p>
  return (
    <div className="arch-concat">
      <div className="arch-concat-input">
        <small>Вход</small>
        <b>C × H × W</b>
        <span>общая карта признаков</span>
      </div>
      <div className="arch-branches" aria-label="Ветви Inception и их каналы">
        {branches.map((branch, index) => (
          <div className={`arch-branch arch-tone-${index % 4}`} key={`${branch.name}-${index}`}>
            <small>{branch.name}</small>
            <strong>{branch.channels}</strong>
            <span>каналов</span>
          </div>
        ))}
      </div>
      <div className="arch-merge" aria-hidden="true">
        <span>конкатенация по оси каналов</span>
        <i />
      </div>
      <div
        className="arch-channel-bar"
        role="img"
        aria-label={`Каналы после склейки: ${branches
          .map((branch) => `${branch.name} — ${branch.channels}`)
          .join(', ')}`}
      >
        {branches.map((branch, index) => (
          <div
            className={`arch-segment arch-tone-${index % 4}`}
            key={`${branch.name}-${index}`}
            style={{ flexGrow: Math.max(1, branch.channels) }}
          >
            <span>{branch.channels}</span>
          </div>
        ))}
      </div>
      <div className="arch-output">
        <div>
          <small>Выход модуля</small>
          <b>?</b>
          <span>каналов · H × W не меняется</span>
        </div>
      </div>
      <p className="arch-note">
        Каждая ветвь сохраняет одинаковые высоту и ширину карты. При склейке по каналам сегменты
        ставятся друг за другом, поэтому складываются только числа каналов.
      </p>
    </div>
  )
}

function SmallMatrix({
  data,
  cell,
  label,
  tone,
}: {
  data: number[][]
  cell: { row: number; col: number }
  label: string
  tone: 'input' | 'residual'
}) {
  return (
    <figure className="arch-figure">
      <table className="arch-matrix" aria-label={label}>
        <tbody>
          {data.map((line, r) => (
            <tr key={r}>
              {line.map((value, c) => {
                const marked = r === cell.row && c === cell.col
                return (
                  <td key={c} className={marked ? `marked ${tone}` : undefined}>
                    {value}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption>{label}</figcaption>
    </figure>
  )
}

function ResidualView({
  report,
}: {
  report: Extract<ArchitectureReport, { task: 'residual-block' }>
}) {
  const { x, residual, cell } = report
  const rows = x.length
  const cols = x[0]?.length ?? 0
  return (
    <div className="arch-residual">
      <div className="arch-matrix-pair">
        <SmallMatrix data={x} cell={cell} label="Матрица X — вход блока" tone="input" />
        <span className="arch-op" aria-hidden="true">
          +
        </span>
        <SmallMatrix data={residual} cell={cell} label="Матрица F(X) — выход ветви" tone="residual" />
      </div>
      <div className="arch-formula">
        y = ReLU( x + F(x) )
      </div>
      <div className="arch-result-cell">
        <small>
          Выделенный элемент · строка {cell.row + 1}, столбец {cell.col + 1}
        </small>
        <b>
          ReLU( X[{cell.row + 1};{cell.col + 1}] + F(X)[{cell.row + 1};{cell.col + 1}] ) = ?
        </b>
      </div>
      <dl className="arch-facts">
        <div>
          <dt>Размер матриц</dt>
          <dd>
            {rows}×{cols}
          </dd>
        </div>
        <div>
          <dt>Строка</dt>
          <dd>{cell.row + 1}</dd>
        </div>
        <div>
          <dt>Столбец</dt>
          <dd>{cell.col + 1}</dd>
        </div>
        <div className="highlight">
          <dt>Активация</dt>
          <dd>ReLU</dd>
        </div>
      </dl>
      <p className="arch-note">
        Сначала к входу X поэлементно прибавляется результат ветви F(X). Затем ReLU оставляет
        неотрицательные значения как есть, а отрицательные заменяет нулём.
      </p>
    </div>
  )
}

function GroupsView({ report }: { report: Extract<ArchitectureReport, { task: 'groups' }> }) {
  const { in_channels: input, out_channels: output, kernel, groups, bias } = report
  const count = Math.max(1, groups)
  const perInput = input / count
  const perOutput = output / count
  return (
    <div className="arch-groups">
      <dl className="arch-facts">
        <div>
          <dt>in_channels</dt>
          <dd>{input}</dd>
        </div>
        <div>
          <dt>out_channels</dt>
          <dd>{output}</dd>
        </div>
        <div>
          <dt>Ядро</dt>
          <dd>
            {kernel}×{kernel}
          </dd>
        </div>
        <div>
          <dt>groups</dt>
          <dd>{groups}</dd>
        </div>
        <div>
          <dt>bias</dt>
          <dd>{bias ? 'да' : 'нет'}</dd>
        </div>
      </dl>
      <div className="arch-group-grid" aria-label={`Схема групп свёрточного слоя: ${groups} групп`}>
        {Array.from({ length: count }, (_, index) => (
          <div
            className={index === 0 ? 'arch-group-card active' : 'arch-group-card'}
            key={index}
          >
            <small>Группа {index + 1}</small>
            <div className="arch-group-flow">
              <span>
                <b>{perInput}</b> вх.
              </span>
              <ArrowRight size={15} aria-hidden="true" />
              <span>
                <b>{perOutput}</b> вых.
              </span>
            </div>
            <div className="arch-kernel-badge">
              ядро {kernel}×{kernel}
            </div>
            <div className="arch-group-weights">{index === 0 ? '? весов' : 'столько же'}</div>
          </div>
        ))}
      </div>
      <div className="arch-formula">
        веса одной группы = (C<sub>in</sub> / groups) · (C<sub>out</sub> / groups) · k · k
      </div>
      <p className="arch-note">
        Группы работают независимо: каждая видит только свою часть входных каналов и создаёт только
        свою часть выходных. Смещения в число весов не входят.
      </p>
    </div>
  )
}

function meta(report: ArchitectureReport) {
  if (report.task === 'concat')
    return `Inception · конкатенация по каналам · ветвей: ${report.branches.length}`
  if (report.task === 'residual-block')
    return `ResNet · y = ReLU(x + F(x)) · матрицы ${report.x.length}×${report.x[0]?.length ?? 0}`
  return `Grouped Conv2d · ${report.in_channels}→${report.out_channels} · ядро ${report.kernel}×${report.kernel} · groups = ${report.groups} · ${report.bias ? 'со смещениями' : 'без смещений'}`
}

export function ArchitectureExercise({
  run,
  report,
}: {
  run: { title: string }
  report: ArchitectureReport
}) {
  const [code, show] = useState(false)
  return (
    <section className="panel exercise-experiment exercise-mnist exercise-arch">
      <div className="exercise-mnist-head">
        <h3>{run.title}</h3>
        <div className="exercise-mnist-actions">
          <a className="link" href="#lab/l08">
            <FlaskConical size={15} />
            Лаборатория L08
          </a>
          <button type="button" className="link" aria-expanded={code} onClick={() => show(!code)}>
            <Code2 size={15} />
            {code ? 'Скрыть код' : 'Код Python'}
          </button>
        </div>
      </div>
      <p className="exercise-mnist-meta">{meta(report)}</p>
      {code ? (
        <div className="exercise-mnist-code">
          <pre tabIndex={0}>{report.code}</pre>
        </div>
      ) : (
        <div className="exercise-mnist-body">
          {report.task === 'concat' ? (
            <ConcatView report={report} />
          ) : report.task === 'residual-block' ? (
            <ResidualView report={report} />
          ) : (
            <GroupsView report={report} />
          )}
        </div>
      )}
    </section>
  )
}
