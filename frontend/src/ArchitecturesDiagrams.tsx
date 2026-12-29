export type ArchFamily = 'vgg' | 'inception' | 'resnet' | 'resnext'

const P = {
  conv: { stroke: '#8468ee', fill: '#efeaff' },
  bn: { stroke: '#3fb3a6', fill: '#dff5f1' },
  relu: { stroke: '#e9963a', fill: '#fff1df' },
  pool: { stroke: '#4a8fe8', fill: '#e3f0ff' },
  linear: { stroke: '#d65a8c', fill: '#ffe7ef' },
  input: { stroke: '#9aa4ba', fill: '#f1f3f9' },
}
const INK = '#1c2033'
const DIM = '#676f85'
const LINE = '#8690a6'
const ADD = '#dd7a2e'
const ADD_FILL = '#ffe9d5'
const CONCAT = '#3faa72'
const CONCAT_FILL = '#dcf4e6'

type DiagramProps = { channels: number; accent: string; soft: string }
type BlockProps = DiagramProps & { shape: string }

function Defs() {
  return (
    <defs>
      <marker
        id="arch8-arrow"
        viewBox="0 0 10 10"
        refX="8"
        refY="5"
        markerWidth="6.5"
        markerHeight="6.5"
        orient="auto-start-reverse"
      >
        <path d="M0 1 L9 5 L0 9 Z" fill={LINE} />
      </marker>
      <marker
        id="arch8-arrow-add"
        viewBox="0 0 10 10"
        refX="8"
        refY="5"
        markerWidth="6.5"
        markerHeight="6.5"
        orient="auto-start-reverse"
      >
        <path d="M0 1 L9 5 L0 9 Z" fill={ADD} />
      </marker>
    </defs>
  )
}

function Arrow({
  x1,
  y1,
  x2,
  y2,
}: {
  x1: number
  y1: number
  x2: number
  y2: number
}) {
  return (
    <line
      x1={x1}
      y1={y1}
      x2={x2}
      y2={y2}
      stroke={LINE}
      strokeWidth={2.2}
      markerEnd="url(#arch8-arrow)"
    />
  )
}

function Box({
  x,
  y,
  w,
  h = 50,
  title,
  sub,
  stroke,
  fill,
  titleSize = 14,
}: {
  x: number
  y: number
  w: number
  h?: number
  title: string
  sub?: string
  stroke: string
  fill: string
  titleSize?: number
}) {
  const cx = x + w / 2
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={11} fill={fill} stroke={stroke} strokeWidth={1.6} />
      {sub ? (
        <>
          <text
            x={cx}
            y={y + h / 2 - 2}
            textAnchor="middle"
            fontSize={titleSize}
            fontWeight={650}
            fill={INK}
          >
            {title}
          </text>
          <text x={cx} y={y + h / 2 + 14} textAnchor="middle" fontSize={10.5} fontWeight={500} fill={DIM}>
            {sub}
          </text>
        </>
      ) : (
        <text
          x={cx}
          y={y + h / 2 + 5}
          textAnchor="middle"
          fontSize={titleSize}
          fontWeight={650}
          fill={INK}
        >
          {title}
        </text>
      )}
    </g>
  )
}

function StemDiagram({ channels, accent, soft }: DiagramProps) {
  const y = 92
  const top = y - 25
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 190"
      role="img"
      aria-label="Схема stem: вход 1×28×28, Conv 3×3, BatchNorm, ReLU, выход C×28×28"
    >
      <Defs />
      <Arrow x1={200} y1={y} x2={238} y2={y} />
      <Arrow x1={416} y1={y} x2={454} y2={y} />
      <Arrow x1={580} y1={y} x2={618} y2={y} />
      <Arrow x1={716} y1={y} x2={754} y2={y} />
      <Box x={60} y={top} w={140} title="Вход" sub="1×28×28" {...P.input} />
      <Box x={240} y={top} w={176} title="Conv 3×3" sub={`1 → ${channels} каналов`} {...P.conv} />
      <Box x={456} y={top} w={124} title="BatchNorm" sub="affine" titleSize={13.5} {...P.bn} />
      <Box x={620} y={top} w={96} title="ReLU" {...P.relu} />
      <Box x={756} y={top} w={184} title="Выход" sub={`${channels}×28×28`} stroke={accent} fill={soft} />
      <text x={500} y={164} textAnchor="middle" className="arch8-cap">
        same padding сохраняет 28×28 · Conv без bias, BatchNorm с affine, затем ReLU
      </text>
    </svg>
  )
}

function VggDiagram({ shape, accent, soft }: BlockProps) {
  const y = 88
  const top = y - 24
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 190"
      role="img"
      aria-label={`Блок VGG: две свёртки 3×3 с BatchNorm и ReLU. Вход и выход ${shape}`}
    >
      <Defs />
      <text x={311} y={38} textAnchor="middle" className="arch8-tag">
        свёртка 1: Conv → BN → ReLU
      </text>
      <text x={649} y={38} textAnchor="middle" className="arch8-tag">
        свёртка 2: Conv → BN → ReLU
      </text>
      <Arrow x1={136} y1={y} x2={156} y2={y} />
      <Arrow x1={290} y1={y} x2={304} y2={y} />
      <Arrow x1={378} y1={y} x2={392} y2={y} />
      <Arrow x1={464} y1={y} x2={494} y2={y} />
      <Arrow x1={628} y1={y} x2={642} y2={y} />
      <Arrow x1={716} y1={y} x2={730} y2={y} />
      <Arrow x1={802} y1={y} x2={822} y2={y} />
      <Box x={24} y={top} w={112} h={48} title="Вход" sub={shape} {...P.input} />
      <Box x={158} y={top} w={132} h={48} title="Conv 3×3" sub="C → C" {...P.conv} />
      <Box x={306} y={top} w={72} h={48} title="BN" sub="affine" {...P.bn} />
      <Box x={394} y={top} w={70} h={48} title="ReLU" {...P.relu} />
      <Box x={496} y={top} w={132} h={48} title="Conv 3×3" sub="C → C" {...P.conv} />
      <Box x={644} y={top} w={72} h={48} title="BN" sub="affine" {...P.bn} />
      <Box x={732} y={top} w={70} h={48} title="ReLU" {...P.relu} />
      <Box x={824} y={top} w={152} h={48} title="Выход" sub={shape} stroke={accent} fill={soft} />
      <text x={500} y={160} textAnchor="middle" className="arch8-cap">
        Две свёртки 3×3 подряд заменяют одну 5×5 и расширяют рецептивное поле
      </text>
    </svg>
  )
}

function InceptionDiagram({ shape, channels, accent, soft }: BlockProps) {
  const branchShape = shape.replace(/^\d+/, String(channels / 4))
  const rows = [44, 116, 188, 260]
  const c1x = 186
  const c1w = 146
  const c2x = 656
  const c2w = 132
  const h = 44
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 322"
      role="img"
      aria-label={`Блок Inception: вход ${shape}, четыре параллельные ветки 1×1, 1×1→3×3, 1×1→5×5 и MaxPool→1×1, склейка каналов`}
    >
      <Defs />
      {rows.map((row, i) => (
        <rect
          key={row}
          x={172}
          y={row - 30}
          width={642}
          height={60}
          rx={13}
          fill={i % 2 ? '#f5f7fc' : '#f8f9fd'}
        />
      ))}
      {/* вход и разветвление */}
      <Box x={20} y={127} w={106} title="Вход" sub={shape} {...P.input} />
      <path d="M 126 152 H 160" stroke={LINE} strokeWidth={2.2} fill="none" />
      <path d="M 160 44 V 260" stroke={LINE} strokeWidth={2.2} fill="none" />

      {/* ветка 1: 1×1 */}
      <Arrow x1={160} y1={rows[0]} x2={c2x - 2} y2={rows[0]} />
      <Box x={c2x} y={rows[0] - h / 2} w={c2w} h={h} title="Conv 1×1" sub="C → C/4" titleSize={13.5} {...P.conv} />

      {/* ветка 2: 1×1 → 3×3 */}
      <Arrow x1={160} y1={rows[1]} x2={c1x - 2} y2={rows[1]} />
      <Box x={c1x} y={rows[1] - h / 2} w={c1w} h={h} title="Conv 1×1" sub="C → C/4" titleSize={13.5} {...P.conv} />
      <Arrow x1={c1x + c1w} y1={rows[1]} x2={c2x - 2} y2={rows[1]} />
      <text x={494} y={rows[1] - 10} textAnchor="middle" className="arch8-tag">
        {branchShape}
      </text>
      <Box x={c2x} y={rows[1] - h / 2} w={c2w} h={h} title="Conv 3×3" sub="C/4 → C/4" titleSize={13.5} {...P.conv} />

      {/* ветка 3: 1×1 → 5×5 */}
      <Arrow x1={160} y1={rows[2]} x2={c1x - 2} y2={rows[2]} />
      <Box x={c1x} y={rows[2] - h / 2} w={c1w} h={h} title="Conv 1×1" sub="C → C/4" titleSize={13.5} {...P.conv} />
      <Arrow x1={c1x + c1w} y1={rows[2]} x2={c2x - 2} y2={rows[2]} />
      <text x={494} y={rows[2] - 10} textAnchor="middle" className="arch8-tag">
        {branchShape}
      </text>
      <Box x={c2x} y={rows[2] - h / 2} w={c2w} h={h} title="Conv 5×5" sub="C/4 → C/4" titleSize={13.5} {...P.conv} />

      {/* ветка 4: MaxPool → 1×1 */}
      <Arrow x1={160} y1={rows[3]} x2={c1x - 2} y2={rows[3]} />
      <Box x={c1x} y={rows[3] - h / 2} w={c1w} h={h} title="MaxPool 3×3" sub="s=1, p=1" titleSize={13} {...P.pool} />
      <Arrow x1={c1x + c1w} y1={rows[3]} x2={c2x - 2} y2={rows[3]} />
      <text x={494} y={rows[3] - 10} textAnchor="middle" className="arch8-tag">
        {shape}
      </text>
      <Box x={c2x} y={rows[3] - h / 2} w={c2w} h={h} title="Conv 1×1" sub="C → C/4" titleSize={13.5} {...P.conv} />

      {/* склейка и выход */}
      {rows.map((row) => (
        <Arrow key={row} x1={c2x + c2w} y1={row} x2={816} y2={row} />
      ))}
      <rect x={818} y={20} width={38} height={264} rx={11} fill={CONCAT_FILL} stroke={CONCAT} strokeWidth={1.6} />
      <text
        x={837}
        y={152}
        textAnchor="middle"
        fontSize={13}
        fontWeight={700}
        fill="#1f7a4d"
        letterSpacing="0.08em"
        transform="rotate(-90 837 152)"
      >
        Concat
      </text>
      <Arrow x1={856} y1={152} x2={886} y2={152} />
      <Box x={888} y={127} w={94} title="Выход" sub={shape} titleSize={13.5} stroke={accent} fill={soft} />

      <text x={500} y={308} textAnchor="middle" className="arch8-cap">
        Каждая ветка даёт C/4 канала, склейка возвращает C · после каждой свёртки — BatchNorm и ReLU
      </text>
    </svg>
  )
}

function ResidualDiagram({
  family,
  shape,
  accent,
  soft,
}: BlockProps & { family: 'resnet' | 'resnext' }) {
  const y = 80
  const top = y - 25
  const grouped = family === 'resnext'
  const sub = grouped ? 'groups=4, по C/4' : 'C → C'
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 262"
      role="img"
      aria-label={
        grouped
          ? 'Схема блока ResNeXt: две групповые свёртки 3×3 с groups=4, BatchNorm, ReLU, сумма с входом по skip connection и ReLU'
          : 'Схема блока ResNet: две свёртки 3×3, BatchNorm, ReLU, сумма с входом по skip connection и ReLU'
      }
    >
      <Defs />
      <Arrow x1={124} y1={y} x2={145} y2={y} />
      <Arrow x1={293} y1={y} x2={314} y2={y} />
      <Arrow x1={374} y1={y} x2={395} y2={y} />
      <Arrow x1={459} y1={y} x2={480} y2={y} />
      <Arrow x1={628} y1={y} x2={649} y2={y} />
      <Arrow x1={709} y1={y} x2={730} y2={y} />
      <Arrow x1={776} y1={y} x2={797} y2={y} />
      <Arrow x1={861} y1={y} x2={882} y2={y} />
      <Box x={20} y={top} w={104} title="Вход" sub={shape} titleSize={13.5} {...P.input} />
      <Box x={147} y={top} w={146} title="Conv 3×3" sub={sub} {...P.conv} />
      <Box x={316} y={top} w={58} title="BN" sub="affine" {...P.bn} />
      <Box x={397} y={top} w={62} title="ReLU" titleSize={13} {...P.relu} />
      <Box x={482} y={top} w={146} title="Conv 3×3" sub={sub} {...P.conv} />
      <Box x={651} y={top} w={58} title="BN" sub="affine" {...P.bn} />
      {/* сумма */}
      <circle cx={754} cy={y} r={22} fill={ADD_FILL} stroke={ADD} strokeWidth={1.8} />
      <path d="M 742 80 H 766 M 754 68 V 92" stroke={ADD} strokeWidth={3} strokeLinecap="round" />
      <Box x={799} y={top} w={62} title="ReLU" titleSize={13} {...P.relu} />
      <Box x={884} y={top} w={96} title="Выход" sub={shape} titleSize={13.5} stroke={accent} fill={soft} />

      {/* skip connection */}
      <path
        d="M 72 105 V 184 Q 72 198 86 198 H 740 Q 754 198 754 184 V 104"
        fill="none"
        stroke={ADD}
        strokeWidth={2.3}
        strokeDasharray="7 6"
        strokeLinecap="round"
        markerEnd="url(#arch8-arrow-add)"
      />
      <rect x={390} y={185} width={228} height={26} rx={13} fill="#fff1e4" stroke="#f1c59c" strokeWidth={1.2} />
      <text x={504} y={202} textAnchor="middle" fontSize={12} fontWeight={650} fill="#a8510f">
        skip connection · x + F(x)
      </text>

      <text x={500} y={242} textAnchor="middle" className="arch8-cap">
        {grouped
          ? 'Обе свёртки 3×3 групповые (groups=4): 4 группы по C/4 каналов; сумма с входом — до последней ReLU'
          : 'Сумма x + F(x) с входом идёт до последней ReLU · Conv без bias, BN с affine, same padding'}
      </text>
    </svg>
  )
}

function PoolDiagram() {
  const values = [
    [3, 8, 1, 4],
    [5, 2, 7, 1],
    [6, 0, 9, 3],
    [4, 1, 2, 8],
  ]
  const pooled = [
    [8, 7],
    [6, 9],
  ]
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 244"
      role="img"
      aria-label="Схема MaxPool 2×2: карта C×28×28 уменьшается в карту C×14×14, из каждого окна 2×2 берётся максимум"
    >
      <Defs />
      <text x={232} y={22} textAnchor="middle" fontSize={13} fontWeight={650} fill="#363c52">
        вход: карта C × 28 × 28
      </text>
      <text x={649} y={22} textAnchor="middle" fontSize={13} fontWeight={650} fill="#363c52">
        выход: карта C × 14 × 14
      </text>

      {values.map((row, r) =>
        row.map((v, c) => {
          const inWindow = r < 2 && c < 2
          const x = 160 + c * 36
          const yy = 42 + r * 36
          return (
            <g key={`${r}-${c}`}>
              <rect
                x={x}
                y={yy}
                width={34}
                height={34}
                rx={7}
                fill={inWindow ? '#ffe7d1' : '#e6f0ff'}
                stroke={inWindow ? '#ea9a4c' : '#a9c7f3'}
                strokeWidth={1.4}
              />
              <text
                x={x + 17}
                y={yy + 22}
                textAnchor="middle"
                fontSize={14.5}
                fontWeight={650}
                fill={inWindow ? '#9a4a0c' : '#2b3350'}
              >
                {v}
              </text>
            </g>
          )
        }),
      )}
      <rect x={156} y={38} width={78} height={78} rx={11} fill="none" stroke={ADD} strokeWidth={2.4} />

      <Arrow x1={356} y1={114} x2={506} y2={114} />
      <text x={431} y={99} textAnchor="middle" fontSize={14} fontWeight={700} fill="#3b6fc4">
        max
      </text>
      <text x={431} y={134} textAnchor="middle" fontSize={11} fill={DIM}>
        окно 2×2, шаг 2
      </text>

      {pooled.map((row, r) =>
        row.map((v, c) => {
          const x = 600 + c * 50
          const yy = 65 + r * 50
          const first = r === 0 && c === 0
          return (
            <g key={`${r}-${c}`}>
              <rect
                x={x}
                y={yy}
                width={48}
                height={48}
                rx={9}
                fill={first ? '#cfe2ff' : '#e6f0ff'}
                stroke={first ? '#5b95e8' : '#a9c7f3'}
                strokeWidth={1.5}
              />
              <text
                x={x + 24}
                y={yy + 31}
                textAnchor="middle"
                fontSize={18}
                fontWeight={700}
                fill="#1f4b99"
              >
                {v}
              </text>
            </g>
          )
        }),
      )}

      <rect x={748} y={88} width={200} height={52} rx={12} fill="#f6f7fb" stroke="#dfe3ee" strokeWidth={1.2} />
      <text x={848} y={110} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#363c52">
        каналов C
      </text>
      <text x={848} y={128} textAnchor="middle" fontSize={11.5} fill={DIM}>
        столько же
      </text>

      <text x={232} y={206} textAnchor="middle" fontSize={12} fill={DIM}>
        каждое окно 2×2 даёт одно значение
      </text>
      <text x={649} y={206} textAnchor="middle" fontSize={12} fill={DIM}>
        из четырёх чисел — максимум
      </text>
      <text x={500} y={232} textAnchor="middle" className="arch8-cap">
        MaxPool2d(2) не имеет параметров и уменьшает карту вдвое: 28×28 → 14×14
      </text>
    </svg>
  )
}

function GapDiagram({ channels, accent, soft }: DiagramProps) {
  const gridFill = [0.24, 0.36, 0.48, 0.3, 0.4, 0.58, 0.52, 0.34, 0.46, 0.64, 0.72, 0.5, 0.42, 0.3, 0.56, 0.66]
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 236"
      role="img"
      aria-label="Схема global average pooling: C карт 14×14 усредняются в C чисел, выход C×1×1"
    >
      <Defs />
      <text x={182} y={20} textAnchor="middle" fontSize={13} fontWeight={650} fill="#363c52">
        карты признаков: C × 14 × 14
      </text>
      {/* стопка карт */}
      <rect x={96} y={66} width={96} height={96} rx={11} fill="#cdeee9" stroke="#8fd3c8" strokeWidth={1.4} opacity={0.85} />
      <rect x={120} y={48} width={96} height={96} rx={11} fill="#d9f3ef" stroke="#6cc5b9" strokeWidth={1.4} />
      <rect x={144} y={30} width={96} height={96} rx={11} fill="#effaf8" stroke="#3fb3a6" strokeWidth={1.8} />
      {gridFill.map((op, i) => (
        <rect
          key={i}
          x={156 + (i % 4) * 21}
          y={42 + Math.floor(i / 4) * 21}
          width={18}
          height={18}
          rx={4.5}
          fill="#3fb3a6"
          opacity={op}
        />
      ))}

      <Arrow x1={306} y1={96} x2={468} y2={96} />
      <text x={387} y={81} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#1b7f77">
        среднее по карте
      </text>
      <text x={387} y={116} textAnchor="middle" fontSize={11.5} fill={DIM}>
        196 значений → 1 число
      </text>

      {/* вектор усреднённых значений */}
      <rect x={536} y={26} width={82} height={34} rx={9} fill="#dff5f1" stroke="#3fb3a6" strokeWidth={1.5} />
      <text x={577} y={48} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#1b675f">
        канал 1
      </text>
      <rect x={536} y={68} width={82} height={34} rx={9} fill="#e3f0ff" stroke="#6aa3ec" strokeWidth={1.5} />
      <text x={577} y={90} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#28568f">
        канал 2
      </text>
      <text x={577} y={125} textAnchor="middle" fontSize={18} fontWeight={700} fill={DIM}>
        ⋮
      </text>
      <rect x={536} y={132} width={82} height={34} rx={9} fill="#dff5f1" stroke="#3fb3a6" strokeWidth={1.5} />
      <text x={577} y={154} textAnchor="middle" fontSize={12.5} fontWeight={700} fill="#1b675f">
        канал {channels}
      </text>

      <Arrow x1={636} y1={96} x2={688} y2={96} />
      <Box x={690} y={71} w={134} title="Выход" sub="C×1×1" stroke={accent} fill={soft} />
      <text x={757} y={148} textAnchor="middle" fontSize={11.5} fill={DIM}>
        одно среднее на канал
      </text>

      <text x={500} y={220} textAnchor="middle" className="arch8-cap">
        AdaptiveAvgPool2d(1) усредняет каждую карту 14×14 целиком: параметров и MAC нет, остаётся C × 1 × 1
      </text>
    </svg>
  )
}

function LinearDiagram({ channels, accent, soft }: DiagramProps) {
  const colors = ['#3fb3a6', '#8468ee', '#4a8fe8', '#8468ee', '#3fb3a6', '#d65a8c', '#4a8fe8', '#3fb3a6', '#8468ee', '#4a8fe8', '#3fb3a6', '#d65a8c']
  const hot = 7
  return (
    <svg
      className="arch8-svg"
      viewBox="0 0 1000 232"
      role="img"
      aria-label="Схема линейного выхода: вектор из C признаков умножается на веса C×10 и даёт 10 логитов — по одному на цифру"
    >
      <Defs />
      <text x={169} y={62} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#363c52">
        вектор из C признаков
      </text>
      <rect x={36} y={76} width={266} height={60} rx={13} fill="#f6f7fb" stroke="#dfe3ee" strokeWidth={1.4} />
      {colors.map((col, i) => (
        <rect key={i} x={63 + i * 18} y={91} width={14} height={30} rx={4.5} fill={col} opacity={0.8} />
      ))}
      <text x={169} y={156} textAnchor="middle" fontSize={11.5} fill={DIM}>
        после GAP и Flatten
      </text>

      <Arrow x1={302} y1={106} x2={370} y2={106} />

      <rect x={374} y={56} width={238} height={100} rx={15} fill={P.linear.fill} stroke={P.linear.stroke} strokeWidth={1.8} />
      <text x={493} y={88} textAnchor="middle" fontSize={17} fontWeight={700} fill="#8a2f5c">
        Linear
      </text>
      <text x={493} y={110} textAnchor="middle" fontSize={14} fontWeight={650} fill={INK}>
        C → 10
      </text>
      <text x={493} y={130} textAnchor="middle" fontSize={11.5} fill={DIM}>
        веса C×10 + 10 смещений
      </text>

      <Arrow x1={612} y1={106} x2={686} y2={106} />

      <text x={833} y={72} textAnchor="middle" fontSize={12.5} fontWeight={650} fill="#363c52">
        10 логитов: оценки классов 0…9
      </text>
      {Array.from({ length: 10 }, (_, i) => {
        const x = 690 + i * 29
        const active = i === hot
        return (
          <g key={i}>
            <rect
              x={x}
              y={88}
              width={26}
              height={36}
              rx={8}
              fill={active ? '#ffd6e6' : '#f1f3f9'}
              stroke={active ? P.linear.stroke : '#dfe3ee'}
              strokeWidth={active ? 1.6 : 1.2}
            />
            <text
              x={x + 13}
              y={111}
              textAnchor="middle"
              fontSize={13.5}
              fontWeight={active ? 750 : 550}
              fill={active ? '#a33162' : DIM}
            >
              {i}
            </text>
          </g>
        )
      })}
      <text x={833} y={146} textAnchor="middle" fontSize={11.5} fill={DIM}>
        максимум → предсказанная цифра
      </text>
      <text x={500} y={214} textAnchor="middle" className="arch8-cap">
        Линейный слой превращает {channels} признаков в 10 логитов — по одному числу на каждую цифру
      </text>
    </svg>
  )
}

export function BlockDiagram(props: BlockProps & { family: ArchFamily; step: number }) {
  const step = Math.min(Math.max(props.step, 0), 5)
  if (step === 0) return <StemDiagram {...props} />
  if (step === 1 || step === 3) {
    if (props.family === 'vgg') return <VggDiagram {...props} />
    if (props.family === 'inception') return <InceptionDiagram {...props} />
    return <ResidualDiagram {...props} family={props.family} />
  }
  if (step === 2) return <PoolDiagram />
  if (step === 4) return <GapDiagram {...props} />
  return <LinearDiagram {...props} />
}

export type LegendItem = { label: string; color: string; kind?: 'skip' | 'split' }

const CONV: LegendItem = { label: 'Свёртка', color: P.conv.stroke }
const BN: LegendItem = { label: 'BatchNorm', color: P.bn.stroke }
const RELU: LegendItem = { label: 'ReLU', color: P.relu.stroke }
const POOL: LegendItem = { label: 'MaxPool', color: P.pool.stroke }
const ADD_L: LegendItem = { label: 'Сумма', color: ADD }
const SKIP: LegendItem = { label: 'skip connection', color: ADD, kind: 'skip' }
const SPLIT: LegendItem = { label: 'groups=4', color: '#8468ee', kind: 'split' }
const CONCAT_L: LegendItem = { label: 'Склейка каналов', color: CONCAT }
const GAP_L: LegendItem = { label: 'Среднее по карте', color: '#1f9d8f' }
const LINEAR_L: LegendItem = { label: 'Линейный слой', color: P.linear.stroke }

export function diagramLegend(family: ArchFamily, step: number): LegendItem[] {
  if (step === 0) return [CONV, BN, RELU]
  if (step === 2) return [POOL]
  if (step === 4) return [GAP_L]
  if (step === 5) return [LINEAR_L]
  if (family === 'vgg') return [CONV, BN, RELU]
  if (family === 'inception') return [CONV, POOL, CONCAT_L]
  if (family === 'resnext') return [CONV, SPLIT, BN, RELU, ADD_L, SKIP]
  return [CONV, BN, RELU, ADD_L, SKIP]
}

export function TensorGlyph({
  step,
  channels,
  color,
}: {
  step: number
  channels: number
  color: string
}) {
  if (step === 2) {
    return (
      <svg viewBox="0 0 76 48" className="arch8-glyph" aria-hidden="true">
        <rect x={8} y={12} width={17} height={16} rx={4} fill={color} opacity={0.24} />
        <rect x={8} y={30} width={17} height={11} rx={3.5} fill={color} opacity={0.18} />
        <rect x={27} y={12} width={17} height={16} rx={4} fill={color} opacity={0.56} />
        <rect x={27} y={30} width={17} height={11} rx={3.5} fill={color} opacity={0.36} />
        <path d="M49 25 H58" stroke={color} strokeWidth={2.2} strokeLinecap="round" />
        <path d="M55 20 L61 25 L55 30" fill="none" stroke={color} strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" />
        <rect x={64} y={18} width={10} height={14} rx={3.5} fill={color} opacity={0.85} />
      </svg>
    )
  }
  if (step === 4) {
    return (
      <svg viewBox="0 0 76 48" className="arch8-glyph" aria-hidden="true">
        <rect x={8} y={8} width={22} height={22} rx={5} fill={color} opacity={0.2} />
        <rect x={14} y={14} width={22} height={22} rx={5} fill={color} opacity={0.46} />
        <path d="M40 24 H51" stroke={color} strokeWidth={2.2} strokeLinecap="round" />
        <path d="M48 19 L54 24 L48 29" fill="none" stroke={color} strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" />
        <circle cx={63} cy={24} r={6.5} fill={color} />
      </svg>
    )
  }
  if (step === 5) {
    const heights = [14, 22, 10, 28, 18, 34, 16, 26, 12, 20]
    return (
      <svg viewBox="0 0 76 48" className="arch8-glyph" aria-hidden="true">
        {heights.map((h, i) => (
          <rect
            key={i}
            x={8 + i * 6.2}
            y={42 - h}
            width={4.5}
            height={h}
            rx={2}
            fill={color}
            opacity={i === 5 ? 1 : 0.32}
          />
        ))}
      </svg>
    )
  }
  const size = channels >= 64 ? 24 : channels >= 32 ? 21 : 18
  const x0 = 38 - (size + 12) / 2
  const y0 = 24 - (size + 12) / 2
  return (
    <svg viewBox="0 0 76 48" className="arch8-glyph" aria-hidden="true">
      <rect x={x0} y={y0} width={size} height={size} rx={5} fill={color} opacity={0.2} />
      <rect x={x0 + 6} y={y0 + 6} width={size} height={size} rx={5} fill={color} opacity={0.5} />
      <rect x={x0 + 12} y={y0 + 12} width={size} height={size} rx={5} fill={color} />
    </svg>
  )
}
