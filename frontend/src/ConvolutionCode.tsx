import { useMemo } from 'react'
import { ChevronDown, Code2, Download } from 'lucide-react'
import { download } from './api'
import './convolution-code.css'

type Pool = 'max' | 'avg'

type Props = {
  pixels: number[][]
  kernel: number[][]
  stride: number
  padding: number
  relu: boolean
  pool: Pool
  row: number
  col: number
}

const FILENAME = 'L06-convolution.py'

function formatCell(value: number): string {
  const rounded = Number(value.toFixed(4))
  return String(Object.is(rounded, -0) ? 0 : rounded)
}

function matrix(rows: number[][], decimals: boolean): string {
  return rows
    .map(
      (row) =>
        '    [' +
        row.map((v) => (decimals ? formatCell(v) : String(Math.round(v)))).join(', ') +
        '],',
    )
    .join('\n')
}

export function convolutionPython({
  pixels,
  kernel,
  stride,
  padding,
  relu,
  pool,
  row,
  col,
}: Props): string {
  const height = pixels.length
  const width = pixels[0]?.length ?? 0
  const large = height >= 10 || width >= 10
  const input = large
    ? `# Вход ${height}×${width}: целые пиксели MNIST 0..255, делим на 255.
PIXELS_255 = [
${matrix(
  pixels.map((line) => line.map((v) => Math.round(v * 255))),
  false,
)}
]
pixels = torch.tensor(PIXELS_255, dtype=torch.float32) / 255.0`
    : `# Вход ${height}×${width}, значения 0..1.
PIXELS = [
${matrix(pixels, true)}
]
pixels = torch.tensor(PIXELS, dtype=torch.float32)`

  return `# Свёртка 3×3 + ReLU + пулинг 2×2 на PyTorch.
# Запуск из папки ML Studio: .venv-nn\\Scripts\\python.exe ${FILENAME}
import torch
import torch.nn.functional as F

${input}

# Ядро свёртки 3×3.
KERNEL = [
${matrix(kernel, true)}
]
kernel = torch.tensor(KERNEL, dtype=torch.float32)

stride = ${stride}
padding = ${padding}
relu = ${relu ? 'True' : 'False'}
pool = "${pool}"  # "max" или "avg"
row, col = ${row}, ${col}  # точка карты после свёртки (до пулинга)

# 1. Свёртка 3×3 без unfold: torch.nn.functional.conv2d сама скользит ядром.
conv = F.conv2d(pixels[None, None], kernel[None, None], stride=stride, padding=padding)

# Значение выбранного окна до и после ReLU.
print(f"Окно [{row}, {col}] до ReLU: {conv[0, 0, row, col].item():.4f}")
if relu:
    out = F.relu(conv)
    print(f"Окно [{row}, {col}] после ReLU: {out[0, 0, row, col].item():.4f}")
else:
    out = conv
    print("ReLU выключен — значение не меняется")


def show(title, t):
    h, w = t.shape[-2:]
    print(f"\\n{title}: форма {tuple(t.shape)}, карта {h}×{w}")
    for line in t[0, 0].tolist():
        print("  " + str([round(v, 4) for v in line]))


show("После свёртки" + (" и ReLU" if relu else ""), out)

# 2. Пулинг 2×2 с шагом 2: только полные окна, без неполных краёв.
h, w = out.shape[-2:]
if h >= 2 and w >= 2:
    pooled = (F.max_pool2d if pool == "max" else F.avg_pool2d)(out, kernel_size=2, stride=2)
    show(f"{pool}_pool2d (2×2, шаг 2)", pooled)
else:
    print(f"\\n{pool}_pool2d: карта {h}×{w} меньше 2×2 — полных окон нет, пулинг не выполняется.")
`
}

export default function ConvolutionCode({
  pixels,
  kernel,
  stride,
  padding,
  relu,
  pool,
  row,
  col,
}: Props) {
  const code = useMemo(
    () => convolutionPython({ pixels, kernel, stride, padding, relu, pool, row, col }),
    [pixels, kernel, stride, padding, relu, pool, row, col],
  )

  return (
    <details className="cv6-code">
      <summary className="cv6-code-summary">
        <span className="cv6-code-title">
          <Code2 size={15} aria-hidden="true" />
          Python
        </span>
        <button
          type="button"
          className="cv6-code-download"
          onClick={(event) => {
            event.preventDefault()
            event.stopPropagation()
            download(
              new Blob([code], { type: 'text/x-python;charset=utf-8' }),
              FILENAME,
            )
          }}
        >
          <Download size={14} aria-hidden="true" />
          Скачать .py
        </button>
        <ChevronDown size={15} className="cv6-code-chevron" aria-hidden="true" />
      </summary>
      <pre className="cv6-code-pre" tabIndex={0}>
        {code}
      </pre>
    </details>
  )
}
