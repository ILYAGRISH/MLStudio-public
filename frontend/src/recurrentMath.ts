/* L09: скалярные RNN, LSTM и GRU (input_size = hidden_size = 1), формулы как в PyTorch. */

export type CellKind = 'rnn' | 'lstm' | 'gru'
export type LstmGate = 'i' | 'f' | 'g' | 'o'
export type GruGate = 'r' | 'z' | 'n'
export type GateField = 'wIh' | 'wHh' | 'bIh' | 'bHh'

export type RnnParams = Record<GateField, number>
export type GateParams = Record<GateField, number>
export type LstmParams = Record<LstmGate, GateParams>
export type GruParams = Record<GruGate, GateParams>
export type RecParams = { rnn: RnnParams; lstm: LstmParams; gru: GruParams }

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
export const sigmoid = (v: number) => 1 / (1 + Math.exp(-v))
export const tanh = (v: number) => Math.tanh(v)

const gate = (wIh: number, wHh: number, bIh: number, bHh: number): GateParams => ({ wIh, wHh, bIh, bHh })

/** Значения по умолчанию подобраны так, чтобы на «Импульсе» три ячейки заметно расходились. */
export function defaultParams(): RecParams {
  return {
    rnn: gate(1.5, 0.5, 0, 0),
    lstm: {
      i: gate(1.5, 0.2, -0.4, 0),
      f: gate(0.3, 0.3, 1.2, 0),
      g: gate(1.4, 0.3, 0, 0),
      o: gate(0.8, 0.1, 0.4, 0),
    },
    gru: {
      r: gate(1, 0.5, 0, 0),
      z: gate(-0.6, 0.4, 0.9, 0),
      n: gate(1.4, 0.4, 0, 0),
    },
  }
}

export type PresetId = 'pulse' | 'flip' | 'alternate'
export type Preset = { id: PresetId; name: string; hint: string; values: number[] }

export const PRESETS: Preset[] = [
  { id: 'pulse', name: 'Импульс', hint: 'один всплеск x = 1 среди нулей', values: [0, 0, 1, 0, 0, 0, 0, 0] },
  { id: 'flip', name: 'Смена знака', hint: 'четыре +1, затем четыре −1', values: [1, 1, 1, 1, -1, -1, -1, -1] },
  { id: 'alternate', name: 'Чередование', hint: '+1 и −1 меняются каждый шаг', values: [1, -1, 1, -1, 1, -1, 1, -1] },
]

export const DEFAULT_PRESET: PresetId = 'pulse'
export const DEFAULT_STEP = 3 // шаг 4 (сразу после импульса) — 0-based индекс
export const MIN_LEN = 4
export const MAX_LEN = 12
export const INPUT_LIMIT = 2
export const PARAM_LIMIT = 4

/* ---------- Форматирование чисел (как в Python-скрипте) ---------- */

export function fmt(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return (0).toFixed(digits)
  const s = v.toFixed(digits)
  const fixed = Number(s) === 0 ? (0).toFixed(digits) : s
  return fixed.replace('-', '−')
}

/** Короткая запись числа без хвостовых нулей: 1.5, −0.4, 0. */
export function num(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return '0'
  const r = Number(v.toFixed(digits))
  return String(Object.is(r, -0) ? 0 : r).replace('-', '−')
}

/** Слагаемое в сумме: отрицательное берётся в скобки. */
export function paren(v: number, digits = 3): string {
  const s = fmt(v, digits)
  return v < 0 ? `(${s})` : s
}

/** Коэффициент-вес в формуле: отрицательный берётся в скобки. */
export function coef(v: number): string {
  const s = num(v)
  return v < 0 ? `(${s})` : s
}

/* ---------- Прямой проход (локально, без обучения) ---------- */

export type GateCalc = { inPart: number; recPart: number; pre: number; value: number }

export type RnnStep = {
  x: number
  hPrev: number
  inPart: number
  recPart: number
  pre: number
  h: number
}

export type LstmStep = {
  x: number
  hPrev: number
  cPrev: number
  i: GateCalc
  f: GateCalc
  g: GateCalc
  o: GateCalc
  fg: number
  ig: number
  c: number
  tanhC: number
  h: number
}

export type GruNCalc = {
  inPart: number
  hiddenPart: number
  recPart: number
  pre: number
  value: number
}

export type GruStep = {
  x: number
  hPrev: number
  r: GateCalc
  z: GateCalc
  n: GruNCalc
  nKeep: number
  hKeep: number
  h: number
}

export type Traces = { rnn: RnnStep[]; lstm: LstmStep[]; gru: GruStep[] }

const linear = (g: GateParams, x: number, h: number): GateCalc => {
  const inPart = g.wIh * x + g.bIh
  const recPart = g.wHh * h + g.bHh
  const pre = inPart + recPart
  return { inPart, recPart, pre, value: 0 }
}

export function runRnn(seq: number[], p: RnnParams): RnnStep[] {
  let h = 0
  const out: RnnStep[] = []
  for (const x of seq) {
    const inPart = p.wIh * x + p.bIh
    const recPart = p.wHh * h + p.bHh
    const pre = inPart + recPart
    const next = tanh(pre)
    out.push({ x, hPrev: h, inPart, recPart, pre, h: next })
    h = next
  }
  return out
}

export function runLstm(seq: number[], p: LstmParams): LstmStep[] {
  let h = 0
  let c = 0
  const out: LstmStep[] = []
  for (const x of seq) {
    const i = linear(p.i, x, h)
    i.value = sigmoid(i.pre)
    const f = linear(p.f, x, h)
    f.value = sigmoid(f.pre)
    const g = linear(p.g, x, h)
    g.value = tanh(g.pre)
    const o = linear(p.o, x, h)
    o.value = sigmoid(o.pre)
    const fg = f.value * c
    const ig = i.value * g.value
    const cNext = fg + ig
    const tanhC = tanh(cNext)
    const hNext = o.value * tanhC
    out.push({ x, hPrev: h, cPrev: c, i, f, g, o, fg, ig, c: cNext, tanhC, h: hNext })
    h = hNext
    c = cNext
  }
  return out
}

export function runGru(seq: number[], p: GruParams): GruStep[] {
  let h = 0
  const out: GruStep[] = []
  for (const x of seq) {
    const r = linear(p.r, x, h)
    r.value = sigmoid(r.pre)
    const z = linear(p.z, x, h)
    z.value = sigmoid(z.pre)
    const inPart = p.n.wIh * x + p.n.bIh
    const hiddenPart = p.n.wHh * h + p.n.bHh
    const recPart = r.value * hiddenPart
    const pre = inPart + recPart
    const nValue = tanh(pre)
    const nKeep = (1 - z.value) * nValue
    const hKeep = z.value * h
    const hNext = nKeep + hKeep
    out.push({
      x,
      hPrev: h,
      r,
      z,
      n: { inPart, hiddenPart, recPart, pre, value: nValue },
      nKeep,
      hKeep,
      h: hNext,
    })
    h = hNext
  }
  return out
}

export function runAll(seq: number[], p: RecParams): Traces {
  return { rnn: runRnn(seq, p.rnn), lstm: runLstm(seq, p.lstm), gru: runGru(seq, p.gru) }
}

/** Верхняя граница симметричной оси Y для графика. */
export function niceCeil(v: number): number {
  const a = Math.max(1, Math.abs(v))
  const steps = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30]
  return steps.find((s) => s >= a - 1e-9) ?? Math.ceil(a)
}

/* ---------- Генератор самостоятельного Python-скрипта ---------- */

const pyLit = (v: number) => {
  const r = Number(v.toFixed(6))
  return String(Object.is(r, -0) ? 0 : r)
}
const pyList = (values: number[]) => '[' + values.map(pyLit).join(', ') + ']'

export function buildPython(seq: number[], params: RecParams, stepIndex: number): string {
  const step = clamp(stepIndex, 0, Math.max(0, seq.length - 1)) + 1
  const r = params.rnn
  const l = params.lstm
  const g = params.gru
  const lstmWI = [l.i.wIh, l.f.wIh, l.g.wIh, l.o.wIh]
  const lstmWH = [l.i.wHh, l.f.wHh, l.g.wHh, l.o.wHh]
  const lstmBI = [l.i.bIh, l.f.bIh, l.g.bIh, l.o.bIh]
  const lstmBH = [l.i.bHh, l.f.bHh, l.g.bHh, l.o.bHh]
  const gruWI = [g.r.wIh, g.z.wIh, g.n.wIh]
  const gruWH = [g.r.wHh, g.z.wHh, g.n.wHh]
  const gruBI = [g.r.bIh, g.z.bIh, g.n.bIh]
  const gruBH = [g.r.bHh, g.z.bHh, g.n.bHh]

  return `# L09. Память RNN, LSTM и GRU на настоящих модулях PyTorch (torch.nn.RNN / LSTM / GRU).
# Настройки совпадают с текущими настройками страницы #lab/l09.
# Запуск из папки ML Studio: .venv-nn\\Scripts\\python.exe L09-recurrent.py
import sys

import torch
import torch.nn as nn

# Чтобы «−», «σ», «→» и кириллица печатались и при перенаправлении вывода в файл.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Входы x_1..x_T (input_size = 1), начальные h_0 = 0, c_0 = 0.
X = ${pyList(seq)}
STEP = ${step}  # выбранный шаг (1..T) для подробного расчёта

# RNN: h_t = tanh(W_ih·x_t + b_ih + W_hh·h_{t-1} + b_hh)
RNN_W_IH, RNN_W_HH = ${pyLit(r.wIh)}, ${pyLit(r.wHh)}
RNN_B_IH, RNN_B_HH = ${pyLit(r.bIh)}, ${pyLit(r.bHh)}

# LSTM (порядок ворот в PyTorch: i, f, g, o)
LSTM_W_IH = ${pyList(lstmWI)}  # W_ii, W_if, W_ig, W_io
LSTM_W_HH = ${pyList(lstmWH)}  # W_hi, W_hf, W_hg, W_ho
LSTM_B_IH = ${pyList(lstmBI)}  # b_ii, b_if, b_ig, b_io
LSTM_B_HH = ${pyList(lstmBH)}  # b_hi, b_hf, b_hg, b_ho

# GRU (порядок ворот в PyTorch: r, z, n)
GRU_W_IH = ${pyList(gruWI)}  # W_ir, W_iz, W_in
GRU_W_HH = ${pyList(gruWH)}  # W_hr, W_hz, W_hn
GRU_B_IH = ${pyList(gruBI)}  # b_ir, b_iz, b_in
GRU_B_HH = ${pyList(gruBH)}  # b_hr, b_hz, b_hn

x = torch.tensor(X, dtype=torch.float32).reshape(len(X), 1, 1)  # (seq_len, batch=1, input=1)
h0 = torch.zeros(1, 1, 1, dtype=torch.float32)

# 1. Настоящие модули PyTorch: заполняем веса и смещения текущими значениями.
rnn = nn.RNN(input_size=1, hidden_size=1, num_layers=1, nonlinearity="tanh", batch_first=False)
lstm = nn.LSTM(input_size=1, hidden_size=1, num_layers=1, batch_first=False)
gru = nn.GRU(input_size=1, hidden_size=1, num_layers=1, batch_first=False)
with torch.no_grad():
    rnn.weight_ih_l0.copy_(torch.tensor([[RNN_W_IH]], dtype=torch.float32))
    rnn.weight_hh_l0.copy_(torch.tensor([[RNN_W_HH]], dtype=torch.float32))
    rnn.bias_ih_l0.fill_(RNN_B_IH)
    rnn.bias_hh_l0.fill_(RNN_B_HH)
    lstm.weight_ih_l0.copy_(torch.tensor(LSTM_W_IH, dtype=torch.float32).reshape(4, 1))
    lstm.weight_hh_l0.copy_(torch.tensor(LSTM_W_HH, dtype=torch.float32).reshape(4, 1))
    lstm.bias_ih_l0.copy_(torch.tensor(LSTM_B_IH, dtype=torch.float32))
    lstm.bias_hh_l0.copy_(torch.tensor(LSTM_B_HH, dtype=torch.float32))
    gru.weight_ih_l0.copy_(torch.tensor(GRU_W_IH, dtype=torch.float32).reshape(3, 1))
    gru.weight_hh_l0.copy_(torch.tensor(GRU_W_HH, dtype=torch.float32).reshape(3, 1))
    gru.bias_ih_l0.copy_(torch.tensor(GRU_B_IH, dtype=torch.float32))
    gru.bias_hh_l0.copy_(torch.tensor(GRU_B_HH, dtype=torch.float32))

with torch.no_grad():
    y_rnn, _ = rnn(x, h0)
    y_lstm, (hn_lstm, cn_lstm) = lstm(x, (h0, h0.clone()))
    y_gru, _ = gru(x, h0)


# Модуль LSTM возвращает только финальное c_T; пересчитаем ту же формулу по шагам,
# чтобы получить c_t для таблицы, и сверим с torch.nn.LSTM.
def lstm_steps(x, layer):
    w_ih = layer.weight_ih_l0.detach().reshape(4).clone()
    w_hh = layer.weight_hh_l0.detach().reshape(4).clone()
    b_ih = layer.bias_ih_l0.detach().clone()
    b_hh = layer.bias_hh_l0.detach().clone()
    h = torch.zeros((), dtype=torch.float32)
    c = torch.zeros((), dtype=torch.float32)
    hs, cs = [], []
    for t in range(len(x)):
        xt = x[t, 0, 0]
        pre = w_ih * xt + b_ih + w_hh * h + b_hh
        i, f, g, o = torch.sigmoid(pre[0]), torch.sigmoid(pre[1]), torch.tanh(pre[2]), torch.sigmoid(pre[3])
        c = f * c + i * g
        h = o * torch.tanh(c)
        hs.append(h)
        cs.append(c)
    return torch.stack(hs), torch.stack(cs)


hs_lstm, cs_lstm = lstm_steps(x, lstm)
assert torch.allclose(hs_lstm, y_lstm[:, 0, 0], atol=1e-6), "ручной пересчёт LSTM разошёлся с nn.LSTM"


# Форматирование чисел точно как на странице (3 знака, минус «−», без −0.000).
def f3(v):
    s = f"{float(v):.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-", "−")


def num(v):
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−")


def paren(v):
    s = f3(v)
    return f"({s})" if float(v) < 0 else s


def coef(v):
    s = num(v)
    return f"({s})" if float(v) < 0 else s


def act1(v, kind):
    t = torch.tensor(float(v), dtype=torch.float32)
    return (torch.sigmoid(t) if kind == "s" else torch.tanh(t)).item()


# 2. Таблица по шагам.
print("Вход и скрытые состояния по шагам:")
print("шаг |      x |  RNN h | LSTM h | LSTM c |  GRU h")
for t in range(len(X)):
    print(
        f"{t + 1:>3} | {f3(x[t, 0, 0]):>6} | {f3(y_rnn[t, 0, 0]):>6} | "
        f"{f3(y_lstm[t, 0, 0]):>6} | {f3(cs_lstm[t]):>6} | {f3(y_gru[t, 0, 0]):>6}"
    )

# 3. Подробный расчёт выбранного шага (все три ячейки) с подстановкой чисел.
t = min(max(STEP, 1), len(X)) - 1
x_t = x[t, 0, 0].item()
print(f"\\nПодробный расчёт, шаг {t + 1}: x = {f3(x_t)}")

# --- RNN ---
h_prev = 0.0 if t == 0 else y_rnn[t - 1, 0, 0].item()
print(f"\\nRNN: h_пред = {f3(h_prev)}, x = {f3(x_t)}")
s = RNN_W_IH * x_t + RNN_B_IH + RNN_W_HH * h_prev + RNN_B_HH
h = act1(s, "t")
print(
    f"  s = W_ih·x + b_ih + W_hh·h_пред + b_hh = "
    f"{coef(RNN_W_IH)}·{paren(x_t)} + {paren(RNN_B_IH)} + {coef(RNN_W_HH)}·{paren(h_prev)} + {paren(RNN_B_HH)} = {f3(s)}"
)
print(f"  h = tanh(s) = tanh({f3(s)}) = {f3(h)}  | torch.nn.RNN: h = {f3(y_rnn[t, 0, 0])}")

# --- LSTM ---
lw_ih = lstm.weight_ih_l0.detach().reshape(4).tolist()
lw_hh = lstm.weight_hh_l0.detach().reshape(4).tolist()
lb_ih = lstm.bias_ih_l0.detach().reshape(4).tolist()
lb_hh = lstm.bias_hh_l0.detach().reshape(4).tolist()
h_prev = 0.0 if t == 0 else hs_lstm[t - 1].item()
c_prev = 0.0 if t == 0 else cs_lstm[t - 1].item()
print(f"\\nLSTM: h_пред = {f3(h_prev)}, c_пред = {f3(c_prev)}, x = {f3(x_t)}")
vals = {}
gates = [("i", "вход", "s"), ("f", "забывание", "s"), ("g", "кандидат", "t"), ("o", "выход", "s")]
for k, (name, title, kind) in enumerate(gates):
    pre = lw_ih[k] * x_t + lb_ih[k] + lw_hh[k] * h_prev + lb_hh[k]
    val = act1(pre, kind)
    vals[name] = val
    act = "σ" if kind == "s" else "tanh"
    print(f"  {name} ({title}): s_{name} = W_ih·x + b_ih + W_hh·h_пред + b_hh = "
          f"{coef(lw_ih[k])}·{paren(x_t)} + {paren(lb_ih[k])} + {coef(lw_hh[k])}·{paren(h_prev)} + {paren(lb_hh[k])} = {f3(pre)}")
    print(f"    {name} = {act}(s_{name}) = {act}({f3(pre)}) = {f3(val)}")
fg = vals["f"] * c_prev
ig = vals["i"] * vals["g"]
c_new = fg + ig
tanh_c = act1(c_new, "t")
h_new = vals["o"] * tanh_c
print(f"  c = f·c_пред + i·g = {f3(vals['f'])}·{paren(c_prev)} + {f3(vals['i'])}·{paren(vals['g'])} = {f3(fg)} + {paren(ig)} = {f3(c_new)}")
print(f"  h = o·tanh(c) = {f3(vals['o'])}·tanh({f3(c_new)}) = {f3(vals['o'])}·{paren(tanh_c)} = {f3(h_new)}"
      f"  | torch.nn.LSTM: h = {f3(y_lstm[t, 0, 0])}, c = {f3(cs_lstm[t])}")

# --- GRU ---
gw_ih = gru.weight_ih_l0.detach().reshape(3).tolist()
gw_hh = gru.weight_hh_l0.detach().reshape(3).tolist()
gb_ih = gru.bias_ih_l0.detach().reshape(3).tolist()
gb_hh = gru.bias_hh_l0.detach().reshape(3).tolist()
h_prev = 0.0 if t == 0 else y_gru[t - 1, 0, 0].item()
print(f"\\nGRU: h_пред = {f3(h_prev)}, x = {f3(x_t)}")
gz = {}
for k, name, title in [(0, "r", "сброс"), (1, "z", "обновление")]:
    pre = gw_ih[k] * x_t + gb_ih[k] + gw_hh[k] * h_prev + gb_hh[k]
    val = act1(pre, "s")
    gz[name] = val
    print(f"  {name} ({title}): s_{name} = W_ih·x + b_ih + W_hh·h_пред + b_hh = "
          f"{coef(gw_ih[k])}·{paren(x_t)} + {paren(gb_ih[k])} + {coef(gw_hh[k])}·{paren(h_prev)} + {paren(gb_hh[k])} = {f3(pre)}")
    print(f"    {name} = σ(s_{name}) = σ({f3(pre)}) = {f3(val)}")
a = gw_ih[2] * x_t + gb_ih[2]
b = gw_hh[2] * h_prev + gb_hh[2]
rec = gz["r"] * b
s_n = a + rec
n_val = act1(s_n, "t")
print("  n (кандидат):")
print(f"    a = W_in·x + b_in = {coef(gw_ih[2])}·{paren(x_t)} + {paren(gb_ih[2])} = {f3(a)}")
print(f"    b = W_hn·h_пред + b_hn = {coef(gw_hh[2])}·{paren(h_prev)} + {paren(gb_hh[2])} = {f3(b)}")
print(f"    s_n = a + r·b = {f3(a)} + {f3(gz['r'])}·{paren(b)} = {f3(s_n)}")
print(f"    n = tanh(s_n) = tanh({f3(s_n)}) = {f3(n_val)}")
n_keep = (1 - gz["z"]) * n_val
h_keep = gz["z"] * h_prev
h_new = n_keep + h_keep
print(f"  h = (1 − z)·n + z·h_пред = (1 − {f3(gz['z'])})·{paren(n_val)} + {f3(gz['z'])}·{paren(h_prev)} = {f3(n_keep)} + {paren(h_keep)} = {f3(h_new)}"
      f"  | torch.nn.GRU: h = {f3(y_gru[t, 0, 0])}")

print("\\nГотово: ручной пересчёт LSTM по шагам совпал с torch.nn.LSTM (allclose, atol=1e-6).")
`
}
