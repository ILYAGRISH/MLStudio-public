export function random(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0
    return (state + .5) / 4294967296
  }
}

export function normal(rng: () => number) {
  const u = rng(), v = rng(), r = Math.sqrt(-2 * Math.log(u))
  return [u, v, r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v)]
}

// Два полносвязных слоя: tanh на скрытом слое и линейный выход.
// Параметры каждого нейрона записаны подряд, последний — смещение.
class Network {
  w: number[]
  grad: number[]
  m: number[]
  v: number[]
  step = 0
  width: number
  offset: number
  constructor(inputs: number, hidden: number, outputs: number, rng: () => number) {
    this.width = inputs + 1
    this.offset = hidden * this.width
    this.w = Array.from({length: this.offset + (hidden + 1) * outputs}, () => rng() * 1.2 - .6)
    this.grad = this.w.map(() => 0)
    this.m = this.w.map(() => 0)
    this.v = this.w.map(() => 0)
  }
  forward(x: number[]) {
    const h: number[] = [], out: number[] = []
    const layer = (start: number, end: number, input: number[], result: number[]) => {
      for (let k = start; k < end;) {
        let sum = 0
        for (let i = 0; i < input.length; i++) sum += this.w[k++] * input[i]
        sum += this.w[k++]
        result.push(start === 0 ? Math.tanh(sum) : sum)
      }
    }
    layer(0, this.offset, x, h)
    layer(this.offset, this.w.length, h, out)
    const backward = (dy: number[], train = true) => {
      const back = (start: number, input: number[], delta: number[]) => {
        const dx = input.map(() => 0)
        let k = start
        for (const d of delta) {
          for (let i = 0; i < input.length; i++) {
            dx[i] += this.w[k] * d
            if (train) this.grad[k] += input[i] * d
            k++
          }
          if (train) this.grad[k] += d
          k++
        }
        return dx
      }
      const dh = back(this.offset, h, dy)
      return back(0, x, dh.map((d, i) => d * (1 - h[i] ** 2)))
    }
    return { out, backward }
  }
  adam(rate: number) {
    this.step++
    const scale = rate * Math.sqrt(1 - .999 ** this.step) / (1 - .5 ** this.step)
    for (let i = 0; i < this.w.length; i++) {
      const g = this.grad[i] / 64
      this.m[i] = .5 * (this.m[i] + g)
      this.v[i] = .999 * this.v[i] + .001 * g * g
      this.w[i] -= scale * this.m[i] / (Math.sqrt(this.v[i]) + 1e-8)
      this.grad[i] = 0
    }
  }
}

export type Point = number[]
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))
const features = ([x, y]: Point) => [x, y, x*x, x*y, y*y]
export function parabola(seed: number, dSteps: number, gSteps: number) {
  const rng = random(seed), noise = () => [rng() * 2 - 1]
  const g = new Network(1, 16, 2, rng), naive = new Network(1, 16, 2, random(seed))
  const d = new Network(5, 24, 1, rng)
  let round = 0, dLoss = 0, gLoss = 0
  function advance(n: number) {
    for (let k = 0; k < n; k++) {
      for (let s = 0; s < dSteps; s++) {
        dLoss = 0
        for (let i = 0; i < 64; i++) {
          const [x] = noise()
          const real = d.forward(features([x, x*x]))
          const fake = d.forward(features(g.forward(noise()).out))
          real.backward([sigmoid(real.out[0]) - 1])
          fake.backward([sigmoid(fake.out[0])])
          dLoss += (Math.log1p(Math.exp(-real.out[0])) + Math.log1p(Math.exp(fake.out[0]))) / 64
        }
        d.adam(.005)
      }
      for (let s = 0; s < gSteps; s++) {
        gLoss = 0
        for (let i = 0; i < 64; i++) {
          const z = noise(), fake = g.forward(z), [x, y] = fake.out
          const judge = d.forward(features(fake.out))
          const [a,b,c,e,f] = judge.backward([sigmoid(judge.out[0]) - 1], false)
          fake.backward([a + 2*x*c + y*e, b + x*e + 2*y*f])
          gLoss += Math.log1p(Math.exp(-judge.out[0])) / 64
          const single = naive.forward(z), [u,v] = single.out, sign = Math.sign(u*u - v)
          single.backward([2*u*sign, -sign])
        }
        g.adam(.002)
        naive.adam(.002)
      }
      round++
    }
  }
  function inspect(net: Network) {
    const points = Array.from({length: 200}, (_, i) => net.forward([(i + .5) / 100 - 1]).out)
    const mean = points.reduce((a, [x]) => a + x, 0) / points.length
    const occupied = new Set<number>()
    let error = 0, variance = 0
    for (const [x,y] of points) {
      const diff = Math.abs(x*x-y)
      error += diff / points.length
      variance += (x-mean) ** 2 / points.length
      if (Math.abs(x) <= 1 && diff <= .12) occupied.add(Math.min(9, Math.floor(5 * (x+1))))
    }
    return {points, error, std: Math.sqrt(variance), coverage: occupied.size}
  }
  return {advance, snapshot: () => ({round, dLoss, gLoss, gan: inspect(g), naive: inspect(naive)})}
}

export const parabolaCode = (seed: number, ds: number, gs: number, steps: number) => `# L13: два способа обучения. Нужен только NumPy.
import numpy as np
state = ${seed}
def rand(n):
    global state
    values = []
    for _ in range(n):
        state = (1664525 * state + 1013904223) % 2**32
        values.append((state + .5) / 2**32)
    return np.array(values)

def bias(x):
    return np.c_[x, np.ones(len(x))]

class Net:
    def __init__(self, ni, nh, no):
        self.w = [rand(m*n).reshape(m,n)*1.2-.6 for m,n in [(nh,ni+1), (no,nh+1)]]
        self.m, self.v, self.t = [0,0], [0,0], 0
    def __call__(self, x):
        a = bias(x)
        h = np.tanh(a @ self.w[0].T)
        def back(d):
            z = (d @ self.w[1][:,:-1]) * (1-h*h)
            return z @ self.w[0][:,:-1], [z.T @ a, d.T @ bias(h)]
        return bias(h) @ self.w[1].T, back
    def adam(self, grad, lr):
        self.t += 1
        for i, dw in enumerate(grad):
            g = dw/64
            self.m[i] = .5*(self.m[i]+g)
            self.v[i] = .999*self.v[i]+.001*g*g
            self.w[i] -= lr*np.sqrt(1-.999**self.t)/(1-.5**self.t)*self.m[i]/(np.sqrt(self.v[i])+1e-8)

def features(p):
    x,y = p.T
    return np.c_[x,y,x*x,x*y,y*y]

from copy import deepcopy
G, D = Net(1,16,2), Net(5,24,1)
N = deepcopy(G)
for _ in range(${steps}):
    for _ in range(${ds}):
        x,z = (rand(128)*2-1).reshape(64,2).T
        logits, back = D(features(np.vstack([np.c_[x,x*x], G(z[:,None])[0]])))
        labels = np.repeat([1,0],64)[:,None]
        D.adam(back(1/(1+np.exp(-logits))-labels)[1], .005)
    for _ in range(${gs}):
        z = rand(64)[:,None]*2-1
        fake, back = G(z)
        logits, judge = D(features(fake))
        a,b,c,e,f = judge(1/(1+np.exp(-logits))-1)[0].T
        x,y = fake.T
        G.adam(back(np.c_[a+2*x*c+y*e,b+x*e+2*y*f])[1], .002)
        p, back = N(z)
        x,y = p.T
        N.adam(back(np.c_[2*x,-np.ones_like(x)]*np.sign(x*x-y)[:,None])[1], .002)
for name, model in [('GAN',G), ('naive',N)]:
    p = model(((np.arange(200)+.5)/100-1)[:,None])[0]
    x,y = p.T
    error = abs(x*x-y)
    ok = (abs(x)<=1) & (error<=.12)
    print(name, error.mean(), x.std(), len(set(np.minimum(9, np.floor(5*(x[ok]+1))))))
    np.savetxt(name+'.csv', p, delimiter=',')
`
