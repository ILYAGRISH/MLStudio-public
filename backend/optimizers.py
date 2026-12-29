"""L07: full-gradient 2D examples, with torch.optim conventions."""
import math


def surface_value(name, x, y):
    if name == "beale":
        loss = dx = dy = 0.
        for i, a in enumerate((1.5, 2.25, 2.625), 1):
            residual = a + x * (y**i - 1)
            loss += residual**2
            dx += 2 * residual * (y**i - 1)
            dy += 2 * residual * i * x * y**(i - 1)
        return loss, dx, dy
    k = 20 if name == "ravine" else 1
    return (x*x + k*y*y) / 2, x, k*y


def trajectory(surface, x, y, steps, method, rate, momentum):
    position = [x, y]
    first, second = [0., 0.], [0., 0.]
    points = []
    for t in range(steps + 1):
        x, y = position
        if not all(abs(v) <= 1000 for v in position):
            break
        loss, gx, gy = surface_value(surface, x, y)
        points.append(dict(x=x, y=y, loss=loss, gx=gx, gy=gy))
        if t == steps:
            break
        for i, g in enumerate((gx, gy)):
            if method in ("momentum", "nesterov"):
                first[i] = momentum * first[i] + g
                update = first[i] if method == "momentum" else g + momentum * first[i]
            elif method == "adagrad":
                second[i] += g*g
                update = g / (math.sqrt(second[i]) + 1e-10)
            elif method == "rmsprop":
                second[i] = .99*second[i] + .01*g*g
                update = g / (math.sqrt(second[i]) + 1e-8)
            elif method == "adam":
                first[i] = .9*first[i] + .1*g
                second[i] = .999*second[i] + .001*g*g
                update = first[i] / (1 - .9**(t+1)) / (math.sqrt(second[i] / (1 - .999**(t+1))) + 1e-8)
            else:
                update = g
            position[i] -= rate * update
    return dict(method=method, rate=rate, points=points, diverged=len(points) <= steps)


def simulate(surface, x, y, steps, rates, momentum=.9):
    runs = [trajectory(surface, x, y, steps, name, lr, momentum) for name, lr in rates.items()]
    expressions = {
        "bowl": "(x**2 + y**2) / 2",
        "ravine": "(x**2 + 20*y**2) / 2",
        "beale": "sum((a + x*(y**i - 1))**2 for i, a in enumerate([1.5, 2.25, 2.625], 1))",
    }
    code = f'''# L07. Полный градиент, одинаковая начальная точка
import torch
from torch import optim

def loss(x, y):
    return {expressions[surface]}

rates = {rates!r}
methods = dict(sgd=optim.SGD, adagrad=optim.Adagrad, rmsprop=optim.RMSprop, adam=optim.Adam)
for name, lr in rates.items():
    p = torch.tensor([{x!r}, {y!r}], dtype=torch.float64, requires_grad=True)
    if name in ("momentum", "nesterov"):
        opt = optim.SGD([p], lr=lr, momentum={momentum!r}, nesterov=name == "nesterov")
    else:
        opt = methods[name]([p], lr=lr)
    for step in range({steps + 1}):
        if not (p.abs() <= 1000).all():
            print(name, "расходимость")
            break
        opt.zero_grad()
        value = loss(*p)
        print(name, step, p.tolist(), value.item())
        if step < {steps}:
            value.backward()
            opt.step()
'''
    return dict(runs=runs, code=code)
