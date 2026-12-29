"""Локальные статические графики для L02 вместо виджетов Colab."""
import matplotlib.pyplot as plt
import numpy as np


def plot_grid_search(x, y, slopes, prediction, loss, gradient):
    _, (a, b, c) = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    a.scatter(x, y)
    for line in prediction.values():
        a.plot(x, np.ravel(line), alpha=.3)
    b.plot(slopes, loss, ".-")
    b.set(xlabel="w", ylabel="Loss")
    c.plot(slopes[:len(gradient)], gradient, ".-")
    c.set(xlabel="w", ylabel="∂Loss/∂w")
    plt.show()


plot_gradient_descent = plot_grid_search


def contour(ax, x, y, slopes, intercepts, ws=None, title="MSE"):
    w, b = np.meshgrid(slopes, intercepts)
    loss = sum((w*u+b-v)**2 for u,v in zip(np.ravel(x), np.ravel(y))) / len(x)
    ax.contour(w, b, loss, levels=28)
    if ws is not None:
        ax.plot(ws[:, 1], ws[:, 0], ".-", color="tomato")
    ax.set(xlabel="w", ylabel="b", title=title)


def plot_grid_search_2d(x, y, slopes, intercepts):
    contour(plt.subplots()[1], x, y, slopes, intercepts)
    plt.show()


def plot_gradient_descent_2d(x, y, ws, slopes, intercepts, mode=None, title="MSE"):
    args = x, y, slopes, intercepts, ws, title
    if mode == "lines":
        return args
    contour(plt.subplots()[1], *args)
    plt.show()


def plot_panel(*plots):
    _, axes = plt.subplots(1, len(plots), figsize=(11, 3), layout="constrained")
    for ax, args in zip(axes, plots):
        contour(ax, *args)
    plt.show()
