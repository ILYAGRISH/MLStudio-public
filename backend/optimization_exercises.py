"""L07 optimization exercises over real trajectories, schedules and early stopping.

Reports carry only task inputs and computed learning material: momentum points
from backend.optimizers.trajectory, the step-schedule table and a validation
loss series. Answer keys are derived from the passed report at grading time
and are never included in the payload sent to the client. No PyTorch, datasets
or files are involved.
"""
from . import optimizers
from .mnist_study import early_stop

TASKS = ("inertia", "decay", "stopping")

# inertia: f(x, y) = (x^2 + y^2) / 2, start (3, 0), momentum optimizer
SURFACE = "bowl"
START_X, START_Y = 3.0, 0.0
RATE = .2
MOMENTUM = .9
STEPS = 10

# decay: StepLR multiplies lr by gamma every step_size epochs
DECAY_RATE = .1
DECAY_GAMMA = .5
DECAY_STEP_SIZE = 3
DECAY_EPOCH = 8
DECAY_HISTORY = 12

# stopping: validation loss curve that stops before the end
VAL_LOSS = [.86, .64, .57, .52, .54, .53, .56, .58, .61, .63]
PATIENCE = 3


def _num(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def _short(value, digits=4):
    text = _num(value, digits).rstrip("0").rstrip(",")
    return text if text not in ("", "-") else "0"


def _inertia_code():
    return (f"x, y = {START_X!r}, {START_Y!r}\n"
            f"rate, momentum = {RATE!r}, {MOMENTUM!r}\n"
            "vx = vy = 0.0\n"
            f"for step in range(1, {STEPS + 1}):\n"
            "    vx, vy = momentum * vx + x, momentum * vy + y\n"
            "    x, y = x - rate * vx, y - rate * vy\n"
            "    if x <= 0:\n"
            "        print(step)\n"
            "        break\n")


def _decay_code():
    return (f"rate, gamma, step_size, epoch = {DECAY_RATE!r}, {DECAY_GAMMA!r}, "
            f"{DECAY_STEP_SIZE!r}, {DECAY_EPOCH!r}\n"
            "lr = rate * gamma ** ((epoch - 1) // step_size)\n"
            "print(round(1000 * lr))\n")


def _stopping_code():
    values = ", ".join(f"{value!r}" for value in VAL_LOSS)
    return (f"val_loss = [{values}]\n"
            f"patience = {PATIENCE!r}\n"
            "history = []\n"
            "for epoch, loss in enumerate(val_loss, 1):\n"
            "    history.append({'val_loss': loss})\n"
            "    best = min(range(len(history)), key=lambda i: history[i]['val_loss'])\n"
            "    if patience and len(history) - 1 - best >= patience:\n"
            "        print(epoch)\n"
            "        break\n")


def report(key):
    """Build a deterministic L07 report with no answer key."""
    if key not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    if key == "inertia":
        run = optimizers.trajectory(SURFACE, START_X, START_Y, STEPS, "momentum", RATE, MOMENTUM)
        points = [dict(point) for point in run["points"]]
        return dict(kind="optimization", task=key, surface=SURFACE, rate=RATE, momentum=MOMENTUM,
                    steps=STEPS, points=points, code=_inertia_code())
    if key == "decay":
        history = [dict(epoch=epoch,
                        rate=DECAY_RATE * DECAY_GAMMA ** ((epoch - 1) // DECAY_STEP_SIZE))
                   for epoch in range(1, DECAY_HISTORY + 1)]
        return dict(kind="optimization", task=key, rate=DECAY_RATE, gamma=DECAY_GAMMA,
                    step_size=DECAY_STEP_SIZE, epoch=DECAY_EPOCH, history=history,
                    code=_decay_code())
    return dict(kind="optimization", task=key, patience=PATIENCE, val_loss=list(VAL_LOSS),
                code=_stopping_code())


def _inertia_answer(report):
    points = report["points"]
    for step, point in enumerate(points):
        x = float(point["x"])
        if x <= 0:
            if step:
                previous = float(points[step - 1]["x"])
                start = (f"На шаге {step - 1} x = {_num(previous, 3)}, а на шаге {step} "
                         f"x = {_num(x, 3)}. ")
            else:
                start = f"Уже на старте x = {_num(x, 3)} ≤ 0. "
            why = (start + "Впервые координата x становится неположительной — траектория пересекает "
                   "минимум x = 0. Momentum накапливает импульс, поэтому шаг получается больше "
                   "обычного lr·x.")
            return step, why
    return None, "За приведённые шаги траектория не пересекла минимум по x."


def _decay_answer(report):
    rate = float(report["rate"])
    gamma = float(report["gamma"])
    step_size = int(report["step_size"])
    epoch = int(report["epoch"])
    block = (epoch - 1) // step_size
    lr = rate * gamma ** block
    expected = round(1000 * lr)
    why = (f"Планировщик StepLR меняет шаг каждые {step_size} эпохи: "
           f"(epoch − 1) // step_size = ({epoch} − 1) // {step_size} = {block}. "
           f"lr({epoch}) = {_short(rate)} · {_short(gamma)}^{block} = {_short(lr)}. "
           f"В тысячных долях: {_short(lr)} · 1000 = {expected}.")
    return expected, why


def _stopping_answer(report):
    raw = report["val_loss"]
    values = [float(item["val_loss"]) if isinstance(item, dict) else float(item) for item in raw]
    patience = int(report["patience"])
    history = []
    for epoch, value in enumerate(values, 1):
        history.append(dict(val_loss=value))
        if early_stop(history, patience):
            best = min(range(len(history)), key=lambda i: history[i]["val_loss"])
            best_epoch = best + 1
            why = (f"Минимум val_loss = {_num(history[best]['val_loss'], 3)} достигнут на эпохе "
                   f"{best_epoch}; при равенстве берётся более ранняя эпоха. К эпохе {epoch} "
                   f"с тех пор прошло {epoch - best_epoch} эпох без улучшения — это не меньше "
                   f"patience = {patience}, поэтому ранняя остановка срабатывает на эпохе {epoch}.")
            return epoch, why
    return None, (f"За {len(values)} эпох ранняя остановка с patience = {patience} не сработала.")


def _answer(key, report):
    if key == "inertia":
        return _inertia_answer(report)
    if key == "decay":
        return _decay_answer(report)
    return _stopping_answer(report)


def grade(exercise_id, reports, answer, hint=""):
    """Compare an integer answer with a key derived from the passed report."""
    if exercise_id not in TASKS:
        raise ValueError("Неизвестное упражнение.")
    try:
        value = int(str(answer).strip())
    except (TypeError, ValueError):
        return False, hint
    report = reports[0] if isinstance(reports, (list, tuple)) else reports
    expected, why = _answer(exercise_id, report)
    if expected is not None and value == expected:
        return True, why
    return False, hint
