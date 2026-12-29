"""L07. Настройки модели и правила обучения, общие для worker и экспорта."""


def study_model(cfg):
    from torch import nn
    width = cfg["hidden"]
    layers = [nn.Flatten(), nn.Linear(784, width)]
    if cfg["batchnorm"]:
        layers.append(nn.BatchNorm1d(width))
    return nn.Sequential(*layers, nn.ReLU(), nn.Dropout(cfg["dropout"]), nn.Linear(width, 10))


def study_optimizer(model, cfg):
    from torch import optim
    method = cfg["optimizer"]
    args = dict(lr=cfg["rate"], weight_decay=cfg["weight_decay"])
    if method in ("momentum", "nesterov"):
        args.update(momentum=cfg["momentum"], nesterov=method == "nesterov")
        method = "sgd"
    classes = {"sgd": optim.SGD, "adam": optim.Adam, "adagrad": optim.Adagrad, "rmsprop": optim.RMSprop}
    return classes[method](model.parameters(), **args)


def start_epoch(cfg, optimizer, epoch):
    import torch
    # Воспроизводим те же маски Dropout при продолжении с любой эпохи.
    torch.manual_seed(cfg["seed"] + epoch)
    lr = cfg["rate"]
    if cfg["schedule"] == "step":
        lr *= cfg["gamma"] ** ((epoch - 1) // cfg["step_size"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def early_stop(history, patience):
    # Сравниваем только потери на валидации. При равенстве первая эпоха лучше.
    if not patience or len(history) <= patience:
        return False
    best = min(range(len(history)), key=lambda i: history[i]["val_loss"])
    return len(history) - 1 - best >= patience


def batch_indices(order, batch, batchnorm):
    # Для BatchNorm нужен как минимум второй пример в пакете.
    merge = batchnorm and len(order) % batch == 1
    end = len(order) - int(merge)
    for start in range(0, end, batch):
        stop = start + batch
        yield order[start:] if stop >= end else order[start:stop]
