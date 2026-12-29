# Учебные адаптации известных CNN для L08 (не оригинальные полные сети).
# Модуль автономный: только torch-импорты и определения классов.
import torch
from torch import nn


class VGGBlock(nn.Module):
    """Учебная адаптация VGG-блока: две свёртки 3×3 с BN и ReLU."""

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels, affine=True),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels, affine=True),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    """Учебные ResNet/ResNeXt-блоки: F(x) + x, ReLU после сложения."""

    def __init__(self, channels, groups=1):
        super().__init__()
        # groups=4 превращает обычный ResNet-блок в учебный ResNeXt-блок.
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=1, padding=1,
                               groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(channels, affine=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=1, padding=1,
                               groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, affine=True)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))  # ReLU пока не применяем
        return self.relu(out + x)        # skip-связь и только затем ReLU


class InceptionBlock(nn.Module):
    """Учебная адаптация Inception-блока: четыре ветки по C/4 канала."""

    def __init__(self, channels):
        super().__init__()
        part = channels // 4  # ширина одной ветки
        self.branch1 = nn.Sequential(
            nn.Conv2d(channels, part, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(channels, part, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
            nn.Conv2d(part, part, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(channels, part, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
            nn.Conv2d(part, part, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(channels, part, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(part, affine=True),
            nn.ReLU(),
        )

    def forward(self, x):
        # Каждая ветка даёт C/4 каналов, вместе — снова C.
        return torch.cat([self.branch1(x), self.branch2(x),
                          self.branch3(x), self.branch4(x)], dim=1)


class VisionNet(nn.Module):
    """Учебная CNN для MNIST: stem, два блока, пулинг и линейный выход."""

    def __init__(self, family, width):
        super().__init__()
        if family not in ("vgg", "resnet", "resnext", "inception"):
            raise ValueError("family: ожидается vgg, resnet, resnext или inception.")
        if width not in (16, 32, 64):
            raise ValueError("width: ожидается 16, 32 или 64.")
        self.family, self.width = family, width

        # Stem: плоский вектор 784 → карта 1×28×28 → C карт 28×28.
        self.stem = nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width, affine=True),
            nn.ReLU(),
        )

        def make_block():
            # Два экземпляра одной и той же схемы (веса не связаны).
            if family == "vgg":
                return VGGBlock(width)
            if family == "inception":
                return InceptionBlock(width)
            return ResidualBlock(width, groups=4 if family == "resnext" else 1)

        self.block1 = make_block()            # работает на 28×28
        self.pool = nn.MaxPool2d(2)           # 28×28 → 14×14
        self.block2 = make_block()            # работает на 14×14
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),          # 14×14 → 1×1
            nn.Flatten(),                     # N×C×1×1 → N×C
            nn.Linear(width, 10, bias=True),
        )

    def features(self, x):
        # Первые 8 карт после ReLU слоя stem (при любой ширине C).
        return self.stem(x)[:, :8]

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.pool(x)
        x = self.block2(x)
        return self.head(x)
