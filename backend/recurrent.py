"""Конфигурации и обмен с процессами L09. Сервер не импортирует PyTorch."""
import csv
from itertools import islice
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

AIRLINE = Path("storage/datasets/airline/raw/airline-passengers.csv")


class ForecastConfig(BaseModel):
    architecture: Literal["forecast"]
    cell: Literal["rnn", "gru", "lstm"]
    hidden: Literal[4, 8, 16, 32, 64]
    window: Literal[3, 6, 12, 18, 24]
    epochs: int = Field(ge=1, le=500)
    rate: float = Field(ge=.0001, le=.1)
    seed: int = Field(ge=0, le=1_000_000)
    log: bool
    detrend: bool


class CharConfig(BaseModel):
    architecture: Literal["char"]
    text: str = Field(min_length=80, max_length=6000)
    context: Literal[8, 16, 32]
    hidden: Literal[32, 64, 128]
    epochs: int = Field(ge=1, le=150)
    rate: float = Field(ge=.0001, le=.05)
    seed: int = Field(ge=0, le=1_000_000)

    @field_validator("text")
    @classmethod
    def check_alphabet(cls, text):
        if not 2 <= len(set(text)) <= 128 or not text.strip():
            raise ValueError("В тексте должно быть от 2 до 128 разных символов.")
        return text


class Generation(BaseModel):
    prompt: str = Field(min_length=1, max_length=100)
    temperature: float = Field(ge=.1, le=2)
    length: int = Field(ge=1, le=300)
    seed: int = Field(ge=0, le=1_000_000)


def visible_series(root):
    """График до финального теста: только январь 1949 — декабрь 1958."""
    with (root / AIRLINE).open(encoding="utf-8-sig", newline="") as stream:
        series = []
        for i, row in enumerate(islice(csv.DictReader(stream), 120)):
            if row.get("Month") != f"{1949 + i // 12}-{i % 12 + 1:02d}":
                raise ValueError("Нарушена хронология AirPassengers.")
            series.append(int(row.get("Passengers") or ""))
        if len(series) != 120 or min(series) <= 0:
            raise ValueError("Недостаточно данных AirPassengers.")
        return series


def training_script(config):
    kind = config.architecture
    filename = "forecast.py" if kind == "forecast" else "char_gru.py"
    source = Path(__file__).with_name(f"{kind}_model.py").read_text(encoding="utf8")
    if kind == "forecast":
        call = f"from pathlib import Path\n    demo(cfg, Path('{AIRLINE.as_posix()}'))"
    else:
        call = ("result = demo(cfg)\n"
                "    print('Потери на последней эпохе:', result['history'][-1]['loss'])\n"
                "    print('Пример генерации:', result['example'])")
    return (f"# ML Studio · L09. Запуск из корня проекта: .venv-nn\\Scripts\\python.exe -X utf8 {filename}\n"
            f"{source}\n\n\nif __name__ == '__main__':\n"
            f"    cfg = {config.model_dump()!r}\n    {call}\n")
