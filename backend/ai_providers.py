"""Минимальный контракт провайдеров чата AI-06.0-T3.

Только описания данных: без настроек, ключей, сети, хранилища и расчётов.
"""

from dataclasses import KW_ONLY, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Literal
from uuid import uuid4

ChatMode = Literal["local", "cloud"]

_MODES = ("local", "cloud")
_LOCAL_PROVIDERS = ("ollama", "llama-cpp", "lm-studio")


@dataclass(frozen=True)
class ChatAdapter:
    """Паспорт адаптера. Неизвестная возможность — None, отсутствующая — False."""

    provider_id: str
    mode: ChatMode
    _: KW_ONLY
    usage: bool | None = None
    stream_usage: bool | None = None
    billing: bool = False
    # history — сверка в истории генераций провайдера, не история сообщений.
    history: bool = False
    balance: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"Unknown chat mode: {self.mode!r}")


def adapter_for(provider: str) -> ChatAdapter:
    """Вернуть адаптер по имени провайдера; неизвестный провайдер — ValueError."""
    if provider in _LOCAL_PROVIDERS:
        return ChatAdapter(provider, "local")
    if provider == "polza":
        return ChatAdapter(
            provider, "cloud", billing=True, history=True, balance=True,
        )
    raise ValueError(f"Unknown chat provider: {provider!r}")


def _require_finite_decimal(value: Decimal, name: str) -> None:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be Decimal")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class Money:
    """Денежная величина с валютой, источником и временем получения."""

    amount: Decimal
    currency: str
    source: str
    recorded_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    def __post_init__(self) -> None:
        _require_finite_decimal(self.amount, "amount")


@dataclass(frozen=True)
class TariffSnapshot:
    """Снимок тарифа на момент запроса; unit — единица цены, например '1M tokens'."""

    input_price: Decimal
    output_price: Decimal
    unit: str
    currency: str
    source: str
    captured_at: datetime

    def __post_init__(self) -> None:
        _require_finite_decimal(self.input_price, "input_price")
        _require_finite_decimal(self.output_price, "output_price")


@dataclass(frozen=True)
class ChatAttempt:
    """Одна отправка провайдеру: локальный id и раздельные денежные поля."""

    adapter: ChatAdapter
    profile_id: str
    profile_version: str
    model_id: str
    attempt_id: str = field(default_factory=lambda: str(uuid4()))
    external_request_id: str | None = None
    billing_source_id: str | None = None
    # credential_id — непрозрачная ссылка на ключ доступа, не секрет.
    credential_id: str | None = None
    tariff: TariffSnapshot | None = None
    fact: Money | None = None
    estimate: Money | None = None
    calculation: Money | None = None
