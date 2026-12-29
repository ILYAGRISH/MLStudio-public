"""Connection profiles for the optional lecture assistant."""
import hashlib
import json
import os
import re
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit

import anyio
import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from . import ai_archive, ai_archive_api, ai_context, llama_process, system_usage
from .ai_context import Personalization, build_instruction, estimate_messages_tokens
from .ai_providers import ChatAdapter, ChatAttempt, adapter_for
from .neural_files import atomic_save

SETTINGS = Path(__file__).resolve().parents[1] / "storage/ai-settings.json"
SERVICE = "ML Studio"
ACCOUNT = "Polza AI"
DEFAULTS = {
    "ollama": ("Ollama", "http://127.0.0.1:11434/v1"),
    "llama-cpp": ("llama.cpp", "http://127.0.0.1:8080/v1"),
    "lm-studio": ("LM Studio", "http://127.0.0.1:1234/v1"),
    "polza": ("Polza AI", "https://polza.ai/api/v1"),
}
lock = Lock()
probe_lock = Lock()
STATUS_ERRORS = {
    401: "Провайдер не принял ключ доступа.", 403: "Нет доступа у этого ключа.",
    402: "Провайдер сообщил о нехватке средств.", 429: "Провайдер ограничил число запросов.",
    404: "Сервер не нашёл этот путь API или выбранную модель.",
}
CHAT_MAX_MESSAGES = 40
CHAT_MAX_MESSAGE_CHARS = 8000
CHAT_MAX_TOTAL_CHARS = 24000


class Profile(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    name: str = Field(min_length=1, max_length=80)
    provider: Literal["ollama", "llama-cpp", "lm-studio", "polza"]
    url: str = Field(max_length=250)
    model: str = Field(default="", max_length=200)
    temperature: float = Field(default=.3, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    context_tokens: int = Field(default=8192, ge=512, le=131072)
    llama_launch: llama_process.Launch | None = None

    @field_validator("name", "model", "url", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def endpoint(self):
        self.url = self.url.rstrip("/")
        if self.provider == "polza":
            if self.url != DEFAULTS["polza"][1]:
                raise ValueError("Для Polza AI используется фиксированный адрес.")
        else:
            url = urlsplit(self.url)
            if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "localhost", "::1")
                    or url.username is not None or url.password is not None or url.query or url.fragment
                    or not url.port or re.fullmatch(r"(?:/[a-zA-Z0-9_-]+)*", url.path) is None):
                raise ValueError("Локальный адрес: http(s), localhost или 127.0.0.1, порт и путь API.")
        if self.max_tokens >= self.context_tokens:
            raise ValueError("Лимит ответа должен быть меньше окна контекста.")
        return self


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    active_id: str = Field(max_length=40)
    profiles: list[Profile] = Field(min_length=1, max_length=24)
    personalization: Personalization = Field(default_factory=Personalization)

    @model_validator(mode="after")
    def unique_profiles(self):
        ids = {profile.id for profile in self.profiles}
        if len(ids) != len(self.profiles) or self.active_id not in ids:
            raise ValueError("Выберите существующий профиль с уникальным идентификатором.")
        return self


class Credential(BaseModel):
    key: SecretStr | None = None


def load_settings():
    try:
        return Settings.model_validate_json(SETTINGS.read_bytes())
    except FileNotFoundError:
        return Settings(active_id="ollama", profiles=[
            Profile(id=provider, name=name, provider=provider, url=url,
                    model="openai/gpt-4o" if provider == "polza" else "")
            for provider, (name, url) in DEFAULTS.items()
        ])
    except (OSError, ValueError):
        raise HTTPException(500, "Не удалось прочитать настройки ИИ.")


def vault():
    if os.name != "nt":
        raise HTTPException(503, "Хранилище ключей Polza AI доступно в Windows.")
    from keyring.backends.Windows import WinVaultKeyring
    return WinVaultKeyring()


def polza_key():
    try:
        return vault().get_password(SERVICE, ACCOUNT)
    except Exception:
        raise HTTPException(503, "Не удалось прочитать ключ из хранилища Windows.") from None


def same_origin(request: Request):
    if (request.headers.get("origin") != str(request.base_url).rstrip("/")
            or request.headers.get("x-mlstudio") != "ai-settings"):
        raise HTTPException(403, "Откройте настройки из ML Studio.")


router = APIRouter(prefix="/api/assistant")
router.include_router(ai_archive_api.router, prefix="/archive")
mutating = [Depends(same_origin)]


@router.get("/settings")
def get_settings():
    return load_settings()


@router.get("/usage")
def get_usage():
    return system_usage.sample()


@router.put("/settings", dependencies=mutating)
def save_settings(settings: Settings):
    with lock:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(SETTINGS, lambda file: file.write(settings.model_dump_json().encode("utf8")))
    return settings


@router.get("/credential")
def credential_status():
    try:
        return {"configured": bool(polza_key()), "available": True}
    except HTTPException:
        return {"configured": False, "available": False}


@router.put("/credential", dependencies=mutating)
def save_credential(credential: Credential):
    key = credential.key.get_secret_value().strip() if credential.key else None
    if credential.key and (not key or len(key) > 4096 or re.search(r"\s", key) or not key.isascii()):
        raise HTTPException(422, "Введите ключ Polza AI без пробелов.")
    try:
        with lock:
            store = vault()
            if key:
                store.set_password(SERVICE, ACCOUNT, key)
            elif store.get_password(SERVICE, ACCOUNT):
                store.delete_password(SERVICE, ACCOUNT)
    except Exception:
        raise HTTPException(503, "Не удалось изменить ключ в хранилище Windows.") from None
    return {"configured": bool(key), "available": True}


def provider_request(profile, path, payload=None, *, native=False):
    headers = {}
    if profile.provider == "polza":
        key = polza_key()
        if not key:
            raise HTTPException(422, "Сначала сохраните ключ Polza AI.")
        headers["Authorization"] = f"Bearer {key}"
    try:
        with httpx.Client(timeout=httpx.Timeout(90, connect=4), follow_redirects=False,
                          trust_env=False, headers=headers) as client:
            base = profile.url.removesuffix("/v1") if native else profile.url
            url = base + path
            response = client.get(url) if payload is None else client.post(url, json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException:
        raise HTTPException(504, "Сервер не ответил вовремя.") from None
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise HTTPException(502, STATUS_ERRORS.get(status, f"Сервер вернул HTTP {status}.")) from None
    except httpx.RequestError:
        raise HTTPException(502, "Не удалось подключиться. Проверьте адрес и запуск сервера.") from None
    except ValueError:
        raise HTTPException(502, "Сервер вернул ответ в неизвестном формате.") from None


@router.post("/models", dependencies=mutating)
def list_models(profile: Profile):
    if not load_settings().enabled:
        raise HTTPException(409, "Сначала включите и сохраните настройки помощника.")
    response = provider_request(profile, "/models")
    models = response.get("data") if isinstance(response, dict) else None
    if not isinstance(models, list):
        raise HTTPException(502, "Сервер не вернул список моделей. Можно ввести модель вручную.")
    return {"models": sorted({item["id"] for item in models if isinstance(item, dict)
                              and isinstance(item.get("id"), str) and 0 < len(item["id"]) <= 200})}


class UnloadRequest(BaseModel):
    profile: Profile
    instance_id: str = Field(min_length=1, max_length=300)


def loaded_models(profile):
    if profile.provider == "ollama":
        response = provider_request(profile, "/api/ps", native=True)
    elif profile.provider == "lm-studio":
        response = provider_request(profile, "/api/v1/models", native=True)
    else:
        raise HTTPException(422, "Выгрузка из настроек доступна для Ollama и LM Studio.")
    models = response.get("models") if isinstance(response, dict) else None
    if not isinstance(models, list):
        raise HTTPException(502, "Сервер не вернул сведения о загруженных моделях.")
    result = {}
    for model in models:
        if not isinstance(model, dict):
            continue
        if profile.provider == "ollama":
            instance = model.get("model") or model.get("name")
            if isinstance(instance, str) and instance:
                result[instance] = instance
        else:
            for item in model.get("loaded_instances") or []:
                instance = item.get("id") if isinstance(item, dict) else None
                if isinstance(instance, str) and instance:
                    result[instance] = model.get("display_name") or instance
    return [{"id": instance, "name": result[instance]} for instance in sorted(result)]


@router.post("/loaded", dependencies=mutating)
def get_loaded(profile: Profile):
    return {"models": loaded_models(profile)}


@router.post("/unload", dependencies=mutating)
def unload(body: UnloadRequest):
    profile, instance = body.profile, body.instance_id
    if not probe_lock.acquire(blocking=False):
        raise HTTPException(409, "Дождитесь завершения тестового ответа.")
    try:
        models = loaded_models(profile)
        if not any(item["id"] == instance for item in models):
            return {"models": models, "loaded": False}
        if profile.provider == "ollama":
            provider_request(profile, "/api/generate", {"model": instance, "keep_alive": 0}, native=True)
        else:
            provider_request(profile, "/api/v1/models/unload", {"instance_id": instance}, native=True)
        models = loaded_models(profile)
        return {"models": models, "loaded": any(item["id"] == instance for item in models)}
    finally:
        probe_lock.release()


@router.post("/probe", dependencies=mutating)
def probe(profile: Profile):
    if not load_settings().enabled:
        raise HTTPException(409, "Сначала включите и сохраните настройки помощника.")
    if not profile.model:
        raise HTTPException(422, "Выберите или введите модель.")
    if not probe_lock.acquire(blocking=False):
        raise HTTPException(409, "Проверка уже выполняется.")
    try:
        response = provider_request(profile, "/chat/completions", {
            "model": profile.model, "messages": [{"role": "user", "content": "Ответь одним словом: готов."}],
            "temperature": profile.temperature,
            "max_tokens": min(profile.max_tokens, 128 if profile.provider == "polza" else 512),
            "stream": False,
        })
    finally:
        probe_lock.release()
    try:
        text = response["choices"][0]["message"]["content"]
        if isinstance(text, str) and text.strip():
            return {"text": text.strip()[:2000]}
    except (IndexError, KeyError, TypeError):
        pass
    raise HTTPException(502, "Модель не вернула текст. Проверьте лимит ответа или выберите другую чат-модель.")


@router.post("/llama/status", dependencies=mutating)
def llama_status(profile: Profile):
    return {"status": llama_process.status(profile)}


@router.post("/llama/start", dependencies=mutating)
def llama_start(profile: Profile):
    if not load_settings().enabled:
        raise HTTPException(409, "Сначала включите и сохраните настройки помощника.")
    llama_process.start(profile)
    return {"status": "starting"}


@router.post("/llama/stop", dependencies=mutating)
def llama_stop(profile: Profile):
    if not probe_lock.acquire(blocking=False):
        raise HTTPException(409, "Дождитесь завершения тестового ответа.")
    try:
        llama_process.stop(profile)
    finally:
        probe_lock.release()
    return {"status": "stopped"}


def profile_identity(profile: Profile):
    """Opaque fingerprint of the destination, model and generation settings."""
    data = {
        "id": profile.id, "provider": profile.provider, "url": profile.url, "model": profile.model,
        "temperature": profile.temperature, "max_tokens": profile.max_tokens,
        "context_tokens": profile.context_tokens,
    }
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def adapter_for_profile(profile: Profile) -> ChatAdapter:
    return adapter_for(profile.provider)


def validate_chat_adapter(profile: Profile, adapter: ChatAdapter) -> ChatAdapter:
    if not isinstance(adapter, ChatAdapter):
        raise HTTPException(409, "Сервер не подтвердил адаптер провайдера. Отправка запрещена.")
    if not isinstance(adapter.provider_id, str) or not adapter.provider_id:
        raise HTTPException(409, "Сервер не подтвердил провайдера профиля. Отправка запрещена.")
    if adapter.mode not in ("local", "cloud"):
        raise HTTPException(409, "Сервер не подтвердил режим провайдера. Отправка запрещена.")
    if profile.provider == "polza" or adapter.provider_id == "polza":
        if not (profile.provider == adapter.provider_id == "polza"
                and adapter.mode == "cloud"
                and profile.url == DEFAULTS["polza"][1]):
            raise HTTPException(409, "Конфигурация Polza AI не соответствует проверенному провайдеру и режиму.")
    return adapter


def chat_adapter(profile: Profile) -> ChatAdapter:
    try:
        adapter = adapter_for_profile(profile)
    except ValueError:
        raise HTTPException(409, "Провайдер профиля не поддерживается сервером. Отправка запрещена.") from None
    return validate_chat_adapter(profile, adapter)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=CHAT_MAX_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Сообщение не должно быть пустым.")
        return value


class ChatPlace(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chapter: int = Field(ge=0, le=500)
    cell: int | None = Field(default=None, ge=0, le=1_000_000)
    line: int | None = Field(default=None, ge=1)


class ChatArchive(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chat_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    turn_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    epoch: str = Field(pattern=r"^[0-9a-f]{32}$")


class ChatContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["selection", "fragment", "glossary"]
    title: str = Field(min_length=1, max_length=200)
    source: str = Field(default="", max_length=300)
    content: str = Field(min_length=1, max_length=ai_context.CONTEXT_MAX_CONTENT_CHARS)

    @field_validator("title", "content")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Фрагмент контекста не должен быть пустым.")
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    lecture: int = Field(ge=0, le=14)
    profile_id: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    messages: list[ChatMessage] = Field(default_factory=list, max_length=CHAT_MAX_MESSAGES)
    question: str | None = Field(default=None, max_length=CHAT_MAX_MESSAGE_CHARS)
    context: list[ChatContextItem] = Field(default_factory=list, max_length=ai_context.CONTEXT_MAX_ITEMS)
    instruction_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    place: ChatPlace | None = None
    archive: ChatArchive | None = None
    cloud_consent: bool = False

    @model_validator(mode="after")
    def dialog(self):
        if self.question is None:
            # Legacy AI-02..04 request: complete dialog in `messages`, no server instruction.
            if self.context:
                raise ValueError("Контекст передаётся только вместе с отдельным вопросом.")
            if self.instruction_hash is not None:
                raise ValueError("Хеш инструкции передаётся только вместе с отдельным вопросом.")
            if not self.messages:
                raise ValueError("Сообщение не должно быть пустым.")
            if self.messages[-1].role != "user":
                raise ValueError("Последнее сообщение должно быть от пользователя.")
            if sum(len(message.content) for message in self.messages) > CHAT_MAX_TOTAL_CHARS:
                raise ValueError("Слишком длинная история диалога.")
            return self
        # AI-05 structured request: question is separate, messages are complete history pairs.
        if not self.question.strip():
            raise ValueError("Вопрос не должен быть пустым.")
        if self.instruction_hash is None:
            raise ValueError("Не передан хеш инструкции персонализации.")
        if len(self.messages) % 2 != 0:
            raise ValueError("История должна состоять из пар «вопрос — ответ».")
        for index, message in enumerate(self.messages):
            expected = "user" if index % 2 == 0 else "assistant"
            if message.role != expected:
                raise ValueError("История должна чередовать роль пользователя и помощника без сиротских ответов.")
        if len(self.messages) + 1 > CHAT_MAX_MESSAGES:
            raise ValueError("Слишком длинная история диалога.")
        total = len(self.question) + sum(len(message.content) for message in self.messages)
        if total > CHAT_MAX_TOTAL_CHARS:
            raise ValueError("Слишком длинная история диалога.")
        if sum(len(item.content) for item in self.context) > ai_context.CONTEXT_MAX_TOTAL_CHARS:
            raise ValueError("Слишком длинный контекст.")
        if sum(1 for item in self.context if item.kind == "selection") > 1:
            raise ValueError("Передайте не более одного явного выделения.")
        return self


@router.get("/chat/state")
def chat_state():
    """Saved profiles and their opaque identities. Never contacts providers."""
    settings = load_settings()
    instruction = build_instruction(settings.personalization)
    return {
        "enabled": settings.enabled,
        "active_id": settings.active_id,
        "personalization": settings.personalization.model_dump(),
        "instruction": instruction,
        "instruction_hash": ai_context.instruction_hash(settings.personalization),
        "profiles": [{
            "id": profile.id, "name": profile.name, "provider": profile.provider,
            "model": profile.model, "max_tokens": profile.max_tokens,
            "context_tokens": profile.context_tokens,
            "mode": chat_adapter(profile).mode,
            "identity": profile_identity(profile),
        } for profile in settings.profiles],
    }


def chat_messages(body: ChatRequest, settings: Settings):
    if body.question is None:
        return [{"role": message.role, "content": message.content} for message in body.messages]
    instruction = build_instruction(settings.personalization)
    context = [item.model_dump() for item in body.context]
    history = [{"role": message.role, "content": message.content} for message in body.messages]
    return ai_context.build_outbound_messages(history, context, body.question, instruction)


def chat_target(body: ChatRequest):
    settings = load_settings()
    if not settings.enabled:
        raise HTTPException(409, "Сначала включите и сохраните настройки помощника.")
    profile = next((item for item in settings.profiles if item.id == body.profile_id), None)
    if profile is None:
        raise HTTPException(409, "Профиль не найден. Начните новый диалог.")
    if not profile.model:
        raise HTTPException(422, "Выберите или введите модель в настройках ИИ.")
    identity = profile_identity(profile)
    if identity != body.identity:
        raise HTTPException(409, "Профиль или его модель изменились. Начните новый диалог.")
    if body.question is not None:
        if body.instruction_hash != ai_context.instruction_hash(settings.personalization):
            raise HTTPException(
                409,
                "Настройки персонализации изменились. Обновите предпросмотр и подтвердите отправку снова.",
            )
    outbound = chat_messages(body, settings)
    budget = profile.context_tokens - profile.max_tokens
    estimate = estimate_messages_tokens(outbound)
    if estimate > budget:
        raise HTTPException(
            422,
            f"Запрос не помещается в бюджет ввода: оценка {estimate} токенов при бюджете {budget} токенов "
            f"(окно контекста {profile.context_tokens} − резерв ответа max_tokens {profile.max_tokens}). "
            "Вопрос и выделение не обрезаны; уменьшите контекст или увеличьте окно контекста в настройках ИИ.",
        )
    adapter = chat_adapter(profile)
    if adapter.mode == "cloud" and not body.cloud_consent:
        raise HTTPException(428, "Подтвердите отправку сообщений в облако.")
    key = None
    if adapter.provider_id == "polza":
        key = polza_key()
        if not key:
            raise HTTPException(422, "Сначала сохраните ключ Polza AI.")
    attempt = ChatAttempt(
        adapter=adapter, profile_id=profile.id,
        profile_version=identity, model_id=profile.model,
    )
    return profile, key, chat_payload(profile, outbound), attempt


def chat_payload(profile: Profile, outbound):
    return {
        "model": profile.model,
        "messages": outbound,
        "temperature": profile.temperature,
        "max_tokens": profile.max_tokens,
        "stream": True,
    }


def _store_turn(archive_turn, answer):
    return bool(ai_archive.append_turn(**archive_turn, answer=answer))


def archive_turn_data(body: ChatRequest, profile: Profile, attempt: ChatAttempt):
    """Local metadata for an opt-in archived turn; never sent to the provider."""
    if body.archive is None:
        return None
    question = body.question if body.question is not None else body.messages[-1].content
    return {
        "chat_id": body.archive.chat_id,
        "turn_id": body.archive.turn_id,
        "epoch": body.archive.epoch,
        "lecture": body.lecture,
        "profile_id": attempt.profile_id,
        "profile_name": profile.name,
        "identity": attempt.profile_version,
        "model": attempt.model_id,
        "mode": attempt.adapter.mode,
        "question": question,
        "place": body.place.model_dump() if body.place is not None else None,
        "context": [item.model_dump() for item in body.context],
    }


class SSEChatParser:
    """Incremental parser for OpenAI-compatible `data:` server-sent events."""
    def __init__(self):
        self.buffer = b""
        self.data = []
        self.finished = False
        self.failed = None

    def decode_line(self, raw: bytes):
        text = raw.rstrip(b"\r").decode("utf-8")
        return text[1:] if text.startswith("\ufeff") else text

    def feed(self, chunk: bytes):
        self.buffer += chunk
        events = []
        while b"\n" in self.buffer and not self.finished and not self.failed:
            raw, self.buffer = self.buffer.split(b"\n", 1)
            try:
                line = self.decode_line(raw)
            except UnicodeDecodeError:
                self.failed = "Сервер вернул текст в неизвестной кодировке."
                break
            events.extend(self.process_line(line))
        return events

    def close(self):
        events = []
        if self.buffer:
            raw, self.buffer = self.buffer, b""
            try:
                events.extend(self.process_line(self.decode_line(raw)))
            except UnicodeDecodeError:
                self.failed = "Сервер вернул текст в неизвестной кодировке."
                return events
        events.extend(self.process_line(""))
        return events

    def process_line(self, line):
        if self.finished or self.failed:
            return []
        if line == "":
            if not self.data:
                return []
            raw = "\n".join(self.data)
            self.data = []
            return self.process_data(raw)
        if line.startswith(":"):
            return []
        field, sep, value = line.partition(":")
        if not sep:
            field, value = line, ""
        elif value.startswith(" "):
            value = value[1:]
        if field == "data":
            self.data.append(value)
        # event, id, retry and unknown service fields are ignored.
        return []

    def process_data(self, raw):
        if raw.strip() == "[DONE]":
            self.finished = True
            return [{"type": "done"}]
        try:
            data = json.loads(raw)
        except ValueError:
            self.failed = "Сервер вернул некорректный поток."
            return []
        if not isinstance(data, dict):
            return []
        if data.get("error"):
            self.failed = "Сервер сообщил об ошибке."
            return []
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return []
        choice = choices[0]
        events = []
        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            # reasoning_content, role, tool_calls and other service fields are ignored.
            if isinstance(content, str) and content:
                events.append({"type": "delta", "text": content})
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            if finish_reason == "length":
                self.failed = (
                    "Модель достигла лимита ответа. Увеличьте «Лимит ответа» в настройках ИИ "
                    "или выберите другую модель."
                )
            else:
                events.append({"type": "done"})
            self.finished = True
        return events


def ndjson(event):
    return json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"


class ChatStreamingResponse(StreamingResponse):
    """Streams NDJSON and always watches ASGI disconnect while the generator runs.

    Starlette 1.10 skips its receive-based disconnect listener when ASGI
    spec_version >= 2.4 and relies on send() failing. That is too late while
    waiting for upstream headers or a silent model. This response runs the
    listener for every HTTP ASGI version and explicitly closes the async
    generator, so upstream clients are released even when no chunk is sent.
    """
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await super().__call__(scope, receive, send)
            return
        try:
            async with anyio.create_task_group() as task_group:
                async def pump():
                    try:
                        await self.stream_response(send)
                    except OSError:
                        pass
                    finally:
                        task_group.cancel_scope.cancel()

                task_group.start_soon(pump)
                try:
                    await self.listen_for_disconnect(receive)
                finally:
                    task_group.cancel_scope.cancel()
        finally:
            with anyio.CancelScope(shield=True):
                close = getattr(self.body_iterator, "aclose", None)
                if close is not None:
                    await close()
        if self.background is not None:
            await self.background()


def provider_chat_headers(profile: Profile, key, adapter: ChatAdapter):
    validate_chat_adapter(profile, adapter)
    headers = {"Accept": "text/event-stream"}
    if adapter.provider_id == "polza" and key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


async def chat_stream(profile: Profile, key, payload, attempt: ChatAttempt, archive_turn=None):
    adapter = attempt.adapter
    parser = SSEChatParser()
    parts = [] if archive_turn is not None else None
    client = httpx.AsyncClient(timeout=httpx.Timeout(90, connect=4), follow_redirects=False, trust_env=False)
    upstream = None

    async def encode(event):
        if event.get("type") == "delta":
            if parts is not None:
                parts.append(event["text"])
            return ndjson(event)
        if event.get("type") == "done" and archive_turn is not None:
            archived = False
            answer = "".join(parts)
            if answer.strip():
                try:
                    archived = await anyio.to_thread.run_sync(_store_turn, archive_turn, answer)
                except Exception:
                    archived = False
            return ndjson({**event, "archived": archived})
        return ndjson(event)

    try:
        yield ndjson({"type": "start", "model": profile.model, "profile": profile.name, "mode": adapter.mode})
        request = client.build_request(
            "POST", profile.url + "/chat/completions", json=payload,
            headers=provider_chat_headers(profile, key, adapter))
        try:
            upstream = await client.send(request, stream=True)
        except httpx.TimeoutException:
            yield ndjson({"type": "error", "message": "Сервер не ответил вовремя."})
            return
        except httpx.RequestError:
            yield ndjson({"type": "error", "message": "Не удалось подключиться. Проверьте адрес и запуск сервера."})
            return
        if upstream.status_code != 200:
            status = upstream.status_code
            if 300 <= status < 400:
                message = "Сервер выполнил перенаправление. Проверьте адрес API."
            else:
                message = STATUS_ERRORS.get(status, f"Сервер вернул HTTP {status}.")
            yield ndjson({"type": "error", "message": message})
            return
        try:
            async for chunk in upstream.aiter_bytes():
                for event in parser.feed(chunk):
                    yield await encode(event)
                if parser.finished or parser.failed:
                    break
            if not parser.finished and not parser.failed:
                for event in parser.close():
                    yield await encode(event)
        except httpx.TimeoutException:
            parser.failed = "Сервер не ответил вовремя."
        except httpx.HTTPError:
            parser.failed = "Соединение с сервером прервалось."
        if parser.failed:
            yield ndjson({"type": "error", "message": parser.failed})
        elif not parser.finished:
            yield ndjson({"type": "error", "message": "Соединение прервано до завершения ответа."})
    finally:
        with anyio.CancelScope(shield=True):
            if upstream is not None:
                await upstream.aclose()
            await client.aclose()


@router.post("/chat", dependencies=mutating)
async def chat(body: ChatRequest):
    profile, key, payload, attempt = chat_target(body)
    return ChatStreamingResponse(
        chat_stream(profile, key, payload, attempt, archive_turn_data(body, profile, attempt)),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
