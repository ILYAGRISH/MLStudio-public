"""Local HTTP API for the optional assistant dialog archive."""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import ai_archive, ai_archive_export

ARCHIVE_PREFIX = "/api/assistant/archive"
ChatId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]
TurnId = Annotated[str, Path(pattern=r"^[0-9a-f]{32}$")]


def same_origin(request: Request):
    """Use the assistant's origin check without importing it at module load."""
    from .ai_settings import same_origin as check
    return check(request)


class NoStoreRoute(APIRoute):
    """Never let browsers or proxies cache archive responses."""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            try:
                response = await original(request)
            except HTTPException as exc:
                response = await http_exception_handler(request, exc)
            except RequestValidationError as exc:
                response = await request_validation_exception_handler(request, exc)
            response.headers["Cache-Control"] = "no-store"
            return response

        return handler


router = APIRouter(route_class=NoStoreRoute)
mutating = [Depends(same_origin)]


def _run(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except KeyError:
        raise HTTPException(404, "Диалог не найден.") from None
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Локальный архив временно недоступен.") from None


class StateBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


class RenameBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


class FavoriteBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    favorite: bool


@router.get("/state")
def archive_state():
    return _run(ai_archive.state)


@router.put("/state", dependencies=mutating)
def archive_set_state(body: StateBody):
    return _run(ai_archive.set_enabled, body.enabled)


@router.get("/chats")
def archive_chats(q: str = "", lecture: int | None = None, favorite: bool = False):
    if lecture is not None and (type(lecture) is not int or not 0 <= lecture <= 14):
        raise HTTPException(422, "Лекция должна быть целым числом от 0 до 14.")
    return {"chats": _run(
        ai_archive.list_chats, q=q, lecture=lecture, favorite=favorite
    )}


@router.get("/chats/{chat_id}")
def archive_chat(chat_id: ChatId):
    return _run(ai_archive.get_chat, chat_id)


@router.patch("/chats/{chat_id}", dependencies=mutating)
def archive_rename(chat_id: ChatId, body: RenameBody):
    return _run(ai_archive.rename_chat, chat_id, body.title)


@router.put("/chats/{chat_id}/turns/{turn_id}/favorite", dependencies=mutating)
def archive_favorite(chat_id: ChatId, turn_id: TurnId, body: FavoriteBody):
    return _run(ai_archive.set_favorite, chat_id, turn_id, body.favorite)


@router.delete("/chats/{chat_id}", dependencies=mutating)
def archive_delete(chat_id: ChatId):
    _run(ai_archive.delete_chat, chat_id)
    return {"ok": True}


@router.delete("/chats", dependencies=mutating)
def archive_clear():
    _run(ai_archive.clear_chats)
    return {"ok": True}


@router.get("/chats/{chat_id}/export")
def archive_export(chat_id: ChatId):
    detail = _run(ai_archive.get_chat, chat_id)
    markdown = _run(ai_archive_export.export_markdown, detail)
    return Response(
        content=markdown.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="ai-dialog-{chat_id}.md"',
            "Cache-Control": "no-store",
        },
    )
