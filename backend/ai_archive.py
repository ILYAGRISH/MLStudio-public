"""AI-06.1 optional local AI archive (SQLite-only storage layer).

The archive owns four private tables in ``studio.db`` and keeps its own schema
version in ``ai_archive_meta``. It never changes ``PRAGMA user_version`` or
neighbouring tables. Schema creation is lazy and transactional.
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "storage" / "studio.db"
SCHEMA_VERSION = 1
CONNECT_TIMEOUT = 1.0
TITLE_MAX = 120

_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_META_KEYS = frozenset(("id", "schema_version", "enabled", "epoch"))
_CHAT_KEYS = frozenset((
    "id", "title", "lecture", "profile_id", "profile_name", "identity",
    "model", "mode", "created_at", "updated_at",
))
_TURN_KEYS = frozenset((
    "chat_id", "id", "user_id", "assistant_id", "question", "answer",
    "status", "favorite", "created_at", "place", "context",
))
_DELETED_KEYS = frozenset(("chat_id",))
_TABLE_COLUMNS = {
    "ai_archive_meta": _META_KEYS,
    "ai_archive_chats": _CHAT_KEYS,
    "ai_archive_turns": _TURN_KEYS,
    "ai_archive_deleted": _DELETED_KEYS,
}
_PLACE_KEYS = frozenset(("chapter", "cell", "line"))
_CONTEXT_KEYS = frozenset(("kind", "title", "source", "content"))
_INVALID = object()

_DDL = (
    """CREATE TABLE IF NOT EXISTS ai_archive_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        schema_version INTEGER NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 0 CHECK (enabled IN (0, 1)),
        epoch TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS ai_archive_chats (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        lecture INTEGER NOT NULL,
        profile_id TEXT NOT NULL,
        profile_name TEXT NOT NULL,
        identity TEXT NOT NULL,
        model TEXT NOT NULL,
        mode TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS ai_archive_turns (
        chat_id TEXT NOT NULL,
        id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        assistant_id TEXT NOT NULL,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'done' CHECK (status = 'done'),
        favorite INTEGER NOT NULL DEFAULT 0 CHECK (favorite IN (0, 1)),
        created_at TEXT NOT NULL,
        place TEXT,
        context TEXT NOT NULL,
        PRIMARY KEY (chat_id, id),
        FOREIGN KEY (chat_id) REFERENCES ai_archive_chats(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS ai_archive_deleted (
        chat_id TEXT PRIMARY KEY
    )""",
)
_INDEX_DDL = (
    """CREATE INDEX IF NOT EXISTS ai_archive_turns_chat
       ON ai_archive_turns(chat_id)""",
)

_SUMMARY_SELECT = """
    SELECT c.id, c.title, c.lecture, c.profile_id, c.profile_name,
           c.identity, c.model, c.mode, c.created_at, c.updated_at,
           (SELECT COUNT(*) FROM ai_archive_turns t WHERE t.chat_id = c.id),
           (SELECT COUNT(*) FROM ai_archive_turns t
             WHERE t.chat_id = c.id AND t.favorite = 1)
      FROM ai_archive_chats c
"""


def _columns(con, table):
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    if rows:
        return frozenset(row[1] for row in rows)
    exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE name=? AND type IN ('table', 'view')",
        (table,),
    ).fetchone()
    return frozenset() if exists else None


def migrate(con: sqlite3.Connection) -> None:
    """Create/upgrade archive tables in one transaction; roll back on any error."""
    if con.in_transaction:
        raise sqlite3.OperationalError("Миграция архива требует отсутствия активной транзакции.")
    con.execute("PRAGMA foreign_keys=ON")
    try:
        con.execute("BEGIN IMMEDIATE")
        meta_columns = _columns(con, "ai_archive_meta")
        if meta_columns is not None:
            if meta_columns != _META_KEYS:
                raise sqlite3.DatabaseError("Некорректная схема метаданных архива.")
            row = con.execute(
                "SELECT schema_version, enabled, epoch FROM ai_archive_meta WHERE id=1"
            ).fetchone()
            if row is not None:
                version = row[0]
                if (not isinstance(version, int) or isinstance(version, bool)
                        or version > SCHEMA_VERSION):
                    raise sqlite3.DatabaseError("Неподдерживаемая версия схемы архива.")
                if row[1] not in (0, 1) or not isinstance(row[2], str) or not row[2]:
                    raise sqlite3.DatabaseError("Повреждены метаданные архива.")
        for statement in _DDL:
            con.execute(statement)
        for table, expected in _TABLE_COLUMNS.items():
            if _columns(con, table) != expected:
                raise sqlite3.DatabaseError(f"Некорректная схема таблицы {table}.")
            row = con.execute(
                "SELECT type FROM sqlite_master WHERE name=?", (table,)
            ).fetchone()
            if row is None or row[0] != "table":
                raise sqlite3.DatabaseError(f"Таблица {table} недоступна.")
        for statement in _INDEX_DDL:
            con.execute(statement)
        row = con.execute(
            "SELECT schema_version FROM ai_archive_meta WHERE id=1"
        ).fetchone()
        if row is None:
            con.execute(
                """INSERT INTO ai_archive_meta(id, schema_version, enabled, epoch)
                   VALUES (1, ?, 0, ?)""",
                (SCHEMA_VERSION, uuid.uuid4().hex),
            )
        elif row[0] != SCHEMA_VERSION:
            con.execute(
                "UPDATE ai_archive_meta SET schema_version=? WHERE id=1",
                (SCHEMA_VERSION,),
            )
        con.commit()
    except BaseException:
        try:
            if con.in_transaction:
                con.rollback()
        except Exception:
            pass
        raise


def _schema_ready(con):
    try:
        row = con.execute(
            "SELECT schema_version FROM ai_archive_meta WHERE id=1"
        ).fetchone()
        if row is None or row[0] != SCHEMA_VERSION:
            return False
        count = con.execute(
            """SELECT COUNT(*) FROM sqlite_master
                WHERE type='table' AND name IN
                      ('ai_archive_meta', 'ai_archive_chats',
                       'ai_archive_turns', 'ai_archive_deleted')"""
        ).fetchone()[0]
        return count == len(_TABLE_COLUMNS)
    except sqlite3.Error:
        return False


def _open():
    path = Path(DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=CONNECT_TIMEOUT)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        if not _schema_ready(con):
            migrate(con)
    except BaseException:
        con.close()
        raise
    return con


@contextmanager
def _transaction(con):
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        if con.in_transaction:
            con.rollback()
        raise
    else:
        try:
            con.commit()
        except BaseException:
            if con.in_transaction:
                con.rollback()
            raise


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_uuid_hex(value):
    return isinstance(value, str) and _HEX32.fullmatch(value) is not None


def _is_identity(value):
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _fold(value):
    return value.casefold().replace("ё", "е")


def _fold_sql(value):
    if value is None:
        return ""
    return _fold(value if isinstance(value, str) else str(value))


def _context_text(raw):
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return ""
    if not isinstance(items, list):
        return ""
    parts = []
    for item in items:
        if not isinstance(item, dict):
            continue
        for key in ("kind", "title", "source", "content"):
            value = item.get(key)
            if isinstance(value, str):
                parts.append(value)
    return "\n".join(parts)


def _auto_title(question):
    title = " ".join(question.split())
    if len(title) > TITLE_MAX:
        title = title[:TITLE_MAX - 1].rstrip() + "…"
    return title


def _format_dt(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_dt(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _next_stamp(con):
    now = datetime.now(timezone.utc)
    row = con.execute("SELECT MAX(updated_at) FROM ai_archive_chats").fetchone()
    previous = _parse_dt(row[0]) if row is not None and row[0] else None
    if previous is not None and now <= previous:
        now = previous + timedelta(microseconds=1)
    return _format_dt(now)


def _message_ids(chat_id, turn_id):
    prefix = f"mlstudio/ai-archive/{chat_id}/{turn_id}"
    user_id = uuid.uuid5(uuid.NAMESPACE_URL, prefix + "/user").hex
    assistant_id = uuid.uuid5(uuid.NAMESPACE_URL, prefix + "/assistant").hex
    return user_id, assistant_id


def _normalize_place(place):
    if place is None:
        return None
    if not isinstance(place, dict) or not set(place).issubset(_PLACE_KEYS):
        return _INVALID
    if "chapter" not in place:
        return _INVALID
    chapter = place["chapter"]
    if not _is_int(chapter) or chapter < 0:
        return _INVALID
    cell = place.get("cell")
    if cell is not None and (not _is_int(cell) or cell < 0):
        return _INVALID
    normalized = {"chapter": chapter, "cell": cell}
    if "line" in place and place["line"] is not None:
        line = place["line"]
        if not _is_int(line) or line < 0:
            return _INVALID
        normalized["line"] = line
    return normalized


def _normalize_context(context):
    if not isinstance(context, list):
        return _INVALID
    result = []
    for item in context:
        if not isinstance(item, dict) or not set(item).issubset(_CONTEXT_KEYS):
            return _INVALID
        kind = item.get("kind")
        title = item.get("title")
        source = item.get("source", "")
        content = item.get("content")
        if (not _nonempty_str(kind) or not _nonempty_str(title)
                or not _nonempty_str(content) or not isinstance(source, str)):
            return _INVALID
        result.append({
            "kind": kind, "title": title, "source": source, "content": content,
        })
    return result


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _summary_from_row(row):
    return {
        "id": row[0],
        "title": row[1],
        "lecture": row[2],
        "profile_id": row[3],
        "profile_name": row[4],
        "identity": row[5],
        "model": row[6],
        "mode": row[7],
        "created_at": row[8],
        "updated_at": row[9],
        "turn_count": row[10],
        "favorite_count": row[11],
    }


def _fetch_summary(con, chat_id):
    row = con.execute(_SUMMARY_SELECT + " WHERE c.id=?", (chat_id,)).fetchone()
    return None if row is None else _summary_from_row(row)


def _fetch_detail(con, chat_id):
    summary = _fetch_summary(con, chat_id)
    if summary is None:
        return None
    rows = con.execute(
        """SELECT id, user_id, assistant_id, question, answer, status,
                  favorite, created_at, place, context
             FROM ai_archive_turns
            WHERE chat_id=?
            ORDER BY rowid ASC""",
        (chat_id,),
    ).fetchall()
    turns = []
    for row in rows:
        place = None
        if row[8] is not None:
            try:
                place = json.loads(row[8])
            except (TypeError, ValueError):
                place = None
        try:
            context = json.loads(row[9]) if row[9] is not None else []
        except (TypeError, ValueError):
            context = []
        if not isinstance(context, list):
            context = []
        turns.append({
            "id": row[0],
            "user_id": row[1],
            "assistant_id": row[2],
            "question": row[3],
            "answer": row[4],
            "status": "done",
            "favorite": bool(row[6]),
            "created_at": row[7],
            "place": place,
            "context": context,
        })
    return {**summary, "turns": turns}


def state():
    with closing(_open()) as con:
        row = con.execute(
            "SELECT enabled, epoch FROM ai_archive_meta WHERE id=1"
        ).fetchone()
    return {"enabled": bool(row[0]), "epoch": row[1]}


def set_enabled(enabled: bool):
    flag = bool(enabled)
    with closing(_open()) as con:
        with _transaction(con):
            row = con.execute(
                "SELECT enabled, epoch FROM ai_archive_meta WHERE id=1"
            ).fetchone()
            if bool(row[0]) != flag:
                epoch = uuid.uuid4().hex
                while epoch == row[1]:
                    epoch = uuid.uuid4().hex
                con.execute(
                    "UPDATE ai_archive_meta SET enabled=?, epoch=? WHERE id=1",
                    (int(flag), epoch),
                )
            else:
                epoch = row[1]
            result = {"enabled": flag, "epoch": epoch}
    return result


def append_turn(*, chat_id: str, turn_id: str, epoch: str, lecture: int,
                profile_id: str, profile_name: str, identity: str, model: str,
                mode: str, question: str, answer: str,
                place: dict | None, context: list[dict]) -> bool:
    if not _is_uuid_hex(chat_id) or not _is_uuid_hex(turn_id):
        return False
    if not _is_identity(identity):
        return False
    if not isinstance(epoch, str) or not epoch:
        return False
    if not _is_int(lecture) or not 0 <= lecture <= 14:
        return False
    for value in (profile_id, profile_name, model, mode):
        if not _nonempty_str(value):
            return False
    if not isinstance(question, str) or not question.strip():
        return False
    if not isinstance(answer, str) or not answer.strip():
        return False
    normalized_place = _normalize_place(place)
    if normalized_place is _INVALID:
        return False
    normalized_context = _normalize_context(context)
    if normalized_context is _INVALID:
        return False
    place_json = None if normalized_place is None else _dumps(normalized_place)
    context_json = _dumps(normalized_context)

    with closing(_open()) as con:
        with _transaction(con):
            meta = con.execute(
                "SELECT enabled, epoch FROM ai_archive_meta WHERE id=1"
            ).fetchone()
            if meta is None or not bool(meta[0]) or meta[1] != epoch:
                return False
            if con.execute(
                "SELECT 1 FROM ai_archive_deleted WHERE chat_id=?", (chat_id,)
            ).fetchone() is not None:
                return False
            chat = con.execute(
                """SELECT lecture, profile_id, identity, mode, model
                     FROM ai_archive_chats WHERE id=?""",
                (chat_id,),
            ).fetchone()
            if chat is not None:
                if (chat[0] != lecture or chat[1] != profile_id
                        or chat[2] != identity or chat[3] != mode
                        or chat[4] != model):
                    return False
                existing = con.execute(
                    """SELECT question, answer, place, context
                         FROM ai_archive_turns WHERE chat_id=? AND id=?""",
                    (chat_id, turn_id),
                ).fetchone()
                if existing is not None:
                    if existing[0] != question or existing[1] != answer:
                        return False
                    try:
                        stored_place = (None if existing[2] is None
                                        else json.loads(existing[2]))
                        stored_context = json.loads(existing[3])
                    except (TypeError, ValueError):
                        return False
                    return stored_place == normalized_place and stored_context == normalized_context

            stamp = _next_stamp(con)
            if chat is None:
                title = _auto_title(question)
                con.execute(
                    """INSERT INTO ai_archive_chats
                           (id, title, lecture, profile_id, profile_name,
                            identity, model, mode, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (chat_id, title, lecture, profile_id, profile_name,
                     identity, model, mode, stamp, stamp),
                )
            else:
                con.execute(
                    "UPDATE ai_archive_chats SET updated_at=? WHERE id=?",
                    (stamp, chat_id),
                )
            user_id, assistant_id = _message_ids(chat_id, turn_id)
            con.execute(
                """INSERT INTO ai_archive_turns
                       (chat_id, id, user_id, assistant_id, question, answer,
                        status, favorite, created_at, place, context)
                   VALUES (?, ?, ?, ?, ?, ?, 'done', 0, ?, ?, ?)""",
                (chat_id, turn_id, user_id, assistant_id, question, answer,
                 stamp, place_json, context_json),
            )
            return True


def get_chat(chat_id: str):
    if not isinstance(chat_id, str):
        raise KeyError(chat_id)
    with closing(_open()) as con:
        detail = _fetch_detail(con, chat_id)
    if detail is None:
        raise KeyError(chat_id)
    return detail


def list_chats(q="", lecture=None, favorite=False):
    query = "" if q is None else str(q)
    needle = _fold(query.strip())
    with closing(_open()) as con:
        where = []
        params = []
        if lecture is not None:
            where.append("c.lecture=?")
            params.append(lecture)
        if favorite:
            where.append("""EXISTS (
                SELECT 1 FROM ai_archive_turns f
                 WHERE f.chat_id=c.id AND f.favorite=1)""")
        if needle:
            con.create_function("archive_casefold", 1, _fold_sql)
            con.create_function("archive_context_text", 1, _context_text)
            where.append("""(
                instr(archive_casefold(c.title), ?) > 0 OR EXISTS (
                    SELECT 1 FROM ai_archive_turns t
                     WHERE t.chat_id=c.id AND (
                        instr(archive_casefold(t.question), ?) > 0 OR
                        instr(archive_casefold(t.answer), ?) > 0 OR
                        instr(archive_casefold(archive_context_text(t.context)), ?) > 0
                    )
                )
            )""")
            params.extend((needle, needle, needle, needle))
        sql = _SUMMARY_SELECT
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY c.updated_at DESC, c.rowid DESC"
        rows = con.execute(sql, params).fetchall()
    return [_summary_from_row(row) for row in rows]


def rename_chat(chat_id: str, title: str):
    if not isinstance(title, str):
        raise ValueError("Название диалога не должно быть пустым.")
    clean = title.strip()
    if not clean or len(clean) > TITLE_MAX:
        raise ValueError("Название диалога должно содержать от 1 до 120 символов.")
    if not isinstance(chat_id, str):
        raise KeyError(chat_id)
    with closing(_open()) as con:
        with _transaction(con):
            row = con.execute(
                "SELECT 1 FROM ai_archive_chats WHERE id=?", (chat_id,)
            ).fetchone()
            if row is None:
                raise KeyError(chat_id)
            stamp = _next_stamp(con)
            con.execute(
                "UPDATE ai_archive_chats SET title=?, updated_at=? WHERE id=?",
                (clean, stamp, chat_id),
            )
            detail = _fetch_detail(con, chat_id)
    return detail


def set_favorite(chat_id: str, turn_id: str, favorite: bool):
    if not isinstance(chat_id, str):
        raise KeyError(chat_id)
    if not isinstance(turn_id, str):
        raise KeyError(turn_id)
    flag = 1 if bool(favorite) else 0
    with closing(_open()) as con:
        with _transaction(con):
            chat = con.execute(
                "SELECT 1 FROM ai_archive_chats WHERE id=?", (chat_id,)
            ).fetchone()
            if chat is None:
                raise KeyError(chat_id)
            turn = con.execute(
                """SELECT favorite FROM ai_archive_turns
                    WHERE chat_id=? AND id=?""",
                (chat_id, turn_id),
            ).fetchone()
            if turn is None:
                raise KeyError(turn_id)
            if int(turn[0]) != flag:
                con.execute(
                    """UPDATE ai_archive_turns SET favorite=?
                        WHERE chat_id=? AND id=?""",
                    (flag, chat_id, turn_id),
                )
                stamp = _next_stamp(con)
                con.execute(
                    "UPDATE ai_archive_chats SET updated_at=? WHERE id=?",
                    (stamp, chat_id),
                )
            detail = _fetch_detail(con, chat_id)
    return detail


def delete_chat(chat_id: str):
    if not isinstance(chat_id, str):
        raise KeyError(chat_id)
    with closing(_open()) as con:
        with _transaction(con):
            row = con.execute(
                "SELECT 1 FROM ai_archive_chats WHERE id=?", (chat_id,)
            ).fetchone()
            if row is None:
                raise KeyError(chat_id)
            con.execute(
                "INSERT OR IGNORE INTO ai_archive_deleted(chat_id) VALUES (?)",
                (chat_id,),
            )
            con.execute("DELETE FROM ai_archive_chats WHERE id=?", (chat_id,))


def clear_chats():
    with closing(_open()) as con:
        with _transaction(con):
            con.execute(
                """INSERT OR IGNORE INTO ai_archive_deleted(chat_id)
                   SELECT id FROM ai_archive_chats"""
            )
            con.execute("DELETE FROM ai_archive_chats")
            con.execute(
                "UPDATE ai_archive_meta SET epoch=? WHERE id=1",
                (uuid.uuid4().hex,),
            )
