import re
import sqlite3
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend import ai_archive, bookmarks, progress

TABLES = {"ai_archive_meta", "ai_archive_chats", "ai_archive_turns", "ai_archive_deleted"}
HEX32 = re.compile(r"^[0-9a-f]{32}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def uid():
    return uuid.uuid4().hex


class ArchiveCase(unittest.TestCase):
    migrate_in_setup = True

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db_path = Path(self.temp.name) / "studio.db"
        self.patcher = patch.object(ai_archive, "DB", self.db_path)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        if self.migrate_in_setup:
            with closing(sqlite3.connect(self.db_path)) as con:
                ai_archive.migrate(con)

    def append(self, chat_id, turn_id, epoch, **overrides):
        data = dict(
            chat_id=chat_id, turn_id=turn_id, epoch=epoch, lecture=1,
            profile_id="local-profile", profile_name="Локальный профиль",
            identity="a" * 64, model="qwen2.5:7b", mode="local",
            question="Что такое переобучение?",
            answer="Переобучение — это запоминание обучающей выборки.",
            place={"chapter": 2, "cell": 7}, context=[],
        )
        data.update(overrides)
        return ai_archive.append_turn(**data)

    def enable(self):
        state = ai_archive.set_enabled(True)
        self.assertTrue(state["enabled"])
        self.assertIsInstance(state["epoch"], str)
        self.assertTrue(state["epoch"])
        return state["epoch"]

    def counts(self):
        with closing(sqlite3.connect(self.db_path)) as con:
            return tuple(con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                         for name in ("ai_archive_chats", "ai_archive_turns"))

    def archive_tables(self, con):
        return {name for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'ai_archive_%'")}

    def assert_no_orphans(self):
        chats = ai_archive.list_chats()
        with closing(sqlite3.connect(self.db_path)) as con:
            self.assertEqual(con.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(con.execute("SELECT COUNT(*) FROM ai_archive_chats").fetchone()[0], len(chats))
            turns = sum(ai_archive.get_chat(item["id"])["turn_count"] for item in chats)
            self.assertEqual(con.execute("SELECT COUNT(*) FROM ai_archive_turns").fetchone()[0], turns)

    def neighbor_snapshot(self):
        names = ("library", "course_bookmarks", "exercise_progress")
        with closing(sqlite3.connect(self.db_path)) as con:
            library = con.execute("SELECT kind, id, body FROM library ORDER BY id").fetchall()
            marks = con.execute("SELECT lecture, chapter FROM course_bookmarks ORDER BY lecture, chapter").fetchall()
            exercises = con.execute(
                "SELECT exercise_id, attempts, solved, answer, updated FROM exercise_progress "
                "ORDER BY exercise_id").fetchall()
            schema = {name: con.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()[0]
                      for name in names}
        return library, marks, exercises, schema


class ArchiveTests(ArchiveCase):
    def test_disabled_enabled_stale_epoch_and_no_backfill(self):
        initial = ai_archive.state()
        self.assertIs(initial["enabled"], False)
        self.assertIsInstance(initial["epoch"], str)
        self.assertTrue(initial["epoch"])
        disabled_epoch = initial["epoch"]
        chat_id, turn_id = uid(), uid()
        self.assertFalse(self.append(chat_id, turn_id, disabled_epoch))
        self.assertEqual(ai_archive.list_chats(), [])
        self.assertEqual(self.counts(), (0, 0))
        with self.assertRaises(KeyError):
            ai_archive.get_chat(chat_id)

        on = ai_archive.set_enabled(True)
        self.assertIs(on["enabled"], True)
        epoch = on["epoch"]
        self.assertNotEqual(epoch, disabled_epoch)
        self.assertFalse(self.append(chat_id, turn_id, disabled_epoch))
        self.assertTrue(self.append(chat_id, turn_id, epoch))
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)

        off = ai_archive.set_enabled(False)
        self.assertIs(off["enabled"], False)
        self.assertNotEqual(off["epoch"], epoch)
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)
        self.assertEqual([item["id"] for item in ai_archive.list_chats()], [chat_id])
        self.assertFalse(self.append(chat_id, uid(), epoch, question="Пока выключено"))
        self.assertFalse(self.append(chat_id, uid(), off["epoch"], question="Пока выключено ещё раз"))
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)

        back_on = ai_archive.set_enabled(True)
        self.assertIs(back_on["enabled"], True)
        new_epoch = back_on["epoch"]
        self.assertNotIn(new_epoch, {disabled_epoch, epoch, off["epoch"]})
        new_chat = uid()
        for stale, text in ((disabled_epoch, "Задним числом 1"),
                            (epoch, "Задним числом 2"),
                            (off["epoch"], "Задним числом 3")):
            self.assertFalse(self.append(new_chat, uid(), stale, question=text))
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)
        self.assertTrue(self.append(new_chat, uid(), new_epoch, question="Новый диалог"))
        self.assertEqual({item["id"] for item in ai_archive.list_chats()}, {chat_id, new_chat})

    def test_detail_snapshot_and_uuid_contract(self):
        epoch = self.enable()
        chat_id, turn_id = uid(), uid()
        context = [{"kind": "code", "title": "Ячейка 7", "source": "lecture",
                    "content": "print('снимок')"}]
        place = {"chapter": 2, "cell": 7, "line": 12}
        expected_context = [dict(item) for item in context]
        expected_place = dict(place)
        self.assertTrue(self.append(
            chat_id, turn_id, epoch, question="Что такое переобучение?",
            answer="Ответ про переобучение.", place=place, context=context))
        context[0]["content"] = "подмена"
        context.append({"kind": "text", "title": "Лишнее", "source": "user", "content": "нет"})
        place["line"] = 999
        self.assertFalse(self.append(
            chat_id, turn_id, epoch, question="Подмена вопроса", answer="Подмена ответа",
            place={"chapter": 9, "cell": 9}, context=[]))

        detail = ai_archive.get_chat(chat_id)
        self.assertEqual(detail["id"], chat_id)
        self.assertRegex(detail["id"], HEX32)
        self.assertIsInstance(detail["title"], str)
        self.assertIn("переобучение", detail["title"].lower())
        self.assertEqual(detail["lecture"], 1)
        self.assertEqual(detail["profile_id"], "local-profile")
        self.assertEqual(detail["profile_name"], "Локальный профиль")
        self.assertEqual(detail["identity"], "a" * 64)
        self.assertRegex(detail["identity"], HEX64)
        self.assertEqual(detail["model"], "qwen2.5:7b")
        self.assertEqual(detail["mode"], "local")
        self.assertTrue(detail["created_at"])
        self.assertTrue(detail["updated_at"])
        self.assertEqual(detail["turn_count"], 1)
        self.assertEqual(detail["favorite_count"], 0)
        self.assertEqual(len(detail["turns"]), 1)
        turn = detail["turns"][0]
        self.assertRegex(turn["id"], HEX32)
        self.assertRegex(turn["user_id"], HEX32)
        self.assertRegex(turn["assistant_id"], HEX32)
        self.assertNotEqual(turn["user_id"], turn["assistant_id"])
        self.assertEqual(turn["question"], "Что такое переобучение?")
        self.assertEqual(turn["answer"], "Ответ про переобучение.")
        self.assertEqual(turn["status"], "done")
        self.assertIs(turn["favorite"], False)
        self.assertTrue(turn["created_at"])
        self.assertEqual(turn["place"], expected_place)
        self.assertEqual(turn["context"], expected_context)

        detail["title"] = "взлом"
        detail["turns"][0]["answer"] = "взлом"
        detail["turns"][0]["context"][0]["content"] = "взлом"
        again = ai_archive.get_chat(chat_id)
        self.assertNotEqual(again["title"], "взлом")
        self.assertEqual(again["turns"][0]["answer"], "Ответ про переобучение.")
        self.assertEqual(again["turns"][0]["context"], expected_context)
        self.assertEqual([item["id"] for item in again["turns"]],
                         [item["id"] for item in detail["turns"]])

        self.assertTrue(self.append(
            chat_id, uid(), epoch, question="Второй вопрос", answer="Второй ответ",
            place=None, context=[]))
        later = ai_archive.get_chat(chat_id)
        self.assertEqual(later["turn_count"], 2)
        second = next(item for item in later["turns"] if item["answer"] == "Второй ответ")
        self.assertIsNone(second["place"])
        with self.assertRaises(KeyError):
            ai_archive.get_chat(uid())

    def test_russian_search_and_filters(self):
        epoch = self.enable()
        first, second, third = uid(), uid(), uid()
        first_turn, second_turn = uid(), uid()
        self.assertTrue(self.append(
            first, first_turn, epoch, lecture=1, question="Что такое переобучение?",
            answer="Модель запоминает обучающие примеры."))
        self.assertTrue(self.append(
            second, second_turn, epoch, lecture=2, question="Как работает градиентный спуск?",
            answer="Шаг против градиента функции потерь."))
        self.assertTrue(self.append(
            third, uid(), epoch, lecture=1, question="Что такое регуляризация?",
            answer="L2 штрафует большие веса."))

        def ids(**query):
            return {item["id"] for item in ai_archive.list_chats(**query)}

        self.assertEqual(ids(), {first, second, third})
        self.assertEqual(ids(q="переобучение"), {first})
        self.assertEqual(ids(q="ПЕРЕОБУЧЕНИЕ"), {first})
        self.assertEqual(ids(q="градиентный"), {second})
        self.assertEqual(ids(q="ШТРАФУЕТ"), {third})
        self.assertEqual(ids(q="такого запроса нет"), set())
        self.assertEqual(ids(lecture=1), {first, third})
        self.assertEqual(ids(lecture=2), {second})
        self.assertEqual(ids(lecture=1, q="градиент"), set())
        ai_archive.rename_chat(first, "Лекция про кошек и собак")
        self.assertEqual(ids(q="КОШЕК"), {first})
        ai_archive.set_favorite(second, second_turn, True)
        self.assertTrue(ai_archive.get_chat(second)["turns"][0]["favorite"])
        self.assertEqual(ids(favorite=True), {second})
        self.assertEqual(ids(favorite=False), {first, second, third})
        self.assertEqual(ids(q="переобучение", favorite=True), set())
        self.assertEqual(ids(lecture=2, favorite=True, q="градиент"), {second})
        summaries = {item["id"]: item for item in ai_archive.list_chats()}
        self.assertEqual(summaries[first]["title"], "Лекция про кошек и собак")
        self.assertEqual(summaries[second]["lecture"], 2)
        self.assertTrue(all(item["title"] for item in summaries.values()))

    def test_rename_and_favorite_persist_after_reopen(self):
        epoch = self.enable()
        chat_id = uid()
        first_turn, second_turn = uid(), uid()
        self.assertTrue(self.append(chat_id, first_turn, epoch, question="Первый вопрос",
                                    answer="Первый ответ"))
        self.assertTrue(self.append(chat_id, second_turn, epoch, question="Второй вопрос",
                                    answer="Второй ответ"))
        ai_archive.rename_chat(chat_id, "Моё название диалога")
        ai_archive.set_favorite(chat_id, first_turn, True)
        detail = ai_archive.get_chat(chat_id)
        self.assertEqual(detail["title"], "Моё название диалога")
        self.assertEqual(detail["favorite_count"], 1)
        self.assertEqual({turn["answer"]: turn["favorite"] for turn in detail["turns"]},
                         {"Первый ответ": True, "Второй ответ": False})

        ai_archive.set_favorite(chat_id, first_turn, False)
        ai_archive.set_favorite(chat_id, second_turn, True)
        self.assertTrue(self.append(chat_id, uid(), epoch, question="Третий вопрос",
                                    answer="Третий ответ"))
        detail = ai_archive.get_chat(chat_id)
        self.assertEqual(detail["title"], "Моё название диалога")
        self.assertEqual(detail["turn_count"], 3)
        self.assertEqual(detail["favorite_count"], 1)
        self.assertEqual({turn["answer"]: turn["favorite"] for turn in detail["turns"]},
                         {"Первый ответ": False, "Второй ответ": True, "Третий ответ": False})

        with closing(sqlite3.connect(self.db_path)) as con:
            titles = [" ".join(str(value) for value in row)
                      for row in con.execute("SELECT * FROM ai_archive_chats").fetchall()]
        self.assertTrue(any("Моё название диалога" in row for row in titles))
        reopened = ai_archive.get_chat(chat_id)
        self.assertEqual(reopened["title"], "Моё название диалога")
        self.assertEqual(reopened["favorite_count"], 1)
        self.assertEqual([turn["id"] for turn in reopened["turns"]],
                         [turn["id"] for turn in detail["turns"]])
        listed = ai_archive.list_chats(favorite=True)
        self.assertEqual([item["id"] for item in listed], [chat_id])
        self.assertEqual(listed[0]["title"], "Моё название диалога")
        ai_archive.set_favorite(chat_id, second_turn, False)
        self.assertEqual(ai_archive.get_chat(chat_id)["favorite_count"], 0)
        self.assertEqual(ai_archive.list_chats(favorite=True), [])

    def test_duplicate_and_concurrent_append(self):
        epoch = self.enable()
        chat_id, turn_id = uid(), uid()

        def run_batch(calls):
            barrier = threading.Barrier(len(calls))

            def worker(kwargs):
                barrier.wait(timeout=10)
                return self.append(**kwargs)

            with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                futures = [pool.submit(worker, call) for call in calls]
                return [future.result(timeout=20) for future in futures]

        same = dict(chat_id=chat_id, turn_id=turn_id, epoch=epoch,
                    question="Одновременная пара", answer="Один ответ")
        results = run_batch([same, dict(same)])
        self.assertEqual(results, [True, True])
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)
        self.assertEqual(self.counts(), (1, 1))

        other_chat = uid()
        different = run_batch([
            dict(chat_id=other_chat, turn_id=uid(), epoch=epoch,
                 question="Первая пара", answer="Ответ A"),
            dict(chat_id=other_chat, turn_id=uid(), epoch=epoch,
                 question="Вторая пара", answer="Ответ B"),
        ])
        self.assertEqual(different, [True, True])
        detail = ai_archive.get_chat(other_chat)
        self.assertEqual(detail["turn_count"], 2)
        self.assertEqual({turn["question"] for turn in detail["turns"]},
                         {"Первая пара", "Вторая пара"})
        self.assertEqual(self.counts(), (2, 3))

    def test_delete_clear_cascade_late_retries_and_neighbors(self):
        epoch = self.enable()
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
            con.execute("INSERT INTO library VALUES (?, ?, ?)",
                        ("model", "m1", '{"id":"m1","name":"Сохранённая модель"}'))
            bookmarks.init(con)
            bookmarks.set_bookmark(con, 0, 3, True)
            progress.init(con)
            progress.record(con, "ex-1", "42", True)
        neighbors = self.neighbor_snapshot()

        first_chat, second_chat = uid(), uid()
        first_turn, second_turn = uid(), uid()
        self.assertTrue(self.append(first_chat, first_turn, epoch, question="Первый диалог"))
        self.assertTrue(self.append(first_chat, uid(), epoch, question="Второй ход"))
        self.assertTrue(self.append(second_chat, second_turn, epoch, lecture=2,
                                    question="Второй диалог"))
        self.assert_no_orphans()

        ai_archive.delete_chat(first_chat)
        with self.assertRaises(KeyError):
            ai_archive.get_chat(first_chat)
        self.assertEqual({item["id"] for item in ai_archive.list_chats()}, {second_chat})
        self.assertEqual(self.counts(), (1, 1))
        self.assertFalse(self.append(first_chat, first_turn, epoch, question="Поздний повтор"))
        self.assertFalse(self.append(first_chat, uid(), epoch, question="Поздний новый ход"))
        with self.assertRaises(KeyError):
            ai_archive.get_chat(first_chat)
        self.assertEqual({item["id"] for item in ai_archive.list_chats()}, {second_chat})
        self.assert_no_orphans()

        ai_archive.clear_chats()
        self.assertEqual(ai_archive.list_chats(), [])
        self.assertEqual(self.counts(), (0, 0))
        self.assertIs(ai_archive.state()["enabled"], True)
        self.assertFalse(self.append(second_chat, second_turn, epoch, question="Поздний после очистки"))
        self.assertFalse(self.append(second_chat, uid(), epoch, question="Ещё один поздний"))
        self.assertEqual(ai_archive.list_chats(), [])
        self.assertEqual(self.counts(), (0, 0))
        self.assert_no_orphans()

        fresh_chat = uid()
        self.assertTrue(self.append(fresh_chat, uid(), ai_archive.state()["epoch"],
                                    question="Диалог после очистки"))
        self.assertEqual({item["id"] for item in ai_archive.list_chats()}, {fresh_chat})
        self.assert_no_orphans()
        self.assertEqual(self.neighbor_snapshot(), neighbors)

    def test_rollback_failed_pair_insert(self):
        epoch = self.enable()
        trigger = """CREATE TRIGGER fail_archive_turn BEFORE INSERT ON ai_archive_turns
                     BEGIN SELECT RAISE(ABORT, 'archive insert failure'); END"""
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute(trigger)
        chat_id, turn_id = uid(), uid()
        with self.assertRaises(sqlite3.IntegrityError):
            self.append(chat_id, turn_id, epoch, question="Сбой пары")
        self.assertEqual(ai_archive.list_chats(), [])
        self.assertEqual(self.counts(), (0, 0))
        with self.assertRaises(KeyError):
            ai_archive.get_chat(chat_id)
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute("DROP TRIGGER fail_archive_turn")

        self.assertTrue(self.append(chat_id, turn_id, epoch, question="Первая пара",
                                    answer="Первый ответ"))
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute(trigger)
        with self.assertRaises(sqlite3.IntegrityError):
            self.append(chat_id, uid(), epoch, question="Вторая пара",
                        answer="Второй ответ")
        detail = ai_archive.get_chat(chat_id)
        self.assertEqual(detail["turn_count"], 1)
        self.assertEqual(detail["turns"][0]["question"], "Первая пара")
        self.assertEqual(self.counts(), (1, 1))
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute("DROP TRIGGER fail_archive_turn")

        self.assertTrue(self.append(chat_id, uid(), epoch, question="Вторая пара",
                                    answer="Второй ответ"))
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 2)
        self.assertEqual(self.counts(), (1, 2))


class MigrationTests(ArchiveCase):
    migrate_in_setup = False

    def test_migration_refuses_active_transaction_for_caller_rollback(self):
        with closing(sqlite3.connect(self.db_path)) as con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
            con.commit()
            con.execute("INSERT INTO library VALUES ('model', 'm1', '{}')")
            self.assertTrue(con.in_transaction)
            with self.assertRaises(sqlite3.OperationalError):
                ai_archive.migrate(con)
            self.assertTrue(con.in_transaction)
            con.rollback()
            self.assertEqual(con.execute("SELECT COUNT(*) FROM library").fetchone()[0], 0)
            self.assertEqual(self.archive_tables(con), set())

    def test_migration_rollback_mid_ddl_and_neighbors_intact(self):
        with closing(sqlite3.connect(self.db_path)) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
            con.execute("INSERT INTO library VALUES (?, ?, ?)",
                        ("model", "m1", '{"id":"m1","name":"Сохранённая модель"}'))
            bookmarks.init(con)
            bookmarks.set_bookmark(con, 0, 3, True)
            bookmarks.set_bookmark(con, 2, 1, True)
            progress.init(con)
            progress.record(con, "ex-1", "42", True)
            progress.record(con, "ex-2", "нет", False)
        before = self.neighbor_snapshot()

        with closing(sqlite3.connect(self.db_path)) as con:
            created = []

            def deny_second_archive_table(action, arg1, arg2, dbname, trigger):
                if action == sqlite3.SQLITE_CREATE_TABLE and arg1 in TABLES:
                    created.append(arg1)
                    if len(created) == 2:
                        return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            con.set_authorizer(deny_second_archive_table)
            with self.assertRaises(sqlite3.DatabaseError):
                ai_archive.migrate(con)
            con.set_authorizer(None)
            self.assertGreaterEqual(len(created), 1)
            self.assertFalse(con.in_transaction)
            self.assertEqual(self.archive_tables(con), set())
        self.assertEqual(self.neighbor_snapshot(), before)
        with closing(sqlite3.connect(self.db_path)) as con:
            self.assertEqual(self.archive_tables(con), set())

        with closing(sqlite3.connect(self.db_path)) as con:
            ai_archive.migrate(con)
            self.assertEqual(self.archive_tables(con), TABLES)
        self.assertEqual(self.neighbor_snapshot(), before)
        with closing(sqlite3.connect(self.db_path)) as con:
            ai_archive.migrate(con)
        self.assertEqual(self.neighbor_snapshot(), before)

        epoch = self.enable()
        chat_id = uid()
        self.assertTrue(self.append(chat_id, uid(), epoch, question="После миграции"))
        self.assertEqual(ai_archive.get_chat(chat_id)["turn_count"], 1)
        self.assertEqual(self.neighbor_snapshot(), before)


if __name__ == "__main__":
    unittest.main()
