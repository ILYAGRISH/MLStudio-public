import copy
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.ai_archive_export import PATH_MASK, SECRET_MASK, export_markdown  # noqa: E402
from backend.markdown_code import fenced_blocks  # noqa: E402

FENCE_OPEN = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")


def fence_state(source):
    """(все ли ограды закрыты, строки вне оград)."""
    fence = None
    outside = []
    for line in source.split("\n"):
        if fence is None:
            match = FENCE_OPEN.match(line)
            if match and not (match.group(2)[0] == "`" and "`" in match.group(3)):
                fence = match.group(2)
            else:
                outside.append(line)
        else:
            char, length = fence[0], len(fence)
            if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", line):
                fence = None
    return fence is None, outside


def make_key(prefix="sk-proj-"):
    return prefix + "A1b2C3d4" * 4


def make_turn(**overrides):
    data = {
        "id": "turn_SERVICE_ID_1",
        "user_id": "user_SERVICE_ID_1",
        "assistant_id": "assistant_SERVICE_ID_1",
        "question": "Что такое градиент?",
        "answer": "Градиент — вектор частных производных: $\\nabla f$.",
        "status": "done",
        "favorite": True,
        "created_at": "2026-12-27T10:01:00Z",
        "place": {"chapter": 1, "cell": 2, "line": 7},
        "context": [
            {
                "kind": "fragment",
                "title": "Фрагмент параграфа",
                "source": "L02 · глава 1",
                "content": "Текст фрагмента лекции.",
            }
        ],
    }
    data.update(overrides)
    return data


def make_detail(**overrides):
    data = {
        "id": "chat_SERVICE_ID_42",
        "title": "Разбор градиента",
        "lecture": 1,
        "profile_id": "profile_SERVICE_ID_7",
        "profile_name": "Локальный профиль",
        "identity": "f" * 64,
        "model": "qwen2.5:7b",
        "mode": "local",
        "created_at": "2026-12-27T10:00:00Z",
        "updated_at": "2026-12-27T10:05:00Z",
        "turn_count": 1,
        "favorite_count": 1,
        "turns": [make_turn()],
    }
    data.update(overrides)
    return data


class ExportMarkdownTests(unittest.TestCase):
    def test_structure_whitelist_and_russian_labels(self):
        detail = make_detail()
        detail["log"] = "DETAIL_LOG_SENTINEL"
        detail["api_key"] = "DETAIL_KEY_SENTINEL"
        detail["turns"][0]["raw"] = "TURN_RAW_SENTINEL"
        detail["turns"][0]["place"]["extra"] = "PLACE_EXTRA_SENTINEL"
        detail["turns"][0]["context"][0]["token"] = "CONTEXT_TOKEN_SENTINEL"
        detail["turns"][0]["context"][0]["path"] = "CONTEXT_PATH_SENTINEL"

        out = export_markdown(detail)

        self.assertIsInstance(out, str)
        self.assertTrue(out.startswith("# Диалог: Разбор градиента\n"))
        for expected in (
            "**Лекция:** L02",
            "**Профиль:** Локальный профиль",
            "**Модель:** qwen2.5:7b",
            "**Режим:** локальный",
            "**Создан:** 2026-12-27T10:00:00Z",
            "**Обновлён:** 2026-12-27T10:05:00Z",
            "**Пар вопрос — ответ:** 1 · **в избранном:** 1",
            "## 1. Вопрос",
            "### Ответ",
            "Что такое градиент?",
            "Градиент — вектор частных производных: $\\nabla f$.",
            "**Место:** L02, раздел 2, ячейка 2, строка 7",
            "**Избранное:** да",
            "**Дата:** 2026-12-27T10:01:00Z",
            "**1. Фрагмент** — Фрагмент параграфа · источник: L02 · глава 1",
            "Текст фрагмента лекции.",
        ):
            self.assertIn(expected, out)

        warning_at = out.index("**Внимание: личные данные.**")
        self.assertLess(warning_at, out.index("## 1. Вопрос"))
        self.assertIn("Проверьте", out)
        self.assertIn("собственные данные", out)
        self.assertIn("личную или конфиденциальную", out)

        for hidden in (
            "chat_SERVICE_ID_42",
            "profile_SERVICE_ID_7",
            "f" * 30,
            "turn_SERVICE_ID_1",
            "user_SERVICE_ID_1",
            "assistant_SERVICE_ID_1",
            "DETAIL_LOG_SENTINEL",
            "DETAIL_KEY_SENTINEL",
            "TURN_RAW_SENTINEL",
            "PLACE_EXTRA_SENTINEL",
            "CONTEXT_TOKEN_SENTINEL",
            "CONTEXT_PATH_SENTINEL",
        ):
            self.assertNotIn(hidden, out)

    def test_lecture_two_place_favorite_and_context_kinds(self):
        turns = [
            make_turn(
                question="Первый вопрос?",
                favorite=False,
                place=None,
                context=[],
            ),
            make_turn(
                question="Второй вопрос?",
                favorite=True,
                place={"chapter": 0, "cell": 5},
                context=[
                    {
                        "kind": "selection",
                        "title": "Выделенный абзац",
                        "source": "L03 · глава 1",
                        "content": "Абзац.",
                    },
                    {
                        "kind": "glossary",
                        "title": "Термин",
                        "source": "Справочник",
                        "content": "Определение термина.",
                    },
                ],
            ),
        ]
        out = export_markdown(make_detail(lecture=2, turns=turns, turn_count=2, favorite_count=1))

        self.assertIn("**Лекция:** L03", out)
        self.assertNotIn("L02", out)
        self.assertIn("**Пар вопрос — ответ:** 2 · **в избранном:** 1", out)
        self.assertIn("**Место:** не указано", out)
        self.assertIn("**Избранное:** нет", out)
        self.assertIn("**Место:** L03, раздел 1, ячейка 5", out)
        self.assertIn("**Избранное:** да", out)
        self.assertIn("**1. Выделение** — Выделенный абзац · источник: L03 · глава 1", out)
        self.assertIn("**2. Определение из справочника** — Термин · источник: Справочник", out)
        self.assertEqual(len(re.findall(r"(?m)^## ", out)), 2)

    def test_pure_deterministic_and_malformed_input(self):
        detail = make_detail()
        original = copy.deepcopy(detail)
        first = export_markdown(detail)
        second = export_markdown(detail)
        self.assertEqual(first, second)
        self.assertEqual(detail, original)

        empty = export_markdown({})
        self.assertIsInstance(empty, str)
        self.assertIn("**Внимание: личные данные.**", empty)
        self.assertIn("_Сохранённых реплик нет._", empty)
        self.assertIn("**Лекция:** не указана", empty)
        self.assertIsInstance(export_markdown(None), str)
        self.assertIsInstance(export_markdown({"turns": "не список"}), str)

    def test_math_markup_and_code_snapshots_preserved(self):
        key = make_key()
        answer = (
            "Формулы: $E = mc^2$ и \\(\\frac{a}{b}\\).\n\n"
            "$$\n\\sum_{i=1}^{n} x_i = \\frac{n(n+1)}{2}\n$$\n\n"
            "**Жирный** и *курсив*, список:\n- первый пункт\n\n"
            "````markdown\n```python\nprint(\"внутри\")\nC:\\Users\\UserDemo\\hidden.txt\n```\n````\n\n"
            f"Inline: `{key}` и `C:\\Users\\UserDemo\\x.txt`."
        )
        detail = make_detail(turns=[make_turn(answer=answer, context=[])])
        out = export_markdown(detail)

        self.assertIn("$E = mc^2$", out)
        self.assertIn("\\(\\frac{a}{b}\\)", out)
        self.assertIn("$$\n\\sum_{i=1}^{n} x_i = \\frac{n(n+1)}{2}\n$$", out)
        self.assertIn("**Жирный** и *курсив*", out)
        self.assertIn("- первый пункт", out)
        self.assertIn(
            "````markdown\n```python\nprint(\"внутри\")\nC:\\Users\\UserDemo\\hidden.txt\n```\n````",
            out,
        )
        self.assertIn(f"`{key}`", out)
        self.assertIn("`C:\\Users\\UserDemo\\x.txt`", out)

        balanced, outside = fence_state(out)
        self.assertTrue(balanced)
        outside_text = "\n".join(outside)
        self.assertIn("### Ответ", outside_text)
        self.assertIn("**Место:** L02, раздел 2, ячейка 2, строка 7", outside_text)
        self.assertIn("**Избранное:** да", outside_text)

    def test_prose_secrets_and_service_paths_masked(self):
        sk_key = make_key()
        google_key = "AIza" + "B" * 30
        github_key = "ghp_" + "C" * 24
        bearer = "T" * 24
        assigned = "K" * 20
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijklmnopqrstuv"
        win_path = r"C:\Users\UserDemo\AppData\Local\Temp\secret.txt"
        app_path = r"C:\DemoProject\MLStudio\backend\app.py"
        posix_path = "/home/userdemo/MLStudio/storage/studio.db"
        file_url = "file:///C:/Users/UserDemo/secret.txt"

        question = (
            f"Ключи: {sk_key}, {google_key}, {github_key}, Bearer {bearer}, "
            f"api_key={assigned}, JWT {jwt}.\n"
            f"Пути: {win_path}; {app_path}; {posix_path}; {file_url}.\n"
            "Не трогать: backend/app.py, https://example.com/home/guide, f(x)=a/b, 1/2. "
            "Токен доступа не нужен, пароль не указан."
        )
        vault_key = make_key("sk-ant-")
        attachment_key = make_key("sk-or-v1-")
        context_path = r"C:\DemoProject\MLStudio\notes\keep.md"
        code_snapshot = (
            "```python\n"
            f"KEY = '{vault_key}'\n"
            "PATH = r'C:\\Users\\UserDemo\\data.csv'\n"
            "```"
        )
        formula = "$$\\frac{a}{b} = C:\\Users\\UserDemo\\x$$"
        answer = (
            f"Ключ {google_key} и путь {app_path}.\n\n"
            f"{code_snapshot}\n\n"
            f"{formula}\n\n"
            "Inline: `C:\\Users\\UserDemo\\inline.txt`."
        )
        context_content = f"Снимок: {context_path} и {attachment_key}"
        detail = make_detail(
            title=r"Отчёт C:\Users\UserDemo\AppData\report.txt",
            profile_name=f"Профиль {github_key}",
            turns=[
                make_turn(
                    question=question,
                    answer=answer,
                    context=[
                        {
                            "kind": "fragment",
                            "title": r"Файл C:\Users\UserDemo\secret.py",
                            "source": "/home/userdemo/MLStudio/note.md",
                            "content": context_content,
                        }
                    ],
                )
            ],
        )
        out = export_markdown(detail)

        for secret in (sk_key, google_key, github_key, bearer, assigned, jwt):
            self.assertNotIn(secret, out)
        for path in (
            win_path,
            app_path,
            posix_path,
            file_url,
            r"C:\Users\UserDemo\AppData\report.txt",
            r"C:\Users\UserDemo\secret.py",
            "/home/userdemo/MLStudio/note.md",
        ):
            self.assertNotIn(path, out)
        self.assertNotIn("Ключи: sk-", out)
        self.assertGreaterEqual(out.count(SECRET_MASK), 8)
        self.assertGreaterEqual(out.count(PATH_MASK), 8)
        self.assertIn(f"Ключ {SECRET_MASK}", out)
        self.assertIn(f"и путь {PATH_MASK}", out)
        self.assertIn(f"Bearer {SECRET_MASK}", out)
        self.assertIn(f"api_key={SECRET_MASK}", out)

        for untouched in (
            "backend/app.py",
            "https://example.com/home/guide",
            "f(x)=a/b",
            "1/2",
            "Токен доступа не нужен, пароль не указан.",
        ):
            self.assertIn(untouched, out)

        # Точные снимки кода, формул и вложений не переписываются.
        self.assertIn(code_snapshot, out)
        self.assertIn(formula, out)
        self.assertIn("`C:\\Users\\UserDemo\\inline.txt`", out)
        self.assertIn(context_content, out)
        balanced, outside = fence_state(out)
        self.assertTrue(balanced)
        self.assertIn("**Избранное:** да", "\n".join(outside))

    def test_unclosed_answer_and_question_fences_are_closed(self):
        cases = [
            (
                "```python\nprint('x')\n",
                "```python\nprint('x')\n```",
            ),
            (
                "````md\n```python\nprint('inner')\n",
                "````md\n```python\nprint('inner')\n````",
            ),
            (
                "~~~text\nбез конца",
                "~~~text\nбез конца\n~~~",
            ),
        ]
        for answer, closed in cases:
            with self.subTest(answer=answer):
                out = export_markdown(make_detail(turns=[make_turn(answer=answer, context=[])]))
                self.assertIn(f"{closed}\n\n**Место:**", out)
                self.assertTrue(out.index(closed) < out.index("**Место:**"))
                balanced, outside = fence_state(out)
                self.assertTrue(balanced)
                outside_text = "\n".join(outside)
                self.assertIn("### Ответ", outside_text)
                self.assertIn("**Избранное:** да", outside_text)

        out = export_markdown(
            make_detail(turns=[make_turn(question="~~~\nвопрос без закрытия", context=[])])
        )
        self.assertIn("~~~\nвопрос без закрытия\n~~~\n\n### Ответ", out)
        balanced, outside = fence_state(out)
        self.assertTrue(balanced)
        self.assertIn("### Ответ", "\n".join(outside))

    def test_attachments_are_exact_snapshots_with_dynamic_fences(self):
        key = make_key()
        contents = [
            "```python\nprint('a')\n```",
            "````\n```\nнезакрытая ограда внутри\n````",
            f"$\\frac{{a}}{{b}}$ и `код`; C:\\Users\\UserDemo\\keep.txt; {key}",
        ]
        context = [
            {"kind": "selection", "title": "Выделение", "source": "L02", "content": contents[0]},
            {"kind": "fragment", "title": "Фрагмент", "source": "L02", "content": contents[1]},
            {"kind": "glossary", "title": "Термин", "source": "", "content": contents[2]},
        ]
        out = export_markdown(
            make_detail(
                turns=[
                    make_turn(
                        question="Кратко?",
                        answer="Готово.",
                        context=context,
                    )
                ]
            )
        )

        blocks = fenced_blocks(out)
        self.assertEqual([block.code for block in blocks], contents)
        for content in contents:
            self.assertIn(content, out)
        self.assertIn("**1. Выделение** — Выделение · источник: L02", out)
        self.assertIn("**2. Фрагмент** — Фрагмент · источник: L02", out)
        self.assertIn("**3. Определение из справочника** — Термин", out)
        balanced, outside = fence_state(out)
        self.assertTrue(balanced)
        self.assertIn("**Место:** L02, раздел 2, ячейка 2, строка 7", "\n".join(outside))


if __name__ == "__main__":
    unittest.main()
