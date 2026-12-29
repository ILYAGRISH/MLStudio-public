import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from uuid import uuid4

if find_spec("fastapi") is None:  # .venv-ml has no FastAPI.
    FastAPI = TestClient = studio = tasks = progress = bookmarks = None
else:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import app as studio
    from backend import bookmarks, progress, studio_tasks as tasks

IRIS = dict(
    id="iris", name="Iris", rows=150,
    columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)",
             "petal width (cm)", "species"],
    numeric=["sepal length (cm)", "sepal width (cm)", "petal length (cm)",
             "petal width (cm)"],
    targets=["species"], target="species",
    axes=["sepal length (cm)", "sepal width (cm)"],
    counts=[35, 23, 43, 22, 3], missing=[0, 0, 0, 0, 0],
    preview=[[5.1, 3.5, 1.4, 0.2, "setosa"]],
)
CLIENTS_ID = "0123456789abcdef0123456789abcdef.csv"
CLIENTS = dict(
    id=CLIENTS_ID, name="clients.csv", rows=12,
    columns=["age", "income", "churn", "spend", "segment"],
    numeric=["age", "income", "spend"],
    targets=["churn", "segment"], target="churn",
    axes=["age", "income"], counts=[12, 12, 2, 12, 3],
    missing=[0, 0, 0, 0, 0], preview=[[42, 1000, "no", 250.5, "A"]],
)


def iris_config(**changes):
    base = dict(
        version=2, algorithm="table", dataset="iris", task="classification",
        target="species", features=["sepal length (cm)", "petal width (cm)"],
        categorical=[], impute="median", category_impute="most_frequent",
        scale=True, interactions=False, top_k=0, estimator="linear",
        depth=5, test=20, seed=42,
    )
    return base | changes


def clients_config(**changes):
    base = dict(
        version=2, algorithm="table", dataset=CLIENTS_ID, task="classification",
        target="churn", features=["age", "segment"], categorical=["segment"],
        impute="median", category_impute="most_frequent", scale=True,
        interactions=False, top_k=0, estimator="tree", depth=4, test=25, seed=7,
    )
    return base | changes


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class StudioTasksHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name)
        patcher = patch.object(studio, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

        with closing(studio.db()) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
            progress.init(con)
            bookmarks.init(con)
        self.addCleanup(self._drop_database)

        studio.record("dataset", CLIENTS)
        (self.store / CLIENTS_ID).write_text("age,income,churn\n", encoding="utf8")

        had_examples = hasattr(studio.app.state, "examples")
        old_examples = getattr(studio.app.state, "examples", None)
        studio.app.state.examples = [IRIS]

        def restore_examples():
            if had_examples:
                studio.app.state.examples = old_examples
            elif hasattr(studio.app.state, "examples"):
                delattr(studio.app.state, "examples")

        self.addCleanup(restore_examples)

        compute_patcher = patch.object(
            studio, "compute", side_effect=AssertionError("No training during task storage."))
        self.compute = compute_patcher.start()
        self.addCleanup(compute_patcher.stop)

        self.api = FastAPI()
        tasks.register(self.api)
        self.client = TestClient(self.api)
        self.failing_client = TestClient(self.api, raise_server_exceptions=False)

    def _drop_database(self):
        db_path = self.store / "studio.db"
        if db_path.exists():
            try:
                db_path.unlink()
            except PermissionError:
                pass

    def create(self, name="Отток", config=None, modes=None, client=None, **extra):
        payload = {"name": name, "config": config or iris_config()}
        if modes is not None:
            payload["modes"] = modes
        payload.update(extra)
        return (client or self.client).post("/api/tasks", json=payload)

    def put(self, task_id, revision, client=None, **fields):
        payload = {"revision": revision} | fields
        return (client or self.client).put(f"/api/tasks/{task_id}", json=payload)

    def test_draft_crud_modes_no_training_and_safe_delete(self):
        modes = {
            "comparison": {"metric": "f1", "folds": 3},
            "tuning": {"metric": "f1", "folds": 3, "method": "grid",
                       "trials": 5, "timeout": 60},
        }
        config = iris_config(estimator="tree", rows=[[1, 2, 3]],
                             preview=[["secret"]], artifact="weights.joblib")
        response = self.create(name="  Отток  ", config=config, modes=modes)
        self.assertEqual(response.status_code, 200, response.text)
        task = response.json()
        self.assertEqual(set(task), {"id", "name", "config", "modes", "revision",
                                     "created_at", "updated_at"})
        self.assertRegex(task["id"], r"^[0-9a-f]{32}$")
        self.assertEqual(task["name"], "Отток")
        self.assertEqual(task["revision"], 1)
        self.assertEqual(task["created_at"], task["updated_at"])
        self.assertIsNotNone(datetime.fromisoformat(task["created_at"]))
        self.assertEqual(task["config"], studio.TableConfig(**iris_config(
            estimator="tree")).model_dump())
        self.assertNotIn("rows", task["config"])
        self.assertNotIn("preview", task["config"])
        self.assertNotIn("artifact", task["config"])
        self.assertEqual(task["modes"], {
            "comparison": {"metric": "f1", "folds": 3},
            "tuning": {"metric": "f1", "folds": 3, "method": "grid",
                       "trials": 5, "timeout": 60},
        })
        with closing(studio.db()) as con:
            stored = con.execute("SELECT config, modes FROM studio_tasks WHERE id=?",
                                 (task["id"],)).fetchone()
        self.assertNotIn("rows", stored[0])
        self.assertNotIn("secret", stored[0])
        self.assertNotIn("artifact", stored[0])
        self.assertNotIn("rows", stored[1])

        self.assertEqual(self.client.get("/api/tasks").json(), [task])
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        self.assertEqual(tasks.get_task(task["id"]), task)
        self.assertEqual(self.compute.call_count, 0)

        changed = iris_config(estimator="tree", depth=8, seed=99)
        updated = self.put(task["id"], 1, name="Отток декабрь", config=changed,
                           modes={"comparison": {"metric": "accuracy", "folds": 5}})
        self.assertEqual(updated.status_code, 200, updated.text)
        task2 = updated.json()
        self.assertEqual(task2["revision"], 2)
        self.assertEqual(task2["id"], task["id"])
        self.assertEqual(task2["created_at"], task["created_at"])
        self.assertGreater(datetime.fromisoformat(task2["updated_at"]),
                           datetime.fromisoformat(task["updated_at"]))
        self.assertEqual(task2["config"]["depth"], 8)
        self.assertEqual(task2["config"]["seed"], 99)
        self.assertEqual(task2["modes"], {
            "comparison": {"metric": "accuracy", "folds": 5}})

        stale = self.put(task["id"], 1, name="Старая правка")
        self.assertEqual(stale.status_code, 409, stale.text)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task2)
        self.assertEqual(self.put("f" * 32, 1, name="Нет").status_code, 404)
        self.assertEqual(self.client.get("/api/tasks/" + "f" * 32).status_code, 404)
        self.assertEqual(self.client.put(
            f"/api/tasks/{task['id']}", json={"name": "Без ревизии"}).status_code, 422)
        self.assertEqual(self.create(name="   ").status_code, 422)

        # Another module can link a saved model and a job to this task.
        model_id = uuid4().hex
        job_id = uuid4().hex
        studio.record("model", {"id": model_id, "task_id": task["id"],
                                "config": task2["config"], "scores": {"f1": .8}})
        (self.store / f"{model_id}.joblib").write_text("model", encoding="utf8")
        (self.store / "jobs" / job_id).mkdir(parents=True)
        (self.store / "jobs" / job_id / "status.json").write_text(
            '{"id":"%s","task_id":"%s"}' % (job_id, task["id"]), encoding="utf8")

        self.assertEqual(self.client.delete(
            f"/api/tasks/{task['id']}?revision=1").status_code, 409)
        self.assertEqual(self.client.delete(f"/api/tasks/{task['id']}").status_code, 422)
        deleted = self.client.delete(f"/api/tasks/{task['id']}?revision=2")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(deleted.json(), task2)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").status_code, 404)
        with self.assertRaises(Exception) as missing:
            tasks.get_task(task["id"])
        self.assertEqual(getattr(missing.exception, "status_code", None), 404)
        self.assertEqual(self.client.get("/api/tasks").json(), [])

        # Deleting a task does not delete the linked model, job or dataset file.
        self.assertEqual(studio.records("model")[0]["task_id"], task["id"])
        self.assertTrue((self.store / f"{model_id}.joblib").is_file())
        self.assertTrue((self.store / "jobs" / job_id / "status.json").is_file())
        self.assertTrue((self.store / CLIENTS_ID).is_file())

        fresh = self.create(name="Новая", config=iris_config())
        self.assertEqual(fresh.status_code, 200, fresh.text)
        self.assertEqual(fresh.json()["revision"], 1)
        self.assertNotEqual(fresh.json()["id"], task["id"])
        self.assertEqual(self.compute.call_count, 0)

    def test_two_tasks_on_same_dataset_are_independent_and_survive_restart(self):
        a = self.create(name="Отток", config=clients_config(
            target="churn", task="classification",
            features=["age", "segment"], categorical=["segment"]))
        b = self.create(name="Сумма покупки", config=clients_config(
            target="spend", task="regression", features=["age", "income"],
            categorical=[], estimator="linear",
            test=20, seed=3) | {"comparison": None, "tuning": None},
            modes={"comparison": {"metric": "rmse", "folds": 4}})
        self.assertEqual(a.status_code, 200, a.text)
        self.assertEqual(b.status_code, 200, b.text)
        task_a, task_b = a.json(), b.json()
        self.assertNotEqual(task_a["id"], task_b["id"])
        self.assertEqual(task_a["config"]["dataset"], task_b["config"]["dataset"])
        self.assertEqual(task_a["config"]["target"], "churn")
        self.assertEqual(task_b["config"]["target"], "spend")
        self.assertEqual(task_b["config"]["task"], "regression")
        self.assertEqual(task_b["modes"]["comparison"]["metric"], "rmse")
        # A draft saves no model, job or copy of the table.
        self.assertEqual(studio.records("model"), [])
        self.assertEqual(list(self.store.glob("*.joblib")), [])
        self.assertFalse((self.store / "jobs").exists())
        self.assertEqual(len(list(self.store.glob("*" + ".csv"))), 1)

        changed_a = self.put(task_a["id"], 1, config=clients_config(
            target="churn", task="classification",
            features=["age", "income"], categorical=[], seed=11))
        self.assertEqual(changed_a.status_code, 200, changed_a.text)
        self.assertEqual(changed_a.json()["revision"], 2)
        self.assertEqual(self.client.get(f"/api/tasks/{task_b['id']}").json(), task_b)
        self.assertEqual(self.client.get(f"/api/tasks/{task_a['id']}").json(),
                         changed_a.json())

        # Reopen from a fresh connection/client: both tasks restore independently.
        with closing(studio.db()) as con:
            count = con.execute("SELECT COUNT(*) FROM studio_tasks").fetchone()[0]
        self.assertEqual(count, 2)
        restarted = TestClient(self.api)
        listed = restarted.get("/api/tasks").json()
        self.assertEqual({item["id"] for item in listed}, {task_a["id"], task_b["id"]})
        self.assertEqual(restarted.get(f"/api/tasks/{task_b['id']}").json(), task_b)
        self.assertEqual(restarted.get(f"/api/tasks/{task_a['id']}").json(),
                         changed_a.json())
        # Registering twice is idempotent and does not add duplicate routes.
        route_count = len(self.api.router.routes)
        tasks.register(self.api)
        self.assertEqual(len(self.api.router.routes), route_count)
        self.assertEqual(restarted.get("/api/tasks").status_code, 200)

        deleted = restarted.delete(f"/api/tasks/{task_a['id']}?revision=2")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(restarted.get(f"/api/tasks/{task_b['id']}").json(), task_b)
        self.assertEqual(len(restarted.get("/api/tasks").json()), 1)

    def test_validation_schema_types_modes_and_missing_data(self):
        invalid = [
            ({"config": iris_config(features=["missing"])}, 422),
            ({"config": iris_config(target="missing")}, 422),
            ({"config": iris_config(target="species",
                                    features=["species", "petal width (cm)"])}, 422),
            ({"config": iris_config(features=["petal width (cm)", "petal width (cm)"])}, 422),
            ({"config": iris_config(categorical=["petal width (cm)", "petal width (cm)"])}, 422),
            ({"config": iris_config(categorical=["species"])}, 422),
            ({"config": iris_config(version=1)}, 422),
            ({"config": iris_config(algorithm="tree")}, 422),
            ({"config": iris_config(test=5)}, 422),
            ({"config": clients_config(features=["age", "segment"], categorical=[])}, 422),
            ({"config": clients_config(task="regression", target="churn",
                                       features=["age"], categorical=[])}, 422),
            ({"config": iris_config() | {"comparison": {"metric": "mae", "folds": 3}}}, 422),
            ({"config": iris_config(), "modes": {"comparison": {
                "metric": "mae", "folds": 3}}}, 422),
            ({"config": iris_config(), "modes": {"comparison": {
                "metric": "f1", "folds": 1}}}, 422),
            ({"config": clients_config(task="regression", target="spend",
                                       features=["age"], categorical=[], estimator="linear"),
              "modes": {"comparison": {"metric": "f1", "folds": 3}}}, 422),
            ({"config": iris_config(
                estimator="baseline", tuning={"metric": "f1", "method": "grid"})}, 422),
            ({"config": iris_config(
                estimator="tree", comparison={"metric": "f1", "folds": 3},
                tuning={"metric": "f1", "method": "grid"})}, 422),
            ({"config": iris_config(), "modes": {"tuning": {
                "metric": "f1", "method": "other"}}}, 422),
            ({"name": "", "config": iris_config()}, 422),
        ]
        for changes, expected in invalid:
            with self.subTest(changes=changes):
                payload = {"name": "Проверка", "config": iris_config()} | changes
                response = self.client.post("/api/tasks", json=payload)
                self.assertEqual(response.status_code, expected, response.text)
        self.assertEqual(self.client.get("/api/tasks").json(), [])

        missing_id = "f" * 32 + ".csv"
        missing = self.create(config=iris_config(dataset=missing_id))
        self.assertEqual(missing.status_code, 404, missing.text)
        self.assertIn("не найден", missing.json()["detail"])
        # The draft with a valid baseline single model is still allowed.
        draft = self.create(name="Черновик", config=clients_config(
            task="regression", target="spend", features=["age"],
            categorical=[], estimator="baseline"))
        self.assertEqual(draft.status_code, 200, draft.text)
        # Inactive modes.tuning may stay saved with baseline or linear regression.
        inactive_baseline = self.create(name="Режим baseline", config=clients_config(
            task="regression", target="spend", features=["age"],
            categorical=[], estimator="baseline"), modes={
                "tuning": {"metric": "rmse", "method": "grid"}})
        self.assertEqual(inactive_baseline.status_code, 200, inactive_baseline.text)
        inactive_linear = self.create(name="Режим linear", config=clients_config(
            task="regression", target="spend", features=["age"],
            categorical=[], estimator="linear"), modes={
                "tuning": {"metric": "rmse", "method": "grid"}})
        self.assertEqual(inactive_linear.status_code, 200, inactive_linear.text)

        authored = self.create(name="Клиенты", config=clients_config())
        self.assertEqual(authored.status_code, 200, authored.text)
        task = authored.json()

        # Silent dataset version switch through PUT is forbidden.
        switched = self.put(task["id"], 1, config=iris_config())
        self.assertEqual(switched.status_code, 409, switched.text)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)

        # Dynamic optional metadata does not change the dataset version.
        dynamic = CLIENTS | {
            "name": "clients-renamed.csv", "available": False,
            "created_at": "2027-01-01T00:00:00", "size_bytes": 12345,
            "path": "/elsewhere/clients.csv", "upload_date": "2027-01-02",
            "uploaded_at": "2027-01-02T03:04:05",
        }
        with closing(studio.db()) as con, con:
            con.execute("UPDATE library SET body=? WHERE kind='dataset' AND id=?",
                        (json.dumps(dynamic), CLIENTS_ID))
        kept = self.put(task["id"], 1, name="Новое имя")
        self.assertEqual(kept.status_code, 200, kept.text)
        task = kept.json()
        self.assertEqual(task["revision"], 2)

        # Replacing stable schema/data under the same dataset ID is detected.
        changed = CLIENTS | {"rows": 13}
        with closing(studio.db()) as con, con:
            con.execute("UPDATE library SET body=? WHERE kind='dataset' AND id=?",
                        (json.dumps(changed), CLIENTS_ID))
        stale = self.put(task["id"], 2, name="Ещё имя")
        self.assertEqual(stale.status_code, 409, stale.text)
        unchanged = self.client.get(f"/api/tasks/{task['id']}").json()
        self.assertEqual(unchanged, task)
        self.assertEqual(unchanged["config"]["dataset"], CLIENTS_ID)

        # Missing data stays missing: reading keeps the stored reference and
        # creating a new task never substitutes Iris or another dataset.
        with closing(studio.db()) as con, con:
            con.execute("DELETE FROM library WHERE kind='dataset' AND id=?", (CLIENTS_ID,))
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        rejected = self.create(name="Без данных", config=clients_config())
        self.assertEqual(rejected.status_code, 404, rejected.text)
        self.assertEqual(self.put(task["id"], 2, name="Нельзя").status_code, 404)
        self.assertEqual(len(self.client.get("/api/tasks").json()), 4)

    def test_reads_do_not_migrate_old_db_and_upload_file_is_required(self):
        self.assertEqual(self.client.get("/api/tasks").json(), [])
        missing_id = "f" * 32
        self.assertEqual(self.client.get(f"/api/tasks/{missing_id}").status_code, 404)
        with self.assertRaises(Exception) as missing:
            tasks.get_task(missing_id)
        self.assertEqual(getattr(missing.exception, "status_code", None), 404)
        with closing(studio.db()) as con:
            tables = {row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertNotIn("studio_tasks", tables)

        created = self.create(name="Клиенты", config=clients_config())
        self.assertEqual(created.status_code, 200, created.text)
        task = created.json()
        with closing(studio.db()) as con:
            tables = {row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("studio_tasks", tables)

        (self.store / CLIENTS_ID).unlink()
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        no_file = self.create(name="Без файла", config=clients_config())
        self.assertEqual(no_file.status_code, 404, no_file.text)
        self.assertIn("Файл", no_file.json()["detail"])
        self.assertEqual(self.put(task["id"], 1, name="Нельзя").status_code, 404)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        self.assertEqual(self.create(config=iris_config()).status_code, 200)

    def test_transactional_rollback_neighbors_files_and_lazy_migration(self):
        model_id, job_id = uuid4().hex, uuid4().hex
        studio.record("model", {"id": model_id, "config": {"dataset": "iris"},
                                "scores": {"accuracy": .9}})
        (self.store / f"{model_id}.joblib").write_text("saved-model", encoding="utf8")
        (self.store / "jobs" / job_id).mkdir(parents=True)
        (self.store / "jobs" / job_id / "status.json").write_text(
            '{"id":"%s","status":"ready"}' % job_id, encoding="utf8")
        with closing(studio.db()) as con, con:
            progress.record(con, "exercise-1", "3", True)
            bookmarks.set_bookmark(con, 0, 1, True)

        def snapshot():
            with closing(studio.db()) as con:
                library = con.execute(
                    "SELECT kind, id, body FROM library ORDER BY kind, id").fetchall()
                prog = con.execute(
                    "SELECT exercise_id, attempts, solved, answer, updated "
                    "FROM exercise_progress ORDER BY exercise_id").fetchall()
                marks = con.execute(
                    "SELECT lecture, chapter FROM course_bookmarks ORDER BY lecture, chapter").fetchall()
                tables = {row[0] for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
            files = {path.relative_to(self.store).as_posix(): path.read_bytes()
                     for path in self.store.rglob("*")
                     if path.is_file() and not path.name.startswith("studio.db")}
            return library, prog, marks, tables, files

        baseline = snapshot()
        self.assertNotIn("studio_tasks", baseline[3])

        # A failure after CREATE TABLE rolls the migration and insert back.
        original_insert = tasks._insert_task

        def failing_insert(con, record):
            original_insert(con, record)
            raise RuntimeError("simulated write failure")

        with patch.object(tasks, "_insert_task", side_effect=failing_insert):
            failed = self.failing_client.post("/api/tasks", json={
                "name": "Сбой", "config": iris_config()})
        self.assertEqual(failed.status_code, 500)
        after_failure = snapshot()
        self.assertNotIn("studio_tasks", after_failure[3])
        self.assertEqual(after_failure[:3], baseline[:3])
        self.assertEqual(after_failure[4], baseline[4])

        # Lazy table initialization is idempotent and leaves neighbors intact.
        self.assertEqual(self.client.get("/api/tasks").json(), [])
        created = self.create(name="Исходная")
        self.assertEqual(created.status_code, 200, created.text)
        task = created.json()
        self.assertEqual(snapshot()[:3], baseline[:3])

        linked_id = uuid4().hex
        studio.record("model", {"id": linked_id, "task_id": task["id"],
                                "config": task["config"], "scores": {}})
        (self.store / f"{linked_id}.joblib").write_text("linked", encoding="utf8")
        baseline = snapshot()

        original_update = tasks._update_task

        def failing_update(con, task_id, old_revision, record):
            original_update(con, task_id, old_revision, record)
            raise RuntimeError("simulated update failure")

        with patch.object(tasks, "_update_task", side_effect=failing_update):
            failed = self.failing_client.put(f"/api/tasks/{task['id']}", json={
                "revision": 1, "name": "Не сохранится", "config": iris_config(depth=9)})
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        self.assertEqual(snapshot(), baseline)

        original_delete = tasks._delete_task

        def failing_delete(con, task_id, revision):
            original_delete(con, task_id, revision)
            raise RuntimeError("simulated delete failure")

        with patch.object(tasks, "_delete_task", side_effect=failing_delete):
            failed = self.failing_client.delete(
                f"/api/tasks/{task['id']}?revision=1")
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").json(), task)
        self.assertEqual(snapshot(), baseline)

        deleted = self.client.delete(f"/api/tasks/{task['id']}?revision=1")
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(snapshot(), baseline)
        self.assertEqual(self.client.get(f"/api/tasks/{task['id']}").status_code, 404)

        # Restart: the task persists in the same SQLite table.
        persisted = self.create(name="После перезапуска", config=iris_config(seed=5))
        self.assertEqual(persisted.status_code, 200, persisted.text)
        restarted = TestClient(self.api)
        self.assertEqual(restarted.get(f"/api/tasks/{persisted.json()['id']}").json(),
                         persisted.json())

        with closing(studio.db()) as con, con:
            tasks._ensure_schema(con)
            tables = [row[0] for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='studio_tasks'")]
        self.assertEqual(tables, ["studio_tasks"])

    def test_concurrent_updates_have_one_winner_and_conflict(self):
        created = self.create(name="Версия 1")
        self.assertEqual(created.status_code, 200, created.text)
        task = created.json()
        barrier = Barrier(2)

        def update(payload):
            barrier.wait()
            client = TestClient(self.api)
            return client.put(f"/api/tasks/{task['id']}", json=payload)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(update, [
                {"revision": 1, "name": "Правка A"},
                {"revision": 1, "name": "Правка B"},
            ]))
        statuses = sorted(response.status_code for response in responses)
        self.assertEqual(statuses, [200, 409])
        winner = next(response.json() for response in responses
                      if response.status_code == 200)
        current = self.client.get(f"/api/tasks/{task['id']}").json()
        self.assertEqual(current, winner)
        self.assertEqual(current["revision"], 2)
        self.assertIn(current["name"], {"Правка A", "Правка B"})
        self.assertEqual(self.compute.call_count, 0)


if __name__ == "__main__":
    unittest.main()
