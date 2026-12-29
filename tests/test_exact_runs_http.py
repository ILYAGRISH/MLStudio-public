import errno
import json
import tempfile
import unittest
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

if find_spec("fastapi") is None:
    HTTPException = TestClient = studio = None
else:
    from fastapi import HTTPException
    from fastapi.testclient import TestClient
    from backend import app as studio
    from backend import studio_tasks, tuning_links


def table_body(**changes):
    return dict(version=2, algorithm="table", dataset="a" * 32 + ".csv",
                task="classification", target="label", features=["x"],
                categorical=[], impute="median", category_impute="most_frequent",
                scale=True, interactions=False, top_k=0, estimator="tree",
                comparison=None, tuning=None, depth=4, test=20, seed=42) | changes


def classic_body(**changes):
    return dict(dataset="a" * 32 + ".csv", algorithm="tree", x="x", y="y",
                target="label", test=20, depth=3) | changes


class FakeWorker:
    def __init__(self, store):
        self.store = store
        self.pending = {}
        self.reports = {}
        self.calls = []

    def __call__(self, op, **kwargs):
        self.calls.append((op, dict(kwargs)))
        if op == "train":
            config = kwargs["config"]
            if kwargs.get("point") is not None:
                return dict(label="high", neighbors=[[1.0, 2.0]])
            if kwargs.get("exercise"):
                return dict(scores=dict(accuracy=0.9), code="old", used=10, preview=[])
            run_id = kwargs["run_id"]
            scores = dict(accuracy=0.8, f1=0.79, correct=8, total=10, train_accuracy=0.9)
            report = dict(run_id=run_id, scores=scores, code="# code", used=50,
                          excluded=0, train=40, dimension=1,
                          preview=[dict(row=1, actual="high", prediction="high")])
            if config.get("algorithm") == "table":
                report.update(data_hash="h" * 64, split_id="s" * 64)
                if config.get("comparison"):
                    report["comparison"] = dict(winner="forest", ranking=[
                        dict(estimator="forest", mean=0.8), dict(estimator="linear", mean=0.7)])
            else:
                report.update(kind="classification", matrix=[[5, 0], [0, 5]],
                              labels=["high", "low"], points=[], bounds=[[0, 0], [1, 1]],
                              grid="0", width=1, nodes=[], data_hash="c" * 64,
                              split_id="d" * 64)
            self.pending[run_id] = dict(config=config, report=report,
                                        data_hash=report["data_hash"],
                                        split_id=report["split_id"])
            return report
        if op == "get_run":
            entry = self.pending.get(kwargs.get("run_id"))
            if entry is None:
                raise HTTPException(422, "Временный результат не найден: срок хранения истёк или сервер перезапущен.")
            return dict(run_id=kwargs["run_id"], config=entry["config"], report=entry["report"])
        if op in {"save_run", "save_comparison"}:
            entry = self.pending.get(kwargs.get("run_id"))
            if entry is None:
                raise HTTPException(422, "Этот запуск больше не в памяти. Выполните обучение ещё раз.")
            if kwargs.get("config") != entry["config"]:
                raise HTTPException(422, "Конфигурация не совпадает с параметрами исходного запуска.")
            key = kwargs["save"]
            self.reports[key] = entry["report"]
            (self.store / (key + ".joblib")).write_text(
                json.dumps(dict(config=entry["config"], report=entry["report"])), encoding="utf8")
            result = dict(scores=entry["report"]["scores"])
            if entry["report"].get("comparison"):
                result["winner"] = entry["report"]["comparison"]["winner"]
            if kwargs.get("meta"):
                result["data_hash"] = entry["data_hash"]
                result["split_id"] = entry["split_id"]
            return result
        if op == "report":
            return self.reports[kwargs["model"]]
        if op == "query":
            return dict(label="high", neighbors=[[1.0, 2.0]], source="query")
        if op == "predict":
            (self.store / (kwargs["file"] + ".xlsx")).write_bytes(b"fake-xlsx")
            return None
        raise AssertionError(f"unexpected op {op}")


@unittest.skipIf(TestClient is None, "requires FastAPI (.venv)")
class ExactRunsHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name)
        patcher = patch.object(studio, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        with closing(studio.db()) as con, con:
            con.execute("CREATE TABLE IF NOT EXISTS library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        self.worker = FakeWorker(self.store)
        compute_patcher = patch.object(studio, "compute", self.worker)
        compute_patcher.start()
        self.addCleanup(compute_patcher.stop)
        state = studio.app.state
        marker = object()
        old_examples = getattr(state, "examples", marker)
        old_jobs = getattr(state, "jobs", marker)
        state.examples = []

        def restore():
            from starlette.datastructures import State
            if old_examples is marker:
                state._state.pop("examples", None)
            else:
                state.examples = old_examples
            if old_jobs is marker:
                state._state.pop("jobs", None)
            else:
                state.jobs = old_jobs
        self.addCleanup(restore)
        self.client = TestClient(studio.app)

    def test_train_run_contract_and_is_issued_before_training(self):
        body = classic_body()
        response = self.client.post("/api/train", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        run_id = report["run_id"]
        self.assertRegex(run_id, r"^[0-9a-f]{32}$")
        train_call = [kwargs for op, kwargs in self.worker.calls if op == "train"][-1]
        self.assertEqual(train_call["run_id"], run_id)
        run = self.client.get(f"/api/runs/{run_id}")
        self.assertEqual(run.status_code, 200, run.text)
        payload = run.json()
        self.assertEqual(payload["run_id"], run_id)
        self.assertEqual(payload["report"], report)
        self.assertEqual(payload["config"], studio.Config(**body).model_dump())
        missing = self.client.get("/api/runs/" + "0" * 32)
        self.assertEqual(missing.status_code, 404)
        self.assertIn("перезапущен", missing.json()["detail"])

    def test_exact_save_classic_table_and_comparison_metadata(self):
        tasks = {
            "1" * 32: dict(id="1" * 32, config=classic_body(), name="A"),
            "2" * 32: dict(id="2" * 32, config=classic_body(), name="B"),
            "3" * 32: dict(id="3" * 32, config=table_body(), name="C"),
        }

        def get_task(task_id):
            if task_id not in tasks:
                raise HTTPException(404, "Задача не найдена.")
            return tasks[task_id]

        with patch.object(studio_tasks, "get_task", side_effect=get_task):
            classic = studio.Config(**classic_body()).model_dump()
            report_classic = self.client.post("/api/train", json=classic).json()
            run_classic = report_classic["run_id"]
            saved_classic = self.client.post(
                f"/api/save?run_id={run_classic}&task_id={'1' * 32}", json=classic)
            self.assertEqual(saved_classic.status_code, 200, saved_classic.text)
            model_classic = saved_classic.json()
            self.assertEqual(model_classic["run_id"], run_classic)
            self.assertTrue(model_classic["has_report"])
            self.assertEqual(model_classic["task_id"], "1" * 32)
            self.assertEqual(model_classic["config"], classic)
            self.assertEqual(model_classic["scores"], report_classic["scores"])
            self.assertEqual(model_classic["data_hash"], "c" * 64)
            self.assertEqual(model_classic["split_id"], "d" * 64)
            self.assertEqual(self.client.get(f"/api/report/{model_classic['id']}").json(),
                             report_classic)

            # Idempotent repeat, and a conflicting task binding is refused.
            repeat = self.client.post(
                f"/api/save?run_id={run_classic}&task_id={'1' * 32}", json=classic)
            self.assertEqual(repeat.status_code, 200)
            self.assertEqual(repeat.json()["id"], model_classic["id"])
            conflict = self.client.post(
                f"/api/save?run_id={run_classic}&task_id={'2' * 32}", json=classic)
            self.assertEqual(conflict.status_code, 409)
            record = next(item for item in studio.records("model")
                          if item["id"] == model_classic["id"])
            self.assertEqual(record["task_id"], "1" * 32)
            # Wrong config and mismatched/missing task are rejected without new saves.
            wrong = self.client.post(f"/api/save?run_id={run_classic}&task_id={'1' * 32}",
                                     json={**classic, "depth": 9})
            self.assertEqual(wrong.status_code, 409)
            foreign = self.client.post(
                f"/api/save?run_id={run_classic}&task_id={'3' * 32}", json=classic)
            self.assertEqual(foreign.status_code, 409)
            unknown_task = self.client.post(
                f"/api/save?run_id={run_classic}&task_id={'9' * 32}", json=classic)
            self.assertEqual(unknown_task.status_code, 404)

            table = studio.TableConfig(**table_body()).model_dump()
            report_table = self.client.post("/api/train", json=table).json()
            run_table = report_table["run_id"]
            saved_table = self.client.post(
                f"/api/save?run_id={run_table}&task_id={'3' * 32}", json=table)
            self.assertEqual(saved_table.status_code, 200, saved_table.text)
            model_table = saved_table.json()
            self.assertEqual(model_table["run_id"], run_table)
            self.assertTrue(model_table["has_report"])
            self.assertEqual(model_table["task_id"], "3" * 32)
            self.assertEqual(model_table["data_hash"], "h" * 64)
            self.assertEqual(model_table["split_id"], "s" * 64)
            self.assertEqual(self.client.get(f"/api/report/{model_table['id']}").json(),
                             report_table)

            comp = studio.TableConfig(**table_body(
                comparison={"metric": "f1", "folds": 3})).model_dump()
            report_comp = self.client.post("/api/train", json=comp).json()
            run_comp = report_comp["run_id"]
            saved_comp = self.client.post(
                f"/api/save?run_id={run_comp}&task_id={'3' * 32}", json=comp)
            self.assertEqual(saved_comp.status_code, 200, saved_comp.text)
            model_comp = saved_comp.json()
            self.assertEqual(model_comp["config"], {**comp, "estimator": "forest"})
            self.assertEqual(model_comp["original_estimator"], "tree")
            self.assertTrue(model_comp["has_report"])
            self.assertEqual(model_comp["data_hash"], "h" * 64)
            self.assertEqual(self.client.get(f"/api/report/{model_comp['id']}").json(),
                             report_comp)
            again = self.client.post(
                f"/api/save?run_id={run_comp}&task_id={'3' * 32}", json=comp)
            self.assertEqual(again.json()["id"], model_comp["id"])
            self.assertEqual(sum(1 for op, _ in self.worker.calls
                                 if op in {"save_run", "save_comparison"}), 3)
            lost = self.client.post(f"/api/save?run_id={'0' * 32}&task_id={'1' * 32}",
                                    json=classic)
            self.assertEqual(lost.status_code, 422)
            self.assertEqual(self.client.post("/api/save", json=classic).status_code, 422)
            self.assertEqual(sum(1 for op, _ in self.worker.calls if op == "train"), 3)

    def test_report_old_records_and_tuning_links(self):
        old_classic = uuid4().hex
        studio.record("model", dict(id=old_classic, date="2025-01-01T00:00:00",
                                    config=classic_body(), scores=dict(accuracy=0.5)))
        self.assertEqual(self.client.get(f"/api/report/{old_classic}").status_code, 404)
        old_comparison = uuid4().hex
        comp_cfg = studio.TableConfig(**table_body(
            comparison={"metric": "f1", "folds": 3})).model_dump()
        old_report = dict(run_id="e" * 32, scores=dict(f1=0.4), preview=[])
        studio.record("model", dict(id=old_comparison, date="2025-01-01T00:00:00",
                                    config={**comp_cfg, "estimator": "tree"},
                                    scores=old_report["scores"]))
        (self.store / f"{old_comparison}.joblib").write_bytes(b"artifact")
        self.worker.reports[old_comparison] = old_report
        self.assertEqual(self.client.get(f"/api/report/{old_comparison}").json(), old_report)

        old_tuning = uuid4().hex
        tuning_cfg = studio.TableConfig(**table_body(
            tuning=dict(metric="f1", method="grid", trials=2, timeout=60, folds=3))).model_dump()
        tuning_report = dict(run_id="f" * 32, scores=dict(f1=0.6), preview=[],
                             tuning=dict(selected=1, data_hash="x" * 64))
        studio.record("model", dict(id=old_tuning, date="2025-01-01T00:00:00",
                                    config=tuning_cfg, scores=tuning_report["scores"]))
        (self.store / f"{old_tuning}.joblib").write_bytes(b"artifact")
        self.worker.reports[old_tuning] = tuning_report
        with patch.object(tuning_links, "remember") as remember:
            response = self.client.get(f"/api/report/{old_tuning}")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), tuning_report)
            remember.assert_called_once()
            self.assertIs(remember.call_args.args[0], studio)
            self.assertEqual(remember.call_args.args[1]["id"], old_tuning)
        with patch.object(tuning_links, "lookup", return_value={old_tuning: "f" * 32}) as lookup:
            payload = self.client.get("/api/studio").json()
            lookup.assert_called_once()
            saved = {item["id"]: item for item in payload["saved"]}
            self.assertEqual(saved[old_tuning]["job_id"], "f" * 32)

    def test_tuning_save_uses_job_task_and_validates_report(self):
        job_id = "7" * 32
        cfg = studio.TableConfig(**table_body(
            tuning=dict(metric="f1", method="grid", trials=2, timeout=60, folds=3))).model_dump()
        folder = self.store / "jobs" / job_id
        folder.mkdir(parents=True)
        report = dict(run_id=job_id, scores=dict(f1=0.7), preview=[],
                      data_hash="q" * 64, split_id="r" * 64,
                      tuning=dict(selected=1, data_hash="q" * 64, trials=[], seconds=1))
        (folder / "report.json").write_text(json.dumps(report), encoding="utf8")
        (folder / "model.joblib").write_bytes(b"job-model")
        state = dict(id=job_id, config=cfg, status="complete", selected=1,
                     data_hash="q" * 64, task_id="a" * 32)
        queue = SimpleNamespace(get=lambda key: state if key == job_id else (_ for _ in ()).throw(
            HTTPException(404, "Задание не найдено.")), folder=lambda ignored: folder)
        studio.app.state.jobs = queue
        response = self.client.post(f"/api/save?run_id={job_id}&task_id={'b' * 32}", json=cfg)
        self.assertEqual(response.status_code, 200, response.text)
        model = response.json()
        self.assertEqual(model["task_id"], "a" * 32)
        self.assertEqual(model["job_id"], job_id)
        self.assertEqual(model["run_id"], job_id)
        self.assertTrue(model["has_report"])
        self.assertEqual(model["data_hash"], "q" * 64)
        self.assertEqual(model["split_id"], "r" * 64)
        self.assertNotEqual(model["id"], job_id)
        repeat = self.client.post(f"/api/save?run_id={job_id}", json=cfg)
        self.assertEqual(repeat.status_code, 200)
        self.assertEqual(repeat.json()["id"], model["id"])
        self.assertEqual(len(studio.records("model")), 1)

        # Invalid report (foreign run id or mismatched data hash/selection) is 409 before copy.
        for change in (dict(run_id="9" * 32),
                       dict(tuning=dict(selected=1, data_hash="z" * 64)),
                       dict(tuning=dict(selected=0, data_hash="q" * 64))):
            bad_id = uuid4().hex
            bad_folder = self.store / "jobs" / bad_id
            bad_folder.mkdir(parents=True)
            bad_report = dict(report)
            bad_report["run_id"] = bad_id
            bad_report.update(change)
            (bad_folder / "report.json").write_text(json.dumps(bad_report), encoding="utf8")
            (bad_folder / "model.joblib").write_bytes(b"bad")
            bad_state = dict(state, id=bad_id)
            queue.get = lambda key, s=bad_state, b=bad_id: s if key == b else (_ for _ in ()).throw(
                HTTPException(404, "Задание не найдено."))
            queue.folder = lambda ignored, f=bad_folder: f
            before = set(path.name for path in self.store.glob("*.joblib"))
            failed = self.client.post(f"/api/save?run_id={bad_id}", json=cfg)
            self.assertEqual(failed.status_code, 409, failed.text)
            self.assertEqual(set(path.name for path in self.store.glob("*.joblib")), before)

    def test_studio_dataset_and_model_metadata(self):
        ds = "a" * 32 + ".csv"
        path = self.store / ds
        path.write_text("x,y,label\n1,2,high\n", encoding="utf8")
        studio.record("dataset", dict(id=ds, name="a.csv", columns=["x", "y", "label"],
                                      created_at="2026-12-27T10:00:00"))
        studio.app.state.examples = [dict(id="iris", name="Iris", columns=["x"])]
        model_id = uuid4().hex
        (self.store / f"{model_id}.joblib").write_bytes(b"artifact")
        studio.record("model", dict(id=model_id, date="2026-12-27T10:00:00",
                                    config=classic_body(), scores=dict(accuracy=0.5)))
        payload = self.client.get("/api/studio").json()
        datasets = {item["id"]: item for item in payload["datasets"]}
        self.assertTrue(datasets[ds]["available"])
        self.assertEqual(datasets[ds]["size_bytes"], path.stat().st_size)
        self.assertEqual(datasets[ds]["created_at"], "2026-12-27T10:00:00")
        builtin = datasets["iris"]
        self.assertNotIn("created_at", builtin)
        self.assertNotIn("size_bytes", builtin)
        self.assertTrue(builtin["available"])
        saved = {item["id"]: item for item in payload["saved"]}
        self.assertTrue(saved[model_id]["available"])
        path.unlink()
        (self.store / f"{model_id}.joblib").unlink()
        payload = self.client.get("/api/studio").json()
        datasets = {item["id"]: item for item in payload["datasets"]}
        saved = {item["id"]: item for item in payload["saved"]}
        self.assertFalse(datasets[ds]["available"])
        self.assertNotIn("size_bytes", datasets[ds])
        self.assertEqual(datasets[ds]["created_at"], "2026-12-27T10:00:00")
        self.assertFalse(saved[model_id]["available"])
        # Old upload without metadata and missing file invents neither date nor size.
        old_ds = "b" * 32 + ".csv"
        studio.record("dataset", dict(id=old_ds, name="old.csv", columns=["x"]))
        payload = self.client.get("/api/studio").json()
        old = {item["id"]: item for item in payload["datasets"]}[old_ds]
        self.assertFalse(old["available"])
        self.assertNotIn("created_at", old)
        self.assertNotIn("size_bytes", old)

    def test_jobs_task_id_validation_and_corrupt_status_startup(self):
        from backend.jobs import SearchQueue
        root = Path(self.temp.name) / "queue-root"
        jobs = root / "storage" / "jobs"
        good = "1" * 32
        (jobs / good).mkdir(parents=True)
        cfg = table_body(tuning=dict(metric="f1", method="grid", trials=2, timeout=60, folds=3))
        status = dict(id=good, config=cfg, status="complete", trials=[], total=2,
                      seconds=0, date="2026-12-27T10:00:00", task_id="t" * 32)
        (jobs / good / "status.json").write_text(json.dumps(status), encoding="utf8")
        (jobs / ("2" * 32)).mkdir()
        (jobs / ("2" * 32) / "status.json").write_text("{broken", encoding="utf8")
        (jobs / ("3" * 32)).mkdir()
        (jobs / ("3" * 32) / "status.json").write_text(json.dumps(dict(id="3" * 32)),
                                                      encoding="utf8")
        foreign_folder = "a" * 32
        (jobs / foreign_folder).mkdir()
        (jobs / foreign_folder / "status.json").write_text(json.dumps(dict(
            id="b" * 32, config=cfg, status="complete", trials=[], total=2,
            seconds=0, date="2026-12-27T10:00:00", task_id="t" * 32)), encoding="utf8")
        upper_folder = "C" * 32
        (jobs / upper_folder).mkdir()
        (jobs / upper_folder / "status.json").write_text(json.dumps(dict(
            id="c" * 32, config=cfg, status="complete", trials=[], total=2,
            seconds=0, date="2026-12-27T10:00:00")), encoding="utf8")
        queue = SearchQueue(root, "python")
        try:
            self.assertIn(good, queue.jobs)
            self.assertNotIn(foreign_folder, queue.jobs)
            self.assertNotIn("b" * 32, queue.jobs)
            self.assertEqual(len(queue.history()), 1)
            self.assertEqual(queue.history()[0]["task_id"], "t" * 32)
            self.assertEqual(queue.get(good)["task_id"], "t" * 32)
            original_run = queue.run
            queue.run = lambda job: None
            job = queue.submit(cfg, task_id="u" * 32)
            self.assertEqual(job["task_id"], "u" * 32)
            self.assertNotIn("task_id", job["config"])
            saved_status = json.loads((jobs / job["id"] / "status.json").read_text(encoding="utf8"))
            self.assertEqual(saved_status["task_id"], "u" * 32)
            self.assertEqual(saved_status["config"], cfg)
        finally:
            queue.run = original_run
            queue.close()

        with patch.object(studio_tasks, "get_task",
                          return_value=dict(id="4" * 32, config=table_body())) as get_task:
            calls = []
            queue2 = SimpleNamespace(submit=lambda config, task_id=None: calls.append(
                (config, task_id)) or dict(id="5" * 32, config=config, task_id=task_id))
            studio.app.state.jobs = queue2
            response = self.client.post(f"/api/jobs?task_id={'4' * 32}", json=cfg)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(calls[0][1], "4" * 32)
            self.assertNotIn("task_id", calls[0][0])
            get_task.assert_called_with("4" * 32)
            queue2.history = lambda: [
                dict(id="1", task_id="4" * 32), dict(id="2", task_id="5" * 32),
                dict(id="3", task_id=None)]
            filtered = self.client.get(f"/api/jobs?task_id={'4' * 32}")
            self.assertEqual(filtered.status_code, 200, filtered.text)
            self.assertEqual([item["id"] for item in filtered.json()], ["1"])
            with patch.object(studio_tasks, "get_task",
                              return_value=dict(id="6" * 32, config=table_body(
                                  dataset="z" * 32 + ".csv"))):
                mismatch = self.client.post(f"/api/jobs?task_id={'6' * 32}", json=cfg)
                self.assertEqual(mismatch.status_code, 409)
                self.assertEqual(len(calls), 1)
                missing = self.client.post(f"/api/jobs?task_id={'7' * 32}",
                                           json=cfg)
                self.assertEqual(missing.status_code, 409)

    def test_query_explicit_model_and_run_does_not_call_train(self):
        config = studio.Config(**classic_body()).model_dump()
        point = [1.0, 2.0]
        model_id = uuid4().hex
        run_id = "8" * 32
        before = len([1 for op, _ in self.worker.calls if op == "train"])
        by_model = self.client.post(f"/api/query?model_id={model_id}",
                                    json=dict(point=point, config=config))
        self.assertEqual(by_model.status_code, 200, by_model.text)
        self.assertEqual(by_model.json()["source"], "query")
        query_call = [kwargs for op, kwargs in self.worker.calls if op == "query"][-1]
        self.assertEqual(query_call["model"], model_id)
        by_run = self.client.post(f"/api/query?run_id={run_id}",
                                  json=dict(point=point, config=config))
        self.assertEqual(by_run.status_code, 200, by_run.text)
        query_call = [kwargs for op, kwargs in self.worker.calls if op == "query"][-1]
        self.assertEqual(query_call["run_id"], run_id)
        self.assertEqual(before, len([1 for op, _ in self.worker.calls if op == "train"]))
        # Legacy endpoint path still works for compatibility.
        legacy = self.client.post("/api/query", json=dict(point=point, config=config))
        self.assertEqual(legacy.status_code, 200, legacy.text)
        self.assertEqual(len([1 for op, _ in self.worker.calls if op == "train"]), before + 1)

    def test_runs_restores_only_matching_saved_report_after_memory_loss(self):
        body = classic_body()
        report = self.client.post("/api/train", json=body).json()
        run_id = report["run_id"]
        saved = self.client.post(f"/api/save?run_id={run_id}", json=body)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.worker.pending.clear()
        restored = self.client.get(f"/api/runs/{run_id}")
        self.assertEqual(restored.status_code, 200, restored.text)
        self.assertEqual(restored.json(), dict(
            run_id=run_id, config=studio.Config(**body).model_dump(), report=report))
        # A record with the right run_id but another report.run_id must not be substituted.
        wrong_run = "9" * 32
        wrong_id = uuid4().hex
        studio.record("model", dict(id=wrong_id, date="2026-12-27T10:00:00",
                                    config=studio.Config(**body).model_dump(),
                                    scores=report["scores"], run_id=wrong_run,
                                    has_report=True))
        (self.store / f"{wrong_id}.joblib").write_bytes(b"artifact")
        self.worker.reports[wrong_id] = dict(report, run_id="8" * 32)
        missing = self.client.get(f"/api/runs/{wrong_run}")
        self.assertEqual(missing.status_code, 404)

    def test_save_run_id_enospc_rolls_back_and_retry_does_not_retrain(self):
        old_id = uuid4().hex
        studio.record("model", dict(id=old_id, date="2025-01-01T00:00:00",
                                    config=classic_body(), scores=dict(accuracy=0.5)))
        bodies = [
            classic_body(),
            studio.TableConfig(**table_body()).model_dump(),
            studio.TableConfig(**table_body(comparison={"metric": "f1", "folds": 3})).model_dump(),
        ]
        for body in bodies:
            report = self.client.post("/api/train", json=body)
            self.assertEqual(report.status_code, 200, report.text)
            run_id = report.json()["run_id"]
            before_records = studio.records("model")
            before_files = {path.name for path in self.store.glob("*.joblib")}
            before_train = sum(1 for op, _ in self.worker.calls if op == "train")
            partial_path = []
            failed_once = [False]

            def flaky(op, **kwargs):
                if op in {"save_run", "save_comparison"} and not failed_once[0]:
                    failed_once[0] = True
                    target = self.store / (kwargs["save"] + ".joblib")
                    target.write_bytes(b"partial-encospc-artifact")
                    partial_path.append(target)
                    raise OSError(errno.ENOSPC, "No space left on device")
                return self.worker(op, **kwargs)

            with patch.object(studio, "compute", side_effect=flaky):
                failed = TestClient(studio.app, raise_server_exceptions=False).post(
                    f"/api/save?run_id={run_id}", json=body)
            self.assertNotEqual(failed.status_code, 200)
            self.assertEqual(studio.records("model"), before_records)
            self.assertFalse(studio.records("model")[-1]["id"] != old_id)
            self.assertTrue(partial_path and not partial_path[0].exists())
            self.assertEqual({path.name for path in self.store.glob("*.joblib")}, before_files)
            retried = self.client.post(f"/api/save?run_id={run_id}", json=body)
            self.assertEqual(retried.status_code, 200, retried.text)
            model = retried.json()
            self.assertEqual(model["run_id"], run_id)
            self.assertTrue(model["has_report"])
            self.assertIn(model["id"], {item["id"] for item in studio.records("model")})
            self.assertEqual(sum(1 for op, _ in self.worker.calls if op == "train"),
                             before_train)

    def test_exercise_reports_use_exercise_flag_without_run_id(self):
        calls = []

        def fake_compute(op, **kwargs):
            calls.append((op, kwargs))
            return dict(scores=dict(accuracy=1.0), code="old", used=10, preview=[])

        studio.exercise_reports.cache_clear()
        with patch.object(studio, "compute", side_effect=fake_compute):
            reports = studio.exercise_reports("errors")
        self.assertTrue(reports)
        self.assertTrue(all(op == "train" and kwargs.get("exercise") is True
                            and "run_id" not in kwargs for op, kwargs in calls))
        studio.exercise_reports.cache_clear()


if __name__ == "__main__":
    unittest.main()
