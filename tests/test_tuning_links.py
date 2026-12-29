import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from backend import app as studio
from backend import tuning_links

JOB1 = "1" * 32
JOB2 = "2" * 32
HASH = "a" * 64
SCORES = {"accuracy": 1.0, "f1": 1.0, "correct": 2, "total": 2}


def make_cfg(**changes):
    cfg = {
        "version": 2, "algorithm": "table", "dataset": "a" * 32 + ".csv",
        "task": "classification", "target": "label", "features": ["a", "b"],
        "categorical": [], "impute": "median", "category_impute": "most_frequent",
        "scale": True, "interactions": False, "top_k": 0, "estimator": "tree",
        "comparison": None,
        "tuning": {"metric": "f1", "method": "grid", "trials": 2, "timeout": 120, "folds": 3},
        "depth": 5, "test": 20, "seed": 42,
    }
    cfg.update(changes)
    return cfg


class TuningLinksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Path(self.temp.name) / "storage"
        self.store.mkdir()
        patcher = patch.object(studio, "STORE", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("CREATE TABLE library(kind TEXT, id TEXT PRIMARY KEY, body TEXT)")
        self.counter = 0

    def add_job(self, job_id=JOB1, config=None, status="complete", selected=1,
                data_hash=HASH, state_id=None):
        folder = self.store / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True)
        state = {
            "id": job_id if state_id is None else state_id,
            "config": config or make_cfg(),
            "status": status,
            "selected": selected,
            "data_hash": data_hash,
            "trials": [{"mean": 0.9}],
        }
        (folder / "status.json").write_text(json.dumps(state), encoding="utf8")

    def add_model(self, model_id=None, config=None, report=None, scores=None,
                  write_file=True, **overrides):
        self.counter += 1
        model_id = model_id or f"{self.counter:032x}"
        config = config or make_cfg()
        scores = dict(SCORES) if scores is None else scores
        report = report if report is not None else {
            "run_id": JOB1,
            "tuning": {"selected": 1, "data_hash": HASH, "trials": [{"mean": 0.9}]},
            "scores": dict(scores),
        }
        if write_file:
            (self.store / f"{model_id}.joblib").write_bytes(b"not-a-joblib-" + model_id.encode())
        item = {"id": model_id, "date": "2026-01-15T11:00:00", "config": config, "scores": scores}
        item.update(overrides)
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("INSERT OR REPLACE INTO library VALUES ('model', ?, ?)",
                        (model_id, json.dumps(item)))
        return item, report

    def tables(self):
        with closing(sqlite3.connect(self.store / "studio.db")) as con:
            return {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def cache_rows(self):
        with closing(sqlite3.connect(self.store / "studio.db")) as con:
            return con.execute("SELECT model_id, job_id, size, mtime_ns FROM tuning_links").fetchall()

    def test_two_old_copies_link_only_after_report_is_viewed(self):
        self.add_job()
        first, report1 = self.add_model()
        second, report2 = self.add_model()
        with closing(sqlite3.connect(self.store / "studio.db")) as con:
            library_before = con.execute(
                "SELECT kind, id, body FROM library ORDER BY id").fetchall()
        self.assertEqual(tuning_links.lookup(studio, [first, second]), {})
        self.assertNotIn("tuning_links", self.tables())

        self.assertEqual(tuning_links.remember(studio, first, report1), JOB1)
        self.assertEqual(tuning_links.lookup(studio, [first, second]),
                         {first["id"]: JOB1})
        self.assertEqual(tuning_links.remember(studio, second, report2), JOB1)
        self.assertEqual(tuning_links.lookup(studio, [first, second]),
                         {first["id"]: JOB1, second["id"]: JOB1})
        # Repeated reads do not rebuild or rewrite the compact index.
        rows = self.cache_rows()
        self.assertEqual(tuning_links.lookup(studio, [first, second]),
                         {first["id"]: JOB1, second["id"]: JOB1})
        self.assertEqual(self.cache_rows(), rows)
        # Only the separate index was added; library rows stay untouched.
        with closing(sqlite3.connect(self.store / "studio.db")) as con:
            library_after = con.execute(
                "SELECT kind, id, body FROM library ORDER BY id").fetchall()
        self.assertEqual(library_after, library_before)
        self.assertEqual(len(self.cache_rows()), 2)

    def test_remember_rejects_unverified_or_foreign_links(self):
        cfg = make_cfg()
        self.add_job(config=cfg)
        self.add_job(JOB2, config=make_cfg(depth=4))

        item, report = self.add_model(config=cfg)
        self.assertIsNone(tuning_links.remember(studio, dict(item, job_id=JOB1), report))
        comparison = make_cfg(comparison={"metric": "f1", "folds": 3})
        bad, bad_report = self.add_model(config=comparison)
        self.assertIsNone(tuning_links.remember(studio, bad, bad_report))
        self.add_job("3" * 32, config=cfg, status="ready")
        ready_report = dict(report, run_id="3" * 32)
        self.assertIsNone(tuning_links.remember(studio, item, ready_report))
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id="not-a-uuid")))
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id="A" * 32)))
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id="4" * 32)))
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id=JOB2)))
        self.assertIsNone(tuning_links.remember(
            studio, item, dict(report, tuning=dict(report["tuning"], data_hash="b" * 64))))
        self.assertIsNone(tuning_links.remember(
            studio, item, dict(report, tuning=dict(report["tuning"], selected=0))))
        self.assertIsNone(tuning_links.remember(
            studio, item, dict(report, scores={"accuracy": 0.5})))
        wrong = dict(item, config=make_cfg(depth=4))
        self.assertIsNone(tuning_links.remember(studio, wrong, report))
        self.assertIsNone(tuning_links.remember(
            studio, dict(item, config=make_cfg(tuning=None)), report))
        missing, missing_report = self.add_model(config=cfg, write_file=False)
        self.assertIsNone(tuning_links.remember(studio, missing, missing_report))
        self.assertNotIn("tuning_links", self.tables())
        self.assertEqual(tuning_links.lookup(studio, [item, bad, missing]), {})

        self.add_job("5" * 32, config=cfg, state_id="6" * 32)
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id="5" * 32)))
        self.add_job("7" * 32, config=cfg, data_hash="c" * 64)
        self.assertIsNone(tuning_links.remember(studio, item, dict(report, run_id="7" * 32)))

    def test_lookup_skips_tampered_stale_and_corrupt_entries(self):
        cfg = make_cfg()
        self.add_job(config=cfg)
        self.add_job(JOB2, config=make_cfg(depth=4))
        item, report = self.add_model(config=cfg)
        model_id = item["id"]
        self.assertEqual(tuning_links.remember(studio, item, report), JOB1)
        self.assertEqual(tuning_links.lookup(studio, [item]), {model_id: JOB1})
        # Explicitly linked models are left to the existing job_id path.
        self.assertEqual(tuning_links.lookup(studio, [dict(item, job_id=JOB1)]), {})
        self.assertEqual(tuning_links.lookup(studio, [dict(item, job_id="other")]), {})

        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("UPDATE tuning_links SET job_id=? WHERE model_id=?", (JOB2, model_id))
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("UPDATE tuning_links SET job_id=? WHERE model_id=?", (JOB1, model_id))
        self.assertEqual(tuning_links.lookup(studio, [item]), {model_id: JOB1})

        # Substituting the saved artifact changes its fingerprint.
        (self.store / f"{model_id}.joblib").write_bytes(b"another-model" * 20)
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        (self.store / f"{model_id}.joblib").unlink()
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        self.assertIsNone(tuning_links.remember(studio, item, report))

        # Corrupt job state and corrupt index rows are ignored.
        self.add_model(model_id)  # recreate artifact with new fingerprint
        self.assertEqual(tuning_links.remember(studio, item, report), JOB1)
        (self.store / "jobs" / JOB1 / "status.json").write_text("{broken", encoding="utf8")
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        self.add_job(config=cfg)
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("DELETE FROM tuning_links")
            con.execute("INSERT INTO tuning_links VALUES (?, ?, ?, ?)",
                        (model_id, "bad", 1, 2))
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        with closing(sqlite3.connect(self.store / "studio.db")) as con, con:
            con.execute("DROP TABLE tuning_links")
        self.assertEqual(tuning_links.lookup(studio, [item]), {})
        self.assertNotIn("tuning_links", self.tables())

    def test_write_prunes_stale_rows_and_cache_failures_are_nonfatal(self):
        cfg = make_cfg()
        self.add_job(config=cfg)
        first, report1 = self.add_model(config=cfg)
        second, report2 = self.add_model(config=cfg)
        self.assertEqual(tuning_links.remember(studio, first, report1), JOB1)
        (self.store / f"{first['id']}.joblib").unlink()
        self.assertEqual(tuning_links.remember(studio, second, report2), JOB1)
        self.assertEqual([row[0] for row in self.cache_rows()], [second["id"]])

        third, report3 = self.add_model(config=cfg)
        with patch.object(studio, "db", side_effect=RuntimeError("db locked")):
            self.assertEqual(tuning_links.remember(studio, third, report3), JOB1)
            self.assertEqual(tuning_links.lookup(studio, [second, third]), {})
        self.assertEqual(tuning_links.lookup(studio, [second, third]),
                         {second["id"]: JOB1})

        (self.store / "studio.db").write_bytes(b"not sqlite")
        self.assertEqual(tuning_links.lookup(studio, [second, third]), {})
        self.assertEqual(tuning_links.remember(studio, third, report3), JOB1)


if __name__ == "__main__":
    unittest.main()
