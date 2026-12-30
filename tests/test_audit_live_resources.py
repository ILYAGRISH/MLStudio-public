from __future__ import annotations

import io
import json
import socket
import ssl
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib import error

from tools import audit_live_resources as audit

ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, status=200, body=b"", headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.read_sizes = []
        self.closed = False

    def getcode(self):
        return self.status

    def read(self, amount=-1):
        self.read_sizes.append(amount)
        if amount < 0:
            return self.body
        return self.body[:amount]

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class FakeOpener:
    def __init__(self, handler):
        self.handler = handler
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        result = self.handler(req, timeout)
        if isinstance(result, BaseException):
            raise result
        return result


def http_error(url, code, reason="HTTP error"):
    return error.HTTPError(url, code, reason, None, None)


class OfflineInventoryTests(unittest.TestCase):
    def test_offline_covers_all_fifteen_lectures_without_network(self):
        with patch.object(audit, "probe_url", side_effect=AssertionError("unexpected network")):
            with patch.object(audit, "run_online", side_effect=AssertionError("unexpected online")):
                report = audit.audit(root=ROOT)
        self.assertEqual([row["lecture"] for row in report["lectures"]], list(audit.LECTURES))
        self.assertEqual(report["mode"], "offline")
        self.assertIsNone(report["summary"]["online"])
        self.assertEqual(report["summary"]["measured_online_requests"], 0)
        self.assertEqual(len(report["summary"]["by_lecture"]), 15)
        self.assertEqual(len(report["distribution"]["reserve_examples"]), 6)
        self.assertIn("2layer-mlstudio.pt", {e["name"] for e in report["distribution"]["reserve_examples"]})
        self.assertIn("2layer-mlstudio.json", {e["name"] for e in report["distribution"]["reserve_examples"]})
        for entry in report["distribution"]["reserve_examples"]:
            self.assertTrue(entry["present"], entry)
        self.assertTrue(report["distribution"]["bundled_notebooks"]["present"])

        by_lecture = {row["lecture"]: row for row in report["lectures"]}
        self.assertEqual(by_lecture["L01"]["groups"], ["base"])
        self.assertEqual(by_lecture["L06"]["groups"], ["l06-start", "vision"])
        self.assertEqual(by_lecture["L04"]["groups"], ["l04"])
        self.assertEqual(by_lecture["L15"]["groups"], ["l15"])
        self.assertIn("requirements-live-l03.txt", by_lecture["L03"]["requirements"]["files"])
        self.assertIn("requirements-live-roll-l06-start.txt",
                      by_lecture["L06"]["requirements"]["files"])

        l02 = {r["name"]: r for r in by_lecture["L02"]["resources"]}
        self.assertEqual(l02["student_scores.csv"]["status"], "present")
        self.assertEqual(l02["interactive_visualization.py"]["status"], "present")
        self.assertEqual(l02["anscombe.csv"]["cells"], [162])
        self.assertNotIn("anscombe.csv", [a["name"] for a in by_lecture["L02"]["distribution_assets"]
                                         if a.get("path", "").startswith("course-reserve/examples")])

        l04 = {r["name"]: r for r in by_lecture["L04"]["resources"]}
        self.assertIn("tSNE.html", l04)
        self.assertEqual(l04["tSNE.html"]["status"], "manual")
        self.assertEqual(l04["wine_quality_data.csv"]["distribution_path"],
                         "course-reserve/examples/L04/wine_quality.zip")
        self.assertTrue(any(a["path"] == "course-reserve/examples/L04/wine_quality.zip"
                            for a in by_lecture["L04"]["distribution_assets"]))

        l06 = {r["name"]: r for r in by_lecture["L06"]["resources"]}
        self.assertEqual(set(l06), {
            "2layer.pt", "digit.png", "cat.jpg", "someones_epi.nii.gz",
            "fox.jpg", "test.jpg", "data.zip",
        })
        self.assertEqual(l06["2layer.pt"]["cells"], [10])
        self.assertEqual(l06["2layer.pt"]["url"],
                         "https://edunet.kea.su/repo/EduNet-web_dependencies/weights/2layer.pt")
        self.assertEqual(l06["test.jpg"]["status"], "manual")
        self.assertEqual(l06["test.jpg"]["manual"], "dynamic")
        self.assertIn("2layer.pt", l06)
        self.assertIn("audio", " ".join(by_lecture["L06"]["risks"]).lower())

        focus = report["l06"]
        self.assertEqual(focus["resource"], "2layer.pt")
        self.assertEqual(focus["cells"], [10, 12, 14])
        self.assertEqual(focus["first_example_cells"], [8, 10, 12, 14])
        self.assertEqual(focus["first_example_group"],
                         "l06-start (base + CPU torch + torchvision)")
        self.assertIn(focus["offline_status"], {"present", "missing"})
        self.assertEqual(focus["online_status"], "not_checked")
        self.assertEqual(focus["no_weights_cell"], 8)
        self.assertEqual(focus["repeat_cells"], [8, 10, 12, 14])
        self.assertTrue(focus["manual_edits_priority"])
        self.assertEqual([c["id"] for c in focus["choices"]], ["author", "reserve", "trained"])
        self.assertTrue(all(c["available_immediately"] for c in focus["choices"]))
        reserve = focus["reserve"]
        self.assertEqual(reserve["status"], "verified")
        self.assertTrue(reserve["verified"])
        self.assertEqual(reserve["sha256"], "1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f")
        self.assertEqual(reserve["bytes"], 791859)
        self.assertEqual(reserve["accuracy"], 0.5426)
        self.assertEqual(reserve["accuracy_percent"], 54.26)
        self.assertEqual(reserve["correct"], 5426)
        self.assertEqual(reserve["total"], 10000)
        self.assertIn(reserve["metadata_line_endings"], {"lf", "crlf"})
        self.assertIn(reserve["metadata_sha256"], {
            "68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93",
            "27f49453d778b307bb241f091c854dc87ea2f46f722f2f5ca50fd63d817275a9",
        })
        self.assertEqual(report["distribution"]["l06_reserve"]["status"], "verified")
        texts = [
            "2layer.pt", "2layer-mlstudio.pt", "2layer-mlstudio.json",
            "2layer-trained-", "Скачать авторские веса",
            "Использовать резервные веса ML Studio", "Обучить самостоятельно",
        ]
        joined = "\n".join(by_lecture["L06"]["risks"])
        for needle in ["оригинал 2layer.pt", "2layer-mlstudio.pt", "2layer-trained-<12hex>.pt",
                       "54.26% (5426 из 10000)", "не авторские", "Активные ручные правки"]:
            self.assertIn(needle, joined)
        for needle in texts:
            self.assertIn(needle, joined + " " + str(focus["choices"]))

    def test_missing_temp_root_is_read_only_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
            with patch.object(audit, "probe_url", side_effect=AssertionError("unexpected network")):
                report = audit.audit(root=root, lectures=["L02", "L04", "L06"])
            after = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
            self.assertEqual(before, after)
            self.assertEqual(report["distribution"]["reserve_examples"], [])
            self.assertFalse(report["distribution"]["bundled_notebooks"]["present"])
            by_lecture = {row["lecture"]: row for row in report["lectures"]}
            l06 = {r["name"]: r for r in by_lecture["L06"]["resources"]}
            self.assertEqual(l06["2layer.pt"]["status"], "missing")
            self.assertEqual(l06["test.jpg"]["status"], "manual")
            self.assertEqual(report["l06"]["offline_status"], "missing")
            self.assertEqual(report["l06"]["reserve"]["status"], "missing")
            self.assertFalse(report["l06"]["reserve"]["verified"])
            self.assertEqual(len(report["l06"]["choices"]), 3)
            l02 = {r["name"]: r for r in by_lecture["L02"]["resources"]}
            self.assertEqual(l02["student_scores.csv"]["status"], "missing")
            self.assertEqual(l02["anscombe.csv"]["status"], "missing")
            l04 = {r["name"]: r for r in by_lecture["L04"]["resources"]}
            self.assertEqual(l04["wine_quality_data.csv"]["status"], "missing")
            self.assertFalse(l04["wine_quality_data.csv"]["distribution_present"])


    def test_l06_reserve_accepts_lf_and_crlf_and_rejects_tampered_metric(self):
        real = ROOT / "course-reserve/examples/L06"
        pt_bytes = (real / "2layer-mlstudio.pt").read_bytes()
        json_crlf = (real / "2layer-mlstudio.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(len(json_crlf), 3886)
        self.assertEqual(audit.hashlib.sha256(json_crlf).hexdigest(),
                         "68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93")
        json_crlf2 = json_crlf.replace(b"\n", b"\r\n")
        self.assertEqual(len(json_crlf2), 4060)
        self.assertEqual(audit.hashlib.sha256(json_crlf2).hexdigest(),
                         "27f49453d778b307bb241f091c854dc87ea2f46f722f2f5ca50fd63d817275a9")
        for variant, data, expected_sha, expected_size in (
            ("lf", json_crlf, "68268b5ec568d57ce8d811ef54c2a081aa922f76d0765146d2c35bb12f157e93", 3886),
            ("crlf", json_crlf2, "27f49453d778b307bb241f091c854dc87ea2f46f722f2f5ca50fd63d817275a9", 4060),
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "course-reserve/examples/L06"
                dest.mkdir(parents=True)
                (dest / "2layer-mlstudio.pt").write_bytes(pt_bytes)
                (dest / "2layer-mlstudio.json").write_bytes(data)
                report = audit.audit(root=root, lectures=["L06"])
                reserve = report["l06"]["reserve"]
                self.assertEqual(reserve["status"], "verified", reserve.get("error"))
                self.assertTrue(reserve["verified"])
                self.assertEqual(reserve["metadata_line_endings"], variant)
                self.assertEqual(reserve["metadata_sha256"], expected_sha)
                self.assertEqual(reserve["metadata_bytes"], expected_size)
                self.assertEqual(reserve["sha256"], "1205015d05db89f5aee4c1c0596609cd98f92fe98d9fd203720cecf2ce84dd7f")
                self.assertEqual(reserve["bytes"], 791859)
                self.assertEqual(reserve["accuracy"], 0.5426)
                self.assertEqual(reserve["accuracy_percent"], 54.26)
                self.assertEqual(reserve["correct"], 5426)
                self.assertEqual(reserve["total"], 10000)
                self.assertEqual(report["distribution"]["l06_reserve"]["status"], "verified")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "course-reserve/examples/L06"
            dest.mkdir(parents=True)
            (dest / "2layer-mlstudio.pt").write_bytes(pt_bytes)
            meta = json.loads(json_crlf.decode("utf-8"))
            meta["test_accuracy"] = 0.9
            meta["correct"] = 9000
            (dest / "2layer-mlstudio.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
            report = audit.audit(root=root, lectures=["L06"])
            reserve = report["l06"]["reserve"]
            self.assertFalse(reserve["verified"])
            self.assertEqual(reserve["status"], "invalid")
            self.assertIn("SHA-256/размер", reserve["error"])
            self.assertIn("test_accuracy", reserve["error"])
            self.assertEqual(report["l06"]["choices"][1]["available"], False)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "course-reserve/examples/L06"
            dest.mkdir(parents=True)
            (dest / "2layer-mlstudio.pt").write_bytes(pt_bytes[:-1] + b"X")
            (dest / "2layer-mlstudio.json").write_bytes(json_crlf2)
            report = audit.audit(root=root, lectures=["L06"])
            reserve = report["l06"]["reserve"]
            self.assertFalse(reserve["verified"])
            self.assertEqual(reserve["status"], "invalid")
            self.assertIn("SHA-256 весов", reserve["error"])

    def test_l05_reserve_templates_forms_missing_tamper_and_59_rows(self):
        real = ROOT / "course-reserve/examples/L05"
        names = {
            "mnist": "mlstudio_alt_l05_mnist_linear_weights.txt",
            "cifar10": "mlstudio_alt_l05_cifar10_linear_weights.txt",
        }
        lf = {k: (real / n).read_bytes().replace(b"\r\n", b"\n") for k, n in names.items()}
        for key, spec in audit.L05_TEMPLATE_SPECS.items():
            self.assertEqual(len(lf[key]), spec["lf"][0])
            self.assertEqual(audit.hashlib.sha256(lf[key]).hexdigest(), spec["lf"][1])
            crlf = lf[key].replace(b"\n", b"\r\n")
            self.assertEqual(len(crlf), spec["crlf"][0])
            self.assertEqual(audit.hashlib.sha256(crlf).hexdigest(), spec["crlf"][1])
        with tempfile.TemporaryDirectory() as empty_tmp:
            baseline_targets = len(audit.build_online_targets(audit.collect_offline(Path(empty_tmp))))

        for variant in ("lf", "crlf"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "course-reserve/examples/L05"
                dest.mkdir(parents=True)
                for key, name in names.items():
                    data = lf[key] if variant == "lf" else lf[key].replace(b"\n", b"\r\n")
                    (dest / name).write_bytes(data)
                report = audit.audit(root=root)
                info = report["distribution"]["l05_templates"]
                self.assertEqual(info["status"], "verified")
                self.assertTrue(info["verified"])
                self.assertEqual(report["summary"]["resources_total"], 59)
                self.assertEqual(len(report["distribution"]["reserve_examples"]), 0)
                self.assertEqual(len(audit.build_online_targets(report)), baseline_targets)
                for key in names:
                    entry = info["files"][key]
                    self.assertTrue(entry["verified"])
                    self.assertEqual(entry["line_endings"], variant)
                    self.assertEqual(entry["bytes"], audit.L05_TEMPLATE_SPECS[key][variant][0])
                    self.assertEqual(entry["sha256"], audit.L05_TEMPLATE_SPECS[key][variant][1])
                    self.assertFalse(entry["author_file"])

        with tempfile.TemporaryDirectory() as tmp:
            report = audit.audit(root=Path(tmp))
            info = report["distribution"]["l05_templates"]
            self.assertEqual(info["status"], "missing")
            self.assertFalse(info["verified"])
            self.assertEqual(report["summary"]["resources_total"], 59)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "course-reserve/examples/L05"
            dest.mkdir(parents=True)
            for key, name in names.items():
                data = lf[key]
                if key == "cifar10":
                    data = data[:-1] + b"X"
                (dest / name).write_bytes(data)
            report = audit.audit(root=root)
            info = report["distribution"]["l05_templates"]
            self.assertEqual(info["status"], "invalid")
            self.assertFalse(info["verified"])
            self.assertTrue(info["files"]["mnist"]["verified"])
            self.assertFalse(info["files"]["cifar10"]["verified"])
            self.assertIn("error", info)
            self.assertEqual(report["summary"]["resources_total"], 59)


class WhitelistAndProbeTests(unittest.TestCase):
    def test_whitelist_is_https_known_hosts_and_has_no_notebook_article_links(self):
        offline = audit.collect_offline(ROOT)
        targets = audit.build_online_targets(offline)
        self.assertGreater(len(targets), 30)
        urls = {item["url"] for item in targets}
        for url in urls:
            self.assertEqual(audit.validate_public_url(url), url)
        self.assertIn("https://edunet.kea.su/repo/EduNet-web_dependencies/weights/2layer.pt", urls)
        self.assertIn("https://archive.ics.uci.edu/static/public/186/wine+quality.zip", urls)
        self.assertIn("https://raw.githubusercontent.com/EPC-MSU/EduNet-content/"
                      "61d6fc3b58c5bee3d5f171e8ae4005a5e36e33db/L06/out/lenet_architecture.png", urls)
        self.assertNotIn("http://mlg.ucd.ie/files/datasets/bbc-fulltext.zip", urls)
        self.assertFalse(any("arxiv.org" in u or "colab.research.google.com" in u for u in urls))
        self.assertFalse(any(u.startswith("http://") for u in urls))
        l06_targets = audit.build_online_targets(audit.collect_offline(ROOT, ["L06"]))
        l06_names = {item["name"] for item in l06_targets if item.get("ref") == "resource"}
        self.assertIn("2layer.pt", l06_names)
        self.assertNotIn("test.jpg", l06_names)  # динамический URL не проверяется
        self.assertTrue(any(item.get("ref") == "fixed" and item["name"].startswith("lenet_architecture")
                            for item in l06_targets))

    def test_invalid_urls_are_rejected_without_network(self):
        bad = [
            "http://edunet.kea.su/repo/x",
            "https://localhost/x",
            "https://127.0.0.1/x",
            "https://[::1]/x",
            "https://10.0.0.5/x",
            "https://user:pass@edunet.kea.su/repo/x",
            "https://edunet.kea.su:8443/repo/x",
            "https://example.com/file.bin",
            "https://edunet.kea.su/repo/x with space",
            "file:///etc/passwd",
        ]
        for url in bad:
            with self.subTest(url=url):
                with self.assertRaises(audit.UrlError):
                    audit.validate_public_url(url)
        opener = FakeOpener(lambda req, timeout: self.fail("network must not be called"))
        result = audit.probe_url("http://edunet.kea.su/repo/x", opener=opener)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(opener.requests, [])

    def test_same_host_redirect_allowed_but_foreign_http_and_userinfo_redirects_blocked(self):
        self.assertEqual(
            audit.validate_redirect("https://edunet.kea.su/repo/a", "/repo/b"),
            "https://edunet.kea.su/repo/b",
        )
        for target in (
            "https://raw.githubusercontent.com/x",
            "http://edunet.kea.su/repo/b",
            "https://localhost/b",
            "https://user:pass@edunet.kea.su/repo/b",
        ):
            with self.subTest(target=target):
                with self.assertRaises(audit.UrlError):
                    audit.validate_redirect("https://edunet.kea.su/repo/a", target)

    def test_probe_head_ok(self):
        opener = FakeOpener(lambda req, timeout: FakeResponse(200))
        result = audit.probe_url("https://raw.githubusercontent.com/a/b.csv", opener=opener)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["method"], "HEAD")
        self.assertEqual(result["http_status"], 200)
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(opener.requests[0].get_method(), "HEAD")

    def test_customers_head_404_does_bounded_get_and_blocks_foreign_redirect(self):
        def handler(req, timeout):
            if req.get_method() == "HEAD":
                return http_error(req.full_url, 404)
            return audit.BlockedRedirect("редирект на другой хост запрещён: https://storage.googleapis.com:443")

        opener = FakeOpener(handler)
        result = audit.probe_url(audit.CUSTOMERS_URL, opener=opener)
        self.assertEqual(result["status"], "blocked_redirect")
        self.assertEqual(result["method"], "GET")
        self.assertEqual(result["bytes_read"], 0)
        self.assertEqual(len(opener.requests), 2)
        get_req = opener.requests[1]
        self.assertEqual(get_req.get_method(), "GET")
        self.assertEqual(get_req.get_header("Range"), "bytes=0-1023")
        self.assertIsNone(get_req.get_header("Authorization"))

    def test_customers_head_404_get_bounded_body_is_ok_if_no_redirect(self):
        response = FakeResponse(206, b"PK" + b"x" * 100, headers={"Content-Type": "application/zip"})

        def handler(req, timeout):
            if req.get_method() == "HEAD":
                return http_error(req.full_url, 404)
            return response

        opener = FakeOpener(handler)
        result = audit.probe_url(audit.CUSTOMERS_URL, opener=opener)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["method"], "GET")
        self.assertEqual(result["http_status"], 206)
        self.assertEqual(result["bytes_read"], 102)
        self.assertEqual(len(opener.requests), 2)
        self.assertEqual(opener.requests[1].get_header("Range"), "bytes=0-1023")

    def test_probe_head_404_is_not_found_without_get(self):
        opener = FakeOpener(lambda req, timeout: http_error(req.full_url, 404))
        result = audit.probe_url("https://raw.githubusercontent.com/a/missing.csv", opener=opener)
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["http_status"], 404)
        self.assertEqual(len(opener.requests), 1)

    def test_probe_405_falls_back_to_bounded_get_range_at_most_1024_bytes(self):
        responses = []

        def handler(req, timeout):
            if req.get_method() == "HEAD":
                return http_error(req.full_url, 405, "Method Not Allowed")
            response = FakeResponse(206, b"x" * 5000)
            responses.append(response)
            return response

        opener = FakeOpener(handler)
        result = audit.probe_url("https://edunet.kea.su/repo/file.bin", opener=opener)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["method"], "GET")
        self.assertEqual(result["http_status"], 206)
        self.assertEqual(result["bytes_read"], audit.MAX_RANGE_BYTES)
        self.assertEqual(len(opener.requests), 2)
        get_req = opener.requests[1]
        self.assertEqual(get_req.get_method(), "GET")
        self.assertEqual(get_req.get_header("Range"), "bytes=0-1023")
        self.assertEqual(get_req.get_header("Accept-encoding"), "identity")
        self.assertIsNone(get_req.get_header("Authorization"))
        self.assertEqual(responses[0].read_sizes, [1024])

    def test_probe_200_answer_to_range_is_still_bounded(self):
        response = FakeResponse(200, b"y" * 4096)

        def handler(req, timeout):
            if req.get_method() == "HEAD":
                return http_error(req.full_url, 405)
            return response

        opener = FakeOpener(handler)
        result = audit.probe_url("https://edunet.kea.su/repo/file.bin", opener=opener)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["method"], "GET")
        self.assertEqual(result["bytes_read"], 1024)
        self.assertEqual(response.read_sizes, [1024])
        self.assertIn("Range", result.get("detail", ""))

    def test_probe_classifies_timeout_tls_and_blocked_redirect(self):
        for exc, expected in (
            (socket.timeout("timed out"), "timeout"),
            (error.URLError(socket.timeout("timed out")), "timeout"),
            (ssl.SSLError("certificate verify failed"), "tls_error"),
            (audit.BlockedRedirect("redirect"), "blocked_redirect"),
            (OSError("connection reset"), "network_error"),
        ):
            with self.subTest(expected=expected):
                opener = FakeOpener(lambda req, timeout, exc=exc: exc)
                result = audit.probe_url("https://edunet.kea.su/repo/file.bin", opener=opener)
                self.assertEqual(result["status"], expected)


class OnlineRunTests(unittest.TestCase):
    def test_circuit_breaker_marks_remaining_host_targets_unverified_not_missing(self):
        calls = []

        def fake_probe(url, timeout):
            calls.append(url)
            if url.endswith("/a"):
                return {"status": "ok", "method": "HEAD", "http_status": 200, "bytes_read": 0}
            if url.endswith("/b"):
                return {"status": "not_found", "method": "HEAD", "http_status": 404, "bytes_read": 0}
            return {"status": "timeout", "method": "HEAD", "bytes_read": 0, "detail": "тайм-аут"}

        targets = [
            {"name": "ok", "url": "https://edunet.kea.su/a"},
            {"name": "n1", "url": "https://edunet.kea.su/n1"},
            {"name": "n2", "url": "https://edunet.kea.su/n2"},
            {"name": "later", "url": "https://edunet.kea.su/later"},
            {"name": "other", "url": "https://raw.githubusercontent.com/b"},
            {"name": "ok-copy", "url": "https://edunet.kea.su/a"},
        ]
        results, summary = audit.run_online(targets, probe=fake_probe, timeout=1,
                                            host_fail_limit=2)
        by_name = {item["name"]: item for item in results}
        self.assertEqual(by_name["ok"]["online_status"], "ok")
        self.assertEqual(by_name["n1"]["online_status"], "timeout")
        self.assertEqual(by_name["n2"]["online_status"], "timeout")
        self.assertEqual(by_name["later"]["online_status"], "unverified_host")
        self.assertFalse(by_name["later"]["online_checked"])
        self.assertEqual(by_name["later"]["online_detail"],
                         "не проверено отдельно, не ответил хост")
        self.assertNotEqual(by_name["later"]["online_status"], "not_found")
        self.assertEqual(by_name["other"]["online_status"], "not_found")
        self.assertTrue(by_name["ok-copy"]["online_cached"])
        self.assertEqual(by_name["ok-copy"]["online_status"], "ok")
        self.assertEqual(len(calls), 4)  # ok, n1, n2, other; later skipped, duplicate cached
        self.assertEqual(summary["measured_requests"], 4)
        self.assertEqual(summary["targets_total"], 6)
        self.assertEqual(summary["entries_unverified_host"], 1)
        self.assertEqual(summary["entries_cached"], 1)
        self.assertEqual(summary["by_status"], {
            "not_found": 1, "ok": 2, "timeout": 2, "unverified_host": 1,
        })
        self.assertEqual(summary["not_responded_hosts"], ["edunet.kea.su"])
        self.assertTrue(summary["hosts"]["edunet.kea.su"]["circuit_open"])
        self.assertEqual(summary["hosts"]["edunet.kea.su"]["attempts"], 3)
        self.assertEqual(summary["hosts"]["raw.githubusercontent.com"]["attempts"], 1)

    def test_audit_online_merges_statuses_and_l06_focus(self):
        calls = []

        def fake_probe(url, timeout):
            calls.append(url)
            if url.endswith("2layer.pt"):
                return {"status": "ok", "method": "HEAD", "http_status": 200, "bytes_read": 0}
            if url.endswith("lenet_architecture.png"):
                return {"status": "ok", "method": "HEAD", "http_status": 200, "bytes_read": 0}
            return {"status": "not_found", "method": "HEAD", "http_status": 404, "bytes_read": 0}

        report = audit.audit(root=ROOT, lectures=["L06"], check_online=True,
                             timeout=1, probe=fake_probe)
        l06 = next(row for row in report["lectures"] if row["lecture"] == "L06")
        resources = {r["name"]: r for r in l06["resources"]}
        self.assertEqual(resources["2layer.pt"]["online_status"], "ok")
        self.assertTrue(resources["2layer.pt"]["online_checked"])
        self.assertEqual(resources["2layer.pt"]["online_http_status"], 200)
        self.assertEqual(resources["test.jpg"]["online_status"], "not_checked")
        self.assertFalse(resources["test.jpg"]["online_checked"])
        self.assertFalse(any(url.endswith("test.jpg") for url in calls))
        focus = report["l06"]
        self.assertEqual(focus["online_status"], "ok")
        self.assertEqual(focus["offline_status"], resources["2layer.pt"]["status"])
        self.assertEqual(report["mode"], "online")
        online = report["summary"]["online"]
        self.assertEqual(online["measured_requests"], len(calls))
        self.assertGreater(online["measured_requests"], 0)
        self.assertEqual(online["by_status"].get("ok"), 2)  # 2layer + GitHub lenet illustration
        self.assertEqual(report["summary"]["measured_online_requests"], len(calls))
        fixed = {item["name"]: item for item in report["fixed_sources"]}
        self.assertEqual(fixed["lenet_architecture.png (источник резерва)"]["online_status"], "ok")

    def test_cli_offline_json_and_text_never_touch_network(self):
        buffer = io.StringIO()
        with patch.object(audit, "probe_url", side_effect=AssertionError("unexpected network")):
            with redirect_stdout(buffer):
                code = audit.main(["--lecture", "L06", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buffer.getvalue())
        self.assertEqual(data["mode"], "offline")
        self.assertEqual([row["lecture"] for row in data["lectures"]], ["L06"])
        self.assertEqual(data["l06"]["resource"], "2layer.pt")

        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = audit.main(["--lecture", "L06"])
        self.assertEqual(code, 0)
        text = buffer.getvalue()
        self.assertIn("L06 отдельно: 2layer.pt", text)
        self.assertIn("2layer-mlstudio.pt", text)
        self.assertIn("2layer-trained-", text)
        self.assertIn("54.26%", text)
        self.assertIn("Скачать авторские веса", text)
        self.assertIn("Использовать резервные веса ML Studio", text)
        self.assertIn("Обучить самостоятельно", text)
        self.assertIn("Сетевая проверка не выполнялась", text)

    def test_cli_online_uses_only_whitelist_and_reports_measured_counts(self):
        calls = []

        def fake_probe(url, timeout):
            calls.append(url)
            return {"status": "ok", "method": "HEAD", "http_status": 200, "bytes_read": 0}

        buffer = io.StringIO()
        with patch.object(audit, "probe_url", side_effect=fake_probe):
            with redirect_stdout(buffer):
                code = audit.main(["--lecture", "L06", "--check-online", "--timeout", "1", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buffer.getvalue())
        self.assertEqual(data["mode"], "online")
        self.assertEqual(data["summary"]["measured_online_requests"], len(calls))
        self.assertEqual(data["l06"]["online_status"], "ok")
        self.assertTrue(all(url.startswith("https://") for url in calls))


if __name__ == "__main__":
    unittest.main()
