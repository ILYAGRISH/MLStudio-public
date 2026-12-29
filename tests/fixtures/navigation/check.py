"""Validate hand-written NAV-01 navigation fixtures (stdlib only, no project imports).

Run from the repository root:
    python tests/fixtures/navigation/check.py
or:
    .venv\\Scripts\\python.exe tests/fixtures/navigation/check.py

This script never reads storage/, .joblib files, user accounts or real data.
"""
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
HEX32 = re.compile(r"^[0-9a-f]{32}$")
IMAGE_DS = re.compile(r"^images-[0-9a-f]{32}$")
JOB_STATUSES = {"queued", "running", "finalizing", "ready", "complete", "cancelled", "timeout", "error"}
NEURAL_STATUSES = {"running", "testing", "done", "cancelled", "error"}
GROUP_BY_ARCH = {
    "mlp": "mnist", "cnn": "mnist", "study": "mnist", "vision": "mnist",
    "forecast": "forecast", "char": "char", "news": "news", "latent": "latent",
    "generative": "generative", "images": "images", "rl_cartpole": "rl_cartpole",
}


def load(name):
    return json.loads((BASE / name).read_text(encoding="utf8"))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    library = load("studio_library.json")
    jobs_doc = load("jobs.json")
    neural = load("neural_runs.json")
    image_datasets = load("image_datasets.json")
    expected = load("expected.json")

    datasets = {item["id"]: item for item in library["datasets"]}
    models = {item["id"]: item for item in library["models"]}
    check(len(datasets) == len(library["datasets"]), "duplicate dataset ids")
    check(len(models) == len(library["models"]), "duplicate model ids")
    all_library_ids = list(datasets) + list(models)
    check(len(all_library_ids) == len(set(all_library_ids)), "library id is PRIMARY KEY globally")
    for record in library["datasets"] + library["models"]:
        body = record["body"]
        check(body["id"] == record["id"], f"body id mismatch: {record['id']}")
        check(record["kind"] in {"dataset", "model"}, "unknown library kind")
    for ds_id in datasets:
        check(re.fullmatch(r"[0-9a-f]{32}\.(csv|tsv|xlsx|parquet)", ds_id), f"bad uploaded dataset id {ds_id}")
        body = datasets[ds_id]["body"]
        check(len(body["columns"]) == len(body["counts"]) == len(body["missing"]), "describe lengths")
        check(body["target"] in body["columns"] or body["target"] == "", "describe target")

    # Models: artifact/report expectations and saved config/score links.
    classic = models["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
    plain = models["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"]
    comparison = models["cccccccccccccccccccccccccccccccc"]
    tuning = models["dddddddddddddddddddddddddddddddd"]
    check(classic["body"]["config"]["algorithm"] == "tree" and "version" not in classic["body"]["config"], "classic config")
    check(classic["artifact"]["format"] == "legacy-tuple" and not classic["artifact"]["has_report"], "classic artifact")
    check(classic["expected"]["report_endpoint"] == 404 and classic["expected"]["save_retrains"], "classic expectations")
    for item in (plain, comparison, tuning):
        cfg = item["body"]["config"]
        check(cfg["version"] == 2 and cfg["algorithm"] == "table", f"table config {item['id']}")
        check(cfg["dataset"] in datasets, f"uploaded dataset link {item['id']}")
        check(item["artifact"]["format"] == "dict-v2", "table artifact format")
    check(not plain["body"]["config"]["comparison"] and not plain["body"]["config"]["tuning"], "plain table modes")
    check(not plain["artifact"]["has_report"] and plain["artifact"]["has_sample"], "plain table artifact")
    check(plain["expected"]["report_endpoint"] == 404 and plain["expected"]["frontend_open_calls_train"], "plain table expectations")
    check(bool(comparison["body"]["config"]["comparison"]) and comparison["artifact"]["has_report"], "comparison report")
    check(bool(tuning["body"]["config"]["tuning"]) and tuning["artifact"]["has_report"], "tuning report")
    check("report" in comparison["artifact"]["payload_keys"] and "sample" in comparison["artifact"]["payload_keys"], "comparison payload")
    for item in (comparison, tuning):
        check(item["expected"]["report_endpoint"] == 200 and not item["expected"]["frontend_open_calls_train"], "archived report expectations")

    # Jobs: states, report/model copies and the only verified run_id -> job link.
    jobs = {item["id"]: item for item in jobs_doc["jobs"]}
    check(len(jobs) == len(jobs_doc["jobs"]), "duplicate job ids")
    for job_id, job in jobs.items():
        check(HEX32.fullmatch(job_id), f"bad job id {job_id}")
        status = job["files"]["status.json"]
        check(status["id"] == job_id and status["status"] in JOB_STATUSES, f"job status {job_id}")
        check(status["config"]["algorithm"] == "table" and status["config"]["tuning"], "job config")
        check(len(status["trials"]) <= status["total"], "job trials count")
        check(status["selected"] < len(status["trials"]) if "selected" in status else True, "job selected index")
    complete = jobs["11111111111111111111111111111111"]
    report = complete["files"]["report.json"]
    status = complete["files"]["status.json"]
    check(status["status"] == "complete" and report["run_id"] == complete["id"], "tuning report run_id is job id")
    check(report["tuning"]["selected"] == status["selected"], "report selected matches status")
    check(report["tuning"]["trials"] == status["trials"], "report trials match status")
    check(report["scores"] == tuning["body"]["scores"], "saved tuning scores match report")
    check(status["config"] == tuning["body"]["config"], "saved tuning config equals job config")
    check(tuning["id"] != complete["id"], "saved model id is separate from job id")
    check(tuning["artifact"]["embedded_report_run_id"] == complete["id"], "embedded report link")
    check(complete["files"]["model.joblib"]["report_run_id"] == complete["id"], "job artifact report link")
    check(complete["expected"]["linked_library_model_id"] == tuning["id"], "expected linked model id")
    check(complete["expected"]["save_is_idempotent"] is False, "tuning save is not idempotent")
    check("report.json" not in complete["files"] or isinstance(complete["files"]["report.json"], dict), "complete job has report")
    ready = jobs["22222222222222222222222222222222"]
    check(ready["files"]["status.json"]["status"] == "ready", "ready job status")
    check(ready["files"]["report.json"] == "absent" and ready["files"]["model.joblib"] == "absent", "ready has no final artifacts")
    check(ready["expected"]["linked_library_model_id"] is None, "ready has no linked model")
    cancelled = jobs["33333333333333333333333333333333"]
    check(cancelled["files"]["status.json"]["status"] == "cancelled", "cancelled job status")
    check("Сервер был остановлен" in cancelled["files"]["status.json"]["error"], "restart error marker")
    comparison_run = comparison["artifact"]["embedded_report_run_id"]
    check(comparison_run not in jobs, "comparison report.run_id must not match any job")
    check(comparison_run != comparison["id"], "comparison report.run_id is not its model id")

    # Neural runs: folder names, config/status/result/checkpoint reading and group mapping.
    dataset_ids = {item["id"] for item in image_datasets["datasets"]}
    runs = {item["id"]: item for item in neural["runs"]}
    check(len(runs) == len(neural["runs"]), "duplicate neural run ids")
    for run_id, run in runs.items():
        check(HEX32.fullmatch(run_id), f"bad neural id {run_id}")
        files = run["files"]
        cfg = files["config.json"]
        arch = cfg.get("architecture", "mlp")
        check(arch in GROUP_BY_ARCH, f"unknown architecture {arch}")
        check(run["expected"]["group"] == GROUP_BY_ARCH[arch], f"group {run_id}")
        meta = files["status.json"]
        check(meta["status"] in NEURAL_STATUSES, f"neural status {run_id}")
        check(run["expected"]["status"] == meta["status"], f"expected status {run_id}")
        check(run["expected"]["error"] == meta["error"], f"expected error {run_id}")
        check(run["expected"]["checkpoint"] == (files["checkpoint.pt"] == "present"), f"checkpoint flag {run_id}")
        result = files["result.json"]
        check(run["expected"]["result_present"] == (result is not None), f"result flag {run_id}")
        if arch == "rl_cartpole":
            check(run["expected"]["actions"]["resume"] == "409" and run["expected"]["actions"]["test"] == "409", "cartpole disabled actions")
            check(run["expected"]["actions"]["replay"] == "allowed", "cartpole replay")
            check("test" not in result, "cartpole result has no test key")
        if arch == "images" and cfg["variant"] == "lora":
            check(files.get("adapter.safetensors") == "present" and run["expected"]["adapter"], "lora adapter")
            check(cfg["dataset"] in dataset_ids, "lora dataset link")
        if arch == "char":
            check("test" not in result and run["expected"]["actions"]["test"] == "409", "char has no test")
            check(len(cfg["text"]) >= 80, "char config text length")
        if result and run["expected"]["result_test"] == "object":
            check(isinstance(result.get("test"), dict), f"test object {run_id}")
        if result and run["expected"]["result_test"] == "null":
            check("test" in result and result["test"] is None, f"test null {run_id}")
    check("test" not in runs["30000000000000000000000000000013"]["files"]["result.json"], "cartpole cancelled result shape")
    degraded = neural["degraded"][0]["expected"]
    check(degraded["status"] == "cancelled" and degraded["error"] == "" and degraded["created_source"] == "folder_mtime", "degraded status fallback")

    # Image datasets: manifest summary fields, splits/counts consistency.
    check(len(image_datasets["datasets"]) == 1, "fixture image dataset count")
    for item in image_datasets["datasets"]:
        ds_id = item["id"]
        check(IMAGE_DS.fullmatch(ds_id), f"bad image dataset id {ds_id}")
        manifest = item["source.json"]
        check(manifest["id"] == ds_id, "manifest id")
        check(len(manifest["classes"]) == len(manifest["counts"]) == 2, "classes/counts")
        check(sum(manifest["counts"]) == manifest["rows"], "counts sum rows")
        check(sum(manifest["splits"].values()) == manifest["rows"], "splits sum rows")
        check(len(manifest["files"]) == manifest["rows"], "files count rows")
        check(all(set(row) == {"name", "original", "label", "sha256", "split", "class_id"} for row in manifest["files"]), "manifest row keys")
        for link in expected["links"]:
            if link["from"] == f"neural:20000000000000000000000000000002":
                check(link["to"] == f"image_dataset:{ds_id}", "lora dataset expected link")
                check(runs["20000000000000000000000000000002"]["files"]["config.json"]["dataset"] == ds_id, "lora dataset id match")
    # Cross-check expected relation list against the fixture checks above.
    expected_pairs = {(item["from"], item["to"], item["expected"]) for item in expected["links"]}
    check(("model:dddddddddddddddddddddddddddddddd", "job:11111111111111111111111111111111", True) in expected_pairs, "tuning link in expected.json")
    check(any(item["from"].startswith("model:cccc") for item in expected["must_not_link"]), "comparison non-link")
    check(expected["statuses"]["library_model"]["stored_status"] is None, "library has no status field")
    check(expected["hidden_training"]["trains_or_refits"], "hidden training list present")

    print("NAV-01 fixtures OK:",
          f"{len(models)} saved models, {len(datasets)} uploaded dataset,",
          f"{len(jobs)} jobs, {len(runs) + len(neural['degraded'])} neural runs,",
          f"{len(image_datasets['datasets'])} image dataset, {len(expected['links'])} verified links")


if __name__ == "__main__":
    main()
