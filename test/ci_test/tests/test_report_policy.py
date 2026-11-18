"""Report warnings must never conceal non-cosine failures or rewrite evidence."""

import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from common.report import generate_reports, save_case, write_json


def make_run(output, scores=("0.995", "0.996"), *, repeat=1, **updates):
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    stdout = "Models: 1\nTotal test cases: 2\nSucceeded: 0\nFailed: 2\nNot implemented: 0\n"
    stderr = "".join(
        "\x1b[1;31m[E:onnxruntime:Default, dataitem_request.cc:229 RunImpl] int8:output=0:"
        "results differed, cosine similarity factor is " + score + ".\x1b[m\n"
        for score in scores
    )
    stderr += "[E:onnxruntime:Default, testcase_request.cc:199 CalculateAndLogStats] int8: result differs. Dataset:data/test_case_0\n"
    (logs / "run.stdout").write_text(stdout, encoding="utf-8")
    (logs / "run.stderr").write_text(stderr, encoding="utf-8")
    metrics = {"models": 1, "total": 2, "succeeded": 0, "failed": 2, "not_implemented": 0}
    case = {
        "case_key": "model__accuracy__k3", "model_id": "model", "model_path": "classification/model/int8/model.onnx",
        "data_type": "int8", "suite": "accuracy", "config_id": "k3", "target": "k3",
        "test_config": {"rtol": "nan", "atol": "nan", "repeat": repeat, "concurrency": 1, "threads": 8, "executors": 1},
        "status": "FAIL", "message": "Model output comparison failed", "executed": True,
        "metrics": dict(metrics, rounds=1), "returncode": 255,
        "stdout_log": "logs/run.stdout", "stderr_log": "logs/run.stderr",
        "samples": [{"sample": 1, "metrics": metrics, "stdout_log": "logs/run.stdout", "stderr_log": "logs/run.stderr"}],
    }
    case.update(updates)
    write_json(output / "run.json", {"suite": "accuracy", "errors": []})
    write_json(output / "plan.json", {"cases": [dict(case, status="PENDING")], "discovered": 1, "filtered_out": 0})
    save_case(output, case)
    return case


def result(output):
    return json.loads((output / "results.json").read_text(encoding="utf-8"))


def make_native_run(output, scores=("0.995", "0.996"), **config):
    case = make_run(output, repeat=3)
    case["test_config"].update(rtol=0, atol=0, cosine=0.999)
    case["test_config"].update(config)
    case["returncode"] = 1
    stderr = "".join(
        f"FAIL data/test_case_{i}: output logits: element 0: expected 1, got 2 (atol=0, rtol=0); "
        f"cosine={score} < threshold={case['test_config']['cosine']}\n"
        for i, score in enumerate(scores)
    )
    (output / case["stderr_log"]).write_text(stderr, encoding="utf-8")
    write_json(output / "plan.json", {"cases": [dict(case, status="PENDING")]})
    save_case(output, case)
    return case


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("threshold", [0.999, 0.9999])
def test_native_cosine_warning_counts_failed_datasets_not_requested_repeats(tmp_path, concurrency, threshold):
    case = make_native_run(tmp_path, concurrency=concurrency, cosine=threshold)
    record = tmp_path / "cases" / (case["case_key"] + ".json")
    original = record.read_bytes()
    assert generate_reports(tmp_path) == 0
    actual = result(tmp_path)["cases"][0]
    assert actual["status"] == "WARN" and actual["raw_status"] == "FAIL"
    assert actual["warning"]["min_cosine_similarity"] == 0.995
    assert actual["warning"]["observations"] == 2
    assert actual["metrics"]["failed"] == 2
    assert record.read_bytes() == original


@pytest.mark.parametrize("problem", ["shape", "nonfinite", "missing", "duplicate", "threshold", "unexpected_score", "boundary",
                                     "zero_norm", "ort_error", "exit"])
def test_native_cosine_warning_requires_only_valid_cosine_failures(tmp_path, problem):
    case = make_native_run(tmp_path)
    path = tmp_path / case["stderr_log"]
    text = path.read_text()
    if problem == "shape":
        text += "FAIL data/test_case_2: output logits: tensor shape mismatch\n"
    elif problem == "nonfinite":
        text = text.replace("cosine=0.995", "cosine=nan")
    elif problem == "missing":
        text = text.splitlines()[0] + "\n"
    elif problem == "duplicate":
        text = (text.splitlines()[0] + "\n") * 2
    elif problem == "threshold":
        text = text.replace("threshold=0.999", "threshold=0.9999")
    elif problem == "unexpected_score":
        text = text.replace("cosine=0.995", "cosine=1")
    elif problem == "boundary":
        text = text.replace("cosine=0.995", "cosine=0.99")
    elif problem == "zero_norm":
        text = text.replace("cosine=0.995 < threshold=0.999", "cosine unavailable for a zero-norm tensor")
    elif problem == "ort_error":
        text += "[E:onnxruntime:Default, session.cc:1 Run] execution failed\n"
    elif problem == "exit":
        case["returncode"] = 139
        save_case(tmp_path, case)
    path.write_text(text)
    assert generate_reports(tmp_path) == 1
    assert result(tmp_path)["cases"][0]["status"] == "FAIL"


def test_int8_warning_is_report_only_and_consistent_across_formats(tmp_path):
    case = make_run(tmp_path)
    record = tmp_path / "cases" / (case["case_key"] + ".json")
    original = record.read_bytes()
    original_log = (tmp_path / case["stderr_log"]).read_bytes()

    assert generate_reports(tmp_path, recover=True) == 0

    report = result(tmp_path)
    actual = report["cases"][0]
    assert actual["status"] == "WARN"
    assert actual["raw_status"] == "FAIL"
    assert actual["raw_message"] == case["message"]
    assert actual["warning"]["min_cosine_similarity"] == 0.995
    assert actual["warning"]["threshold"] == 0.99
    assert actual["metrics"] == case["metrics"]
    assert report["summary"]["status"] == "WARN"
    assert report["summary"]["warned"] == 1
    assert report["summary"]["passed"] == report["summary"]["failed"] == 0
    assert record.read_bytes() == original
    assert (tmp_path / case["stderr_log"]).read_bytes() == original_log
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'data-status="WARN"' in html and 'data-overall-status="WARN"' in html
    assert 'class="error-log"' in html and "cosine similarity factor is 0.995" in html
    assert "原始结果：FAIL" in html and "0.99" in html
    assert "WARN" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "WARN" in (tmp_path / "metrics.csv").read_text(encoding="utf-8")
    suite = ET.parse(tmp_path / "junit.xml").getroot()
    assert suite.get("failures") == "0"
    assert suite.find("testcase/failure") is None
    assert "WARN" in suite.findtext("testcase/system-out")
    assert suite.find("testcase/properties/property[@name='raw_status']").get("value") == "FAIL"
    assert generate_reports(tmp_path, recover=True) == 0
    assert result(tmp_path)["cases"][0] == actual


@pytest.mark.parametrize("score", ["0.99", "0.989999", "nan", "inf", "1.01", "invalid"])
def test_boundary_nonfinite_and_invalid_scores_remain_fail(tmp_path, score):
    make_run(tmp_path, scores=("0.995", score))
    assert generate_reports(tmp_path) == 1
    assert result(tmp_path)["cases"][0]["status"] == "FAIL"


@pytest.mark.parametrize("updates", [
    {"data_type": "fp16"}, {"data_type": "fp32"}, {"suite": "performance"},
    {"status": "ERROR"}, {"executed": False}, {"returncode": 139},
    {"test_config": {"rtol": 0.01, "atol": 0.001}},
])
def test_policy_only_applies_to_executed_int8_cosine_failures(tmp_path, updates):
    make_run(tmp_path, **updates)
    assert generate_reports(tmp_path) in (1, 2)
    assert result(tmp_path)["cases"][0]["status"] != "WARN"


@pytest.mark.parametrize("problem", ["missing", "unsafe", "truncated", "other_error", "not_implemented",
                                      "empty_stdout", "mismatched_summary"])
def test_incomplete_or_other_failure_evidence_is_never_downgraded(tmp_path, problem):
    case = make_run(tmp_path, scores=("0.995",) if problem == "truncated" else ("0.995", "0.996"))
    if problem == "missing":
        (tmp_path / case["stderr_log"]).unlink()
    elif problem == "unsafe":
        path = tmp_path / case["stderr_log"]
        path.rename(tmp_path.parent / "outside.stderr")
        path.symlink_to(tmp_path.parent / "outside.stderr")
    elif problem == "other_error":
        with (tmp_path / case["stderr_log"]).open("a") as stream:
            stream.write("[E:onnxruntime:Default, dataitem_request.cc:229 RunImpl] shape mismatch\n")
    elif problem == "not_implemented":
        case["metrics"].update(not_implemented=1, failed=1)
        save_case(tmp_path, case)
    elif problem == "empty_stdout":
        (tmp_path / case["stdout_log"]).write_text("")
    elif problem == "mismatched_summary":
        (tmp_path / case["stdout_log"]).write_text("Models: 1\nTotal test cases: 3\nSucceeded: 0\nFailed: 3\nNot implemented: 0\n")
    assert generate_reports(tmp_path) == 1
    assert result(tmp_path)["cases"][0]["status"] == "FAIL"


def test_repeat_failure_diagnostics_must_cover_each_requested_repeat(tmp_path):
    make_run(tmp_path, scores=("0.995", "0.996"), repeat=2)
    assert generate_reports(tmp_path) == 1
    make_run(tmp_path, scores=("0.995", "0.996", "0.995", "0.996"), repeat=2)
    assert generate_reports(tmp_path) == 0
    assert result(tmp_path)["cases"][0]["status"] == "WARN"


def test_concurrent_rounds_and_run_errors_keep_their_original_priority(tmp_path):
    case = make_run(tmp_path)
    case["test_config"].update(concurrency=2, repeat=2)
    second = copy.deepcopy(case["samples"][0])
    second.update(sample=2, stderr_log="logs/round2.stderr", stdout_log="logs/round2.stdout")
    (tmp_path / second["stderr_log"]).write_text((tmp_path / case["stderr_log"]).read_text())
    (tmp_path / second["stdout_log"]).write_text((tmp_path / case["stdout_log"]).read_text())
    case["samples"].append(second)
    case["metrics"].update(total=4, failed=4, rounds=2)
    write_json(tmp_path / "plan.json", {"cases": [dict(case, status="PENDING")]})
    save_case(tmp_path, case)
    assert generate_reports(tmp_path) == 0
    assert result(tmp_path)["cases"][0]["status"] == "WARN"
    with (tmp_path / second["stderr_log"]).open("a") as stream:
        stream.write("[E:onnxruntime:Default, dataitem_request.cc:229 RunImpl] int8:output=0:results differed, cosine similarity factor is 0.98.\n")
    assert generate_reports(tmp_path) == 1
    write_json(tmp_path / "run.json", {"errors": [{"message": "earlier export failed"}]})
    assert generate_reports(tmp_path) == 2


@pytest.mark.parametrize("error_kind", ["run", "export"])
def test_warning_never_clears_run_or_export_errors_on_recovery(tmp_path, monkeypatch, error_kind):
    from common import report
    make_run(tmp_path)
    if error_kind == "run":
        write_json(tmp_path / "run.json", {"errors": [{"message": "existing failure"}]})

    def fail_export(output, results):
        raise OSError("export unavailable")

    with monkeypatch.context() as patch:
        if error_kind == "export":
            patch.setattr(report, "write_metrics", fail_export)
        assert generate_reports(tmp_path) == 2
    assert generate_reports(tmp_path, recover=True) == 2
    assert result(tmp_path)["summary"]["warned"] == 1
    assert result(tmp_path)["summary"]["status"] == "ERROR"
