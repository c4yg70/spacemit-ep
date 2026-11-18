"""Durable reports must retain every selected case, including incomplete work."""

import csv
from html import escape
from html.parser import HTMLParser
import importlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

def load_report():
    try:
        return importlib.import_module("common.report")
    except ModuleNotFoundError:
        pytest.fail("The durable reporting API is not implemented")


def make_case(key="model--default", **updates):
    case = {
        "case_key": key,
        "model_id": "model",
        "model_path": "models/model.onnx",
        "data_type": "fp32",
        "suite": "accuracy",
        "config_id": "default",
        "target": "k1",
        "test_config": {"num_threads": 1},
        "status": "PENDING",
        "message": "",
        "metrics": None,
        "executed": False,
    }
    case.update(updates)
    return case


def prepare_run(output, cases, errors=None, discovered=None, filtered_out=0):
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(
        json.dumps({"suite": "accuracy", "errors": errors or []}), encoding="utf-8"
    )
    (output / "plan.json").write_text(
        json.dumps(
            {
                "cases": cases,
                "discovered": len(cases) if discovered is None else discovered,
                "filtered_out": filtered_out,
            }
        ),
        encoding="utf-8",
    )


def read_results(output):
    return json.loads((output / "results.json").read_text(encoding="utf-8"))


def test_failure_error_and_skip_rows_remain_in_all_reports(tmp_path):
    report = load_report()
    plans = [make_case(key) for key in ("pass", "fail", "error", "skip")]
    plans[-1].update(status="SKIP", message="disabled configuration")
    prepare_run(tmp_path, plans, discovered=6, filtered_out=2)
    report.save_case(
        tmp_path,
        dict(plans[0], status="PASS", executed=True, metrics={"cosine": 1.0}),
    )
    report.save_case(
        tmp_path,
        dict(
            plans[1],
            status="FAIL",
            message="accuracy threshold failed",
            executed=True,
            metrics={"cosine": 0.8},
        ),
    )
    report.save_case(
        tmp_path,
        dict(plans[2], status="ERROR", message="transport failed", executed=False),
    )

    assert report.generate_reports(tmp_path) == 2

    results = read_results(tmp_path)
    assert results["summary"] == {
        "planned": 4,
        "passed": 1,
        "warned": 0,
        "failed": 1,
        "errored": 1,
        "skipped": 1,
        "executed": 2,
        "discovered": 6,
        "filtered_out": 2,
        "status": "ERROR",
    }
    with (tmp_path / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["case_key"] for row in rows] == ["pass", "fail", "error", "skip"]
    assert rows[1]["metric.cosine"] == "0.8"
    assert [row["metric.cosine"] for row in rows[2:]] == ["", ""]
    assert "accuracy threshold failed" in rows[1]["message"]
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "ERROR" in summary
    assert all(key in summary for key in ("pass", "fail", "error", "skip"))
    junit = ET.parse(tmp_path / "junit.xml").getroot()
    assert junit.attrib["tests"] == "4"
    assert junit.attrib["failures"] == "1"
    assert junit.attrib["errors"] == "1"
    assert junit.attrib["skipped"] == "1"


@pytest.mark.parametrize(
    ("statuses", "exit_code", "summary_status"),
    [(["PASS"], 0, "PASS"), (["PASS", "FAIL"], 1, "FAIL"), (["SKIP"], 0, "SKIPPED")],
)
def test_exit_status_distinguishes_failure_from_all_skipped(
    tmp_path, statuses, exit_code, summary_status
):
    report = load_report()
    cases = [make_case(str(index), status=status) for index, status in enumerate(statuses)]
    prepare_run(tmp_path, cases)
    for case in cases:
        if case["status"] != "SKIP":
            report.save_case(tmp_path, dict(case, executed=True))

    assert report.generate_reports(tmp_path) == exit_code
    assert read_results(tmp_path)["summary"]["status"] == summary_status
    if summary_status == "SKIPPED":
        assert "PASS" not in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_empty_selection_is_an_error_without_fabricating_a_selected_case(tmp_path):
    report = load_report()
    prepare_run(tmp_path, [], discovered=2, filtered_out=2)

    assert report.generate_reports(tmp_path) == 2

    results = read_results(tmp_path)
    assert results["cases"] == []
    assert results["summary"]["planned"] == 0
    assert results["summary"]["errored"] == 0
    assert results["summary"]["status"] == "ERROR"
    assert results["run"]["errors"]
    assert ET.parse(tmp_path / "junit.xml").find("testcase/error") is not None


@pytest.mark.parametrize("run_error", ["connection failed", {"message": "connection failed"}])
def test_run_errors_are_visible_in_junit_without_changing_case_counts(tmp_path, run_error):
    report = load_report()
    case = make_case(status="SKIP", message="disabled")
    prepare_run(tmp_path, [case], errors=[run_error])

    assert report.generate_reports(tmp_path) == 2

    results = read_results(tmp_path)
    assert results["summary"]["planned"] == results["summary"]["skipped"] == 1
    assert results["summary"]["errored"] == 0
    junit = ET.parse(tmp_path / "junit.xml").getroot()
    assert junit.attrib["tests"] == "2"
    assert junit.attrib["errors"] == "1"
    assert "connection failed" in junit.find("testcase/error").attrib["message"]


@pytest.mark.parametrize("state", [None, "PENDING", "RUNNING", "CORRUPT", "INVALID"])
def test_recovery_marks_each_unfinished_or_corrupt_case_as_error(tmp_path, state):
    report = load_report()
    case = make_case()
    prepare_run(tmp_path, [case])
    if state == "CORRUPT":
        (tmp_path / "cases").mkdir()
        (tmp_path / "cases" / (case["case_key"] + ".json")).write_text(
            "{partial", encoding="utf-8"
        )
    elif state is not None:
        report.save_case(tmp_path, dict(case, status=state, executed=state == "RUNNING"))

    assert report.generate_reports(tmp_path, recover=True) == 2

    results = read_results(tmp_path)
    recovered = results["cases"][0]
    assert recovered["status"] == "ERROR"
    assert recovered["message"]
    assert recovered["model_id"] == case["model_id"]
    assert results["summary"]["planned"] == results["summary"]["errored"] == 1
    persisted = json.loads(
        (tmp_path / "cases" / (case["case_key"] + ".json")).read_text(encoding="utf-8")
    )
    assert persisted["status"] == "ERROR"


def test_missing_result_is_not_reported_as_pass_without_recovery(tmp_path):
    report = load_report()
    prepare_run(tmp_path, [make_case()])

    assert report.generate_reports(tmp_path) == 2
    assert read_results(tmp_path)["cases"][0]["status"] == "ERROR"


@pytest.mark.parametrize(
    "payload",
    [
        '[]',
        '{"status": [], "metrics": null, "executed": false}',
        '{"status": {}, "metrics": null, "executed": false}',
        '{"status": "PASS", "metrics": [], "executed": true}',
        '{"status": "PASS", "metrics": null, "executed": 1}',
        '{"status": "PASS", "metrics": {"latency": NaN}, "executed": true}',
    ],
)
def test_structurally_corrupt_record_does_not_hide_the_next_valid_case(tmp_path, payload):
    report = load_report()
    bad, good = make_case("bad"), make_case("good")
    prepare_run(tmp_path, [bad, good])
    report.save_case(tmp_path, dict(good, status="PASS", executed=True))
    (tmp_path / "cases" / "bad.json").write_text(payload, encoding="utf-8")

    assert report.generate_reports(tmp_path, recover=True) == 2

    results = read_results(tmp_path)
    assert [case["status"] for case in results["cases"]] == ["ERROR", "PASS"]
    assert results["summary"]["planned"] == 2
    assert results["summary"]["errored"] == results["summary"]["passed"] == 1


def test_plan_identity_and_skip_override_stale_case_records(tmp_path):
    report = load_report()
    planned = make_case("selected")
    skipped = make_case("disabled", status="SKIP", message="explicitly disabled")
    prepare_run(tmp_path, [planned, skipped])
    report.save_case(
        tmp_path,
        dict(
            planned,
            model_id="other-model",
            model_path="other.onnx",
            config_id="other-config",
            target="k3",
            test_config={"num_threads": 99},
            status="PASS",
            executed=True,
        ),
    )
    report.save_case(tmp_path, dict(skipped, status="PASS", metrics={"cosine": 1.0}))

    assert report.generate_reports(tmp_path) == 0

    actual, actual_skip = read_results(tmp_path)["cases"]
    for key in (
        "case_key", "model_id", "model_path", "data_type", "suite", "config_id", "target",
        "test_config",
    ):
        assert actual[key] == planned[key]
    assert actual_skip == skipped


def test_planning_errors_survive_without_case_result(tmp_path):
    report = load_report()
    case = make_case(status="ERROR", message="invalid thread count")
    prepare_run(tmp_path, [case])

    assert report.generate_reports(tmp_path) == 2
    assert read_results(tmp_path)["cases"] == [case]


def test_failed_export_does_not_prevent_other_reports_or_hide_error(tmp_path, monkeypatch):
    report = load_report()
    case = make_case(status="SKIP", message="disabled")
    prepare_run(tmp_path, [case])

    def fail_metrics(output, results):
        raise OSError("disk error writing metrics")

    monkeypatch.setattr(report, "write_metrics", fail_metrics)

    assert report.generate_reports(tmp_path) == 2

    results = read_results(tmp_path)
    assert results["summary"]["status"] == "ERROR"
    assert any("disk error writing metrics" in str(error) for error in results["run"]["errors"])
    assert (tmp_path / "summary.md").is_file()
    assert "ERROR" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert ET.parse(tmp_path / "junit.xml").find("testcase/error") is not None


@pytest.mark.parametrize(
    ("writer_name", "filename"),
    [("write_summary", "summary.md"), ("write_junit", "junit.xml"),
     ("write_html", "report.html"), ("write_results", "results.json")],
)
def test_each_writer_failure_leaves_other_exports_available(
    tmp_path, monkeypatch, capsys, writer_name, filename
):
    report = load_report()
    prepare_run(tmp_path, [make_case(status="SKIP", message="disabled")])

    def fail_export(output, results):
        raise OSError("unwritable " + filename)

    monkeypatch.setattr(report, writer_name, fail_export)

    assert report.generate_reports(tmp_path) == 2

    for other in ("results.json", "summary.md", "metrics.csv", "junit.xml", "report.html"):
        if other != filename:
            assert (tmp_path / other).is_file()
    assert filename in capsys.readouterr().err
    if filename != "results.json":
        assert read_results(tmp_path)["summary"]["status"] == "ERROR"
    if filename == "results.json":
        assert "ERROR" in (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert ET.parse(tmp_path / "junit.xml").find("testcase/error") is not None
        assert 'data-overall-status="ERROR"' in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_final_results_update_retries_after_export_failure(tmp_path, monkeypatch):
    report = load_report()
    prepare_run(tmp_path, [make_case(status="SKIP", message="disabled")])
    original_writer = report.write_results
    attempts = []

    def write_after_initial_failure(output, results):
        attempts.append(None)
        if len(attempts) == 1:
            raise OSError("initial aggregate write failed")
        original_writer(output, results)

    monkeypatch.setattr(report, "write_results", write_after_initial_failure)

    assert report.generate_reports(tmp_path) == 2

    assert len(attempts) == 2
    assert read_results(tmp_path)["summary"]["status"] == "ERROR"
    assert any(
        "initial aggregate write failed" in str(error)
        for error in read_results(tmp_path)["run"]["errors"]
    )


@pytest.mark.parametrize("case_status", ["PASS", "SKIP"])
@pytest.mark.parametrize("writer_name", ["write_metrics", "write_summary", "write_junit", "write_html", "write_results"])
def test_recovery_preserves_an_earlier_export_error(
    tmp_path, monkeypatch, case_status, writer_name
):
    report = load_report()
    case = make_case(status=case_status, executed=case_status == "PASS")
    prepare_run(tmp_path, [case])
    if case_status == "PASS":
        report.save_case(tmp_path, case)
    original_writer = getattr(report, writer_name)
    attempts = []

    def fail_once(output, results):
        attempts.append(None)
        if len(attempts) == 1:
            raise OSError("earlier export failure")
        return original_writer(output, results)

    with monkeypatch.context() as patch:
        patch.setattr(report, writer_name, fail_once)
        assert report.generate_reports(tmp_path) == 2

    assert report.generate_reports(tmp_path, recover=True) == 2

    persisted_run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert any("earlier export failure" in str(error) for error in persisted_run["errors"])
    assert read_results(tmp_path)["summary"]["status"] == "ERROR"
    assert ET.parse(tmp_path / "junit.xml").find("testcase/error") is not None


def test_planning_errors_remain_after_a_repaired_plan_is_recovered(tmp_path):
    report = load_report()
    prepare_run(tmp_path, [])

    assert report.generate_reports(tmp_path) == 2
    (tmp_path / "plan.json").write_text(
        json.dumps({"cases": [make_case(status="SKIP")], "discovered": 1, "filtered_out": 0}),
        encoding="utf-8",
    )
    assert report.generate_reports(tmp_path, recover=True) == 2

    persisted_run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert any("No cases selected" in str(error) for error in persisted_run["errors"])


def test_run_persistence_failure_keeps_other_reports_available(tmp_path, monkeypatch):
    report = load_report()
    prepare_run(tmp_path, [make_case(status="SKIP")])
    original_write_json = report.write_json

    def fail_run_write(path, data):
        if Path(path).name == "run.json":
            raise OSError("cannot persist run errors")
        return original_write_json(path, data)

    def fail_metrics(output, results):
        raise OSError("cannot export metrics")

    monkeypatch.setattr(report, "write_json", fail_run_write)
    monkeypatch.setattr(report, "write_metrics", fail_metrics)

    assert report.generate_reports(tmp_path) == 2

    results = read_results(tmp_path)
    assert results["summary"]["status"] == "ERROR"
    assert any("cannot persist run errors" in str(error) for error in results["run"]["errors"])
    assert any("cannot export metrics" in str(error) for error in results["run"]["errors"])
    assert (tmp_path / "summary.md").is_file()
    assert ET.parse(tmp_path / "junit.xml").find("testcase/error") is not None


def test_xml_escaping_preserves_case_identity_and_messages(tmp_path):
    report = load_report()
    case = make_case("xml-case", model_id='a<&"model', config_id='cfg<&"name')
    prepare_run(tmp_path, [case])
    message = 'expected <value> & "quoted" actual'
    report.save_case(tmp_path, dict(case, status="FAIL", message=message, executed=True))

    assert report.generate_reports(tmp_path) == 1

    testcase = ET.parse(tmp_path / "junit.xml").find("testcase")
    assert case["model_id"] in testcase.attrib["classname"]
    assert case["config_id"] in testcase.attrib["name"]
    assert testcase.find("failure").attrib["message"] == message


def test_atomic_json_replacement_keeps_previous_record_on_serialization_failure(tmp_path):
    report = load_report()
    path = tmp_path / "cases" / "case.json"
    report.write_json(path, {"status": "PENDING"})

    with pytest.raises(TypeError):
        report.write_json(path, {"unserializable": object()})

    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "PENDING"}
    assert list(path.parent.iterdir()) == [path]
    report.write_json(path, {"status": "PASS"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "PASS"}


def test_case_save_is_a_snapshot_and_rejects_path_traversal(tmp_path):
    report = load_report()
    case = make_case()
    report.save_case(tmp_path, case)
    case["test_config"]["num_threads"] = 99

    saved = json.loads((tmp_path / "cases" / "model--default.json").read_text(encoding="utf-8"))
    assert saved["test_config"] == {"num_threads": 1}
    with pytest.raises(ValueError):
        report.save_case(tmp_path, make_case("../escape"))
    assert not (tmp_path / "escape.json").exists()


def test_recovery_cli_works_without_loading_runtime_dependencies(tmp_path):
    report = load_report()
    prepare_run(tmp_path, [make_case()])

    completed = subprocess.run(
        [sys.executable, str(Path(report.__file__)), "--output-dir", str(tmp_path), "--recover"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2, completed.stderr
    assert read_results(tmp_path)["cases"][0]["status"] == "ERROR"
    assert 'data-overall-status="ERROR"' in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_html_preserves_every_outcome_and_separates_accuracy_from_performance(tmp_path):
    report = load_report()
    cases = [
        make_case("accurate", status="PASS", executed=True,
                  test_config={"threads": 4, "concurrency": 1, "executors": 1, "rtol": 0.01, "atol": 0.001},
                  metrics={"total": 3, "succeeded": 3, "failed": 0, "not_implemented": 0}),
        make_case("fast", suite="performance", status="PASS", executed=True,
                  metrics={"avg_latency_ms": 1.2345, "p50_latency_ms": 1.1,
                           "p95_latency_ms": 1.8, "throughput_rps": 810.045, "working_set_mib": 32.5}),
        make_case("mismatch", status="FAIL", executed=True, message="output differs",
                  metrics={"total": 3, "succeeded": 2, "failed": 1, "not_implemented": 0}),
        make_case("broken", suite="performance", status="ERROR", message="device unavailable",
                  metrics={"avg_latency_ms": 999999.9}),
        make_case("disabled", suite="performance", status="SKIP", message="golden pending"),
    ]
    prepare_run(tmp_path, cases, discovered=12, filtered_out=7)
    for case in cases:
        report.save_case(tmp_path, case)

    assert report.generate_reports(tmp_path) == 2

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'data-overall-status="ERROR"' in html
    assert html.count('class="case"') == 5
    for case in cases:
        assert 'data-case-key="' + case["case_key"] + '"' in html
        assert case["message"] in html
    assert 'id="accuracy"' in html and 'id="performance"' in html
    for value in ("3 / 3", "2 / 3", "1.234", "810.045", "32.500", "平均延迟 (ms)", "吞吐量 (requests/s)", "工作集峰值 (MiB)"):
        assert value in html
    assert "999999.9" not in html
    assert "不判定性能回退" in html
    assert "过滤排除 7" in html


def test_html_escapes_model_messages_and_configuration_without_external_resources(tmp_path):
    report = load_report()
    payload = '</script><img src=x onerror="alert(1)">'
    case = make_case("escape", status="SKIP", model_id=payload,
                     message=payload, test_config={"label": payload})
    prepare_run(tmp_path, [case], errors=[{"message": payload}])
    report.generate_reports(tmp_path)

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert payload not in html
    assert "&lt;/script&gt;&lt;img" in html
    assert '<html lang="zh-CN">' in html
    assert '<script src=' not in html and '<link ' not in html
    assert 'href="results.json"' in html


def test_html_status_filter_offers_every_case_outcome(tmp_path):
    report = load_report()
    prepare_run(tmp_path, [make_case(status="SKIP")])
    report.generate_reports(tmp_path)

    class StatusOptions(HTMLParser):
        def __init__(self):
            super().__init__()
            self.in_status = False
            self.in_option = False
            self.options = []

        def handle_starttag(self, tag, attrs):
            if tag == "select":
                self.in_status = dict(attrs).get("id") == "status"
            if tag == "option":
                self.in_option = True

        def handle_endtag(self, tag):
            if tag == "select":
                self.in_status = False
            if tag == "option":
                self.in_option = False

        def handle_data(self, data):
            if self.in_status and self.in_option:
                self.options.append(data)

    parser = StatusOptions()
    parser.feed((tmp_path / "report.html").read_text(encoding="utf-8"))
    assert parser.options == ["全部结果", "PASS", "WARN", "FAIL", "ERROR", "SKIP"]


def test_html_recovery_escapes_untrusted_plan_metadata(tmp_path):
    report = load_report()
    payload = '<img src=x onerror="alert(1)">'
    prepare_run(tmp_path, [make_case(status="SKIP")], filtered_out=payload)

    assert report.generate_reports(tmp_path, recover=True) == 0

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert payload not in html
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html


@pytest.mark.parametrize("unsafe", ["../secret.log", "/etc/passwd", "javascript:alert(1)",
                                    "https://example.com/log", "logs/../../secret.log", "logs\\secret.log"])
def test_html_does_not_turn_untrusted_log_paths_into_links(tmp_path, unsafe):
    report = load_report()
    case = make_case(status="PASS", executed=True, stdout_log=unsafe)
    prepare_run(tmp_path, [case])
    report.save_case(tmp_path, case)
    report.generate_reports(tmp_path)

    assert 'href="' + unsafe + '"' not in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_html_links_all_existing_sample_logs_but_not_missing_or_escaping_symlinks(tmp_path):
    report = load_report()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "sample 1.out").write_text("sample one")
    (logs / "sample2.out").write_text("sample two")
    (logs / "escape.out").symlink_to(tmp_path.parent / "outside.log")
    case = make_case(status="PASS", executed=True, stdout_log="logs/missing.out",
                     stderr_log="logs/escape.out", samples=[
                         {"sample": 1, "stdout_log": "logs/sample 1.out", "metrics": {}},
                         {"sample": 2, "stdout_log": "logs/sample2.out", "metrics": {}},
                     ])
    prepare_run(tmp_path, [case])
    report.save_case(tmp_path, case)
    report.generate_reports(tmp_path)

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'href="logs/sample%201.out"' in html
    assert 'href="logs/sample2.out"' in html
    assert 'href="logs/missing.out"' not in html
    assert 'href="logs/escape.out"' not in html


@pytest.mark.parametrize("cases,expected", [([], "ERROR"), ([make_case(status="SKIP")], "SKIPPED")])
def test_html_does_not_present_zero_execution_as_a_passing_run(tmp_path, cases, expected):
    report = load_report()
    prepare_run(tmp_path, cases)
    report.generate_reports(tmp_path)

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert 'data-overall-status="' + expected + '"' in html
    assert "未执行" in html


@pytest.mark.parametrize("status,exit_code", [("FAIL", 1), ("ERROR", 2)])
@pytest.mark.parametrize("has_samples", [False, True])
def test_html_failed_case_embeds_complete_escaped_logs_once_after_recovery(tmp_path, status, exit_code, has_samples):
    report = load_report()
    logs = tmp_path / "logs"
    logs.mkdir()
    raw_error = 'expected <tensor> & actual\n<script>alert("log")</script>\n' + "x" * 20000 + "\nEND_OF_ERROR_LOG\n"
    raw_output = "原始输出\nSucceeded: 0\nFailed: 1\n"
    (logs / "failed.stderr").write_text(raw_error, encoding="utf-8")
    (logs / "failed.stdout").write_text(raw_output, encoding="utf-8")
    failed = make_case("failure", status=status, executed=True,
                       stderr_log="logs/failed.stderr", stdout_log="logs/failed.stdout",
                       samples=[{"sample": 1, "stderr_log": "logs/failed.stderr",
                                 "stdout_log": "logs/failed.stdout", "metrics": {}}] if has_samples else [])
    passed = make_case("following", status="PASS", executed=True)
    prepare_run(tmp_path, [failed, passed])
    report.save_case(tmp_path, failed)
    report.save_case(tmp_path, passed)

    assert report.generate_reports(tmp_path, recover=True) == exit_code

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.count(escape(raw_error)) == 1
    assert html.count(escape(raw_output)) == 1
    assert '<script>alert("log")</script>' not in html
    assert html.count('class="error-log"') == 2
    assert 'href="logs/failed.stderr"' in html
    assert html.count('class="case"') == 2


@pytest.mark.parametrize("condition", ["missing", "unreadable", "unsafe", "invalid"])
@pytest.mark.parametrize("status,exit_code,count_key", [("FAIL", 1, "failed"), ("ERROR", 2, "errored")])
def test_failed_case_log_unavailability_does_not_suppress_reports(tmp_path, monkeypatch, condition, status, exit_code, count_key):
    report = load_report()
    logs = tmp_path / "logs"
    logs.mkdir()
    path = logs / "failed.stderr"
    if condition == "unsafe":
        outside = tmp_path.parent / "outside.stderr"
        outside.write_text("DO_NOT_EMBED_OUTSIDE_CONTENT")
        path.symlink_to(outside)
    elif condition == "unreadable":
        path.write_text("DO_NOT_EMBED_UNREADABLE_CONTENT")
        original_read = Path.read_text

        def read_text(candidate, *args, **kwargs):
            if candidate == path:
                raise PermissionError("log permission denied")
            return original_read(candidate, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)
    log_path = ["logs/failed.stderr"] if condition == "invalid" else "logs/failed.stderr"
    case = make_case(status=status, executed=True, stderr_log=log_path)
    prepare_run(tmp_path, [case])
    report.save_case(tmp_path, case)

    assert report.generate_reports(tmp_path) == exit_code

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "日志不可用" in html
    assert "DO_NOT_EMBED" not in html
    assert read_results(tmp_path)["summary"][count_key] == 1
    assert (tmp_path / "junit.xml").is_file()


def test_accuracy_html_names_cosine_comparison_instead_of_numeric_tolerances(tmp_path):
    report = load_report()
    case = make_case(status="SKIP", test_config={"rtol": "nan", "atol": "nan"})
    prepare_run(tmp_path, [case])

    assert report.generate_reports(tmp_path) == 0

    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Cosine" in html
    assert "rtol nan" not in html


@pytest.mark.parametrize("threshold", [0, 0.999, 0.9999])
def test_accuracy_report_keeps_the_cosine_threshold_and_or_rule(tmp_path, threshold):
    report = load_report()
    case = make_case(status="SKIP", test_config={"rtol": 0, "atol": 0, "cosine": threshold})
    prepare_run(tmp_path, [case])
    assert report.generate_reports(tmp_path) == 0
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert f"Cosine ≥ {threshold}" in html
    assert "或" in html and "rtol 0" in html and "atol 0" in html
    assert read_results(tmp_path)["cases"][0]["test_config"]["cosine"] == threshold
    with (tmp_path / "metrics.csv").open(newline="") as stream:
        assert json.loads(next(csv.DictReader(stream))["test_config"])["cosine"] == threshold
