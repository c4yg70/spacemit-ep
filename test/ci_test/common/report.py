"""Persist case results and rebuild CI reports using only the standard library."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

if __package__:
    from .html_report import write_html
    from .report_policy import apply_report_policy
else:
    from html_report import write_html
    from report_policy import apply_report_policy


IDENTITY_FIELDS = (
    "case_key", "model_id", "model_path", "data_type", "suite", "config_id",
    "target", "test_config",
)
TERMINAL_STATES = {"PASS", "FAIL", "ERROR", "SKIP"}
REPORT_STATES = TERMINAL_STATES | {"WARN"}


def write_json(path, data):
    """Replace a JSON file atomically, retaining its previous value on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix="." + path.name + ".", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _case_path(output, key):
    if not isinstance(key, str) or not key or key in {".", ".."} or "/" in key or "\\" in key:
        raise ValueError("case_key must be a nonempty filename component")
    return Path(output) / "cases" / (key + ".json")


def save_case(output, case):
    """Write an independent snapshot of one case before aggregate reporting."""
    path = _case_path(output, case.get("case_key"))
    write_json(path, case)
    return path


def _reject_constant(value):
    raise ValueError("Invalid JSON constant: " + value)


def _read_object(path):
    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _error_case(planned, message, executed=False):
    return dict(planned, status="ERROR", message=message, metrics=None, executed=executed)


def _load_case(output, planned, recover):
    if planned.get("status") in ("SKIP", "ERROR"):
        return dict(planned), False
    prefix = "Recovery: " if recover else ""
    try:
        record = _read_object(_case_path(output, planned.get("case_key")))
    except (OSError, ValueError) as error:
        return _error_case(planned, prefix + "Missing or unreadable case result: " + str(error)), True

    executed = record.get("executed", False)
    status = record.get("status")
    if not isinstance(status, str) or status not in TERMINAL_STATES:
        return _error_case(
            planned, prefix + "Case has no terminal result (status: " + str(status) + ")",
            executed=executed is True,
        ), True
    if not isinstance(executed, bool) or not isinstance(record.get("metrics"), (dict, type(None))):
        return _error_case(planned, prefix + "Invalid case result fields"), True

    case = dict(planned)
    case.update(record)
    for field in IDENTITY_FIELDS:
        if field in planned:
            case[field] = planned[field]
    case["executed"] = executed
    case.setdefault("message", "")
    if status in {"SKIP", "ERROR"}:
        case["metrics"] = None
    return case, False


def _summarize(run, plan, cases):
    counts = {status: sum(case["status"] == status for case in cases) for status in REPORT_STATES}
    if run["errors"] or counts["ERROR"] or not cases:
        status = "ERROR"
    elif counts["FAIL"]:
        status = "FAIL"
    elif counts["WARN"]:
        status = "WARN"
    elif counts["SKIP"] == len(cases):
        status = "SKIPPED"
    else:
        status = "PASS"
    return {
        "planned": len(cases),
        "passed": counts["PASS"],
        "warned": counts["WARN"],
        "failed": counts["FAIL"],
        "errored": counts["ERROR"],
        "skipped": counts["SKIP"],
        "executed": sum(case.get("executed") is True for case in cases),
        "discovered": plan.get("discovered", len(cases)),
        "filtered_out": plan.get("filtered_out", 0),
        "status": status,
    }


def _error_message(error):
    if isinstance(error, dict):
        return str(error.get("message", json.dumps(error, ensure_ascii=False, sort_keys=True)))
    return str(error)


def _markdown(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def write_summary(output, results):
    """Write human-readable counts, every selected case, and run errors."""
    summary = results["summary"]
    lines = ["# CI results", "", "Status: **" + summary["status"] + "**", ""]
    lines.extend(["| Count | Value |", "| --- | ---: |"])
    lines.extend("| " + key + " | " + str(value) + " |" for key, value in summary.items() if key != "status")
    lines.extend([
        "", "| Case | Model | Configuration | Target | Status | Raw status | Message |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for case in results["cases"]:
        fields = (case.get(key, "") for key in (
            "case_key", "model_id", "config_id", "target", "status", "raw_status", "message",
        ))
        lines.append("| " + " | ".join(_markdown(value) for value in fields) + " |")
    if results["run"]["errors"]:
        lines.extend(["", "Run errors:", ""])
        lines.extend("- " + _markdown(_error_message(error)) for error in results["run"]["errors"])
    (Path(output) / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metrics(output, results):
    """Write one CSV row per selected case, leaving unavailable metrics blank."""
    metadata = list(IDENTITY_FIELDS) + ["status", "executed", "message", "raw_status", "raw_message", "warning"]
    names = sorted({
        name for case in results["cases"]
        if case["status"] in {"PASS", "FAIL", "WARN"}
        for name in (case.get("metrics") or {})
    })
    with (Path(output) / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata + ["metric." + name for name in names])
        writer.writeheader()
        for case in results["cases"]:
            row = {field: case.get(field, "") for field in metadata}
            row["test_config"] = json.dumps(case.get("test_config", {}), sort_keys=True, ensure_ascii=False)
            if "warning" in case:
                row["warning"] = json.dumps(case["warning"], sort_keys=True, ensure_ascii=False)
            metrics = (case.get("metrics") or {}) if case["status"] in {"PASS", "FAIL", "WARN"} else {}
            for name in names:
                value = metrics.get(name, "")
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, sort_keys=True, ensure_ascii=False)
                row["metric." + name] = value
            writer.writerow(row)


def write_junit(output, results):
    """Export case outcomes and separate synthetic cases for run-level errors."""
    summary = results["summary"]
    errors = results["run"]["errors"]
    suite = ET.Element("testsuite", {
        "name": str(results["run"].get("suite", "ci")),
        "tests": str(len(results["cases"]) + len(errors)),
        "failures": str(summary["failed"]),
        "errors": str(summary["errored"] + len(errors)),
        "skipped": str(summary["skipped"]),
    })
    for case in results["cases"]:
        node = ET.SubElement(suite, "testcase", {
            "classname": str(case.get("suite", "ci")) + "." + str(case.get("model_id", "")),
            "name": str(case.get("config_id", "")) + "[" + str(case.get("target", "")) + "]",
        })
        tag = {"FAIL": "failure", "ERROR": "error", "SKIP": "skipped"}.get(case["status"])
        if tag:
            message = str(case.get("message", ""))
            ET.SubElement(node, tag, {"message": message}).text = message
        if case["status"] == "WARN":
            properties = ET.SubElement(node, "properties")
            for key, value in (("report_status", "WARN"), ("raw_status", case["raw_status"])):
                ET.SubElement(properties, "property", {"name": key, "value": value})
            ET.SubElement(node, "system-out").text = "WARN: " + case["message"] + "\nRaw message: " + case["raw_message"]
    for index, error in enumerate(errors, 1):
        node = ET.SubElement(suite, "testcase", {"classname": "ci.run", "name": "run-error-" + str(index)})
        message = _error_message(error)
        ET.SubElement(node, "error", {"message": message}).text = message
    ET.indent(suite)
    ET.ElementTree(suite).write(Path(output) / "junit.xml", encoding="utf-8", xml_declaration=True)


def write_results(output, results):
    """Write the canonical aggregate snapshot."""
    write_json(Path(output) / "results.json", results)


def generate_reports(output, recover=False):
    """Rebuild reports from durable records and return the CI process exit code."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    try:
        run = _read_object(output / "run.json")
    except (OSError, ValueError) as error:
        run = {"errors": [{"stage": "load", "file": "run.json", "message": str(error)}]}
    if not isinstance(run.get("errors", []), list):
        run["errors"] = [{"stage": "load", "message": "run.json errors must be a list"}]
    run.setdefault("errors", [])
    try:
        plan = _read_object(output / "plan.json")
        if not isinstance(plan.get("cases"), list) or any(not isinstance(case, dict) for case in plan["cases"]):
            raise ValueError("plan.json cases must be a list of objects")
    except (OSError, ValueError) as error:
        run["errors"].append({"stage": "load", "file": "plan.json", "message": str(error)})
        plan = {"cases": []}
    if not plan["cases"]:
        run["errors"].append({"stage": "plan", "message": "No cases selected"})

    cases = []
    for planned in plan["cases"]:
        case, needs_recovery = _load_case(output, planned, recover)
        cases.append(case)
        if recover and needs_recovery:
            try:
                save_case(output, case)
            except (OSError, ValueError) as error:
                run["errors"].append({"stage": "recover", "case_key": case.get("case_key"), "message": str(error)})
        apply_report_policy(output, case)

    results = {"run": run, "summary": _summarize(run, plan, cases), "cases": cases}

    def persist_run():
        try:
            write_json(output / "run.json", run)
            return True
        except Exception as error:
            failure = {"stage": "persist", "file": "run.json", "message": str(error)}
            if failure not in run["errors"]:
                run["errors"].append(failure)
            results["summary"] = _summarize(run, plan, cases)
            print("run.json: " + str(error), file=sys.stderr)
            return False

    def export(name, writer):
        try:
            writer(output, results)
            return True
        except Exception as error:
            run["errors"].append({"stage": "export", "file": name, "message": str(error)})
            persist_run()
            results["summary"] = _summarize(run, plan, cases)
            print(name + ": " + str(error), file=sys.stderr)
            return False

    writers = (
        ("metrics.csv", write_metrics), ("summary.md", write_summary),
        ("junit.xml", write_junit), ("report.html", write_html), ("results.json", write_results),
    )
    persist_run()
    succeeded = {name: export(name, writer) for name, writer in writers}
    run_saved = persist_run()
    if not all(succeeded.values()) or not run_saved:
        # Refresh aggregates that preceded a later failure and retry the canonical snapshot.
        for name, writer in writers[1:]:
            if succeeded[name] or name == "results.json":
                export(name, writer)
    status = results["summary"]["status"]
    return 2 if status == "ERROR" else 1 if status == "FAIL" else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--recover", action="store_true", help="Persist errors for unfinished case records")
    args = parser.parse_args(argv)
    return generate_reports(args.output_dir, recover=args.recover)


if __name__ == "__main__":
    sys.exit(main())
