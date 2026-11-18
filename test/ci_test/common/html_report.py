"""Render portable model CI reports without runtime dependencies."""

from html import escape
import json
import math
from pathlib import Path, PurePosixPath
from string import Template
from urllib.parse import quote


STATUS_LABELS = {
    "PASS": "通过", "FAIL": "精度不匹配", "ERROR": "执行或报告错误",
    "SKIP": "跳过", "SKIPPED": "全部跳过", "WARN": "相似度警告",
}


def _text(value):
    return escape(str(value), quote=True)


def _badge(status):
    return '<span class="badge ' + _text(status.lower()) + '">' + _text(status) + " · " + STATUS_LABELS[status] + "</span>"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return '<span class="muted">—</span>'
    return f"{value:,.3f}"


def _json(value):
    return "<pre>" + _text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)) + "</pre>"


def _log_path(output, value):
    if not isinstance(value, str) or not value or any(char in value for char in ("\\", ":", "\x00")):
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    try:
        root = Path(output).resolve()
        path = root.joinpath(*relative.parts)
        if path.resolve().is_relative_to(root) and path.is_file():
            return path
    except (OSError, RuntimeError):
        pass
    return None


def _log_link(output, value, label):
    if _log_path(output, value) is None:
        return ""
    return '<a href="' + _text(quote(value, safe="/")) + '">' + _text(label) + "</a>"


def _failure_logs(output, case):
    if case.get("raw_status", case["status"]) not in {"FAIL", "ERROR"}:
        return ""
    parts = ["<h4>原始错误日志</h4>"]
    seen = set()
    for record in [*case.get("samples", []), case]:
        for field in ("stderr_log", "stdout_log"):
            value = record.get(field)
            if not isinstance(value, str) or not value or value in seen:
                continue
            seen.add(value)
            parts.append('<p class="sub">' + _text(value) + "</p>")
            path = _log_path(output, value)
            if path is None:
                parts.append('<p class="muted">日志不可用：文件缺失、不可读取或路径不安全。</p>')
                continue
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError as error:
                parts.append('<p class="muted">日志不可用：' + _text(error) + "</p>")
            else:
                parts.append('<pre class="error-log">' + _text(content) + "</pre>")
    if not seen:
        parts.append('<p class="muted">日志不可用：此用例未记录有效的原始日志路径。</p>')
    return "".join(parts)


def _details(output, case):
    parts = ["<details><summary>查看详情</summary>", "<p><strong>用例 ID</strong><br><code>",
             _text(case.get("case_key", "")), "</code></p><p><strong>模型路径</strong><br><code>",
             _text(case.get("model_path", "")), "</code></p><h4>测试配置</h4>",
             _json(case.get("test_config", {}))]
    if case.get("raw_status"):
        parts.extend(["<p><strong>原始结果：" + _text(case["raw_status"]) + "</strong><br>",
                      _text(case.get("raw_message", "")), "</p><h4>报告调整依据</h4>", _json(case["warning"])])
    if case["status"] in {"PASS", "FAIL", "WARN"} and case.get("metrics"):
        parts.extend(["<h4>汇总指标</h4>", _json(case["metrics"])])
    links = [_log_link(output, case.get(field), label)
             for field, label in (("stdout_log", "stdout"), ("stderr_log", "stderr"))]
    links = [link for link in links if link]
    if links:
        parts.append('<p class="log-links">原始日志：' + " · ".join(links) + "</p>")
    parts.append(_failure_logs(output, case))
    for sample in case.get("samples", []):
        parts.extend(["<h4>采样 / 轮次 " + _text(sample.get("sample", "")) + "</h4>"])
        links = [_log_link(output, sample.get(field), label)
                 for field, label in (("stdout_log", "stdout"), ("stderr_log", "stderr"))]
        parts.append('<p class="log-links">' + " · ".join(link for link in links if link) + "</p>")
        if case["status"] in {"PASS", "FAIL", "WARN"}:
            parts.append(_json(sample.get("metrics", {})))
    if case.get("command"):
        parts.extend(["<h4>执行命令</h4>", _json(case["command"])])
    parts.append("</details>")
    return "".join(parts)


def _row(output, case):
    config = case.get("test_config", {})
    metrics = (case.get("metrics") or {}) if case["status"] in {"PASS", "FAIL", "WARN"} else {}
    model = '<strong class="model">' + _text(case.get("model_id", "")) + '</strong><span class="sub">' + _text(str(case.get("data_type", "")).upper()) + "</span>"
    target = '<strong>' + _text(str(case.get("target", "")).upper()) + '</strong><span class="sub">' + _text(case.get("config_id", "")) + "</span>"
    threads = " / ".join(_text(config.get(field, "—")) for field in ("threads", "concurrency", "executors"))
    outcome = _badge(case["status"])
    if case.get("executed") is not True:
        outcome += '<span class="sub">未执行</span>'
    if case.get("message"):
        outcome += '<p class="reason">' + _text(case["message"]) + "</p>"
    cells = [model, target, threads, outcome]
    if case.get("suite") == "performance":
        cells.extend(_number(metrics.get(key)) for key in (
            "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "throughput_rps", "working_set_mib",
        ))
    else:
        counts = _text(metrics["succeeded"]) + " / " + _text(metrics["total"]) if "succeeded" in metrics and "total" in metrics else "—"
        comparison = "<strong>Cosine</strong>" if config.get("rtol") == config.get("atol") == "nan" else (
            '<span class="sub">rtol ' + _text(config.get("rtol", "—")) + "<br>atol " + _text(config.get("atol", "—")) + "</span>"
        )
        if "cosine" in config:
            comparison = "<strong>Cosine ≥ " + _text(config["cosine"]) + "</strong><br>或 " + comparison
        cells.extend([counts, comparison])
    cells.append(_details(output, case))
    attributes = {"case-key": case.get("case_key", ""), "status": case["status"],
                  "target": case.get("target", ""), "search": " ".join(str(case.get(key, "")) for key in (
                      "model_id", "case_key", "data_type", "message",
                  )).lower()}
    return '<tr class="case" ' + " ".join('data-' + key + '="' + _text(value) + '"' for key, value in attributes.items()) + ">" + "".join("<td>" + cell + "</td>" for cell in cells) + "</tr>"


def _section(output, cases, suite):
    performance = suite == "performance"
    title = "性能测试" if performance else "正确性测试"
    note = ("延迟、吞吐量取完整采样的中位数；工作集取采样峰值。PASS 表示测量完成，不判定性能回退。"
            if performance else "通过数据集 / 总数据集为 runner 原始统计；WARN 保留原始 FAIL 和数据集计数，非分类准确率。")
    headers = ["模型 / 类型", "平台 / 配置", "T / C / E", "结果"] + (
        ["平均延迟 (ms)", "P50 (ms)", "P95 (ms)", "吞吐量 (requests/s)", "工作集峰值 (MiB)"]
        if performance else ["数据集通过 / 总数", "精度判定"]
    ) + ["详情 / 日志"]
    return ('<section class="panel" id="' + suite + '"><div class="section-head"><h2>' + title + '</h2><span class="section-count">' + str(len(cases)) + ' 个用例</span></div><p class="section-note">' + note + '</p><div class="table-wrap"><table><thead><tr>'
            + "".join('<th scope="col">' + header + "</th>" for header in headers)
            + "</tr></thead><tbody>" + "".join(_row(output, case) for case in cases) + "</tbody></table></div></section>")


def write_html(output, results):
    """Export every selected case, with only escaped text and report-local links."""
    summary, run, cases = results["summary"], results["run"], results["cases"]
    status = summary["status"]
    conclusions = {
        "PASS": "所有已执行用例通过。", "FAIL": "存在模型输出不匹配，请查看失败用例与原始日志。",
        "ERROR": "存在执行、配置或报告错误，请查看错误原因。",
        "SKIPPED": "全部用例已跳过，未验证模型性能或正确性。",
        "WARN": "存在 INT8 相似度警告；符合 > 0.99 报告规则，原始 runner 结果仍为 FAIL。",
    }
    cards = "".join('<div class="stat ' + state.lower() + '"><span>' + label + " · " + state + "</span><strong>" + str(summary[key]) + "</strong></div>"
                    for state, label, key in (("PASS", "通过", "passed"), ("WARN", "警告", "warned"), ("FAIL", "失败", "failed"),
                                              ("ERROR", "错误", "errored"), ("SKIP", "跳过", "skipped")))
    sections = "".join(_section(output, selected, suite) for suite in ("accuracy", "performance")
                       if (selected := [case for case in cases if case.get("suite") == suite]))
    errors = ""
    if run.get("errors"):
        errors = '<section class="panel run-errors"><h2>运行错误</h2><ul>' + "".join(
            "<li>" + _text(error.get("message", json.dumps(error, ensure_ascii=False)) if isinstance(error, dict) else error) + "</li>"
            for error in run["errors"]
        ) + "</ul></section>"
    metadata = {key: run[key] for key in (
        "run_id", "suite", "started_at", "finished_at", "case_filters", "targets",
        "cases_sha256", "case_files", "devices",
    ) if key in run}
    context = "选中 " + str(summary["planned"]) + " · 已执行 " + str(summary["executed"]) + " · 跳过 " + str(summary["skipped"]) + " · 过滤排除 " + str(summary["filtered_out"])
    if not summary["executed"]:
        context += " · 未执行任何测试"
    template = Template(Path(__file__).with_name("report_template.html").read_text(encoding="utf-8"))
    html = template.substitute(
        status=_text(status), badge=_badge(status), conclusion=conclusions[status], cards=cards,
        run_id=_text(run.get("run_id", "未记录运行 ID")),
        time=_text(run.get("started_at", "未记录开始时间")),
        context=_text(context),
        sections=sections, errors=errors, metadata=_json(metadata),
    )
    (Path(output) / "report.html").write_text(html, encoding="utf-8")
