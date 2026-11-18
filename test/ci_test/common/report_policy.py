"""Derive nonfatal INT8 cosine warnings without changing raw runner results."""

import math
from pathlib import Path, PurePosixPath
import re


_COUNTS = ("total", "succeeded", "failed", "not_implemented")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_COSINE = re.compile(r":output=.+:results differed, cosine similarity factor is (.+)\.$")
_NATIVE_COSINE = re.compile(r"FAIL (.+): output .+: element [0-9]+: .+; cosine=(\S+) < threshold=(\S+)")
_THRESHOLD = 0.99


def _valid_counts(metrics):
    return (
        isinstance(metrics, dict) and metrics.get("models") == 1
        and all(type(metrics.get(key)) is int and metrics[key] >= 0 for key in _COUNTS)
        and metrics["total"] > 0 and metrics["not_implemented"] == 0
        and metrics["succeeded"] + metrics["failed"] == metrics["total"]
    )


def _read_log(output, value):
    if not isinstance(value, str) or not value or any(char in value for char in ("\\", ":", "\x00")):
        raise ValueError("invalid log path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("log path escapes the report")
    root = Path(output).resolve()
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("log symlink escapes the report")
    return path.read_text(encoding="utf-8")


def _sample_scores(output, sample, repeats, threshold=None):
    metrics = sample.get("metrics")
    if not _valid_counts(metrics):
        return None
    text = _ANSI.sub("", "\n".join(
        _read_log(output, sample.get(field)) for field in ("stdout_log", "stderr_log")
    ))
    for label, key in (("Models", "models"), ("Total test cases", "total"), ("Succeeded", "succeeded"),
                       ("Failed", "failed"), ("Not implemented", "not_implemented")):
        values = re.findall(r"^\s*" + label + r":\s*([0-9]+)\s*$", text, re.MULTILINE)
        if not values or int(values[-1]) != metrics[key]:
            return None
    scores = []
    datasets = set()
    for line in text.splitlines():
        line = line.strip()
        if threshold is not None and line.startswith("FAIL "):
            match = _NATIVE_COSINE.fullmatch(line)
            if match is None or float(match[3]) != threshold or match[1] in datasets:
                return None
            score = float(match[2])
            if not math.isfinite(score) or not _THRESHOLD < score < threshold:
                return None
            scores.append(score)
            datasets.add(match[1])
        elif "cosine similarity factor is " in line:
            match = _COSINE.search(line)
            if match is None or threshold is not None:
                return None
            score = float(match[1])
            if not math.isfinite(score) or not _THRESHOLD < score <= 1:
                return None
            scores.append(score)
        elif line.startswith(("FAIL ", "ERROR:", "NOT IMPLEMENTED ")):
            return None
        elif re.search(r"\[(?:E|F):", line) and not re.search(
            r"CalculateAndLogStats\].*: result differs\. Dataset:", line,
        ):
            return None
    if len(scores) != metrics["failed"] * repeats:
        return None
    return scores


def apply_report_policy(output, case):
    """Annotate only fully evidenced cosine FAIL cases; missing proof keeps FAIL."""
    config = case.get("test_config", {})
    threshold = config.get("cosine")
    if "cosine" in config:
        if type(threshold) not in (int, float) or not -1 <= threshold <= 1 or case.get("returncode") != 1:
            return
    elif config.get("rtol") != "nan" or config.get("atol") != "nan":
        return
    if (
        case.get("status") != "FAIL" or case.get("suite") != "accuracy"
        or str(case.get("data_type", "")).lower() != "int8"
        or case.get("executed") is not True or case.get("returncode") not in (0, 1, 255)
        or not _valid_counts(case.get("metrics")) or not case["metrics"]["failed"]
    ):
        return
    samples = case.get("samples") or [case]
    repeats = config.get("repeat", 1) if config.get("concurrency", 1) == 1 else 1
    if not isinstance(samples, list) or type(repeats) is not int or repeats <= 0:
        return
    if threshold is not None:
        # The native runner stops this dataset at its first mismatch, even with -r > 1.
        repeats = 1
    scores = []
    totals = dict.fromkeys(_COUNTS, 0)
    try:
        for sample in samples:
            if not isinstance(sample, dict):
                return
            values = _sample_scores(output, sample, repeats, threshold)
            if values is None:
                return
            scores.extend(values)
            for key in _COUNTS:
                totals[key] += sample["metrics"][key]
    except (OSError, ValueError, RuntimeError):
        return
    if not scores or any(case["metrics"][key] != value for key, value in totals.items()):
        return
    minimum = min(scores)
    case.update(
        raw_status="FAIL", raw_message=case.get("message", ""), status="WARN",
        message=f"INT8 cosine > {_THRESHOLD} (minimum logged failure: {minimum:g}); runner result remains FAIL",
        warning={"policy": "int8_cosine", "threshold": _THRESHOLD,
                 "min_cosine_similarity": minimum, "observations": len(scores)},
    )
