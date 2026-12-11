# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

"""Load explicit model test cases without expanding parameter combinations."""

import fnmatch
import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re


class ConfigError(ValueError):
    """The configuration cannot produce an unambiguous test plan."""


_SUITES = ("accuracy", "performance")
_TARGETS = ("k1", "k3", "k3-x100")
_BACKENDS = ("ort_default", "epc_tile", "epc_mlir")
_EPC_BACKENDS = ("epc_tile", "epc_mlir")
_MODEL_FIELDS = {"model_path", "data_type", "skip", "skip_reason", *_SUITES}
_COMMON_FIELDS = {
    "id", "backend", "bundle_path", "target", "threads", "concurrency", "executors", "timeout_seconds",
    "tags", "skip", "skip_reason", "input_shapes",
}
_SUITE_FIELDS = {
    "accuracy": {"data_path", "rtol", "atol", "cosine", "repeat"},
    "performance": {"mode", "iterations", "duration_seconds", "samples", "use_dataset_inputs"},
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"non-finite JSON number: {value}")
    return number


def _identifier(value, field):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)
        or "__" in value
    ):
        raise ConfigError(f"{field} must be a filename-safe identifier without '__'")


def _fields(value, allowed, required, context):
    unknown = value.keys() - allowed
    missing = required - value.keys()
    if unknown:
        raise ConfigError(f"{context} has unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ConfigError(f"{context} missing required fields: {', '.join(sorted(missing))}")


def _relative_path(value, field):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"{field} must be a nonempty relative path")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.drive
        or windows.root
        or ".." in posix.parts
        or ".." in windows.parts
        or not posix.parts
    ):
        raise ConfigError(f"{field} must be relative without parent traversal")


def _skip_fields(value, context):
    if "skip" in value and not isinstance(value["skip"], bool):
        raise ConfigError(f"{context}.skip must be boolean")
    if "skip_reason" in value and not isinstance(value["skip_reason"], str):
        raise ConfigError(f"{context}.skip_reason must be a string")


def _positive_integer(value, field):
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{field} must be a positive integer")


def _finite_number(value, field, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (value == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ConfigError(f"{field} must be a finite {requirement} number")


def _validate_document(document):
    if not isinstance(document, dict):
        raise ConfigError("configuration must be an object")
    _fields(document, {"schema_version", "models"}, {"schema_version", "models"}, "configuration")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ConfigError("schema_version must be 1")
    if not isinstance(document["models"], dict):
        raise ConfigError("models must be an object")
    for model_id, model in document["models"].items():
        _identifier(model_id, "model_id")
        if not isinstance(model, dict):
            raise ConfigError(f"model {model_id} must be an object")
        _fields(model, _MODEL_FIELDS, {"model_path", "data_type"}, f"model {model_id}")
        _relative_path(model["model_path"], "model_path")
        if not isinstance(model["data_type"], str) or not model["data_type"].strip():
            raise ConfigError(f"model {model_id}.data_type must be a nonempty string")
        _skip_fields(model, f"model {model_id}")
        count = 0
        for suite in _SUITES:
            configs = model.get(suite, [])
            if not isinstance(configs, list):
                raise ConfigError(f"model {model_id}.{suite} must be a list")
            count += len(configs)
            identities = set()
            for config in configs:
                if not isinstance(config, dict):
                    raise ConfigError(f"model {model_id}.{suite} item must be an object with an id")
                config_id = config.get("id")
                _identifier(config_id, f"model {model_id}.{suite}.id")
                if config_id in identities:
                    raise ConfigError(f"duplicate config id in {model_id}.{suite}: {config_id}")
                identities.add(config_id)
        if not count:
            raise ConfigError(f"model {model_id} must contain at least one test configuration")


def _validate_case(config, suite):
    required = {"id", "target", "threads", "timeout_seconds"}
    required |= _SUITE_FIELDS[suite] - {"cosine"} if suite == "accuracy" else {"mode", "samples"}
    _fields(config, _COMMON_FIELDS | _SUITE_FIELDS[suite], required, suite)
    if config["backend"] not in _BACKENDS:
        raise ConfigError(f"backend must be one of {', '.join(_BACKENDS)}")
    if "bundle_path" in config:
        if config["backend"] not in _EPC_BACKENDS:
            raise ConfigError("bundle_path is only valid for epc_tile or epc_mlir backends")
        _relative_path(config["bundle_path"], "bundle_path")
    if config["target"] not in _TARGETS:
        raise ConfigError(f"target must be one of {', '.join(_TARGETS)}")
    for field in ("threads", "concurrency", "executors"):
        _positive_integer(config[field], field)
    if config["executors"] > 4:
        raise ConfigError("executors must not exceed 4")
    _finite_number(config["timeout_seconds"], "timeout_seconds")
    _skip_fields(config, suite)
    if not isinstance(config["tags"], list) or not all(isinstance(tag, str) for tag in config["tags"]):
        raise ConfigError("tags must be a list of strings")
    if "input_shapes" in config:
        shapes = config["input_shapes"]
        if not isinstance(shapes, dict):
            raise ConfigError("input_shapes must map input names to dimension lists")
        for name, shape in shapes.items():
            if not isinstance(name, str) or not name or not isinstance(shape, list):
                raise ConfigError("input_shapes must map nonempty input names to dimension lists")
            for dimension in shape:
                _positive_integer(dimension, f"input_shapes.{name}")
    if suite == "accuracy":
        _relative_path(config["data_path"], "data_path")
        _finite_number(config["rtol"], "rtol", allow_zero=True)
        _finite_number(config["atol"], "atol", allow_zero=True)
        if "cosine" in config:
            threshold = config["cosine"]
            if type(threshold) not in (int, float) or not -1 <= threshold <= 1:
                raise ConfigError("cosine must be a finite number in [-1, 1]")
        _positive_integer(config["repeat"], "repeat")
    else:
        if "use_dataset_inputs" in config:
            if not isinstance(config["use_dataset_inputs"], bool):
                raise ConfigError("use_dataset_inputs must be boolean")
            if config["backend"] != "ort_default":
                raise ConfigError("use_dataset_inputs is only valid for ort_default performance")
        _positive_integer(config["samples"], "samples")
        if config["mode"] == "times":
            if "duration_seconds" in config:
                raise ConfigError("duration_seconds is not allowed in times mode")
            if "iterations" not in config:
                raise ConfigError("iterations is required in times mode")
            _positive_integer(config["iterations"], "iterations")
        elif config["mode"] == "duration":
            if "iterations" in config:
                raise ConfigError("iterations is not allowed in duration mode")
            if "duration_seconds" not in config:
                raise ConfigError("duration_seconds is required in duration mode")
            _finite_number(config["duration_seconds"], "duration_seconds")
        else:
            raise ConfigError("mode must be times or duration")


def _make_case(model_id, model, suite, config):
    normalized = dict(config)
    normalized.setdefault("backend", "ort_default")
    normalized.setdefault("concurrency", 1)
    normalized.setdefault("executors", normalized["concurrency"])
    normalized.setdefault("tags", [])
    normalized.setdefault("skip", False)
    case = {
        "case_key": f"{model_id}__{suite}__{config['id']}",
        "model_id": model_id,
        "model_path": model["model_path"],
        "data_type": model["data_type"],
        "suite": suite,
        "backend": normalized["backend"],
        "config_id": config["id"],
        "target": config.get("target"),
        "test_config": normalized,
        "status": "PENDING",
        "message": "",
        "metrics": None,
        "executed": False,
    }
    try:
        _validate_case(normalized, suite)
    except ConfigError as error:
        case.update(status="ERROR", error_kind="CONFIG_ERROR", message=str(error))
        return case
    if model.get("skip", False) or normalized["skip"]:
        scope = "model" if model.get("skip", False) else "config"
        source = model if scope == "model" else normalized
        reason = source.get("skip_reason") or f"Skipped by {scope} configuration"
        case.update(status="SKIP", skip_scope=scope, skip_reason=reason, message=reason)
    return case


def _matches(case, targets, patterns, tags, backends=()):
    if patterns and not any(fnmatch.fnmatchcase(case["case_key"], pattern) for pattern in patterns):
        return False
    target = case["target"]
    if targets and target in _TARGETS and target not in targets:
        return False
    backend = case["backend"]
    if backends and backend in _BACKENDS and backend not in backends:
        return False
    case_tags = case["test_config"]["tags"]
    valid_tags = isinstance(case_tags, list) and all(isinstance(tag, str) for tag in case_tags)
    if tags and valid_tags and not any(tag in case_tags for tag in tags):
        return False
    return True


def load_cases(path, suite, targets=(), patterns=(), tags=(), backends=()):
    """Return the selected plan and discovery counts for one test suite.

    Merge the entry file and same-directory numbered JSON fragments first.
    Global structure and all identities are checked before filtering. A malformed
    case with a safe identity becomes CONFIG_ERROR, preserving other cases.
    Invalid target/tag values cannot hide a case error behind those filters.
    Artifact existence and tool compatibility belong to runtime preflight.
    """
    if suite not in _SUITES:
        raise ConfigError(f"unsupported suite: {suite}")
    path = Path(path)
    pattern = re.compile(re.escape(path.stem) + r"\.([0-9]+)" + re.escape(path.suffix))
    try:
        fragments = sorted(
            (int(match[1]), candidate.name, candidate)
            for candidate in path.parent.iterdir()
            if (match := pattern.fullmatch(candidate.name))
        )
    except OSError as error:
        raise ConfigError(f"cannot discover configuration fragments for {path}: {error}") from error
    models = {}
    sources = []
    for source in [path] + [candidate for _, _, candidate in fragments]:
        try:
            content = source.read_bytes()
            document = json.loads(
                content.decode("utf-8"), object_pairs_hook=_unique_object,
                parse_float=_json_float, parse_constant=_json_float,
            )
            _validate_document(document)
        except (OSError, UnicodeError, json.JSONDecodeError, ConfigError) as error:
            raise ConfigError(f"cannot load configuration {source}: {error}") from error
        for model_id, model in document["models"].items():
            if model_id in models:
                raise ConfigError(f"duplicate model id {model_id} in {source}")
            models[model_id] = model
        sources.append({"path": str(source), "sha256": hashlib.sha256(content).hexdigest()})
    digest = sources[0]["sha256"]
    if len(sources) > 1:
        manifest = [(Path(source["path"]).name, source["sha256"]) for source in sources]
        digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode("utf-8")).hexdigest()
    cases = []
    discovered = 0
    for model_id, model in models.items():
        for config in model.get(suite, []):
            discovered += 1
            case = _make_case(model_id, model, suite, config)
            if _matches(case, targets, patterns, tags, backends):
                cases.append(case)
    return {"cases": cases, "discovered": discovered, "filtered_out": discovered - len(cases),
            "source_files": sources, "cases_sha256": digest}
