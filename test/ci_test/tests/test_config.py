# Copyright (c) 2026 SpacemiT. All rights reserved.
# Licensed under the MIT License

import copy
import hashlib
import json

import pytest

from common.config import ConfigError, load_cases


def accuracy_config(config_id="k1_t1", **changes):
    config = {
        "id": config_id,
        "target": "k1",
        "threads": 1,
        "timeout_seconds": 30,
        "data_path": "golden/net",
        "rtol": 0.001,
        "atol": 0.0001,
        "repeat": 2,
    }
    config.update(changes)
    return config


def performance_config(config_id="k1_t1", **changes):
    config = {
        "id": config_id,
        "target": "k1",
        "threads": 1,
        "timeout_seconds": 30,
        "mode": "times",
        "iterations": 5,
        "samples": 3,
    }
    config.update(changes)
    return config


def document(accuracy=None, performance=None, **model_changes):
    model = {
        "model_path": "vision/net/model.onnx",
        "data_type": "fp32",
        "accuracy": [accuracy_config()] if accuracy is None else accuracy,
        "performance": [] if performance is None else performance,
    }
    model.update(model_changes)
    return {"schema_version": 1, "models": {"net_fp32": model}}


def write_config(tmp_path, content):
    path = tmp_path / "models.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_each_list_item_creates_one_case_with_fixed_defaults(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config(),
                accuracy_config("k3_c2", target="k3", threads=2, concurrency=2),
            ],
            performance=[performance_config()],
        ),
    )

    result = load_cases(path, "accuracy")

    assert result["discovered"] == 2
    assert result["filtered_out"] == 0
    first, second = result["cases"]
    assert first["case_key"] == "net_fp32__accuracy__k1_t1"
    assert first["model_path"] == "vision/net/model.onnx"
    assert first["data_type"] == "fp32"
    assert first["config_id"] == "k1_t1"
    assert first["model_id"] == "net_fp32"
    assert first["suite"] == "accuracy"
    assert first["target"] == "k1"
    assert first["status"] == "PENDING"
    assert first["metrics"] is None
    assert first["message"] == ""
    assert first["test_config"]["concurrency"] == 1
    assert first["test_config"]["executors"] == 1
    assert first["test_config"]["tags"] == []
    assert first["test_config"]["skip"] is False
    assert second["test_config"]["executors"] == 2
    assert len(load_cases(path, "performance")["cases"]) == 1


def test_legacy_nan_tolerances_cannot_bypass_native_accuracy_comparison(tmp_path):
    path = write_config(tmp_path, document(accuracy=[accuracy_config(rtol="nan", atol="nan")]))

    case = load_cases(path, "accuracy")["cases"][0]

    assert case["status"] == "ERROR"
    assert "rtol" in case["message"]
    json.dumps(case, allow_nan=False)


@pytest.mark.parametrize("threshold", [-1, 0, 0.999, 1])
def test_cosine_is_an_optional_explicit_accuracy_threshold(tmp_path, threshold):
    path = write_config(tmp_path, document(accuracy=[
        accuracy_config("cosine", rtol=0, atol=0, cosine=threshold), accuracy_config("tolerance"),
    ]))
    cosine, tolerance = load_cases(path, "accuracy")["cases"]
    assert cosine["status"] == tolerance["status"] == "PENDING"
    assert cosine["test_config"]["cosine"] == threshold
    assert cosine["test_config"]["rtol"] == cosine["test_config"]["atol"] == 0
    assert "cosine" not in tolerance["test_config"]


@pytest.mark.parametrize("threshold", [True, False, None, "nan", "0.999", -1.01, 1.01, 10**400])
def test_invalid_cosine_does_not_hide_other_cases(tmp_path, threshold):
    path = write_config(tmp_path, document(accuracy=[
        accuracy_config("bad", cosine=threshold), accuracy_config("good", cosine=0.999),
    ]))
    bad, good = load_cases(path, "accuracy")["cases"]
    assert bad["status"] == "ERROR" and "cosine" in bad["message"]
    assert good["status"] == "PENDING"


def test_cosine_is_not_a_performance_option(tmp_path):
    path = write_config(tmp_path, document(performance=[performance_config(cosine=0.999)]))
    case = load_cases(path, "performance")["cases"][0]
    assert case["status"] == "ERROR" and "cosine" in case["message"]


@pytest.mark.parametrize("rtol,atol", [("nan", 0.001), (0.01, "nan"), ("nan", "NaN"),
                                      ("NaN", "NaN"), ("inf", "inf")])
def test_invalid_cosine_pair_cannot_disable_comparison_or_hide_later_cases(tmp_path, rtol, atol):
    path = write_config(tmp_path, document(accuracy=[
        accuracy_config("bad", rtol=rtol, atol=atol), accuracy_config("good"),
    ]))

    bad, good = load_cases(path, "accuracy")["cases"]

    assert bad["status"] == "ERROR"
    assert "rtol" in bad["message"] or "atol" in bad["message"]
    assert good["status"] == "PENDING"


def test_case_identity_survives_reordering_and_is_scoped_to_suite(tmp_path):
    content = document(
        accuracy=[accuracy_config("first"), accuracy_config("second")],
        performance=[performance_config("first")],
    )
    path = write_config(tmp_path, content)
    initial = {case["case_key"] for case in load_cases(path, "accuracy")["cases"]}
    content["models"]["net_fp32"]["accuracy"].reverse()
    path = write_config(tmp_path, content)

    assert {case["case_key"] for case in load_cases(path, "accuracy")["cases"]} == initial
    assert load_cases(path, "performance")["cases"][0]["config_id"] == "first"


def test_model_skip_dominates_explicit_child_false_without_runtime_checks(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[accuracy_config(skip=False, skip_reason="Child reason")],
            skip=True,
            skip_reason="Artifacts unavailable",
        ),
    )

    case = load_cases(path, "accuracy")["cases"][0]

    assert case["status"] == "SKIP"
    assert case["skip_scope"] == "model"
    assert case["skip_reason"] == "Artifacts unavailable"
    assert case["executed"] is False
    assert case["metrics"] is None
    assert not (tmp_path / case["model_path"]).exists()


def test_configuration_skip_affects_only_that_list_item(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config("disabled", skip=True, skip_reason="Pending golden data"),
                accuracy_config("enabled", skip_reason="Informational only"),
            ],
            performance=[performance_config()],
        ),
    )

    skipped, pending = load_cases(path, "accuracy")["cases"]

    assert skipped["status"] == "SKIP"
    assert skipped["skip_scope"] == "config"
    assert skipped["skip_reason"] == "Pending golden data"
    assert skipped["executed"] is False
    assert pending["status"] == "PENDING"
    assert load_cases(path, "performance")["cases"][0]["status"] == "PENDING"


@pytest.mark.parametrize("scope", ["model", "config"])
@pytest.mark.parametrize("empty_reason", [None, ""])
def test_skip_without_a_reason_records_its_configuration_scope(tmp_path, scope, empty_reason):
    config = accuracy_config(skip=True)
    model_changes = {}
    if scope == "model":
        model_changes["skip"] = True
        config["skip_reason"] = "Child reason must not override the model"
        source = model_changes
    else:
        source = config
    if empty_reason is not None:
        source["skip_reason"] = empty_reason
    path = write_config(tmp_path, document(accuracy=[config], **model_changes))

    case = load_cases(path, "accuracy")["cases"][0]

    assert case["skip_scope"] == scope
    assert case["skip_reason"] == f"Skipped by {scope} configuration"
    assert case["message"] == case["skip_reason"]


def test_repeated_patterns_form_union_then_intersect_targets_and_tags(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config("k1_smoke", tags=["smoke"]),
                accuracy_config("k3_smoke", target="k3", tags=["smoke"], skip=True),
                accuracy_config("k3_full", target="k3", tags=["full"]),
                accuracy_config("k3_untagged", target="k3"),
            ]
        ),
    )

    result = load_cases(
        path,
        "accuracy",
        targets=("k3",),
        patterns=("*smoke", "*full", "*smoke"),
        tags=("smoke", "full"),
    )

    assert [case["config_id"] for case in result["cases"]] == ["k3_smoke", "k3_full"]
    assert [case["status"] for case in result["cases"]] == ["SKIP", "PENDING"]
    assert result["discovered"] == 4
    assert result["filtered_out"] == 2


def test_case_patterns_are_case_sensitive_and_match_full_case_key(tmp_path):
    path = write_config(tmp_path, document())

    assert load_cases(path, "accuracy", patterns=("NET*",))["cases"] == []
    assert load_cases(path, "accuracy", patterns=("k1_t1",))["cases"] == []
    result = load_cases(path, "accuracy", patterns=("net_fp32__accuracy__k1_*",))
    assert len(result["cases"]) == 1


def test_empty_selection_preserves_discovery_counts(tmp_path):
    path = write_config(tmp_path, document())

    accuracy = load_cases(path, "accuracy", targets=("k3",))
    assert accuracy["cases"] == []
    assert accuracy["discovered"] == accuracy["filtered_out"] == 1
    performance = load_cases(path, "performance")
    assert performance["cases"] == []
    assert performance["discovered"] == performance["filtered_out"] == 0


@pytest.mark.parametrize(
    "changes, field",
    [
        ({"target": ["k1", "k3"]}, "target"),
        ({"threads": [1, 2]}, "threads"),
        ({"threads": True}, "threads"),
        ({"threads": 0}, "threads"),
        ({"concurrency": 0}, "concurrency"),
        ({"concurrency": 5}, "executors"),
        ({"executors": 5}, "executors"),
        ({"timeout_seconds": "Infinity"}, "timeout_seconds"),
        ({"timeout_seconds": True}, "timeout_seconds"),
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"rtol": "NaN"}, "rtol"),
        ({"atol": -0.01}, "atol"),
        ({"repeat": False}, "repeat"),
        ({"tags": "smoke"}, "tags"),
        ({"tags": [1]}, "tags"),
        ({"skip": "true"}, "skip"),
        ({"skip_reason": 1}, "skip_reason"),
        ({"data_path": "../golden"}, "data_path"),
        ({"mode": "times"}, "mode"),
        ({"unknown": 1}, "unknown"),
        ({"input_shapes": []}, "input_shapes"),
        ({"input_shapes": {"input": [1, 0]}}, "input_shapes"),
        ({"input_shapes": {"input": [True]}}, "input_shapes"),
    ],
)
def test_identifiable_bad_config_isolated_from_following_valid_case(tmp_path, changes, field):
    path = write_config(
        tmp_path,
        document(accuracy=[accuracy_config("bad", **changes), accuracy_config("good")]),
    )

    bad, good = load_cases(path, "accuracy")["cases"]

    assert bad["case_key"] == "net_fp32__accuracy__bad"
    assert bad["status"] == "ERROR"
    assert bad["error_kind"] == "CONFIG_ERROR"
    assert field in bad["message"]
    assert bad["metrics"] is None
    assert good["status"] == "PENDING"


def test_skip_still_validates_configuration_schema(tmp_path):
    path = write_config(
        tmp_path,
        document(accuracy=[accuracy_config(threads=0)], skip=True),
    )

    case = load_cases(path, "accuracy")["cases"][0]

    assert case["status"] == "ERROR"
    assert case["error_kind"] == "CONFIG_ERROR"
    assert "threads" in case["message"]


def test_missing_required_execution_field_is_an_identifiable_case_error(tmp_path):
    config = accuracy_config()
    del config["rtol"]
    path = write_config(tmp_path, document(accuracy=[config]))

    case = load_cases(path, "accuracy")["cases"][0]

    assert case["status"] == "ERROR"
    assert "rtol" in case["message"]


def test_performance_duration_and_explicit_executor_count_are_preserved(tmp_path):
    config = performance_config(concurrency=8, executors=4, mode="duration", duration_seconds=0.25)
    del config["iterations"]
    config["input_shapes"] = {"input": [1, 3, 224, 224]}
    path = write_config(tmp_path, document(performance=[config]))

    case = load_cases(path, "performance")["cases"][0]

    assert case["status"] == "PENDING"
    assert case["test_config"]["concurrency"] == 8
    assert case["test_config"]["executors"] == 4
    assert case["test_config"]["duration_seconds"] == 0.25
    assert case["test_config"]["input_shapes"] == {"input": [1, 3, 224, 224]}


@pytest.mark.parametrize(
    "changes, field",
    [
        ({"mode": "duration", "duration_seconds": 1}, "iterations"),
        ({"duration_seconds": 1}, "duration_seconds"),
        ({"mode": "unknown"}, "mode"),
        ({"iterations": 0}, "iterations"),
        ({"iterations": True}, "iterations"),
        ({"samples": -1}, "samples"),
        ({"data_path": "golden"}, "data_path"),
    ],
)
def test_performance_modes_and_suite_fields_are_strict(tmp_path, changes, field):
    path = write_config(tmp_path, document(performance=[performance_config(**changes)]))

    case = load_cases(path, "performance")["cases"][0]

    assert case["status"] == "ERROR"
    assert field in case["message"]


@pytest.mark.parametrize("duration", [0, -1, "Infinity", "NaN", True])
def test_duration_requires_a_finite_positive_number(tmp_path, duration):
    config = performance_config(mode="duration", duration_seconds=duration)
    del config["iterations"]
    path = write_config(tmp_path, document(performance=[config]))

    case = load_cases(path, "performance")["cases"][0]

    assert case["status"] == "ERROR"
    assert "duration_seconds" in case["message"]


@pytest.mark.parametrize("config_id", [None, "", "../unsafe", "has__delimiter", "has space", 1])
def test_missing_or_unsafe_case_identity_rejects_entire_plan(tmp_path, config_id):
    path = write_config(tmp_path, document(accuracy=[accuracy_config(config_id)]))

    with pytest.raises(ConfigError, match="id"):
        load_cases(path, "accuracy")


def test_duplicate_identity_rejected_even_when_filters_exclude_it(tmp_path):
    path = write_config(tmp_path, document(accuracy=[accuracy_config(), accuracy_config()]))

    with pytest.raises(ConfigError, match="duplicate"):
        load_cases(path, "accuracy", patterns=("no_match",))


def test_invalid_identity_in_other_suite_cannot_hide_behind_selected_suite(tmp_path):
    path = write_config(tmp_path, document(performance=[performance_config("bad__id")]))

    with pytest.raises(ConfigError, match="id"):
        load_cases(path, "accuracy")


@pytest.mark.parametrize(
    "content",
    [
        [],
        {"schema_version": True, "models": {}},
        {"schema_version": 2, "models": {}},
        {"schema_version": 1, "models": []},
        {"schema_version": 1, "models": {}, "unknown": 1},
        {"schema_version": 1, "models": {"bad__id": {}}},
        document(model_path="../model.onnx"),
        document(model_path=""),
        document(data_type=1),
        document(skip=1),
        document(skip_reason=None),
        document(accuracy=[], performance=[]),
        document(accuracy={}),
        document(accuracy=[None]),
        document(unknown=1),
    ],
)
def test_global_schema_failures_are_config_errors(tmp_path, content):
    path = write_config(tmp_path, content)

    with pytest.raises(ConfigError):
        load_cases(path, "accuracy")


def test_absolute_paths_are_rejected_without_inspecting_the_filesystem(tmp_path):
    content = document(model_path=str(tmp_path / "model.onnx"))
    path = write_config(tmp_path, content)

    with pytest.raises(ConfigError, match="model_path"):
        load_cases(path, "accuracy")

    content = document(accuracy=[accuracy_config(data_path=str(tmp_path / "golden"))])
    path = write_config(tmp_path, content)
    case = load_cases(path, "accuracy")["cases"][0]
    assert case["status"] == "ERROR"
    assert "data_path" in case["message"]


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version": 1, "schema_version": 1, "models": {}}',
        '{"schema_version": 1, "models": {"net": {}, "net": {}}}',
        '{"schema_version": 1, "models": {"net": {"skip": true, "skip": false}}}',
    ],
)
def test_duplicate_json_keys_are_not_silently_overwritten(tmp_path, text):
    path = tmp_path / "models.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="duplicate"):
        load_cases(path, "accuracy")


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_nonfinite_json_numbers_reject_plan_before_filtering_or_skip(tmp_path, number):
    content = document(accuracy=[accuracy_config(rtol="NUMBER_TOKEN")], skip=True)
    path = tmp_path / "models.json"
    path.write_text(json.dumps(content).replace('"NUMBER_TOKEN"', number), encoding="utf-8")

    with pytest.raises(ConfigError, match="finite"):
        load_cases(path, "accuracy", patterns=("no_match",))


def test_json_decode_and_read_failures_are_config_errors(tmp_path):
    path = tmp_path / "models.json"
    with pytest.raises(ConfigError):
        load_cases(path, "accuracy")
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_cases(path, "accuracy")


def test_unsupported_suite_is_a_config_error(tmp_path):
    path = write_config(tmp_path, document())

    with pytest.raises(ConfigError, match="suite"):
        load_cases(path, "operator")


def test_returned_cases_do_not_reuse_mutable_input_fields(tmp_path):
    content = document(accuracy=[accuracy_config("first", tags=["smoke"]), accuracy_config("second")])
    original = copy.deepcopy(content)
    path = write_config(tmp_path, content)
    cases = load_cases(path, "accuracy")["cases"]
    cases[0]["test_config"]["tags"].append("changed")

    assert cases[1]["test_config"]["tags"] == []
    assert load_cases(path, "accuracy")["cases"][0]["test_config"]["tags"] == ["smoke"]
    assert content == original


def write_fragment(path, model_id, **model_changes):
    content = document(performance=[performance_config()], **model_changes)
    content["models"] = {model_id: content["models"]["net_fp32"]}
    path.write_text(json.dumps(content), encoding="utf-8")


def test_numbered_siblings_merge_in_numeric_order_before_filtering(tmp_path):
    path = tmp_path / "models.json"
    write_fragment(path, "base")
    for number, name in ((10, "ten"), (2, "two"), (0, "zero")):
        write_fragment(tmp_path / f"models.{number}.json", name, skip=number == 2)

    for suite in ("accuracy", "performance"):
        plan = load_cases(path, suite)
        assert [case["model_id"] for case in plan["cases"]] == ["base", "zero", "two", "ten"]
        assert [case["status"] for case in plan["cases"]] == ["PENDING", "PENDING", "SKIP", "PENDING"]
        filtered = load_cases(path, suite, targets=["k1"], patterns=["two__*"])
        assert filtered["discovered"] == 4 and filtered["filtered_out"] == 3
        assert filtered["cases"][0]["skip_scope"] == "model"


def test_empty_entry_can_delegate_all_models_to_fragments(tmp_path):
    path = write_config(tmp_path, {"schema_version": 1, "models": {}})
    write_fragment(tmp_path / "models.0.json", "only_fragment")

    assert load_cases(path, "accuracy")["cases"][0]["model_id"] == "only_fragment"


def test_fragment_names_match_literal_entry_name_in_same_directory_only(tmp_path):
    path = tmp_path / "models[ci].json"
    write_fragment(path, "base")
    write_fragment(tmp_path / "models[ci].0.json", "fragment")
    for name in ("modelsc.1.json", "models[ci].extra.json", "models[ci].1.json.bak", "models[ci].0.1.json"):
        (tmp_path / name).write_text("invalid JSON", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "models[ci].2.json").write_text("invalid JSON", encoding="utf-8")

    assert [case["model_id"] for case in load_cases(path, "accuracy")["cases"]] == ["base", "fragment"]


@pytest.mark.parametrize("duplicate_in_entry", [False, True])
def test_duplicate_models_across_files_cannot_be_hidden_by_filters(tmp_path, duplicate_in_entry):
    path = write_config(tmp_path, {"schema_version": 1, "models": {}})
    first = path if duplicate_in_entry else tmp_path / "models.0.json"
    write_fragment(first, "duplicate", skip=True)
    write_fragment(tmp_path / "models.1.json", "duplicate", skip=True)

    with pytest.raises(ConfigError, match="duplicate.*duplicate") as error:
        load_cases(path, "accuracy", patterns=["absent*"])
    assert "models.1.json" in str(error.value)


@pytest.mark.parametrize("text", [
    "{", "[]", '{"schema_version": 2, "models": {}}',
    '{"schema_version": 1, "models": {}, "unknown": 1}',
    '{"schema_version": 1, "models": {}, "models": {}}',
    '{"schema_version": 1, "models": {}, "value": NaN}',
])
def test_invalid_fragment_aborts_the_bundle_and_identifies_its_file(tmp_path, text):
    path = write_config(tmp_path, document(skip=True))
    fragment = tmp_path / "models.0.json"
    fragment.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError) as error:
        load_cases(path, "accuracy", patterns=["absent*"])
    assert fragment.name in str(error.value)


def test_unreadable_fragment_is_not_silently_skipped(tmp_path, monkeypatch):
    path = write_config(tmp_path, document(skip=True))
    fragment = tmp_path / "models.0.json"
    write_fragment(fragment, "unreadable")
    original = type(fragment).read_bytes

    def read_bytes(candidate):
        if candidate == fragment:
            raise PermissionError("fragment is unreadable")
        return original(candidate)

    monkeypatch.setattr(type(fragment), "read_bytes", read_bytes)
    with pytest.raises(ConfigError) as error:
        load_cases(path, "accuracy")
    assert fragment.name in str(error.value)


def test_identifiable_case_error_in_fragment_does_not_hide_other_models(tmp_path):
    path = write_config(tmp_path, document())
    write_fragment(tmp_path / "models.0.json", "bad", accuracy=[accuracy_config(threads=0)])
    write_fragment(tmp_path / "models.1.json", "good")

    cases = load_cases(path, "accuracy")["cases"]
    assert [case["status"] for case in cases] == ["PENDING", "ERROR", "PENDING"]
    assert cases[1]["error_kind"] == "CONFIG_ERROR"


def test_configuration_provenance_covers_every_loaded_file(tmp_path):
    path = tmp_path / "models.json"
    write_fragment(path, "base")
    fragment = tmp_path / "models.0.json"
    write_fragment(fragment, "fragment")
    single = load_cases(fragment, "accuracy")
    assert single["cases_sha256"] == hashlib.sha256(fragment.read_bytes()).hexdigest()
    first = load_cases(path, "accuracy")
    assert first["source_files"] == [
        {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        for source in (path, fragment)
    ]
    write_fragment(fragment, "fragment", skip=True)
    second = load_cases(path, "accuracy")
    assert first["source_files"][0] == second["source_files"][0]
    assert first["cases_sha256"] != second["cases_sha256"]


def test_entry_file_is_required_even_when_fragments_exist(tmp_path):
    write_fragment(tmp_path / "models.0.json", "fragment")

    with pytest.raises(ConfigError, match="models.json"):
        load_cases(tmp_path / "models.json", "accuracy")


def test_backend_defaults_to_ort_default_and_filters_epc_cases(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config("k3_t4", target="k3", threads=4),
                accuracy_config(
                    "epc_tile_k3_t4",
                    backend="epc_tile",
                    bundle_path="vision/net/epc_model_k3_t4",
                    target="k3",
                    threads=4,
                ),
            ],
            performance=[],
        ),
    )

    ort_cases = load_cases(path, "accuracy", backends=("ort_default",))["cases"]
    epc_cases = load_cases(path, "accuracy", backends=("epc_tile",))["cases"]
    assert [c["config_id"] for c in ort_cases] == ["k3_t4"]
    assert ort_cases[0]["backend"] == "ort_default"
    assert [c["config_id"] for c in epc_cases] == ["epc_tile_k3_t4"]
    assert epc_cases[0]["backend"] == "epc_tile"
    assert epc_cases[0]["test_config"]["bundle_path"] == "vision/net/epc_model_k3_t4"


def test_invalid_backend_or_bundle_path_produces_case_config_error(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config("bad_backend", backend="ort_tile"),
                accuracy_config("ort_with_bundle", bundle_path="vision/net/epc_model_k3_t4"),
                accuracy_config("abs_bundle", backend="epc_tile", bundle_path="/abs/bundle"),
            ],
            performance=[],
        ),
    )

    cases = load_cases(path, "accuracy")["cases"]
    assert [c["status"] for c in cases] == ["ERROR", "ERROR", "ERROR"]
    assert "backend" in cases[0]["message"]
    assert "bundle_path" in cases[1]["message"]
    assert "bundle_path" in cases[2]["message"]


@pytest.mark.parametrize(
    "options, expected_message",
    [
        ({"use_dataset_inputs": "false"}, "must be boolean"),
        ({"use_dataset_inputs": True, "backend": "epc_tile"}, "only valid for ort_default"),
    ],
)
def test_dataset_inputs_are_an_ort_default_performance_option(tmp_path, options, expected_message):
    path = write_config(tmp_path, document(performance=[performance_config(**options)]))
    case, = load_cases(path, "performance")["cases"]
    assert case["status"] == "ERROR"
    assert expected_message in case["message"]


def test_k3_x100_target_is_accepted_and_filtered(tmp_path):
    path = write_config(
        tmp_path,
        document(
            accuracy=[
                accuracy_config("k3_t8", target="k3", threads=8),
                accuracy_config("k3-x100_t4", target="k3-x100", threads=4),
            ],
            performance=[],
        ),
    )

    x100_cases = load_cases(path, "accuracy", targets=("k3-x100",))["cases"]
    assert [c["config_id"] for c in x100_cases] == ["k3-x100_t4"]
    assert x100_cases[0]["target"] == "k3-x100"
    assert x100_cases[0]["status"] == "PENDING"
