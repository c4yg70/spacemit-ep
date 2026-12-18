"""Verify that model failures cannot hide other cases or suppress reports."""

import copy
import json
from pathlib import Path

import pytest

from common.runner import _case_input, _execute_case, build_command, main, parse_accuracy, parse_performance


PERFORMANCE = """Average inference time cost total: 2 ms
Min Latency: 0.001 s
Max Latency: 0.003 s
P50 Latency: 0.002 s
P95 Latency: 0.003 s
Total inference requests: 10
Total inference run time: 0.01 s
Number of inferences per second: 1000
Peak working set size: 1048576 bytes
"""
ACCURACY = """result:
Models: 1
Total test cases: 2
    Succeeded: 2
    Not implemented: 0
    Failed: 0
"""


def configuration():
    return {
        "schema_version": 1,
        "models": {
            "model": {
                "model_path": "model.onnx",
                "data_type": "fp32",
                "performance": [
                    {"id": name, "target": "k3", "threads": 2,
                     "timeout_seconds": 10, "mode": "times", "iterations": 10,
                     "samples": 1}
                    for name in ("first", "second")
                ],
            }
        },
    }


class FakeDevice:
    instances = []
    responses = []

    def __init__(self, **kwargs):
        self.work_dir = str(Path(kwargs["work_root"]) / kwargs["run_id"])
        self.calls = []
        self.instances.append(self)

    def probe(self, target):
        return {"cores": 8, "machine": "riscv64", "target": target}

    def deploy(self, package, runtime_package=None):
        return {"package_root": self.work_dir, "library_path": self.work_dir}

    def upload_path(self, local, relative):
        return str(Path(self.work_dir) / relative)

    def validate_accuracy(self, data_path, min_datasets, expected_sha256):
        return 2

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        code, stdout, *stderr = response
        return {"returncode": code, "stdout": stdout, "stderr": stderr[0] if stderr else "",
                "stdout_log": None, "stderr_log": None}

    def close(self):
        pass


def invocation(tmp_path, document):
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(document))
    (tmp_path / "model.onnx").write_bytes(b"model")
    package = tmp_path / "package.tar.gz"
    package.write_bytes(b"package")
    return ["--cases", str(cases), "--output-dir", str(tmp_path / "report"),
            "--device", "k3=board", "--remote-work-root", str(tmp_path / "remote"),
            "--modelzoo-root", str(tmp_path), "--execute-pkg", str(package)]


@pytest.fixture(autouse=True)
def reset_device():
    FakeDevice.instances = []
    FakeDevice.responses = []


def results(tmp_path):
    return json.loads((tmp_path / "report" / "results.json").read_text())


def test_skip_only_does_not_require_packages_models_or_connection(tmp_path, capsys):
    document = configuration()
    document["models"]["model"]["skip"] = True
    argv = invocation(tmp_path, document)
    argv = argv[:4]
    assert main("performance", argv, device_factory=FakeDevice) == 0
    assert not FakeDevice.instances
    assert results(tmp_path)["summary"]["skipped"] == 2
    assert (tmp_path / "report" / "junit.xml").exists()
    html = tmp_path / "report" / "report.html"
    assert 'data-overall-status="SKIPPED"' in html.read_text(encoding="utf-8")
    assert str(html) in capsys.readouterr().out


def test_crashed_model_does_not_stop_next_case_or_report(tmp_path):
    FakeDevice.responses = [(139, "crashed"), (0, PERFORMANCE)]
    assert main("performance", invocation(tmp_path, configuration()),
                device_factory=FakeDevice) == 2
    cases = results(tmp_path)["cases"]
    assert [case["status"] for case in cases] == ["ERROR", "PASS"]
    assert len(FakeDevice.instances[0].calls) == 2
    assert (tmp_path / "report" / "metrics.csv").exists()
    html = (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert 'data-overall-status="ERROR"' in html
    assert html.count('class="case"') == 2


def test_missing_model_does_not_prevent_other_model(tmp_path):
    document = configuration()
    missing = copy.deepcopy(document["models"]["model"])
    missing["model_path"] = "missing.onnx"
    missing["performance"] = missing["performance"][:1]
    document["models"] = {"missing": missing, "model": document["models"]["model"]}
    FakeDevice.responses = [(0, PERFORMANCE), (0, PERFORMANCE)]
    assert main("performance", invocation(tmp_path, document),
                device_factory=FakeDevice) == 2
    assert [case["status"] for case in results(tmp_path)["cases"]] == ["ERROR", "PASS", "PASS"]


def test_case_filter_selects_existing_config_without_extra_combinations(tmp_path):
    FakeDevice.responses = [(0, PERFORMANCE)]
    argv = invocation(tmp_path, configuration()) + ["--case-filter", "*__second"]
    assert main("performance", argv, device_factory=FakeDevice) == 0
    assert len(results(tmp_path)["cases"]) == 1
    assert results(tmp_path)["summary"]["filtered_out"] == 1


def test_unmatched_filter_still_generates_error_reports(tmp_path):
    argv = invocation(tmp_path, configuration()) + ["--case-filter", "absent*"]
    assert main("performance", argv, device_factory=FakeDevice) == 2
    assert not FakeDevice.instances
    assert (tmp_path / "report" / "junit.xml").exists()


def test_interrupted_sampling_cannot_leave_a_partial_measurement_passing(tmp_path):
    document = configuration()
    document["models"]["model"]["performance"][0]["samples"] = 2
    FakeDevice.responses = [(0, PERFORMANCE), KeyboardInterrupt()]
    assert main("performance", invocation(tmp_path, document),
                device_factory=FakeDevice) == 130
    assert all(case["status"] == "ERROR" for case in results(tmp_path)["cases"])


def test_performance_uses_wall_clock_throughput_and_normalized_units():
    metrics = parse_performance(PERFORMANCE)
    assert metrics["avg_latency_ms"] == 2
    assert metrics["min_latency_ms"] == 1
    assert metrics["working_set_mib"] == 1
    assert metrics["throughput_rps"] == 1000


@pytest.mark.parametrize("text", ["", "Average inference time cost total: nan ms", PERFORMANCE.replace("P95 Latency:", "Unknown:")])
def test_incomplete_metrics_cannot_be_a_passing_measurement(text):
    with pytest.raises(ValueError):
        parse_performance(text)


def test_accuracy_requires_complete_positive_test_counts():
    assert parse_accuracy(ACCURACY)["failed"] == 0
    for text in ("", "cosine similarity factor is 1.0", ACCURACY.replace("Succeeded: 2", "Succeeded: 0"),
                 ACCURACY + "\nUnchecked outputs: 1\n"):
        with pytest.raises(ValueError):
            parse_accuracy(text)


def test_command_separates_ep_threads_executors_and_request_concurrency():
    case = {"suite": "performance", "test_config": {
        "threads": 2, "executors": 2, "concurrency": 2,
        "mode": "times", "iterations": 5,
    }}
    argv = build_command(case, "package", "model.onnx")
    assert argv[argv.index("-c") + 1] == "2"
    assert argv[argv.index("-x") + 1] == "1"
    options = argv[argv.index("--plugin_ep_options") + 1]
    assert "SPACEMIT_EP_INTRA_THREAD_NUM|2" in options
    assert "SPACEMIT_EP_INTER_THREAD_NUM|2" in options
    assert argv[argv.index("-m") + 1] == "times"


def test_native_accuracy_runner_registers_the_library_without_legacy_flags():
    case = {"suite": "accuracy", "test_config": {
        "threads": 4, "executors": 1, "concurrency": 1,
        "repeat": 2, "rtol": 0.01, "atol": 0.001,
    }}
    argv = build_command(case, "package", "golden")
    assert argv[argv.index("-l") + 1] == "package/lib/libonnxruntime_ep_spacemit.so"
    assert argv[argv.index("-e") + 1] == "SpacemiTExecutionProvider"
    assert "-X" not in argv
    assert argv[argv.index("-r") + 1] == "2"
    assert "session.qdqisint8allowed|1" in argv[argv.index("-C") + 1]
    assert "optimization.disable_specified_optimizers|WeightBiasQuantization" in argv[argv.index("-C") + 1].split()
    assert "--cosine" not in argv


@pytest.mark.parametrize("threshold", [0, 0.999, 0.9999, -1])
def test_accuracy_passes_cosine_alongside_explicit_tolerances(threshold):
    case = {"suite": "accuracy", "test_config": {
        "threads": 4, "repeat": 2, "rtol": 0, "atol": 0, "cosine": threshold,
    }}
    argv = build_command(case, "package", "golden")
    assert argv[argv.index("--cosine") + 1] == str(threshold)
    assert argv[argv.index("-t") + 1] == argv[argv.index("-a") + 1] == "0"


def test_native_performance_runner_cannot_silently_use_cpu_without_plugin_registration():
    case = {"suite": "performance", "test_config": {
        "threads": 4, "mode": "times", "iterations": 3,
    }}
    argv = build_command(case, "package", "model.onnx")
    assert argv[argv.index("--plugin_ep_libs") + 1] == "spacemit_ep|package/lib/libonnxruntime_ep_spacemit.so"
    assert argv[argv.index("--plugin_eps") + 1] == "SpacemiTExecutionProvider"
    assert "-e" not in argv
    assert "--plugin_ep_force_cpu_allocator" not in argv
    assert "optimization.disable_specified_optimizers|WeightBiasQuantization" in argv[argv.index("-C") + 1].split()
    assert "--cosine" not in argv


def test_accuracy_upload_cache_distinguishes_input_datasets(tmp_path):
    from argparse import Namespace
    for name in ("inputs_a", "inputs_b"):
        folder = tmp_path / name
        dataset = folder / "test_data_set_0"
        dataset.mkdir(parents=True)
        (folder / "model.onnx").write_bytes(b"model")
        (dataset / "input_0.pb").write_bytes(b"input")
        (dataset / "output_0.pb").write_bytes(b"output")
    device = FakeDevice(work_root=str(tmp_path), run_id="run")
    uploads = []
    device.upload_path = lambda local, relative: uploads.append(str(local)) or str(local)
    prepared = {"cores": 8, "uploaded": {}}
    args = Namespace(remote_modelzoo_root=None, remote_test_data_root=None,
                     modelzoo_root=None, test_data_root=tmp_path)
    case = {"suite": "accuracy", "model_id": "model", "test_config": {
        "threads": 1, "executors": 1, "concurrency": 1, "data_path": "inputs_a"}}
    first = _case_input(case, args, device, prepared)
    case["test_config"]["data_path"] = "inputs_b"
    second = _case_input(case, args, device, prepared)
    assert first != second
    assert len(uploads) == 2


def test_accuracy_defaults_to_the_same_model_root_as_performance(tmp_path):
    from argparse import Namespace
    folder = tmp_path / "classification" / "model" / "fp32"
    dataset = folder / "test_case_0"
    dataset.mkdir(parents=True)
    (folder / "model.onnx").write_bytes(b"model")
    (dataset / "input_0.npy").write_bytes(b"input")
    (dataset / "output_0.npy").write_bytes(b"output")
    args = Namespace(remote_modelzoo_root=None, remote_test_data_root=None,
                     modelzoo_root=tmp_path, test_data_root=None)
    case = {"suite": "accuracy", "model_id": "model",
            "model_path": "classification/model/fp32/model.onnx", "test_config": {
                "threads": 1, "executors": 1, "concurrency": 1,
                "data_path": "classification/model/fp32"}}
    device = FakeDevice(work_root=str(tmp_path), run_id="run")
    prepared = {"cores": 8, "mapping": (tmp_path, Path("/board")), "uploaded": {}}

    assert _case_input(case, args, device, prepared) == "/board/classification/model/fp32"
    assert case["expected_datasets"] == 1


def test_ci_cleanup_failure_prevents_a_successful_job_but_preserves_case_results(tmp_path):
    class CleanupFailure(FakeDevice):
        def cleanup(self, shared_dir, shared_root):
            raise OSError("Cannot remove board workspace")

    FakeDevice.responses = [(0, PERFORMANCE), (0, PERFORMANCE)]
    arguments = invocation(tmp_path, configuration()) + ["--cleanup-work-dir"]

    assert main("performance", arguments, device_factory=CleanupFailure) == 2
    result = results(tmp_path)
    assert [case["status"] for case in result["cases"]] == ["PASS", "PASS"]
    assert result["summary"]["status"] == "ERROR"
    assert result["run"]["workspaces"]["k3"]["status"] == "error"
    assert any(error["stage"] == "cleanup" for error in result["run"]["errors"])
    assert (tmp_path / "report" / "report.html").exists()


def test_concurrent_accuracy_repeat_is_not_silently_ignored(tmp_path):
    from argparse import Namespace
    case = {"case_key": "model__accuracy__parallel", "model_id": "model",
            "model_path": "model.onnx", "target": "k3", "suite": "accuracy",
            "status": "RUNNING", "test_config": {
                "threads": 2, "executors": 2, "concurrency": 2, "repeat": 3,
                "data_path": "model", "rtol": 0.01, "atol": 0.001, "timeout_seconds": 10}}
    (tmp_path / "model.onnx").write_bytes(b"model")
    args = Namespace(remote_modelzoo_root=None, remote_test_data_root="shared-golden", modelzoo_root=tmp_path)
    prepared = {"cores": 8, "package_root": "package", "library_path": "lib"}
    device = FakeDevice(work_root=str(tmp_path), run_id="run")
    FakeDevice.responses = [(0, ACCURACY)]
    _execute_case(case, args, device, prepared, tmp_path)
    assert len(device.calls) == 1
    assert device.calls[0]["argv"][device.calls[0]["argv"].index("-r") + 1] == "3"


def test_tool_cannot_silently_reduce_requested_dataset_concurrency(tmp_path):
    from argparse import Namespace
    case = {"case_key": "model__accuracy__parallel", "model_id": "model",
            "model_path": "model.onnx", "target": "k3", "suite": "accuracy",
            "status": "RUNNING", "test_config": {
                "threads": 2, "executors": 2, "concurrency": 2, "repeat": 1,
                "data_path": "model", "rtol": 0.01, "atol": 0.001, "timeout_seconds": 10}}
    (tmp_path / "model.onnx").write_bytes(b"model")
    args = Namespace(remote_modelzoo_root=None, remote_test_data_root="shared-golden", modelzoo_root=tmp_path)
    prepared = {"cores": 8, "package_root": "package", "library_path": "lib"}
    device = FakeDevice(work_root=str(tmp_path), run_id="run")
    FakeDevice.responses = [(0, ACCURACY.replace("cases: 2", "cases: 1").replace("Succeeded: 2", "Succeeded: 1"))]
    with pytest.raises(ValueError, match="dataset"):
        _execute_case(case, args, device, prepared, tmp_path)


@pytest.mark.parametrize("requests", ["9", "11", "10.5"])
def test_performance_must_complete_exactly_the_requested_iterations(tmp_path, requests):
    document = configuration()
    document["models"]["model"]["performance"][0]["concurrency"] = 2
    incomplete = PERFORMANCE.replace("requests: 10", "requests: " + requests)
    FakeDevice.responses = [(0, incomplete), (0, PERFORMANCE)]
    assert main("performance", invocation(tmp_path, document), device_factory=FakeDevice) == 2
    assert [case["status"] for case in results(tmp_path)["cases"]] == ["ERROR", "PASS"]


@pytest.mark.parametrize("mode", ["times", "duration"])
def test_swallowed_concurrent_inference_exception_is_not_a_passing_sample(tmp_path, mode):
    document = configuration()
    config = document["models"]["model"]["performance"][0]
    config["concurrency"] = 2
    if mode == "duration":
        config.update(mode=mode, duration_seconds=1)
        del config["iterations"]
    FakeDevice.responses = [
        (0, PERFORMANCE, "PerformanceRunner::RunOneIteration caught exception: failed request"),
        (0, PERFORMANCE),
    ]
    assert main("performance", invocation(tmp_path, document), device_factory=FakeDevice) == 2
    assert [case["status"] for case in results(tmp_path)["cases"]] == ["ERROR", "PASS"]


@pytest.mark.parametrize("symlink", [False, True])
def test_golden_cannot_override_the_configured_accuracy_tolerances(tmp_path, symlink):
    from argparse import Namespace
    golden = tmp_path / "golden"
    golden.mkdir()
    (golden / "model.onnx").write_bytes(b"model")
    dataset = golden / "test_data_set_0"
    dataset.mkdir()
    for name in ("input_0.pb", "output_0.pb"):
        (dataset / name).write_bytes(b"tensor")
    override = golden / "config.txt"
    if symlink:
        override.symlink_to("absent.txt")
    else:
        override.write_text("relative_per_sample_tolerance: 1.0\n")
    args = Namespace(remote_modelzoo_root=None, remote_test_data_root=None,
                     test_data_root=tmp_path, modelzoo_root=None)
    case = {"suite": "accuracy", "model_id": "model", "test_config": {
        "threads": 1, "executors": 1, "concurrency": 1, "data_path": "golden"}}
    device = FakeDevice(work_root=str(tmp_path), run_id="run")
    with pytest.raises(ValueError, match="config.txt"):
        _case_input(case, args, device, {"cores": 8, "uploaded": {}})


def test_reusing_nonempty_output_cannot_mix_old_passing_results_into_a_new_run(tmp_path):
    document = configuration()
    document["models"]["model"]["skip"] = True
    argv = invocation(tmp_path, document)
    assert main("performance", argv, device_factory=FakeDevice) == 0
    original = (tmp_path / "report" / "run.json").read_bytes()
    assert main("performance", argv, device_factory=FakeDevice) == 2
    assert (tmp_path / "report" / "run.json").read_bytes() == original


def test_fragment_only_skipped_cases_generate_reports_with_all_source_digests(tmp_path):
    document = configuration()
    document["models"]["model"]["skip"] = True
    argv = invocation(tmp_path, {"schema_version": 1, "models": {}})[:4]
    fragment = tmp_path / "cases.0.json"
    fragment.write_text(json.dumps(document))

    assert main("performance", argv, device_factory=FakeDevice) == 0
    result = results(tmp_path)
    assert result["summary"]["skipped"] == 2
    assert result["summary"]["status"] == "SKIPPED"
    assert [Path(item["path"]).name for item in result["run"]["case_files"]] == ["cases.json", "cases.0.json"]
    plan = json.loads((tmp_path / "report" / "plan.json").read_text())
    assert result["run"]["cases_sha256"] == plan["cases_sha256"]
    assert result["run"]["case_files"] == plan["source_files"]
    assert not FakeDevice.instances


def test_malformed_fragment_still_generates_error_reports_without_connecting(tmp_path):
    document = configuration()
    document["models"]["model"]["skip"] = True
    argv = invocation(tmp_path, document)[:4]
    (tmp_path / "cases.0.json").write_text("{")

    assert main("performance", argv, device_factory=FakeDevice) == 2
    result = results(tmp_path)
    assert result["summary"]["status"] == "ERROR"
    assert "cases.0.json" in str(result["run"]["errors"])
    assert (tmp_path / "report" / "junit.xml").exists()
    assert not FakeDevice.instances


def test_performance_shape_override_reaches_native_input_generator():
    case = {"suite": "performance", "test_config": {
        "threads": 1, "mode": "times", "iterations": 1,
        "input_shapes": {"image": [1, 3, 640, 640]},
    }}
    argv = build_command(case, "package", "model.onnx")
    assert "-I" in argv
    assert argv[argv.index("--data_shape") + 1] == "image:[1,3,640,640]"


def test_performance_uses_dataset_values_and_uploads_them_with_the_model(tmp_path):
    content = configuration()
    model = content["models"]["model"]
    model["model_path"] = "speech/model/int8/model.onnx"
    config = model["performance"][0]
    config["use_dataset_inputs"] = True
    config["input_shapes"] = {"tokens": [1, 16]}
    model["performance"] = [config]
    dataset = tmp_path / "speech" / "model" / "int8" / "test_case_0"
    dataset.mkdir(parents=True)
    (dataset.parent / "model.onnx").write_bytes(b"model")
    (dataset / "input_0.pb").write_bytes(b"tokens")

    class DatasetDevice(FakeDevice):
        def upload_path(self, local, relative):
            assert local == dataset.parent
            return super().upload_path(local, relative)

    FakeDevice.responses = [(0, PERFORMANCE)]
    assert main("performance", invocation(tmp_path, content), device_factory=DatasetDevice) == 0
    command = FakeDevice.instances[0].calls[0]["argv"]
    assert "-I" not in command
    assert command[command.index("--data_shape") + 1] == "tokens:[1,16]"
    assert Path(command[-1]).name == "model.onnx"


def test_input_shapes_allowed_only_for_ort_default_performance(tmp_path):
    from types import SimpleNamespace
    from common.runner import _case_input, _resolve_epc_inputs

    model = tmp_path / "m.onnx"
    model.write_bytes(b"onnx")
    args = SimpleNamespace(
        remote_modelzoo_root="/remote/mz",
        remote_test_data_root="/remote/mz",
        modelzoo_root=tmp_path,
        test_data_root=None,
    )
    prepared = {"cores": 8, "uploaded": {}, "compiled_bundles": {}}
    perf_case = {
        "suite": "performance",
        "model_path": "m.onnx",
        "test_config": {
            "threads": 4, "executors": 1,
            "input_shapes": {"hidden_states": [1, 128, 896]},
        },
    }
    assert _case_input(perf_case, args, None, prepared) == "/remote/mz/m.onnx"

    acc_case = {
        "suite": "accuracy",
        "model_path": "m.onnx",
        "test_config": {
            "threads": 4, "executors": 1, "data_path": ".",
            "input_shapes": {"hidden_states": [1, 128, 896]},
        },
    }
    with pytest.raises(ValueError, match="ort_default performance"):
        _case_input(acc_case, args, None, prepared)

    epc_case = {
        "suite": "performance",
        "backend": "epc_tile",
        "model_path": "m.onnx",
        "test_config": {
            "backend": "epc_tile", "threads": 4, "executors": 1,
            "input_shapes": {"hidden_states": [1, 128, 896]},
        },
    }
    with pytest.raises(ValueError, match="fixed-shape"):
        _resolve_epc_inputs(epc_case, args, None, prepared, tmp_path)


def test_epc_command_and_metric_parsers():
    from common.runner import parse_epc_accuracy, parse_epc_performance

    perf_case = {
        "suite": "performance",
        "backend": "epc_tile",
        "test_config": {"backend": "epc_tile", "threads": 4, "mode": "times", "iterations": 100, "concurrency": 1},
    }
    perf_argv = build_command(perf_case, "package", "/remote/epc_model_k3_t4")
    assert perf_argv == [
        "package/bin/epc_model_runner",
        "--model", "/remote/epc_model_k3_t4",
        "--runs", "100",
        "--warmup", "10",
        "-c", "1",
    ]
    perf_metrics = parse_epc_performance(
        "ctx 0        min 3.100  mean 3.500  median 3.400  p90 3.900  max 4.200 ms  (100 runs, 10 warmup)\n"
        "wall         350.000 ms\n"
        "peak ws     128.5 MiB (VmHWM)\n"
    )
    assert perf_metrics["p50_latency_ms"] == 3.4
    assert perf_metrics["avg_latency_ms"] == 3.5
    assert perf_metrics["p90_latency_ms"] == 3.9
    assert perf_metrics["working_set_mib"] == 128.5
    assert perf_metrics["completed_requests"] == 100

    acc_case = {
        "suite": "accuracy",
        "backend": "epc_tile",
        "test_config": {
            "backend": "epc_tile", "threads": 4, "concurrency": 1,
            "rtol": 0, "atol": 0, "cosine": 0.999,
        },
    }
    acc_argv = build_command(acc_case, "package", "/remote/bundle", data_path="/remote/data")
    assert acc_argv == [
        "package/bin/epc_test_runner",
        "--epc_model", "/remote/bundle",
        "--dataset", "/remote/data",
        "--context", "1",
        "--atol", "nan",
        "--rtol", "nan",
    ]
    fp16_acc_case = {
        "suite": "accuracy",
        "backend": "epc_tile",
        "test_config": {
            "backend": "epc_tile", "threads": 4, "concurrency": 1,
            "rtol": 0.001, "atol": 0.001, "cosine": 0.999,
        },
    }
    assert build_command(fp16_acc_case, "package", "/remote/bundle", data_path="/remote/data")[-4:] == [
        "--atol", "nan", "--rtol", "nan",
    ]
    fp32_acc_case = {
        "suite": "accuracy",
        "backend": "epc_tile",
        "test_config": {
            "backend": "epc_tile", "threads": 4, "concurrency": 1,
            "rtol": 0.0001, "atol": 0.0001,
        },
    }
    assert build_command(fp32_acc_case, "package", "/remote/bundle", data_path="/remote/data")[-4:] == [
        "--atol", "0.0001", "--rtol", "0.0001",
    ]
    acc_metrics = parse_epc_accuracy("OK samples=5 compared=5 failed=0 unchecked=0\n")
    assert acc_metrics == {"models": 1, "total": 5, "succeeded": 5, "failed": 0, "not_implemented": 0}


def _write_prebuilt_bundle(path):
    path.mkdir(parents=True)
    for name in ("model.json", "model.so", "weights.safetensors"):
        (path / name).write_bytes(b"prebuilt-" + name.encode())


@pytest.mark.parametrize("flags, t4_source, compiled_threads", [
    ([], "compiled", ["4", "8"]),
    (["--no-rebuild-epc-tile"], "prebuilt", ["8"]),
])
def test_epc_tile_bundle_selection_and_run_cache(tmp_path, flags, t4_source, compiled_threads):
    modelzoo = tmp_path / "modelzoo"
    onnx_file = modelzoo / "classification" / "net" / "fp16" / "net.fp16.onnx"
    onnx_file.parent.mkdir(parents=True)
    onnx_file.write_bytes(b"onnx-bytes")

    # Fake host epc_cli script that publishes a bundle when invoked
    fake_epc_cli = tmp_path / "fake_epc_cli.py"
    fake_epc_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "threads = sys.argv[sys.argv.index('--threads') + 1]\n"
        "with pathlib.Path(__file__).with_suffix('.log').open('a') as log:\n"
        "    print(threads, file=log)\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "for name in ('model.json', 'model.so', 'weights.safetensors'):\n"
        "    (out / name).write_bytes(f'compiled-{threads}-{name}'.encode())\n",
        encoding="utf-8",
    )
    fake_epc_cli.chmod(0o755)

    # Prebuilt t4 exists; t8 is absent and must be compiled on demand.
    prebuilt = onnx_file.parent / "epc_model_k3_t4"
    _write_prebuilt_bundle(prebuilt)

    document = {
        "schema_version": 1,
        "models": {
            "net_fp16": {
                "model_path": "classification/net/fp16/net.fp16.onnx",
                "data_type": "fp16",
                "accuracy": [],
                "performance": [
                    {
                        "id": "epc_tile_k3_t4",
                        "backend": "epc_tile",
                        "target": "k3",
                        "threads": 4,
                        "bundle_path": "classification/net/fp16/epc_model_k3_t4",
                        "mode": "times",
                        "iterations": 10,
                        "samples": 1,
                        "timeout_seconds": 30,
                    },
                    {
                        "id": "epc_tile_k3_t8",
                        "backend": "epc_tile",
                        "target": "k3",
                        "threads": 8,
                        "bundle_path": "classification/net/fp16/epc_model_k3_t8",
                        "mode": "times",
                        "iterations": 10,
                        "samples": 1,
                        "timeout_seconds": 30,
                    },
                ],
            }
        },
    }
    # A second case with the same compile inputs must not invoke epc_cli again.
    configs = document["models"]["net_fp16"]["performance"]
    configs.append(dict(configs[0], id="t4_again"))
    FakeDevice.responses = [
        (0, "ctx 0 min 1.0 mean 1.2 median 1.1 p90 1.3 max 1.4 ms (10 runs, 10 warmup)\nwall 12.0 ms\npeak ws 32.0 MiB (VmHWM)\n"),
        (0, "ctx 0 min 0.8 mean 0.9 median 0.9 p90 1.0 max 1.1 ms (10 runs, 10 warmup)\nwall 9.0 ms\npeak ws 36.0 MiB (VmHWM)\n"),
    ]
    FakeDevice.responses.append(FakeDevice.responses[0])
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(document), encoding="utf-8")
    pkg = tmp_path / "ort.tar.gz"
    pkg.write_bytes(b"package")
    argv = [
        "--cases", str(cases_path),
        "--output-dir", str(tmp_path / "report"),
        "--target", "k3",
        "--backend", "epc_tile",
        "--device", "k3=board",
        "--remote-work-root", "/remote/work",
        "--modelzoo-root", str(modelzoo),
        "--execute-pkg", str(pkg),
        "--epc-cli", str(fake_epc_cli),
        *flags,
    ]
    assert main("performance", argv, device_factory=FakeDevice) == 0
    report = results(tmp_path)
    by_id = {c["config_id"]: c for c in report["cases"]}
    assert all(case["status"] == "PASS" for case in report["cases"])
    assert fake_epc_cli.with_suffix(".log").read_text().splitlines() == compiled_threads
    assert (prebuilt / "model.so").read_bytes() == b"prebuilt-model.so"
    assert by_id["epc_tile_k3_t4"]["bundle_source"] == by_id["t4_again"]["bundle_source"] == t4_source
    assert by_id["epc_tile_k3_t4"]["bundle_sha256"] == by_id["t4_again"]["bundle_sha256"]
    assert by_id["epc_tile_k3_t8"]["bundle_source"] == "compiled"
    assert by_id["epc_tile_k3_t4"]["bundle_sha256"] != by_id["epc_tile_k3_t8"]["bundle_sha256"]


def test_epc_tile_rebuild_failure_does_not_fall_back_or_block_prebuilt_mlir(tmp_path):
    document = configuration()
    document["models"]["model"]["accuracy"] = [
        {"id": backend, "backend": backend, "target": "k3", "threads": 4, "timeout_seconds": 10,
         "bundle_path": backend, "data_path": "golden", "repeat": 1, "rtol": 0, "atol": 0}
        for backend in ("epc_tile", "epc_mlir")
    ]
    for backend in ("epc_tile", "epc_mlir"):
        _write_prebuilt_bundle(tmp_path / backend)
    compiler = tmp_path / "epc_cli"
    compiler.write_text("#!/bin/sh\nexit 3\n")
    compiler.chmod(0o755)
    argv = invocation(tmp_path, document) + [
        "--backend", "epc_tile", "--backend", "epc_mlir", "--rebuild-epc-tile",
        "--epc-cli", str(compiler), "--remote-test-data-root", "datasets",
    ]
    FakeDevice.responses = [(0, "OK samples=2 compared=2 failed=0 unchecked=0\n")]

    assert main("accuracy", argv, device_factory=FakeDevice) == 2
    tile, mlir = results(tmp_path)["cases"]
    assert tile["status"] == "ERROR" and not tile["executed"]
    assert "epc_cli compilation failed (exit 3)" in tile["message"]
    assert mlir["status"] == "PASS" and mlir["bundle_source"] == "prebuilt"
    assert len(FakeDevice.instances[0].calls) == 1
