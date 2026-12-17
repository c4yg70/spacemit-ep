"""Run explicit model cases and finalize their reports."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import subprocess
import sys
import tarfile
import time
import uuid

from common.config import load_cases
from common.cleanup import cleanup_workspaces
from common.report import generate_reports, save_case, write_json


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _case_backend(case):
    return case.get("backend") or (case.get("test_config") or {}).get("backend", "ort_default")


def _is_epc_backend(case):
    return _case_backend(case) in ("epc_tile", "epc_mlir")


def _bundle_ready(path):
    path = Path(path)
    return all((path / name).is_file() for name in ("model.json", "model.so", "weights.safetensors"))


def _bundle_digest(bundle_dir):
    bundle_dir = Path(bundle_dir)
    lines = []
    for file_path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(bundle_dir).as_posix()
        if rel == "SHA256SUMS":
            continue
        lines.append(f"{_digest(file_path)}  {rel}\n")
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def build_command(case, package_root, model_path, data_path=None):
    """Keep ORT threads, EP threads, and simultaneous requests distinct."""
    config = case["test_config"]
    if _is_epc_backend(case):
        if case["suite"] == "performance":
            if config["mode"] != "times":
                raise ValueError("EPC performance runner currently supports only mode=times")
            return [
                str(PurePosixPath(package_root) / "bin" / "epc_model_runner"),
                "--model", str(model_path),
                "--runs", str(config["iterations"]),
                "--warmup", "10",
                "-c", str(config.get("concurrency", 1)),
            ]
        if not data_path:
            raise ValueError("EPC accuracy runner requires a dataset directory")
        argv = [
            str(PurePosixPath(package_root) / "bin" / "epc_test_runner"),
            "--epc_model", str(model_path),
            "--dataset", str(data_path),
            "--context", str(config.get("concurrency", 1)),
        ]
        if "cosine" in config:
            argv += ["--atol", "nan", "--rtol", "nan"]
        else:
            argv += ["--atol", str(config["atol"]), "--rtol", str(config["rtol"])]
        return argv

    options = " ".join((
        f"SPACEMIT_EP_INTRA_THREAD_NUM|{config['threads']}",
        f"SPACEMIT_EP_INTER_THREAD_NUM|{config.get('executors', 1)}",
    ))
    binary = "onnxruntime_perf_test" if case["suite"] == "performance" else "onnx_test_runner"
    library = str(PurePosixPath(package_root) / "lib" / "libonnxruntime_ep_spacemit.so")
    argv = [str(PurePosixPath(package_root) / "bin" / binary)]
    if case["suite"] == "performance":
        argv += ["--plugin_ep_libs", "spacemit_ep|" + library,
                 "--plugin_eps", "SpacemiTExecutionProvider", "--plugin_ep_options", options]
        argv += ["-x", "1", "-m", config["mode"], "-s"]
        if not config.get("use_dataset_inputs"):
            argv.append("-I")
        if config.get("input_shapes"):
            shapes = " ".join(f"{name}:[{','.join(map(str, shape))}]"
                              for name, shape in config["input_shapes"].items())
            argv += ["--data_shape", shapes]
        argv += (["-r", str(config["iterations"])] if config["mode"] == "times"
                 else ["-t", str(config["duration_seconds"])])
    else:
        argv += ["-l", library, "-e", "SpacemiTExecutionProvider", "-i", options,
                 "-j", "1", "-r", str(config["repeat"]),
                 "-t", str(config["rtol"]), "-a", str(config["atol"])]
        if "cosine" in config:
            argv += ["--cosine", str(config["cosine"])]
    # Keep ORT's pre-partition QDQ rewrite identical in the accuracy and performance tools.
    argv += ["-C", "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 "
                   "optimization.disable_specified_optimizers|WeightBiasQuantization"]
    argv += ["-c", str(config.get("concurrency", 1)), str(model_path)]
    return argv


def _number(text, expression):
    matches = re.findall(expression, text, re.MULTILINE)
    if not matches:
        raise ValueError(f"Missing metric: {expression}")
    value = float(matches[-1])
    if not math.isfinite(value) or value < 0:
        raise ValueError("Nonfinite or negative metric")
    return value


def parse_performance(text):
    """Read complete samples; infer throughput only from wall-clock time."""
    # ORT's concurrent workers log these failures but can still return exit code 0.
    if "PerformanceRunner::RunOneIteration caught exception:" in text:
        raise ValueError("Performance runner reported an inference exception")
    number = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
    metrics = {"avg_latency_ms": _number(text, r"^Average inference time cost(?: total)?:\s*" + number + r"\s*ms")}
    for label, key in (("Min", "min"), ("Max", "max"), ("P50", "p50"), ("P95", "p95")):
        metrics[f"{key}_latency_ms"] = _number(text, rf"^{label} Latency:\s*" + number + r"\s*s") * 1000
    metrics["working_set_mib"] = _number(text, r"^Peak working set size:\s*" + number + r"\s*bytes") / 2**20
    requests = _number(text, r"^Total inference requests:\s*" + number)
    duration = _number(text, r"^Total inference run time:\s*" + number + r"\s*s")
    if requests <= 0 or not requests.is_integer() or duration <= 0:
        raise ValueError("Performance sample did not complete requests")
    metrics["completed_requests"] = int(requests)
    metrics["throughput_rps"] = requests / duration
    return metrics


def parse_epc_performance(text):
    """Parse epc_model_runner latency, wall-clock throughput, and peak working set."""
    number = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
    row_pattern = (
        r"^(?:all ctxs|ctx\s+[0-9]+)\s+"
        + r"min\s+" + number + r"\s+"
        + r"mean\s+" + number + r"\s+"
        + r"median\s+" + number + r"\s+"
        + r"p90\s+" + number + r"\s+"
        + r"max\s+" + number + r"\s+ms\s+\(([0-9]+)\s+runs"
    )
    matches = re.findall(row_pattern, text, re.MULTILINE)
    if not matches:
        raise ValueError("Missing latency summary from epc_model_runner output")
    min_ms, mean_ms, median_ms, p90_ms, max_ms, runs_str = matches[-1]
    values = [float(v) for v in (min_ms, mean_ms, median_ms, p90_ms, max_ms)]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Nonfinite or negative EPC latency metric")
    completed = int(runs_str)
    wall_ms = _number(text, r"^wall\s+" + number + r"\s*ms")
    if completed <= 0 or wall_ms <= 0:
        raise ValueError("EPC performance sample did not complete requests")
    metrics = {
        "min_latency_ms": values[0],
        "avg_latency_ms": values[1],
        "p50_latency_ms": values[2],
        "p90_latency_ms": values[3],
        "max_latency_ms": values[4],
        "completed_requests": completed,
        "throughput_rps": completed / (wall_ms / 1000.0),
    }
    ws_matches = re.findall(r"^peak ws\s+" + number + r"\s*MiB\s*\(VmHWM\)", text, re.MULTILINE)
    if ws_matches:
        ws = float(ws_matches[-1])
        if not math.isfinite(ws) or ws < 0:
            raise ValueError("Nonfinite or negative EPC working set metric")
        metrics["working_set_mib"] = ws
    return metrics


def parse_epc_accuracy(text):
    """Parse epc_test_runner summary line and reject unchecked outputs."""
    match = re.findall(
        r"^(OK|FAIL)\s+samples=([0-9]+)\s+compared=([0-9]+)\s+failed=([0-9]+)\s+unchecked=([0-9]+)$",
        text,
        re.MULTILINE,
    )
    if not match:
        raise ValueError("Missing summary from epc_test_runner output")
    _, samples_s, compared_s, failed_s, unchecked_s = match[-1]
    samples, compared, failed, unchecked = int(samples_s), int(compared_s), int(failed_s), int(unchecked_s)
    if samples <= 0 or compared <= 0:
        raise ValueError("EPC accuracy runner compared zero outputs")
    if unchecked != 0:
        raise ValueError("EPC accuracy runner left outputs without references")
    return {
        "models": 1,
        "total": samples,
        "succeeded": max(0, samples - failed),
        "failed": failed,
        "not_implemented": 0,
    }


def parse_accuracy(text):
    """Require a complete runner summary instead of guessing from cosine logs."""
    fields = {key: int(_number(text, rf"^\s*{label}:\s*([0-9]+)"))
              for label, key in (("Models", "models"), ("Total test cases", "total"),
                                 ("Succeeded", "succeeded"), ("Failed", "failed"),
                                 ("Not implemented", "not_implemented"))}
    if fields["models"] != 1 or fields["total"] <= 0:
        raise ValueError("Expected exactly one model with at least one test dataset")
    if fields["succeeded"] + fields["failed"] + fields["not_implemented"] != fields["total"]:
        raise ValueError("Accuracy summary does not account for all test datasets")
    unchecked = re.findall(r"^\s*Unchecked outputs:[ \t]*([0-9]+)[ \t]*$", text, re.MULTILINE)
    if unchecked and int(unchecked[-1]):
        raise ValueError("Runner left outputs without references in an accuracy case")
    return fields


def _mapping(value):
    if "=" not in value:
        raise ValueError("Expected NAME=VALUE binding")
    left, right = value.split("=", 1)
    if not left or not right:
        raise ValueError("Binding names and values must be nonempty")
    return left, right


def _shared_path(path, mapping):
    server, board = mapping
    relative = Path(path).resolve().relative_to(server)
    return str(PurePosixPath(board).joinpath(*relative.parts))


def _unpack(package, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(package) as archive:
        archive.extractall(destination, filter="data")
    roots = [path for path in destination.iterdir() if path.is_dir()]
    if len(roots) != 1:
        raise ValueError("Package must have one top-level directory")
    return roots[0]


def _prepare(device, target, args, output, run):
    info = device.probe(target)
    if not args.execute_pkg or not args.execute_pkg.is_file():
        raise ValueError("--execute-pkg must name an existing ORT archive")
    if args.nfs_map:
        server, board = _mapping(args.nfs_map)
        mapping = (Path(server).resolve(), PurePosixPath(board))
        if not mapping[0].is_absolute() or not mapping[1].is_absolute():
            raise ValueError("NFS roots must be absolute")
        relative = PurePosixPath(device.work_dir).relative_to(mapping[1])
        shared = mapping[0].joinpath(*relative.parts)
        shared.mkdir(parents=True, exist_ok=True)
        # Only this unique run directory needs writes from an NFS root-squashed UID.
        shared.chmod(0o777)
        token = uuid.uuid4().hex
        (shared / "nfs-check").write_text(token)
        check = device.execute(
            argv=["cat", str(PurePosixPath(device.work_dir) / "nfs-check")], env={},
            cwd=device.work_dir, case_key="nfs-check", timeout=30, output=output,
        )
        if check["returncode"] or check["stdout"].strip() != token:
            raise ValueError("NFS mapping does not expose the same work directory on the device")
        package = _unpack(args.execute_pkg, shared / "ort")
        libraries = []
        if args.runtime_pkg:
            runtime = _unpack(args.runtime_pkg, shared / "runtime")
            libraries.append(_shared_path(runtime / "lib", mapping))
        libraries.append(_shared_path(package / "lib", mapping))
        deployed = {"package_root": _shared_path(package, mapping),
                    "library_path": ":".join(libraries), "mapping": mapping,
                    "shared_work_dir": shared}
    else:
        deployed = device.deploy(args.execute_pkg, args.runtime_pkg)
    info["package_sha256"] = _digest(args.execute_pkg)
    if args.runtime_pkg:
        info["runtime_sha256"] = _digest(args.runtime_pkg)
    run.setdefault("devices", {})[target] = info
    return dict(deployed, cores=info["cores"], uploaded={}, compiled_bundles={})


def _case_input(case, args, device, prepared):
    config = case["test_config"]
    if config.get("input_shapes") and case["suite"] != "performance":
        raise ValueError("input_shapes is only supported for ort_default performance cases; accuracy uses golden NPY shapes")
    if config["threads"] * config["executors"] > prepared["cores"]:
        raise ValueError("Requested EP threads/executors exceed the device's available cores")
    remote = args.remote_modelzoo_root if case["suite"] == "performance" else args.remote_test_data_root
    relative = case["model_path"] if case["suite"] == "performance" else config["data_path"]
    if remote:
        path = str(PurePosixPath(remote) / relative)
        if case["suite"] == "accuracy":
            if args.modelzoo_root is None:
                raise ValueError("Remote accuracy data requires --modelzoo-root to verify model identity")
            case["expected_datasets"] = device.validate_accuracy(
                path, config["concurrency"], _digest(args.modelzoo_root / case["model_path"]),
            )
        return path
    root = args.modelzoo_root if case["suite"] == "performance" else (args.test_data_root or args.modelzoo_root)
    if root is None:
        raise ValueError("A model/data root is required for this case")
    local = root / relative
    if not local.exists():
        raise ValueError(f"Model/data does not exist: {local}")
    if case["suite"] == "accuracy":
        overrides = local / "config.txt"
        if overrides.exists() or overrides.is_symlink():
            raise ValueError("Golden config.txt could override case tolerances or post_processing")
        models = list(local.glob("*.onnx"))
        datasets = list(local.glob("test_data_set_*")) + list(local.glob("test_case_*"))
        if len(models) != 1 or not datasets:
            raise ValueError("Accuracy data must contain one ONNX model and test datasets")
        if len(datasets) < config["concurrency"]:
            raise ValueError("Not enough distinct datasets for the requested concurrency")
        case["expected_datasets"] = len(datasets)
        if args.modelzoo_root and _digest(models[0]) != _digest(args.modelzoo_root / case["model_path"]):
            raise ValueError("Golden data model differs from the configured model")
        for dataset in datasets:
            suffix = "npy" if any(dataset.glob("input_*.npy")) else "pb"
            inputs = list(dataset.glob(f"input_*.{suffix}"))
            outputs = list(dataset.glob(f"output_*.{suffix}"))
            if not inputs or not outputs or not all(path.is_file() for path in inputs + outputs):
                raise ValueError(f"Golden input/output is missing or invalid: {dataset.name}")
    if prepared.get("mapping"):
        return _shared_path(local, prepared["mapping"])
    use_dataset_inputs = config.get("use_dataset_inputs", False)
    upload = local.parent if use_dataset_inputs else local
    key = (case["suite"], str(upload.resolve()))
    if key not in prepared["uploaded"]:
        suffix = hashlib.sha256(key[1].encode()).hexdigest()[:16]
        prepared["uploaded"][key] = device.upload_path(upload, f"inputs/{case['suite']}/{case['model_id']}-{suffix}")
    remote_path = prepared["uploaded"][key]
    return str(PurePosixPath(remote_path) / local.name) if use_dataset_inputs else remote_path


def _compile_epc_bundle(case, args, prepared, output):
    """Compile once per configuration within this run, sharing its CLI and options."""
    if not args.epc_cli or not Path(args.epc_cli).is_file():
        raise ValueError("EPC compilation requires --epc-cli pointing to a host epc_cli binary")
    if args.modelzoo_root is None:
        raise ValueError("EPC compilation requires --modelzoo-root")
    local_onnx = args.modelzoo_root / case["model_path"]
    if not local_onnx.is_file():
        raise ValueError(f"ONNX model does not exist for EPC compilation: {local_onnx}")

    config = case["test_config"]
    backend = _case_backend(case)
    cache_key = (case["model_path"], backend, case["target"], config["threads"])
    cached = prepared["compiled_bundles"].get(cache_key)
    if cached is not None and _bundle_ready(cached):
        return cached

    base_dir = prepared.get("shared_work_dir") or output
    bundle_name = f"{case['model_id']}__{backend}__{case['target']}_t{config['threads']}"
    bundle_dir = Path(base_dir) / "epc_bundles" / bundle_name
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)

    cli_backend = "tile_compiler" if backend == "epc_tile" else "spine_mlir"
    cmd = [
        str(args.epc_cli),
        "--model", str(local_onnx),
        "--output", str(bundle_dir),
        "--threads", str(config["threads"]),
        "--target", "spacemit-" + case["target"],
        "--backend", cli_backend,
    ]
    if getattr(args, "epc_options", None):
        cmd += ["--options", args.epc_options]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not _bundle_ready(bundle_dir):
        detail = (result.stderr or result.stdout or "").strip()
        raise ValueError(
            f"epc_cli compilation failed (exit {result.returncode}): {detail}"
        )
    prepared["compiled_bundles"][cache_key] = bundle_dir
    return bundle_dir


def _resolve_epc_inputs(case, args, device, prepared, output):
    """Select the EPC bundle and resolve the accuracy dataset when needed."""
    config = case["test_config"]
    if config.get("input_shapes"):
        raise ValueError("Prepare fixed-shape models and golden datasets for input_shapes configurations")
    if config["threads"] * config["executors"] > prepared["cores"]:
        raise ValueError("Requested EP threads/executors exceed the device's available cores")

    local_bundle = None
    bundle_path = config.get("bundle_path")
    rebuild_tile = _case_backend(case) == "epc_tile" and args.rebuild_epc_tile
    if not rebuild_tile and bundle_path and args.modelzoo_root is not None:
        candidate = args.modelzoo_root / bundle_path
        if _bundle_ready(candidate):
            local_bundle = candidate
            case["bundle_source"] = "prebuilt"

    if local_bundle is None:
        local_bundle = _compile_epc_bundle(case, args, prepared, output)
        case["bundle_source"] = "compiled"

    case["bundle_sha256"] = _bundle_digest(local_bundle)
    if prepared.get("mapping"):
        remote_bundle = _shared_path(local_bundle, prepared["mapping"])
    else:
        key = ("epc_bundle", str(local_bundle.resolve()))
        if key not in prepared["uploaded"]:
            suffix = hashlib.sha256(key[1].encode()).hexdigest()[:16]
            prepared["uploaded"][key] = device.upload_path(
                local_bundle, f"inputs/epc_bundles/{case['model_id']}-{suffix}"
            )
        remote_bundle = prepared["uploaded"][key]

    remote_data = None
    if case["suite"] == "accuracy":
        remote_data = _case_input(case, args, device, prepared)
    return remote_bundle, remote_data


def _execute_case(case, args, device, prepared, output):
    is_epc = _is_epc_backend(case)
    if is_epc:
        model_path, data_path = _resolve_epc_inputs(case, args, device, prepared, output)
        command = build_command(case, prepared["package_root"], model_path, data_path=data_path)
    else:
        model_path = _case_input(case, args, device, prepared)
        command = build_command(case, prepared["package_root"], model_path)
    config = case["test_config"]
    case["command"] = command
    samples = []
    case["samples"] = samples
    count = config["samples"] if case["suite"] == "performance" else 1
    for index in range(count):
        case["executed"] = True
        result = device.execute(
            argv=command, env={"LD_LIBRARY_PATH": prepared["library_path"],
                               "SPERT_BACKEND": "spacemit-" + case["target"]},
            cwd=prepared["package_root"], case_key=case["case_key"],
            timeout=config["timeout_seconds"], output=output,
        )
        case.update({field: result.get(field) for field in ("returncode", "stdout_log", "stderr_log")})
        text = result["stdout"] + "\n" + result["stderr"]
        if case["suite"] == "accuracy":
            metrics = parse_epc_accuracy(text) if is_epc else parse_accuracy(text)
            if metrics["total"] != case["expected_datasets"] or metrics["total"] < config["concurrency"]:
                raise ValueError("Runner did not exercise the expected number of distinct datasets")
            case["metrics"] = metrics
            status = "FAIL" if metrics["failed"] or metrics["not_implemented"] else "PASS"
            if result["returncode"] and status == "PASS":
                raise ValueError("Runner exited nonzero despite a passing summary")
        else:
            if result["returncode"]:
                raise ValueError(f"Performance process exited with status {result['returncode']}")
            metrics = parse_epc_performance(text) if is_epc else parse_performance(text)
            expected_reqs = config["iterations"] * (config.get("concurrency", 1) if is_epc else 1)
            if config["mode"] == "times" and metrics["completed_requests"] != expected_reqs:
                raise ValueError("Performance runner did not complete the requested iterations")
            status = "PASS"
        samples.append(dict(metrics=metrics, sample=index + 1,
                            stdout_log=result.get("stdout_log"), stderr_log=result.get("stderr_log")))
        save_case(output, case)
        if status == "FAIL":
            break
    case["status"] = status
    if case["suite"] == "performance":
        case["metrics"] = {key: statistics.median(sample["metrics"][key] for sample in samples) for key in samples[0]["metrics"]}
        if "working_set_mib" in samples[0]["metrics"]:
            case["metrics"]["working_set_mib"] = max(sample["metrics"]["working_set_mib"] for sample in samples)
    else:
        case["metrics"] = {key: sum(sample["metrics"][key] for sample in samples)
                           for key in ("total", "succeeded", "failed", "not_implemented")}
        case["metrics"].update(models=1, rounds=len(samples))
    case["message"] = "Completed" if case["status"] == "PASS" else "Model output comparison failed"


def _parser(suite):
    parser = argparse.ArgumentParser(description=f"Run whole-model {suite} tests over SSH")
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target", action="append", choices=("k1", "k3", "k3-x100"), default=[])
    parser.add_argument("--backend", action="append", choices=("ort_default", "epc_tile", "epc_mlir"), default=[])
    parser.add_argument("--case-filter", action="append", default=[])
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--device", action="append", default=[], metavar="TARGET=SSH_HOST")
    parser.add_argument("--ssh-config", type=Path)
    parser.add_argument("--password-env", default="SPACEMIT_CI_SSH_PASSWORD")
    parser.add_argument("--known-hosts", type=Path)
    parser.add_argument("--remote-work-root")
    parser.add_argument("--cleanup-work-dir", action="store_true",
                        help="Remove this run's board workspace after execution; retain local reports")
    parser.add_argument("--nfs-map", metavar="SERVER_ROOT=BOARD_ROOT")
    parser.add_argument("--execute-pkg", type=Path)
    parser.add_argument("--runtime-pkg", type=Path)
    parser.add_argument("--rebuild-epc-tile", action=argparse.BooleanOptionalAction, default=True,
                        help="Rebuild epc_tile bundles from ONNX even when bundle_path is available (default: enabled)")
    parser.add_argument("--epc-cli", type=Path, help="Host epc_cli binary for EPC bundle compilation")
    parser.add_argument("--epc-options", default="", help="Provider options passed to epc_cli --options")
    parser.add_argument("--modelzoo-root", type=Path)
    parser.add_argument("--test-data-root", type=Path, help="Accuracy data root (default: --modelzoo-root)")
    parser.add_argument("--remote-modelzoo-root")
    parser.add_argument("--remote-test-data-root")
    return parser


def main(suite, argv=None, device_factory=None):
    args = _parser(suite).parse_args(argv)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        print("Output directory must be empty; choose a new directory or use report.py --recover", file=sys.stderr)
        return 2
    selected_backends = args.backend or ["ort_default"]
    run_id = "ci-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run = {"suite": suite, "run_id": run_id, "started_at": _now(), "errors": [],
           "case_filters": args.case_filter, "targets": args.target, "backends": selected_backends}
    plan = {"cases": [], "discovered": 0, "filtered_out": 0}
    devices, prepared, unavailable = {}, {}, {}
    interrupted = False
    write_json(output / "run.json", run)
    write_json(output / "plan.json", plan)
    try:
        plan = load_cases(args.cases, suite, args.target, args.case_filter, args.tag, selected_backends)
        run["cases_sha256"] = plan["cases_sha256"]
        run["case_files"] = plan["source_files"]
        write_json(output / "plan.json", plan)
        for case in plan["cases"]:
            save_case(output, case)
        bindings = dict(_mapping(value) for value in args.device)
        for case in plan["cases"]:
            if case["status"] != "PENDING":
                continue
            target = case["target"]
            start = time.monotonic()
            case.update(status="RUNNING", started_at=_now())
            save_case(output, case)
            try:
                if target in unavailable:
                    raise ValueError(unavailable[target])
                if target not in devices:
                    if target not in bindings or not args.remote_work_root:
                        raise ValueError("An explicit device binding and --remote-work-root are required")
                    if device_factory is None:
                        from common.device import SSHDevice
                        device_factory = SSHDevice
                    devices[target] = device_factory(
                        host=bindings[target], work_root=args.remote_work_root, run_id=run_id + "-" + target,
                        ssh_config=args.ssh_config, password_env=args.password_env,
                        known_hosts=args.known_hosts or output / "known_hosts",
                    )
                    if args.cleanup_work_dir:
                        run.setdefault("workspaces", {})[target] = {
                            "host": bindings[target], "work_root": args.remote_work_root,
                            "run_id": run_id + "-" + target, "nfs_map": args.nfs_map,
                            "ssh_config": str(args.ssh_config) if args.ssh_config else None,
                            "password_env": args.password_env,
                            "known_hosts": str(args.known_hosts or output / "known_hosts"),
                            "status": "pending",
                        }
                        # after_script must find the owned directory even if preparation is interrupted.
                        write_json(output / "run.json", run)
                    try:
                        prepared[target] = _prepare(devices[target], target, args, output, run)
                    except Exception as error:
                        unavailable[target] = str(error)
                        raise
                _execute_case(case, args, devices[target], prepared[target], output)
            except Exception as error:
                case.update(status="ERROR", error_kind=type(error).__name__, message=str(error), metrics=None)
                for field in ("stdout_log", "stderr_log"):
                    if getattr(error, field, None):
                        case[field] = getattr(error, field)
                if getattr(error, "unavailable", False):
                    unavailable[target] = str(error)
            finally:
                case.update(finished_at=_now(), duration_seconds=time.monotonic() - start)
                save_case(output, case)
                print(f"{case['status']}: {case['case_key']} {case['message']}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        run["errors"].append({"stage": "interrupt", "message": "Interrupted by user"})
    except Exception as error:
        run["errors"].append({"stage": "run", "message": str(error)})
    finally:
        if args.cleanup_work_dir:
            cleanup_workspaces(run, devices)
        for device in devices.values():
            try:
                device.close()
            except Exception as error:
                run["errors"].append({"stage": "cleanup", "message": str(error)})
        run["finished_at"] = _now()
        write_json(output / "run.json", run)
    code = generate_reports(output, recover=True)
    print(f"Reports: {output / 'report.html'}", flush=True)
    return 130 if interrupted else code
