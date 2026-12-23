#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run SpacemiT-EP ONNX E2E model tests for TileCompiler AOT EPC and Default EP.

Uses Python 3.12+ standard library only. Supports split cross-compilation CI:
  - --mode compile: cross-compile EPC bundles on x86_64 host via epc_cli.
  - --mode run:     execute pre-compiled bundles + Default EP on target/host.
  - --mode all:     compile and execute locally in one invocation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fnmatch
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fetch_models import (  # noqa: E402
    AssetError,
    DEFAULT_MANIFEST,
    ENV_ASSETS_DIR,
    ENV_CACHE_DIR,
    ENV_DEPS_SOURCE,
    ManifestError,
    VALID_SOURCES,
    load_manifest,
    resolve_asset_root,
)


VALID_TARGETS = ("spacemit-k1", "spacemit-k3", "spacemit-k3-x100", "host")
_EPC_SUMMARY_RE = re.compile(
    r"^(OK|FAIL)\s+samples=([0-9]+)\s+compared=([0-9]+)\s+failed=([0-9]+)\s+unchecked=([0-9]+)$",
    re.MULTILINE,
)
_EPC_OUTPUT_METRIC_RE = re.compile(
    r"^(?P<label>\S+/output_[0-9]+)\s+(?P<status>PASS|FAIL)\s+"
    r"cosine=(?P<cosine>\S+)\s+max_abs=(?P<max_abs>\S+)\s+max_rel=(?P<max_rel>\S+)\s+"
    r"mismatches=(?P<mismatches>[0-9]+)\s+nonfinite=(?P<nonfinite>[0-9]+)$",
    re.MULTILINE,
)
_BUNDLE_REQUIRED_FILES = ("model.json", "model.so", "weights.safetensors")


class ConfigError(RuntimeError):
    """Raised on invalid CLI arguments, missing tools, or infra setup errors."""


@dataclass
class ToolPaths:
    epc_cli: Path | None = None
    epc_test_runner: Path | None = None
    epc_model_runner: Path | None = None
    ccpkg_dir: Path | None = None


@dataclass
class StepCommand:
    kind: str  # "generate" | "compile" | "test_runner" | "standalone_runner"
    argv: list[str]
    env_overrides: dict[str, str | None] = field(default_factory=dict)


@dataclass
class ExecutionUnit:
    case: dict[str, Any]
    backend: str
    threads: int
    mode: str
    bundle_dir: Path | None = None
    model_path: Path | None = None
    data_path: Path | None = None
    steps: list[StepCommand] = field(default_factory=list)
    skip_reason: str | None = None


@dataclass
class UnitResult:
    case_id: str
    backend: str
    threads: int
    mode: str
    status: str  # "PASS" | "FAIL" | "ERROR" | "SKIP"
    elapsed_s: float
    detail: str


def _first_existing_file(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_tools(args: argparse.Namespace) -> ToolPaths:
    """Resolve EPC tool binaries and optional ccpkg directory."""
    build_dir = args.build_dir.expanduser().resolve() if args.build_dir else None

    def _pick(explicit: Path | None, rel_candidates: list[str]) -> Path | None:
        if explicit is not None:
            return explicit.expanduser().resolve()
        if build_dir is not None:
            return _first_existing_file([build_dir / rel for rel in rel_candidates])
        return None

    epc_cli = _pick(
        args.epc_cli,
        ["tools/epc_cli/epc_cli", "tools/epc_aot/epc_cli", "installed/tools/epc_aot/epc_cli", "bin/epc_cli"],
    )
    epc_test_runner = _pick(
        args.epc_test_runner,
        ["tools/epc_test_runner", "installed/bin/epc_test_runner", "bin/epc_test_runner"],
    )
    epc_model_runner = _pick(
        args.epc_model_runner,
        ["samples/epc_model_runner", "installed/bin/epc_model_runner", "bin/epc_model_runner"],
    )

    ccpkg_dir: Path | None = None
    if args.ccpkg_dir is not None:
        ccpkg_dir = args.ccpkg_dir.expanduser().resolve()
    elif build_dir is not None:
        for rel in ("ccpkg", "installed/ccpkg"):
            candidate = build_dir / rel
            if candidate.is_dir():
                ccpkg_dir = candidate.resolve()
                break

    return ToolPaths(
        epc_cli=epc_cli,
        epc_test_runner=epc_test_runner,
        epc_model_runner=epc_model_runner,
        ccpkg_dir=ccpkg_dir,
    )


def build_runtime_env(
    build_dir: Path | None,
    ld_library_path: str | None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct clean subprocess environment with deduplicated LD_LIBRARY_PATH."""
    env = dict(os.environ if base_env is None else base_env)
    entries: list[str] = []

    def _add(raw_path: str) -> None:
        cleaned = raw_path.strip()
        if cleaned and cleaned not in entries:
            entries.append(cleaned)

    if ld_library_path:
        for part in ld_library_path.split(":"):
            _add(part)

    if build_dir is not None:
        root = build_dir.expanduser().resolve()
        candidate_dirs = [
            root / "src",
            root / "src" / "epc_runtime",
            root / "src" / "spine_kernel_ext",
            root / "installed" / "lib",
            root / "lib",
            root / "_deps" / "onnxruntime_sdk-src" / "lib",
        ]
        deps_dir = root / "_deps"
        if deps_dir.is_dir():
            for child in sorted(deps_dir.glob("spine_runtime*")):
                lib_dir = child / "lib"
                inc_dir = child / "include"
                if lib_dir.is_dir():
                    candidate_dirs.append(lib_dir)
                    cur_lib = env.get("LIBRARY_PATH", "")
                    lib_parts = [p for p in cur_lib.split(":") if p]
                    if str(lib_dir) not in lib_parts:
                        env["LIBRARY_PATH"] = ":".join([str(lib_dir), *lib_parts])
                if inc_dir.is_dir():
                    cur_inc = env.get("CPLUS_INCLUDE_PATH", "")
                    inc_parts = [p for p in cur_inc.split(":") if p]
                    if str(inc_dir) not in inc_parts:
                        env["CPLUS_INCLUDE_PATH"] = ":".join([str(inc_dir), *inc_parts])
        for directory in candidate_dirs:
            if directory.is_dir():
                _add(str(directory))

        if not env.get("SPACEMIT_EP_LIB"):
            ep_lib = _first_existing_file(
                [
                    root / "src" / "libonnxruntime_ep_spacemit.so",
                    root / "installed" / "lib" / "libonnxruntime_ep_spacemit.so",
                    root / "lib" / "libonnxruntime_ep_spacemit.so",
                ]
            )
            if ep_lib is not None:
                env["SPACEMIT_EP_LIB"] = str(ep_lib)

    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        for part in existing.split(":"):
            _add(part)

    if entries:
        env["LD_LIBRARY_PATH"] = ":".join(entries)
    return env


def merge_provider_options(ccpkg_dir: Path | None, extra_options: str | None) -> str:
    """Merge provider option KEY|VALUE pairs cleanly without duplicate keys."""
    pairs: dict[str, str] = {}
    if ccpkg_dir is not None:
        pairs["SPACEMIT_EPC_DEVICE_CCPKG_DIR"] = str(ccpkg_dir)

    if extra_options and extra_options.strip():
        tokens = extra_options.strip().split()
        for token in tokens:
            if "|" not in token:
                raise ConfigError(f"invalid --epc-options token {token!r}: expected KEY|VALUE")
            key, value = token.split("|", 1)
            if not key or not value:
                raise ConfigError(f"invalid --epc-options token {token!r}: key and value must be nonempty")
            pairs[key] = value

    return " ".join(f"{k}|{v}" for k, v in pairs.items())


def select_cases(
    manifest: dict[str, Any],
    *,
    tier: str,
    backend: str,
    case_filters: list[str] | None,
) -> list[dict[str, Any]]:
    """Filter manifest cases by tier, backend availability, and optional ID globs."""
    allowed_tiers = {"fast"} if tier == "fast" else {"fast", "full"}
    selected: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        if case["tier"] not in allowed_tiers:
            continue
        if backend != "all" and backend not in case["backends"]:
            continue
        if case_filters and not any(fnmatch.fnmatchcase(case["id"], pattern) for pattern in case_filters):
            continue
        selected.append(case)
    return selected


def _tolerance_args(case: dict[str, Any]) -> list[str]:
    if case["cosine"] is not None:
        return ["--atol", "nan", "--rtol", "nan"]
    return ["--atol", str(case["atol"]), "--rtol", str(case["rtol"])]


def _bundle_ready(bundle_dir: Path) -> bool:
    return all((bundle_dir / name).is_file() for name in _BUNDLE_REQUIRED_FILES)


def _target_tag(target: str | None) -> str:
    return target if target else "host"


def _generated_paths(bundle_root: Path, case_id: str) -> tuple[Path, Path]:
    gen_dir = bundle_root / "_generated" / case_id
    return gen_dir / "model.onnx", gen_dir / "dataset"


def build_execution_plan(
    cases: list[dict[str, Any]],
    *,
    manifest_dir: Path,
    asset_roots: dict[str, Path | None],
    missing_asset_reasons: dict[str, str],
    bundle_root: Path,
    mode: str,
    backend_filter: str,
    target: str | None,
    tools: ToolPaths,
    epc_options: str,
    python_bin: str,
    dry_run: bool,
) -> list[ExecutionUnit]:
    """Build deterministic execution units and commands for all selected cases."""
    epc_cli_bin = str(tools.epc_cli) if tools.epc_cli else "<epc_cli>"
    test_runner_bin = str(tools.epc_test_runner) if tools.epc_test_runner else "<epc_test_runner>"
    model_runner_bin = str(tools.epc_model_runner) if tools.epc_model_runner else "<epc_model_runner>"
    tag = _target_tag(target)
    run_env: dict[str, str | None] = {}
    if target == "host":
        run_env = {"SPERT_BACKEND": None}
    elif target:
        run_env = {"SPERT_BACKEND": target}

    units: list[ExecutionUnit] = []
    for case in cases:
        case_backends = case["backends"] if backend_filter == "all" else [backend_filter]
        if mode == "compile":
            # Only TileCompiler AOT has an offline compile phase.
            case_backends = [b for b in case_backends if b == "tile_compiler"]
            if not case_backends:
                continue

        if case["skip"]:
            reason = case["skip_reason"] or "skipped by manifest"
            for case_backend in case_backends:
                for threads in case["threads"]:
                    units.append(
                        ExecutionUnit(
                            case=case,
                            backend=case_backend,
                            threads=threads,
                            mode=mode,
                            skip_reason=reason,
                        )
                    )
            continue

        is_generated = case["source"] == "generated"
        model_path: Path | None = None
        data_path: Path | None = None
        skip_reason: str | None = None

        if is_generated:
            model_path, data_path = _generated_paths(bundle_root, case["id"])
        else:
            asset_name = case["asset"]
            if asset_name in missing_asset_reasons:
                skip_reason = missing_asset_reasons[asset_name]
            else:
                root = asset_roots[asset_name]
                if root is None:
                    root = Path(f"<assets:{asset_name}>")
                model_path = root / case["model_path"]
                data_path = root / case["data_path"]

        generated_scheduled = False
        for case_backend in case_backends:
            for threads in case["threads"]:
                bundle_dir = (
                    bundle_root / case["id"] / f"{tag}_t{threads}"
                    if case_backend == "tile_compiler"
                    else None
                )
                unit = ExecutionUnit(
                    case=case,
                    backend=case_backend,
                    threads=threads,
                    mode=mode,
                    bundle_dir=bundle_dir,
                    model_path=model_path,
                    data_path=data_path,
                    skip_reason=skip_reason,
                )
                if skip_reason is not None:
                    units.append(unit)
                    continue

                assert model_path is not None and data_path is not None

                # Generate synthetic model once per case when needed.
                if is_generated and not generated_scheduled:
                    need_generate = mode in ("compile", "all") or not (model_path.is_file() and data_path.is_dir())
                    if need_generate:
                        gen_script = (manifest_dir / case["generator"]).resolve()
                        unit.steps.append(
                            StepCommand(
                                kind="generate",
                                argv=[
                                    python_bin,
                                    str(gen_script),
                                    "--model",
                                    str(model_path),
                                    "--dataset",
                                    str(data_path),
                                ],
                            )
                        )
                    generated_scheduled = True

                if case_backend == "tile_compiler":
                    assert bundle_dir is not None
                    if mode in ("compile", "all"):
                        compile_argv = [
                            epc_cli_bin,
                            "--model",
                            str(model_path),
                            "--output",
                            str(bundle_dir),
                            "--threads",
                            str(threads),
                            "--backend",
                            "tile_compiler",
                        ]
                        if target and target != "host":
                            compile_argv += ["--target", target]
                        if epc_options:
                            compile_argv += ["--options", epc_options]
                        unit.steps.append(StepCommand(kind="compile", argv=compile_argv))

                    if mode in ("run", "all"):
                        # Keep multi-context isolation coverage on single-thread bundles (t=1),
                        # while running multi-thread bundles (e.g. t=4) single-context to avoid
                        # concurrent multi-thread SpeRT contention.
                        effective_context = 1 if threads > 1 else case["context"]
                        effective_concurrency = 1 if threads > 1 else case["standalone_concurrency"]
                        runner_argv = [
                            test_runner_bin,
                            "--epc_model",
                            str(bundle_dir),
                            "--dataset",
                            str(data_path),
                            "--context",
                            str(effective_context),
                            *_tolerance_args(case),
                        ]
                        unit.steps.append(StepCommand(kind="test_runner", argv=runner_argv, env_overrides=run_env))

                        if case["check_standalone_runner"]:
                            standalone_argv = [
                                model_runner_bin,
                                "--model",
                                str(bundle_dir),
                                "--runs",
                                "2",
                                "--warmup",
                                "1",
                                "--concurrency",
                                str(effective_concurrency),
                            ]
                            unit.steps.append(
                                StepCommand(kind="standalone_runner", argv=standalone_argv, env_overrides=run_env)
                            )
                else:
                    # Default EP via epc_test_runner --onnx_model ... --spacemit
                    if mode in ("run", "all"):
                        effective_context = 1 if threads > 1 else case["context"]
                        provider_opts = (
                            f"SPACEMIT_EP_INTRA_THREAD_NUM|{threads} SPACEMIT_EP_IMPL_BACKEND|default"
                        )
                        runner_argv = [
                            test_runner_bin,
                            "--onnx_model",
                            str(model_path),
                            "--dataset",
                            str(data_path),
                            "--context",
                            str(effective_context),
                            "-x",
                            "1",
                            "--spacemit",
                            "--options",
                            provider_opts,
                            *_tolerance_args(case),
                        ]
                        unit.steps.append(StepCommand(kind="test_runner", argv=runner_argv, env_overrides=run_env))

                units.append(unit)
    return units


def parse_epc_test_runner_summary(output: str) -> dict[str, int]:
    """Parse epc_test_runner's summary line and enforce checked outputs."""
    matches = _EPC_SUMMARY_RE.findall(output)
    if not matches:
        raise ValueError("missing summary line from epc_test_runner output")
    status_word, samples_s, compared_s, failed_s, unchecked_s = matches[-1]
    summary = {
        "ok": 1 if status_word == "OK" else 0,
        "samples": int(samples_s),
        "compared": int(compared_s),
        "failed": int(failed_s),
        "unchecked": int(unchecked_s),
    }
    if summary["samples"] <= 0 or summary["compared"] <= 0:
        raise ValueError("epc_test_runner compared zero outputs")
    if summary["unchecked"] != 0:
        raise ValueError(f"epc_test_runner left {summary['unchecked']} unchecked output(s)")
    return summary


def parse_epc_test_runner_outputs(output: str) -> list[dict[str, Any]]:
    """Parse per-output accuracy lines emitted by epc_test_runner."""
    entries: list[dict[str, Any]] = []
    for match in _EPC_OUTPUT_METRIC_RE.finditer(output):
        try:
            cosine_val = float(match.group("cosine"))
        except ValueError as exc:
            raise ValueError(f"unparseable cosine value {match.group('cosine')!r}") from exc
        entries.append(
            {
                "label": match.group("label"),
                "passed": match.group("status") == "PASS",
                "cosine": cosine_val,
                "mismatches": int(match.group("mismatches")),
                "nonfinite": int(match.group("nonfinite")),
            }
        )
    return entries


def evaluate_cosine_threshold(
    output: str,
    summary: dict[str, int],
    *,
    threshold: float,
    returncode: int,
) -> tuple[bool, str]:
    """Evaluate per-output cosine metrics against the manifest's declared threshold.

    epc_test_runner's '--atol nan --rtol nan' mode hardcodes cosine >= 0.999.
    For INT8 models (policy: cosine >= 0.99 per doc/modelzoo_management.md) or
    stricter custom thresholds (> 0.999), we verify every compared output line
    explicitly against `threshold` and `nonfinite == 0`.
    """
    entries = parse_epc_test_runner_outputs(output)
    if len(entries) != summary["compared"]:
        raise ValueError(
            f"expected {summary['compared']} per-output metric line(s) from epc_test_runner, found {len(entries)}"
        )

    bad_count = 0
    nonfinite_total = 0
    finite_cosines: list[float] = []
    for entry in entries:
        nonfinite_total += entry["nonfinite"]
        cos = entry["cosine"]
        if entry["nonfinite"] > 0 or not math.isfinite(cos) or cos < threshold:
            bad_count += 1
        if math.isfinite(cos):
            finite_cosines.append(cos)

    min_cos_text = f"{min(finite_cosines):.6f}" if finite_cosines else "nan"
    # If threshold >= 0.999, epc_test_runner itself must also report OK (catches shape/dtype/extra failures).
    cli_ok = returncode == 0 and summary["failed"] == 0 and bool(summary["ok"])
    if threshold >= 0.999:
        passed = cli_ok and bad_count == 0
    else:
        passed = returncode in (0, 1) and bad_count == 0

    if passed:
        return (
            True,
            f"samples={summary['samples']} compared={summary['compared']} "
            f"min_cosine={min_cos_text} (>={threshold})",
        )
    return (
        False,
        f"samples={summary['samples']} compared={summary['compared']} "
        f"failed={max(bad_count, summary['failed'] if threshold >= 0.999 else bad_count)} "
        f"nonfinite={nonfinite_total} min_cosine={min_cos_text} (<{threshold})",
    )


def _validate_required_tools(units: list[ExecutionUnit], tools: ToolPaths) -> None:
    needed_kinds = {step.kind for unit in units if unit.skip_reason is None for step in unit.steps}
    missing: list[str] = []
    if "compile" in needed_kinds and (tools.epc_cli is None or not tools.epc_cli.is_file()):
        missing.append("epc_cli (--epc-cli or --build-dir)")
    if "test_runner" in needed_kinds and (tools.epc_test_runner is None or not tools.epc_test_runner.is_file()):
        missing.append("epc_test_runner (--epc-test-runner or --build-dir)")
    if "standalone_runner" in needed_kinds and (
        tools.epc_model_runner is None or not tools.epc_model_runner.is_file()
    ):
        missing.append("epc_model_runner (--epc-model-runner or --build-dir)")
    if missing:
        raise ConfigError("missing required tool binaries: " + ", ".join(missing))


def _tail_line(text: str, max_len: int = 160) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    last = lines[-1]
    return last if len(last) <= max_len else last[: max_len - 3] + "..."


def _run_unit(
    unit: ExecutionUnit,
    *,
    base_env: dict[str, str],
    timeout: int,
    verbose: bool,
) -> UnitResult:
    start = time.monotonic()
    if unit.skip_reason is not None:
        return UnitResult(
            case_id=unit.case["id"],
            backend=unit.backend,
            threads=unit.threads,
            mode=unit.mode,
            status="SKIP",
            elapsed_s=0.0,
            detail=unit.skip_reason,
        )

    notes: list[str] = []
    for step in unit.steps:
        if step.kind == "generate":
            assert unit.model_path is not None and unit.data_path is not None
            # epc_quantized_bias_model.py requires brand-new model & dataset paths.
            gen_parent = unit.model_path.parent
            if unit.model_path.exists():
                unit.model_path.unlink()
            if unit.data_path.exists():
                shutil.rmtree(unit.data_path)
            gen_parent.mkdir(parents=True, exist_ok=True)
        elif step.kind == "compile":
            assert unit.model_path is not None and unit.bundle_dir is not None
            if not unit.model_path.is_file():
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    "ERROR",
                    time.monotonic() - start,
                    f"missing model: {unit.model_path}",
                )
            unit.bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        elif step.kind in ("test_runner", "standalone_runner"):
            if unit.backend == "tile_compiler":
                assert unit.bundle_dir is not None
                if not _bundle_ready(unit.bundle_dir):
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "ERROR",
                        time.monotonic() - start,
                        f"incomplete or missing EPC bundle: {unit.bundle_dir}",
                    )
            else:
                assert unit.model_path is not None
                if not unit.model_path.is_file():
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "ERROR",
                        time.monotonic() - start,
                        f"missing ONNX model: {unit.model_path}",
                    )
            if step.kind == "test_runner":
                assert unit.data_path is not None
                if not unit.data_path.is_dir():
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "ERROR",
                        time.monotonic() - start,
                        f"missing dataset dir: {unit.data_path}",
                    )

        step_env = dict(base_env)
        for key, value in step.env_overrides.items():
            if value is None:
                step_env.pop(key, None)
            else:
                step_env[key] = value

        if verbose:
            print(f"  [{step.kind}] {shlex.join(step.argv)}", flush=True)

        try:
            proc = subprocess.run(
                step.argv,
                env=step_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return UnitResult(
                unit.case["id"],
                unit.backend,
                unit.threads,
                unit.mode,
                "FAIL",
                time.monotonic() - start,
                f"{step.kind} timed out after {timeout}s",
            )
        except OSError as exc:
            return UnitResult(
                unit.case["id"],
                unit.backend,
                unit.threads,
                unit.mode,
                "ERROR",
                time.monotonic() - start,
                f"{step.kind} launch error: {exc}",
            )

        combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
        if verbose and combined.strip():
            for line in combined.strip().splitlines():
                print(f"    {line}", flush=True)

        if step.kind == "generate":
            if proc.returncode != 0:
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    "ERROR",
                    time.monotonic() - start,
                    f"generator failed (exit {proc.returncode}): {_tail_line(combined)}",
                )
        elif step.kind == "compile":
            assert unit.bundle_dir is not None
            if proc.returncode != 0 or not _bundle_ready(unit.bundle_dir):
                status = "ERROR" if proc.returncode == 2 else "FAIL"
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    status,
                    time.monotonic() - start,
                    f"epc_cli failed (exit {proc.returncode}): {_tail_line(combined)}",
                )
            notes.append("compiled")
        elif step.kind == "test_runner":
            if proc.returncode == 2:
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    "ERROR",
                    time.monotonic() - start,
                    f"epc_test_runner error (exit 2): {_tail_line(combined)}",
                )
            try:
                summary = parse_epc_test_runner_summary(combined)
            except ValueError as exc:
                status = "FAIL" if proc.returncode == 1 else "ERROR"
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    status,
                    time.monotonic() - start,
                    f"{exc}: {_tail_line(combined)}",
                )
            cosine_threshold = unit.case["cosine"]
            if cosine_threshold is not None:
                try:
                    cos_ok, cos_detail = evaluate_cosine_threshold(
                        combined,
                        summary,
                        threshold=cosine_threshold,
                        returncode=proc.returncode,
                    )
                except ValueError as exc:
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "ERROR",
                        time.monotonic() - start,
                        f"{exc}: {_tail_line(combined)}",
                    )
                if not cos_ok:
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "FAIL",
                        time.monotonic() - start,
                        cos_detail,
                    )
                notes.append(cos_detail)
            else:
                if proc.returncode != 0 or summary["failed"] > 0 or not summary["ok"]:
                    return UnitResult(
                        unit.case["id"],
                        unit.backend,
                        unit.threads,
                        unit.mode,
                        "FAIL",
                        time.monotonic() - start,
                        f"samples={summary['samples']} compared={summary['compared']} failed={summary['failed']}",
                    )
                notes.append(f"samples={summary['samples']} compared={summary['compared']}")
        elif step.kind == "standalone_runner":
            if proc.returncode != 0:
                status = "ERROR" if proc.returncode == 2 else "FAIL"
                return UnitResult(
                    unit.case["id"],
                    unit.backend,
                    unit.threads,
                    unit.mode,
                    status,
                    time.monotonic() - start,
                    f"epc_model_runner failed (exit {proc.returncode}): {_tail_line(combined)}",
                )
            notes.append("standalone OK")

    return UnitResult(
        case_id=unit.case["id"],
        backend=unit.backend,
        threads=unit.threads,
        mode=unit.mode,
        status="PASS",
        elapsed_s=time.monotonic() - start,
        detail=" + ".join(notes) if notes else "OK",
    )


def print_dry_run_plan(
    units: list[ExecutionUnit],
    *,
    tier: str,
    backend: str,
    mode: str,
    target: str | None,
    bundle_root: Path,
    asset_roots: dict[str, Path | None],
) -> None:
    print(f"DRY RUN PLAN (tier={tier}, backend={backend}, mode={mode}, target={_target_tag(target)})")
    print(f"  bundle_dir : {bundle_root}")
    for asset_name, root in sorted(asset_roots.items()):
        display = str(root) if root is not None else f"<unresolved:{asset_name}>"
        print(f"  asset[{asset_name}]: {display}")
    print(f"  units      : {len(units)}")
    for idx, unit in enumerate(units, 1):
        header = f"[{idx}] {unit.case['id']} backend={unit.backend} threads={unit.threads} mode={unit.mode}"
        if unit.skip_reason is not None:
            print(f"{header} -> SKIP ({unit.skip_reason})")
            continue
        print(header)
        for step in unit.steps:
            env_tokens: list[str] = []
            for k, v in sorted(step.env_overrides.items()):
                if v is None:
                    env_tokens.append(f"env -u {shlex.quote(k)}")
                else:
                    env_tokens.append(f"{k}={shlex.quote(v)}")
            env_prefix = " ".join(env_tokens)
            cmd_text = shlex.join(step.argv)
            if env_prefix:
                cmd_text = f"{env_prefix} {cmd_text}"
            print(f"    ({step.kind}) {cmd_text}")


def print_summary_table(results: list[UnitResult], total_elapsed_s: float) -> None:
    headers = ("Case", "Backend", "Threads", "Mode", "Status", "Elapsed", "Detail")
    rows = [
        (
            r.case_id,
            r.backend,
            str(r.threads),
            r.mode,
            r.status,
            f"{r.elapsed_s:.2f}s",
            r.detail,
        )
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) if rows else len(h) for i, h in enumerate(headers)]

    def _fmt(cols: tuple[str, ...]) -> str:
        return "  ".join(
            cols[i].rjust(widths[i]) if i in (2, 5) else cols[i].ljust(widths[i]) for i in range(len(cols))
        )

    print()
    print(_fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(_fmt(row))

    counts = {status: sum(1 for r in results if r.status == status) for status in ("PASS", "FAIL", "ERROR", "SKIP")}
    print(
        f"\nSummary: {counts['PASS']} passed, {counts['FAIL']} failed, "
        f"{counts['ERROR']} errors, {counts['SKIP']} skipped (total {total_elapsed_s:.2f}s)"
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run SpacemiT-EP ONNX E2E model tests (TileCompiler AOT EPC & Default EP)."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to manifest.json (default: %(default)s)",
    )
    parser.add_argument(
        "--tier",
        choices=("fast", "full", "all"),
        default="fast",
        help="Test tier: fast, or full/all which includes fast + full (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        choices=("tile_compiler", "default", "all"),
        default="all",
        help="Backend to execute (default: %(default)s)",
    )
    parser.add_argument(
        "--case-filter",
        action="append",
        default=None,
        metavar="GLOB",
        help="Optional glob pattern matching case id (repeatable)",
    )
    parser.add_argument(
        "--mode",
        choices=("compile", "run", "all"),
        default="all",
        help="Execution mode: compile (host AOT), run (execute bundles/default), or all (default: %(default)s)",
    )
    parser.add_argument(
        "--target",
        choices=VALID_TARGETS,
        default=None,
        help="Compilation/runtime target (e.g. spacemit-k3, spacemit-k1, host)",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="CMake build directory or installed SDK prefix for auto-discovering tools and shared libraries",
    )
    parser.add_argument("--epc-cli", type=Path, default=None, help="Explicit path to epc_cli binary")
    parser.add_argument(
        "--epc-test-runner", type=Path, default=None, help="Explicit path to epc_test_runner binary"
    )
    parser.add_argument(
        "--epc-model-runner", type=Path, default=None, help="Explicit path to epc_model_runner binary"
    )
    parser.add_argument(
        "--ccpkg-dir",
        type=Path,
        default=None,
        help="Device ccpkg directory passed to epc_cli via SPACEMIT_EPC_DEVICE_CCPKG_DIR",
    )
    parser.add_argument(
        "--epc-options",
        default="",
        help="Extra provider options ('KEY|VALUE KEY|VALUE') passed to epc_cli --options",
    )
    parser.add_argument(
        "--ld-library-path",
        default=None,
        help="Extra colon-separated library directories prepended to LD_LIBRARY_PATH",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help=f"Offline local modelzoo root override (or set {ENV_ASSETS_DIR})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Local cache directory for downloaded test assets (or set {ENV_CACHE_DIR})",
    )
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default=None,
        help=f"Download source preference: auto, nexus, upstream (or set {ENV_DEPS_SOURCE})",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Directory to emit/read compiled EPC bundles (required for --mode compile/run; temp dir for --mode all)",
    )
    parser.add_argument(
        "--skip-missing-assets",
        action="store_true",
        help="Mark external asset cases as SKIP when assets are unavailable instead of failing (default: off)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-command timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for running generated-model scripts (default: current python3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved execution plan and commands without executing",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print each command and subprocess output during execution",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        print("ERROR: --timeout must be a positive integer", file=sys.stderr)
        return 2

    try:
        manifest_path = args.manifest.expanduser().resolve()
        manifest = load_manifest(manifest_path)
        cases = select_cases(
            manifest,
            tier=args.tier,
            backend=args.backend,
            case_filters=args.case_filter,
        )
        if not cases:
            raise ConfigError("no manifest cases matched the requested --tier/--backend/--case-filter")

        tools = resolve_tools(args)
        epc_options = merge_provider_options(tools.ccpkg_dir, args.epc_options)

        temp_bundle_dir: Path | None = None
        if args.bundle_dir is not None:
            bundle_root = args.bundle_dir.expanduser().resolve()
        elif args.mode == "all":
            if args.dry_run:
                bundle_root = Path("<temp-bundle-dir>")
            else:
                temp_bundle_dir = Path(tempfile.mkdtemp(prefix="spacemit-ep-e2e-bundles-"))
                bundle_root = temp_bundle_dir
        else:
            if args.dry_run:
                bundle_root = Path("<bundle-dir>")
            else:
                raise ConfigError(f"--bundle-dir is required for --mode {args.mode}")

        try:
            needed_assets = sorted({
                c["asset"]
                for c in cases
                if c["source"] == "asset"
                and not c["skip"]
                and (args.mode != "compile" or "tile_compiler" in c["backends"])
            })
            asset_roots: dict[str, Path | None] = {}
            missing_asset_reasons: dict[str, str] = {}
            override_assets_dir = args.assets_dir or os.environ.get(ENV_ASSETS_DIR)

            for asset_name in needed_assets:
                if args.dry_run:
                    if override_assets_dir:
                        asset_roots[asset_name] = Path(override_assets_dir).expanduser().resolve()
                    else:
                        asset_roots[asset_name] = None
                    continue
                try:
                    asset_roots[asset_name] = resolve_asset_root(
                        asset_name,
                        manifest,
                        assets_dir=args.assets_dir,
                        cache_dir=args.cache_dir,
                        source=args.source,
                    )
                except AssetError as exc:
                    if args.skip_missing_assets:
                        missing_asset_reasons[asset_name] = str(exc)
                    else:
                        raise

            units = build_execution_plan(
                cases,
                manifest_dir=manifest_path.parent,
                asset_roots=asset_roots,
                missing_asset_reasons=missing_asset_reasons,
                bundle_root=bundle_root,
                mode=args.mode,
                backend_filter=args.backend,
                target=args.target,
                tools=tools,
                epc_options=epc_options,
                python_bin=args.python,
                dry_run=args.dry_run,
            )
            if not units:
                raise ConfigError(f"no executable steps matched --mode {args.mode} and selected filters")

            if args.dry_run:
                print_dry_run_plan(
                    units,
                    tier=args.tier,
                    backend=args.backend,
                    mode=args.mode,
                    target=args.target,
                    bundle_root=bundle_root,
                    asset_roots=asset_roots,
                )
                return 0

            _validate_required_tools(units, tools)
            runtime_env = build_runtime_env(args.build_dir, args.ld_library_path)

            total_start = time.monotonic()
            results: list[UnitResult] = []
            for unit in units:
                print(
                    f"==> {unit.case['id']} [{unit.backend}, t={unit.threads}, mode={unit.mode}]",
                    flush=True,
                )
                result = _run_unit(unit, base_env=runtime_env, timeout=args.timeout, verbose=args.verbose)
                print(f"    {result.status} ({result.elapsed_s:.2f}s): {result.detail}", flush=True)
                results.append(result)

            print_summary_table(results, time.monotonic() - total_start)
            if any(r.status == "ERROR" for r in results):
                return 2
            if any(r.status == "FAIL" for r in results):
                return 1
            return 0
        finally:
            if temp_bundle_dir is not None:
                shutil.rmtree(temp_bundle_dir, ignore_errors=True)
    except (ManifestError, AssetError, ConfigError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
