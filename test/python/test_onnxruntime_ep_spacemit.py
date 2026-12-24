#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Unit tests for the onnxruntime_ep_spacemit Python package."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import onnxruntime_ep_spacemit  # noqa: E402

def _has_real_ort() -> bool:
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or spec.origin is None:
        return False
    try:
        import onnxruntime as ort
    except Exception:
        return False
    return hasattr(ort, "SessionOptions")


_HAS_ORT = _has_real_ort()

EXPECTED_DEFAULT_ENTRIES = {
    "session.qdqisint8allowed": "1",
    "optimization.disable_specified_optimizers": "WeightBiasQuantization",
    "session.inter_op.allow_spinning": "0",
    "session.intra_op.allow_spinning": "0",
}


class FakeOrtSessionOptions:
    """Mimics ONNX Runtime's Python SessionOptions config and thread API."""

    def __init__(self, *, missing_error: str = "ort_runtime_error") -> None:
        self._entries: dict[str, str] = {}
        self._missing_error = missing_error
        self.add_calls: list[tuple[str, str]] = []
        self.provider_calls: list[tuple[object, object]] = []
        self.intra_op_num_threads: int = 0
        self.inter_op_num_threads: int = 0

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.add_calls.append((key, value))
        self._entries[key] = value

    def get_session_config_entry(self, key: str) -> str:
        if key not in self._entries:
            if self._missing_error == "key_error":
                raise KeyError(key)
            raise RuntimeError(f"SessionOptions does not have configuration with key: {key}")
        return self._entries[key]

    def add_provider_for_devices(self, devices: object, options: object) -> None:
        self.provider_calls.append((devices, options))


class InitDefaultSessionConfigOfflineTests(unittest.TestCase):
    def test_public_exports_and_ep_name(self) -> None:
        self.assertEqual(
            onnxruntime_ep_spacemit.__all__,
            ["get_library_path", "get_ep_name", "init_default_session_config"],
        )
        self.assertEqual(onnxruntime_ep_spacemit.get_ep_name(), "SpacemiTExecutionProvider")

    def test_creates_session_options_when_none(self) -> None:
        created: list[FakeOrtSessionOptions] = []
        register_calls: list[tuple[object, ...]] = []

        def make_options() -> FakeOrtSessionOptions:
            opts = FakeOrtSessionOptions()
            created.append(opts)
            return opts

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.SessionOptions = make_options
        fake_ort.register_execution_provider_library = lambda *args: register_calls.append(args)

        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            opts = onnxruntime_ep_spacemit.init_default_session_config()

        self.assertEqual(len(created), 1)
        self.assertIs(opts, created[0])
        self.assertEqual(opts._entries, EXPECTED_DEFAULT_ENTRIES)
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)
        self.assertEqual(register_calls, [])
        self.assertEqual(opts.provider_calls, [])

    def test_in_place_preserves_unrelated_entries_and_returns_same_object(self) -> None:
        opts = FakeOrtSessionOptions()
        opts.add_session_config_entry("session.use_env_allocators", "1")
        opts.add_calls.clear()

        returned = onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertIs(returned, opts)
        self.assertEqual(opts.get_session_config_entry("session.use_env_allocators"), "1")
        for key, value in EXPECTED_DEFAULT_ENTRIES.items():
            self.assertEqual(opts.get_session_config_entry(key), value)
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_keyword_argument(self) -> None:
        opts = FakeOrtSessionOptions()
        returned = onnxruntime_ep_spacemit.init_default_session_config(session_options=opts)
        self.assertIs(returned, opts)
        self.assertEqual(opts._entries, EXPECTED_DEFAULT_ENTRIES)
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_preserves_existing_entries_and_nonzero_threads(self) -> None:
        opts = FakeOrtSessionOptions()
        opts.add_session_config_entry("session.qdqisint8allowed", "0")
        opts.add_session_config_entry(
            "optimization.disable_specified_optimizers",
            "ConstantSharing;WeightBiasQuantization",
        )
        opts.intra_op_num_threads = 4
        opts.add_calls.clear()

        onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertEqual(opts.get_session_config_entry("session.qdqisint8allowed"), "0")
        self.assertEqual(
            opts.get_session_config_entry("optimization.disable_specified_optimizers"),
            "ConstantSharing;WeightBiasQuantization",
        )
        self.assertEqual(opts.get_session_config_entry("session.inter_op.allow_spinning"), "0")
        self.assertEqual(opts.get_session_config_entry("session.intra_op.allow_spinning"), "0")
        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(opts.inter_op_num_threads, 1)
        self.assertEqual(
            opts.add_calls,
            [
                ("session.inter_op.allow_spinning", "0"),
                ("session.intra_op.allow_spinning", "0"),
            ],
        )

    def test_preserves_explicit_empty_string_entries(self) -> None:
        opts = FakeOrtSessionOptions()
        for key in EXPECTED_DEFAULT_ENTRIES:
            opts.add_session_config_entry(key, "")
        opts.add_calls.clear()

        onnxruntime_ep_spacemit.init_default_session_config(opts)

        for key in EXPECTED_DEFAULT_ENTRIES:
            self.assertEqual(opts.get_session_config_entry(key), "")
        self.assertEqual(opts.add_calls, [])
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_caller_can_modify_options_after_init(self) -> None:
        opts = FakeOrtSessionOptions()
        onnxruntime_ep_spacemit.init_default_session_config(opts)

        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 0
        opts.add_session_config_entry("session.intra_op.allow_spinning", "1")

        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(opts.inter_op_num_threads, 0)
        self.assertEqual(opts.get_session_config_entry("session.intra_op.allow_spinning"), "1")

    def test_idempotent_second_call_performs_no_writes(self) -> None:
        opts = FakeOrtSessionOptions()
        onnxruntime_ep_spacemit.init_default_session_config(opts)
        opts.add_calls.clear()

        returned = onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertIs(returned, opts)
        self.assertEqual(opts.add_calls, [])
        self.assertEqual(opts._entries, EXPECTED_DEFAULT_ENTRIES)
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_supports_keyerror_missing_entry_protocol(self) -> None:
        opts = FakeOrtSessionOptions(missing_error="key_error")
        onnxruntime_ep_spacemit.init_default_session_config(opts)
        self.assertEqual(opts._entries, EXPECTED_DEFAULT_ENTRIES)

    def test_prefers_has_session_config_entry_when_present(self) -> None:
        class HasEntryOptions:
            def __init__(self) -> None:
                self.entries: dict[str, str] = {"session.qdqisint8allowed": "0"}
                self.has_calls: list[str] = []
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 2

            def has_session_config_entry(self, key: str) -> bool:
                self.has_calls.append(key)
                return key in self.entries

            def get_session_config_entry(self, key: str) -> str:
                raise AssertionError(f"get_session_config_entry should not be called for {key}")

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.entries[key] = value

        opts = HasEntryOptions()
        onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertEqual(opts.has_calls, list(EXPECTED_DEFAULT_ENTRIES.keys()))
        self.assertEqual(opts.entries["session.qdqisint8allowed"], "0")
        self.assertEqual(
            opts.entries["optimization.disable_specified_optimizers"],
            "WeightBiasQuantization",
        )
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 2)

    def test_unexpected_runtimeerror_propagates_without_partial_writes(self) -> None:
        class BrokenOptions:
            def __init__(self) -> None:
                self.calls = 0
                self.add_calls: list[tuple[str, str]] = []
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0

            def get_session_config_entry(self, key: str) -> str:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError(f"SessionOptions does not have configuration with key: {key}")
                raise RuntimeError("unexpected internal failure")

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.add_calls.append((key, value))

        opts = BrokenOptions()
        with self.assertRaisesRegex(RuntimeError, "unexpected internal failure"):
            onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertEqual(opts.add_calls, [])
        self.assertEqual(opts.intra_op_num_threads, 0)
        self.assertEqual(opts.inter_op_num_threads, 0)

    def test_rejects_invalid_session_options_without_partial_writes(self) -> None:
        class AddOnly:
            intra_op_num_threads = 0
            inter_op_num_threads = 0

            def __init__(self) -> None:
                self.add_calls: list[tuple[str, str]] = []

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.add_calls.append((key, value))

        class QueryOnly:
            intra_op_num_threads = 0
            inter_op_num_threads = 0

            def get_session_config_entry(self, key: str) -> str:
                raise KeyError(key)

        class MissingThreads:
            def __init__(self) -> None:
                self.add_calls: list[tuple[str, str]] = []

            def get_session_config_entry(self, key: str) -> str:
                raise KeyError(key)

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.add_calls.append((key, value))

        class BoolThreads(FakeOrtSessionOptions):
            def __init__(self) -> None:
                super().__init__()
                self.intra_op_num_threads = True  # type: ignore[assignment]

        class NonCallableAdd:
            intra_op_num_threads = 0
            inter_op_num_threads = 0
            add_session_config_entry = "not callable"

            def get_session_config_entry(self, key: str) -> str:
                raise KeyError(key)

        add_only = AddOnly()
        missing_threads = MissingThreads()
        bool_threads = BoolThreads()
        invalid_candidates = [
            123,
            "invalid",
            {},
            object(),
            FakeOrtSessionOptions,
            add_only,
            QueryOnly(),
            missing_threads,
            bool_threads,
            NonCallableAdd(),
        ]
        for candidate in invalid_candidates:
            with self.subTest(candidate=candidate):
                with self.assertRaises(TypeError):
                    onnxruntime_ep_spacemit.init_default_session_config(candidate)

        self.assertEqual(add_only.add_calls, [])
        self.assertEqual(missing_threads.add_calls, [])
        self.assertEqual(bool_threads.add_calls, [])

    def test_missing_onnxruntime_propagates_import_error(self) -> None:
        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            with self.assertRaises(ImportError):
                onnxruntime_ep_spacemit.init_default_session_config()

    def test_import_and_non_none_call_do_not_import_onnxruntime(self) -> None:
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(PYTHON_DIR)!r})\n"
            "import onnxruntime_ep_spacemit\n"
            "assert 'onnxruntime' not in sys.modules\n"
            "class Fake:\n"
            "    def __init__(self):\n"
            "        self.d = {}\n"
            "        self.intra_op_num_threads = 0\n"
            "        self.inter_op_num_threads = 0\n"
            "    def get_session_config_entry(self, k):\n"
            "        if k not in self.d: raise KeyError(k)\n"
            "        return self.d[k]\n"
            "    def add_session_config_entry(self, k, v):\n"
            "        self.d[k] = v\n"
            "f = onnxruntime_ep_spacemit.init_default_session_config(Fake())\n"
            "assert 'onnxruntime' not in sys.modules\n"
            "assert f.intra_op_num_threads == 1 and f.inter_op_num_threads == 1\n"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=f"stdout={result.stdout}\nstderr={result.stderr}")

    def test_sample_demo_help_runs(self) -> None:
        sample = REPO_ROOT / "samples" / "onnxruntime_ep_demo.py"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-B", str(sample), "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--model", result.stdout)


@unittest.skipUnless(_HAS_ORT, "onnxruntime is not installed")
class InitDefaultSessionConfigRealOrtTests(unittest.TestCase):
    def test_real_ort_zero_arg_defaults_without_providers(self) -> None:
        import onnxruntime as ort

        opts = onnxruntime_ep_spacemit.init_default_session_config()

        self.assertIsInstance(opts, ort.SessionOptions)
        for key, value in EXPECTED_DEFAULT_ENTRIES.items():
            self.assertEqual(opts.get_session_config_entry(key), value)
        self.assertEqual(opts.intra_op_num_threads, 1)
        self.assertEqual(opts.inter_op_num_threads, 1)
        self.assertFalse(opts.has_providers())

    def test_real_ort_preserves_existing_empty_and_nonzero_threads(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.add_session_config_entry("optimization.disable_specified_optimizers", "")
        opts.add_session_config_entry("session.qdqisint8allowed", "0")
        opts.intra_op_num_threads = 3

        returned = onnxruntime_ep_spacemit.init_default_session_config(opts)

        self.assertIs(returned, opts)
        self.assertEqual(opts.get_session_config_entry("optimization.disable_specified_optimizers"), "")
        self.assertEqual(opts.get_session_config_entry("session.qdqisint8allowed"), "0")
        self.assertEqual(opts.get_session_config_entry("session.inter_op.allow_spinning"), "0")
        self.assertEqual(opts.get_session_config_entry("session.intra_op.allow_spinning"), "0")
        self.assertEqual(opts.intra_op_num_threads, 3)
        self.assertEqual(opts.inter_op_num_threads, 1)

    def test_real_ort_post_init_override_and_idempotency(self) -> None:
        opts = onnxruntime_ep_spacemit.init_default_session_config()
        returned = onnxruntime_ep_spacemit.init_default_session_config(opts)
        self.assertIs(returned, opts)

        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 0
        opts.add_session_config_entry("session.intra_op.allow_spinning", "1")

        self.assertEqual(opts.intra_op_num_threads, 4)
        self.assertEqual(opts.inter_op_num_threads, 0)
        self.assertEqual(opts.get_session_config_entry("session.intra_op.allow_spinning"), "1")

    def test_real_ort_rejects_class_and_run_options(self) -> None:
        import onnxruntime as ort

        with self.assertRaises(TypeError):
            onnxruntime_ep_spacemit.init_default_session_config(ort.SessionOptions)
        with self.assertRaises(TypeError):
            onnxruntime_ep_spacemit.init_default_session_config(ort.RunOptions())


if __name__ == "__main__":
    unittest.main()
