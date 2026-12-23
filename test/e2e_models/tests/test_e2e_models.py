#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Unit tests for the zero-dependency ONNX E2E test model framework."""

from __future__ import annotations

import contextlib
import copy
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

E2E_DIR = Path(__file__).resolve().parent.parent
if str(E2E_DIR) not in sys.path:
    sys.path.insert(0, str(E2E_DIR))

import fetch_models  # noqa: E402
import run_e2e_tests  # noqa: E402


def _make_sample_manifest(asset_urls: list[str], sha256: str | None = None) -> dict:
    return {
        "schema_version": 1,
        "description": "Test manifest",
        "assets": {
            "ep_e2e_v1": {
                "version": "ep-e2e-v1",
                "archive": "ep-e2e-models-v1.tar.gz",
                "urls": asset_urls,
                "sha256": sha256,
                "status": "published" if sha256 else "pending_upload",
            }
        },
        "cases": [
            {
                "id": "epc_quantized_bias",
                "tier": "fast",
                "source": "generated",
                "asset": "generated",
                "generator": "epc_quantized_bias_model.py",
                "backends": ["tile_compiler", "default"],
                "threads": [1],
                "context": 1,
                "atol": 0.0,
                "rtol": 0.0,
                "cosine": None,
                "check_standalone_runner": True,
            },
            {
                "id": "tiny_fp32",
                "tier": "fast",
                "source": "asset",
                "asset": "ep_e2e_v1",
                "model_path": "classification/tiny/fp32/tiny.onnx",
                "data_path": "classification/tiny/fp32",
                "backends": ["tile_compiler", "default"],
                "threads": [1],
                "context": 2,
                "atol": 0.0001,
                "rtol": 0.0001,
                "cosine": None,
                "check_standalone_runner": True,
            },
            {
                "id": "tiny_int8",
                "tier": "full",
                "source": "asset",
                "asset": "ep_e2e_v1",
                "model_path": "classification/tiny/int8/tiny.q.onnx",
                "data_path": "classification/tiny/int8",
                "backends": ["tile_compiler", "default"],
                "threads": [1, 4],
                "context": 2,
                "atol": None,
                "rtol": None,
                "cosine": 0.99,
                "check_standalone_runner": True,
            },
            {
                "id": "default_only_vit",
                "tier": "full",
                "source": "asset",
                "asset": "ep_e2e_v1",
                "model_path": "classification/vit/fp32/vit.onnx",
                "data_path": "classification/vit/fp32",
                "backends": ["default"],
                "threads": [1, 4],
                "context": 1,
                "atol": None,
                "rtol": None,
                "cosine": 0.999,
                "check_standalone_runner": False,
            },
        ],
    }


def _create_tar_gz(tar_path: Path, files: dict[str, bytes]) -> str:
    with tarfile.open(tar_path, mode="w:gz") as archive:
        for arcname, content in sorted(files.items()):
            info = tarfile.TarInfo(name=arcname)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return fetch_models.sha256_file(tar_path)


def _write_executable(path: Path, script_body: str) -> Path:
    path.write_text(script_body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class ManifestValidationTests(unittest.TestCase):
    def test_repo_manifest_is_valid(self) -> None:
        manifest = fetch_models.load_manifest(fetch_models.DEFAULT_MANIFEST)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertIn("ep_e2e_v1", manifest["assets"])
        case_ids = [c["id"] for c in manifest["cases"]]
        self.assertIn("epc_quantized_bias", case_ids)
        tiers = {c["tier"] for c in manifest["cases"]}
        self.assertEqual(tiers, {"fast", "full"})

    def test_rejects_invalid_schema_version(self) -> None:
        doc = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])
        doc["schema_version"] = 2
        with self.assertRaises(fetch_models.ManifestError):
            fetch_models.validate_manifest(doc)

    def test_rejects_duplicate_json_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "dup.json"
            bad.write_text('{"schema_version": 1, "schema_version": 1, "assets": {}, "cases": []}', encoding="utf-8")
            with self.assertRaises(fetch_models.ManifestError):
                fetch_models.load_manifest(bad)

    def test_rejects_path_traversal_in_model_path(self) -> None:
        doc = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])
        doc["cases"][1]["model_path"] = "../escape/model.onnx"
        with self.assertRaises(fetch_models.ManifestError):
            fetch_models.validate_manifest(doc)

    def test_rejects_malformed_sha256(self) -> None:
        doc = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"], sha256="not-a-sha256")
        with self.assertRaises(fetch_models.ManifestError):
            fetch_models.validate_manifest(doc)

    def test_rejects_ambiguous_tolerance_modes(self) -> None:
        doc = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])
        # Both finite atol/rtol AND cosine set simultaneously.
        doc["cases"][1]["cosine"] = 0.999
        with self.assertRaises(fetch_models.ManifestError):
            fetch_models.validate_manifest(doc)

        # Only atol set without rtol.
        doc2 = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])
        doc2["cases"][1]["rtol"] = None
        with self.assertRaises(fetch_models.ManifestError):
            fetch_models.validate_manifest(doc2)

    def test_accepts_scalar_threads_and_normalizes_to_list(self) -> None:
        doc = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])
        doc["cases"][1]["threads"] = 4
        validated = fetch_models.validate_manifest(doc)
        self.assertEqual(validated["cases"][1]["threads"], [4])


class UrlSelectionTests(unittest.TestCase):
    NEXUS = "https://nexus.bianbu.xyz/repository/ai/spacemit-ep-test-assets/ep-e2e-models-v1.tar.gz"
    UPSTREAM = "https://github.com/spacemit-com/spacemit-ep-test-assets/releases/download/ep-e2e-v1/ep-e2e-models-v1.tar.gz"

    def test_auto_orders_nexus_before_upstream(self) -> None:
        selected = fetch_models.select_urls([self.UPSTREAM, self.NEXUS], source="auto")
        self.assertEqual(selected, [self.NEXUS, self.UPSTREAM])

    def test_nexus_only(self) -> None:
        selected = fetch_models.select_urls([self.NEXUS, self.UPSTREAM], source="nexus")
        self.assertEqual(selected, [self.NEXUS])
        with self.assertRaises(fetch_models.AssetError):
            fetch_models.select_urls([self.UPSTREAM], source="nexus")

    def test_upstream_only(self) -> None:
        selected = fetch_models.select_urls([self.NEXUS, self.UPSTREAM], source="upstream")
        self.assertEqual(selected, [self.UPSTREAM])
        with self.assertRaises(fetch_models.AssetError):
            fetch_models.select_urls([self.NEXUS], source="upstream")

    def test_env_deps_source_override(self) -> None:
        with mock.patch.dict(os.environ, {fetch_models.ENV_DEPS_SOURCE: "UPSTREAM"}):
            self.assertEqual(fetch_models.normalize_source(None), "upstream")


class FetchAndExtractTests(unittest.TestCase):
    def test_assets_dir_override_bypasses_network_and_unset_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_zoo = Path(tmp) / "zoo"
            local_zoo.mkdir()
            manifest = fetch_models.validate_manifest(
                _make_sample_manifest(["https://127.0.0.1:1/unreachable.tar.gz"], sha256=None)
            )
            resolved = fetch_models.resolve_asset_root("ep_e2e_v1", manifest, assets_dir=local_zoo)
            self.assertEqual(resolved, local_zoo.resolve())

            with mock.patch.dict(os.environ, {fetch_models.ENV_ASSETS_DIR: str(local_zoo)}):
                resolved_env = fetch_models.resolve_asset_root("ep_e2e_v1", manifest)
                self.assertEqual(resolved_env, local_zoo.resolve())

    def test_unset_sha256_fails_fast_with_actionable_error(self) -> None:
        manifest = fetch_models.validate_manifest(
            _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"], sha256=None)
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
            with self.assertRaises(fetch_models.AssetError) as ctx:
                fetch_models.resolve_asset_root("ep_e2e_v1", manifest)
        msg = str(ctx.exception)
        self.assertIn("sha256", msg)
        self.assertIn("--assets-dir", msg)

    def test_download_sha256_pass_and_cache_hit_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "ep-e2e-models-v1.tar.gz"
            digest = _create_tar_gz(
                archive_path,
                {
                    "classification/tiny/fp32/tiny.onnx": b"onnx-bytes",
                    "classification/tiny/fp32/test_case_0/input_0.npy": b"in0",
                    "classification/tiny/fp32/test_case_0/output_0.npy": b"out0",
                },
            )
            cache_dir = tmp_path / "cache"
            manifest = fetch_models.validate_manifest(
                _make_sample_manifest([archive_path.as_uri()], sha256=digest)
            )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                extracted = fetch_models.resolve_asset_root("ep_e2e_v1", manifest, cache_dir=cache_dir)
                self.assertEqual((extracted / "classification/tiny/fp32/tiny.onnx").read_bytes(), b"onnx-bytes")
                self.assertTrue((extracted / fetch_models.COMPLETE_MARKER).is_file())

                # Subsequent call must hit cache even if archive is deleted and network is blocked.
                archive_path.unlink()
                with mock.patch.object(fetch_models, "urlopen", side_effect=AssertionError("unexpected network")):
                    cached = fetch_models.resolve_asset_root("ep_e2e_v1", manifest, cache_dir=cache_dir)
                self.assertEqual(cached, extracted)

    def test_download_rejects_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "bad.tar.gz"
            _create_tar_gz(archive_path, {"classification/tiny/fp32/tiny.onnx": b"tampered"})
            wrong_sha = hashlib.sha256(b"something-else").hexdigest()
            cache_dir = tmp_path / "cache"
            manifest = fetch_models.validate_manifest(
                _make_sample_manifest([archive_path.as_uri()], sha256=wrong_sha)
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                with self.assertRaises(fetch_models.AssetError) as ctx:
                    fetch_models.resolve_asset_root("ep_e2e_v1", manifest, cache_dir=cache_dir)
            self.assertIn("sha256 mismatch", str(ctx.exception))
            self.assertFalse((cache_dir / f"ep_e2e_v1-{wrong_sha[:16]}").exists())

    def test_download_fallback_from_corrupt_primary_to_valid_secondary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corrupt_archive = tmp_path / "corrupt.tar.gz"
            valid_archive = tmp_path / "valid.tar.gz"
            _create_tar_gz(corrupt_archive, {"classification/tiny/fp32/tiny.onnx": b"bad"})
            good_sha = _create_tar_gz(valid_archive, {"classification/tiny/fp32/tiny.onnx": b"good"})
            cache_dir = tmp_path / "cache"
            manifest = fetch_models.validate_manifest(
                _make_sample_manifest([corrupt_archive.as_uri(), valid_archive.as_uri()], sha256=good_sha)
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                extracted = fetch_models.resolve_asset_root("ep_e2e_v1", manifest, cache_dir=cache_dir)
            self.assertEqual((extracted / "classification/tiny/fp32/tiny.onnx").read_bytes(), b"good")

    def test_safe_extract_rejects_path_traversal_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Parent traversal (../)
            evil_traversal = tmp_path / "evil_traversal.tar.gz"
            with tarfile.open(evil_traversal, mode="w:gz") as archive:
                info = tarfile.TarInfo(name="../escaped.txt")
                payload = b"pwned"
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            with self.assertRaises(fetch_models.AssetError):
                fetch_models.safe_extract_tar(evil_traversal, tmp_path / "out1")
            self.assertFalse((tmp_path / "escaped.txt").exists())

            # 2. Absolute path
            evil_abs = tmp_path / "evil_abs.tar.gz"
            with tarfile.open(evil_abs, mode="w:gz") as archive:
                info = tarfile.TarInfo(name="/tmp/evil_abs.txt")
                payload = b"pwned"
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            with self.assertRaises(fetch_models.AssetError):
                fetch_models.safe_extract_tar(evil_abs, tmp_path / "out2")

            # 3. Symlink entry
            evil_sym = tmp_path / "evil_sym.tar.gz"
            with tarfile.open(evil_sym, mode="w:gz") as archive:
                info = tarfile.TarInfo(name="link_out")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                archive.addfile(info)
            with self.assertRaises(fetch_models.AssetError):
                fetch_models.safe_extract_tar(evil_sym, tmp_path / "out3")

    def test_pack_from_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zoo = tmp_path / "modelzoo"
            manifest_raw = _make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"], sha256=None)
            manifest = fetch_models.validate_manifest(manifest_raw)

            # Populate synthetic modelzoo including files that MUST be excluded (.pb, epc_model_*).
            for case in manifest["cases"]:
                if case["source"] != "asset":
                    continue
                model_file = zoo / case["model_path"]
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_bytes(f"model:{case['id']}".encode("utf-8"))
                data_dir = zoo / case["data_path"]
                for idx in range(3):
                    tc = data_dir / f"test_case_{idx}"
                    tc.mkdir(parents=True, exist_ok=True)
                    (tc / "input_0.npy").write_bytes(f"in:{case['id']}:{idx}".encode("utf-8"))
                    (tc / "output_0.npy").write_bytes(f"out:{case['id']}:{idx}".encode("utf-8"))
                    (tc / "input_0.pb").write_bytes(b"should-not-be-packed")
                prebuilt = data_dir / "epc_model_k3_t1"
                prebuilt.mkdir(parents=True, exist_ok=True)
                (prebuilt / "model.so").write_bytes(b"should-not-be-packed")

            out_archive = tmp_path / "packed.tar.gz"
            out_archive_2 = tmp_path / "packed_repeat.tar.gz"
            summary = fetch_models.pack_asset_archive(
                manifest, zoo, out_archive, asset_name="ep_e2e_v1", max_test_cases=2
            )
            summary_2 = fetch_models.pack_asset_archive(
                manifest, zoo, out_archive_2, asset_name="ep_e2e_v1", max_test_cases=2
            )
            self.assertEqual(summary["sha256"], fetch_models.sha256_file(out_archive))
            self.assertEqual(summary["sha256"], summary_2["sha256"])
            self.assertEqual(summary["case_count"], 3)

            # Inspect archive members: no .pb, no epc_model_*, and at most 2 test cases per model.
            with tarfile.open(out_archive, mode="r:gz") as archive:
                names = archive.getnames()
            self.assertFalse(any(n.endswith(".pb") for n in names))
            self.assertFalse(any("epc_model_" in n for n in names))
            self.assertFalse(any("test_case_2" in n for n in names))
            self.assertIn("classification/tiny/fp32/tiny.onnx", names)
            self.assertIn("classification/tiny/fp32/test_case_0/input_0.npy", names)
            self.assertIn("classification/tiny/fp32/test_case_1/output_0.npy", names)

            # Round-trip back through resolve_asset_root using file:// URL and printed sha256.
            manifest_published = copy.deepcopy(manifest_raw)
            manifest_published["assets"]["ep_e2e_v1"]["urls"] = [out_archive.as_uri()]
            manifest_published["assets"]["ep_e2e_v1"]["sha256"] = summary["sha256"]
            manifest_published["assets"]["ep_e2e_v1"]["status"] = "published"
            validated_pub = fetch_models.validate_manifest(manifest_published)

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                restored = fetch_models.resolve_asset_root(
                    "ep_e2e_v1", validated_pub, cache_dir=tmp_path / "cache"
                )
            self.assertEqual(
                (restored / "classification/tiny/int8/test_case_1/output_0.npy").read_bytes(),
                b"out:tiny_int8:1",
            )

    def test_concurrent_cache_publish_race_falls_back_to_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive_path = tmp_path / "ep-e2e-models-v1.tar.gz"
            digest = _create_tar_gz(archive_path, {"classification/tiny/fp32/tiny.onnx": b"race-ok"})
            cache_dir = tmp_path / "cache"
            manifest = fetch_models.validate_manifest(
                _make_sample_manifest([archive_path.as_uri()], sha256=digest)
            )
            target_dir = cache_dir / f"ep_e2e_v1-{digest[:16]}"

            real_replace = os.replace

            def fake_replace(src: Path, dst: Path) -> None:
                if Path(dst) == target_dir:
                    # Simulate another worker publishing target_dir right before os.replace.
                    shutil.copytree(src, dst)
                    raise OSError(errno.ENOTEMPTY, "Directory not empty")
                real_replace(src, dst)

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                with mock.patch.object(fetch_models.os, "replace", side_effect=fake_replace):
                    resolved = fetch_models.resolve_asset_root("ep_e2e_v1", manifest, cache_dir=cache_dir)
            self.assertEqual(resolved, target_dir)
            self.assertEqual((resolved / "classification/tiny/fp32/tiny.onnx").read_bytes(), b"race-ok")


class RunE2ETestsPlannerAndExecutionTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = run_e2e_tests.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_dry_run_tiers_and_modes_on_repo_manifest(self) -> None:
        # 1. fast + all mode
        code, out, err = self._run_cli(["--tier", "fast", "--mode", "all", "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertIn("epc_quantized_bias", out)
        self.assertIn("mobilenet_v2_fp16", out)
        self.assertIn("resnet50_int8", out)
        self.assertIn("yolov8n_int8", out)
        self.assertNotIn("resnet50_fp16", out)
        self.assertNotIn("efficientnet_v1_b0_fp16", out)
        self.assertNotIn("vit_b_16_int8", out)
        # Verify exact tolerance flags
        self.assertIn("--atol 0.0 --rtol 0.0", out)
        self.assertIn("--atol nan --rtol nan", out)
        # Verify Default EP provider options and single- vs multi-thread concurrency settings
        self.assertIn("SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_IMPL_BACKEND|default", out)
        self.assertIn("--runs 2 --warmup 1 --concurrency 2", out)
        self.assertIn("--runs 2 --warmup 1 --concurrency 1", out)
        self.assertIn("--context 2 --atol nan --rtol nan", out)
        self.assertIn("--context 1 --atol nan --rtol nan", out)

        # 2. full includes fast + full
        code, out, err = self._run_cli(["--tier", "full", "--mode", "all", "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertIn("epc_quantized_bias", out)
        self.assertIn("yolov8n_int8", out)
        self.assertIn("resnet50_fp16", out)
        self.assertIn("efficientnet_v1_b0_fp16", out)
        self.assertIn("vit_b_16_int8", out)

        # 3. compile mode omits test/standalone runners and passes target + ccpkg
        code, out, err = self._run_cli([
            "--tier", "full",
            "--mode", "compile",
            "--target", "spacemit-k3",
            "--ccpkg-dir", "/opt/ccpkg",
            "--bundle-dir", "/work/bundles",
            "--dry-run",
        ])
        self.assertEqual(code, 0, err)
        self.assertIn("(compile)", out)
        self.assertIn("--target spacemit-k3", out)
        self.assertIn("SPACEMIT_EPC_DEVICE_CCPKG_DIR|/opt/ccpkg", out)
        self.assertNotIn("(test_runner)", out)
        self.assertNotIn("(standalone_runner)", out)
        self.assertIn("vit_b_16_int8", out)

        # 4. run mode skips epc_cli and runs both epc_test_runner + epc_model_runner + default EP
        code, out, err = self._run_cli([
            "--tier", "full",
            "--mode", "run",
            "--target", "spacemit-k3",
            "--bundle-dir", "/work/bundles",
            "--dry-run",
        ])
        self.assertEqual(code, 0, err)
        self.assertNotIn("(compile)", out)
        self.assertIn("(test_runner)", out)
        self.assertIn("(standalone_runner)", out)
        self.assertIn("vit_b_16_int8", out)
        self.assertIn("SPERT_BACKEND=spacemit-k3", out)

    def test_missing_assets_fails_unless_skip_flag_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_bin = _write_executable(tmp_path / "noop.sh", "#!/bin/sh\nexit 0\n")
            unpublished_manifest = tmp_path / "unpublished_manifest.json"
            unpublished_manifest.write_text(
                json.dumps(_make_sample_manifest(["https://127.0.0.1:1/unreachable.tar.gz"], sha256=None)),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(fetch_models.ENV_ASSETS_DIR, None)
                # Default: fails fast with exit code 2
                code, _, err = self._run_cli([
                    "--manifest", str(unpublished_manifest),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--epc-cli", str(fake_bin),
                    "--epc-test-runner", str(fake_bin),
                    "--epc-model-runner", str(fake_bin),
                ])
                self.assertEqual(code, 2)
                self.assertIn("sha256", err)

                # With --skip-missing-assets: asset case is SKIP, returns 0
                code_skip, out_skip, err_skip = self._run_cli([
                    "--manifest", str(unpublished_manifest),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--skip-missing-assets",
                    "--epc-cli", str(fake_bin),
                    "--epc-test-runner", str(fake_bin),
                    "--epc-model-runner", str(fake_bin),
                ])
                self.assertEqual(code_skip, 0, err_skip)
                self.assertIn("SKIP", out_skip)

    def test_end_to_end_execution_with_stub_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = tmp_path / "manifest.json"
            zoo = tmp_path / "zoo"
            (zoo / "classification/tiny/fp32/test_case_0").mkdir(parents=True)
            (zoo / "classification/tiny/fp32/tiny.onnx").write_bytes(b"fake-onnx")
            (zoo / "classification/tiny/fp32/test_case_0/input_0.npy").write_bytes(b"x")
            (zoo / "classification/tiny/fp32/test_case_0/output_0.npy").write_bytes(b"y")

            # Fake generator that requires new paths just like epc_quantized_bias_model.py.
            _write_executable(
                tmp_path / "epc_quantized_bias_model.py",
                """#!/usr/bin/env python3
import argparse
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--model", type=Path, required=True)
p.add_argument("--dataset", type=Path, required=True)
a = p.parse_args()
assert not a.model.exists() and not a.dataset.exists()
a.model.parent.mkdir(parents=True, exist_ok=True)
a.model.write_bytes(b"gen-onnx")
(a.dataset / "case_000").mkdir(parents=True)
(a.dataset / "case_000/input_0.npy").write_bytes(b"in")
(a.dataset / "case_000/output_0.npy").write_bytes(b"out")
""",
            )
            manifest_path.write_text(
                json.dumps(_make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])),
                encoding="utf-8",
            )

            # Fake epc_cli that publishes a valid bundle.
            fake_cli = _write_executable(
                tmp_path / "epc_cli",
                """#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index("--output") + 1])
out.mkdir(parents=True, exist_ok=True)
for name in ("model.json", "model.so", "weights.safetensors"):
    (out / name).write_bytes(b"ok")
print("bundle", out)
""",
            )
            # Fake epc_test_runner honoring env var FAKE_RUNNER_MODE (ok | fail | unchecked).
            fake_test_runner = _write_executable(
                tmp_path / "epc_test_runner",
                """#!/usr/bin/env python3
import os, sys
mode = os.environ.get("FAKE_RUNNER_MODE", "ok")
if mode == "fail":
    print("FAIL samples=1 compared=1 failed=1 unchecked=0")
    raise SystemExit(1)
if mode == "unchecked":
    print("OK samples=1 compared=1 failed=0 unchecked=1")
    raise SystemExit(0)
print("OK samples=1 compared=1 failed=0 unchecked=0")
""",
            )
            fake_model_runner = _write_executable(
                tmp_path / "epc_model_runner",
                """#!/usr/bin/env python3
print("wall 1.000 ms")
""",
            )

            bundle_dir = tmp_path / "bundles"

            # Stage 1: compile mode
            code, out, err = self._run_cli([
                "--manifest", str(manifest_path),
                "--tier", "fast",
                "--mode", "compile",
                "--assets-dir", str(zoo),
                "--bundle-dir", str(bundle_dir),
                "--epc-cli", str(fake_cli),
            ])
            self.assertEqual(code, 0, err)
            self.assertIn("2 passed, 0 failed, 0 errors", out)
            self.assertTrue((bundle_dir / "_generated/epc_quantized_bias/model.onnx").is_file())
            self.assertTrue((bundle_dir / "tiny_fp32/host_t1/model.so").is_file())

            # Stage 2: run mode (PASS)
            with mock.patch.dict(os.environ, {"FAKE_RUNNER_MODE": "ok"}):
                code, out, err = self._run_cli([
                    "--manifest", str(manifest_path),
                    "--tier", "fast",
                    "--mode", "run",
                    "--assets-dir", str(zoo),
                    "--bundle-dir", str(bundle_dir),
                    "--epc-test-runner", str(fake_test_runner),
                    "--epc-model-runner", str(fake_model_runner),
                ])
            self.assertEqual(code, 0, err)
            self.assertIn("4 passed, 0 failed, 0 errors", out)
            self.assertIn("standalone OK", out)

            # Numerical failure -> exit code 1
            with mock.patch.dict(os.environ, {"FAKE_RUNNER_MODE": "fail"}):
                code, out, _ = self._run_cli([
                    "--manifest", str(manifest_path),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--backend", "default",
                    "--mode", "run",
                    "--assets-dir", str(zoo),
                    "--bundle-dir", str(bundle_dir),
                    "--epc-test-runner", str(fake_test_runner),
                ])
            self.assertEqual(code, 1)
            self.assertIn("1 failed", out)

            # Unchecked outputs -> exit code 2 (must never count as pass!)
            with mock.patch.dict(os.environ, {"FAKE_RUNNER_MODE": "unchecked"}):
                code, out, _ = self._run_cli([
                    "--manifest", str(manifest_path),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--backend", "default",
                    "--mode", "run",
                    "--assets-dir", str(zoo),
                    "--bundle-dir", str(bundle_dir),
                    "--epc-test-runner", str(fake_test_runner),
                ])
            self.assertEqual(code, 2)
            self.assertIn("1 errors", out)

    def test_cosine_threshold_evaluation(self) -> None:
        # INT8 policy (0.99): accepts 0.9970 even when epc_test_runner exits 1 due to hardcoded 0.999.
        out_int8_ok = (
            "test_case_0/output_0 PASS cosine=0.999888 max_abs=0.003 max_rel=0.1 mismatches=10 nonfinite=0\n"
            "test_case_1/output_0 FAIL cosine=0.997026 max_abs=0.027 max_rel=0.2 mismatches=10 nonfinite=0\n"
            "FAIL samples=2 compared=2 failed=1 unchecked=0\n"
        )
        summary = run_e2e_tests.parse_epc_test_runner_summary(out_int8_ok)
        ok, detail = run_e2e_tests.evaluate_cosine_threshold(out_int8_ok, summary, threshold=0.99, returncode=1)
        self.assertTrue(ok)
        self.assertIn("min_cosine=0.997026", detail)

        # INT8 policy (0.99): rejects cosine below 0.99.
        out_int8_low = (
            "test_case_0/output_0 FAIL cosine=0.985000 max_abs=0.5 max_rel=0.9 mismatches=10 nonfinite=0\n"
            "FAIL samples=1 compared=1 failed=1 unchecked=0\n"
        )
        summary_low = run_e2e_tests.parse_epc_test_runner_summary(out_int8_low)
        ok_low, detail_low = run_e2e_tests.evaluate_cosine_threshold(
            out_int8_low, summary_low, threshold=0.99, returncode=1
        )
        self.assertFalse(ok_low)
        self.assertIn("min_cosine=0.985000", detail_low)

        # Non-finite or NaN cosine must always fail even when threshold < 0.999.
        out_nan = (
            "test_case_0/output_0 FAIL cosine=nan max_abs=nan max_rel=nan mismatches=1 nonfinite=1\n"
            "FAIL samples=1 compared=1 failed=1 unchecked=0\n"
        )
        summary_nan = run_e2e_tests.parse_epc_test_runner_summary(out_nan)
        ok_nan, _ = run_e2e_tests.evaluate_cosine_threshold(out_nan, summary_nan, threshold=0.99, returncode=1)
        self.assertFalse(ok_nan)

        # Stricter threshold (> 0.999) rejects 0.9991 even when epc_test_runner reports PASS.
        out_strict = (
            "test_case_0/output_0 PASS cosine=0.999100 max_abs=0.001 max_rel=0.01 mismatches=1 nonfinite=0\n"
            "OK samples=1 compared=1 failed=0 unchecked=0\n"
        )
        summary_strict = run_e2e_tests.parse_epc_test_runner_summary(out_strict)
        ok_strict, _ = run_e2e_tests.evaluate_cosine_threshold(
            out_strict, summary_strict, threshold=0.9995, returncode=0
        )
        self.assertFalse(ok_strict)

        # Missing per-output metric lines raises ValueError (treated as ERROR, never silent PASS).
        out_missing = "OK samples=1 compared=1 failed=0 unchecked=0\n"
        summary_missing = run_e2e_tests.parse_epc_test_runner_summary(out_missing)
        with self.assertRaises(ValueError):
            run_e2e_tests.evaluate_cosine_threshold(out_missing, summary_missing, threshold=0.99, returncode=0)

    def test_target_flag_overrides_or_unsets_inherited_spert_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = tmp_path / "manifest.json"
            zoo = tmp_path / "zoo"
            (zoo / "classification/tiny/fp32/test_case_0").mkdir(parents=True)
            (zoo / "classification/tiny/fp32/tiny.onnx").write_bytes(b"fake-onnx")
            (zoo / "classification/tiny/fp32/test_case_0/input_0.npy").write_bytes(b"x")
            (zoo / "classification/tiny/fp32/test_case_0/output_0.npy").write_bytes(b"y")
            manifest_path.write_text(
                json.dumps(_make_sample_manifest(["https://github.com/spacemit-com/x/a.tar.gz"])),
                encoding="utf-8",
            )
            captured = tmp_path / "seen_backend.txt"
            fake_runner = _write_executable(
                tmp_path / "epc_test_runner",
                f"""#!/usr/bin/env python3
import os
from pathlib import Path
Path({str(captured)!r}).write_text(os.environ.get("SPERT_BACKEND", "<UNSET>"), encoding="utf-8")
print("OK samples=1 compared=1 failed=0 unchecked=0")
""",
            )
            bundle_dir = tmp_path / "bundles"

            # Explicit --target spacemit-k3 must override inherited SPERT_BACKEND=spacemit-k1.
            with mock.patch.dict(os.environ, {"SPERT_BACKEND": "spacemit-k1"}):
                code, _, err = self._run_cli([
                    "--manifest", str(manifest_path),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--backend", "default",
                    "--mode", "run",
                    "--target", "spacemit-k3",
                    "--assets-dir", str(zoo),
                    "--bundle-dir", str(bundle_dir),
                    "--epc-test-runner", str(fake_runner),
                ])
            self.assertEqual(code, 0, err)
            self.assertEqual(captured.read_text(encoding="utf-8"), "spacemit-k3")

            # Explicit --target host must clear inherited SPERT_BACKEND.
            with mock.patch.dict(os.environ, {"SPERT_BACKEND": "spacemit-k1"}):
                code, _, err = self._run_cli([
                    "--manifest", str(manifest_path),
                    "--tier", "fast",
                    "--case-filter", "tiny_fp32",
                    "--backend", "default",
                    "--mode", "run",
                    "--target", "host",
                    "--assets-dir", str(zoo),
                    "--bundle-dir", str(bundle_dir),
                    "--epc-test-runner", str(fake_runner),
                ])
            self.assertEqual(code, 0, err)
            self.assertEqual(captured.read_text(encoding="utf-8"), "<UNSET>")

    def test_build_dir_autodiscovery_and_ld_library_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp) / "build"
            for rel in (
                "tools/epc_cli/epc_cli",
                "tools/epc_test_runner",
                "samples/epc_model_runner",
            ):
                p = build / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"bin")
            for lib_rel in (
                "src",
                "src/epc_runtime",
                "src/spine_kernel_ext",
                "_deps/onnxruntime_sdk-src/lib",
                "ccpkg",
            ):
                (build / lib_rel).mkdir(parents=True, exist_ok=True)

            args = run_e2e_tests._build_parser().parse_args(["--build-dir", str(build)])
            tools = run_e2e_tests.resolve_tools(args)
            self.assertEqual(tools.epc_cli, (build / "tools/epc_cli/epc_cli").resolve())
            self.assertEqual(tools.epc_test_runner, (build / "tools/epc_test_runner").resolve())
            self.assertEqual(tools.epc_model_runner, (build / "samples/epc_model_runner").resolve())
            self.assertEqual(tools.ccpkg_dir, (build / "ccpkg").resolve())

            env = run_e2e_tests.build_runtime_env(
                build,
                "/custom/lib:/custom/lib",
                base_env={"LD_LIBRARY_PATH": "/existing/lib"},
            )
            parts = env["LD_LIBRARY_PATH"].split(":")
            self.assertEqual(parts[0], "/custom/lib")
            self.assertIn(str((build / "src").resolve()), parts)
            self.assertIn(str((build / "src/epc_runtime").resolve()), parts)
            self.assertIn(str((build / "src/spine_kernel_ext").resolve()), parts)
            self.assertIn(str((build / "_deps/onnxruntime_sdk-src/lib").resolve()), parts)
            self.assertEqual(parts[-1], "/existing/lib")
            self.assertEqual(len(parts), len(set(parts)))


if __name__ == "__main__":
    unittest.main()
