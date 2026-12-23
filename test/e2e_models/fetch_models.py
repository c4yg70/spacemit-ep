#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Fetch, cache, verify, and pack SpacemiT-EP E2E test model assets.

Uses Python 3.12+ standard library only. Supports:
  - Offline local/NFS modelzoo overrides via --assets-dir or SPACEMIT_EP_TEST_ASSETS_DIR.
  - Content-addressed local caching via --cache-dir or SPACEMIT_EP_TEST_ASSETS_CACHE.
  - Dual-source URL selection (auto, nexus, upstream) matching cmake/deps.txt.
  - Strict SHA-256 verification and safe tar extraction (blocking path traversal).
  - Packing curated manifest assets from a local modelzoo into a release tar.gz.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifest.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "spacemit-ep" / "test-assets"

ENV_ASSETS_DIR = "SPACEMIT_EP_TEST_ASSETS_DIR"
ENV_CACHE_DIR = "SPACEMIT_EP_TEST_ASSETS_CACHE"
ENV_DEPS_SOURCE = "SPACEMIT_EP_DEPS_SOURCE"

COMPLETE_MARKER = ".complete"
NEXUS_HOSTS = frozenset({"nexus.bianbu.xyz"})
VALID_SOURCES = ("auto", "nexus", "upstream")
VALID_TIERS = ("fast", "full")
VALID_BACKENDS = ("tile_compiler", "default")
VALID_ASSET_STATUSES = ("published", "pending_upload")

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_INDEXED_NPY_RE = re.compile(r"^(input|output)_([0-9]+)\.npy$")

_ASSET_ALLOWED_FIELDS = frozenset({"version", "archive", "urls", "sha256", "status", "notes"})
_CASE_ALLOWED_FIELDS = frozenset({
    "id",
    "tier",
    "source",
    "asset",
    "generator",
    "model_path",
    "data_path",
    "backends",
    "threads",
    "context",
    "atol",
    "rtol",
    "cosine",
    "check_standalone_runner",
    "standalone_concurrency",
    "description",
    "skip",
    "skip_reason",
})


class ManifestError(ValueError):
    """Raised when manifest.json violates the schema contract."""


class AssetError(RuntimeError):
    """Raised when an E2E model asset cannot be resolved, verified, or unpacked."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ManifestError(f"non-finite JSON number: {value}")
    return number


def _check_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value) or "__" in value:
        raise ManifestError(f"{field} must be a safe identifier without '__': {value!r}")
    return value


def _check_relative_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value or "\\" in value:
        raise ManifestError(f"{field} must be a nonempty POSIX relative path")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.drive
        or windows.root
        or not posix.parts
        or any(part in ("", ".", "..") for part in posix.parts)
    ):
        raise ManifestError(f"{field} must be a clean relative path without traversal: {value!r}")
    return value


def _check_positive_int(value: Any, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ManifestError(f"{field} must be a positive integer")
    return value


def _check_nonneg_float(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{field} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ManifestError(f"{field} must be a finite nonnegative number")
    return number


def _validate_asset(name: str, spec: Any) -> dict[str, Any]:
    _check_identifier(name, "asset name")
    if name == "generated":
        raise ManifestError("asset name 'generated' is reserved for synthetic generated cases")
    if not isinstance(spec, dict):
        raise ManifestError(f"asset '{name}' must be an object")
    unknown = spec.keys() - _ASSET_ALLOWED_FIELDS
    if unknown:
        raise ManifestError(f"asset '{name}' has unknown fields: {', '.join(sorted(unknown))}")

    urls = spec.get("urls")
    if not isinstance(urls, list) or not urls or not all(isinstance(u, str) and u.strip() for u in urls):
        raise ManifestError(f"asset '{name}'.urls must be a nonempty list of URL strings")
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https", "file"):
            raise ManifestError(f"asset '{name}' has unsupported URL scheme: {url!r}")
        if parsed.scheme in ("http", "https") and not parsed.netloc:
            raise ManifestError(f"asset '{name}' has malformed URL: {url!r}")

    sha256 = spec.get("sha256")
    if sha256 is not None:
        if not isinstance(sha256, str):
            raise ManifestError(f"asset '{name}'.sha256 must be a string or null")
        sha256 = sha256.strip().lower() or None
        if sha256 is not None and not _SHA256_RE.fullmatch(sha256):
            raise ManifestError(f"asset '{name}'.sha256 must be 64 lowercase hex characters")

    status = spec.get("status", "published" if sha256 else "pending_upload")
    if status not in VALID_ASSET_STATUSES:
        raise ManifestError(f"asset '{name}'.status must be one of {', '.join(VALID_ASSET_STATUSES)}")
    if status == "published" and sha256 is None:
        raise ManifestError(f"asset '{name}' is marked 'published' but has no sha256")

    normalized = dict(spec)
    normalized["sha256"] = sha256
    normalized["status"] = status
    normalized["urls"] = list(urls)
    return normalized


def _validate_case(raw: Any, assets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ManifestError("each case entry must be an object")
    unknown = raw.keys() - _CASE_ALLOWED_FIELDS
    if unknown:
        raise ManifestError(f"case has unknown fields: {', '.join(sorted(unknown))}")

    case_id = _check_identifier(raw.get("id"), "case.id")
    tier = raw.get("tier")
    if tier not in VALID_TIERS:
        raise ManifestError(f"case '{case_id}'.tier must be one of {', '.join(VALID_TIERS)}")

    asset_name = raw.get("asset")
    source = raw.get("source")
    if source is None:
        source = "generated" if asset_name == "generated" else "asset"
    if source not in ("asset", "generated"):
        raise ManifestError(f"case '{case_id}'.source must be 'asset' or 'generated'")

    if source == "generated":
        if asset_name not in (None, "generated"):
            raise ManifestError(f"generated case '{case_id}' must use asset='generated'")
        asset_name = "generated"
        _check_relative_path(raw.get("generator"), f"case '{case_id}'.generator")
        if raw.get("model_path") is not None or raw.get("data_path") is not None:
            raise ManifestError(f"generated case '{case_id}' must not define model_path or data_path")
    else:
        if not isinstance(asset_name, str) or asset_name not in assets:
            raise ManifestError(f"case '{case_id}' references unknown asset {asset_name!r}")
        if raw.get("generator") is not None:
            raise ManifestError(f"asset case '{case_id}' must not define generator")
        _check_relative_path(raw.get("model_path"), f"case '{case_id}'.model_path")
        _check_relative_path(raw.get("data_path"), f"case '{case_id}'.data_path")

    backends = raw.get("backends")
    if (
        not isinstance(backends, list)
        or not backends
        or any(b not in VALID_BACKENDS for b in backends)
        or len(set(backends)) != len(backends)
    ):
        raise ManifestError(
            f"case '{case_id}'.backends must be a nonempty list of unique values from {', '.join(VALID_BACKENDS)}"
        )

    raw_threads = raw.get("threads", [1])
    if type(raw_threads) is int:
        threads = [_check_positive_int(raw_threads, f"case '{case_id}'.threads")]
    elif isinstance(raw_threads, list) and raw_threads:
        threads = [_check_positive_int(t, f"case '{case_id}'.threads") for t in raw_threads]
        if len(set(threads)) != len(threads):
            raise ManifestError(f"case '{case_id}'.threads must not contain duplicates")
    else:
        raise ManifestError(f"case '{case_id}'.threads must be a positive integer or nonempty list of integers")

    context = _check_positive_int(raw.get("context", 1), f"case '{case_id}'.context")

    atol_raw = raw.get("atol")
    rtol_raw = raw.get("rtol")
    cosine_raw = raw.get("cosine")
    if cosine_raw is not None:
        if atol_raw is not None or rtol_raw is not None:
            raise ManifestError(
                f"case '{case_id}': cosine mode cannot be combined with finite atol/rtol "
                "(epc_test_runner uses either finite --atol/--rtol or --atol nan --rtol nan)"
            )
        cosine = _check_nonneg_float(cosine_raw, f"case '{case_id}'.cosine")
        if cosine <= 0.0 or cosine > 1.0:
            raise ManifestError(f"case '{case_id}'.cosine must be in (0, 1]")
        atol = None
        rtol = None
    else:
        if atol_raw is None or rtol_raw is None:
            raise ManifestError(f"case '{case_id}' must specify either both atol and rtol or cosine")
        atol = _check_nonneg_float(atol_raw, f"case '{case_id}'.atol")
        rtol = _check_nonneg_float(rtol_raw, f"case '{case_id}'.rtol")
        cosine = None

    check_standalone = raw.get("check_standalone_runner", "tile_compiler" in backends)
    if not isinstance(check_standalone, bool):
        raise ManifestError(f"case '{case_id}'.check_standalone_runner must be a boolean")
    standalone_concurrency = _check_positive_int(
        raw.get("standalone_concurrency", 2), f"case '{case_id}'.standalone_concurrency"
    )

    skip = raw.get("skip", False)
    if not isinstance(skip, bool):
        raise ManifestError(f"case '{case_id}'.skip must be a boolean")
    skip_reason = raw.get("skip_reason", "")
    if not isinstance(skip_reason, str):
        raise ManifestError(f"case '{case_id}'.skip_reason must be a string")

    normalized = dict(raw)
    normalized.update({
        "id": case_id,
        "tier": tier,
        "source": source,
        "asset": asset_name,
        "backends": list(backends),
        "threads": threads,
        "context": context,
        "atol": atol,
        "rtol": rtol,
        "cosine": cosine,
        "check_standalone_runner": check_standalone,
        "standalone_concurrency": standalone_concurrency,
        "skip": skip,
        "skip_reason": skip_reason,
    })
    return normalized


def validate_manifest(document: Any) -> dict[str, Any]:
    """Validate and normalize a decoded manifest document."""
    if not isinstance(document, dict):
        raise ManifestError("manifest root must be a JSON object")
    allowed_root = {"schema_version", "description", "assets", "cases"}
    unknown = document.keys() - allowed_root
    if unknown:
        raise ManifestError(f"manifest has unknown top-level fields: {', '.join(sorted(unknown))}")
    if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ManifestError("manifest schema_version must be integer 1")

    raw_assets = document.get("assets")
    if not isinstance(raw_assets, dict):
        raise ManifestError("manifest.assets must be an object")
    assets = {name: _validate_asset(name, spec) for name, spec in raw_assets.items()}

    raw_cases = document.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ManifestError("manifest.cases must be a nonempty list")
    cases = []
    seen_ids: set[str] = set()
    for entry in raw_cases:
        case = _validate_case(entry, assets)
        if case["id"] in seen_ids:
            raise ManifestError(f"duplicate case id: {case['id']}")
        seen_ids.add(case["id"])
        cases.append(case)

    return {
        "schema_version": 1,
        "description": document.get("description", ""),
        "assets": assets,
        "cases": cases,
    }


def load_manifest(manifest_path: Path | str = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load and strictly validate manifest.json."""
    path = Path(manifest_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
        document = json.loads(
            raw_text,
            object_pairs_hook=_unique_object,
            parse_float=_strict_float,
            parse_constant=_strict_float,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"failed to read manifest {path}: {exc}") from exc
    return validate_manifest(document)


def normalize_source(source: str | None) -> str:
    """Normalize URL source preference from CLI flag or SPACEMIT_EP_DEPS_SOURCE."""
    effective = (source if source is not None else os.environ.get(ENV_DEPS_SOURCE, "auto")).strip().lower()
    if effective not in VALID_SOURCES:
        raise AssetError(
            f"invalid source {effective!r} (expected one of: {', '.join(VALID_SOURCES)})"
        )
    return effective


def select_urls(urls: list[str], source: str = "auto") -> list[str]:
    """Select and order candidate URLs matching cmake/spacemit_dependencies.cmake."""
    mode = normalize_source(source)
    local_urls: list[str] = []
    nexus_urls: list[str] = []
    upstream_urls: list[str] = []

    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme == "file":
            local_urls.append(url)
        elif parsed.scheme in ("http", "https"):
            host = (parsed.hostname or "").lower()
            if host in NEXUS_HOSTS:
                nexus_urls.append(url)
            else:
                upstream_urls.append(url)
        else:
            raise AssetError(f"unsupported URL scheme in {url!r}")

    if local_urls:
        return list(urls)
    if mode == "auto":
        return nexus_urls + upstream_urls
    if mode == "nexus":
        if not nexus_urls:
            raise AssetError("no Nexus mirror URL available for source='nexus'")
        return nexus_urls
    if not upstream_urls:
        raise AssetError("no upstream URL available for source='upstream'")
    return upstream_urls


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download_from_url(url: str, dest_path: Path, timeout: int) -> str:
    """Stream URL into dest_path and return its SHA-256 digest."""
    hasher = hashlib.sha256()
    req: Any = Request(url, headers={"User-Agent": "spacemit-ep-e2e-fetch/1"}) if url.startswith(("http://", "https://")) else url
    with urlopen(req, timeout=timeout) as response, dest_path.open("wb") as out:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
            out.write(chunk)
    return hasher.hexdigest()


def _is_retryable_download_error(url: str, exc: Exception) -> bool:
    if not url.startswith(("http://", "https://")):
        return False
    if isinstance(exc, HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    return isinstance(exc, (URLError, http.client.HTTPException, OSError))


def download_verified_archive(
    urls: list[str],
    dest_path: Path,
    expected_sha256: str,
    *,
    asset_name: str,
    timeout: int = 60,
    retries: int = 3,
) -> Path:
    """Atomically download from candidate URLs and enforce full SHA-256 verification."""
    if not expected_sha256 or not _SHA256_RE.fullmatch(expected_sha256):
        raise AssetError(
            f"asset '{asset_name}' has no valid sha256 configured in manifest; "
            f"populate 'sha256' or pass --assets-dir / {ENV_ASSETS_DIR}"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    max_attempts = max(1, retries)

    for url in urls:
        last_error: str | None = None
        for attempt in range(1, max_attempts + 1):
            fd, tmp_name = tempfile.mkstemp(prefix=f".{asset_name}.", suffix=".part", dir=dest_path.parent)
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                actual = _download_from_url(url, tmp_path, timeout=timeout)
                if actual != expected_sha256:
                    last_error = f"{url}: sha256 mismatch (expected {expected_sha256}, got {actual})"
                    tmp_path.unlink(missing_ok=True)
                    break
                os.replace(tmp_path, dest_path)
                return dest_path
            except (URLError, http.client.HTTPException, OSError, ValueError) as exc:
                last_error = f"{url}: {exc}"
                tmp_path.unlink(missing_ok=True)
                if attempt < max_attempts and _is_retryable_download_error(url, exc):
                    time.sleep(float(attempt))
                    continue
                break
        if last_error is not None:
            errors.append(last_error)

    detail = "; ".join(errors) if errors else "no URLs attempted"
    raise AssetError(f"failed to download verified archive for asset '{asset_name}': {detail}")


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a tar archive into dest_dir, blocking traversal and unsafe entries."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(archive_path, mode="r:*") as archive:
            members = archive.getmembers()
            for member in members:
                raw_name = member.name
                if not raw_name or "\x00" in raw_name or "\\" in raw_name:
                    raise AssetError(f"unsafe archive member name: {raw_name!r}")
                posix = PurePosixPath(raw_name)
                windows = PureWindowsPath(raw_name)
                if posix.is_absolute() or windows.drive or windows.root or ".." in posix.parts:
                    raise AssetError(f"archive member escapes extraction root: {raw_name!r}")
                if member.issym() or member.islnk():
                    raise AssetError(f"refusing symlink/hardlink in asset archive: {raw_name!r}")
                if not (member.isfile() or member.isdir()):
                    raise AssetError(f"refusing non-regular entry in asset archive: {raw_name!r}")
                target = (dest_root / posix).resolve()
                if target != dest_root and not target.is_relative_to(dest_root):
                    raise AssetError(f"archive member resolves outside destination: {raw_name!r}")

            archive.extractall(dest_root, filter="data")
    except AssetError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise AssetError(f"failed to extract archive {archive_path}: {exc}") from exc


def _cache_hit(target_dir: Path, asset_name: str, expected_sha256: str) -> bool:
    marker = target_dir / COMPLETE_MARKER
    if not target_dir.is_dir() or not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return (
        isinstance(data, dict)
        and data.get("asset") == asset_name
        and data.get("sha256") == expected_sha256
    )


def resolve_asset_root(
    asset_name: str,
    manifest: dict[str, Any],
    *,
    assets_dir: Path | str | None = None,
    cache_dir: Path | str | None = None,
    source: str | None = None,
    timeout: int = 60,
) -> Path:
    """Resolve the local root directory for a named manifest asset.

    Resolution order:
      1. Explicit --assets-dir or SPACEMIT_EP_TEST_ASSETS_DIR (zero network).
      2. Cache directory hit with valid .complete marker matching full sha256.
      3. Atomic download + full sha256 verification + safe extraction into cache.
    """
    override = assets_dir if assets_dir is not None else os.environ.get(ENV_ASSETS_DIR)
    if override:
        override_path = Path(override).expanduser().resolve()
        if not override_path.is_dir():
            raise AssetError(f"assets directory does not exist: {override_path}")
        return override_path

    assets = manifest.get("assets", {})
    if asset_name not in assets:
        raise AssetError(f"unknown asset '{asset_name}' in manifest")
    spec = assets[asset_name]

    expected_sha256 = spec.get("sha256")
    if not expected_sha256:
        raise AssetError(
            f"asset '{asset_name}' is not published yet (sha256 is unset, status={spec.get('status')!r}). "
            f"Populate 'sha256' in manifest.json after uploading the archive, or provide a local modelzoo "
            f"via --assets-dir or {ENV_ASSETS_DIR}."
        )

    cache_root_raw = cache_dir if cache_dir is not None else os.environ.get(ENV_CACHE_DIR)
    cache_root = Path(cache_root_raw).expanduser().resolve() if cache_root_raw else DEFAULT_CACHE_DIR.resolve()
    target_dir = cache_root / f"{asset_name}-{expected_sha256[:16]}"
    if _cache_hit(target_dir, asset_name, expected_sha256):
        return target_dir

    candidate_urls = select_urls(spec["urls"], source=normalize_source(source))
    cache_root.mkdir(parents=True, exist_ok=True)
    archive_name = spec.get("archive") or f"{asset_name}.tar.gz"

    staging_root = Path(tempfile.mkdtemp(prefix=f".staging-{asset_name}-", dir=cache_root))
    archive_path = staging_root / archive_name
    extract_dir = staging_root / "extracted"
    try:
        download_verified_archive(
            candidate_urls,
            archive_path,
            expected_sha256,
            asset_name=asset_name,
            timeout=timeout,
        )
        safe_extract_tar(archive_path, extract_dir)
        marker_payload = json.dumps({"asset": asset_name, "sha256": expected_sha256}, indent=2) + "\n"
        (extract_dir / COMPLETE_MARKER).write_text(marker_payload, encoding="utf-8")

        if target_dir.exists():
            if _cache_hit(target_dir, asset_name, expected_sha256):
                return target_dir
            shutil.rmtree(target_dir, ignore_errors=True)
        try:
            os.replace(extract_dir, target_dir)
        except OSError as exc:
            if _cache_hit(target_dir, asset_name, expected_sha256):
                return target_dir
            raise AssetError(f"failed to publish cache directory {target_dir}: {exc}") from exc
        return target_dir
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def _discover_npy_test_cases(data_dir: Path) -> list[tuple[Path, list[Path]]]:
    """Find sorted test_case_*/case_* subdirectories containing valid indexed NPY files."""
    if not data_dir.is_dir():
        raise AssetError(f"dataset directory does not exist: {data_dir}")
    case_dirs = sorted(
        entry
        for entry in data_dir.iterdir()
        if entry.is_dir() and (entry.name.startswith("test_case_") or entry.name.startswith("case_"))
    )
    valid: list[tuple[Path, list[Path]]] = []
    for case_dir in case_dirs:
        inputs: dict[int, Path] = {}
        outputs: dict[int, Path] = {}
        for item in sorted(case_dir.iterdir()):
            if not item.is_file():
                continue
            match = _INDEXED_NPY_RE.fullmatch(item.name)
            if not match:
                continue
            kind, idx = match.group(1), int(match.group(2))
            if kind == "input":
                inputs[idx] = item
            else:
                outputs[idx] = item
        if not inputs or not outputs:
            continue
        expected_input_indices = list(range(len(inputs)))
        if sorted(inputs) != expected_input_indices:
            raise AssetError(f"non-contiguous NPY input indices in {case_dir}")
        files = [inputs[i] for i in expected_input_indices] + [outputs[i] for i in sorted(outputs)]
        valid.append((case_dir, files))
    return valid


def pack_asset_archive(
    manifest: dict[str, Any],
    modelzoo_root: Path | str,
    output_path: Path | str,
    *,
    asset_name: str = "ep_e2e_v1",
    max_test_cases: int = 0,
) -> dict[str, Any]:
    """Pack manifest-referenced ONNX models and NPY test cases into a deterministic tar.gz."""
    if asset_name not in manifest["assets"]:
        raise AssetError(f"unknown asset '{asset_name}' in manifest")
    if max_test_cases < 0:
        raise AssetError("--max-test-cases must be >= 0")

    root = Path(modelzoo_root).expanduser().resolve()
    if not root.is_dir():
        raise AssetError(f"modelzoo root does not exist: {root}")

    selected_cases = [c for c in manifest["cases"] if c["source"] == "asset" and c["asset"] == asset_name]
    if not selected_cases:
        raise AssetError(f"manifest has no cases referencing asset '{asset_name}'")

    # Map archive relative POSIX path -> source file path.
    files_to_pack: dict[str, Path] = {}
    for case in selected_cases:
        model_rel = case["model_path"]
        model_src = root / model_rel
        if not model_src.is_file():
            raise AssetError(f"missing model for case '{case['id']}': {model_src}")
        files_to_pack[model_rel] = model_src

        data_rel = PurePosixPath(case["data_path"])
        data_src = root / data_rel
        npy_cases = _discover_npy_test_cases(data_src)
        min_required = case["context"]
        if len(npy_cases) < min_required:
            raise AssetError(
                f"case '{case['id']}' requires at least {min_required} NPY test cases in {data_src}, "
                f"found {len(npy_cases)}"
            )
        if max_test_cases > 0:
            limit = max(max_test_cases, min_required)
            npy_cases = npy_cases[:limit]
        for case_dir, npy_files in npy_cases:
            for npy_file in npy_files:
                arc_rel = (data_rel / case_dir.name / npy_file.name).as_posix()
                files_to_pack[arc_rel] = npy_file

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    os.close(fd)
    tmp_archive = Path(tmp_name)

    try:
        with (
            tmp_archive.open("wb") as raw_out,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz_out,
            tarfile.open(fileobj=gz_out, mode="w", format=tarfile.PAX_FORMAT) as archive,
        ):
            for arc_rel in sorted(files_to_pack):
                src_path = files_to_pack[arc_rel]
                with src_path.open("rb") as src_stream:
                    st = os.fstat(src_stream.fileno())
                    if not stat.S_ISREG(st.st_mode):
                        raise AssetError(f"expected regular file while packing: {src_path}")
                    info = tarfile.TarInfo(name=arc_rel)
                    info.size = st.st_size
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    archive.addfile(info, src_stream)
        os.replace(tmp_archive, out)
    except BaseException:
        tmp_archive.unlink(missing_ok=True)
        raise

    digest = sha256_file(out)
    size_bytes = out.stat().st_size
    return {
        "asset": asset_name,
        "output": str(out),
        "sha256": digest,
        "size_bytes": size_bytes,
        "file_count": len(files_to_pack),
        "case_count": len(selected_cases),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve, fetch, verify, or pack SpacemiT-EP E2E test model assets."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to manifest.json (default: %(default)s)",
    )
    parser.add_argument(
        "--asset",
        default="ep_e2e_v1",
        help="Asset bundle name defined in manifest.json (default: %(default)s)",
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
        help=f"Local cache directory for downloaded archives (or set {ENV_CACHE_DIR})",
    )
    parser.add_argument(
        "--source",
        choices=VALID_SOURCES,
        default=None,
        help=f"Download source preference: auto, nexus, upstream (or set {ENV_DEPS_SOURCE})",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-URL download timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--pack-from",
        type=Path,
        default=None,
        metavar="MODELZOO_ROOT",
        help="Pack manifest-listed models and NPY test cases from MODELZOO_ROOT into --output",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="ARCHIVE_TAR_GZ",
        help="Output .tar.gz path when using --pack-from",
    )
    parser.add_argument(
        "--max-test-cases",
        type=int,
        default=0,
        help="Optional cap on NPY test cases per model when packing (0 = pack all; always >= case.context)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.pack_from is not None:
            if args.output is None:
                parser.error("--output is required when using --pack-from")
            summary = pack_asset_archive(
                manifest,
                args.pack_from,
                args.output,
                asset_name=args.asset,
                max_test_cases=args.max_test_cases,
            )
            print(json.dumps(summary, indent=2))
            return 0
        if args.output is not None:
            parser.error("--output is only valid with --pack-from")

        root = resolve_asset_root(
            args.asset,
            manifest,
            assets_dir=args.assets_dir,
            cache_dir=args.cache_dir,
            source=args.source,
            timeout=args.timeout,
        )
        print(root)
        return 0
    except (ManifestError, AssetError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
