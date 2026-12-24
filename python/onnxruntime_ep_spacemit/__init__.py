# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

"""Library discovery and default session configuration for the SpacemiT ONNX Runtime EP.

Register ``get_library_path()`` explicitly with
``onnxruntime.register_execution_provider_library``. Select a device whose
``ep_name`` equals ``get_ep_name()`` from ``onnxruntime.get_ep_devices()``, then
attach it with ``SessionOptions.add_provider_for_devices`` before creating a
session. Use ``init_default_session_config()`` to initialize SpacemiT EP's
recommended ONNX Runtime ``SessionOptions`` defaults (INT8 QDQ enabled,
``WeightBiasQuantization`` disabled to preserve floating QDQ weights and bias,
inter/intra-op spinning disabled, and ORT intra/inter-op threads defaulted to
``1`` when unset). Importing this package does not import or modify ONNX Runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import onnxruntime

__all__ = ["get_library_path", "get_ep_name", "init_default_session_config"]

_DEFAULT_SESSION_CONFIG_ENTRIES: tuple[tuple[str, str], ...] = (
    ("session.qdqisint8allowed", "1"),
    ("optimization.disable_specified_optimizers", "WeightBiasQuantization"),
    ("session.inter_op.allow_spinning", "0"),
    ("session.intra_op.allow_spinning", "0"),
)
_DEFAULT_ORT_INTRA_OP_NUM_THREADS = 1
_DEFAULT_ORT_INTER_OP_NUM_THREADS = 1


def get_library_path() -> str:
    """Return the packaged EP library path, rejecting missing or ambiguous binaries."""
    module_dir = Path(__file__).resolve().parent
    paths = {path.resolve() for path in module_dir.glob("libonnxruntime_ep_spacemit.so*") if path.is_file()}
    if len(paths) != 1:
        raise RuntimeError(
            f"Expected exactly one SpacemiT EP library in {module_dir}, "
            f"found {len(paths)}: {sorted(path.name for path in paths)}"
        )
    return str(paths.pop())


def get_ep_name() -> str:
    """Return the exact name reported by the SpacemiT EP factory."""
    return "SpacemiTExecutionProvider"


def _validate_session_options(session_options: Any) -> None:
    if isinstance(session_options, type):
        raise TypeError("session_options must be an onnxruntime.SessionOptions instance or None")
    has_add = callable(getattr(session_options, "add_session_config_entry", None))
    has_query = callable(getattr(session_options, "has_session_config_entry", None)) or callable(
        getattr(session_options, "get_session_config_entry", None)
    )
    if not (has_add and has_query):
        raise TypeError("session_options must be an onnxruntime.SessionOptions instance or None")
    for attr in ("intra_op_num_threads", "inter_op_num_threads"):
        if not hasattr(session_options, attr):
            raise TypeError("session_options must be an onnxruntime.SessionOptions instance or None")
        value = getattr(session_options, attr)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"session_options.{attr} must be an int")


def _has_session_config_entry(session_options: Any, key: str) -> bool:
    has_entry = getattr(session_options, "has_session_config_entry", None)
    if callable(has_entry):
        return bool(has_entry(key))
    try:
        session_options.get_session_config_entry(key)
    except KeyError:
        return False
    except RuntimeError as exc:
        if f"does not have configuration with key: {key}" in str(exc):
            return False
        raise
    return True


def init_default_session_config(
    session_options: onnxruntime.SessionOptions | None = None,
) -> onnxruntime.SessionOptions:
    """Apply SpacemiT EP default ONNX Runtime session settings and return ``session_options``.

    When ``session_options`` is ``None``, imports ``onnxruntime`` lazily and creates a
    new ``onnxruntime.SessionOptions`` instance. Existing session config entries
    (including explicit empty strings) and non-zero ``intra_op_num_threads`` /
    ``inter_op_num_threads`` values are preserved. Callers may modify any option on
    the returned ``SessionOptions`` before creating an ``InferenceSession``.
    """
    if session_options is None:
        import onnxruntime as ort

        session_options = ort.SessionOptions()
    else:
        _validate_session_options(session_options)

    missing_entries = [
        (key, value)
        for key, value in _DEFAULT_SESSION_CONFIG_ENTRIES
        if not _has_session_config_entry(session_options, key)
    ]

    if session_options.intra_op_num_threads == 0:
        session_options.intra_op_num_threads = _DEFAULT_ORT_INTRA_OP_NUM_THREADS
    if session_options.inter_op_num_threads == 0:
        session_options.inter_op_num_threads = _DEFAULT_ORT_INTER_OP_NUM_THREADS
    for key, value in missing_entries:
        session_options.add_session_config_entry(key, value)
    return session_options
