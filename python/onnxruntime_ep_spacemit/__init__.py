# SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT

"""Library discovery for the SpacemiT ONNX Runtime plugin execution provider.

Register ``get_library_path()`` explicitly with
``onnxruntime.register_execution_provider_library``. Select a device whose
``ep_name`` equals ``get_ep_name()`` from ``onnxruntime.get_ep_devices()``, then
attach it with ``SessionOptions.add_provider_for_devices`` before creating a
session. To preserve floating QDQ weights and bias, include
``WeightBiasQuantization`` in the session's ``optimization.disable_specified_optimizers``
entry before creating the session. Importing this package does not modify ONNX Runtime.
"""

from pathlib import Path

__all__ = ["get_library_path", "get_ep_name"]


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
