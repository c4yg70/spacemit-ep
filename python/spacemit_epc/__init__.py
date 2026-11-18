# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""NumPy inference for precompiled SpacemiT EPC bundles; no ORT dependency."""
import ctypes as C
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ._native import Buffer, TensorInfo, checked, load_library

__all__ = ["InferenceSession", "NodeArg"]

_DTYPES = {1: np.dtype("float16"), 2: np.dtype("float32"), 3: np.dtype("int8"),
           4: np.dtype("uint8"), 5: np.dtype("int16"), 6: np.dtype("int32"),
           7: np.dtype("int64"), 8: np.dtype("float64")}


@dataclass(frozen=True)
class NodeArg:
    """Immutable boundary metadata, independent of the native session lifetime."""
    name: str
    shape: tuple
    dtype: np.dtype


def _path(value):
    encoded = os.fsencode(value)
    if b"\0" in encoded:
        raise ValueError("paths must not contain NUL bytes")
    return encoded


class InferenceSession:
    """Load once and reuse one EPC execution context.

    run(output_names, input_feed) returns independent NumPy arrays. A session
    cannot run or close concurrently with another call on the same session.
    Execution threads are fixed by the bundle's compiled grid_size.
    """

    def __init__(self, bundle_dir, *, dump_dir=None, profile_prefix=None):
        self._lock = threading.Lock()
        self._handle = C.c_void_p()
        self._lib = load_library()
        checked(self._lib.SpacemitEpcCreate, _path(bundle_dir),
                None if dump_dir is None else _path(dump_dir),
                None if profile_prefix is None else _path(profile_prefix), C.byref(self._handle))
        try:
            self._finalizer = weakref.finalize(self, self._lib.SpacemitEpcDestroy, self._handle)
            inputs, outputs, grid = C.c_size_t(), C.c_size_t(), C.c_uint32()
            checked(self._lib.SpacemitEpcGetInfo, self._handle,
                    C.byref(inputs), C.byref(outputs), C.byref(grid))
            self._grid_size = grid.value
            self._inputs = self._metadata(False, inputs.value)
            self._outputs = self._metadata(True, outputs.value)
        except BaseException:
            if hasattr(self, "_finalizer"):
                self._finalizer()
            else:
                self._lib.SpacemitEpcDestroy(self._handle)
            self._handle = C.c_void_p()
            raise

    def _metadata(self, output, count):
        result = []
        for index in range(count):
            info = TensorInfo()
            checked(self._lib.SpacemitEpcGetTensorInfo, self._handle, int(output), index, C.byref(info))
            if info.dtype not in _DTYPES:
                raise RuntimeError(f"unsupported EPC tensor dtype: {info.dtype}")
            shape = tuple(info.shape[i] for i in range(info.rank))
            dtype = _DTYPES[info.dtype]
            expected = dtype.itemsize
            for dimension in shape:
                expected *= dimension
            if expected != info.bytes:
                raise RuntimeError("inconsistent EPC tensor byte capacity")
            result.append(NodeArg(info.name.decode("utf-8"), shape, dtype))
        return tuple(result)

    @contextmanager
    def _access(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("session is already in use")
        try:
            if not self._handle:
                raise RuntimeError("session is closed")
            yield
        finally:
            self._lock.release()

    @property
    def grid_size(self):
        """Read-only number of workers fixed at compilation time."""
        return self._grid_size

    def get_inputs(self):
        return list(self._inputs)

    def get_outputs(self):
        return list(self._outputs)

    def run(self, output_names, input_feed):
        with self._access():
            if not isinstance(input_feed, Mapping):
                raise TypeError("input_feed must be a mapping of names to NumPy arrays")
            if set(input_feed) != {v.name for v in self._inputs}:
                raise ValueError("input names must exactly match get_inputs()")
            if output_names is None:
                names = [v.name for v in self._outputs]
            else:
                if isinstance(output_names, (str, bytes)) or not isinstance(output_names, Sequence):
                    raise TypeError("output_names must be a sequence of names or None")
                names = list(output_names)
                if any(not isinstance(name, str) for name in names):
                    raise TypeError("output names must be strings")
            indices = {v.name: i for i, v in enumerate(self._outputs)}
            if any(name not in indices for name in names):
                raise ValueError("unknown output name")
            inputs = []
            for desc in self._inputs:
                value = input_feed[desc.name]
                if not isinstance(value, np.ndarray):
                    raise TypeError(f"input {desc.name!r} must be a NumPy array")
                if value.dtype != desc.dtype:
                    raise TypeError(f"input {desc.name!r}: expected {desc.dtype}, got {value.dtype}")
                if value.shape != desc.shape:
                    raise ValueError(f"input {desc.name!r}: expected shape {desc.shape}, got {value.shape}")
                inputs.append(np.ascontiguousarray(value))
            outputs = [np.empty(v.shape, dtype=v.dtype) for v in self._outputs]
            in_buffers = (Buffer * len(inputs))(*[Buffer(v.ctypes.data, v.nbytes) for v in inputs])
            out_buffers = (Buffer * len(outputs))(*[Buffer(v.ctypes.data, v.nbytes) for v in outputs])
            checked(self._lib.SpacemitEpcRun, self._handle,
                    in_buffers, len(inputs), out_buffers, len(outputs))
            return [outputs[indices[name]] for name in names]

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("session is already in use")
        try:
            if self._handle:
                self._finalizer()
                self._handle = C.c_void_p()
        finally:
            self._lock.release()

    def __enter__(self):
        with self._access():
            return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
