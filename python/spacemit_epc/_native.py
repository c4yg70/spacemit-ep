# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Versioned ctypes declarations for the standalone runtime adapter."""
import ctypes as C
from functools import lru_cache
from pathlib import Path


class Buffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("bytes", C.c_size_t)]


class TensorInfo(C.Structure):
    _fields_ = [
        ("name", C.c_char_p), ("dtype", C.c_uint32), ("rank", C.c_size_t),
        ("shape", C.POINTER(C.c_int64)), ("bytes", C.c_size_t),
    ]


@lru_cache(maxsize=1)
def load_library():
    # The wheel carries exactly one runtime, named by the EP release SONAME.
    libraries = list(Path(__file__).resolve().parent.glob("libspacemit_epc_runtime.so.*"))
    if len(libraries) != 1:
        raise RuntimeError("expected exactly one packaged libspacemit_epc_runtime SONAME")
    lib = C.CDLL(str(libraries[0]))
    lib.SpacemitEpcAbiVersion.argtypes = []
    lib.SpacemitEpcAbiVersion.restype = C.c_uint32
    version = lib.SpacemitEpcAbiVersion()
    if version != 1:
        raise RuntimeError(f"unsupported spacemit_epc adapter ABI: {version} (expected 1)")
    error = [C.POINTER(C.c_char), C.c_size_t]
    declarations = {
        "SpacemitEpcCreate": [C.c_char_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)] + error,
        "SpacemitEpcGetInfo": [C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t),
                               C.POINTER(C.c_uint32)] + error,
        "SpacemitEpcGetTensorInfo": [C.c_void_p, C.c_int, C.c_size_t, C.POINTER(TensorInfo)] + error,
        "SpacemitEpcRun": [C.c_void_p, C.POINTER(Buffer), C.c_size_t,
                           C.POINTER(Buffer), C.c_size_t] + error,
    }
    for name, args in declarations.items():
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = C.c_int
    lib.SpacemitEpcDestroy.argtypes = [C.c_void_p]
    lib.SpacemitEpcDestroy.restype = None
    return lib


def checked(function, *args):
    error = C.create_string_buffer(4096)
    if function(*args, error, len(error)):
        raise RuntimeError(error.value.decode("utf-8", errors="replace"))
