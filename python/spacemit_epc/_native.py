# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Versioned ctypes declarations for the standalone runtime adapter."""
import ctypes as C
from functools import lru_cache
from pathlib import Path


class DLDevice(C.Structure):
    _fields_ = [("device_type", C.c_int32), ("device_id", C.c_int32)]


class DLDataType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class DLTensor(C.Structure):
    _fields_ = [
        ("data", C.c_void_p), ("device", DLDevice), ("ndim", C.c_int32), ("dtype", DLDataType),
        ("shape", C.POINTER(C.c_int64)), ("strides", C.POINTER(C.c_int64)), ("byte_offset", C.c_uint64),
    ]


class SpineTensorDesc(C.Structure):
    _fields_ = [
        ("name", C.c_char_p), ("bytes", C.c_size_t), ("alignment", C.c_size_t), ("mem", DLTensor),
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
    if version != 2:
        raise RuntimeError(f"unsupported spacemit_epc adapter ABI: {version} (expected 2)")
    error = [C.POINTER(C.c_char), C.c_size_t]
    declarations = {
        "SpacemitEpcCreate": [C.c_char_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_void_p)] + error,
        "SpacemitEpcGetInfo": [C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t),
                               C.POINTER(C.c_uint32)] + error,
        "SpacemitEpcGetTensorInfo": [C.c_void_p, C.c_int, C.c_size_t, C.POINTER(SpineTensorDesc)] + error,
        "SpacemitEpcRun": [C.c_void_p, C.POINTER(DLTensor), C.c_size_t,
                           C.POINTER(DLTensor), C.c_size_t] + error,
    }
    for name, args in declarations.items():
        try:
            function = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(f"incompatible spacemit_epc runtime, missing {name}") from exc
        function.argtypes = args
        function.restype = C.c_int
    lib.SpacemitEpcDestroy.argtypes = [C.c_void_p]
    lib.SpacemitEpcDestroy.restype = None
    return lib


def checked(function, *args):
    error = C.create_string_buffer(4096)
    if function(*args, error, len(error)):
        raise RuntimeError(error.value.decode("utf-8", errors="replace"))
