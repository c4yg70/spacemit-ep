// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Types the engine used to borrow from ONNX Runtime's private headers.
//
// This header used to pull in 24 ONNX Runtime-internal headers (core/framework/...,
// core/graph/...). Those are not part of ORT's installed public API, so a plugin EP cannot
// depend on them; ORT 1.31.1 also deleted several of them outright. Everything below is now
// either a standard/third-party type (ONNX protobuf, gsl, STL) or an EP-owned type, and
// the semantic graph is defined independently in framework/spine_graph.h.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gsl/gsl>

// ONNX protobuf types (attributes, initializers, TypeProto). ONNX is a standalone
// dependency of the EP, not an ONNX Runtime internal header.
#include <onnx/onnx_pb.h>

// SPINE_THROW_EX keeps the exception category and message format of ORT_THROW.
#include "core/spine_exception.h"

namespace onnxruntime {

/// Node identifiers. ORT's NodeIndex is a size_t; the engine only needs the alias.
using NodeIndex = size_t;

/// Small-buffer vector used by a handful of engine containers.
template <typename T, size_t N = 4> using InlinedVector = std::vector<T>;

using ProviderOptions = std::map<std::string, std::string>;

/// Node attributes, keyed by attribute name.
using NodeAttributes = std::map<std::string, ONNX_NAMESPACE::AttributeProto>;

namespace common {

/// Minimal Status analogue. ORT's own Status lives in a private header that a plugin EP
/// cannot include, and the engine only needs "ok / message".
class Status {
  public:
    Status() = default;

    static Status OK() { return Status(); }

    explicit Status(std::string message) : message_(std::move(message)), ok_(false) {}

    bool IsOK() const { return ok_; }

    bool ok() const { return ok_; }

    const std::string & ErrorMessage() const { return message_; }

    const std::string & error_message() const { return message_; }

    std::string ToString() const { return ok_ ? std::string("OK") : message_; }

  private:
    std::string message_;
    bool        ok_ = true;
};

}  // namespace common

using common::Status;

}  // namespace onnxruntime

namespace onnx {

/// Padding auto-inference mode, mirroring the ONNX operator attribute domain.
enum class AutoPadType {
    NOTSET = 0,
    VALID,
    SAME_UPPER,
    SAME_LOWER,
};

/// Tensor element types used by the plugin bridge. Values match ONNX TensorProto::DataType
/// so they can be compared with the `data_type` field directly.
enum class DataType : int32_t {
    UNDEFINED  = 0,
    FLOAT32    = 1,
    UINT8      = 2,
    INT8       = 3,
    UINT16     = 4,
    INT16      = 5,
    INT32      = 6,
    INT64      = 7,
    STRING     = 8,
    BOOL       = 9,
    FLOAT16    = 10,
    DOUBLE     = 11,
    UINT32     = 12,
    UINT64     = 13,
    COMPLEX64  = 14,
    COMPLEX128 = 15,
    BFLOAT16   = 16,
};

}  // namespace onnx

using onnx::AutoPadType;
using onnx::DataType;

inline std::ostream & operator<<(std::ostream & os, DataType type) {
    return os << static_cast<int32_t>(type);
}

namespace onnxruntime {

/// Allocator callbacks handed to the EP by ONNX Runtime. These match the C API's
/// OrtAllocator function pointer shapes.
using AllocatorHandle = void *;
using AllocateFunc    = void * (*) (AllocatorHandle, size_t);
using DestroyFunc     = void (*)(AllocatorHandle, void *);

using HashValue = size_t;

}  // namespace onnxruntime

namespace onnxruntime {
namespace utils {

/// True when a TensorProto carries its payload in `raw_data` rather than a typed field.
/// ONNX Runtime exposes this from a private header (core/graph/onnx_protobuf.h); the check
/// itself is one field access.
inline bool HasRawData(const ONNX_NAMESPACE::TensorProto & tensor) {
    return tensor.has_raw_data();
}

}  // namespace utils
}  // namespace onnxruntime

namespace onnxruntime {
inline void _appendEnforceArgs(std::ostringstream &) {}

template <typename T, typename... Rest>
inline void _appendEnforceArgs(std::ostringstream & oss, const T & first, const Rest &... rest) {
    oss << ' ' << first;
    _appendEnforceArgs(oss, rest...);
}
}  // namespace onnxruntime

/// Errors that ORT's headers used to provide.
/// Accepts one or more streamable arguments, matching ORT's variadic macro.
#define ORT_THROW(...)                                                    \
    do {                                                                  \
        std::ostringstream _ort_throw_oss;                                \
        ::onnxruntime::_appendEnforceArgs(_ort_throw_oss, ##__VA_ARGS__); \
        SPINE_THROW_EX("{}", _ort_throw_oss.str());                       \
    } while (false)

#define ORT_UNUSED_PARAMETER(x) (void) (x)

#define ORT_ENFORCE(condition, ...)                                \
    do {                                                           \
        if (!(condition)) {                                        \
            std::ostringstream _ort_enforce_oss;                   \
            _ort_enforce_oss << "ORT_ENFORCE failed: " #condition; \
            _appendEnforceArgs(_ort_enforce_oss, ##__VA_ARGS__);   \
            ORT_THROW(_ort_enforce_oss.str());                     \
        }                                                          \
    } while (false)

/// Minimal logging shim. ORT's own logging macros come from a private header, so the engine
/// writes to stderr instead. Kept intentionally simple: nothing in the engine depends on
/// the destination, only on the severity stream interface.
namespace onnxruntime {
namespace logging {

enum class Severity { kVERBOSE, kINFO, kWARNING, kERROR, kFATAL };

inline std::ostream & LogStream(Severity /*severity*/) {
    return std::cerr;
}

}  // namespace logging
}  // namespace onnxruntime

#define LOGS_DEFAULT(severity) ::onnxruntime::logging::LogStream(::onnxruntime::logging::Severity::k##severity)

/// Operator domain names. ORT declares these in core/graph/constants.h, a private header.
namespace onnxruntime {
constexpr const char * kOnnxDomain                = "";
constexpr const char * kOnnxDomainAlias           = "ai.onnx";
constexpr const char * kMSDomain                  = "com.microsoft";
constexpr const char * kMSInternalNHWCDomain      = "com.ms.internal.nhwc";
constexpr const char * kSpaceMITExecutionProvider = "SpacemiTExecutionProvider";
}  // namespace onnxruntime
