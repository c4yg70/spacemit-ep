// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Public core memory and tensor vocabulary shared by plugins, generated code
// and standalone consumers. This header has no EP, ORT, kernel or EPC dependency.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace spacemit::core {

// Numeric values are frozen: they travel through the shared ABI's memory_type
// field, so they must not be renumbered.
enum class SpineMemoryType : int64_t {
    Default = 0,
    MMZ     = 2,
};

// Every pointer `Alloc` returns is aligned to at least this many bytes. It is
// stated by the header that promises it; the cache line is the value because the
// kernels address these buffers as cache-line blocks.
inline constexpr size_t kSpineMemoryAlignment = 64;

// The uniform allocation entry point.
//
//   memory_type 0 (Default) -> the general pool; cache-line aligned
//   memory_type 2 (MMZ)     -> the MMZ pool
//   size_bytes <= 0 or an unknown memory_type -> nullptr.
//
// Failure is reported by returning nullptr -- never by throwing and never by
// aborting -- because the generated unit calls these from inside noexcept ABI
// hooks, where a throw becomes std::terminate. Callers must treat nullptr as
// fatal for their own operation.
void * Alloc(int64_t size_bytes, int64_t memory_type = 0) noexcept;

// `buffer` may be null, in which case this does nothing.
void Free(void * buffer, int64_t memory_type = 0) noexcept;

// Numeric values are part of the C++ ABI shared with the EmitC-generated
// source: append only, never renumber. kInt8 carries the int8 activation
// transport (pd_op.permute_expand_single_axis); the conv families keep their
// own kernel ABI and do not appear here.
//
// 4..8 were appended for the graph-boundary descriptors of the EPC model format
// (spacemit_epc_runtime.h) and nothing else. The vocabulary here is NOT a
// statement of kernel capability: the whole-operator IR accepts only
// kFloat16 / kFloat32 / kInt8 (operator_call.cc), and each individual operator
// narrows that further. Appending a value widens the descriptor vocabulary, not
// what any kernel can execute.
enum class SpineDType : uint32_t {
    kUndefined  = 0,
    kFloat16    = 1,
    kFloat32    = 2,
    kInt8       = 3,
    kUInt8      = 4,
    kInt16      = 5,
    kInt32      = 6,
    kInt64      = 7,
    kFloat64    = 8,
    // Additional plugin vocabulary. Values do not imply backend support.
    kUInt16     = 9,
    kString     = 10,
    kBool       = 11,
    kUInt32     = 12,
    kUInt64     = 13,
    kComplex64  = 14,
    kComplex128 = 15,
    kBFloat16   = 16,
    kFloat8E5M2 = 17,
    kFloat8E4M3 = 18,
    kInt4       = 19,
    kUInt4      = 20,
};

using SpineDims                           = std::vector<int64_t>;
inline constexpr int64_t kSpineDynamicDim = std::numeric_limits<int64_t>::min();

inline int64_t ShapeSize(SpineDims::const_iterator start, SpineDims::const_iterator end) {
    return std::accumulate(start, end, int64_t{ 1 }, std::multiplies<int64_t>());
}

inline int64_t ShapeSize(const SpineDims & shape) {
    return ShapeSize(shape.begin(), shape.end());
}

// Whole bytes per element. Packed, variable-width and unknown types return zero;
// naming a dtype does not imply that a backend can execute it.
inline constexpr size_t SpineDTypeByteSize(SpineDType type) noexcept {
    switch (type) {
        case SpineDType::kInt8:
        case SpineDType::kUInt8:
        case SpineDType::kBool:
        case SpineDType::kFloat8E5M2:
        case SpineDType::kFloat8E4M3:
            return 1;
        case SpineDType::kFloat16:
        case SpineDType::kBFloat16:
        case SpineDType::kInt16:
        case SpineDType::kUInt16:
            return 2;
        case SpineDType::kFloat32:
        case SpineDType::kInt32:
        case SpineDType::kUInt32:
            return 4;
        case SpineDType::kFloat64:
        case SpineDType::kInt64:
        case SpineDType::kUInt64:
        case SpineDType::kComplex64:
            return 8;
        case SpineDType::kComplex128:
            return 16;
        default:
            return 0;
    }
}

// Strict sizing for tensor storage and pointer arithmetic.
inline int64_t SpineDTypeToBytes(SpineDType type) {
    const auto bytes = SpineDTypeByteSize(type);
    if (bytes == 0) {
        throw std::runtime_error("Unsupported data type");
    }
    return static_cast<int64_t>(bytes);
}

inline std::string SpineDTypeToString(SpineDType type) {
    switch (type) {
        case SpineDType::kUndefined:
            return "undef";
        case SpineDType::kFloat16:
            return "f16";
        case SpineDType::kFloat32:
            return "f32";
        case SpineDType::kFloat64:
            return "f64";
        case SpineDType::kInt8:
            return "s8";
        case SpineDType::kUInt8:
            return "u8";
        case SpineDType::kInt16:
            return "s16";
        case SpineDType::kUInt16:
            return "u16";
        case SpineDType::kInt32:
            return "s32";
        case SpineDType::kUInt32:
            return "u32";
        case SpineDType::kInt64:
            return "s64";
        case SpineDType::kUInt64:
            return "u64";
        case SpineDType::kString:
            return "string";
        case SpineDType::kBool:
            return "bool";
        case SpineDType::kComplex64:
            return "c64";
        case SpineDType::kComplex128:
            return "c128";
        case SpineDType::kBFloat16:
            return "bf16";
        case SpineDType::kFloat8E5M2:
            return "f8_e5m2";
        case SpineDType::kFloat8E4M3:
            return "f8_e4m3";
        case SpineDType::kInt4:
            return "s4";
        case SpineDType::kUInt4:
            return "u4";
        default:
            throw std::runtime_error("Unsupported data type");
    }
}

// Borrowed metadata lives until the synchronous operator call returns.
// base addresses logical index zero (the view offset is already applied).
// Strides are signed bytes, including negative and input broadcast strides.
// The caller guarantees reachable storage and representable pointer offsets;
// output element byte ranges neither overlap each other nor any input.
// A rank-zero scalar can use null shape/strides. reserved must be zero.
struct SpineMemref {
    void *          base;
    const int64_t * shape;
    const int64_t * strides;
    int64_t         rank;
    SpineDType      dtype;
    uint32_t        reserved = 0;
};

static_assert(std::is_standard_layout_v<SpineMemref>);
static_assert(std::is_trivially_copyable_v<SpineMemref>);
static_assert(sizeof(SpineDType) == sizeof(uint32_t));

}  // namespace spacemit::core
