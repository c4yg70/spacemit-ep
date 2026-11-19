// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <dlpack/dlpack.h>

// Borrowed tensor metadata shared by plugins and EPC. The producer owns name,
// shape, and strides. Treat those arrays as read-only and copy mem before
// setting data for a call. A metadata-only descriptor has null data.
typedef struct SpineTensorDesc {
    const char * name;
    size_t       bytes;      // Logical element count times dtype width.
    size_t       alignment;  // Minimum buffer alignment in bytes.
    DLTensor     mem;
#ifdef __cplusplus
    const void * Data() const noexcept { return mem.data; }

    void * Data() noexcept { return mem.data; }

    const int64_t * Shape() const noexcept { return mem.shape; }

    int32_t Rank() const noexcept { return mem.ndim; }

    DLDataType DataType() const noexcept { return mem.dtype; }

    size_t ElementCount() const;

    size_t ByteSize() const noexcept { return bytes; }
#endif
} SpineTensorDesc;

#ifdef __cplusplus
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// DLPack declares DLDataType in the global namespace.
inline constexpr bool operator==(DLDataType lhs, DLDataType rhs) noexcept {
    return lhs.code == rhs.code && lhs.bits == rhs.bits && lhs.lanes == rhs.lanes;
}

inline constexpr bool operator!=(DLDataType lhs, DLDataType rhs) noexcept {
    return !(lhs == rhs);
}

namespace spacemit::core {

using ::SpineTensorDesc;
static_assert(std::is_standard_layout_v<SpineTensorDesc>);
static_assert(std::is_trivially_copyable_v<SpineTensorDesc>);

namespace dtype {
inline constexpr DLDataType kUndefined{};
inline constexpr DLDataType kFloat16{ kDLFloat, 16, 1 };
inline constexpr DLDataType kFloat32{ kDLFloat, 32, 1 };
inline constexpr DLDataType kFloat64{ kDLFloat, 64, 1 };
inline constexpr DLDataType kBFloat16{ kDLBfloat, 16, 1 };
inline constexpr DLDataType kInt8{ kDLInt, 8, 1 };
inline constexpr DLDataType kInt16{ kDLInt, 16, 1 };
inline constexpr DLDataType kInt32{ kDLInt, 32, 1 };
inline constexpr DLDataType kInt64{ kDLInt, 64, 1 };
inline constexpr DLDataType kUInt8{ kDLUInt, 8, 1 };
inline constexpr DLDataType kUInt16{ kDLUInt, 16, 1 };
inline constexpr DLDataType kUInt32{ kDLUInt, 32, 1 };
inline constexpr DLDataType kUInt64{ kDLUInt, 64, 1 };
inline constexpr DLDataType kBool{ kDLBool, 8, 1 };
inline constexpr DLDataType kComplex64{ kDLComplex, 64, 1 };
inline constexpr DLDataType kComplex128{ kDLComplex, 128, 1 };
inline constexpr DLDataType kFloat8E5M2{ kDLFloat8_e5m2, 8, 1 };
inline constexpr DLDataType kFloat8E4M3{ kDLFloat8_e4m3, 8, 1 };
}  // namespace dtype

inline constexpr uint32_t DTypeKey(DLDataType type) noexcept {
    return uint32_t(type.code) | (uint32_t(type.bits) << 8) | (uint32_t(type.lanes) << 16);
}

inline constexpr DLDataType DTypeFromKey(uint32_t key) noexcept {
    return { static_cast<uint8_t>(key), static_cast<uint8_t>(key >> 8), static_cast<uint16_t>(key >> 16) };
}

// Only the listed scalar, byte-addressable triplets have a supported width.
inline constexpr size_t DTypeByteSize(DLDataType type) noexcept {
    switch (DTypeKey(type)) {
        case DTypeKey(dtype::kInt8):
        case DTypeKey(dtype::kUInt8):
        case DTypeKey(dtype::kBool):
        case DTypeKey(dtype::kFloat8E5M2):
        case DTypeKey(dtype::kFloat8E4M3):
        case DTypeKey(dtype::kFloat16):
        case DTypeKey(dtype::kBFloat16):
        case DTypeKey(dtype::kInt16):
        case DTypeKey(dtype::kUInt16):
        case DTypeKey(dtype::kFloat32):
        case DTypeKey(dtype::kInt32):
        case DTypeKey(dtype::kUInt32):
        case DTypeKey(dtype::kFloat64):
        case DTypeKey(dtype::kInt64):
        case DTypeKey(dtype::kUInt64):
        case DTypeKey(dtype::kComplex64):
        case DTypeKey(dtype::kComplex128):
            return type.bits / 8;
        default:
            return 0;
    }
}

inline std::string DTypeName(DLDataType type) {
    switch (DTypeKey(type)) {
        case DTypeKey(dtype::kUndefined):
            return "undef";
        case DTypeKey(dtype::kFloat16):
            return "f16";
        case DTypeKey(dtype::kFloat32):
            return "f32";
        case DTypeKey(dtype::kFloat64):
            return "f64";
        case DTypeKey(dtype::kInt8):
            return "s8";
        case DTypeKey(dtype::kUInt8):
            return "u8";
        case DTypeKey(dtype::kInt16):
            return "s16";
        case DTypeKey(dtype::kUInt16):
            return "u16";
        case DTypeKey(dtype::kInt32):
            return "s32";
        case DTypeKey(dtype::kUInt32):
            return "u32";
        case DTypeKey(dtype::kInt64):
            return "s64";
        case DTypeKey(dtype::kUInt64):
            return "u64";
        case DTypeKey(dtype::kBool):
            return "bool";
        case DTypeKey(dtype::kComplex64):
            return "c64";
        case DTypeKey(dtype::kComplex128):
            return "c128";
        case DTypeKey(dtype::kBFloat16):
            return "bf16";
        case DTypeKey(dtype::kFloat8E5M2):
            return "f8_e5m2";
        case DTypeKey(dtype::kFloat8E4M3):
            return "f8_e4m3";
        default:
            return "(" + std::to_string(type.code) + "," + std::to_string(type.bits) + "," +
                   std::to_string(type.lanes) + ")";
    }
}

inline int64_t DTypeBytes(DLDataType type) {
    const auto bytes = DTypeByteSize(type);
    if (bytes == 0) {
        throw std::invalid_argument("Unsupported data type " + DTypeName(type));
    }
    return static_cast<int64_t>(bytes);
}

using SpineDims                           = std::vector<int64_t>;
inline constexpr int64_t kSpineDynamicDim = std::numeric_limits<int64_t>::min();

// Unchecked product for shape arithmetic. Use TensorElementCount for storage.
inline int64_t ShapeSize(SpineDims::const_iterator start, SpineDims::const_iterator end) {
    return std::accumulate(start, end, int64_t{ 1 }, std::multiplies<int64_t>());
}

inline int64_t ShapeSize(const SpineDims & shape) {
    return ShapeSize(shape.begin(), shape.end());
}

// Counts concrete elements. Rank zero is a scalar and a zero extent makes the
// tensor empty. All extents must be resolved, including those of an empty tensor.
inline size_t TensorElementCount(size_t rank, const int64_t * shape) {
    if (rank && !shape) {
        throw std::invalid_argument("Missing tensor shape");
    }
    bool empty = false;
    for (size_t axis = 0; axis < rank; ++axis) {
        if (shape[axis] < 0) {
            throw std::invalid_argument("Negative tensor extent");
        }
        empty |= shape[axis] == 0;
    }
    if (empty) {
        return 0;
    }
    size_t count = 1;
    for (size_t axis = 0; axis < rank; ++axis) {
        const auto extent = static_cast<uint64_t>(shape[axis]);
        if (extent > SIZE_MAX / count) {
            throw std::overflow_error("Tensor element count overflows");
        }
        count *= static_cast<size_t>(extent);
    }
    return count;
}

inline bool IsHostTensor(const DLTensor & tensor) noexcept {
    return tensor.device.device_type == kDLCPU && tensor.device.device_id == 0 && tensor.byte_offset == 0;
}

// Builds a CPU view whose data points to logical element zero when bound.
// Shape and element strides are borrowed read-only. Null strides denote compact
// row-major storage. A scalar has no shape or stride array.
inline DLTensor MakeTensor(void *          data,
                           DLDataType      dtype,
                           size_t          rank,
                           const int64_t * shape,
                           const int64_t * strides = nullptr) {
    if (rank > INT32_MAX || (rank && !shape)) {
        throw std::invalid_argument("Invalid tensor rank or missing shape");
    }
    return {
        data,
        { kDLCPU, 0 },
        static_cast<int32_t>(rank),
        dtype,
        rank ? const_cast<int64_t *>(shape) : nullptr,
        rank ? const_cast<int64_t *>(strides) : nullptr,
        0
    };
}

// Both conversions take a positive width in bytes, obtained from the dtype.
inline int64_t StrideInElements(int64_t bytes, int64_t width) {
    if (bytes % width != 0) {
        throw std::invalid_argument("Tensor byte stride is not a whole number of elements");
    }
    return bytes / width;
}

inline int64_t StrideInBytes(int64_t elements, int64_t width) {
    if (elements < INT64_MIN / width || elements > INT64_MAX / width) {
        throw std::overflow_error("Tensor stride overflows bytes");
    }
    return elements * width;
}

// These values cross the generated runtime ABI in its memory_type field.
enum class SpineMemoryType : int64_t {
    Default = 0,
    MMZ     = 2,
};

inline constexpr size_t kSpineMemoryAlignment = 64;

// Allocates from the selected pool with at least kSpineMemoryAlignment.
// Returns nullptr on failure, including nonpositive size and unknown memory_type.
void * Alloc(int64_t size_bytes, int64_t memory_type = 0) noexcept;

// Releases a buffer using the same memory type as Alloc. Accepts nullptr.
void Free(void * buffer, int64_t memory_type = 0) noexcept;

}  // namespace spacemit::core

inline size_t SpineTensorDesc::ElementCount() const {
    if (mem.dtype == spacemit::core::dtype::kUndefined) {
        return 0;
    }
    if (mem.ndim < 0) {
        throw std::invalid_argument("Invalid tensor rank");
    }
    return spacemit::core::TensorElementCount(static_cast<size_t>(mem.ndim), mem.shape);
}
#endif  // __cplusplus
