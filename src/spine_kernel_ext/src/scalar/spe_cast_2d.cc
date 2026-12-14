// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cstring>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

namespace {

template <typename I, typename O>
inline std::conditional_t<std::is_same_v<O, bool>, uint8_t, O> CastValue(
    std::conditional_t<std::is_same_v<I, bool>, uint8_t, I> raw) {
    using OutStorage = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    if constexpr (std::is_same_v<I, bool>) {
        const bool v = raw != 0;
        if constexpr (std::is_same_v<O, bool>) {
            return static_cast<OutStorage>(v ? 1 : 0);
        } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
            return static_cast<_spe_fp16_>(v ? 1.0f : 0.0f);
        } else {
            return static_cast<O>(v);
        }
    } else if constexpr (std::is_same_v<O, bool>) {
        if constexpr (std::is_same_v<I, _spe_fp16_>) {
            return static_cast<OutStorage>(static_cast<float>(raw) != 0.0f ? 1 : 0);
        } else {
            return static_cast<OutStorage>(raw != static_cast<I>(0) ? 1 : 0);
        }
    } else if constexpr (std::is_same_v<I, _spe_fp16_>) {
        if constexpr (std::is_same_v<O, _spe_fp16_>) {
            return raw;
        } else {
            return static_cast<O>(static_cast<float>(raw));
        }
    } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
        return static_cast<_spe_fp16_>(static_cast<float>(raw));
    } else {
        return static_cast<O>(raw);
    }
}

}  // namespace

template <typename in_type, typename out_type>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    // The BOOL tensor ABI stores each logical value in one byte.
    using InStorage  = std::conditional_t<std::is_same_v<in_type, bool>, uint8_t, in_type>;
    using OutStorage = std::conditional_t<std::is_same_v<out_type, bool>, uint8_t, out_type>;
    for (int64_t row = 0; row < x0; ++row) {
        const auto * in_ptr  = pointwise_detail::Row<InStorage>(in, in_offset, in_stride, row);
        auto *       out_ptr = pointwise_detail::Row<OutStorage>(out, out_offset, out_stride, row);
        if constexpr (std::is_same_v<in_type, out_type> && !std::is_same_v<in_type, bool>) {
            std::memcpy(out_ptr, in_ptr, static_cast<size_t>(x1) * sizeof(OutStorage));
        } else {
            for (int64_t i = 0; i < x1; ++i) {
                out_ptr[i] = CastValue<in_type, out_type>(in_ptr[i]);
            }
        }
    }
}

#define INSTANTIATE_CAST_PAIR(I, O) \
    template void spe_cast_2d<I, O>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t);

#define INSTANTIATE_CAST_FROM(I)         \
    INSTANTIATE_CAST_PAIR(I, bool)       \
    INSTANTIATE_CAST_PAIR(I, int8_t)     \
    INSTANTIATE_CAST_PAIR(I, uint8_t)    \
    INSTANTIATE_CAST_PAIR(I, int16_t)    \
    INSTANTIATE_CAST_PAIR(I, uint16_t)   \
    INSTANTIATE_CAST_PAIR(I, int32_t)    \
    INSTANTIATE_CAST_PAIR(I, uint32_t)   \
    INSTANTIATE_CAST_PAIR(I, int64_t)    \
    INSTANTIATE_CAST_PAIR(I, uint64_t)   \
    INSTANTIATE_CAST_PAIR(I, _spe_fp16_) \
    INSTANTIATE_CAST_PAIR(I, float)      \
    INSTANTIATE_CAST_PAIR(I, double)

INSTANTIATE_CAST_FROM(bool)
INSTANTIATE_CAST_FROM(int8_t)
INSTANTIATE_CAST_FROM(uint8_t)
INSTANTIATE_CAST_FROM(int16_t)
INSTANTIATE_CAST_FROM(uint16_t)
INSTANTIATE_CAST_FROM(int32_t)
INSTANTIATE_CAST_FROM(uint32_t)
INSTANTIATE_CAST_FROM(int64_t)
INSTANTIATE_CAST_FROM(uint64_t)
INSTANTIATE_CAST_FROM(_spe_fp16_)
INSTANTIATE_CAST_FROM(float)
INSTANTIATE_CAST_FROM(double)

#undef INSTANTIATE_CAST_FROM
#undef INSTANTIATE_CAST_PAIR

}  // namespace mlir::speir::spekernel_ext::scalar
