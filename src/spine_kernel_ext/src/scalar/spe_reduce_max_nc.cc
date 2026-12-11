// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> &&
        (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_> || std::is_same_v<in_type, int8_t>) );
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    (void) n_start;
    (void) epilogue;
    assert(c > 0 && n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        auto maximum = *reinterpret_cast<const in_type *>(input + ni * in_stride[0]);
        for (int64_t ci = 1; ci < c; ++ci) {
            const auto value = *reinterpret_cast<const in_type *>(input + ni * in_stride[0] + ci * in_stride[1]);
            if constexpr (std::is_same_v<in_type, int8_t>) {
                maximum = std::max(maximum, value);
            } else {
                maximum = static_cast<in_type>(std::fmax(static_cast<float>(maximum), static_cast<float>(value)));
            }
        }
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) = maximum;
    }
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> &&
        (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_> || std::is_same_v<in_type, int8_t>) );
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    (void) n_start;
    (void) epilogue;
    assert(c > 0 && n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;

    for (int64_t ni = 0; ni < n; ++ni) {
        auto maximum = *reinterpret_cast<const in_type *>(input + ni * in_stride[1]);
        for (int64_t ci = 1; ci < c; ++ci) {
            const auto value = *reinterpret_cast<const in_type *>(input + ci * in_stride[0] + ni * in_stride[1]);
            if constexpr (std::is_same_v<in_type, int8_t>) {
                maximum = std::max(maximum, value);
            } else {
                maximum = static_cast<in_type>(std::fmax(static_cast<float>(maximum), static_cast<float>(value)));
            }
        }
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) = maximum;
    }
}

#define INSTANTIATE_EXT_REDUCE_MAX(type)                                                                             \
    template void spe_reduce_max_nc<type, type, EPILOGUE_TYPE_NONE>(void *, int64_t, const std::array<int64_t, 2> &, \
                                                                    void *, int64_t, const std::array<int64_t, 2> &, \
                                                                    int64_t, int64_t, int64_t, void *);              \
    template void spe_reduce_max_cn<type, type, EPILOGUE_TYPE_NONE>(void *, int64_t, const std::array<int64_t, 2> &, \
                                                                    void *, int64_t, const std::array<int64_t, 2> &, \
                                                                    int64_t, int64_t, int64_t, void *);

INSTANTIATE_EXT_REDUCE_MAX(float)
INSTANTIATE_EXT_REDUCE_MAX(_spe_fp16_)
INSTANTIATE_EXT_REDUCE_MAX(int8_t)

#undef INSTANTIATE_EXT_REDUCE_MAX

}  // namespace mlir::speir::spekernel_ext::scalar
