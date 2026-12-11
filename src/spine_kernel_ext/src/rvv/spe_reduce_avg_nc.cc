// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Trailing-axis (`_nc`, [N, C] -> [N, 1]) and non-trailing-axis (`_cn`,
// [C, N] -> [1, N]) average reductions. Both widen fp16 to fp32 for
// accumulation and divide/clip in fp32 before narrowing once at store.

#include <riscv_vector.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

inline float ClipScalar(float value, const mlir::speir::spekernel::spe_epilogue_params_t<float> * params) {
    if (params != nullptr && !std::isnan(value)) {
        value = std::max(value, params->parameters.MinMaxClip.f_min_value);
        value = std::min(value, params->parameters.MinMaxClip.f_max_value);
    }
    return value;
}

inline vfloat32m4_t ClipVec(vfloat32m4_t                                                 value,
                            const mlir::speir::spekernel::spe_epilogue_params_t<float> * params,
                            size_t                                                       vl) {
    if (params == nullptr) {
        return value;
    }
    const vfloat32m4_t original = value;
    const vbool8_t     nan      = __riscv_vmfne_vv_f32m4_b8(value, value, vl);
    value                       = __riscv_vfmax_vf_f32m4(value, params->parameters.MinMaxClip.f_min_value, vl);
    value                       = __riscv_vfmin_vf_f32m4(value, params->parameters.MinMaxClip.f_max_value, vl);
    return __riscv_vmerge_vvm_f32m4(value, original, nan, vl);
}

template <typename T> inline size_t SetVlF32Acc(int64_t count) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vsetvl_e32m4(count);
    } else {
        return __riscv_vsetvl_e16m2(count);
    }
}

template <typename T> inline vfloat32m4_t LoadAsF32(const T * ptr, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vle32_v_f32m4(ptr, vl);
    } else {
        return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(ptr, vl), vl);
    }
}

template <typename T> inline vfloat32m4_t Accumulate(vfloat32m4_t acc, const T * ptr, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vfadd_vv_f32m4(acc, __riscv_vle32_v_f32m4(ptr, vl), vl);
    } else {
        return __riscv_vfwadd_wv_f32m4(acc, __riscv_vle16_v_f16m2(ptr, vl), vl);
    }
}

template <typename T> inline vfloat32m4_t AccumulateTu(vfloat32m4_t acc, const T * ptr, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vfadd_vv_f32m4_tu(acc, acc, __riscv_vle32_v_f32m4(ptr, vl), vl);
    } else {
        return __riscv_vfwadd_wv_f32m4_tu(acc, acc, __riscv_vle16_v_f16m2(ptr, vl), vl);
    }
}

template <typename T> inline void StoreFromF32(T * ptr, vfloat32m4_t value, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        __riscv_vse32_v_f32m4(ptr, value, vl);
    } else {
        __riscv_vse16_v_f16m2(ptr, __riscv_vfncvt_f_f_w_f16m2(value, vl), vl);
    }
}

}  // namespace

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::rvv::spe_reduce_avg_nc supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::rvv::spe_reduce_avg_nc supports MINMAXCLIP only");
    (void) n_start;
    assert(c > 0);
    assert(n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input      = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output     = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params     = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float  divisor    = static_cast<float>(c);
    const vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    for (int64_t ni = 0; ni < n; ++ni) {
        const auto * row     = reinterpret_cast<const in_type *>(input + ni * in_stride[0]);
        const size_t vl_init = SetVlF32Acc<in_type>(c);
        vfloat32m4_t acc     = LoadAsF32(row, vl_init);
        int64_t      ci      = static_cast<int64_t>(vl_init);
        while (ci < c) {
            const size_t vl = SetVlF32Acc<in_type>(c - ci);
            acc             = AccumulateTu(acc, row + ci, vl);
            ci += static_cast<int64_t>(vl);
        }
        const float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(acc, zero, vl_init));
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) =
            static_cast<out_type>(ClipScalar(sum / divisor, params));
    }
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> && (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>),
        "spekernel_ext::rvv::spe_reduce_avg_cn supports f32 and f16 only");
    static_assert(epilogue_type == EPILOGUE_TYPE_MINMAXCLIP,
                  "spekernel_ext::rvv::spe_reduce_avg_cn supports MINMAXCLIP only");
    (void) n_start;
    assert(c > 0);
    assert(n > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));

    const auto * input      = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output     = reinterpret_cast<int8_t *>(out) + out_offset;
    const auto * params     = reinterpret_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    const float  reciprocal = 1.0f / static_cast<float>(c);

    for (int64_t ni = 0; ni < n;) {
        const size_t vl   = SetVlF32Acc<in_type>(n - ni);
        const auto * base = input + ni * in_stride[1];
        vfloat32m4_t sum0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t sum1 = sum0;
        int64_t      ci   = 0;
        for (; ci + 1 < c; ci += 2) {
            sum0 = Accumulate(sum0, reinterpret_cast<const in_type *>(base + ci * in_stride[0]), vl);
            sum1 = Accumulate(sum1, reinterpret_cast<const in_type *>(base + (ci + 1) * in_stride[0]), vl);
        }
        sum0 = __riscv_vfadd_vv_f32m4(sum0, sum1, vl);
        if (ci < c) {
            sum0 = Accumulate(sum0, reinterpret_cast<const in_type *>(base + ci * in_stride[0]), vl);
        }
        const vfloat32m4_t average = ClipVec(__riscv_vfmul_vf_f32m4(sum0, reciprocal, vl), params, vl);
        StoreFromF32(reinterpret_cast<out_type *>(output + ni * out_stride[0]), average, vl);
        ni += static_cast<int64_t>(vl);
    }
}

}  // namespace mlir::speir::spekernel_ext::rvv

#define INSTANTIATE_EXT_REDUCE_AVG(type)                                                                           \
    template void mlir::speir::spekernel_ext::rvv::spe_reduce_avg_nc<type, type, EPILOGUE_TYPE_MINMAXCLIP>(        \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);                                                                                 \
    template void mlir::speir::spekernel_ext::rvv::spe_reduce_avg_cn<type, type, EPILOGUE_TYPE_MINMAXCLIP>(        \
        void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &, int64_t, \
        int64_t, int64_t, void *);

INSTANTIATE_EXT_REDUCE_AVG(float)
INSTANTIATE_EXT_REDUCE_AVG(_spe_fp16_)

#undef INSTANTIATE_EXT_REDUCE_AVG
