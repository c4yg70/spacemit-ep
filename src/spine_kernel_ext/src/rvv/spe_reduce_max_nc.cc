// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <riscv_vector.h>

#include <cassert>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {
template <typename T> struct MaxOps;

template <> struct MaxOps<int8_t> {
    using Vector = vint8m4_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8m4(count); }

    static Vector Load(const int8_t * p, size_t vl) { return __riscv_vle8_v_i8m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vmax_vv_i8m4(a, b, vl); }

    static Vector MaxTu(Vector a, Vector b, size_t vl) { return __riscv_vmax_vv_i8m4_tu(a, a, b, vl); }

    static int8_t HorizMax(Vector v, int8_t seed, size_t vl) {
        return __riscv_vmv_x_s_i8m1_i8(__riscv_vredmax_vs_i8m4_i8m1(v, __riscv_vmv_s_x_i8m1(seed, 1), vl));
    }

    static void Store(int8_t * p, Vector v, size_t vl) { __riscv_vse8_v_i8m4(p, v, vl); }
};

template <> struct MaxOps<float> {
    using Vector = vfloat32m4_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m4(count); }

    static Vector Load(const float * p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f32m4(a, b, vl); }

    static Vector MaxTu(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f32m4_tu(a, a, b, vl); }

    static float HorizMax(Vector v, float seed, size_t vl) {
        return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(v, __riscv_vfmv_s_f_f32m1(seed, 1), vl));
    }

    static void Store(float * p, Vector v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }
};

template <> struct MaxOps<_spe_fp16_> {
    using Vector = vfloat16m4_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m4(count); }

    static Vector Load(const _spe_fp16_ * p, size_t vl) { return __riscv_vle16_v_f16m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f16m4(a, b, vl); }

    static Vector MaxTu(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f16m4_tu(a, a, b, vl); }

    static _spe_fp16_ HorizMax(Vector v, _spe_fp16_ seed, size_t vl) {
        return __riscv_vfmv_f_s_f16m1_f16(__riscv_vfredmax_vs_f16m4_f16m1(v, __riscv_vfmv_s_f_f16m1(seed, 1), vl));
    }

    static void Store(_spe_fp16_ * p, Vector v, size_t vl) { __riscv_vse16_v_f16m4(p, v, vl); }
};
}  // namespace

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(std::is_same_v<in_type, out_type>);
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    (void) n_start;
    (void) epilogue;
    using Ops           = MaxOps<in_type>;
    const auto * input  = static_cast<const int8_t *>(in) + in_offset;
    auto *       output = static_cast<int8_t *>(out) + out_offset;
    for (int64_t ni = 0; ni < n; ++ni) {
        const auto * row     = reinterpret_cast<const in_type *>(input + ni * in_stride[0]);
        const size_t vl_init = Ops::SetVl(c);
        auto         acc     = Ops::Load(row, vl_init);
        int64_t      ci      = static_cast<int64_t>(vl_init);
        while (ci < c) {
            const size_t vl = Ops::SetVl(c - ci);
            acc             = Ops::MaxTu(acc, Ops::Load(row + ci, vl), vl);
            ci += static_cast<int64_t>(vl);
        }
        *reinterpret_cast<out_type *>(output + ni * out_stride[0]) = Ops::HorizMax(acc, row[0], vl_init);
    }
}

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,
                       int64_t n,
                       int64_t n_start,
                       void *  epilogue) {
    static_assert(std::is_same_v<in_type, out_type>);
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    (void) n_start;
    (void) epilogue;
    using Ops           = MaxOps<in_type>;
    const auto * input  = static_cast<const int8_t *>(in) + in_offset;
    auto *       output = static_cast<int8_t *>(out) + out_offset;
    for (int64_t ni = 0; ni < n;) {
        const size_t vl  = Ops::SetVl(n - ni);
        const auto * row = input + ni * sizeof(in_type);
        // Seed with data (not finite lowest), preserving -infinity and all-NaN
        // windows. Two chains hide the reduction dependency across strided rows.
        auto         a   = Ops::Load(reinterpret_cast<const in_type *>(row), vl);
        auto         b   = a;
        int64_t      ci  = 1;
        for (; ci + 1 < c; ci += 2) {
            a = Ops::Max(a, Ops::Load(reinterpret_cast<const in_type *>(row + ci * in_stride[0]), vl), vl);
            b = Ops::Max(b, Ops::Load(reinterpret_cast<const in_type *>(row + (ci + 1) * in_stride[0]), vl), vl);
        }
        a = Ops::Max(a, b, vl);
        if (ci < c) {
            a = Ops::Max(a, Ops::Load(reinterpret_cast<const in_type *>(row + ci * in_stride[0]), vl), vl);
        }
        Ops::Store(reinterpret_cast<out_type *>(output + ni * sizeof(out_type)), a, vl);
        ni += static_cast<int64_t>(vl);
    }
}

#define INSTANTIATE(T)                                                                                                 \
    template void spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>(void *, int64_t, const std::array<int64_t, 2> &, void *, \
                                                              int64_t, const std::array<int64_t, 2> &, int64_t,        \
                                                              int64_t, int64_t, void *);                               \
    template void spe_reduce_max_cn<T, T, EPILOGUE_TYPE_NONE>(void *, int64_t, const std::array<int64_t, 2> &, void *, \
                                                              int64_t, const std::array<int64_t, 2> &, int64_t,        \
                                                              int64_t, int64_t, void *)
INSTANTIATE(int8_t);
INSTANTIATE(float);
INSTANTIATE(_spe_fp16_);
#undef INSTANTIATE
}  // namespace mlir::speir::spekernel_ext::rvv
