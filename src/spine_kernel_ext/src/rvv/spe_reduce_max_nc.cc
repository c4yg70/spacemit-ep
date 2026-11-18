// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"
#include <cassert>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {
template <typename T> struct MaxOps;

template <> struct MaxOps<int8_t> {
    using Vector = vint8m4_t;

    static size_t SetVl(int64_t c) { return __riscv_vsetvl_e8m4(c); }

    static Vector Load(const int8_t * p, size_t vl) { return __riscv_vle8_v_i8m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vmax_vv_i8m4(a, b, vl); }

    static void Store(int8_t * p, Vector v, size_t vl) { __riscv_vse8_v_i8m4(p, v, vl); }
};

template <> struct MaxOps<float> {
    using Vector = vfloat32m4_t;

    static size_t SetVl(int64_t c) { return __riscv_vsetvl_e32m4(c); }

    static Vector Load(const float * p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f32m4(a, b, vl); }

    static void Store(float * p, Vector v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }
};

template <> struct MaxOps<_spe_fp16_> {
    using Vector = vfloat16m4_t;

    static size_t SetVl(int64_t c) { return __riscv_vsetvl_e16m4(c); }

    static Vector Load(const _spe_fp16_ * p, size_t vl) { return __riscv_vle16_v_f16m4(p, vl); }

    static Vector Max(Vector a, Vector b, size_t vl) { return __riscv_vfmax_vv_f16m4(a, b, vl); }

    static void Store(_spe_fp16_ * p, Vector v, size_t vl) { __riscv_vse16_v_f16m4(p, v, vl); }
};
}  // namespace

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t n,
                       int64_t c,
                       int64_t c_start,
                       void *  epilogue) {
    static_assert(std::is_same_v<in_type, out_type>);
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    assert(n > 0 && c > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    (void) c_start;
    (void) epilogue;
    using Ops           = MaxOps<in_type>;
    const auto * input  = static_cast<const int8_t *>(in) + in_offset;
    auto *       output = static_cast<int8_t *>(out) + out_offset;
    for (int64_t channel = 0; channel < c;) {
        const size_t vl  = Ops::SetVl(c - channel);
        const auto * row = input + channel * sizeof(in_type);
        // Seed with data (not finite lowest), preserving -infinity and all-NaN
        // windows. Two chains hide the reduction dependency across spatial rows.
        auto         a   = Ops::Load(reinterpret_cast<const in_type *>(row), vl);
        auto         b   = a;
        int64_t      i   = 1;
        for (; i + 1 < n; i += 2) {
            a = Ops::Max(a, Ops::Load(reinterpret_cast<const in_type *>(row + i * in_stride[0]), vl), vl);
            b = Ops::Max(b, Ops::Load(reinterpret_cast<const in_type *>(row + (i + 1) * in_stride[0]), vl), vl);
        }
        a = Ops::Max(a, b, vl);
        if (i < n) {
            a = Ops::Max(a, Ops::Load(reinterpret_cast<const in_type *>(row + i * in_stride[0]), vl), vl);
        }
        Ops::Store(reinterpret_cast<out_type *>(output + channel * sizeof(out_type)), a, vl);
        channel += vl;
    }
}

#define INSTANTIATE(T)                                                                                                 \
    template void spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>(void *, int64_t, const std::array<int64_t, 2> &, void *, \
                                                              int64_t, const std::array<int64_t, 2> &, int64_t,        \
                                                              int64_t, int64_t, void *)
INSTANTIATE(int8_t);
INSTANTIATE(float);
INSTANTIATE(_spe_fp16_);
#undef INSTANTIATE
}  // namespace mlir::speir::spekernel_ext::rvv
