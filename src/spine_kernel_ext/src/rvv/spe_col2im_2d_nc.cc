// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "floating_tile.h"
#include "spe_col2im_2d_nc_impl.h"
#include "spe_convtranspose_instances.h"
#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {
// Match the accumulator's arithmetic and rounding at every contribution.
template <typename in_type, typename out_type> struct Col2imVector;

template <typename in_type> struct Col2imVector<in_type, float> {
    static size_t Vl(size_t n) { return __riscv_vsetvl_e32m2(n); }

    static auto Load(const float * p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }

    static auto Add(vfloat32m2_t v, const in_type * p, size_t vl) {
        return __riscv_vfadd_vv_f32m2(v, detail::LoadFloat(p, vl), vl);
    }

    static void Store(float * p, vfloat32m2_t v, size_t vl) { __riscv_vse32_v_f32m2(p, v, vl); }
};

template <> struct Col2imVector<_spe_fp16_, _spe_fp16_> {
    static size_t Vl(size_t n) { return __riscv_vsetvl_e16m1(n); }

    static auto Load(const _spe_fp16_ * p, size_t vl) { return __riscv_vle16_v_f16m1(p, vl); }

    static auto Add(vfloat16m1_t v, const _spe_fp16_ * p, size_t vl) {
        return __riscv_vfadd_vv_f16m1(v, __riscv_vle16_v_f16m1(p, vl), vl);
    }

    static void Store(_spe_fp16_ * p, vfloat16m1_t v, size_t vl) { __riscv_vse16_v_f16m1(p, v, vl); }
};

template <> struct Col2imVector<int32_t, int32_t> {
    static size_t Vl(size_t n) { return __riscv_vsetvl_e32m2(n); }

    static auto Load(const int32_t * p, size_t vl) { return __riscv_vle32_v_i32m2(p, vl); }

    static auto Add(vint32m2_t v, const int32_t * p, size_t vl) {
        return __riscv_vadd_vv_i32m2(v, __riscv_vle32_v_i32m2(p, vl), vl);
    }

    static void Store(int32_t * p, vint32m2_t v, size_t vl) { __riscv_vse32_v_i32m2(p, v, vl); }
};

template <typename in_type, typename out_type>
void Col2im(const in_type *        data_col,
            out_type *             data_acc,
            std::array<int64_t, 2> input_size,
            std::array<int64_t, 2> col_start,
            std::array<int64_t, 2> col_size,
            std::array<int64_t, 3> col_stride,
            int64_t                tap_start,
            int64_t                tap_count,
            std::array<int64_t, 2> output_start,
            std::array<int64_t, 2> output_size,
            std::array<int64_t, 2> acc_stride,
            int64_t                channels,
            int64_t                kh,
            int64_t                kw,
            int64_t                sh,
            int64_t                sw,
            int64_t                dh,
            int64_t                dw,
            int64_t                pad_t,
            int64_t                pad_l) {
    using Vec = Col2imVector<in_type, out_type>;
    if (channels <= 0 || tap_count <= 0 || output_size[0] <= 0 || output_size[1] <= 0 || col_size[0] <= 0 ||
        col_size[1] <= 0 || input_size[0] <= 0 || input_size[1] <= 0) {
        return;
    }
    // Horizontal unit-stride overlap keeps each accumulator channel vector live
    // across the ordered tap additions, instead of loading it once per tap.
    if (kh == 1 && sh == 1 && sw == 1 && dw == 1 && tap_count > 1) {
        const int64_t wb = std::max(int64_t{ 0 }, col_start[1]);
        const int64_t we = std::min(input_size[1], col_start[1] + col_size[1]);
        for (int64_t h = 0; h < output_size[0]; ++h) {
            const int64_t ih = output_start[0] + h + pad_t;
            if (ih < 0 || ih >= input_size[0] || ih < col_start[0] || ih >= col_start[0] + col_size[0]) {
                continue;
            }
            for (int64_t w = 0; w < output_size[1]; ++w) {
                const int64_t q  = output_start[1] + w + pad_l;
                const int64_t tb = std::max(tap_start, q - we + 1);
                const int64_t te = std::min(tap_start + tap_count, q - wb + 1);
                if (tb >= te) {
                    continue;
                }
                out_type * out = data_acc + h * acc_stride[0] + w * acc_stride[1];
                for (int64_t c = 0; c < channels;) {
                    const size_t vl = Vec::Vl(channels - c);
                    auto         v  = Vec::Load(out + c, vl);
                    for (int64_t t = tb; t < te; ++t) {
                        const auto * p = data_col + (ih - col_start[0]) * col_stride[0] +
                                         (q - t - col_start[1]) * col_stride[1] + (t - tap_start) * col_stride[2] + c;
                        v = Vec::Add(v, p, vl);
                    }
                    Vec::Store(out + c, v, vl);
                    c += vl;
                }
            }
        }
        return;
    }
    // The clipped-source traversal also handles K=S placements directly.
    ::mlir::speir::spekernel_ext::detail::Col2imContributions(
        input_size, col_start, col_size, col_stride, tap_start, tap_count, output_start, output_size, acc_stride,
        channels, kh, kw, sh, sw, dh, dw, pad_t, pad_l, [&](int64_t src, int64_t dst) {
            for (int64_t c = 0; c < channels;) {
                const size_t vl = Vec::Vl(channels - c);
                auto         v  = Vec::Load(data_acc + dst + c, vl);
                v               = Vec::Add(v, data_col + src + c, vl);
                Vec::Store(data_acc + dst + c, v, vl);
                c += vl;
            }
        });
}
}  // namespace

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type *        data_col,
                             out_type *             data_acc,
                             std::array<int64_t, 2> input_size,
                             std::array<int64_t, 2> col_start,
                             std::array<int64_t, 2> col_size,
                             std::array<int64_t, 3> col_stride,
                             int64_t                tap_start,
                             int64_t                tap_count,
                             std::array<int64_t, 2> output_start,
                             std::array<int64_t, 2> output_size,
                             std::array<int64_t, 2> acc_stride,
                             int64_t                channels,
                             int64_t                kh,
                             int64_t                kw,
                             int64_t                sh,
                             int64_t                sw,
                             int64_t                dh,
                             int64_t                dw,
                             int64_t                pad_t,
                             int64_t                pad_l) {
    Col2im(data_col, data_acc, input_size, col_start, col_size, col_stride, tap_start, tap_count, output_start,
           output_size, acc_stride, channels, kh, kw, sh, sw, dh, dw, pad_t, pad_l);
}

template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type *        data_col,
                      out_type *             data_acc,
                      std::array<int64_t, 2> input_size,
                      std::array<int64_t, 2> col_start,
                      std::array<int64_t, 2> col_size,
                      std::array<int64_t, 3> col_stride,
                      int64_t                tap_start,
                      int64_t                tap_count,
                      std::array<int64_t, 2> output_start,
                      std::array<int64_t, 2> output_size,
                      std::array<int64_t, 2> acc_stride,
                      int64_t                channels,
                      int64_t                pad_t,
                      int64_t                pad_l) {
    Col2im(data_col, data_acc, input_size, col_start, col_size, col_stride, tap_start, tap_count, output_start,
           output_size, acc_stride, channels, kh, kw, sh, sw, 1, 1, pad_t, pad_l);
}
SPE_COL2IM_INSTANTIATE(float, float)
SPE_COL2IM_INSTANTIATE(_spe_fp16_, float)
SPE_COL2IM_INSTANTIATE(_spe_fp16_, _spe_fp16_)
SPE_COL2IM_INSTANTIATE(int32_t, int32_t)
}  // namespace mlir::speir::spekernel_ext::rvv
