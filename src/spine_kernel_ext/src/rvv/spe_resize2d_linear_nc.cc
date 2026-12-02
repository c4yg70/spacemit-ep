// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT.
//
// RVV spe_resize2d_linear_nc. Per output row the two input tap rows are
// fixed, so the W loop walks channel chunks OUTER and output pixels inner
// with a tap-run cache: consecutive output pixels that share the same
// (l0, l1) column-tap pair (every upsample does — runs of length s) reuse
// the four loaded vectors instead of reloading them per pixel (~9 cycles
// per 256B load dominated the up2 benchmark). The blend is the fused
// 4-tap weighted sum (4 vfmacc), accumulated in f32; _spe_fp16_ widens
// e16m2 loads to f32m4 and narrows on store (the spe_pool2d_avg_nc fp16
// shape). int8 linear stays on the scalar artifact — the i8->f32
// conversion chain costs more than the blend.

#include <riscv_vector.h>

#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

// One output row of the f32 linear resize: channel chunks outer, W inner,
// tap-run cached. `row0`/`row1` are the two input tap rows (already local
// to the input view), `fh` the vertical blend weight of this output row.
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeLinearRowF32(const float * row0,
                               const float * row1,
                               float *       out_row,
                               int64_t       cin,
                               int64_t       i_full_w,
                               int64_t       o_full_w,
                               int64_t       i_view_w,
                               int64_t       i_origin_w,
                               int64_t       o_start_w,
                               int64_t       o_size_w,
                               int64_t       i_stride_w,
                               int64_t       o_stride_w,
                               float         fh) {
    for (int64_t c = 0; c < cin;) {
        const size_t vl    = __riscv_vsetvl_e32m2(cin - c);
        int64_t      num_w = 0, den_w = 0;
        ResizeSrcCoord<coordinate_mode>(o_start_w, i_full_w, o_full_w, &num_w, &den_w);
        ResizeCoordStepper w = ResizeCoordStepper::Init(num_w, den_w, ResizeCoordStep<coordinate_mode>(i_full_w));
        int64_t            cached_l0 = -1, cached_l1 = -1;
        vfloat32m2_t       va, vb, vd, ve;
        for (int64_t owi = 0; owi < o_size_w; ++owi, w.Step()) {
            const int64_t l0 = ResizeClampView(w.quot, i_origin_w, i_view_w);
            const int64_t l1 = ResizeClampView(w.quot + 1, i_origin_w, i_view_w);
            const float   fw = static_cast<float>(w.rem) / static_cast<float>(w.den);
            if (l0 != cached_l0 || l1 != cached_l1) {
                va        = __riscv_vle32_v_f32m2(row0 + l0 * i_stride_w + c, vl);
                vb        = __riscv_vle32_v_f32m2(row0 + l1 * i_stride_w + c, vl);
                vd        = __riscv_vle32_v_f32m2(row1 + l0 * i_stride_w + c, vl);
                ve        = __riscv_vle32_v_f32m2(row1 + l1 * i_stride_w + c, vl);
                cached_l0 = l0;
                cached_l1 = l1;
            }
            const float w00 = (1.0f - fh) * (1.0f - fw);
            const float w01 = (1.0f - fh) * fw;
            const float w10 = fh * (1.0f - fw);
            const float w11 = fh * fw;
            auto        acc = __riscv_vfmul_vf_f32m2(va, w00, vl);
            acc             = __riscv_vfmacc_vf_f32m2(acc, w01, vb, vl);
            acc             = __riscv_vfmacc_vf_f32m2(acc, w10, vd, vl);
            acc             = __riscv_vfmacc_vf_f32m2(acc, w11, ve, vl);
            __riscv_vse32_v_f32m2(out_row + owi * o_stride_w + c, acc, vl);
        }
        c += static_cast<int64_t>(vl);
    }
}

// Same row processor for _spe_fp16_: e16m2 loads widened to f32m4 for the
// blend, narrowed on store.
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeLinearRowF16(const _spe_fp16_ * row0,
                               const _spe_fp16_ * row1,
                               _spe_fp16_ *       out_row,
                               int64_t            cin,
                               int64_t            i_full_w,
                               int64_t            o_full_w,
                               int64_t            i_view_w,
                               int64_t            i_origin_w,
                               int64_t            o_start_w,
                               int64_t            o_size_w,
                               int64_t            i_stride_w,
                               int64_t            o_stride_w,
                               float              fh) {
    for (int64_t c = 0; c < cin;) {
        const size_t vl    = __riscv_vsetvl_e16m2(cin - c);
        int64_t      num_w = 0, den_w = 0;
        ResizeSrcCoord<coordinate_mode>(o_start_w, i_full_w, o_full_w, &num_w, &den_w);
        ResizeCoordStepper w = ResizeCoordStepper::Init(num_w, den_w, ResizeCoordStep<coordinate_mode>(i_full_w));
        int64_t            cached_l0 = -1, cached_l1 = -1;
        vfloat32m4_t       va, vb, vd, ve;
        for (int64_t owi = 0; owi < o_size_w; ++owi, w.Step()) {
            const int64_t l0 = ResizeClampView(w.quot, i_origin_w, i_view_w);
            const int64_t l1 = ResizeClampView(w.quot + 1, i_origin_w, i_view_w);
            const float   fw = static_cast<float>(w.rem) / static_cast<float>(w.den);
            if (l0 != cached_l0 || l1 != cached_l1) {
                va        = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row0 + l0 * i_stride_w + c, vl), vl);
                vb        = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row0 + l1 * i_stride_w + c, vl), vl);
                vd        = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row1 + l0 * i_stride_w + c, vl), vl);
                ve        = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(row1 + l1 * i_stride_w + c, vl), vl);
                cached_l0 = l0;
                cached_l1 = l1;
            }
            const float w00 = (1.0f - fh) * (1.0f - fw);
            const float w01 = (1.0f - fh) * fw;
            const float w10 = fh * (1.0f - fw);
            const float w11 = fh * fw;
            auto        acc = __riscv_vfmul_vf_f32m4(va, w00, vl);
            acc             = __riscv_vfmacc_vf_f32m4(acc, w01, vb, vl);
            acc             = __riscv_vfmacc_vf_f32m4(acc, w10, vd, vl);
            acc             = __riscv_vfmacc_vf_f32m4(acc, w11, ve, vl);
            __riscv_vse16_v_f16m2(out_row + owi * o_stride_w + c, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
        }
        c += static_cast<int64_t>(vl);
    }
}

template <typename T, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeLinearBody(const T *              in,
                             T *                    out,
                             int64_t                cin,
                             std::array<int64_t, 2> i_full,
                             std::array<int64_t, 2> o_full,
                             std::array<int64_t, 2> i_view,
                             std::array<int64_t, 2> i_origin,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_stride) {
    // Exact-rational steppers (see ResizeCoordStepper): the per-pixel floor
    // division becomes add/carry and the blend weight numerator rides in the
    // stepper remainder. The scalar oracle keeps the division form.
    int64_t num_h = 0, den_h = 0;
    ResizeSrcCoord<coordinate_mode>(o_start[0], i_full[0], o_full[0], &num_h, &den_h);
    ResizeCoordStepper h = ResizeCoordStepper::Init(num_h, den_h, ResizeCoordStep<coordinate_mode>(i_full[0]));
    for (int64_t ohi = 0; ohi < o_size[0]; ++ohi, h.Step()) {
        const int64_t l0h     = ResizeClampView(h.quot, i_origin[0], i_view[0]);
        const int64_t l1h     = ResizeClampView(h.quot + 1, i_origin[0], i_view[0]);
        const float   fh      = static_cast<float>(h.rem) / static_cast<float>(h.den);
        const T *     row0    = in + l0h * i_stride[0];
        const T *     row1    = in + l1h * i_stride[0];
        T *           out_row = out + ohi * o_stride[0];
        if constexpr (std::is_same_v<T, float>) {
            ResizeLinearRowF32<coordinate_mode>(row0, row1, out_row, cin, i_full[1], o_full[1], i_view[1], i_origin[1],
                                                o_start[1], o_size[1], i_stride[1], o_stride[1], fh);
        } else {
            ResizeLinearRowF16<coordinate_mode>(row0, row1, out_row, cin, i_full[1], o_full[1], i_view[1], i_origin[1],
                                                o_start[1], o_size[1], i_stride[1], o_stride[1], fh);
        }
    }
}

}  // namespace

#define DEFINE_RVV_RESIZE2D_LINEAR(T, COORD)                                                                           \
    template <>                                                                                                        \
    void spe_resize2d_linear_nc<T, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD>(                  \
        void * in, void * out, int64_t cin, std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,              \
        std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin, std::array<int64_t, 2> o_start,                \
        std::array<int64_t, 2> o_size, std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride) {             \
        ResizeLinearBody<T, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD>(                             \
            static_cast<const T *>(in), static_cast<T *>(out), cin, i_full, o_full, i_view, i_origin, o_start, o_size, \
            i_stride, o_stride);                                                                                       \
    }

DEFINE_RVV_RESIZE2D_LINEAR(float, COORDINATE_MODE_ASYMMETRIC);
DEFINE_RVV_RESIZE2D_LINEAR(float, COORDINATE_MODE_HALF_PIXEL);
DEFINE_RVV_RESIZE2D_LINEAR(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC);
DEFINE_RVV_RESIZE2D_LINEAR(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL);

#undef DEFINE_RVV_RESIZE2D_LINEAR

}  // namespace mlir::speir::spekernel_ext::rvv
