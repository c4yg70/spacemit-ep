// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT.
//
// RVV spe_resize2d_nearest_nc: nearest resize is a per-output-pixel contiguous
// channel copy, so the whole kernel is coordinate math (scalar, per pixel,
// exact int64 — shared helpers) + a vle/vse channel move (tile_cpy's
// CopyChannels shape; m2 matches typical channel blocks exactly).

#include <riscv_vector.h>

#include <cstdint>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T> inline void CopyChannels(const T * src, T * dst, int64_t count);

template <> inline void CopyChannels<float>(const float * src, float * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m2(count);
        __riscv_vse32_v_f32m2(dst, __riscv_vle32_v_f32m2(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyChannels<_spe_fp16_>(const _spe_fp16_ * src, _spe_fp16_ * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m2(count);
        __riscv_vse16_v_f16m2(dst, __riscv_vle16_v_f16m2(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyChannels<int8_t>(const int8_t * src, int8_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m2(count);
        __riscv_vse8_v_i8m2(dst, __riscv_vle8_v_i8m2(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

// Per-dtype channel-vector ops for the fan-out. LMUL is m2 everywhere: on
// the A100 a vector instruction's cost tracks the LMUL, not the active vl,
// so an m8 load of a 64-channel block pays the full m8 price (~2x slower
// than m2 — measured, see doc/spine_kernel_ext/benchmark.md).
template <typename T> struct FanoutVecOps;

template <> struct FanoutVecOps<float> {
    using Vec = vfloat32m2_t;

    static size_t SetVl(int64_t n) { return __riscv_vsetvl_e32m2(n); }

    static Vec Load(const float * p, size_t vl) { return __riscv_vle32_v_f32m2(p, vl); }

    static void Store(float * p, Vec v, size_t vl) { __riscv_vse32_v_f32m2(p, v, vl); }
};

template <> struct FanoutVecOps<_spe_fp16_> {
    using Vec = vfloat16m2_t;

    static size_t SetVl(int64_t n) { return __riscv_vsetvl_e16m2(n); }

    static Vec Load(const _spe_fp16_ * p, size_t vl) { return __riscv_vle16_v_f16m2(p, vl); }

    static void Store(_spe_fp16_ * p, Vec v, size_t vl) { __riscv_vse16_v_f16m2(p, v, vl); }
};

template <> struct FanoutVecOps<int8_t> {
    using Vec = vint8m2_t;

    static size_t SetVl(int64_t n) { return __riscv_vsetvl_e8m2(n); }

    static Vec Load(const int8_t * p, size_t vl) { return __riscv_vle8_v_i8m2(p, vl); }

    static void Store(int8_t * p, Vec v, size_t vl) { __riscv_vse8_v_i8m2(p, v, vl); }
};

// Asymmetric+floor with o_full = s*i_full on both axes: src = dst/s exactly —
// no rounding, no boundary clamp, and every input pixel fans out to a
// contiguous s x s output block. Input-driven with the channel chunk hoisted
// outermost: ONE load serves all s*s stores of an input pixel (the
// output-driven generic loop issues s*s loads of the same data).
// Edge blocks clip the fan-out against the output block window.
template <typename T>
inline void ResizeNearestFanout(const T *              in,
                                T *                    out,
                                int64_t                cin,
                                std::array<int64_t, 2> i_view,
                                std::array<int64_t, 2> i_origin,
                                std::array<int64_t, 2> o_start,
                                std::array<int64_t, 2> o_size,
                                std::array<int64_t, 2> i_stride,
                                std::array<int64_t, 2> o_stride,
                                int64_t                s) {
    using Ops           = FanoutVecOps<T>;
    const int64_t si_lo = o_start[0] / s;
    const int64_t si_hi = (o_start[0] + o_size[0] - 1) / s;  // inclusive
    const int64_t sj_lo = o_start[1] / s;
    const int64_t sj_hi = (o_start[1] + o_size[1] - 1) / s;  // inclusive
    for (int64_t c = 0; c < cin;) {
        const size_t vl = Ops::SetVl(cin - c);
        for (int64_t si = si_lo; si <= si_hi; ++si) {
            // Defensive clamp into the view (never triggers when the caller
            // honors the coverage contract; mirrors the generic path).
            const T *     in_row = in + ResizeClampView(si, i_origin[0], i_view[0]) * i_stride[0] + c;
            const int64_t dh_lo  = si * s > o_start[0] ? si * s : o_start[0];
            const int64_t dh_hi  = (si + 1) * s < o_start[0] + o_size[0] ? (si + 1) * s : o_start[0] + o_size[0];
            for (int64_t sj = sj_lo; sj <= sj_hi; ++sj) {
                const auto    v     = Ops::Load(in_row + ResizeClampView(sj, i_origin[1], i_view[1]) * i_stride[1], vl);
                const int64_t dw_lo = sj * s > o_start[1] ? sj * s : o_start[1];
                const int64_t dw_hi = (sj + 1) * s < o_start[1] + o_size[1] ? (sj + 1) * s : o_start[1] + o_size[1];
                for (int64_t dh = dh_lo; dh < dh_hi; ++dh) {
                    T * out_row = out + (dh - o_start[0]) * o_stride[0] + (dw_lo - o_start[1]) * o_stride[1] + c;
                    for (int64_t dw = dw_lo; dw < dw_hi; ++dw, out_row += o_stride[1]) {
                        Ops::Store(out_row, v, vl);
                    }
                }
            }
        }
        c += static_cast<int64_t>(vl);
    }
}

template <typename T,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
inline void ResizeNearestBody(const T *              in,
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
    // Integer-upsample fan-out fast path (asymmetric+floor only — other
    // modes round or clamp the source index, which breaks the exact
    // one-to-s^2 mapping).
    if constexpr (coordinate_mode ==
                      mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC &&
                  nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        if (o_full[0] > i_full[0] && o_full[0] % i_full[0] == 0 && o_full[1] % i_full[1] == 0 &&
            o_full[0] / i_full[0] == o_full[1] / i_full[1]) {
            const int64_t s = o_full[0] / i_full[0];
            if (s >= 2 && s <= 16) {
                ResizeNearestFanout(in, out, cin, i_view, i_origin, o_start, o_size, i_stride, o_stride, s);
                return;
            }
        }
    }

    // Exact-rational stepper: the per-pixel floor division is an add/carry
    // here (see ResizeCoordStepper — the scalar oracle keeps the division).
    int64_t num_h = 0, den_h = 0;
    ResizeSrcCoord<coordinate_mode>(o_start[0], i_full[0], o_full[0], &num_h, &den_h);
    ResizeCoordStepper h = ResizeCoordStepper::Init(num_h, den_h, ResizeCoordStep<coordinate_mode>(i_full[0]));
    for (int64_t ohi = 0; ohi < o_size[0]; ++ohi, h.Step()) {
        const int64_t src_h =
            ResizeClampView(ResizeNearestIndexFromQuot<nearest_mode>(h.quot, h.rem, h.den), i_origin[0], i_view[0]);
        int64_t num_w = 0, den_w = 0;
        ResizeSrcCoord<coordinate_mode>(o_start[1], i_full[1], o_full[1], &num_w, &den_w);
        ResizeCoordStepper w      = ResizeCoordStepper::Init(num_w, den_w, ResizeCoordStep<coordinate_mode>(i_full[1]));
        const T *          in_row = in + src_h * i_stride[0];
        T *                out_row = out + ohi * o_stride[0];
        for (int64_t owi = 0; owi < o_size[1]; ++owi, w.Step()) {
            const int64_t src_w =
                ResizeClampView(ResizeNearestIndexFromQuot<nearest_mode>(w.quot, w.rem, w.den), i_origin[1], i_view[1]);
            CopyChannels(in_row + src_w * i_stride[1], out_row + owi * o_stride[1], cin);
        }
    }
}

}  // namespace

#define DEFINE_RVV_RESIZE2D_NEAREST(T, COORD, NEAREST)                                                                 \
    template <>                                                                                                        \
    void spe_resize2d_nearest_nc<T, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD,                  \
                                 mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST>(                      \
        void * in, void * out, int64_t cin, std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,              \
        std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin, std::array<int64_t, 2> o_start,                \
        std::array<int64_t, 2> o_size, std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride) {             \
        ResizeNearestBody<T, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORD,                             \
                          mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST>(                             \
            static_cast<const T *>(in), static_cast<T *>(out), cin, i_full, o_full, i_view, i_origin, o_start, o_size, \
            i_stride, o_stride);                                                                                       \
    }

DEFINE_RVV_RESIZE2D_NEAREST(float, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(float, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(float, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(float, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(_spe_fp16_, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_ASYMMETRIC, NEAREST_MODE_ROUND_PREFER_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_FLOOR);
DEFINE_RVV_RESIZE2D_NEAREST(int8_t, COORDINATE_MODE_HALF_PIXEL, NEAREST_MODE_ROUND_PREFER_FLOOR);

#undef DEFINE_RVV_RESIZE2D_NEAREST

}  // namespace mlir::speir::spekernel_ext::rvv
