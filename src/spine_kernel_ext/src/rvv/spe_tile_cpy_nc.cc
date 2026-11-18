// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <riscv_vector.h>

#include <array>
#include <cstdint>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T> inline void CopyChannels(const T * src, T * dst, int64_t count);

template <> inline void CopyChannels<float>(const float * src, float * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m8(count);
        __riscv_vse32_v_f32m8(dst, __riscv_vle32_v_f32m8(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyChannels<_spe_fp16_>(const _spe_fp16_ * src, _spe_fp16_ * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m8(count);
        __riscv_vse16_v_f16m8(dst, __riscv_vle16_v_f16m8(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename T> inline void FillChannels(T * dst, T value, int64_t count);

template <> inline void FillChannels<float>(float * dst, float value, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m8(count);
        __riscv_vse32_v_f32m8(dst, __riscv_vfmv_v_f_f32m8(value, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void FillChannels<_spe_fp16_>(_spe_fp16_ * dst, _spe_fp16_ value, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m8(count);
        __riscv_vse16_v_f16m8(dst, __riscv_vfmv_v_f_f16m8(value, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename T>
void TileCopy2d(void *                 in,
                void *                 out,
                void *                 pad,
                int64_t                in_channel,
                int64_t                out_channel,
                std::array<int64_t, 2> in_size,
                std::array<int64_t, 2> in_stride,
                std::array<int64_t, 2> tile_start,
                std::array<int64_t, 2> tile_size) {
    const T * input     = static_cast<const T *>(in);
    T *       output    = static_cast<T *>(out);
    const T   pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    (void) in_channel;

    for (int64_t h = 0; h < tile_size[0]; ++h) {
        const int64_t input_h = tile_start[0] + h;
        for (int64_t w = 0; w < tile_size[1]; ++w) {
            const int64_t input_w = tile_start[1] + w;
            const bool    valid   = input_h >= 0 && input_h < in_size[0] && input_w >= 0 && input_w < in_size[1];
            if (valid) {
                CopyChannels(input + input_h * in_stride[0] + input_w * in_stride[1], output, out_channel);
            } else {
                FillChannels(output, pad_value, out_channel);
            }
            output += out_channel;
        }
    }
}

}  // namespace

template <>
void spe_tile_cpy_nc<float, 2>(void *                 in,
                               void *                 out,
                               void *                 pad,
                               int64_t                in_channel,
                               int64_t                out_channel,
                               std::array<int64_t, 2> in_size,
                               std::array<int64_t, 2> in_stride,
                               std::array<int64_t, 2> tile_start,
                               std::array<int64_t, 2> tile_size) {
    TileCopy2d<float>(in, out, pad, in_channel, out_channel, in_size, in_stride, tile_start, tile_size);
}

template <>
void spe_tile_cpy_nc<_spe_fp16_, 2>(void *                 in,
                                    void *                 out,
                                    void *                 pad,
                                    int64_t                in_channel,
                                    int64_t                out_channel,
                                    std::array<int64_t, 2> in_size,
                                    std::array<int64_t, 2> in_stride,
                                    std::array<int64_t, 2> tile_start,
                                    std::array<int64_t, 2> tile_size) {
    TileCopy2d<_spe_fp16_>(in, out, pad, in_channel, out_channel, in_size, in_stride, tile_start, tile_size);
}

}  // namespace mlir::speir::spekernel_ext::rvv
