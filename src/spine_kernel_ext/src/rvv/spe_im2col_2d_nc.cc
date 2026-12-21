// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <cstdint>

#include "spe_kernel_cxx.h"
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

template <> inline void CopyChannels<int8_t>(const int8_t * src, int8_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m8(count);
        __riscv_vse8_v_i8m8(dst, __riscv_vle8_v_i8m8(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename T> inline void ZeroChannels(T * dst, int64_t count, T value);

template <> inline void ZeroChannels<float>(float * dst, int64_t count, float value) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m8(count);
        __riscv_vse32_v_f32m8(dst, __riscv_vfmv_v_f_f32m8(value, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void ZeroChannels<_spe_fp16_>(_spe_fp16_ * dst, int64_t count, _spe_fp16_ value) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m8(count);
        __riscv_vse16_v_f16m8(dst, __riscv_vfmv_v_f_f16m8(value, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void ZeroChannels<int8_t>(int8_t * dst, int64_t count, int8_t value) {
    // GCC 15 can fold a per-chunk broadcast into a slow zero-stride load on K3.
    // Initialize every lane once and limit each store to the remaining channels.
    const auto pad = __riscv_vmv_v_x_i8m8(value, __riscv_vsetvlmax_e8m8());
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m8(count);
        __riscv_vse8_v_i8m8(dst, pad, vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename T, size_t stride> struct BlockOps;

template <> struct BlockOps<float, 1> {
    using Vector = vfloat32m2_t;

    static inline size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m2(count); }

    static inline Vector Load(const float * src, size_t vl) { return __riscv_vle32_v_f32m2(src, vl); }

    static inline void Store(float * dst, Vector value, size_t vl) { __riscv_vse32_v_f32m2(dst, value, vl); }
};

template <> struct BlockOps<_spe_fp16_, 1> {
    using Vector = vfloat16m2_t;

    static inline size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m2(count); }

    static inline Vector Load(const _spe_fp16_ * src, size_t vl) { return __riscv_vle16_v_f16m2(src, vl); }

    static inline void Store(_spe_fp16_ * dst, Vector value, size_t vl) { __riscv_vse16_v_f16m2(dst, value, vl); }
};

template <> struct BlockOps<float, 2> {
    using Vector = vfloat32m4_t;

    static inline size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m4(count); }

    static inline Vector Load(const float * src, size_t vl) { return __riscv_vle32_v_f32m4(src, vl); }

    static inline void Store(float * dst, Vector value, size_t vl) { __riscv_vse32_v_f32m4(dst, value, vl); }
};

template <> struct BlockOps<_spe_fp16_, 2> {
    using Vector = vfloat16m4_t;

    static inline size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m4(count); }

    static inline Vector Load(const _spe_fp16_ * src, size_t vl) { return __riscv_vle16_v_f16m4(src, vl); }

    static inline void Store(_spe_fp16_ * dst, Vector value, size_t vl) { __riscv_vse16_v_f16m4(dst, value, vl); }
};

template <> struct BlockOps<int8_t, 1> {
    using Vector = vint8m2_t;

    static inline size_t SetVl(int64_t count) { return __riscv_vsetvl_e8m2(count); }

    static inline Vector Load(const int8_t * src, size_t vl) { return __riscv_vle8_v_i8m2(src, vl); }

    static inline void Store(int8_t * dst, Vector value, size_t vl) { __riscv_vse8_v_i8m2(dst, value, vl); }
};

template <typename T, int64_t kh_offset, int64_t kw_offset>
inline void CopyBoundaryTap(const T * input,
                            T *&      output,
                            int64_t   input_h,
                            int64_t   input_w,
                            int64_t   input_height,
                            int64_t   input_width,
                            int64_t   input_h_stride,
                            int64_t   input_w_stride,
                            int64_t   group_channels,
                            T         pad_value) {
    const int64_t h = input_h + kh_offset;
    const int64_t w = input_w + kw_offset;
    if (h >= 0 && h < input_height && w >= 0 && w < input_width) {
        CopyChannels(input + h * input_h_stride + w * input_w_stride, output, group_channels);
    } else {
        ZeroChannels(output, group_channels, pad_value);
    }
    output += group_channels;
}

template <typename T, size_t stride>
void Im2col1x1(void *                 data_im,
               void *                 data_col,
               std::array<int64_t, 2> i_size,
               std::array<int64_t, 2> i_stride,
               std::array<int64_t, 2> o_start,
               std::array<int64_t, 2> o_size,
               int64_t                pad_t,
               int64_t                pad_l,
               int64_t                group_channels,
               int64_t                input_channels,
               void *                 pad) {
    const T * input     = static_cast<const T *>(data_im);
    T *       output    = static_cast<T *>(data_col);
    const T   pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    (void) input_channels;

    for (int64_t h = 0; h < o_size[0]; ++h) {
        const int64_t input_h = (o_start[0] + h) * stride - pad_t;
        for (int64_t w = 0; w < o_size[1]; ++w) {
            const int64_t input_w = (o_start[1] + w) * stride - pad_l;
            if (input_h >= 0 && input_h < i_size[0] && input_w >= 0 && input_w < i_size[1]) {
                CopyChannels(input + input_h * i_stride[0] + input_w * i_stride[1], output, group_channels);
            } else {
                ZeroChannels(output, group_channels, pad_value);
            }
            output += group_channels;
        }
    }
}

template <typename T, size_t kh, size_t kw>
inline void CopyGenericOutput(const T *              input,
                              T *&                   output,
                              int64_t                input_h,
                              int64_t                input_w,
                              std::array<int64_t, 2> i_size,
                              std::array<int64_t, 2> i_stride,
                              int64_t                group_channels,
                              T                      pad_value) {
    for (size_t khi = 0; khi < kh; ++khi) {
        for (size_t kwi = 0; kwi < kw; ++kwi) {
            const int64_t h = input_h + static_cast<int64_t>(khi);
            const int64_t w = input_w + static_cast<int64_t>(kwi);
            if (h >= 0 && h < i_size[0] && w >= 0 && w < i_size[1]) {
                CopyChannels(input + h * i_stride[0] + w * i_stride[1], output, group_channels);
            } else {
                ZeroChannels(output, group_channels, pad_value);
            }
            output += group_channels;
        }
    }
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void Im2colHorizontalReuse(void *                 data_im,
                           void *                 data_col,
                           std::array<int64_t, 2> i_size,
                           std::array<int64_t, 2> i_stride,
                           std::array<int64_t, 2> o_start,
                           std::array<int64_t, 2> o_size,
                           int64_t                pad_t,
                           int64_t                pad_l,
                           int64_t                group_channels,
                           int64_t                input_channels,
                           void *                 pad) {
    const T * input                  = static_cast<const T *>(data_im);
    T *       output                 = static_cast<T *>(data_col);
    using Ops                        = BlockOps<T, 1>;
    constexpr int64_t patch_elements = kh * kw;
    constexpr int64_t loaded_width   = kw + sw;
    (void) input_channels;
    const T pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);

    for (int64_t h = 0; h < o_size[0]; ++h) {
        const int64_t input_h = (o_start[0] + h) * sh - pad_t;
        int64_t       w       = 0;
        while (w < o_size[1]) {
            const int64_t input_w  = (o_start[1] + w) * sw - pad_l;
            const bool    interior = group_channels == input_channels && input_h >= 0 && input_h + kh - 1 < i_size[0] &&
                                  input_w >= 0 && input_w + loaded_width - 1 < i_size[1] && w + 1 < o_size[1];
            if (!interior) {
                CopyGenericOutput<T, kh, kw>(input, output, input_h, input_w, i_size, i_stride, group_channels,
                                             pad_value);
                ++w;
                continue;
            }

            for (int64_t channel = 0; channel < group_channels;) {
                const size_t vl = Ops::SetVl(group_channels - channel);
                for (size_t khi = 0; khi < kh; ++khi) {
                    const T * row = input + (input_h + static_cast<int64_t>(khi)) * i_stride[0] + input_w * i_stride[1];
                    for (int64_t kwi = 0; kwi < loaded_width; ++kwi) {
                        const auto value = Ops::Load(row + kwi * i_stride[1] + channel, vl);
                        if (kwi < static_cast<int64_t>(kw)) {
                            const int64_t offset = khi * kw * group_channels + kwi * group_channels + channel;
                            Ops::Store(output + offset, value, vl);
                        }
                        if (kwi >= static_cast<int64_t>(sw)) {
                            const int64_t offset = patch_elements * group_channels + khi * kw * group_channels +
                                                   (kwi - sw) * group_channels + channel;
                            Ops::Store(output + offset, value, vl);
                        }
                    }
                }
                channel += static_cast<int64_t>(vl);
            }
            output += 2 * patch_elements * group_channels;
            w += 2;
        }
    }
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void Im2colVerticalReuse(void *                 data_im,
                         void *                 data_col,
                         std::array<int64_t, 2> i_size,
                         std::array<int64_t, 2> i_stride,
                         std::array<int64_t, 2> o_start,
                         std::array<int64_t, 2> o_size,
                         int64_t                pad_t,
                         int64_t                pad_l,
                         int64_t                group_channels,
                         int64_t                input_channels,
                         void *                 pad) {
    const T * input                  = static_cast<const T *>(data_im);
    T *       output                 = static_cast<T *>(data_col);
    using Ops                        = BlockOps<T, 1>;
    constexpr int64_t patch_elements = kh * kw;
    constexpr int64_t loaded_height  = kh + sh;
    (void) input_channels;
    const T pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);

    int64_t h = 0;
    while (h < o_size[0]) {
        const int64_t input_h   = (o_start[0] + h) * sh - pad_t;
        const bool    have_pair = h + 1 < o_size[0];
        for (int64_t w = 0; w < o_size[1]; ++w) {
            const int64_t input_w      = (o_start[1] + w) * sw - pad_l;
            const int64_t patch_stride = patch_elements * group_channels;
            T *           output0      = output + (h * o_size[1] + w) * patch_stride;
            T *           output1      = have_pair ? output0 + o_size[1] * patch_stride : nullptr;
            const bool    interior     = group_channels == input_channels && input_h >= 0 &&
                                  input_h + loaded_height - 1 < i_size[0] && input_w >= 0 &&
                                  input_w + kw - 1 < i_size[1] && have_pair;
            if (!interior) {
                CopyGenericOutput<T, kh, kw>(input, output0, input_h, input_w, i_size, i_stride, group_channels,
                                             pad_value);
                if (have_pair) {
                    CopyGenericOutput<T, kh, kw>(input, output1, input_h + sh, input_w, i_size, i_stride,
                                                 group_channels, pad_value);
                }
                continue;
            }

            for (int64_t channel = 0; channel < group_channels;) {
                const size_t vl = Ops::SetVl(group_channels - channel);
                for (int64_t khi = 0; khi < loaded_height; ++khi) {
                    const T * row = input + (input_h + khi) * i_stride[0] + input_w * i_stride[1];
                    for (size_t kwi = 0; kwi < kw; ++kwi) {
                        const auto value = Ops::Load(row + kwi * i_stride[1] + channel, vl);
                        if (khi < static_cast<int64_t>(kh)) {
                            const int64_t offset = khi * kw * group_channels + kwi * group_channels + channel;
                            Ops::Store(output0 + offset, value, vl);
                        }
                        if (khi >= static_cast<int64_t>(sh)) {
                            const int64_t offset = (khi - sh) * kw * group_channels + kwi * group_channels + channel;
                            Ops::Store(output1 + offset, value, vl);
                        }
                    }
                }
                channel += static_cast<int64_t>(vl);
            }
        }
        h += have_pair ? 2 : 1;
    }
}

template <typename T, size_t stride>
inline void StorePatchRow(T *                                  output,
                          int64_t                              channels,
                          int64_t                              channel,
                          int64_t                              row,
                          typename BlockOps<T, stride>::Vector v0,
                          typename BlockOps<T, stride>::Vector v1,
                          typename BlockOps<T, stride>::Vector v2,
                          size_t                               vl) {
    using Ops            = BlockOps<T, stride>;
    const int64_t offset = 3 * row * channels + channel;
    Ops::Store(output + offset, v0, vl);
    Ops::Store(output + offset + channels, v1, vl);
    Ops::Store(output + offset + 2 * channels, v2, vl);
}

template <typename T, size_t stride>
inline void CopyInterior3x9Row(const T * input,
                               T *       output,
                               int64_t   input_w_stride,
                               int64_t   group_channels,
                               int64_t   channel,
                               int64_t   row,
                               size_t    vl) {
    using Ops                        = BlockOps<T, stride>;
    constexpr int64_t patch_elements = 9;

    if constexpr (stride == 1) {
        const auto v3 = Ops::Load(input + 3 * input_w_stride + channel, vl);
        const auto v4 = Ops::Load(input + 4 * input_w_stride + channel, vl);
        {
            const auto v0 = Ops::Load(input + channel, vl);
            const auto v1 = Ops::Load(input + input_w_stride + channel, vl);
            const auto v2 = Ops::Load(input + 2 * input_w_stride + channel, vl);
            StorePatchRow<T, stride>(output, group_channels, channel, row, v0, v1, v2, vl);
            StorePatchRow<T, stride>(output + patch_elements * group_channels, group_channels, channel, row, v1, v2, v3,
                                     vl);
            StorePatchRow<T, stride>(output + 2 * patch_elements * group_channels, group_channels, channel, row, v2, v3,
                                     v4, vl);
        }
        const auto v6 = Ops::Load(input + 6 * input_w_stride + channel, vl);
        const auto v7 = Ops::Load(input + 7 * input_w_stride + channel, vl);
        {
            const auto v5 = Ops::Load(input + 5 * input_w_stride + channel, vl);
            StorePatchRow<T, stride>(output + 3 * patch_elements * group_channels, group_channels, channel, row, v3, v4,
                                     v5, vl);
            StorePatchRow<T, stride>(output + 4 * patch_elements * group_channels, group_channels, channel, row, v4, v5,
                                     v6, vl);
            StorePatchRow<T, stride>(output + 5 * patch_elements * group_channels, group_channels, channel, row, v5, v6,
                                     v7, vl);
        }
        const auto v8 = Ops::Load(input + 8 * input_w_stride + channel, vl);
        StorePatchRow<T, stride>(output + 6 * patch_elements * group_channels, group_channels, channel, row, v6, v7, v8,
                                 vl);
    } else {
        const auto v4 = Ops::Load(input + 4 * input_w_stride + channel, vl);
        {
            const auto v0 = Ops::Load(input + channel, vl);
            const auto v1 = Ops::Load(input + input_w_stride + channel, vl);
            const auto v2 = Ops::Load(input + 2 * input_w_stride + channel, vl);
            const auto v3 = Ops::Load(input + 3 * input_w_stride + channel, vl);
            StorePatchRow<T, stride>(output, group_channels, channel, row, v0, v1, v2, vl);
            StorePatchRow<T, stride>(output + patch_elements * group_channels, group_channels, channel, row, v2, v3, v4,
                                     vl);
        }
        const auto v5 = Ops::Load(input + 5 * input_w_stride + channel, vl);
        const auto v6 = Ops::Load(input + 6 * input_w_stride + channel, vl);
        const auto v7 = Ops::Load(input + 7 * input_w_stride + channel, vl);
        const auto v8 = Ops::Load(input + 8 * input_w_stride + channel, vl);
        StorePatchRow<T, stride>(output + 2 * patch_elements * group_channels, group_channels, channel, row, v4, v5, v6,
                                 vl);
        StorePatchRow<T, stride>(output + 3 * patch_elements * group_channels, group_channels, channel, row, v6, v7, v8,
                                 vl);
    }
}

template <typename T, size_t stride>
inline void CopyInterior3x9Block(const T * input,
                                 T *       output,
                                 int64_t   input_h_stride,
                                 int64_t   input_w_stride,
                                 int64_t   group_channels) {
    static_assert(stride == 1 || stride == 2);
    using Ops = BlockOps<T, stride>;

    int64_t channel = 0;
    while (channel < group_channels) {
        const size_t vl = Ops::SetVl(group_channels - channel);
        CopyInterior3x9Row<T, stride>(input, output, input_w_stride, group_channels, channel, 0, vl);
        CopyInterior3x9Row<T, stride>(input + input_h_stride, output, input_w_stride, group_channels, channel, 1, vl);
        CopyInterior3x9Row<T, stride>(input + 2 * input_h_stride, output, input_w_stride, group_channels, channel, 2,
                                      vl);

        channel += static_cast<int64_t>(vl);
    }
}

template <typename T>
inline void CopyInterior7x9Row(const T * input,
                               T *       output,
                               int64_t   input_w_stride,
                               int64_t   group_channels,
                               int64_t   channel,
                               int64_t   row,
                               size_t    vl) {
    using Ops     = BlockOps<T, 2>;
    const auto v0 = Ops::Load(input + channel, vl);
    const auto v1 = Ops::Load(input + input_w_stride + channel, vl);
    const auto v2 = Ops::Load(input + 2 * input_w_stride + channel, vl);
    const auto v3 = Ops::Load(input + 3 * input_w_stride + channel, vl);
    const auto v4 = Ops::Load(input + 4 * input_w_stride + channel, vl);
    const auto v5 = Ops::Load(input + 5 * input_w_stride + channel, vl);
    const auto v6 = Ops::Load(input + 6 * input_w_stride + channel, vl);
    const auto v7 = Ops::Load(input + 7 * input_w_stride + channel, vl);
    const auto v8 = Ops::Load(input + 8 * input_w_stride + channel, vl);

    const int64_t first  = row * 7 * group_channels + channel;
    const int64_t second = 49 * group_channels + first;
    Ops::Store(output + first, v0, vl);
    Ops::Store(output + first + group_channels, v1, vl);
    Ops::Store(output + first + 2 * group_channels, v2, vl);
    Ops::Store(output + first + 3 * group_channels, v3, vl);
    Ops::Store(output + first + 4 * group_channels, v4, vl);
    Ops::Store(output + first + 5 * group_channels, v5, vl);
    Ops::Store(output + first + 6 * group_channels, v6, vl);
    Ops::Store(output + second, v2, vl);
    Ops::Store(output + second + group_channels, v3, vl);
    Ops::Store(output + second + 2 * group_channels, v4, vl);
    Ops::Store(output + second + 3 * group_channels, v5, vl);
    Ops::Store(output + second + 4 * group_channels, v6, vl);
    Ops::Store(output + second + 5 * group_channels, v7, vl);
    Ops::Store(output + second + 6 * group_channels, v8, vl);
}

template <typename T>
inline void CopyInterior7x9Block(const T * input,
                                 T *       output,
                                 int64_t   input_h_stride,
                                 int64_t   input_w_stride,
                                 int64_t   group_channels) {
    using Ops = BlockOps<T, 2>;
    for (int64_t channel = 0; channel < group_channels;) {
        const size_t vl = Ops::SetVl(group_channels - channel);
        for (int64_t row = 0; row < 7; ++row) {
            CopyInterior7x9Row<T>(input + row * input_h_stride, output, input_w_stride, group_channels, channel, row,
                                  vl);
        }
        channel += static_cast<int64_t>(vl);
    }
}

template <typename T>
inline void Copy7x7Output(const T *              input,
                          T *&                   output,
                          int64_t                input_h,
                          int64_t                input_w,
                          std::array<int64_t, 2> i_size,
                          std::array<int64_t, 2> i_stride,
                          int64_t                group_channels,
                          T                      pad_value) {
    for (int64_t row = 0; row < 7; ++row) {
        for (int64_t col = 0; col < 7; ++col) {
            const int64_t h = input_h + row;
            const int64_t w = input_w + col;
            if (h >= 0 && h < i_size[0] && w >= 0 && w < i_size[1]) {
                CopyChannels(input + h * i_stride[0] + w * i_stride[1], output, group_channels);
            } else {
                ZeroChannels(output, group_channels, pad_value);
            }
            output += group_channels;
        }
    }
}

template <typename T>
inline void Copy3x3Output(const T *              input,
                          T *&                   output,
                          int64_t                input_h,
                          int64_t                input_w,
                          std::array<int64_t, 2> i_size,
                          std::array<int64_t, 2> i_stride,
                          int64_t                group_channels,
                          int64_t                input_channels,
                          T                      pad_value) {
    const bool interior = input_h >= 0 && input_h + 2 < i_size[0] && input_w >= 0 && input_w + 2 < i_size[1];
    if (interior && group_channels == input_channels && i_stride[1] == input_channels) {
        CopyChannels(input + input_h * i_stride[0] + input_w * i_stride[1], output, 3 * group_channels);
        output += 3 * group_channels;
        CopyChannels(input + (input_h + 1) * i_stride[0] + input_w * i_stride[1], output, 3 * group_channels);
        output += 3 * group_channels;
        CopyChannels(input + (input_h + 2) * i_stride[0] + input_w * i_stride[1], output, 3 * group_channels);
        output += 3 * group_channels;
        return;
    }
    if (interior) {
        CopyChannels(input + input_h * i_stride[0] + input_w * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + input_h * i_stride[0] + (input_w + 1) * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + input_h * i_stride[0] + (input_w + 2) * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 1) * i_stride[0] + input_w * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 1) * i_stride[0] + (input_w + 1) * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 1) * i_stride[0] + (input_w + 2) * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 2) * i_stride[0] + input_w * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 2) * i_stride[0] + (input_w + 1) * i_stride[1], output, group_channels);
        output += group_channels;
        CopyChannels(input + (input_h + 2) * i_stride[0] + (input_w + 2) * i_stride[1], output, group_channels);
        output += group_channels;
        return;
    }

    CopyBoundaryTap<T, 0, 0>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 0, 1>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 0, 2>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 1, 0>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 1, 1>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 1, 2>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 2, 0>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 2, 1>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
    CopyBoundaryTap<T, 2, 2>(input, output, input_h, input_w, i_size[0], i_size[1], i_stride[0], i_stride[1],
                             group_channels, pad_value);
}

template <typename T, size_t stride>
void Im2col3x3(void *                 data_im,
               void *                 data_col,
               std::array<int64_t, 2> i_size,
               std::array<int64_t, 2> i_stride,
               std::array<int64_t, 2> o_start,
               std::array<int64_t, 2> o_size,
               int64_t                pad_t,
               int64_t                pad_l,
               int64_t                group_channels,
               int64_t                input_channels,
               void *                 pad) {
    static_assert(stride == 1 || stride == 2);
    const T *         input          = static_cast<const T *>(data_im);
    T *               output         = static_cast<T *>(data_col);
    constexpr int64_t block_outputs  = (9 - 3) / stride + 1;
    constexpr int64_t patch_elements = 9;
    const T           pad_value      = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);

    for (int64_t h = 0; h < o_size[0]; ++h) {
        const int64_t input_h = (o_start[0] + h) * stride - pad_t;
        int64_t       w       = 0;
        while (w < o_size[1]) {
            const int64_t input_w        = (o_start[1] + w) * stride - pad_l;
            const bool    block_interior = input_h >= 0 && input_h + 2 < i_size[0] && input_w >= 0 &&
                                        input_w + 8 < i_size[1] && w + block_outputs <= o_size[1];
            if (block_interior) {
                CopyInterior3x9Block<T, stride>(input + input_h * i_stride[0] + input_w * i_stride[1], output,
                                                i_stride[0], i_stride[1], group_channels);
                output += block_outputs * patch_elements * group_channels;
                w += block_outputs;
            } else {
                Copy3x3Output(input, output, input_h, input_w, i_size, i_stride, group_channels, input_channels,
                              pad_value);
                ++w;
            }
        }
    }
}

// Contiguous-channel interior fast path: when the input is channel-contiguous
// (i_stride[1] == group_channels, i.e. NHWC with no group split), an interior
// 7x9 window's row is one contiguous run of 9*group_channels elements and each
// patch row maps to a contiguous 7*group_channels run. A single spe_memcpy per
// (patch, row) then replaces the BlockOps short-vector tap loop, which wastes
// the m4 width when group_channels is tiny (e.g. 3 for the RGB first layer,
// where vl == 3 on a 256-lane register).
template <typename T>
inline void CopyInterior7x9BlockContiguous(const T * input,
                                           T *       output,
                                           int64_t   input_h_stride,
                                           int64_t   group_channels) {
    constexpr int64_t patch_elements = 49;
    for (int64_t row = 0; row < 7; ++row) {
        // patch 0: input cols [0, 7)
        mlir::speir::spekernel::rvv::spe_memcpy(output + row * 7 * group_channels, input + row * input_h_stride,
                                                sizeof(T) * 7 * group_channels);
        // patch 1: input cols [2, 9)
        mlir::speir::spekernel::rvv::spe_memcpy(output + (patch_elements + row * 7) * group_channels,
                                                input + row * input_h_stride + 2 * group_channels,
                                                sizeof(T) * 7 * group_channels);
    }
}

template <typename T>
void Im2col7x7Stride2(void *                 data_im,
                      void *                 data_col,
                      std::array<int64_t, 2> i_size,
                      std::array<int64_t, 2> i_stride,
                      std::array<int64_t, 2> o_start,
                      std::array<int64_t, 2> o_size,
                      int64_t                pad_t,
                      int64_t                pad_l,
                      int64_t                group_channels,
                      int64_t                input_channels,
                      void *                 pad) {
    const auto *      input          = static_cast<const T *>(data_im);
    auto *            output         = static_cast<T *>(data_col);
    constexpr int64_t patch_elements = 49;
    constexpr int64_t block_outputs  = 2;
    const T           pad_value      = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    // Channel-contiguous rule: NHWC (no group) makes each interior block row a
    // contiguous run, so the memcpy fast path applies. Grouped convs keep the
    // strided BlockOps path.
    const bool        contiguous_w   = (i_stride[1] == group_channels);

    for (int64_t h = 0; h < o_size[0]; ++h) {
        const int64_t input_h = (o_start[0] + h) * 2 - pad_t;
        int64_t       w       = 0;
        while (w < o_size[1]) {
            const int64_t input_w        = (o_start[1] + w) * 2 - pad_l;
            const bool    block_interior = input_h >= 0 && input_h + 6 < i_size[0] && input_w >= 0 &&
                                        input_w + 8 < i_size[1] && group_channels > 0 && w + block_outputs <= o_size[1];
            if (block_interior) {
                if (contiguous_w) {
                    CopyInterior7x9BlockContiguous<T>(input + input_h * i_stride[0] + input_w * i_stride[1], output,
                                                      i_stride[0], group_channels);
                } else {
                    CopyInterior7x9Block<T>(input + input_h * i_stride[0] + input_w * i_stride[1], output, i_stride[0],
                                            i_stride[1], group_channels);
                }
                output += block_outputs * patch_elements * group_channels;
                w += block_outputs;
            } else {
                Copy7x7Output(input, output, input_h, input_w, i_size, i_stride, group_channels, pad_value);
                ++w;
            }
        }
    }
    (void) input_channels;
}

// Coalesce contiguous spatial columns into one wide vector copy. This also
// combines padding runs, reducing vsetvl/load/store setup at image boundaries.
// A null `row` (a wholly out-of-range window row) fills the entire span.
template <typename T>
inline void CopyWindowRow(const T * row,
                          T *       output,
                          int64_t   start,
                          int64_t   columns,
                          int64_t   width,
                          int64_t   pixel_stride,
                          int64_t   channels,
                          T         pad) {
    if (!row) {
        ZeroChannels(output, columns * channels, pad);
        return;
    }
    const int64_t begin = std::clamp<int64_t>(-start, 0, columns);
    const int64_t end   = std::clamp<int64_t>(width - start, begin, columns);
    if (begin) {
        ZeroChannels(output, begin * channels, pad);
    }
    if (end > begin) {
        const T * src = row + (start + begin) * pixel_stride;
        T *       dst = output + begin * channels;
        if (pixel_stride == channels) {
            CopyChannels(src, dst, (end - begin) * channels);
        } else {
            for (int64_t x = begin; x < end; ++x) {
                CopyChannels(src, dst, channels);
                src += pixel_stride;
                dst += channels;
            }
        }
    }
    if (end < columns) {
        ZeroChannels(output + end * channels, (columns - end) * channels, pad);
    }
}

template <size_t kh, size_t kw, size_t sh, size_t sw>
void Im2colInt8(void *                 data_im,
                void *                 data_col,
                std::array<int64_t, 2> i_size,
                std::array<int64_t, 2> i_stride,
                std::array<int64_t, 2> o_start,
                std::array<int64_t, 2> o_size,
                int64_t                pad_t,
                int64_t                pad_l,
                int64_t                group_channels,
                int64_t                input_channels,
                void *                 pad) {
    // Single-column windows have no horizontal span to combine; reuse
    // vertical input rows across adjacent output windows instead.
    if constexpr (kw == 1 && kh > 1) {
        Im2colVerticalReuse<int8_t, kh, kw, sh, sw>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, pad_l,
                                                    group_channels, input_channels, pad);
        return;
    }
    const auto * input     = static_cast<const int8_t *>(data_im);
    auto *       output    = static_cast<int8_t *>(data_col);
    const int8_t pad_value = pad ? *static_cast<const int8_t *>(pad) : 0;
    (void) input_channels;
    for (int64_t h = 0; h < o_size[0]; ++h) {
        const int64_t input_h = (o_start[0] + h) * sh - pad_t;
        if constexpr (kh == 1 && kw == 1 && sw == 1) {
            const auto * row = input_h >= 0 && input_h < i_size[0] ? input + input_h * i_stride[0] : nullptr;
            CopyWindowRow(row, output, o_start[1] - pad_l, o_size[1], i_size[1], i_stride[1], group_channels,
                          pad_value);
            output += o_size[1] * group_channels;
        } else {
            for (int64_t w = 0; w < o_size[1]; ++w) {
                const int64_t input_w = (o_start[1] + w) * sw - pad_l;
                if (i_stride[1] == group_channels && input_h >= 0 && input_h + kh <= i_size[0] && input_w >= 0 &&
                    input_w + kw <= i_size[1]) {
                    for (size_t y = 0; y < kh; ++y) {
                        CopyChannels(input + (input_h + y) * i_stride[0] + input_w * i_stride[1], output,
                                     kw * group_channels);
                        output += kw * group_channels;
                    }
                    continue;
                }
                for (size_t y = 0; y < kh; ++y) {
                    const int64_t row_index = input_h + static_cast<int64_t>(y);
                    const auto *  row =
                        row_index >= 0 && row_index < i_size[0] ? input + row_index * i_stride[0] : nullptr;
                    CopyWindowRow(row, output, input_w, kw, i_size[1], i_stride[1], group_channels, pad_value);
                    output += kw * group_channels;
                }
            }
        }
    }
}

// Unit dilation, no padding, kernel == stride, single group (patch extraction).
// The windows tile the input exactly: every tap is in range, no padding exists,
// and each input byte is read exactly once. That unlocks a loop order the
// general form cannot use -- walk the SOURCE sequentially, one row at a time,
// and drop each `kw*group_channels` run into its slot in the output block:
//
//   for each output row (lh):
//     for each tap row (khi):          source rows in memory order
//       for each output pixel (lw):    source columns in memory order
//         copy kw*group_channels
//
// The source pointer advances by one run per step, so the reads form a single
// sequential stream. The generic order instead revisits `kh` strided source
// rows for every output pixel, which is what a hardware prefetcher cannot
// follow once `kh` grows. The destination steps by one whole pixel block
// (kh*kw*group_channels) per output pixel.
template <typename T>
void Im2colPatchTiles(void *                 data_im,
                      void *                 data_col,
                      std::array<int64_t, 2> i_stride,
                      std::array<int64_t, 2> o_start,
                      std::array<int64_t, 2> o_size,
                      int64_t                kh,  // == sh
                      int64_t                kw,  // == sw
                      int64_t                group_channels) {
    const auto *  input  = static_cast<const T *>(data_im);
    auto *        output = static_cast<T *>(data_col);
    const int64_t run    = kw * group_channels;  // one tap row, and one source column step
    const int64_t block  = kh * run;             // one output pixel
    for (int64_t lh = 0; lh < o_size[0]; ++lh) {
        T *           block_base = output + lh * o_size[1] * block;
        const int64_t row_begin  = (o_start[0] + lh) * kh;
        for (int64_t khi = 0; khi < kh; ++khi) {
            const T * src = input + (row_begin + khi) * i_stride[0] + o_start[1] * run;
            T *       dst = block_base + khi * run;
            for (int64_t lw = 0; lw < o_size[1]; ++lw) {
                CopyChannels(src, dst, run);
                src += run;
                dst += block;
            }
        }
    }
}

// Runtime-geometry im2col: the fallback ABI for dilated convolutions and for
// geometries outside the fixed-template inventory. It mirrors the scalar
// reference gather with three bodies, picked from the runtime geometry:
//   - patch extraction (`Im2colPatchTiles`, when the windows tile the input):
//     a source-sequential walk, the one order the general form cannot use;
//   - `dw == 1` and channel-contiguous pixels: the `kw` taps of one output
//     pixel are adjacent input columns, so CopyWindowRow writes that whole tap
//     row -- padding runs included -- in one pass (this also covers `kw == 1`);
//   - otherwise (dilated horizontal taps, or a strided split view): one vector
//     channel copy per tap.
// An out-of-range input row is a single pad run over the whole tap row. No
// vertical row reuse: the geometry is runtime, so a region cache would need
// scratch memory this ABI does not carry.
template <typename T>
void Im2colCommon(void *                 data_im,
                  void *                 data_col,
                  std::array<int64_t, 2> i_size,
                  std::array<int64_t, 2> i_stride,
                  std::array<int64_t, 2> o_start,
                  std::array<int64_t, 2> o_size,
                  int64_t                kh,
                  int64_t                kw,
                  int64_t                sh,
                  int64_t                sw,
                  int64_t                dh,
                  int64_t                dw,
                  int64_t                pad_t,
                  int64_t                pad_l,
                  int64_t                group_channels,
                  int64_t                input_channels,
                  void *                 pad) {
    const auto *  input     = static_cast<const T *>(data_im);
    auto *        output    = static_cast<T *>(data_col);
    const int64_t input_h   = i_size[0];
    const int64_t input_w   = i_size[1];
    const int64_t h_stride  = i_stride[0];
    const int64_t w_stride  = i_stride[1];
    const T       pad_value = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    const int64_t patch     = kw * group_channels;
    // Window columns are only physically adjacent when the taps are undilated
    // AND the whole channel block sits inside the pixel.
    const bool    coalesce  = dw == 1 && group_channels == input_channels && w_stride == group_channels;

    // Patch extraction: K == S with no dilation and no padding, so the windows
    // tile the input and no tap can be out of range. Anything else -- padding,
    // dilation, overlapping or gapped strides, a split channel view, or a tile
    // that runs past the plane -- keeps the guarded body below.
    const bool tiled = dh == 1 && dw == 1 && pad_t == 0 && pad_l == 0 && kh == sh && kw == sw && kh > 0 && kw > 0 &&
                       group_channels > 0 && group_channels == input_channels && w_stride == group_channels &&
                       o_start[0] >= 0 && o_start[1] >= 0 && (o_start[0] + o_size[0]) * sh <= input_h &&
                       (o_start[1] + o_size[1]) * sw <= input_w;
    if (tiled) {
        Im2colPatchTiles<T>(data_im, data_col, i_stride, o_start, o_size, kh, kw, group_channels);
        return;
    }

    // The output order is [oh][ow][kh][kw][channels]: one full tap row per
    // output pixel, exactly as the scalar reference emits it.
    for (int64_t lh = 0; lh < o_size[0]; ++lh) {
        const int64_t row_h = (o_start[0] + lh) * sh;
        for (int64_t lw = 0; lw < o_size[1]; ++lw) {
            const int64_t w_begin = (o_start[1] + lw) * sw - pad_l;
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t ih = row_h + khi * dh - pad_t;
                if (ih < 0 || ih >= input_h) {
                    ZeroChannels(output, patch, pad_value);
                    output += patch;
                    continue;
                }
                const T * row = input + ih * h_stride;
                if (coalesce) {
                    // Interior output pixel: the whole tap row is one in-range
                    // contiguous run, so pay neither the clamp nor the pad runs.
                    // CopyChannels (one m8 op per run here) measured ahead of
                    // both spe_memcpy and the reference's per-run memcpy on this
                    // platform -- see doc/benchmark.md.
                    if (w_begin >= 0 && w_begin + kw <= input_w) {
                        CopyChannels(row + w_begin * w_stride, output, patch);
                    } else {
                        CopyWindowRow(row, output, w_begin, kw, input_w, w_stride, group_channels, pad_value);
                    }
                    output += patch;
                    continue;
                }
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t iw = w_begin + kwi * dw;
                    if (iw >= 0 && iw < input_w) {
                        CopyChannels(row + iw * w_stride, output, group_channels);
                    } else {
                        ZeroChannels(output, group_channels, pad_value);
                    }
                    output += group_channels;
                }
            }
        }
    }
}

}  // namespace

#define DEFINE_IM2COL_SPECIALIZATION(type, kh, kw, sh, sw, impl)                                                 \
    template <>                                                                                                  \
    void spe_im2col_2d_nc<type, kh, kw, sh, sw>(void * data_im, void * data_col, std::array<int64_t, 2> i_size,  \
                                                std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start, \
                                                std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l,     \
                                                int64_t group_channels, int64_t input_channels, void * pad) {    \
        static_assert(sh == sw);                                                                                 \
        impl<type, sw>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, pad_l, group_channels,       \
                       input_channels, pad);                                                                     \
    }

DEFINE_IM2COL_SPECIALIZATION(float, 1, 1, 2, 2, Im2col1x1)
DEFINE_IM2COL_SPECIALIZATION(_spe_fp16_, 1, 1, 2, 2, Im2col1x1)
DEFINE_IM2COL_SPECIALIZATION(float, 3, 3, 2, 2, Im2col3x3)
DEFINE_IM2COL_SPECIALIZATION(_spe_fp16_, 3, 3, 2, 2, Im2col3x3)
DEFINE_IM2COL_SPECIALIZATION(float, 3, 3, 1, 1, Im2col3x3)
DEFINE_IM2COL_SPECIALIZATION(_spe_fp16_, 3, 3, 1, 1, Im2col3x3)

template <>
void spe_im2col_2d_nc<float, 7, 7, 2, 2>(void *                 data_im,
                                         void *                 data_col,
                                         std::array<int64_t, 2> i_size,
                                         std::array<int64_t, 2> i_stride,
                                         std::array<int64_t, 2> o_start,
                                         std::array<int64_t, 2> o_size,
                                         int64_t                pad_t,
                                         int64_t                pad_l,
                                         int64_t                group_channels,
                                         int64_t                input_channels,
                                         void *                 pad) {
    Im2col7x7Stride2<float>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, pad_l, group_channels,
                            input_channels, pad);
}

template <>
void spe_im2col_2d_nc<_spe_fp16_, 7, 7, 2, 2>(void *                 data_im,
                                              void *                 data_col,
                                              std::array<int64_t, 2> i_size,
                                              std::array<int64_t, 2> i_stride,
                                              std::array<int64_t, 2> o_start,
                                              std::array<int64_t, 2> o_size,
                                              int64_t                pad_t,
                                              int64_t                pad_l,
                                              int64_t                group_channels,
                                              int64_t                input_channels,
                                              void *                 pad) {
    Im2col7x7Stride2<_spe_fp16_>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, pad_l, group_channels,
                                 input_channels, pad);
}

#define DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(type, kh, kw, sh, sw)                                            \
    template <>                                                                                                  \
    void spe_im2col_2d_nc<type, kh, kw, sh, sw>(void * data_im, void * data_col, std::array<int64_t, 2> i_size,  \
                                                std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start, \
                                                std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l,     \
                                                int64_t group_channels, int64_t input_channels, void * pad) {    \
        Im2colHorizontalReuse<type, kh, kw, sh, sw>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, \
                                                    pad_l, group_channels, input_channels, pad);                 \
    }

DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(float, 1, 7, 1, 1)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(_spe_fp16_, 1, 7, 1, 1)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(float, 1, 3, 1, 1)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(_spe_fp16_, 1, 3, 1, 1)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(float, 5, 5, 2, 2)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(_spe_fp16_, 5, 5, 2, 2)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(float, 5, 5, 1, 1)
DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION(_spe_fp16_, 5, 5, 1, 1)

#define DEFINE_VERTICAL_IM2COL_SPECIALIZATION(type, kh, kw, sh, sw)                                                   \
    template <>                                                                                                       \
    void spe_im2col_2d_nc<type, kh, kw, sh, sw>(void * data_im, void * data_col, std::array<int64_t, 2> i_size,       \
                                                std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,      \
                                                std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l,          \
                                                int64_t group_channels, int64_t input_channels, void * pad) {         \
        Im2colVerticalReuse<type, kh, kw, sh, sw>(data_im, data_col, i_size, i_stride, o_start, o_size, pad_t, pad_l, \
                                                  group_channels, input_channels, pad);                               \
    }

DEFINE_VERTICAL_IM2COL_SPECIALIZATION(float, 7, 1, 1, 1)
DEFINE_VERTICAL_IM2COL_SPECIALIZATION(_spe_fp16_, 7, 1, 1, 1)
DEFINE_VERTICAL_IM2COL_SPECIALIZATION(float, 3, 1, 1, 1)
DEFINE_VERTICAL_IM2COL_SPECIALIZATION(_spe_fp16_, 3, 1, 1, 1)

#define DEFINE_INT8_IM2COL(KH, KW, SH, SW)                                                                           \
    template <>                                                                                                      \
    void spe_im2col_2d_nc<int8_t, KH, KW, SH, SW>(void * in, void * out, std::array<int64_t, 2> i_size,              \
                                                  std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,   \
                                                  std::array<int64_t, 2> o_size, int64_t pt, int64_t pl, int64_t gc, \
                                                  int64_t ic, void * pad) {                                          \
        Im2colInt8<KH, KW, SH, SW>(in, out, i_size, i_stride, o_start, o_size, pt, pl, gc, ic, pad);                 \
    }
DEFINE_INT8_IM2COL(1, 1, 1, 1)
DEFINE_INT8_IM2COL(1, 1, 2, 2)
DEFINE_INT8_IM2COL(3, 3, 1, 1)
DEFINE_INT8_IM2COL(3, 3, 2, 2)
DEFINE_INT8_IM2COL(5, 5, 1, 1)
DEFINE_INT8_IM2COL(5, 5, 2, 2)
DEFINE_INT8_IM2COL(7, 7, 2, 2)
DEFINE_INT8_IM2COL(1, 3, 1, 1)
DEFINE_INT8_IM2COL(3, 1, 1, 1)
DEFINE_INT8_IM2COL(1, 7, 1, 1)
DEFINE_INT8_IM2COL(7, 1, 1, 1)
#undef DEFINE_INT8_IM2COL

// The runtime-geometry fallback carries no geometry in its template arguments;
// the dtype is the whole instantiation surface. All three dtypes share one
// body -- the vector copies inside are dtype-parameterized.
#define DEFINE_COMMON_IM2COL(type)                                                                                     \
    template <>                                                                                                        \
    void spe_im2col_2d_nc_common<type>(void * data_im, void * data_col, std::array<int64_t, 2> i_size,                 \
                                       std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,                \
                                       std::array<int64_t, 2> o_size, int64_t kh, int64_t kw, int64_t sh, int64_t sw,  \
                                       int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l, int64_t group_channels,   \
                                       int64_t input_channels, void * pad) {                                           \
        Im2colCommon<type>(data_im, data_col, i_size, i_stride, o_start, o_size, kh, kw, sh, sw, dh, dw, pad_t, pad_l, \
                           group_channels, input_channels, pad);                                                       \
    }

DEFINE_COMMON_IM2COL(float)
DEFINE_COMMON_IM2COL(_spe_fp16_)
DEFINE_COMMON_IM2COL(int8_t)
#undef DEFINE_COMMON_IM2COL

#undef DEFINE_VERTICAL_IM2COL_SPECIALIZATION
#undef DEFINE_HORIZONTAL_IM2COL_SPECIALIZATION

#undef DEFINE_IM2COL_SPECIALIZATION

}  // namespace mlir::speir::spekernel_ext::rvv
