// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_normalization_rvv_utils.h"
#include <cassert>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {
using namespace norm_detail;
using namespace normalization_detail;

template <NormKind kind, typename InT, typename OutT, bool input_precision = false> struct NormRows {
    using Policy = NormPolicy<kind, InT, input_precision>;

    template <bool input_contiguous, bool output_contiguous> static void RunRows(const NormArgs & args) {
        const size_t max_vl = __riscv_vsetvlmax_e32m4();
        for (int64_t row = 0; row < args.n; ++row) {
            const auto * input  = args.input.Row(row);
            auto *       output = args.output.Row(row);
            const auto   value  = [&](int64_t index, size_t vl) {
                auto v = LoadChannels<InT, input_contiguous>(input, index, args.input.channel_stride, vl);
                if constexpr (Policy::skip_input) {
                    if (args.skip) {
                        v = __riscv_vfadd_vv_f32m4(
                            v,
                            LoadChannels<InT, true>(static_cast<const int8_t *>(args.skip) + row * args.c * sizeof(InT),
                                                       index, sizeof(InT), vl),
                            vl);
                    }
                    if (args.pre_bias) {
                        v = __riscv_vfadd_vv_f32m4(
                            v,
                            LoadChannels<InT, true>(static_cast<const int8_t *>(args.pre_bias), index, sizeof(InT), vl),
                            vl);
                    }
                }
                return v;
            };
            float sum_value = 0.f;
            auto  square    = __riscv_vfmv_v_f_f32m4(0.f, max_vl);
            if constexpr (Policy::need_mean) {
                auto sum = __riscv_vfmv_v_f_f32m4(0.f, max_vl);
                for (int64_t i = 0; i < args.c;) {
                    const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                    const auto   v  = value(i, vl);
                    sum             = __riscv_vfadd_vv_f32m4_tu(sum, sum, v, vl);
                    if constexpr (Policy::one_pass_moments) {
                        auto product = __riscv_vfmul_vv_f32m4(v, v, vl);
                        if constexpr (Policy::round_squares) {
                            product = RoundChannels<InT>(product, vl);
                        }
                        square = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
                    }
                    i += vl;
                }
                sum_value = ReduceSum(sum);
            }
            const float mean = Policy::Mean(sum_value, args.c);
            if constexpr (!Policy::one_pass_moments) {
                for (int64_t i = 0; i < args.c;) {
                    const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                    auto         v  = value(i, vl);
                    if constexpr (Policy::centered_variance) {
                        v = __riscv_vfsub_vf_f32m4(v, mean, vl);
                    }
                    auto product = __riscv_vfmul_vv_f32m4(v, v, vl);
                    if constexpr (Policy::round_squares) {
                        product = RoundChannels<InT>(product, vl);
                    }
                    square = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
                    i += vl;
                }
            }
            const auto statistics = Policy::Statistics(mean, ReduceSum(square), args.c, args.epsilon);
            if constexpr (kind == NormKind::kSimplified || kind == NormKind::kSkipSimplified) {
                if (args.inverse) {
                    args.inverse[row] = statistics.normalizer;
                }
            }
            if constexpr (Policy::skip_input) {
                if (args.mean) {
                    args.mean[row] = 0.f;
                }
            }
            const auto v_mean = __riscv_vfmv_v_f_f32m4(statistics.mean, max_vl);
            const auto v_norm = __riscv_vfmv_v_f_f32m4(statistics.normalizer, max_vl);
            for (int64_t i = 0; i < args.c;) {
                const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                auto         v  = value(i, vl);
                if constexpr (Policy::skip_input) {
                    if (args.residual) {
                        StoreChannels<InT, true>(static_cast<int8_t *>(args.residual) + row * args.c * sizeof(InT), i,
                                                 sizeof(InT), v, vl);
                    }
                }
                const auto gamma =
                    LoadChannels<OutT, true>(static_cast<const int8_t *>(args.gamma), i, sizeof(OutT), vl);
                const auto beta =
                    args.beta ? LoadChannels<OutT, true>(static_cast<const int8_t *>(args.beta), i, sizeof(OutT), vl) :
                                gamma;
                v = NormalizeChannels<Policy, InT>(v, v_mean, v_norm, gamma, beta, args.beta != nullptr, vl);
                StoreChannels<OutT, output_contiguous>(output, i, args.output.channel_stride, v, vl);
                i += vl;
            }
        }
    }

    static void Run(const NormArgs & args) {
        if (args.n <= 0 || args.c <= 0) {
            return;
        }
        const bool in_c  = args.input.channel_stride == int64_t(sizeof(InT));
        const bool out_c = args.output.channel_stride == int64_t(sizeof(OutT));
        if (in_c && out_c) {
            RunRows<true, true>(args);
        } else if (in_c) {
            RunRows<true, false>(args);
        } else if (out_c) {
            RunRows<false, true>(args);
        } else {
            RunRows<false, false>(args);
        }
    }
};

// Retain upstream LayerNorm's paired rows, shared affine loads and FMA moments.
// Upstream: 5ce9685179bc325595fd58266c26eee0b32dae00,
// src/rvv/asm/spe_layernorm_nc_inner_kernel.h (f32/f16 1row and 2row).
template <typename T, bool input_contiguous, bool output_contiguous, bool pair>
void LayerRows(const NormArgs & args, int64_t row) {
    using Policy         = NormPolicy<NormKind::kLayer, T>;
    const auto * input   = args.input.Row(row);
    auto *       output  = args.output.Row(row);
    const size_t max_vl  = __riscv_vsetvlmax_e32m4();
    auto         sum0    = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
    auto         square0 = sum0;
    auto         sum1    = sum0;
    auto         square1 = sum0;
    for (int64_t ci = 0; ci < args.c;) {
        const size_t vl = __riscv_vsetvl_e32m4(args.c - ci);
        const auto   x0 = LoadChannels<T, input_contiguous>(input, ci, args.input.channel_stride, vl);
        sum0            = __riscv_vfadd_vv_f32m4_tu(sum0, sum0, x0, vl);
        square0         = __riscv_vfmacc_vv_f32m4_tu(square0, x0, x0, vl);
        if constexpr (pair) {
            const auto x1 =
                LoadChannels<T, input_contiguous>(input + args.input.row_stride, ci, args.input.channel_stride, vl);
            sum1    = __riscv_vfadd_vv_f32m4_tu(sum1, sum1, x1, vl);
            square1 = __riscv_vfmacc_vv_f32m4_tu(square1, x1, x1, vl);
        }
        ci += vl;
    }
    const auto statistics0 =
        Policy::Statistics(Policy::Mean(ReduceSum(sum0), args.c), ReduceSum(square0), args.c, args.epsilon);
    NormStatistics statistics1{};
    if constexpr (pair) {
        statistics1 =
            Policy::Statistics(Policy::Mean(ReduceSum(sum1), args.c), ReduceSum(square1), args.c, args.epsilon);
    }
    for (int64_t ci = 0; ci < args.c;) {
        const size_t vl    = __riscv_vsetvl_e32m4(args.c - ci);
        const auto   scale = LoadChannels<T, true>(static_cast<const int8_t *>(args.gamma), ci, sizeof(T), vl);
        auto         y0    = LoadChannels<T, input_contiguous>(input, ci, args.input.channel_stride, vl);
        y0                 = __riscv_vfsub_vf_f32m4(y0, statistics0.mean, vl);
        y0                 = __riscv_vfmul_vf_f32m4(y0, statistics0.normalizer, vl);
        y0                 = __riscv_vfmul_vv_f32m4(y0, scale, vl);
        auto y1            = y0;
        if constexpr (pair) {
            y1 = LoadChannels<T, input_contiguous>(input + args.input.row_stride, ci, args.input.channel_stride, vl);
            y1 = __riscv_vfsub_vf_f32m4(y1, statistics1.mean, vl);
            y1 = __riscv_vfmul_vf_f32m4(y1, statistics1.normalizer, vl);
            y1 = __riscv_vfmul_vv_f32m4(y1, scale, vl);
        }
        if (args.beta) {
            const auto bias = LoadChannels<T, true>(static_cast<const int8_t *>(args.beta), ci, sizeof(T), vl);
            y0              = __riscv_vfadd_vv_f32m4(y0, bias, vl);
            if constexpr (pair) {
                y1 = __riscv_vfadd_vv_f32m4(y1, bias, vl);
            }
        }
        StoreChannels<T, output_contiguous>(output, ci, args.output.channel_stride, y0, vl);
        if constexpr (pair) {
            StoreChannels<T, output_contiguous>(output + args.output.row_stride, ci, args.output.channel_stride, y1,
                                                vl);
        }
        ci += vl;
    }
}

template <typename T> struct NormRows<NormKind::kLayer, T, T, false> {
    template <bool input_contiguous, bool output_contiguous> static void RunRows(const NormArgs & args) {
        int64_t row = 0;
        for (; row + 1 < args.n; row += 2) {
            LayerRows<T, input_contiguous, output_contiguous, true>(args, row);
        }
        if (row < args.n) {
            LayerRows<T, input_contiguous, output_contiguous, false>(args, row);
        }
    }

    static void Run(const NormArgs & args) {
        // C=1 retains upstream scalar arithmetic, including epsilon=0 -> NaN.
        if (args.c == 1) {
            scalar::spe_layernorm_nc<T>(args.input.data, args.input.offset, args.input.row_stride,
                                        args.input.channel_stride, const_cast<void *>(args.gamma), 0,
                                        const_cast<void *>(args.beta), 0, args.output.data, args.output.offset,
                                        args.output.row_stride, args.output.channel_stride, args.n, args.c,
                                        args.epsilon, nullptr);
            return;
        }
        if (args.input.channel_stride == sizeof(T)) {
            if (args.output.channel_stride == sizeof(T)) {
                RunRows<true, true>(args);
            } else {
                RunRows<true, false>(args);
            }
        } else {
            if (args.output.channel_stride == sizeof(T)) {
                RunRows<false, true>(args);
            } else {
                RunRows<false, false>(args);
            }
        }
    }
};
}  // namespace

template <typename in_type>
void spe_layernorm_nc(void *  in,
                      int64_t in_offset,
                      int64_t in_row_stride,
                      int64_t in_chan_stride,
                      void *  gamma,
                      int64_t gamma_offset,
                      void *  beta,
                      int64_t beta_offset,
                      void *  out,
                      int64_t out_offset,
                      int64_t out_row_stride,
                      int64_t out_chan_stride,
                      int64_t n,
                      int64_t c,
                      float   epsilon,
                      void *  workspace) {
    (void) workspace;
    static_assert(std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>);
    assert(n > 0 && c > 0);
    assert(epsilon >= 0.f);
    assert(in_chan_stride > 0 && out_chan_stride > 0);
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.gamma = static_cast<const int8_t *>(gamma) + gamma_offset;
    args.beta  = beta ? static_cast<const int8_t *>(beta) + beta_offset : nullptr;
    NormRows<NormKind::kLayer, in_type, in_type>::Run(args);
}

template <typename InT, typename OutT>
void spe_rms_norm_nc(void *  in,
                     int64_t in_offset,
                     int64_t in_row_stride,
                     int64_t in_chan_stride,
                     void *  gamma,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_row_stride,
                     int64_t out_chan_stride,
                     int64_t n,
                     int64_t c,
                     float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    NormRows<NormKind::kRms, InT, OutT>::Run(args);
}

template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(void *  in,
                                  int64_t in_offset,
                                  int64_t in_row_stride,
                                  int64_t in_chan_stride,
                                  void *  gamma,
                                  void *  out,
                                  int64_t out_offset,
                                  int64_t out_row_stride,
                                  int64_t out_chan_stride,
                                  float * inverse,
                                  int64_t n,
                                  int64_t c,
                                  float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse = inverse;
    NormRows<NormKind::kSimplified, InT, OutT>::Run(args);
}

template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(void *  in,
                                       int64_t in_offset,
                                       int64_t in_row_stride,
                                       int64_t in_chan_stride,
                                       void *  gamma,
                                       void *  skip,
                                       void *  pre_bias,
                                       void *  out,
                                       int64_t out_offset,
                                       int64_t out_row_stride,
                                       int64_t out_chan_stride,
                                       void *  residual,
                                       float * mean,
                                       float * inverse,
                                       int64_t n,
                                       int64_t c,
                                       float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse  = inverse;
    args.skip     = skip;
    args.pre_bias = pre_bias;
    args.residual = residual;
    args.mean     = mean;
    NormRows<NormKind::kSkipSimplified, InT, OutT>::Run(args);
}

template <typename T>
void spe_instance_norm_nc(void *  in,
                          int64_t in_offset,
                          int64_t in_row_stride,
                          int64_t in_chan_stride,
                          void *  gamma,
                          void *  beta,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_row_stride,
                          int64_t out_chan_stride,
                          int64_t n,
                          int64_t c,
                          float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.beta = beta;
    NormRows<NormKind::kInstance, T, T>::Run(args);
}

template <typename T, bool input_precision>
void spe_group_norm_nc(void *  in,
                       int64_t in_offset,
                       int64_t in_row_stride,
                       int64_t in_chan_stride,
                       void *  gamma,
                       void *  beta,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_row_stride,
                       int64_t out_chan_stride,
                       int64_t n,
                       int64_t c,
                       float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.beta = beta;
    NormRows<NormKind::kGroup, T, T, input_precision>::Run(args);
}

#define INSTANTIATE_NORM_PAIR(InT, OutT)                                                                              \
    template void spe_rms_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, int64_t,     \
                                             int64_t, int64_t, int64_t, float);                                       \
    template void spe_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, \
                                                          int64_t, int64_t, float *, int64_t, int64_t, float);        \
    template void spe_skip_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *,     \
                                                               void *, void *, int64_t, int64_t, int64_t, void *,     \
                                                               float *, float *, int64_t, int64_t, float);

INSTANTIATE_NORM_PAIR(float, float)
INSTANTIATE_NORM_PAIR(float, _spe_fp16_)
INSTANTIATE_NORM_PAIR(_spe_fp16_, float)
INSTANTIATE_NORM_PAIR(_spe_fp16_, _spe_fp16_)

#undef INSTANTIATE_NORM_PAIR

#define INSTANTIATE_NORM_TYPE(T)                                                                                       \
    template void spe_layernorm_nc<T>(void *, int64_t, int64_t, int64_t, void *, int64_t, void *, int64_t, void *,     \
                                      int64_t, int64_t, int64_t, int64_t, int64_t, float, void *);                     \
    template void spe_instance_norm_nc<T>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t, int64_t, \
                                          int64_t, int64_t, int64_t, float);                                           \
    template void spe_group_norm_nc<T, false>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t,      \
                                              int64_t, int64_t, int64_t, int64_t, float);                              \
    template void spe_group_norm_nc<T, true>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t,       \
                                             int64_t, int64_t, int64_t, int64_t, float);

INSTANTIATE_NORM_TYPE(float)
INSTANTIATE_NORM_TYPE(_spe_fp16_)

#undef INSTANTIATE_NORM_TYPE

}  // namespace mlir::speir::spekernel_ext::rvv
