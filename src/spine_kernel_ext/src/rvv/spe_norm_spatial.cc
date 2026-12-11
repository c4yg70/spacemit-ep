// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext_common_inner.h"
#include "spe_normalization_rvv_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {
using namespace norm_detail;
using namespace normalization_detail;

template <typename Fn> inline void DispatchContiguous(bool contiguous, Fn && fn) {
    if (contiguous) {
        fn(std::true_type{});
    } else {
        fn(std::false_type{});
    }
}

template <typename Fn> inline void DispatchContiguousPair(bool in_contiguous, bool out_contiguous, Fn && fn) {
    if (in_contiguous && out_contiguous) {
        fn(std::true_type{}, std::true_type{});
    } else if (in_contiguous) {
        fn(std::true_type{}, std::false_type{});
    } else if (out_contiguous) {
        fn(std::false_type{}, std::true_type{});
    } else {
        fn(std::false_type{}, std::false_type{});
    }
}

template <typename T, bool input_contiguous, bool output_contiguous>
void InstanceChannelsImpl(const SpatialArgs & args) {
    using Policy       = NormPolicy<NormKind::kInstance, T>;
    float *      means = args.workspace, *inverse = means + args.channels;
    const auto * gamma = static_cast<const int8_t *>(args.gamma);
    const auto * beta  = static_cast<const int8_t *>(args.beta);
    for (int64_t c = 0; c < args.channels;) {
        const size_t vl  = __riscv_vsetvl_e32m4(args.channels - c);
        auto         sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            sum = __riscv_vfadd_vv_f32m4(
                sum, LoadChannels<T, input_contiguous>(args.input.Row(sp), c, args.input.channel_stride, vl), vl);
        }
        __riscv_vse32_v_f32m4(means + c, sum, vl);
        c += vl;
    }
    for (int64_t c = 0; c < args.channels; ++c) {
        means[c] = Policy::Mean(means[c], args.spatial);
    }
    for (int64_t c = 0; c < args.channels;) {
        const size_t vl     = __riscv_vsetvl_e32m4(args.channels - c);
        const auto   mean   = __riscv_vle32_v_f32m4(means + c, vl);
        auto         square = __riscv_vfmv_v_f_f32m4(0.f, vl);
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const auto value = __riscv_vfsub_vv_f32m4(
                LoadChannels<T, input_contiguous>(args.input.Row(sp), c, args.input.channel_stride, vl), mean, vl);
            square = __riscv_vfadd_vv_f32m4(square, __riscv_vfmul_vv_f32m4(value, value, vl), vl);
        }
        __riscv_vse32_v_f32m4(inverse + c, square, vl);
        c += vl;
    }
    for (int64_t c = 0; c < args.channels; ++c) {
        inverse[c] = Policy::Statistics(means[c], inverse[c], args.spatial, args.epsilon).normalizer;
    }
    for (int64_t c = 0; c < args.channels;) {
        const size_t vl   = __riscv_vsetvl_e32m4(args.channels - c);
        const auto   mean = __riscv_vle32_v_f32m4(means + c, vl), normalizer = __riscv_vle32_v_f32m4(inverse + c, vl);
        const auto   scale = LoadChannels<T, true>(gamma, c, sizeof(T), vl);
        const auto   bias  = beta ? LoadChannels<T, true>(beta, c, sizeof(T), vl) : scale;
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const auto value  = LoadChannels<T, input_contiguous>(args.input.Row(sp), c, args.input.channel_stride, vl);
            const auto result = NormalizeChannels<Policy, T>(value, mean, normalizer, scale, bias, beta != nullptr, vl);
            StoreChannels<T, output_contiguous>(args.output.Row(sp), c, args.output.channel_stride, result, vl);
        }
        c += vl;
    }
}

template <typename T> void InstanceChannels(const SpatialArgs & args) {
    constexpr int64_t elem_bytes = int64_t(sizeof(T));
    DispatchContiguousPair(
        args.input.channel_stride == elem_bytes, args.output.channel_stride == elem_bytes,
        [&](auto in_c, auto out_c) { InstanceChannelsImpl<T, decltype(in_c)::value, decltype(out_c)::value>(args); });
}

// Visit the physically shorter pitch while preserving the complete region.
// A callback's lanes are spatial positions or channels, never new groups.
template <typename T, bool spatial_lanes, bool input_contiguous, typename Fn>
inline void VisitRegion(const SpatialArgs & args, int64_t group, Fn && fn) {
    const auto width = args.channels / args.groups, first = group * width;
    if constexpr (spatial_lanes) {
        for (int64_t c = first; c < first + width; ++c) {
            const int8_t * in_chan = args.input.Row(0) + c * args.input.channel_stride;
            for (int64_t sp = 0; sp < args.spatial;) {
                const size_t vl    = __riscv_vsetvl_e32m4(args.spatial - sp);
                const auto   value = LoadChannels<T, input_contiguous>(in_chan, sp, args.input.row_stride, vl);
                fn(value, vl);
                sp += vl;
            }
        }
    } else {
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const int8_t * in_row = args.input.Row(sp);
            for (int64_t c = first; c < first + width;) {
                const size_t vl    = __riscv_vsetvl_e32m4(first + width - c);
                const auto   value = LoadChannels<T, input_contiguous>(in_row, c, args.input.channel_stride, vl);
                fn(value, vl);
                c += vl;
            }
        }
    }
}

template <NormKind kind, typename T, bool input_precision, bool spatial_lanes, bool input_contiguous>
NormStatistics ComputeRegionStatistics(const SpatialArgs & args, int64_t group) {
    using Policy        = NormPolicy<kind, T, input_precision>;
    const auto   count  = args.spatial * (args.channels / args.groups);
    const size_t max_vl = __riscv_vsetvlmax_e32m4();
    auto         sum = __riscv_vfmv_v_f_f32m4(0.f, max_vl), square = sum;
    VisitRegion<T, spatial_lanes, input_contiguous>(args, group, [&](auto value, size_t vl) {
        sum = __riscv_vfadd_vv_f32m4_tu(sum, sum, value, vl);
        if constexpr (Policy::one_pass_moments) {
            auto product = __riscv_vfmul_vv_f32m4(value, value, vl);
            if constexpr (Policy::round_squares) {
                product = RoundChannels<T>(product, vl);
            }
            square = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
        }
    });
    const float mean = Policy::Mean(ReduceSum(sum), count);
    if constexpr (Policy::centered_variance) {
        VisitRegion<T, spatial_lanes, input_contiguous>(args, group, [&](auto value, size_t vl) {
            const auto centered = __riscv_vfsub_vf_f32m4(value, mean, vl);
            square = __riscv_vfadd_vv_f32m4_tu(square, square, __riscv_vfmul_vv_f32m4(centered, centered, vl), vl);
        });
    }
    return Policy::Statistics(mean, ReduceSum(square), count, args.epsilon);
}

template <NormKind kind,
          typename T,
          bool input_precision,
          bool group_affine,
          bool spatial_lanes,
          bool input_contiguous,
          bool output_contiguous>
void ApplyRegionNorm(const SpatialArgs & args, int64_t group, const NormStatistics & statistics) {
    using Policy        = NormPolicy<kind, T, input_precision>;
    const auto * gamma  = static_cast<const T *>(args.gamma);
    const auto * beta   = static_cast<const T *>(args.beta);
    const auto   width  = args.channels / args.groups;
    const auto   first  = group * width;
    const size_t max_vl = __riscv_vsetvlmax_e32m4();
    const auto   v_mean = __riscv_vfmv_v_f_f32m4(statistics.mean, max_vl);
    const auto   v_norm = __riscv_vfmv_v_f_f32m4(statistics.normalizer, max_vl);
    if constexpr (spatial_lanes) {
        for (int64_t c = first; c < first + width; ++c) {
            const auto     affine   = group_affine ? group : c;
            const auto     v_scale  = __riscv_vfmv_v_f_f32m4(float(gamma[affine]), max_vl);
            const auto     v_bias   = __riscv_vfmv_v_f_f32m4(beta ? float(beta[affine]) : 0.f, max_vl);
            const int8_t * in_chan  = args.input.Row(0) + c * args.input.channel_stride;
            int8_t *       out_chan = args.output.Row(0) + c * args.output.channel_stride;
            for (int64_t sp = 0; sp < args.spatial;) {
                const size_t vl    = __riscv_vsetvl_e32m4(args.spatial - sp);
                const auto   value = LoadChannels<T, input_contiguous>(in_chan, sp, args.input.row_stride, vl);
                const auto   result =
                    NormalizeChannels<Policy, T>(value, v_mean, v_norm, v_scale, v_bias, beta != nullptr, vl);
                StoreChannels<T, output_contiguous>(out_chan, sp, args.output.row_stride, result, vl);
                sp += vl;
            }
        }
    } else {
        const auto v_group_scale = group_affine ? __riscv_vfmv_v_f_f32m4(float(gamma[group]), max_vl) : v_mean;
        const auto v_group_bias =
            group_affine ? __riscv_vfmv_v_f_f32m4(beta ? float(beta[group]) : 0.f, max_vl) : v_mean;
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const int8_t * in_row  = args.input.Row(sp);
            int8_t *       out_row = args.output.Row(sp);
            for (int64_t c = first; c < first + width;) {
                const size_t vl    = __riscv_vsetvl_e32m4(first + width - c);
                const auto   value = LoadChannels<T, input_contiguous>(in_row, c, args.input.channel_stride, vl);
                const auto   scale = group_affine ?
                                         v_group_scale :
                                         LoadChannels<T, true>(static_cast<const int8_t *>(args.gamma), c, sizeof(T), vl);
                const auto   bias =
                    group_affine ?
                          v_group_bias :
                          (beta ? LoadChannels<T, true>(static_cast<const int8_t *>(args.beta), c, sizeof(T), vl) :
                                  scale);
                const auto result =
                    NormalizeChannels<Policy, T>(value, v_mean, v_norm, scale, bias, beta != nullptr, vl);
                StoreChannels<T, output_contiguous>(out_row, c, args.output.channel_stride, result, vl);
                c += vl;
            }
        }
    }
}

template <NormKind kind, typename T, bool input_precision, bool group_affine>
void SpatialRegions(const SpatialArgs & args) {
    constexpr int64_t elem_bytes    = int64_t(sizeof(T));
    const bool        spatial_lanes = args.input.row_stride <= args.input.channel_stride;
    const bool        in_contiguous = (spatial_lanes ? args.input.row_stride : args.input.channel_stride) == elem_bytes;
    const bool out_contiguous = (spatial_lanes ? args.output.row_stride : args.output.channel_stride) == elem_bytes;
    DispatchContiguous(spatial_lanes, [&](auto spatial_tag) {
        constexpr bool kSpatial = decltype(spatial_tag)::value;
        DispatchContiguousPair(in_contiguous, out_contiguous, [&](auto in_c, auto out_c) {
            constexpr bool kInC  = decltype(in_c)::value;
            constexpr bool kOutC = decltype(out_c)::value;
            for (int64_t group = 0; group < args.groups; ++group) {
                const auto statistics = ComputeRegionStatistics<kind, T, input_precision, kSpatial, kInC>(args, group);
                ApplyRegionNorm<kind, T, input_precision, group_affine, kSpatial, kInC, kOutC>(args, group, statistics);
            }
        });
    });
}
}  // namespace

template <typename T>
void spe_batch_norm_spatial(void *        x,
                            int64_t       xo,
                            int64_t       xs,
                            int64_t       xc,
                            const float * alpha,
                            const float * beta,
                            void *        y,
                            int64_t       yo,
                            int64_t       ys,
                            int64_t       yc,
                            int64_t       spatial,
                            int64_t       channels) {
    const BatchNormSpatialArgs args{
        { x, xo, xs, xc },
        { y, yo, ys, yc },
        alpha, beta, spatial, channels
    };
    if (!ValidateBatchNormSpatial<T>(args)) {
        return;
    }
    constexpr int64_t elem_bytes = int64_t(sizeof(T));
    if (args.input.channel_stride == elem_bytes && args.output.channel_stride == elem_bytes) {
        const size_t max_vl = __riscv_vsetvlmax_e32m4();
        if (static_cast<size_t>(args.channels) <= max_vl) {
            const size_t vl      = __riscv_vsetvl_e32m4(args.channels);
            const auto   v_alpha = __riscv_vle32_v_f32m4(args.alpha, vl);
            const auto   v_beta  = __riscv_vle32_v_f32m4(args.beta, vl);
            for (int64_t sp = 0; sp < args.spatial; ++sp) {
                const auto v_in  = LoadChannels<T, true>(args.input.Row(sp), 0, elem_bytes, vl);
                const auto v_out = __riscv_vfmacc_vv_f32m4(v_beta, v_alpha, v_in, vl);
                StoreChannels<T, true>(args.output.Row(sp), 0, elem_bytes, v_out, vl);
            }
            return;
        }
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const auto * in_row  = args.input.Row(sp);
            auto *       out_row = args.output.Row(sp);
            for (int64_t c = 0; c < args.channels;) {
                const size_t vl      = __riscv_vsetvl_e32m4(args.channels - c);
                const auto   v_in    = LoadChannels<T, true>(in_row, c, elem_bytes, vl);
                const auto   v_alpha = __riscv_vle32_v_f32m4(args.alpha + c, vl);
                const auto   v_beta  = __riscv_vle32_v_f32m4(args.beta + c, vl);
                const auto   v_out   = __riscv_vfmacc_vv_f32m4(v_beta, v_alpha, v_in, vl);
                StoreChannels<T, true>(out_row, c, elem_bytes, v_out, vl);
                c += vl;
            }
        }
        return;
    }
    if (args.input.row_stride == elem_bytes && args.output.row_stride == elem_bytes) {
        for (int64_t c = 0; c < args.channels; ++c) {
            const float  a       = args.alpha[c];
            const float  b       = args.beta[c];
            const auto * in_col  = args.input.Row(0) + c * args.input.channel_stride;
            auto *       out_col = args.output.Row(0) + c * args.output.channel_stride;
            for (int64_t sp = 0; sp < args.spatial;) {
                const size_t vl    = __riscv_vsetvl_e32m4(args.spatial - sp);
                const auto   v_in  = LoadChannels<T, true>(in_col, sp, elem_bytes, vl);
                const auto   v_out = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(b, vl), a, v_in, vl);
                StoreChannels<T, true>(out_col, sp, elem_bytes, v_out, vl);
                sp += vl;
            }
        }
        return;
    }
    if (args.input.channel_stride <= args.input.row_stride) {
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            const auto * in_row  = args.input.Row(sp);
            auto *       out_row = args.output.Row(sp);
            for (int64_t c = 0; c < args.channels;) {
                const size_t vl      = __riscv_vsetvl_e32m4(args.channels - c);
                const auto   v_in    = LoadChannels<T, false>(in_row, c, args.input.channel_stride, vl);
                const auto   v_alpha = __riscv_vle32_v_f32m4(args.alpha + c, vl);
                const auto   v_beta  = __riscv_vle32_v_f32m4(args.beta + c, vl);
                const auto   v_out   = __riscv_vfmacc_vv_f32m4(v_beta, v_alpha, v_in, vl);
                StoreChannels<T, false>(out_row, c, args.output.channel_stride, v_out, vl);
                c += vl;
            }
        }
    } else {
        for (int64_t c = 0; c < args.channels; ++c) {
            const float  a       = args.alpha[c];
            const float  b       = args.beta[c];
            const auto * in_col  = args.input.Row(0) + c * args.input.channel_stride;
            auto *       out_col = args.output.Row(0) + c * args.output.channel_stride;
            for (int64_t sp = 0; sp < args.spatial;) {
                const size_t vl    = __riscv_vsetvl_e32m4(args.spatial - sp);
                const auto   v_in  = LoadChannels<T, false>(in_col, sp, args.input.row_stride, vl);
                const auto   v_out = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(b, vl), a, v_in, vl);
                StoreChannels<T, false>(out_col, sp, args.output.row_stride, v_out, vl);
                sp += vl;
            }
        }
    }
}

template <typename T>
void spe_instance_norm_spatial(void *  x,
                               int64_t xo,
                               int64_t xs,
                               int64_t xc,
                               void *  gamma,
                               void *  beta,
                               void *  y,
                               int64_t yo,
                               int64_t ys,
                               int64_t yc,
                               int64_t spatial,
                               int64_t channels,
                               float   epsilon,
                               void *  workspace) {
    SpatialArgs args{
        { x, xo, xs, xc },
        { y, yo, ys, yc },
        gamma,
        beta,
        spatial,
        channels,
        channels,
        epsilon,
        static_cast<float *>(workspace)
    };
    if (!ValidateSpatial<T>(args)) {
        return;
    }
    if (xc < xs) {
        InstanceChannels<T>(args);
    } else {
        SpatialRegions<NormKind::kInstance, T, false, false>(args);
    }
}

template <typename T, bool input_precision, bool group_affine>
void spe_group_norm_spatial(void *  x,
                            int64_t xo,
                            int64_t xs,
                            int64_t xc,
                            void *  gamma,
                            void *  beta,
                            void *  y,
                            int64_t yo,
                            int64_t ys,
                            int64_t yc,
                            int64_t spatial,
                            int64_t channels,
                            int64_t groups,
                            float   epsilon,
                            void *  workspace) {
    SpatialArgs args{
        { x, xo, xs, xc },
        { y, yo, ys, yc },
        gamma,
        beta,
        spatial,
        channels,
        groups,
        epsilon,
        static_cast<float *>(workspace)
    };
    if (ValidateSpatial<T>(args)) {
        SpatialRegions<NormKind::kGroup, T, input_precision, group_affine>(args);
    }
}

#define INSTANTIATE_GROUP(T, P, A)                                                                                    \
    template void spe_group_norm_spatial<T, P, A>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t, \
                                                  int64_t, int64_t, int64_t, int64_t, int64_t, float, void *);
#define INSTANTIATE(T)                                                                                               \
    template void spe_batch_norm_spatial<T>(void *, int64_t, int64_t, int64_t, const float *, const float *, void *, \
                                            int64_t, int64_t, int64_t, int64_t, int64_t);                            \
    template void spe_instance_norm_spatial<T>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t,   \
                                               int64_t, int64_t, int64_t, int64_t, float, void *);                   \
    INSTANTIATE_GROUP(T, false, false)                                                                               \
    INSTANTIATE_GROUP(T, false, true) INSTANTIATE_GROUP(T, true, false) INSTANTIATE_GROUP(T, true, true)
INSTANTIATE(float)
INSTANTIATE(_spe_fp16_)
#undef INSTANTIATE
#undef INSTANTIATE_GROUP
}  // namespace mlir::speir::spekernel_ext::rvv
