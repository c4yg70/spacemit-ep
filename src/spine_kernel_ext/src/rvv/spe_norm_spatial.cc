// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext_common_inner.h"
#include "spe_normalization_rvv_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {
using namespace norm_detail;
using namespace normalization_detail;

template <typename T> void InstanceChannels(const SpatialArgs & args) {
    using Policy       = NormPolicy<NormKind::kInstance, T>;
    float *      means = args.workspace, *inverse = means + args.channels;
    const auto * gamma = static_cast<const int8_t *>(args.gamma);
    const auto * beta  = static_cast<const int8_t *>(args.beta);
    for (int64_t c = 0; c < args.channels;) {
        const size_t vl  = __riscv_vsetvl_e32m4(args.channels - c);
        auto         sum = __riscv_vfmv_v_f_f32m4(0.f, vl);
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            sum = __riscv_vfadd_vv_f32m4(
                sum, LoadChannels<T, false>(args.input.Row(sp), c, args.input.channel_stride, vl), vl);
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
                LoadChannels<T, false>(args.input.Row(sp), c, args.input.channel_stride, vl), mean, vl);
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
            const auto value  = LoadChannels<T, false>(args.input.Row(sp), c, args.input.channel_stride, vl);
            const auto result = NormalizeChannels<Policy, T>(value, mean, normalizer, scale, bias, beta != nullptr, vl);
            StoreChannels<T, false>(args.output.Row(sp), c, args.output.channel_stride, result, vl);
        }
        c += vl;
    }
}

// Visit the physically shorter pitch while preserving the complete region.
// A callback's lanes are spatial positions or channels, never new groups.
template <typename T, typename Fn> void VisitRegion(const SpatialArgs & args, int64_t group, Fn && fn) {
    const auto width = args.channels / args.groups, first = group * width;
    if (args.input.row_stride <= args.input.channel_stride) {
        for (int64_t c = first; c < first + width; ++c) {
            for (int64_t sp = 0; sp < args.spatial;) {
                const size_t vl    = __riscv_vsetvl_e32m4(args.spatial - sp);
                const auto   value = LoadChannels<T, false>(args.input.Row(sp) + c * args.input.channel_stride, 0,
                                                            args.input.row_stride, vl);
                fn(value, sp, c, false, vl);
                sp += vl;
            }
        }
    } else {
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            for (int64_t c = first; c < first + width;) {
                const size_t vl    = __riscv_vsetvl_e32m4(first + width - c);
                const auto   value = LoadChannels<T, false>(args.input.Row(sp), c, args.input.channel_stride, vl);
                fn(value, sp, c, true, vl);
                c += vl;
            }
        }
    }
}

template <NormKind kind, typename T, bool input_precision, bool group_affine>
void SpatialRegions(const SpatialArgs & args) {
    using Policy        = NormPolicy<kind, T, input_precision>;
    const auto * gamma  = static_cast<const T *>(args.gamma);
    const auto * beta   = static_cast<const T *>(args.beta);
    const auto   count  = args.spatial * (args.channels / args.groups);
    const size_t max_vl = __riscv_vsetvlmax_e32m4();
    for (int64_t group = 0; group < args.groups; ++group) {
        auto sum = __riscv_vfmv_v_f_f32m4(0.f, max_vl), square = sum;
        VisitRegion<T>(args, group, [&](auto value, int64_t, int64_t, bool, size_t vl) {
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
            VisitRegion<T>(args, group, [&](auto value, int64_t, int64_t, bool, size_t vl) {
                const auto centered = __riscv_vfsub_vf_f32m4(value, mean, vl);
                square = __riscv_vfadd_vv_f32m4_tu(square, square, __riscv_vfmul_vv_f32m4(centered, centered, vl), vl);
            });
        }
        const auto statistics = Policy::Statistics(mean, ReduceSum(square), count, args.epsilon);
        VisitRegion<T>(args, group, [&](auto value, int64_t sp, int64_t c, bool channel_lanes, size_t vl) {
            const auto affine = group_affine ? group : c;
            auto       scale  = __riscv_vfmv_v_f_f32m4(float(gamma[affine]), vl);
            auto       bias   = __riscv_vfmv_v_f_f32m4(beta ? float(beta[affine]) : 0.f, vl);
            if (channel_lanes && !group_affine) {
                scale = LoadChannels<T, true>(static_cast<const int8_t *>(args.gamma), c, sizeof(T), vl);
                if (beta) {
                    bias = LoadChannels<T, true>(static_cast<const int8_t *>(args.beta), c, sizeof(T), vl);
                }
            }
            const auto result = NormalizeChannels<Policy, T>(value, __riscv_vfmv_v_f_f32m4(statistics.mean, vl),
                                                             __riscv_vfmv_v_f_f32m4(statistics.normalizer, vl), scale,
                                                             bias, beta != nullptr, vl);
            StoreChannels<T, false>(args.output.Row(sp) + c * args.output.channel_stride, 0,
                                    channel_lanes ? args.output.channel_stride : args.output.row_stride, result, vl);
        });
    }
}
}  // namespace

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
#define INSTANTIATE(T)                                                                                             \
    template void spe_instance_norm_spatial<T>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t, \
                                               int64_t, int64_t, int64_t, int64_t, float, void *);                 \
    INSTANTIATE_GROUP(T, false, false)                                                                             \
    INSTANTIATE_GROUP(T, false, true) INSTANTIATE_GROUP(T, true, false) INSTANTIATE_GROUP(T, true, true)
INSTANTIATE(float)
INSTANTIATE(_spe_fp16_)
#undef INSTANTIATE
#undef INSTANTIATE_GROUP
}  // namespace mlir::speir::spekernel_ext::rvv
