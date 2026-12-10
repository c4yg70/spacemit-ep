// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
namespace {
using namespace norm_detail;

template <NormKind kind, typename T, bool input_precision, bool group_affine> void Spatial(const SpatialArgs & args) {
    if (!ValidateSpatial<T>(args)) {
        return;
    }
    using Policy       = NormPolicy<kind, T, input_precision>;
    const auto * gamma = static_cast<const T *>(args.gamma);
    const auto * beta  = static_cast<const T *>(args.beta);
    const auto   width = args.channels / args.groups, count = width * args.spatial;
    for (int64_t group = 0; group < args.groups; ++group) {
        const auto value = [&](int64_t sp, int64_t c) {
            return float(
                *reinterpret_cast<const T *>(args.input.Row(sp) + (group * width + c) * args.input.channel_stride));
        };
        float sum = 0.f, square = 0.f;
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            for (int64_t c = 0; c < width; ++c) {
                const float v = value(sp, c);
                sum += v;
                if constexpr (Policy::one_pass_moments) {
                    square += input_precision ? RoundInput<T>(v * v) : v * v;
                }
            }
        }
        const float mean = Policy::Mean(sum, count);
        if constexpr (Policy::centered_variance) {
            for (int64_t sp = 0; sp < args.spatial; ++sp) {
                for (int64_t c = 0; c < width; ++c) {
                    const float centered = value(sp, c) - mean;
                    square += centered * centered;
                }
            }
        }
        const auto statistics = Policy::Statistics(mean, square, count, args.epsilon);
        for (int64_t sp = 0; sp < args.spatial; ++sp) {
            for (int64_t c = 0; c < width; ++c) {
                const auto  channel = group * width + c, affine = group_affine ? group : channel;
                const float v = NormalizeValue<kind, T, input_precision>(
                    value(sp, c), statistics, float(gamma[affine]), beta ? float(beta[affine]) : 0.f, beta != nullptr);
                *reinterpret_cast<T *>(args.output.Row(sp) + channel * args.output.channel_stride) = T(v);
            }
        }
    }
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
    for (int64_t sp = 0; sp < args.spatial; ++sp) {
        const auto * in_row  = args.input.Row(sp);
        auto *       out_row = args.output.Row(sp);
        for (int64_t c = 0; c < args.channels; ++c) {
            const float value = float(*reinterpret_cast<const T *>(in_row + c * args.input.channel_stride));
            *reinterpret_cast<T *>(out_row + c * args.output.channel_stride) = T(args.alpha[c] * value + args.beta[c]);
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
    Spatial<NormKind::kInstance, T, false, false>({
        { x, xo, xs, xc },
        { y, yo, ys, yc },
        gamma,
        beta,
        spatial,
        channels,
        channels,
        epsilon,
        static_cast<float *>(workspace)
    });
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
    Spatial<NormKind::kGroup, T, input_precision, group_affine>({
        { x, xo, xs, xc },
        { y, yo, ys, yc },
        gamma,
        beta,
        spatial,
        channels,
        groups,
        epsilon,
        static_cast<float *>(workspace)
    });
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
}  // namespace mlir::speir::spekernel_ext::scalar
