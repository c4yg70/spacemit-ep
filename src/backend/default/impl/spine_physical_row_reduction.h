// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "spine_kernel_ext/src/spe_quantization_utils.h"

namespace spacemit::operator_impl::detail {
// Global pooling and SE share one bounded physical-row reduction. Never cast
// or requantize partial sums: finalize only after the complete spatial domain.
class PhysicalRowReduction {
  public:
    void Initialize(core::SpineDType dtype, uint64_t arch, core::SpineDType output = core::SpineDType::kUndefined) {
        dtype_  = dtype;
        output_ = output == core::SpineDType::kUndefined ? dtype : output;
        SPINE_EXPECT(output_ == dtype || (dtype == core::SpineDType::kInt8 && output_ == core::SpineDType::kFloat16),
                     "unsupported physical reduction output dtype");
        if (dtype != core::SpineDType::kInt8) {
            if (dtype == core::SpineDType::kFloat16) {
                decode_ = SelectCast2D(arch, dtype, core::SpineDType::kFloat32);
                encode_ = SelectCast2D(arch, core::SpineDType::kFloat32, dtype);
            }
            add_ = SelectBinary2D(arch, core::SpineDType::kFloat32, mlir::speir::spekernel::spe_binary_op::ADD);
            SPINE_EXPECT((dtype == core::SpineDType::kFloat32 || (decode_ && encode_)) && add_,
                         "physical reduction conversion kernels unavailable");
        }
    }

    static int64_t WorkspaceBytes(int64_t channels) { return Align(Multiply(channels, 8)); }

    void Run(void *               data,
             const TensorLayout & layout,
             int64_t              batch,
             int64_t              spatial,
             int64_t              channels,
             int64_t              first,
             int64_t              count,
             bool                 average,
             void *               output,
             void *               scratch,
             float                input_scale  = 1,
             int32_t              input_zero   = 0,
             float                output_scale = 1,
             int32_t              output_zero  = 0) const {
        SPINE_EXPECT(spatial > 0 && count > 0 && spatial <= INT64_MAX / 255, "physical reduction geometry overflow");
        if (dtype_ == core::SpineDType::kInt8) {
            auto * sums = static_cast<int64_t *>(scratch);
            std::fill(sums, sums + count, 0);
            for (int64_t row = 0; row < spatial; ++row) {
                const auto * source =
                    static_cast<const int8_t *>(data) + layout.Offset((batch * spatial + row) * channels + first);
                for (int64_t c = 0; c < count; ++c) {
                    sums[c] = average ? sums[c] + source[c] : row ? std::max(sums[c], int64_t(source[c])) : source[c];
                }
            }
            const auto params = mlir::speir::spekernel_ext::PrepareQuantizedAverage(spatial, spatial, input_scale,
                                                                                    input_zero, output_scale);
            for (int64_t c = 0; c < count; ++c) {
                if (output_ == core::SpineDType::kFloat16) {
                    // Quantized SE narrows only the complete dequantized mean,
                    // never individual pitched-row partial sums.
                    static_cast<_spe_fp16_ *>(output)[c] =
                        _spe_fp16_(average ? float(sums[c] - params.colsum) * params.scale :
                                             float(sums[c] - input_zero) * input_scale);
                } else {
                    static_cast<int8_t *>(output)[c] =
                        average ? mlir::speir::spekernel_ext::QuantizeInt8(
                                      float(sums[c] - params.colsum) * params.scale, output_zero) :
                                  static_cast<int8_t>(sums[c]);
                }
            }
            return;
        }
        auto * accumulated = static_cast<float *>(scratch);
        auto * converted   = accumulated + count;
        std::fill(accumulated, accumulated + count, 0.f);
        for (int64_t row = 0; row < spatial; ++row) {
            const auto offset = layout.Offset((batch * spatial + row) * channels + first);
            if (dtype_ == core::SpineDType::kFloat32) {
                spe_memcpy(converted, static_cast<const uint8_t *>(data) + offset, count * sizeof(float));
            } else {
                decode_(data, offset, count * layout.element_bytes, converted, 0, count * sizeof(float), 1, count);
            }
            if (average) {
                add_(accumulated, 0, count * 4, converted, 0, count * 4, accumulated, 0, count * 4, 1, count, 1, count);
            } else {
                for (int64_t c = 0; c < count; ++c) {
                    accumulated[c] = row ? std::fmax(accumulated[c], converted[c]) : converted[c];
                }
            }
        }
        if (average) {
            for (int64_t c = 0; c < count; ++c) {
                accumulated[c] /= float(spatial);
            }
        }
        if (dtype_ == core::SpineDType::kFloat32) {
            spe_memcpy(output, accumulated, count * sizeof(float));
        } else {
            encode_(accumulated, 0, count * sizeof(float), output, 0, count * layout.element_bytes, 1, count);
        }
    }

  private:
    core::SpineDType dtype_{ core::SpineDType::kFloat32 }, output_{ core::SpineDType::kFloat32 };
    Cast2DFunction   decode_{ nullptr }, encode_{ nullptr };
    Binary2DFunction add_{ nullptr };
};
}  // namespace spacemit::operator_impl::detail
