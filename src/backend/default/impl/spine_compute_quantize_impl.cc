// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_quantization_encoding.h"
#include "backend/default/impl/spine_pointwise_kernels.h"

namespace spacemit::operator_impl {
namespace {
using core::SpineDType;

class SpineQuantizeDispatch final : public ComputeDispatch {
  public:
    SpineQuantizeDispatch(const OperatorItem &            item,
                          const std::vector<TensorSpec> & inputs,
                          const TensorSpec &              output,
                          const NativeKernelOptions &     options) :
        encoding_(item, inputs, output, options, output.dtype, "pd_op.quantize_linear"),
        division_(detail::QuantizeDivisionDtype(item)) {
        if ((encoding_.InputType() != SpineDType::kFloat32 && encoding_.InputType() != SpineDType::kFloat16) ||
            (output.dtype != SpineDType::kInt8 && output.dtype != SpineDType::kUInt8)) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported Quantize data dtype");
        }
        kernel_ = detail::SelectQuantize2D(options.arch, encoding_.InputType(), output.dtype, division_);
        if (!kernel_) {
            SPINE_THROW_INVALID_ARGUMENT("Quantize kernel is unavailable");
        }
        encoding_.ValidateScales(item, [&](float scale) {
            if (division_ == SpineDType::kFloat16) {
                const float half_scale = static_cast<float>(static_cast<_spe_fp16_>(scale));
                return std::isfinite(half_scale) && half_scale > 0;
            }
            return division_ == SpineDType::kFloat32 || std::isfinite(1.0f / scale);
        });
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "quantize"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        SPINE_EXPECT(detail::QuantizeDivisionDtype(item) == division_,
                     "Quantize redispatch cannot change division dtype");
        encoding_.Schedule(item, inputs, output, options);
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, encoding_.Workers());
        const int64_t begin = detail::PartitionStart(encoding_.Count(), worker_id, worker_num),
                      end   = detail::PartitionStart(encoding_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        void * output = detail::BufferData(outputs[0]);
        encoding_.ValidateBindings(inputs, output, bindings_validated_);
        for (int64_t pos = begin; pos < end;) {
            const int64_t channel    = encoding_.Channel(pos);
            const auto    rectangle  = encoding_.Segment(pos, end);
            float         scale      = encoding_.ReadScale(detail::BufferData(inputs[1]), channel);
            const int32_t zero_point = encoding_.ReadZeroPoint(inputs, channel);
            kernel_(detail::BufferData(inputs[0]), rectangle.input_offset, rectangle.input_pitch, output,
                    rectangle.output_offset, rectangle.output_pitch, rectangle.rows, rectangle.columns, scale,
                    zero_point);
            pos += rectangle.Count();
        }
    }

  private:
    detail::QuantizationEncoding encoding_;
    const SpineDType             division_;
    detail::Quantize2DFunction   kernel_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateQuantizeDispatch(const OperatorItem &            item,
                                                        const std::vector<TensorSpec> & inputs,
                                                        const TensorSpec &              output,
                                                        const NativeKernelOptions &     options) {
    return std::make_unique<SpineQuantizeDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
