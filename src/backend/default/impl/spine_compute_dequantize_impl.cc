// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_quantization_encoding.h"
#include "backend/default/impl/spine_pointwise_kernels.h"

namespace spacemit::operator_impl {
namespace {
using core::SpineDType;

class SpineDequantizeDispatch final : public ComputeDispatch {
  public:
    SpineDequantizeDispatch(const OperatorItem &            item,
                            const std::vector<TensorSpec> & inputs,
                            const TensorSpec &              output,
                            const NativeKernelOptions &     options) :
        encoding_(item,
                  inputs,
                  output,
                  options,
                  inputs.empty() ? SpineDType::kInt8 : inputs[0].dtype,
                  "pd_op.dequantize_linear") {
        const auto integer = encoding_.IntegerType();
        if ((integer != SpineDType::kInt8 && integer != SpineDType::kUInt8 && integer != SpineDType::kInt16 &&
             integer != SpineDType::kInt32) ||
            (output.dtype != SpineDType::kFloat32 && output.dtype != SpineDType::kFloat16)) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported Dequantize data dtype");
        }
        kernel_ = detail::SelectDequantize2D(options.arch, integer, output.dtype);
        if (!kernel_) {
            SPINE_THROW_INVALID_ARGUMENT("Dequantize kernel is unavailable");
        }
        encoding_.ValidateScales(item, [](float) { return true; });
    }

    std::string_view Name() const override { return "dequantize"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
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
    detail::Dequantize2DFunction kernel_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateDequantizeDispatch(const OperatorItem &            item,
                                                          const std::vector<TensorSpec> & inputs,
                                                          const TensorSpec &              output,
                                                          const NativeKernelOptions &     options) {
    return std::make_unique<SpineDequantizeDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
