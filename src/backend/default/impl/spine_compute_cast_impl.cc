// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_view.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {

namespace {
class SpineCastDispatch final : public ComputeDispatch {
  public:
    SpineCastDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        arch_(options.arch) {
        ValidateDataSlots(item, 1);
        if (inputs.size() != 1) {
            SPINE_THROW_INVALID_ARGUMENT("Default Cast requires one input");
        }
        input_dtype_  = inputs[0].dtype;
        output_dtype_ = output.dtype;
        function_     = detail::SelectCast2D(arch_, input_dtype_, output_dtype_);
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default Cast SPE conversion kernel unavailable");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "cast"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateDataSlots(item, 1);
        detail::ValidateOptions(options);
        if (inputs.size() != 1 || inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("Default Cast requires matching input/output shapes");
        }
        if (inputs[0].dtype != input_dtype_ || output.dtype != output_dtype_ || options.arch != arch_) {
            SPINE_THROW_INVALID_ARGUMENT("Default Cast redispatch changes kernel identity");
        }
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_bytes_   = core::DTypeBytes(input_dtype_);
        output_bytes_  = core::DTypeBytes(output_dtype_);
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        count_         = detail::Product(output.shape);
        workers_       = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto begin = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(outputs[0]) ||
            detail::BufferData(inputs[0]) == detail::BufferData(outputs[0])) {
            SPINE_THROW_INVALID_ARGUMENT("Default Cast requires distinct non-null input/output bindings");
        }
        input_layout_.ValidateBase(detail::BufferData(inputs[0]));
        output_layout_.ValidateBase(detail::BufferData(outputs[0]));
        SPINE_EXPECT(bindings_validated_ || !LayoutsOverlap(detail::BufferData(inputs[0]), input_layout_.span,
                                                            detail::BufferData(outputs[0]), output_layout_.span),
                     "Default Cast input/output ranges must not overlap");
        for (auto pos = begin; pos < end;) {
            const auto length = std::min(input_layout_.Run(pos, end), output_layout_.Run(pos, end));
            detail::CallUnary2D(
                function_, { detail::BufferData(inputs[0]), input_layout_.Offset(pos), length * input_bytes_ },
                { detail::BufferData(outputs[0]), output_layout_.Offset(pos), length * output_bytes_ }, 1, length);
            pos += length;
        }
    }

  private:
    TensorLayout           input_layout_, output_layout_;
    detail::Cast2DFunction function_{ nullptr };
    DLDataType             input_dtype_{ core::dtype::kFloat32 }, output_dtype_{ core::dtype::kFloat16 };
    uint64_t               arch_{ 0 };
    int64_t                input_bytes_{ 0 }, output_bytes_{ 0 }, count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateCastDispatch(const OperatorItem &                 item,
                                                    const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) {
    return std::make_unique<SpineCastDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
