// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/spine_unary_utils.h"

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
class SpineUnaryDispatch final : public ComputeDispatch {
  public:
    SpineUnaryDispatch(const OperatorItem &                 item,
                       const std::vector<SpineTensorInfo> & inputs,
                       const SpineTensorInfo &              output,
                       const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        arch_(options.arch) {
        ValidateMetadata(item, inputs, output);
        config_   = detail::UnaryConfig(item, false);
        dtype_    = inputs[0].dtype;
        function_ = detail::SelectUnary2D(arch_, dtype_, config_.op);
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default unary kernel unavailable: {}", kind_);
        }
        bytes_ = core::DTypeBytes(dtype_);
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "unary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateMetadata(item, inputs, output);
        if (item.OpType() != kind_ || options.arch != arch_ || inputs[0].dtype != dtype_) {
            SPINE_THROW_INVALID_ARGUMENT("Default unary redispatch cannot change its kernel or constant contract");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        staging_.Prepare(dtype_, options);
        count_   = TensorBytes(output) / bytes_;
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing unary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, dtype_);
        }
        auto config = config_;
        for (auto pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            staging_.ComputeUnary(function_, rectangle, input, output, context, &config);
            pos += rectangle.Count();
        }
    }

  private:
    void ValidateMetadata(const OperatorItem &                 item,
                          const std::vector<SpineTensorInfo> & inputs,
                          const SpineTensorInfo &              output) const {
        if (inputs.empty() || !item.HasInput(0) || inputs[0].dtype != output.dtype || inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("Default unary output metadata mismatch");
        }
        ValidateDataSlots(item, 1);
    }

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseTcmStaging staging_;
    const std::string           kind_;
    const uint64_t              arch_;
    sk::spe_unary_config        config_{};
    detail::Unary2DFunction     function_{ nullptr };
    DLDataType                  dtype_{ core::dtype::kFloat32 };
    int64_t                     bytes_{ 0 }, count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateUnaryDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const SpineTensorInfo &              output,
                                                     const NativeKernelOptions &          options) {
    return std::make_unique<SpineUnaryDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
