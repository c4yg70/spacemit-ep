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
        config_       = detail::UnaryConfig(item, false);
        clip_         = kind_ == "pd_op.clip";
        min_input_    = clip_ && item.HasInput(1);
        max_input_    = clip_ && item.HasInput(2);
        constant_min_ = min_input_ && item.IsConstantInput(1);
        constant_max_ = max_input_ && item.IsConstantInput(2);
        dtype_        = inputs[0].dtype;
        if (constant_min_) {
            config_.parameters.Clip.minimum = ReadBound(item.GetInput(1).data);
        }
        if (constant_max_) {
            config_.parameters.Clip.maximum = ReadBound(item.GetInput(2).data);
        }
        if (clip_ && !(min_input_ && !constant_min_) && !(max_input_ && !constant_max_)) {
            detail::NormalizeClipBounds(config_);
        }
        function_ = detail::SelectUnary2D(arch_, dtype_, config_.op);
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default floating unary kernel unavailable: {}", kind_);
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
        if (item.OpType() != kind_ || options.arch != arch_ || inputs[0].dtype != dtype_ ||
            (clip_ && (item.HasInput(1) != min_input_ || item.HasInput(2) != max_input_ ||
                       (min_input_ && item.IsConstantInput(1) != constant_min_) ||
                       (max_input_ && item.IsConstantInput(2) != constant_max_)))) {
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
        if (min_input_ && !constant_min_) {
            config.parameters.Clip.minimum = ReadBound(detail::BufferData(inputs[1]));
        }
        if (max_input_ && !constant_max_) {
            config.parameters.Clip.maximum = ReadBound(detail::BufferData(inputs[2]));
        }
        if ((min_input_ && !constant_min_) || (max_input_ && !constant_max_)) {
            detail::NormalizeClipBounds(config);
        }
        for (auto pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            const bool staged =
                staging_.RunUnary(rectangle, output, context, [&](int64_t offset, void * scratch, int64_t count) {
                    const auto pitch = count * bytes_;
                    function_(input, offset, pitch, scratch, 0, pitch, 1, count, &config);
                });
            if (!staged) {
                function_(input, rectangle.input_offset, rectangle.input_pitch, output, rectangle.output_offset,
                          rectangle.output_pitch, rectangle.rows, rectangle.columns, &config);
            }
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
        if (item.OpType() != "pd_op.clip") {
            ValidateDataSlots(item, 1);
        } else {
            for (size_t i = 1; i < inputs.size(); ++i) {
                if (item.HasInput(i) && (i > 2 || inputs[i].dtype != inputs[0].dtype ||
                                         !(inputs[i].shape.empty() || inputs[i].shape == core::SpineDims{ 1 }))) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Clip bounds must be optional matching scalar tensors");
                }
            }
        }
    }

    float ReadBound(const void * data) const {
        if (!data) {
            SPINE_THROW_INVALID_ARGUMENT("missing Clip bound binding");
        }
        if (dtype_ == core::dtype::kFloat32) {
            return *static_cast<const float *>(data);
        }
        return static_cast<float>(*static_cast<const _spe_fp16_ *>(data));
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
    bool                        clip_{ false }, min_input_{ false }, max_input_{ false };
    bool                        constant_min_{ false }, constant_max_{ false };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateUnaryDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const SpineTensorInfo &              output,
                                                     const NativeKernelOptions &          options) {
    return std::make_unique<SpineUnaryDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
