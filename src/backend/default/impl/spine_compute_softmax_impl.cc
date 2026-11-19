// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_ext.h"
#include "spine_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

template <typename T> sk::spe_softmax_function_def SelectLogSoftmax(uint64_t arch, bool nc) {
    const int dtype =
        int(std::is_same_v<T, float> ? artifacts::SpeKernelDType::kFloat32 : artifacts::SpeKernelDType::kFloat16);
    const auto ns =
        nc ? artifacts::SelectSpeLogSoftmaxNcNs(arch, dtype) : artifacts::SelectSpeLogSoftmaxCnNs(arch, dtype);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return nc ? ext::rvv::spe_log_softmax_nc<T> : ext::rvv::spe_log_softmax_cn<T>;
    }
#else
    UNUSED_PARAMETER(ns);
#endif
    return nc ? ext::scalar::spe_log_softmax_nc<T> : ext::scalar::spe_log_softmax_cn<T>;
}

class SpineSoftmaxDispatch final : public ComputeDispatch {
  public:
    SpineSoftmaxDispatch(const OperatorItem &                 item,
                         const std::vector<SpineTensorInfo> & inputs,
                         const SpineTensorInfo &              output,
                         const NativeKernelOptions &          options) :
        logarithmic_(item.OpType() == "pd_op.log_softmax"),
        dtype_(output.dtype),
        arch_(options.arch),
        axis_(item.GetIntAttribute("axis", -1)) {
        const auto & type = detail::FloatingType(dtype_);
        nc_               = logarithmic_ ? (dtype_ == core::dtype::kFloat32 ? SelectLogSoftmax<float>(arch_, true) :
                                                                              SelectLogSoftmax<_spe_fp16_>(arch_, true)) :
                                           sk::get_spe_softmax_nc_function(arch_, type);
        cn_               = logarithmic_ ? (dtype_ == core::dtype::kFloat32 ? SelectLogSoftmax<float>(arch_, false) :
                                                                              SelectLogSoftmax<_spe_fp16_>(arch_, false)) :
                                           sk::get_spe_softmax_cn_function(arch_, type);
        SPINE_EXPECT(nc_ && cn_, "Default Softmax kernels unavailable");
        bytes_ = core::DTypeBytes(dtype_);
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return logarithmic_ ? "log_softmax" : "softmax"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        SPINE_EXPECT(options.arch == arch_ && output.dtype == dtype_ && inputs[0].dtype == dtype_ &&
                         inputs[0].shape == output.shape && item.GetIntAttribute("axis", -1) == axis_ &&
                         (item.OpType() == "pd_op.log_softmax") == logarithmic_,
                     "Default Softmax redispatch must preserve its kernel contract");
        TensorBytes(output);
        const auto &  shape = output.shape;
        const int64_t axis  = axis_ < 0 ? axis_ + static_cast<int64_t>(shape.size()) : axis_;
        SPINE_EXPECT(axis >= 0 && axis < static_cast<int64_t>(shape.size()), "Default Softmax axis out of range");
        channels_       = shape[axis];
        outer_          = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis));
        inner_          = detail::Product(core::SpineDims(shape.begin() + axis + 1, shape.end()));
        input_layout_   = detail::Layout(inputs[0]);
        output_layout_  = detail::Layout(output);
        axis_pitch_in_  = input_layout_.strides[axis];
        axis_pitch_out_ = output_layout_.strides[axis];
        nc_mode_        = inner_ == 1 && axis_pitch_in_ == bytes_ && axis_pitch_out_ == bytes_;
        workers_        = options.workers;
        distributions_  = detail::Multiply(outer_, inner_);
        columns_ = worker_bytes_ = 0;
        if (!distributions_ || !channels_) {
            return;
        }
        // A CN kernel vectorizes its column span internally. Price complete
        // distributions by the scratch contract instead of imposing one VL
        // per call; each worker may start in the middle of an outer row.
        SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "Softmax shared-memory capacity overflow");
        const auto column_bytes =
            detail::Multiply(mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(false, 1, channels_), sizeof(float));
        const int64_t budget =
            (int64_t(options.shared_mem_bytes) / core::kSpineMemoryAlignment) * core::kSpineMemoryAlignment;
        columns_ = std::min(
            { inner_, detail::CeilDivide(distributions_, workers_), std::max<int64_t>(1, budget / column_bytes) });
        // An undersized/missing shared buffer still has a planned one-column
        // external fallback. NC retains its independent C+8 allocation.
        worker_bytes_ = detail::Align(detail::Multiply(
            mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(nc_mode_, columns_, channels_), sizeof(float)));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!distributions_ || !channels_) {
            return;
        }
        uint8_t * scratch = nullptr;
        if (context) {
            const auto shared = context->shared_buffer();
            if (shared.data && shared.size >= static_cast<size_t>(worker_bytes_) &&
                reinterpret_cast<uintptr_t>(shared.data) % alignof(float) == 0) {
                scratch = static_cast<uint8_t *>(shared.data);
            }
        }
        if (!scratch) {
            SPINE_EXPECT(workspace, "Default Softmax requires planned workspace when shared memory is unavailable");
            scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        }
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        if (nc_mode_) {
            const auto begin = detail::PartitionStart(outer_, worker_id, worker_num);
            const auto end   = detail::PartitionStart(outer_, worker_id + 1, worker_num);
            if (input_layout_.Compact() && output_layout_.Compact()) {
                if (begin < end) {
                    nc_(input, begin * channels_ * bytes_, channels_ * bytes_, output, begin * channels_ * bytes_,
                        channels_ * bytes_, end - begin, channels_, scratch);
                }
            } else {
                for (auto row = begin; row < end; ++row) {
                    nc_(input, input_layout_.Offset(row * channels_), channels_ * bytes_, output,
                        output_layout_.Offset(row * channels_), channels_ * bytes_, 1, channels_, scratch);
                }
            }
            return;
        }
        const auto end = detail::PartitionStart(distributions_, worker_id + 1, worker_num);
        for (auto position = detail::PartitionStart(distributions_, worker_id, worker_num); position < end;) {
            const auto column  = position % inner_;
            const auto logical = (position / inner_) * channels_ * inner_ + column;
            const auto length  = std::min({ end - position, inner_ - column, columns_,
                                            input_layout_.Run(logical, logical + inner_ - column),
                                            output_layout_.Run(logical, logical + inner_ - column) });
            cn_(input, input_layout_.Offset(logical), axis_pitch_in_, output, output_layout_.Offset(logical),
                axis_pitch_out_, length, channels_, scratch);
            position += length;
        }
    }

  private:
    TensorLayout                 input_layout_, output_layout_;
    int64_t                      axis_pitch_in_{ 0 }, axis_pitch_out_{ 0 };
    bool                         nc_mode_{ false };
    const bool                   logarithmic_;
    const DLDataType             dtype_;
    const uint64_t               arch_;
    const int64_t                axis_;
    sk::spe_softmax_function_def nc_{ nullptr }, cn_{ nullptr };
    int64_t                      bytes_{ 0 }, channels_{ 0 }, outer_{ 0 }, inner_{ 0 }, workers_{ 1 };
    int64_t                      columns_{ 0 }, distributions_{ 0 }, worker_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSoftmaxDispatch(const OperatorItem &                 item,
                                                       const std::vector<SpineTensorInfo> & inputs,
                                                       const SpineTensorInfo &              output,
                                                       const NativeKernelOptions &          options) {
    return std::make_unique<SpineSoftmaxDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
