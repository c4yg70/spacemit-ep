// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class DepthToSpaceDispatch final : public ComputeDispatch {
  public:
    DepthToSpaceDispatch(const OperatorItem &                 item,
                         const std::vector<SpineTensorInfo> & inputs,
                         const SpineTensorInfo &              output,
                         const NativeKernelOptions &          options) :
        dtype_(output.dtype),
        arch_(options.arch),
        block_(item.GetIntAttribute("blocksize")),
        mode_(item.GetStringAttribute("mode", "DCR")),
        format_(item.GetStringAttribute("data_format")),
        copy_(detail::SelectTensorCopy(dtype_, arch_)) {
        SPINE_EXPECT(dtype_ == core::dtype::kFloat32 || dtype_ == core::dtype::kFloat16 ||
                         dtype_ == core::dtype::kInt8 || dtype_ == core::dtype::kUInt8 || dtype_ == core::dtype::kInt32,
                     "DepthToSpace dtype unsupported");
        SPINE_EXPECT(block_ > 0 && (mode_ == "DCR" || mode_ == "CRD") && (format_ == "NHWC" || format_ == "NCHW"),
                     "DepthToSpace requires positive block and explicit NCHW/NHWC DCR/CRD layout");
        c_ = format_ == "NHWC" ? 3 : 1;
        h_ = format_ == "NHWC" ? 1 : 2;
        w_ = h_ + 1;
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "depth_to_space"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        SPINE_EXPECT(inputs[0].dtype == dtype_ && output.dtype == dtype_ && options.arch == arch_ &&
                         inputs[0].shape.size() == 4 && output.shape.size() == 4 &&
                         item.GetIntAttribute("blocksize") == block_ &&
                         item.GetStringAttribute("mode", "DCR") == mode_ &&
                         item.GetStringAttribute("data_format") == format_,
                     "DepthToSpace redispatch changed its contract");
        input_              = detail::Layout(inputs[0]);
        output_             = detail::Layout(output);
        const auto   square = detail::Multiply(block_, block_);
        const auto & x      = input_.shape;
        const auto & y      = output_.shape;
        SPINE_EXPECT(input_.count > 0 && x[c_] % square == 0 && y[0] == x[0] && y[c_] == x[c_] / square &&
                         y[h_] == detail::Multiply(x[h_], block_) && y[w_] == detail::Multiply(x[w_], block_),
                     "DepthToSpace shape/block mismatch");
        jobs_               = detail::Multiply(detail::Multiply(detail::Multiply(x[0], y[c_]), x[h_]), square);
        output_width_pitch_ = detail::Multiply(output_.strides[w_], block_);
        workers_            = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t worker_id,
             int64_t worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto * input  = detail::BufferData(inputs[0]);
        auto * output = detail::BufferData(outputs[0]);
        if (!bindings_validated_) {
            input_.ValidateBase(input);
            output_.ValidateBase(output);
            SPINE_EXPECT(!LayoutsOverlap(input, input_.span, output, output_.span),
                         "DepthToSpace requires distinct output storage");
        }
        const auto end = detail::PartitionStart(jobs_, worker_id + 1, worker_num);
        for (auto job = detail::PartitionStart(jobs_, worker_id, worker_num); job < end; ++job) {
            auto       index = job;
            const auto dw    = index % block_;
            index /= block_;
            const auto dh = index % block_;
            index /= block_;
            const auto h = index % input_.shape[h_];
            index /= input_.shape[h_];
            const auto channel = index % output_.shape[c_];
            const auto batch   = index / output_.shape[c_];
            const auto q       = dh * block_ + dw;
            const auto source_channel =
                mode_ == "DCR" ? q * output_.shape[c_] + channel : channel * block_ * block_ + q;
            const auto source =
                batch * input_.strides[0] + source_channel * input_.strides[c_] + h * input_.strides[h_];
            const auto destination = batch * output_.strides[0] + channel * output_.strides[c_] +
                                     (h * block_ + dh) * output_.strides[h_] + dw * output_.strides[w_];
            copy_(input, source, input_.strides[w_], output, destination, output_width_pitch_, input_.shape[w_], 1);
        }
    }

  private:
    DLDataType                                        dtype_;
    uint64_t                                          arch_;
    int64_t                                           block_;
    std::string                                       mode_, format_;
    size_t                                            c_{ 0 }, h_{ 0 }, w_{ 0 };
    TensorLayout                                      input_, output_;
    int64_t                                           jobs_{ 0 }, workers_{ 1 }, output_width_pitch_{ 0 };
    mlir::speir::spekernel::spe_memcpy2d_function_def copy_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateDepthToSpaceDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    return std::make_unique<DepthToSpaceDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
