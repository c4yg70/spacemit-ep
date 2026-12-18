// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/permute_expand_single_axis.h"
#include "core/core.h"

namespace spacemit::operator_impl {
namespace {
namespace expand = mlir::speir::speoperator::permute_expand_detail;

class SpinePermuteExpandDispatch final : public ComputeDispatch {
  public:
    explicit SpinePermuteExpandDispatch(const OperatorItem & item) :
        selection_(expand::Select()),
        align_(item.GetIntAttribute("channel_align")) {
        SPINE_EXPECT(item.GetIntAttribute("from") == 1 && item.GetIntAttribute("to") == 3 &&
                         item.GetStringAttribute("precision", "int8") == "int8",
                     "Default permute-expand supports the shared NCHW-to-NHWC INT8 contract");
        SPINE_EXPECT(align_ > 0, "Default permute-expand requires positive channel alignment");
    }

    std::string_view Name() const override { return "permute_expand_single_axis"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 2 && inputs[0].shape.size() == 4 && output.shape.size() == 4 &&
                         detail::Product(inputs[1].shape) > 0,
                     "Default permute-expand requires rank-four data and a nonempty fill");
        const auto pads = item.GetIntsAttribute("paddings");
        SPINE_EXPECT(pads.size() == 4, "Default permute-expand padding attributes missing");
        for (auto pad : pads) {
            SPINE_EXPECT(pad >= 0, "Default permute-expand padding must be nonnegative");
        }
        for (auto extent : inputs[0].shape) {
            SPINE_EXPECT(extent > 0, "Default permute-expand requires positive input extents");
        }
        const auto &          x = inputs[0].shape;
        const core::SpineDims expected{ x[0], detail::Add(detail::Add(x[2], pads[0]), pads[2]),
                                        detail::Add(detail::Add(x[3], pads[1]), pads[3]),
                                        detail::Multiply(detail::CeilDivide(x[1], align_), align_) };
        SPINE_EXPECT(output.shape == expected && pads[0] == pads[2] && pads[0] == pads[1],
                     "Default permute-expand descriptors must match shared shape-derived padding");
        TensorBytes(inputs[1]);
        workers_      = options.workers;
        input_bytes_  = detail::Layout(inputs[0]).span;
        output_bytes_ = detail::Layout(output).span;
        std::array<DLTensor, 3> descriptors{ item.GetInput(0), item.GetInput(1), item.GetOutput(0) };
        for (auto & desc : descriptors) {
            desc.data = nullptr;
        }
        const char * error = expand::BindPlan(selection_, descriptors.data(), 2, &descriptors[2], 1, state_);
        SPINE_EXPECT(!error, "Default permute-expand preparation failed: {}", error ? error : "");
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(context && context->program_id(0) == worker_id && context->grid_dim(0) == worker_num &&
                         context->grid_dim(1) == 1 && context->grid_dim(2) == 1,
                     "Default permute-expand requires its real one-dimensional Spert launch");
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(outputs[0]),
                     "Default permute-expand buffer is unbound");
        const auto src = reinterpret_cast<uintptr_t>(detail::BufferData(inputs[0])),
                   dst = reinterpret_cast<uintptr_t>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(bindings_validated_ || (src <= dst ? dst - src >= input_bytes_ : src - dst >= output_bytes_),
                     "Default permute-expand input/output must not overlap");
        const std::array<DLTensor, 3> descriptors{ *inputs[0], *inputs[1], *outputs[0] };
        expand::Forward(state_, descriptors.data(), 2, &descriptors[2], 1, worker_id, worker_num);
    }

  private:
    const expand::Selection selection_;
    const int64_t           align_;

    expand::Context state_{};
    int64_t         workers_{ 1 };
    size_t          input_bytes_{ 0 }, output_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePermuteExpandDispatch(const OperatorItem &                 item,
                                                             const std::vector<SpineTensorInfo> & inputs,
                                                             const SpineTensorInfo &              output,
                                                             const NativeKernelOptions &) {
    SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1) && item.IsConstantInput(1) &&
                     inputs[0].dtype == core::dtype::kInt8 && inputs[1].dtype == core::dtype::kInt8 &&
                     output.dtype == core::dtype::kInt8,
                 "Default permute-expand requires INT8 data and an immutable INT8 fill");
    return std::make_unique<SpinePermuteExpandDispatch>(item);
}
}  // namespace spacemit::operator_impl
