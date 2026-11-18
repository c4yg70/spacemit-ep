// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/permute_expand_single_axis.h"
#include "core/memory.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace {
namespace whole = mlir::speir::speoperator;
using D         = core::SpineDType;

class SpinePermuteExpandDispatch final : public ComputeDispatch {
  public:
    ~SpinePermuteExpandDispatch() override { core::SpineMemoryFree(site_); }

    std::string_view Name() const override { return "permute_expand_single_axis"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(!site_ || arch_ == options.arch,
                     "Default permute-expand redispatch cannot change kernel architecture");
        arch_ = options.arch;
        SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1) && item.IsConstantInput(1) &&
                         inputs[0].dtype == D::kInt8 && inputs[1].dtype == D::kInt8 && output.dtype == D::kInt8 &&
                         inputs[0].shape.size() == 4 && output.shape.size() == 4 &&
                         detail::Product(inputs[1].shape) > 0,
                     "Default permute-expand requires rank-four INT8 data and an immutable INT8 fill");
        SPINE_EXPECT(item.GetIntAttribute("from") == 1 && item.GetIntAttribute("to") == 3 &&
                         item.GetStringAttribute("precision", "int8") == "int8",
                     "Default permute-expand supports the shared NCHW-to-NHWC INT8 contract");
        const auto pads  = item.GetIntsAttribute("paddings");
        const auto align = item.GetIntAttribute("channel_align");
        SPINE_EXPECT(pads.size() == 4 && align > 0, "Default permute-expand padding/alignment attributes missing");
        for (auto pad : pads) {
            SPINE_EXPECT(pad >= 0, "Default permute-expand padding must be nonnegative");
        }
        for (auto extent : inputs[0].shape) {
            SPINE_EXPECT(extent > 0, "Default permute-expand requires positive input extents");
        }
        const auto &          x = inputs[0].shape;
        const core::SpineDims expected{ x[0], detail::Add(detail::Add(x[2], pads[0]), pads[2]),
                                        detail::Add(detail::Add(x[3], pads[1]), pads[3]),
                                        detail::Multiply(detail::CeilDivide(x[1], align), align) };
        SPINE_EXPECT(output.shape == expected && pads[0] == pads[2] && pads[0] == pads[1],
                     "Default permute-expand descriptors must match shared shape-derived padding");
        TensorBytes(inputs[1]);
        workers_     = options.workers;
        input_bytes_ = SetDescriptor(0, inputs[0]);
        SetDescriptor(1, inputs[1]);
        output_bytes_ = SetDescriptor(2, output);
        mlir::speir::SpineCompilerRuntimeContext runtime{};
        runtime.abi_version                = mlir::speir::kSpineCompilerRuntimeABIVersion;
        runtime.struct_size                = sizeof(runtime);
        runtime.contrib_operator_ctx       = &site_;
        runtime.contrib_operator_ctx_count = 1;
        runtime.alloc_fn                   = [](int64_t, int64_t bytes, int64_t) noexcept -> void * {
            return bytes > 0 ? core::SpineMemoryAlloc(static_cast<size_t>(bytes)) : nullptr;
        };
        runtime.free_fn = [](int64_t, void * data, int64_t) noexcept {
            core::SpineMemoryFree(data);
        };
        // This contrib ABI initializes geometry and kernel pointers only; its
        // metadata-only descriptors deliberately contain no tensor addresses.
        // The fill operand and every output byte remain externally owned.
        SPINE_EXPECT(
            whole::PermuteExpandSingleAxisPrepare(&runtime, 0, descriptors_.data(), 2, &descriptors_[2], 1, "") == 0,
            "Default shared permute-expand preparation failed");
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(site_ && context && context->program_id(0) == worker_id && context->grid_dim(0) == worker_num &&
                         context->grid_dim(1) == 1 && context->grid_dim(2) == 1,
                     "Default permute-expand requires its real one-dimensional Spert launch");
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(outputs[0]),
                     "Default permute-expand buffer is unbound");
        const auto src = reinterpret_cast<uintptr_t>(detail::BufferData(inputs[0])),
                   dst = reinterpret_cast<uintptr_t>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(bindings_validated_ || (src <= dst ? dst - src >= input_bytes_ : src - dst >= output_bytes_),
                     "Default permute-expand input/output must not overlap");
        auto descriptors    = descriptors_;
        descriptors[0].base = detail::BufferData(inputs[0]);
        descriptors[1].base = detail::BufferData(inputs[1]);
        descriptors[2].base = detail::BufferData(outputs[0]);
        whole::PermuteExpandSingleAxisForward(context, site_, descriptors.data(), 2, &descriptors[2], 1);
    }

  private:
    size_t SetDescriptor(size_t index, const TensorSpec & spec) {
        shapes_[index]    = spec.shape;
        const auto layout = detail::Layout(spec);
        strides_[index]   = layout.strides;
        for (auto & stride : strides_[index]) {
            stride /= layout.element_bytes;
        }
        descriptors_[index] = { nullptr, shapes_[index].data(), strides_[index].data(),
                                static_cast<int64_t>(spec.shape.size()), spec.dtype };
        return layout.span;
    }

    void *                           site_{ nullptr };
    uint64_t                         arch_{ 0 };
    std::array<core::SpineDims, 3>   shapes_, strides_;
    std::array<core::SpineMemref, 3> descriptors_{};
    int64_t                          workers_{ 1 };
    size_t                           input_bytes_{ 0 }, output_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePermuteExpandDispatch() {
    return std::make_unique<SpinePermuteExpandDispatch>();
}
}  // namespace spacemit::operator_impl
