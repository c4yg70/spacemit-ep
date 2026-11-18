// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/yolo_decode.h"
#include "core/memory.h"

namespace spacemit::operator_impl {
namespace {
namespace whole = mlir::speir::speoperator;

std::string DecodeAttributes(const OperatorItem & item) {
    const auto classes = item.GetIntAttribute("classnum"), grid = item.GetIntAttribute("gridnum", 4);
    const auto format = item.GetStringAttribute("data_format", "NCW");
    SPINE_EXPECT(classes > 0 && grid > 0 && grid % 2 == 0 && classes <= INT64_MAX - grid &&
                     !item.HasAttribute("num_class") && !item.HasAttribute("reg_max") &&
                     (format == "NCW" || format == "NWC") && item.GetStringAttribute("out_format", "NCW") == "NCW",
                 "Default YoloDecode requires the six-input classnum/gridnum schema and NCW output");
    return "classnum=" + std::to_string(classes) + ";gridnum=" + std::to_string(grid) + ";data_format=" + format +
           ";out_format=NCW";
}

class SpineYoloDecodeDispatch final : public ComputeDispatch {
  public:
    SpineYoloDecodeDispatch(const OperatorItem &            item,
                            const std::vector<TensorSpec> & inputs,
                            const TensorSpec &              output,
                            const NativeKernelOptions &     options) :
        dtype_(output.dtype),
        arch_(options.arch),
        vector_bits_(options.vector_bits),
        attributes_(DecodeAttributes(item)) {
        SPINE_EXPECT(inputs.size() == 6 && item.OutputCount() == 1 &&
                         (dtype_ == core::SpineDType::kFloat32 || dtype_ == core::SpineDType::kFloat16),
                     "Default YoloDecode requires six FP32/FP16 operands and one matching output");
    }

    ~SpineYoloDecodeDispatch() override { core::SpineMemoryFree(site_); }

    std::string_view Name() const override { return "yolo_decode"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(options.arch == arch_ && options.vector_bits == vector_bits_ && inputs.size() == 6 &&
                         DecodeAttributes(item) == attributes_,
                     "Default YoloDecode redispatch must preserve its kernel contract");
        for (size_t i = 0; i < inputs.size(); ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default YoloDecode has an empty operand");
            SetDescriptor(i, inputs[i]);
        }
        SetDescriptor(6, output);
        const auto grid = item.GetIntAttribute("gridnum", 4);
        SPINE_EXPECT(output.shape[1] == detail::Add(grid, item.GetIntAttribute("classnum")) &&
                         inputs[2].shape[1] == grid / 2 && inputs[3].shape[1] == grid / 2,
                     "Default YoloDecode class/grid attributes must match its descriptors");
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
        // This existing whole-op Prepare initializes geometry/kernel metadata,
        // never packed weights or tensor storage. Redispatch reuses the site.
        SPINE_EXPECT(whole::YoloDecodePrepare(&runtime, 0, descriptors_.data(), 6, &descriptors_[6], 1,
                                              attributes_.c_str()) == 0,
                     "Default YoloDecode metadata preparation failed");
        workers_ = options.workers;
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(site_ && context && context->program_id(0) == worker_id && context->grid_dim(0) == worker_num,
                     "Default YoloDecode requires its real Spert worker context");
        // The contrib ABI takes contiguous descriptor values. Borrow only live
        // bases; the owning OperatorItem's descriptor vectors stay untouched.
        auto descriptors = descriptors_;
        for (size_t i = 0; i < 6; ++i) {
            descriptors[i].base = detail::BufferData(inputs[i]);
        }
        descriptors[6].base = detail::BufferData(outputs[0]);
        // Whole-op owns the N*F partition and the worker's shared-buffer window.
        whole::YoloDecodeForward(context, site_, descriptors.data(), 6, &descriptors[6], 1);
    }

  private:
    void SetDescriptor(size_t index, const TensorSpec & spec) {
        static constexpr std::array<size_t, 7> ranks{ 3, 4, 3, 3, 1, 2, 3 };
        SPINE_EXPECT(spec.dtype == dtype_ && spec.shape.size() == ranks[index],
                     "Default YoloDecode redispatch cannot change dtype/rank");
        // Prepare's metadata arithmetic divides by spatial/projection extents.
        // Guard positive geometry before entering that existing contrib ABI.
        for (auto extent : spec.shape) {
            SPINE_EXPECT(extent > 0, "Default YoloDecode requires positive resolved extents");
        }
        TensorBytes(spec);
        shapes_[index]      = spec.shape;
        const auto layout   = detail::Layout(spec);
        strides_[index]     = layout.strides;
        descriptors_[index] = { nullptr, shapes_[index].data(), strides_[index].data(),
                                static_cast<int64_t>(spec.shape.size()), dtype_ };
    }

    const core::SpineDType           dtype_;
    const uint64_t                   arch_;
    const int64_t                    vector_bits_;
    const std::string                attributes_;
    std::array<core::SpineDims, 7>   shapes_, strides_;
    std::array<core::SpineMemref, 7> descriptors_{};
    void *                           site_{ nullptr };
    int64_t                          workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateYoloDecodeDispatch(const OperatorItem &            item,
                                                          const std::vector<TensorSpec> & inputs,
                                                          const TensorSpec &              output,
                                                          const NativeKernelOptions &     options) {
    return std::make_unique<SpineYoloDecodeDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
