// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/yolo_decode.h"

namespace spacemit::operator_impl {
namespace {
namespace yolo = mlir::speir::speoperator::yolo_decode_detail;

class SpineYoloDecodeDispatch final : public ComputeDispatch {
  public:
    SpineYoloDecodeDispatch(const OperatorItem & item, DLDataType dtype, bool position_major) :
        selection_(yolo::Select(dtype, position_major)),
        classes_(item.GetIntAttribute("classnum")),
        grid_(item.GetIntAttribute("gridnum", 4)) {
        SPINE_EXPECT(classes_ > 0 && grid_ > 0 && grid_ % 2 == 0 && classes_ <= INT64_MAX - grid_ &&
                         !item.HasAttribute("num_class") && !item.HasAttribute("reg_max") &&
                         item.GetStringAttribute("out_format", "NCW") == "NCW",
                     "Default YoloDecode requires the six-input classnum/gridnum schema and NCW output");
    }

    std::string_view Name() const override { return "yolo_decode"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 6 && item.OutputCount() == 1, "Default YoloDecode operand count mismatch");
        std::array<DLTensor, 7> descriptors{};
        for (size_t i = 0; i < inputs.size(); ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default YoloDecode has an empty operand");
            ValidateDescriptor(i, inputs[i]);
            descriptors[i]      = item.GetInput(i);
            descriptors[i].data = nullptr;
        }
        ValidateDescriptor(6, output);
        descriptors[6]      = item.GetOutput(0);
        descriptors[6].data = nullptr;
        SPINE_EXPECT(
            output.shape[1] == classes_ + grid_ && inputs[2].shape[1] == grid_ / 2 && inputs[3].shape[1] == grid_ / 2,
            "Default YoloDecode class/grid attributes must match its descriptors");
        const char * error = yolo::BindPlan(selection_, descriptors.data(), 6, &descriptors[6], 1, state_);
        SPINE_EXPECT(!error, "Default YoloDecode preparation failed: {}", error ? error : "");
        workers_ = options.workers;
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
                     "Default YoloDecode requires its real Spert worker context");
        // Forward borrows contiguous descriptor values for this invocation.
        std::array<DLTensor, 7> descriptors{};
        for (size_t i = 0; i < 6; ++i) {
            descriptors[i] = *inputs[i];
        }
        descriptors[6] = *outputs[0];
        // Whole-op owns the N*F partition and the worker's shared-buffer window.
        yolo::Forward(state_, descriptors.data(), 6, &descriptors[6], 1, worker_id, worker_num,
                      context->shared_buffer());
    }

  private:
    static void ValidateDescriptor(size_t index, const SpineTensorInfo & spec) {
        static constexpr std::array<size_t, 7> ranks{ 3, 4, 3, 3, 1, 2, 3 };
        SPINE_EXPECT(spec.shape.size() == ranks[index], "Default YoloDecode redispatch cannot change rank");
        // Shape validation divides by spatial and projection extents.
        for (auto extent : spec.shape) {
            SPINE_EXPECT(extent > 0, "Default YoloDecode requires positive resolved extents");
        }
        TensorBytes(spec);
    }

    const yolo::Selection selection_;
    const int64_t         classes_, grid_;

    yolo::Context state_{};
    int64_t       workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateYoloDecodeDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &) {
    const auto format = item.GetStringAttribute("data_format", "NCW");
    SPINE_EXPECT(format == "NCW" || format == "NWC", "Default YoloDecode requires NCW or NWC data");
    SPINE_EXPECT(inputs.size() == 6 && item.OutputCount() == 1 &&
                     (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16),
                 "Default YoloDecode requires six FP32/FP16 operands and one matching output");
    for (const auto & input : inputs) {
        SPINE_EXPECT(input.dtype == output.dtype, "Default YoloDecode operands must match the output type");
    }
    return std::make_unique<SpineYoloDecodeDispatch>(item, output.dtype, format == "NWC");
}
}  // namespace spacemit::operator_impl
