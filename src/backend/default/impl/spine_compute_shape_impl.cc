// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class Shape64Dispatch final : public ComputeDispatch {
  public:
    std::string_view Name() const override { return "shape64"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        ValidateDataSlots(item, 1);
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && output.dtype == core::SpineDType::kInt64 &&
                         output.shape == core::SpineDims{ static_cast<int64_t>(inputs[0].shape.size()) },
                     "Default Shape64 requires an I64 vector with one element per input dimension");
        TensorBytes(inputs[0]);
        shape_         = inputs[0].shape;
        output_layout_ = detail::Layout(output);
        workers_       = options.workers;
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(inputs);
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (worker_id != 0 || shape_.empty()) {
            return;
        }
        auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(output, "Default Shape64 requires output storage");
        for (size_t i = 0; i < shape_.size(); ++i) {
            spe_memcpy(output + output_layout_.Offset(i), &shape_[i], sizeof(int64_t));
        }
    }

  private:
    core::SpineDims shape_;
    TensorLayout    output_layout_;
    int64_t         workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateShape64Dispatch() {
    return std::make_unique<Shape64Dispatch>();
}
}  // namespace spacemit::operator_impl
