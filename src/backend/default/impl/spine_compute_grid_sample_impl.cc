// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/grid_sample.h"

namespace spacemit::operator_impl {
namespace {
namespace grid = mlir::speir::speoperator::grid_sample_detail;

class GridSampleDispatch final : public ComputeDispatch {
  public:
    explicit GridSampleDispatch(grid::Selection selection) : selection_(selection) {}

    std::string_view Name() const override { return "grid_sample"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1) && item.OutputCount() == 1,
                     "GridSample requires two inputs and one output");
        if (const char * reason =
                grid::BindPlan(selection_, item.GetInput(0), item.GetInput(1), item.GetOutput(0), plan_)) {
            SPINE_THROW_INVALID_ARGUMENT("Default GridSample: {}", reason);
        }
        spans_   = { detail::Layout(inputs[0]).span, detail::Layout(inputs[1]).span, detail::Layout(output).span };
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void * /*workspace*/,
             int64_t worker_id,
             int64_t worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!bindings_validated_) {
            SPINE_EXPECT(grid::MatchesBindings(plan_, *inputs[0], *inputs[1], *outputs[0]),
                         "Default GridSample requires the prepared tensor layouts and bound storage");
            for (size_t i = 0; i < inputs.size(); ++i) {
                SPINE_EXPECT(!LayoutsOverlap(inputs[i]->data, spans_[i], outputs[0]->data, spans_[2]),
                             "Default GridSample requires distinct output storage");
            }
        }
        grid::Forward(plan_, inputs[0]->data, inputs[1]->data, outputs[0]->data, worker_id, worker_num);
    }

  private:
    const grid::Selection  selection_;
    grid::Context          plan_{};
    int64_t                workers_{ 1 };
    std::array<int64_t, 3> spans_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateGridSampleDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &) {
    SPINE_EXPECT(inputs.size() == 2 && item.HasInput(1) && inputs[0].dtype == output.dtype,
                 "GridSample requires two inputs and matching image and result types");
    const grid::Attributes attributes{ item.GetStringAttribute("mode", "bilinear"),
                                       item.GetStringAttribute("padding_mode", "zeros"),
                                       item.GetStringAttribute("data_format", "NCHW"),
                                       item.GetBoolAttribute("align_corners", true) };
    const auto             selection = grid::Select(attributes, inputs[0].dtype, inputs[1].dtype);
    SPINE_EXPECT(selection.sample, "GridSample interpolation, layout or data types are unsupported");
    return std::make_unique<GridSampleDispatch>(selection);
}
}  // namespace spacemit::operator_impl
