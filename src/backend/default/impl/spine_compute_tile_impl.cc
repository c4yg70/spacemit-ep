// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "core/cpu_utils.h"
#include "paddle/common/tile_geometry.h"

namespace spacemit::operator_impl {
namespace {
class SpineTileDispatch final : public ComputeDispatch {
  public:
    explicit SpineTileDispatch(const OperatorItem & item) : repeats_(item.GetIntsAttribute("repeat_times")) {}

    std::string_view Name() const override { return "tile"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && inputs[0].dtype == output.dtype &&
                         item.HasAttribute("repeat_times"),
                     "Tile requires one tensor with constant repeat counts and matching dtype");
        core::SpineDims expected;
        SPINE_EXPECT(common::TileOutputShape(inputs[0].shape, repeats_, expected) && expected == output.shape,
                     "Tile result shape disagrees with its repeat counts");
        source_      = detail::Layout(inputs[0]);
        destination_ = detail::Layout(output);
        workers_     = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t worker,
             int64_t workers,
             spert::Context *) const override {
        detail::ValidateWorker(worker, workers, workers_);
        auto       pos = detail::PartitionStart(destination_.count, worker, workers);
        const auto end = detail::PartitionStart(destination_.count, worker + 1, workers);
        if (pos == end) {
            return;
        }

        auto * input  = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        source_.ValidateBase(input);
        destination_.ValidateBase(output);
        SPINE_EXPECT(bindings_validated_ || !LayoutsOverlap(input, source_.span, output, destination_.span),
                     "Tile input and output must not overlap");

        const auto width = source_.shape.empty() ? 1 : source_.shape.back();
        while (pos < end) {
            auto    index         = pos;
            int64_t source_offset = 0;
            for (size_t d = source_.shape.size(); d-- > 0;) {
                const auto coordinate = (index % destination_.shape[d]) % source_.shape[d];
                source_offset += coordinate * source_.strides[d];
                index /= destination_.shape[d];
            }
            // Each output row consists of complete copies of the input row.
            const auto length = std::min(end - pos, width - pos % width);
            spe_memcpy(output + destination_.Offset(pos), input + source_offset, length * source_.element_bytes);
            pos += length;
        }
    }

  private:
    core::SpineDims repeats_;
    TensorLayout    source_, destination_;
    int64_t         workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateTileDispatch(const OperatorItem & item,
                                                    const std::vector<SpineTensorInfo> &,
                                                    const SpineTensorInfo &,
                                                    const NativeKernelOptions &) {
    return std::make_unique<SpineTileDispatch>(item);
}
}  // namespace spacemit::operator_impl
