// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_reduction.h"
#include "backend/default/impl/spine_pool_encoding.h"
#include "backend/default/impl/spine_reduce_kernels.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
bool IsAverage(const OperatorItem & item) {
    if (item.OpType() == "pd_op.poolnd_global_avg") {
        return true;
    }
    if (item.OpType() == "pd_op.poolnd_global_max") {
        return false;
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid global pool operation");
}

// A global pool reduces the spatial product using the NC reduction
// ABI for affine physical rows, with a bounded accumulator for row gaps.
class SpineGlobalPoolDispatch final : public ComputeDispatch {
  public:
    SpineGlobalPoolDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) :
        average_(IsAverage(item)),
        dtype_(output.dtype),
        nb_(item.GetIntAttribute("nb", 32)),
        rank_(inputs.at(0).shape.size()),
        bytes_(core::DTypeBytes(dtype_)),
        selection_(SelectKernels(item, inputs, options.arch)) {}

  private:
    struct Selection {
        detail::PoolEncoding            encoding;
        detail::ReduceFunction          reduction{};
        detail::QuantizedReduceFunction quantized{};
        detail::PhysicalRowReduction    physical;
    };

    Selection SelectKernels(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            uint64_t                             arch) const {
        Selection  selected;
        const auto format           = item.GetStringAttribute("data_format", "NHWC");
        const bool supported_format = format == "NWC" || format == "NHWC" || format == "NDHWC" || format == "NCW" ||
                                      format == "NCHW" || format == "NCDHW";
        if (nb_ <= 0 || item.GetBoolAttribute("adaptive") || item.GetIntAttribute("storage_order") ||
            item.GetStringAttribute("activation", "None") != "None" || !supported_format) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported global pool contract");
        }
        if (dtype_ == core::dtype::kInt8 && (average_ || inputs.size() > 1)) {
            selected.encoding = detail::ReadPoolEncoding(item, inputs, 1, average_);
        }
        const auto op = average_ ? detail::ReduceOp::ReduceMean : detail::ReduceOp::ReduceMax;
        if (average_ && dtype_ == core::dtype::kInt8) {
            selected.quantized = detail::SelectQuantizedReduce(arch, dtype_, op, detail::ReduceLayout::kNC);
        } else {
            selected.reduction = detail::SelectReduce(arch, dtype_, op, detail::ReduceLayout::kNC);
        }
        selected.physical.Initialize(dtype_, arch);
        return selected;
    }

  public:
    std::string_view Name() const override {
        if (dtype_ == core::dtype::kInt8) {
            return average_ ? "poolnd_global_avg_int8" : "poolnd_global_max_int8";
        }
        return average_ ? "poolnd_global_avg" : "poolnd_global_max";
    }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        if (IsAverage(item) != average_ || item.GetIntAttribute("nb", 32) != nb_ || inputs[0].shape.size() < 3 ||
            inputs[0].shape.size() > 5 || inputs[0].shape.size() != rank_ ||
            output.shape.size() != inputs[0].shape.size()) {
            SPINE_THROW_INVALID_ARGUMENT("global pool redispatch changes selected algorithm");
        }
        input_layout_         = detail::Layout(inputs[0]);
        output_layout_        = detail::Layout(output);
        const auto & in       = inputs[0].shape;
        auto         expected = in;
        int64_t      spatial  = 1;
        for (size_t axis = 1; axis + 1 < in.size(); ++axis) {
            if (in[axis] <= 0) {
                SPINE_THROW_INVALID_ARGUMENT("global pool requires nonempty spatial dimensions");
            }
            spatial        = detail::Multiply(spatial, in[axis]);
            expected[axis] = 1;
        }
        if (in.back() <= 0 || output.shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("global pool output geometry mismatch");
        }
        channels_     = in.back();
        spatial_      = spatial;
        blocks_       = detail::CeilDivide(channels_, nb_);
        tasks_        = detail::Multiply(in[0], blocks_);
        workers_      = options.workers;
        worker_bytes_ = in[0] && input_layout_.RowRun(0, spatial_) < spatial_ ?
                            detail::PhysicalRowReduction::WorkspaceBytes(nb_) :
                            0;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!output_layout_.span) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(outputs[0])) {
            SPINE_THROW_INVALID_ARGUMENT("missing global pool binding");
        }
        if (!bindings_validated_ && LayoutsOverlap(detail::BufferData(inputs[0]), input_layout_.span,
                                                   detail::BufferData(outputs[0]), output_layout_.span)) {
            SPINE_THROW_INVALID_ARGUMENT("global pool requires nonoverlapping input/output");
        }
        const auto & encoding = selection_.encoding;
        const auto   end      = detail::PartitionStart(tasks_, worker_id + 1, worker_num);
        for (auto task = detail::PartitionStart(tasks_, worker_id, worker_num); task < end; ++task) {
            const auto batch = task / blocks_, channel = task % blocks_ * nb_,
                       count = std::min(nb_, channels_ - channel);
            auto * input     = static_cast<uint8_t *>(detail::BufferData(inputs[0])) +
                           input_layout_.Offset(batch * spatial_ * channels_ + channel);
            auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                            output_layout_.Offset(batch * channels_ + channel);
            if (input_layout_.RowRun(batch * spatial_, (batch + 1) * spatial_) < spatial_) {
                selection_.physical.Run(
                    detail::BufferData(inputs[0]), input_layout_, batch, spatial_, channels_, channel, count, average_,
                    output, static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_, encoding.input_scale,
                    encoding.input_zero, encoding.output_scale, encoding.output_zero);
                continue;
            }
            // Reduction strides are bytes, unlike the window row-table ABI.
            if (selection_.quantized) {
                selection_.quantized(input, 0, { input_layout_.RowStride(), 1 }, output, 0, { 1, 1 }, count, spatial_,
                                     encoding.input_scale, encoding.input_zero, encoding.output_scale,
                                     encoding.output_zero);
            } else {
                selection_.reduction(input, 0, { input_layout_.RowStride(), bytes_ }, output, 0, { bytes_, bytes_ },
                                     count, spatial_);
            }
        }
    }

  private:
    const bool       average_;
    const DLDataType dtype_;
    const int64_t    nb_;
    const size_t     rank_;
    const int64_t    bytes_;
    const Selection  selection_;

    TensorLayout input_layout_, output_layout_;
    int64_t      worker_bytes_{}, workers_{ 1 };
    int64_t      blocks_{}, tasks_{}, spatial_{}, channels_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateGlobalPoolDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    if (output.dtype != core::dtype::kFloat32 && output.dtype != core::dtype::kFloat16 &&
        output.dtype != core::dtype::kInt8) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported global pool data type");
    }
    return std::make_unique<SpineGlobalPoolDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
