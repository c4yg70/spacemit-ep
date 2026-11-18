// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/rotary_embedding_internal.h"

namespace spacemit::operator_impl {
namespace {
namespace rotary = mlir::speir::speoperator::rotary_detail;

class RotaryEmbeddingDispatch final : public ComputeDispatch {
  public:
    RotaryEmbeddingDispatch(const OperatorItem &            item,
                            const std::vector<TensorSpec> & inputs,
                            const TensorSpec &              output,
                            const NativeKernelOptions &     options) :
        dtype_(output.dtype),
        arch_(options.arch),
        attributes_{ item.GetIntAttribute("num_heads", 0), item.GetIntAttribute("interleaved", 0),
                     item.GetIntAttribute("rotary_embedding_dim", 0) },
        kernels_(rotary::SelectKernels(dtype_, arch_)) {
        SPINE_EXPECT((dtype_ == core::SpineDType::kFloat32 || dtype_ == core::SpineDType::kFloat16) &&
                         attributes_.heads >= 0 && attributes_.rotary >= 0 &&
                         (attributes_.interleaved == 0 || attributes_.interleaved == 1),
                     "invalid RotaryEmbedding contract");
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "rotary_embedding"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 3);
        SPINE_EXPECT(options.arch == arch_ && item.GetIntAttribute("num_heads", 0) == attributes_.heads &&
                         item.GetIntAttribute("interleaved", 0) == attributes_.interleaved &&
                         item.GetIntAttribute("rotary_embedding_dim", 0) == attributes_.rotary,
                     "RotaryEmbedding redispatch changed its immutable contract");
        for (size_t i = 0; i < layouts_.size(); ++i) {
            const auto & spec = i < inputs.size() ? inputs[i] : output;
            SPINE_EXPECT(spec.dtype == dtype_, "RotaryEmbedding dtypes must match");
            layouts_[i]     = detail::Layout(spec);
            descriptors_[i] = { nullptr, layouts_[i].shape.data(), layouts_[i].strides.data(),
                                int64_t(spec.shape.size()), dtype_ };
        }
        const auto * error = rotary::Configure(descriptors_.data(), 3, &descriptors_[3], 1, attributes_, &geometry_);
        SPINE_EXPECT(!error, "Default RotaryEmbedding geometry: {}", error ? error : "");
        geometry_.kernels       = &kernels_;
        workers_                = options.workers;
        rows_                   = detail::Multiply(detail::Multiply(geometry_.geometry.batch, geometry_.geometry.heads),
                                                   geometry_.geometry.sequence);
        const int64_t row_limit = std::min(geometry_.geometry.sequence, rows_ / workers_ + (rows_ % workers_ != 0));
        worker_bytes_           = rotary::WorkspaceBytes(geometry_, row_limit, options.shared_mem_bytes);
        SPINE_EXPECT(worker_bytes_ > 0, "RotaryEmbedding workspace size overflow");
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto begin = detail::PartitionStart(rows_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(rows_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        SPINE_EXPECT(workspace, "RotaryEmbedding requires external workspace");
        if (!bindings_validated_) {
            layouts_[3].ValidateBase(detail::BufferData(outputs[0]));
            for (size_t i = 0; i < 3; ++i) {
                layouts_[i].ValidateBase(detail::BufferData(inputs[i]));
                SPINE_EXPECT(!LayoutsOverlap(detail::BufferData(inputs[i]), layouts_[i].span,
                                             detail::BufferData(outputs[0]), layouts_[3].span),
                             "RotaryEmbedding requires distinct output storage");
            }
        }
        rotary::ExecuteRows(geometry_, inputs.data(), *outputs[0], begin, end,
                            { static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_, size_t(worker_bytes_) });
    }

  private:
    core::SpineDType                 dtype_;
    uint64_t                         arch_;
    rotary::Attributes               attributes_;
    rotary::Kernels                  kernels_;
    rotary::RotaryContext            geometry_{};
    std::array<TensorLayout, 4>      layouts_;
    std::array<core::SpineMemref, 4> descriptors_;
    int64_t                          workers_{ 1 }, worker_bytes_{ 0 }, rows_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateRotaryEmbeddingDispatch(const OperatorItem &            item,
                                                               const std::vector<TensorSpec> & inputs,
                                                               const TensorSpec &              output,
                                                               const NativeKernelOptions &     options) {
    return std::make_unique<RotaryEmbeddingDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
