// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/rotary_embedding.h"

namespace spacemit::operator_impl {
namespace {
namespace rotary    = mlir::speir::speoperator::rotary_embedding_detail;
namespace workspace = mlir::speir::speoperator::workspace_detail;

class RotaryEmbeddingDispatch final : public ComputeDispatch {
  public:
    RotaryEmbeddingDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) :
        dtype_(output.dtype),
        arch_(options.arch),
        attributes_{ item.GetIntAttribute("num_heads", 0), item.GetIntAttribute("interleaved", 0),
                     item.GetIntAttribute("rotary_embedding_dim", 0) } {
        SPINE_EXPECT((dtype_ == core::dtype::kFloat32 || dtype_ == core::dtype::kFloat16) && attributes_.heads >= 0 &&
                         attributes_.rotary >= 0 && (attributes_.interleaved == 0 || attributes_.interleaved == 1),
                     "invalid RotaryEmbedding contract");
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "rotary_embedding"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 3);
        SPINE_EXPECT(options.arch == arch_ && item.GetIntAttribute("num_heads", 0) == attributes_.heads &&
                         item.GetIntAttribute("interleaved", 0) == attributes_.interleaved &&
                         item.GetIntAttribute("rotary_embedding_dim", 0) == attributes_.rotary,
                     "RotaryEmbedding redispatch changed its immutable contract");
        std::array<DLTensor, 4> descriptors{};
        for (size_t i = 0; i < layouts_.size(); ++i) {
            const auto & spec = i < inputs.size() ? inputs[i] : output;
            SPINE_EXPECT(spec.dtype == dtype_, "RotaryEmbedding dtypes must match");
            layouts_[i]         = detail::Layout(spec);
            descriptors[i]      = i < inputs.size() ? item.GetInput(i) : item.GetOutput(0);
            descriptors[i].data = nullptr;
        }
        workspace::Prepared<rotary::Context> prepared{};
        SPINE_EXPECT(options.workers > 0 && options.workers <= std::numeric_limits<uint32_t>::max(),
                     "Default RotaryEmbedding worker count overflow");
        const auto * error =
            rotary::PreparePlan(descriptors.data(), 3, &descriptors[3], 1, attributes_, arch_,
                                static_cast<uint32_t>(options.workers), options.shared_mem_bytes, &prepared);
        SPINE_EXPECT(!error, "Default RotaryEmbedding preparation failed: {}", error ? error : "");
        SPINE_EXPECT(prepared.worker_bytes > 0 && prepared.worker_bytes <= size_t(INT64_MAX),
                     "Default RotaryEmbedding workspace size overflow");
        geometry_     = prepared.context;
        workers_      = options.workers;
        rows_         = detail::Multiply(detail::Multiply(geometry_.geometry.batch, geometry_.geometry.heads),
                                         geometry_.geometry.sequence);
        worker_bytes_ = static_cast<int64_t>(prepared.worker_bytes);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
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
        rotary::Forward(geometry_, inputs.data(), *outputs[0], begin, end,
                        { static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_, size_t(worker_bytes_) });
    }

  private:
    DLDataType                  dtype_;
    uint64_t                    arch_;
    rotary::Attributes          attributes_;
    rotary::Context             geometry_{};
    std::array<TensorLayout, 4> layouts_;
    int64_t                     workers_{ 1 }, worker_bytes_{ 0 }, rows_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateRotaryEmbeddingDispatch(const OperatorItem &                 item,
                                                               const std::vector<SpineTensorInfo> & inputs,
                                                               const SpineTensorInfo &              output,
                                                               const NativeKernelOptions &          options) {
    return std::make_unique<RotaryEmbeddingDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
