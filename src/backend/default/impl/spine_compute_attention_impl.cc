// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/attention.h"

namespace spacemit::operator_impl {
namespace {
namespace attention = mlir::speir::speoperator::attention_detail;
namespace workspace = mlir::speir::speoperator::workspace_detail;

constexpr size_t kOutputPort = 5;

std::string AttentionAttributes(const OperatorItem & item) {
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(std::numeric_limits<float>::max_digits10);
    text << "q_num_heads=" << item.GetIntAttribute("q_num_heads");
    if (item.HasAttribute("kv_num_heads")) {
        text << ";kv_num_heads=" << item.GetIntAttribute("kv_num_heads");
    }
    for (const char * key : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        const float scale = item.GetFloatAttribute(key, 1);
        SPINE_EXPECT(std::isfinite(scale), "Default Attention scales must be finite");
        text << ';' << key << '=' << scale;
    }
    return text.str();
}

class SpineAttentionDispatch final : public ComputeDispatch {
  public:
    SpineAttentionDispatch(const OperatorItem &                 item,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output,
                           const NativeKernelOptions &          options) :
        dtype_(output.dtype),
        arch_(options.arch),
        vector_bits_(options.vector_bits),
        input_count_(inputs.size()),
        swin_(item.OpType() == "pd_op.swin_attention"),
        attributes_(AttentionAttributes(item)) {
        SPINE_EXPECT(swin_ ? input_count_ == 5 : (input_count_ == 3 || input_count_ == 4),
                     "Default Attention requires Q/K/V and an optional mask, or both masks for Swin");
        SPINE_EXPECT(dtype_ == core::dtype::kFloat32 || dtype_ == core::dtype::kFloat16,
                     "Default Attention requires floating-point operands");
        for (size_t i = 0; i < input_count_; ++i) {
            ranks_[i] = inputs[i].shape.size();
        }
        ranks_[kOutputPort] = output.shape.size();
    }

    std::string_view Name() const override { return swin_ ? "swin_attention" : "attention"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(options.arch == arch_ && options.vector_bits == vector_bits_ && vector_bits_ > 0 &&
                         inputs.size() == input_count_ && item.OutputCount() == 1 &&
                         AttentionAttributes(item) == attributes_,
                     "Default Attention redispatch must preserve its kernel contract");
        std::array<DLTensor, kOutputPort + 1> descriptors{};
        for (size_t i = 0; i < input_count_; ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default Attention has an empty operand");
            SetDescriptor(i, inputs[i], item.GetInput(i), descriptors[i]);
        }
        SetDescriptor(kOutputPort, output, item.GetOutput(0), descriptors[kOutputPort]);
        workers_ = options.workers;
        workspace::Prepared<attention::Context> prepared{};
        const char *                            error =
            attention::PreparePlan(descriptors.data(), input_count_, &descriptors[kOutputPort], 1, attributes_.c_str(),
                                   swin_, arch_, vector_bits_, /*plan_workspace=*/true, &prepared);
        SPINE_EXPECT(!error, "Default Attention metadata preparation failed: {}", error ? error : "");
        SPINE_EXPECT(prepared.worker_bytes > 0 && prepared.worker_bytes <= size_t(INT64_MAX),
                     "Default Attention workspace overflow");
        geometry_     = prepared.context;
        worker_bytes_ = static_cast<int64_t>(prepared.worker_bytes);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(workspace, "Default Attention requires externally planned workspace");
        std::array<DLTensor, kOutputPort + 1> descriptors{};
        descriptors[kOutputPort] = *outputs[0];
        SPINE_EXPECT(descriptors[kOutputPort].data, "Default Attention output is unbound");
        const auto dst = reinterpret_cast<uintptr_t>(descriptors[kOutputPort].data);
        for (size_t i = 0; i < input_count_; ++i) {
            descriptors[i] = *inputs[i];
            SPINE_EXPECT(descriptors[i].data, "Default Attention input is unbound");
            const auto src = reinterpret_cast<uintptr_t>(descriptors[i].data);
            SPINE_EXPECT(
                bindings_validated_ || (src <= dst ? dst - src >= bytes_[i] : src - dst >= bytes_[kOutputPort]),
                "Default Attention input/output must not overlap");
        }
        attention::Forward(geometry_, descriptors.data(), input_count_, &descriptors[kOutputPort], 1, worker_id,
                           worker_num, context ? context->shared_buffer() : spert::SharedBufferView{},
                           { static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_, size_t(worker_bytes_) },
                           swin_);
    }

  private:
    void SetDescriptor(size_t index, const SpineTensorInfo & spec, const DLTensor & live, DLTensor & desc) {
        SPINE_EXPECT(spec.dtype == dtype_ && spec.shape.size() == ranks_[index],
                     "Default Attention redispatch cannot change dtype/rank");
        bytes_[index] = detail::Layout(spec).span;
        desc          = live;
        desc.data     = nullptr;
    }

    const DLDataType                    dtype_;
    const uint64_t                      arch_;
    const int64_t                       vector_bits_;
    const size_t                        input_count_;
    const bool                          swin_;
    const std::string                   attributes_;
    std::array<size_t, kOutputPort + 1> ranks_{}, bytes_{};
    attention::Context                  geometry_{};
    int64_t                             worker_bytes_{ 0 };
    int64_t                             workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateAttentionDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return std::make_unique<SpineAttentionDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
