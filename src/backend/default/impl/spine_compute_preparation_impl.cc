// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;
#ifdef __riscv_v
using sk::rvv::spe_fill_n;
#else
using sk::scalar::spe_fill_n;
#endif

class SpinePreparationDispatch final : public ComputeDispatch {
  public:
    explicit SpinePreparationDispatch(std::string kind, std::vector<uint8_t> literal = {}) :
        kind_(std::move(kind)),
        name_(kind_.substr(6)),
        literal_(std::move(literal)) {}

    std::string_view Name() const override { return name_; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(outputs.size() == 1, "Default preparation result arity mismatch");
        input_layouts_.clear();
        output_layouts_.clear();
        input_bytes_.clear();
        output_bytes_.clear();
        for (size_t i = 0; i < inputs.size(); ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default preparation has a missing required operand");
            input_layouts_.push_back(detail::Layout(inputs[i]));
            input_bytes_.push_back(input_layouts_.back().span);
        }
        for (const auto & output : outputs) {
            output_layouts_.push_back(detail::Layout(output));
            output_bytes_.push_back(output_layouts_.back().span);
        }
        if (initialized_) {
            SPINE_EXPECT(output_dtype_ == outputs[0].dtype, "Default preparation redispatch changes dtype");
        }
        output_dtype_ = outputs[0].dtype;
        workers_      = options.workers;
        count_        = detail::Product(outputs[0].shape);
        bytes_        = core::DTypeBytes(output_dtype_);
        if (kind_ == "pd_op.copy") {
            SPINE_EXPECT(inputs.size() == 1 && inputs[0].dtype == output_dtype_ && inputs[0].shape == outputs[0].shape,
                         "Default copy requires matching shape/dtype");
        } else if (kind_ == "pd_op.assign_value") {
            SPINE_EXPECT(inputs.empty() && (literal_.size() == static_cast<size_t>(bytes_) ||
                                            literal_.size() == static_cast<size_t>(detail::Multiply(count_, bytes_))),
                         "Default assign_value geometry differs from its literal");
            if (!initialized_ && literal_.size() == static_cast<size_t>(bytes_)) {
                spe_memcpy(&fill_, literal_.data(), literal_.size());
            }
        } else {
            SPINE_THROW_INVALID_ARGUMENT("Default unsupported preparation operation {}", kind_);
        }
        initialized_ = true;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!count_) {
            return;
        }
        if (!bindings_validated_) {
            for (size_t i = 0; i < outputs.size(); ++i) {
                for (size_t j = 0; j < inputs.size(); ++j) {
                    if (kind_ == "pd_op.copy" && detail::BufferData(outputs[i]) == detail::BufferData(inputs[j]) &&
                        input_layouts_[j].SameMapping(output_layouts_[i], output_dtype_)) {
                        continue;
                    }
                    SPINE_EXPECT(!LayoutsOverlap(detail::BufferData(outputs[i]), output_bytes_[i],
                                                 detail::BufferData(inputs[j]), input_bytes_[j]),
                                 "Default preparation output overlaps an input");
                }
                for (size_t j = 0; j < i; ++j) {
                    SPINE_EXPECT(!LayoutsOverlap(detail::BufferData(outputs[i]), output_bytes_[i],
                                                 detail::BufferData(outputs[j]), output_bytes_[j]),
                                 "Default preparation outputs overlap");
                }
            }
            for (auto output : outputs) {
                SPINE_EXPECT(detail::BufferData(output), "Default preparation output is unbound");
            }
            for (auto input : inputs) {
                SPINE_EXPECT(detail::BufferData(input), "Default preparation input is unbound");
            }
        }
        const auto begin       = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end         = detail::PartitionStart(count_, worker_id + 1, worker_num);
        void *     destination = detail::BufferData(outputs[0]);
        if (kind_ == "pd_op.copy") {
            if (begin != end && detail::BufferData(inputs[0]) != detail::BufferData(outputs[0])) {
                detail::CopyPhysicalRange(detail::BufferData(inputs[0]), input_layouts_[0], begin, destination,
                                          output_layouts_[0], begin, end - begin);
            }
        } else if (kind_ == "pd_op.assign_value") {
            const bool broadcast = literal_.size() == static_cast<size_t>(bytes_);
            for (auto position = begin; position < end;) {
                const auto length = output_layouts_[0].Run(position, end);
                auto *     start  = static_cast<uint8_t *>(destination) + output_layouts_[0].Offset(position);
                if (broadcast) {
                    switch (bytes_) {
                        case 1:
                            spe_fill_n<1>(start, length, &fill_);
                            break;
                        case 2:
                            spe_fill_n<2>(start, length, &fill_);
                            break;
                        case 4:
                            spe_fill_n<4>(start, length, &fill_);
                            break;
                        case 8:
                            spe_fill_n<8>(start, length, &fill_);
                            break;
                        default:
                            SPINE_THROW_LOGIC_ERROR("Default invalid assign_value element size");
                    }
                } else {
                    spe_memcpy(start, literal_.data() + position * bytes_, length * bytes_);
                }
                position += length;
            }
        }
    }

  private:
    std::vector<TensorLayout> input_layouts_, output_layouts_;
    std::string               kind_, name_;
    bool                      initialized_{ false };
    DLDataType                output_dtype_{ core::dtype::kFloat32 };
    int64_t                   workers_{ 1 }, count_{ 0 }, bytes_{ 0 };
    uint64_t                  fill_{ 0 };
    std::vector<uint8_t>      literal_;
    std::vector<size_t>       input_bytes_, output_bytes_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePreparationDispatch(const std::string & kind) {
    return std::make_unique<SpinePreparationDispatch>(kind);
}

std::unique_ptr<ComputeDispatch> CreateAssignValueDispatch(std::vector<uint8_t> literal) {
    return std::make_unique<SpinePreparationDispatch>("pd_op.assign_value", std::move(literal));
}
}  // namespace spacemit::operator_impl
