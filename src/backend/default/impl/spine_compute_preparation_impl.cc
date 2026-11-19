// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace ext = mlir::speir::spekernel_ext::scalar;
namespace sk  = mlir::speir::spekernel;
#ifdef __riscv_v
using sk::rvv::spe_fill_n;
#else
using sk::scalar::spe_fill_n;
#endif
using core::SpineDims;

std::array<int64_t, 5> PackedShape(const SpineTensorInfo & weight, const std::string & format) {
    const auto & dims = weight.shape;
    const size_t rank = format == "nc_kc_kh_kw_nb_kb" ? 6 : format == "nc_kc_kw_nb_kb" ? 5 : 4;
    SPINE_EXPECT(weight.dtype == core::dtype::kInt8 && dims.size() >= rank &&
                     (format == "nc_kc_nb_kb" || dims.size() <= rank + 1),
                 "Default invalid packed correction weight");
    for (auto extent : dims) {
        SPINE_EXPECT(extent > 0, "Default correction weight requires positive extents");
    }
    const size_t extra = dims.size() - rank;
    int64_t      nc    = 1;
    for (size_t i = 0; i <= extra; ++i) {
        nc = detail::Multiply(nc, dims[i]);
    }
    if (format == "nc_kc_nb_kb") {
        return { nc, dims[1 + extra], 1, dims[2 + extra], dims[3 + extra] };
    }
    if (format == "nc_kc_kb_nb") {
        return { nc, dims[1 + extra], dims[2 + extra], dims[3 + extra], 1 };
    }
    if (format == "nc_kh_kw_nb") {
        return { nc, 1, detail::Multiply(dims[1 + extra], dims[2 + extra]), dims[3 + extra], 1 };
    }
    if (format == "nc_kc_kw_nb_kb") {
        return { nc, dims[1 + extra], dims[2 + extra], dims[3 + extra], dims[4 + extra] };
    }
    SPINE_EXPECT(format == "nc_kc_kh_kw_nb_kb", "Default unknown packed correction format");
    return { nc, dims[1 + extra], detail::Multiply(dims[2 + extra], dims[3 + extra]), dims[4 + extra],
             dims[5 + extra] };
}

void RequireType(const SpineTensorInfo & tensor, DLDataType dtype, int64_t count) {
    SPINE_EXPECT(tensor.dtype == dtype && detail::Product(tensor.shape) == count,
                 "Default preparation parameter shape/dtype mismatch");
}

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
        SPINE_EXPECT(outputs.size() == (kind_ == "pd_op.colsum_colscale_hp" ? 2u : 1u),
                     "Default preparation result arity mismatch");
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
        } else if (kind_ == "pd_op.col_scale") {
            SPINE_EXPECT(inputs.size() == 3, "Default col_scale requires three operands");
            channels_ = item.GetIntAttribute("channels");
            SPINE_EXPECT(channels_ > 0 && outputs[0].shape == SpineDims{ channels_ },
                         "Default invalid col_scale channels");
            RequireType(inputs[0], core::dtype::kFloat32, 1);
            RequireType(inputs[2], core::dtype::kFloat32, 1);
            scale_count_ = detail::Product(inputs[1].shape);
            SPINE_EXPECT(inputs[1].dtype == core::dtype::kFloat32 &&
                             (scale_count_ == 1 || inputs[1].shape == SpineDims{ channels_ }),
                         "Default col_scale requires scalar or per-channel scale");
            RequireType(outputs[0], core::dtype::kFloat32, channels_);
        } else if (kind_ == "pd_op.col_sum" || kind_ == "pd_op.colsum_colscale_hp") {
            const bool hp = kind_ == "pd_op.colsum_colscale_hp";
            SPINE_EXPECT(inputs.size() == (hp ? 7u : 2u), "Default column correction operand arity mismatch");
            const auto format = item.GetStringAttribute("weight_format");
            packed_           = PackedShape(inputs[0], format);
            stride_           = detail::Product(SpineDims(packed_.begin() + 1, packed_.end()));
            if (!hp) {
                RequireType(inputs[1], core::dtype::kInt8, 1);
                SPINE_EXPECT(
                    output_dtype_ == core::dtype::kInt32 && outputs[0].shape == SpineDims({ packed_[0], packed_[3] }),
                    "Default col_sum output must preserve padded channel blocks");
            } else {
                SPINE_EXPECT(format == "nc_kc_nb_kb" || format == "nc_kc_kh_kw_nb_kb",
                             "Default HP correction requires NB/KB packed order");
                const size_t rank = format == "nc_kc_nb_kb" ? 4 : 6;
                SPINE_EXPECT(inputs[0].shape.size() == rank || inputs[0].shape.size() == rank + 1,
                             "Default HP correction packed rank mismatch");
                groups_   = inputs[0].shape.size() == rank + 1 ? inputs[0].shape[0] : 1;
                channels_ = item.GetIntAttribute("channels");
                SPINE_EXPECT(
                    channels_ > 0 && channels_ % groups_ == 0 &&
                        detail::Multiply(groups_, detail::CeilDivide(channels_ / groups_, packed_[3])) == packed_[0],
                    "Default HP logical channels mismatch");
                RequireType(inputs[1], core::dtype::kFloat32, channels_);
                SPINE_EXPECT(inputs[1].shape == SpineDims{ channels_ }, "Default HP bias must use logical channels");
                RequireType(inputs[2], core::dtype::kFloat32, 1);
                RequireType(inputs[4], core::dtype::kFloat32, 1);
                RequireType(inputs[5], core::dtype::kInt8, 1);
                RequireType(inputs[6], core::dtype::kInt8, 1);
                scale_count_ = detail::Product(inputs[3].shape);
                SPINE_EXPECT(inputs[3].dtype == core::dtype::kFloat32 &&
                                 (scale_count_ == 1 || inputs[3].shape == SpineDims{ channels_ }),
                             "Default HP weight scale must be scalar or logical channel vector");
                for (const auto & output : outputs) {
                    SPINE_EXPECT(output.dtype == core::dtype::kFloat16 && output.shape == SpineDims{ channels_ },
                                 "Default HP results must be FP16 logical channel vectors");
                }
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
        } else if (worker_id == 0) {
            const auto ptr = [&](size_t slot) {
                return detail::BufferData(inputs[slot]);
            };
            if (kind_ == "pd_op.col_sum") {
                ext::spe_colsum<int8_t, int32_t>(ptr(0), destination, packed_, stride_, packed_[3], packed_[3],
                                                 *static_cast<const int8_t *>(detail::BufferData(inputs[1])));
            } else if (kind_ == "pd_op.col_scale") {
                ext::spe_col_scale<float, float>(ptr(0), ptr(1), ptr(2), destination, channels_, scale_count_);
            } else {
                const auto valid_scale = [&](size_t slot, int64_t count) {
                    const auto * scale = static_cast<const float *>(detail::BufferData(inputs[slot]));
                    for (int64_t i = 0; i < count; ++i) {
                        SPINE_EXPECT(std::isfinite(scale[i]) && scale[i] > 0,
                                     "Default HP scale must be finite and positive");
                    }
                };
                valid_scale(2, 1);
                valid_scale(3, scale_count_);
                valid_scale(4, 1);
                SPINE_EXPECT(detail::BufferData(outputs[0]) != detail::BufferData(outputs[1]),
                             "Default HP outputs must not alias");
                ext::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(
                    ptr(0), ptr(1), ptr(2), ptr(3), ptr(4), destination, detail::BufferData(outputs[1]), packed_,
                    stride_, groups_, channels_ / groups_, scale_count_,
                    *static_cast<const int8_t *>(detail::BufferData(inputs[5])),
                    *static_cast<const int8_t *>(detail::BufferData(inputs[6])));
            }
        }
    }

  private:
    std::vector<TensorLayout> input_layouts_, output_layouts_;
    std::string               kind_, name_;
    bool                      initialized_{ false };
    DLDataType                output_dtype_{ core::dtype::kFloat32 };
    int64_t  workers_{ 1 }, count_{ 0 }, bytes_{ 0 }, channels_{ 0 }, scale_count_{ 0 }, groups_{ 1 }, stride_{ 0 };
    uint64_t fill_{ 0 };
    std::vector<uint8_t>   literal_;
    std::vector<size_t>    input_bytes_, output_bytes_;
    std::array<int64_t, 5> packed_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePreparationDispatch(const std::string & kind) {
    return std::make_unique<SpinePreparationDispatch>(kind);
}

std::unique_ptr<ComputeDispatch> CreateAssignValueDispatch(std::vector<uint8_t> literal) {
    return std::make_unique<SpinePreparationDispatch>("pd_op.assign_value", std::move(literal));
}
}  // namespace spacemit::operator_impl
