// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/column_preparation_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace ext = mlir::speir::spekernel_ext;

std::pair<int64_t, int64_t> ColumnRange(int64_t                count,
                                        int64_t                worker,
                                        int64_t                workers,
                                        const spert::Context * context) {
    if (!context) {
        return { 0, worker == 0 ? count : 0 };
    }
    return { detail::PartitionStart(count, worker, workers), detail::PartitionStart(count, worker + 1, workers) };
}

template <size_t N>
void ValidateColumnBindings(const std::array<TensorLayout, N> & layouts,
                            const std::vector<DLTensor *> &     inputs,
                            const TensorLayout &                output_layout,
                            const void *                        output) {
    output_layout.ValidateBase(output);
    for (size_t i = 0; i < N; ++i) {
        const auto * input = detail::BufferData(inputs[i]);
        layouts[i].ValidateBase(input);
        SPINE_EXPECT(!LayoutsOverlap(input, layouts[i].span, output, output_layout.span),
                     "Default column preparation output overlaps an input");
    }
}

class SpineColSumDispatch final : public ComputeDispatch {
  public:
    explicit SpineColSumDispatch([[maybe_unused]] uint64_t arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (SpineArchInfoDef{ arch }.fields.core_ext_info.fields.rvv) {
            kernel_ = ext::rvv::spe_colsum<int8_t, int32_t>;
        }
#endif
    }

    std::string_view Name() const override { return "col_sum"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1),
                     "Default col_sum requires packed weights and zero point");
        packed_ = detail::PackedCorrectionShape(inputs[0], item.GetStringAttribute("weight_format"));
        detail::RequirePreparationScalar(inputs[1]);
        SPINE_EXPECT(output.shape == core::SpineDims({ packed_[0], packed_[3] }),
                     "Default col_sum output must preserve padded channel blocks");
        inputs_ = { detail::Layout(inputs[0]), detail::Layout(inputs[1]) };
        output_ = detail::Layout(output);
        SPINE_EXPECT(inputs_[0].Compact(), "Default col_sum requires compact packed weights");
        weight_block_stride_ = inputs_[0].count / packed_[0];
        result_block_stride_ = output_.strides[0] / sizeof(int32_t);
        workers_             = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t          worker,
             int64_t          workers,
             spert::Context * context) const override {
        detail::ValidateWorker(worker, workers, workers_);
        const auto [begin, end] = ColumnRange(packed_[0], worker, workers, context);
        if (begin == end) {
            return;
        }
        auto * result = static_cast<int32_t *>(detail::BufferData(outputs[0]));
        if (!bindings_validated_) {
            ValidateColumnBindings(inputs_, inputs, output_, result);
        }
        auto *     weights = static_cast<int8_t *>(detail::BufferData(inputs[0]));
        const auto zp      = *static_cast<const int8_t *>(detail::BufferData(inputs[1]));
        auto       shape   = packed_;
        shape[0]           = end - begin;
        kernel_(weights + begin * weight_block_stride_, result + begin * result_block_stride_, shape,
                weight_block_stride_, result_block_stride_, shape[3], zp);
    }

  private:
    std::array<TensorLayout, 2> inputs_;
    TensorLayout                output_;
    std::array<int64_t, 5>      packed_{};
    int64_t                     weight_block_stride_{ 0 }, result_block_stride_{ 0 }, workers_{ 1 };
    decltype(&ext::scalar::spe_colsum<int8_t, int32_t>) kernel_{ ext::scalar::spe_colsum<int8_t, int32_t> };
};

class SpineColScaleDispatch final : public ComputeDispatch {
  public:
    explicit SpineColScaleDispatch([[maybe_unused]] uint64_t arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (SpineArchInfoDef{ arch }.fields.core_ext_info.fields.rvv) {
            kernel_ = ext::rvv::spe_col_scale<float, float>;
        }
#endif
    }

    std::string_view Name() const override { return "col_scale"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 3 && item.HasInput(0) && item.HasInput(1) && item.HasInput(2),
                     "Default col_scale requires input, weight and output scales");
        channels_ = item.GetIntAttribute("channels");
        SPINE_EXPECT(channels_ > 0 && output.shape == core::SpineDims{ channels_ }, "Default invalid col_scale result");
        detail::RequirePreparationScalar(inputs[0]);
        detail::RequirePreparationScalar(inputs[2]);
        broadcast_ = detail::Product(inputs[1].shape) == 1;
        SPINE_EXPECT(broadcast_ || inputs[1].shape == output.shape,
                     "Default col_scale requires scalar or per-channel weight scale");
        inputs_  = { detail::Layout(inputs[0]), detail::Layout(inputs[1]), detail::Layout(inputs[2]) };
        output_  = detail::Layout(output);
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t          worker,
             int64_t          workers,
             spert::Context * context) const override {
        detail::ValidateWorker(worker, workers, workers_);
        const auto [begin, end] = ColumnRange(channels_, worker, workers, context);
        if (begin == end) {
            return;
        }
        auto * result = static_cast<float *>(detail::BufferData(outputs[0]));
        if (!bindings_validated_) {
            ValidateColumnBindings(inputs_, inputs, output_, result);
        }
        auto *     weight = static_cast<float *>(detail::BufferData(inputs[1]));
        const auto count  = end - begin;
        kernel_(detail::BufferData(inputs[0]), weight + (broadcast_ ? 0 : begin), detail::BufferData(inputs[2]),
                result + begin, count, broadcast_ ? 1 : count);
    }

  private:
    std::array<TensorLayout, 3>                         inputs_;
    TensorLayout                                        output_;
    int64_t                                             channels_{ 0 }, workers_{ 1 };
    bool                                                broadcast_{ false };
    decltype(&ext::scalar::spe_col_scale<float, float>) kernel_{ ext::scalar::spe_col_scale<float, float> };
};

class SpineColsumColscaleHpDispatch final : public ComputeDispatch {
  public:
    explicit SpineColsumColscaleHpDispatch([[maybe_unused]] uint64_t arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (SpineArchInfoDef{ arch }.fields.core_ext_info.fields.rvv) {
            kernel_ = ext::rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>;
        }
#endif
    }

    std::string_view Name() const override { return "colsum_colscale_hp"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == inputs_.size() && outputs.size() == outputs_.size(),
                     "Default HP correction operand/result arity mismatch");
        const auto format = item.GetStringAttribute("weight_format");
        SPINE_EXPECT(format == "nc_kc_nb_kb" || format == "nc_kc_kh_kw_nb_kb",
                     "Default HP correction requires NB/KB packed order");
        const size_t rank = format == "nc_kc_nb_kb" ? 4 : 6;
        SPINE_EXPECT(inputs[0].shape.size() == rank || inputs[0].shape.size() == rank + 1,
                     "Default HP correction packed rank mismatch");
        packed_             = detail::PackedCorrectionShape(inputs[0], format);
        groups_             = inputs[0].shape.size() == rank + 1 ? inputs[0].shape[0] : 1;
        const auto channels = item.GetIntAttribute("channels");
        SPINE_EXPECT(channels > 0 && channels % groups_ == 0, "Default HP logical channels mismatch");
        channels_per_group_ = channels / groups_;
        blocks_per_group_   = detail::CeilDivide(channels_per_group_, packed_[3]);
        SPINE_EXPECT(detail::Multiply(groups_, blocks_per_group_) == packed_[0],
                     "Default HP packed group count mismatch");
        SPINE_EXPECT(inputs[1].shape == core::SpineDims{ channels }, "Default HP bias must use logical F32 channels");
        detail::RequirePreparationScalar(inputs[2]);
        detail::RequirePreparationScalar(inputs[4]);
        detail::RequirePreparationScalar(inputs[5]);
        detail::RequirePreparationScalar(inputs[6]);
        scale_count_ = detail::Product(inputs[3].shape);
        SPINE_EXPECT(scale_count_ == 1 || inputs[3].shape == core::SpineDims{ channels },
                     "Default HP weight scale must be scalar or a logical channel vector");
        for (size_t i = 0; i < inputs_.size(); ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default HP correction requires all seven operands");
            inputs_[i] = detail::Layout(inputs[i]);
        }
        for (size_t i = 0; i < outputs_.size(); ++i) {
            SPINE_EXPECT(outputs[i].shape == core::SpineDims{ channels },
                         "Default HP results must be FP16 logical channel vectors");
            outputs_[i] = detail::Layout(outputs[i]);
        }
        SPINE_EXPECT(inputs_[0].Compact(), "Default HP correction requires compact packed weights");
        weight_block_stride_ = inputs_[0].count / packed_[0];
        workers_             = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t          worker,
             int64_t          workers,
             spert::Context * context) const override {
        detail::ValidateWorker(worker, workers, workers_);
        const auto [begin, end] = ColumnRange(packed_[0], worker, workers, context);
        if (begin == end) {
            return;
        }
        auto * hp_bias  = static_cast<_spe_fp16_ *>(detail::BufferData(outputs[0]));
        auto * hp_scale = static_cast<_spe_fp16_ *>(detail::BufferData(outputs[1]));
        if (!bindings_validated_) {
            ValidateColumnBindings(inputs_, inputs, outputs_[0], hp_bias);
            ValidateColumnBindings(inputs_, inputs, outputs_[1], hp_scale);
            SPINE_EXPECT(!LayoutsOverlap(hp_bias, outputs_[0].span, hp_scale, outputs_[1].span),
                         "Default HP correction outputs overlap");
        }
        const auto ptr = [&](size_t slot) {
            return detail::BufferData(inputs[slot]);
        };
        for (const size_t slot : { 2u, 3u, 4u }) {
            const auto * scale = static_cast<const float *>(ptr(slot));
            const auto   count = slot == 3 ? scale_count_ : 1;
            for (int64_t i = 0; i < count; ++i) {
                SPINE_EXPECT(std::isfinite(scale[i]) && scale[i] > 0, "Default HP scale must be finite and positive");
            }
        }
        const auto in_zp         = *static_cast<const int8_t *>(ptr(5));
        const auto out_zp        = *static_cast<const int8_t *>(ptr(6));
        auto *     weights       = static_cast<int8_t *>(ptr(0));
        auto *     bias          = static_cast<float *>(ptr(1));
        auto *     weight_scales = static_cast<float *>(ptr(3));
        if (begin == 0 && end == packed_[0]) {
            kernel_(weights, bias, ptr(2), weight_scales, ptr(4), hp_bias, hp_scale, packed_, weight_block_stride_,
                    groups_, channels_per_group_, scale_count_, in_zp, out_zp);
            return;
        }
        const bool broadcast = scale_count_ == 1;
        // The kernel writes logical channels, so split a slice at each group tail.
        for (auto block = begin; block < end;) {
            const auto group       = block / blocks_per_group_;
            const auto first_local = block % blocks_per_group_;
            const auto block_count = std::min(end - block, blocks_per_group_ - first_local);
            const auto first_col   = first_local * packed_[3];
            const auto columns     = std::min(channels_per_group_ - first_col, block_count * packed_[3]);
            const auto offset      = group * channels_per_group_ + first_col;
            auto       shape       = packed_;
            shape[0]               = block_count;
            kernel_(weights + block * weight_block_stride_, bias + offset, ptr(2),
                    weight_scales + (broadcast ? 0 : offset), ptr(4), hp_bias + offset, hp_scale + offset, shape,
                    weight_block_stride_, 1, columns, broadcast ? 1 : columns, in_zp, out_zp);
            block += block_count;
        }
    }

  private:
    std::array<TensorLayout, 7> inputs_;
    std::array<TensorLayout, 2> outputs_;
    std::array<int64_t, 5>      packed_{};
    int64_t groups_{ 1 }, channels_per_group_{ 0 }, blocks_per_group_{ 0 }, weight_block_stride_{ 0 },
        scale_count_{ 0 }, workers_{ 1 };
    decltype(&ext::scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>) kernel_{
        ext::scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>
    };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateColSumDispatch(const OperatorItem &,
                                                      const std::vector<SpineTensorInfo> & inputs,
                                                      const SpineTensorInfo &              output,
                                                      const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 2 && inputs[0].dtype == core::dtype::kInt8 && inputs[1].dtype == core::dtype::kInt8 &&
                     output.dtype == core::dtype::kInt32,
                 "Default col_sum requires INT8 weights and zero point with INT32 sums");
    return std::make_unique<SpineColSumDispatch>(options.arch);
}

std::unique_ptr<ComputeDispatch> CreateColScaleDispatch(const OperatorItem &,
                                                        const std::vector<SpineTensorInfo> & inputs,
                                                        const SpineTensorInfo &              output,
                                                        const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 3 && inputs[0].dtype == core::dtype::kFloat32 &&
                     inputs[1].dtype == core::dtype::kFloat32 && inputs[2].dtype == core::dtype::kFloat32 &&
                     output.dtype == core::dtype::kFloat32,
                 "Default col_scale requires FP32 scales");
    return std::make_unique<SpineColScaleDispatch>(options.arch);
}

std::unique_ptr<ComputeDispatch> CreateColsumColscaleHpDispatch(const OperatorItem &,
                                                                const std::vector<SpineTensorInfo> & inputs,
                                                                const std::vector<SpineTensorInfo> & outputs,
                                                                const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 7 && outputs.size() == 2 && inputs[0].dtype == core::dtype::kInt8 &&
                     inputs[1].dtype == core::dtype::kFloat32 && inputs[2].dtype == core::dtype::kFloat32 &&
                     inputs[3].dtype == core::dtype::kFloat32 && inputs[4].dtype == core::dtype::kFloat32 &&
                     inputs[5].dtype == core::dtype::kInt8 && inputs[6].dtype == core::dtype::kInt8 &&
                     outputs[0].dtype == core::dtype::kFloat16 && outputs[1].dtype == core::dtype::kFloat16,
                 "Default HP correction requires INT8 weights/zero points, FP32 bias/scales and FP16 results");
    return std::make_unique<SpineColsumColscaleHpDispatch>(options.arch);
}
}  // namespace spacemit::operator_impl
