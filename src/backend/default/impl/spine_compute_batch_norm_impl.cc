// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_normalization_rows.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace spacemit::operator_impl {
namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

using BatchNormKernel = void (*)(void *,
                                 int64_t,
                                 int64_t,
                                 int64_t,
                                 const float *,
                                 const float *,
                                 void *,
                                 int64_t,
                                 int64_t,
                                 int64_t,
                                 int64_t,
                                 int64_t);

bool IsFloating(DLDataType dtype) {
    return dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16;
}

BatchNormKernel SelectBatchNormKernel(uint64_t arch, DLDataType dtype) {
    SPINE_EXPECT(IsFloating(dtype), "BatchNorm floating dtype unsupported");
    const auto type =
        int(dtype == core::dtype::kFloat16 ? artifacts::SpeKernelDType::kFloat16 : artifacts::SpeKernelDType::kFloat32);
    const auto ns = artifacts::SelectSpeBatchNormSpatialNs(arch, type);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return dtype == core::dtype::kFloat16 ? &ext::rvv::spe_batch_norm_spatial<_spe_fp16_> :
                                                &ext::rvv::spe_batch_norm_spatial<float>;
    }
#endif
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "BatchNorm spatial kernel unavailable");
    return dtype == core::dtype::kFloat16 ? &ext::scalar::spe_batch_norm_spatial<_spe_fp16_> :
                                            &ext::scalar::spe_batch_norm_spatial<float>;
}

float ReadFloat(const void * base, int64_t byte_offset, DLDataType dtype) {
    const auto * ptr = static_cast<const uint8_t *>(base) + byte_offset;
    if (dtype == core::dtype::kFloat16) {
        return static_cast<float>(*reinterpret_cast<const _spe_fp16_ *>(ptr));
    }
    return *reinterpret_cast<const float *>(ptr);
}

void ComputeCoefficients(const void *                   scale,
                         const void *                   bias,
                         const void *                   mean,
                         const void *                   var,
                         const std::array<int64_t, 4> & strides,
                         DLDataType                     scale_dtype,
                         DLDataType                     stats_dtype,
                         int64_t                        channels,
                         float                          epsilon,
                         float *                        alpha,
                         float *                        beta) {
    for (int64_t c = 0; c < channels; ++c) {
        const float s       = ReadFloat(scale, c * strides[0], scale_dtype);
        const float b       = ReadFloat(bias, c * strides[1], scale_dtype);
        const float m       = ReadFloat(mean, c * strides[2], stats_dtype);
        const float v       = ReadFloat(var, c * strides[3], stats_dtype);
        const float inv_std = 1.0f / std::sqrt(v + epsilon);
        const float a       = s * inv_std;
        alpha[c]            = a;
        beta[c]             = b - a * m;
    }
}

struct SpatialView {
    int64_t batch_stride{ 0 };
    int64_t spatial_stride{ 0 };
    int64_t channel_stride{ 0 };
    bool    valid{ false };
};

SpatialView BuildSpatialView(const TensorLayout & layout, int64_t channel_axis) {
    SpatialView result;
    const auto  rank = static_cast<int64_t>(layout.shape.size());
    if (rank == 1) {
        result.batch_stride   = 0;
        result.spatial_stride = layout.element_bytes;
        result.channel_stride = layout.strides[0];
        result.valid          = true;
        return result;
    }
    if (rank == 2) {
        result.batch_stride   = layout.strides[0];
        result.spatial_stride = layout.element_bytes;
        result.channel_stride = layout.strides[1];
        result.valid          = true;
        return result;
    }
    result.batch_stride   = layout.strides[0];
    result.channel_stride = layout.strides[channel_axis];
    int64_t extent        = 1;
    for (int64_t axis = rank - 1; axis >= 1; --axis) {
        if (axis == channel_axis || layout.shape[axis] == 1) {
            continue;
        }
        if (!result.spatial_stride) {
            result.spatial_stride = layout.strides[axis];
        } else if (layout.strides[axis] != detail::Multiply(extent, result.spatial_stride)) {
            return result;
        }
        extent = detail::Multiply(extent, layout.shape[axis]);
    }
    if (!result.spatial_stride) {
        result.spatial_stride = layout.element_bytes;
    }
    result.valid = true;
    return result;
}

class SpineBatchNormDispatch final : public ComputeDispatch {
  public:
    SpineBatchNormDispatch(const OperatorItem &                 item,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output,
                           const NativeKernelOptions &          options) :
        arch_(options.arch),
        dtype_(inputs.empty() ? core::dtype::kUndefined : inputs[0].dtype),
        scale_dtype_(inputs.size() > 1 ? inputs[1].dtype : core::dtype::kUndefined),
        stats_dtype_(inputs.size() > 3 ? inputs[3].dtype : core::dtype::kUndefined),
        channel_axis_attr_(item.GetIntAttribute("channel_axis", -1)),
        epsilon_(item.GetFloatAttribute("epsilon", 1e-5f)) {
        SPINE_EXPECT(item.OpType() == "pd_op.batch_norm", "BatchNorm dispatch received unexpected op {}",
                     item.OpType());
        SPINE_EXPECT(inputs.size() == 5 && item.HasInput(0) && item.HasInput(1) && item.HasInput(2) &&
                         item.HasInput(3) && item.HasInput(4),
                     "BatchNorm requires five inputs");
        SPINE_EXPECT(IsFloating(dtype_) && output.dtype == dtype_ && IsFloating(scale_dtype_) &&
                         inputs[2].dtype == scale_dtype_ && IsFloating(stats_dtype_) && inputs[4].dtype == stats_dtype_,
                     "BatchNorm floating dtype unsupported");
        SPINE_EXPECT(std::isfinite(epsilon_) && epsilon_ >= 0.0f, "BatchNorm epsilon must be finite and nonnegative");
        kernel_ = SelectBatchNormKernel(arch_, dtype_);

        const bool all_constant = item.IsConstantInput(1) && item.IsConstantInput(2) && item.IsConstantInput(3) &&
                                  item.IsConstantInput(4) && item.GetInput(1).data && item.GetInput(2).data &&
                                  item.GetInput(3).data && item.GetInput(4).data;
        if (all_constant) {
            SPINE_EXPECT(inputs[1].shape.size() == 1 && inputs[2].shape == inputs[1].shape &&
                             inputs[3].shape == inputs[1].shape && inputs[4].shape == inputs[1].shape,
                         "BatchNorm parameter shapes must be matching 1D vectors");
            const int64_t channels = inputs[1].shape[0];
            if (channels > 0) {
                std::array<int64_t, 4> strides{};
                for (size_t i = 0; i < 4; ++i) {
                    const auto layout = detail::Layout(inputs[i + 1]);
                    strides[i]        = layout.strides[0];
                }
                const_alpha_.resize(static_cast<size_t>(channels));
                const_beta_.resize(static_cast<size_t>(channels));
                ComputeCoefficients(item.GetInput(1).data, item.GetInput(2).data, item.GetInput(3).data,
                                    item.GetInput(4).data, strides, scale_dtype_, stats_dtype_, channels, epsilon_,
                                    const_alpha_.data(), const_beta_.data());
                const_channels_ = channels;
                const_coeffs_   = true;
            }
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "batch_norm"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(item.OpType() == "pd_op.batch_norm" && options.arch == arch_ && inputs.size() == 5 &&
                         inputs[0].dtype == dtype_ && output.dtype == dtype_ && inputs[1].dtype == scale_dtype_ &&
                         inputs[2].dtype == scale_dtype_ && inputs[3].dtype == stats_dtype_ &&
                         inputs[4].dtype == stats_dtype_ && inputs[0].shape == output.shape &&
                         item.GetIntAttribute("channel_axis", -1) == channel_axis_attr_ &&
                         item.GetFloatAttribute("epsilon", 1e-5f) == epsilon_,
                     "BatchNorm redispatch changed its kernel contract");
        const auto &  shape = inputs[0].shape;
        const int64_t rank  = static_cast<int64_t>(shape.size());
        SPINE_EXPECT(rank >= 1, "BatchNorm requires rank >= 1");
        const int64_t axis = detail::TensorAxis(channel_axis_attr_, shape.size());
        const bool    valid_axis =
            (rank == 1 && axis == 0) || (rank == 2 && axis == 1) || (rank >= 3 && (axis == 1 || axis == rank - 1));
        SPINE_EXPECT(valid_axis, "BatchNorm channel axis {} invalid for rank {}", axis, rank);

        channels_ = shape[axis];
        SPINE_EXPECT(!const_coeffs_ || channels_ == const_channels_,
                     "BatchNorm constant parameter channel count changed");
        for (size_t slot = 1; slot < 5; ++slot) {
            SPINE_EXPECT(item.HasInput(slot) && inputs[slot].shape == core::SpineDims{ channels_ },
                         "BatchNorm parameter shape mismatch");
            param_layouts_[slot - 1] = detail::Layout(inputs[slot]);
        }
        in_layout_       = detail::Layout(inputs[0]);
        out_layout_      = detail::Layout(output);
        channel_axis_    = axis;
        channel_last_    = axis == rank - 1;
        batch_           = rank == 1 ? 1 : shape[0];
        spatial_         = 1;
        channel_divisor_ = 1;
        for (int64_t d = 1; d < rank; ++d) {
            if (d != axis) {
                spatial_ = detail::Multiply(spatial_, shape[d]);
            }
        }
        for (int64_t d = axis + 1; d < rank; ++d) {
            channel_divisor_ = detail::Multiply(channel_divisor_, shape[d]);
        }
        in_view_  = BuildSpatialView(in_layout_, axis);
        out_view_ = BuildSpatialView(out_layout_, axis);
        direct_   = in_view_.valid && out_view_.valid;
        if (direct_ && channel_last_ && batch_ > 1) {
            if (spatial_ == 1) {
                spatial_                 = batch_;
                batch_                   = 1;
                in_view_.spatial_stride  = in_view_.batch_stride;
                out_view_.spatial_stride = out_view_.batch_stride;
            } else if (in_view_.batch_stride == detail::Multiply(spatial_, in_view_.spatial_stride) &&
                       out_view_.batch_stride == detail::Multiply(spatial_, out_view_.spatial_stride)) {
                spatial_ = detail::Multiply(batch_, spatial_);
                batch_   = 1;
            }
        }
        workers_ = options.workers;
        scratch_.Reset(options);
        if (!const_coeffs_ && in_layout_.count > 0) {
            const int64_t coeff_bytes = detail::Multiply(channels_, int64_t(sizeof(float)));
            alpha_offset_             = scratch_.Reserve(coeff_bytes);
            beta_offset_              = scratch_.Reserve(coeff_bytes);
        } else {
            alpha_offset_ = 0;
            beta_offset_  = 0;
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (in_layout_.count == 0) {
            return;
        }
        auto * x_data = detail::BufferData(inputs[0]);
        auto * y_data = detail::BufferData(outputs[0]);
        SPINE_EXPECT(x_data && y_data, "BatchNorm missing activation binding");
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(x_data, in_layout_, y_data, out_layout_, dtype_);
            for (size_t i = 0; i < 4; ++i) {
                SPINE_EXPECT(!LayoutsOverlap(detail::BufferData(inputs[i + 1]), param_layouts_[i].span, y_data,
                                             out_layout_.span),
                             "BatchNorm output cannot alias parameter storage");
            }
        }

        const float * alpha = nullptr;
        const float * beta  = nullptr;
        if (const_coeffs_) {
            alpha = const_alpha_.data();
            beta  = const_beta_.data();
        } else {
            auto * scratch  = scratch_.Storage(workspace, worker_id, context);
            auto * alpha_ws = reinterpret_cast<float *>(scratch + alpha_offset_);
            auto * beta_ws  = reinterpret_cast<float *>(scratch + beta_offset_);
            for (size_t i = 1; i < 5; ++i) {
                SPINE_EXPECT(detail::BufferData(inputs[i]), "BatchNorm missing parameter binding");
            }
            const std::array<int64_t, 4> strides{ param_layouts_[0].strides[0], param_layouts_[1].strides[0],
                                                  param_layouts_[2].strides[0], param_layouts_[3].strides[0] };
            ComputeCoefficients(detail::BufferData(inputs[1]), detail::BufferData(inputs[2]),
                                detail::BufferData(inputs[3]), detail::BufferData(inputs[4]), strides, scale_dtype_,
                                stats_dtype_, channels_, epsilon_, alpha_ws, beta_ws);
            alpha = alpha_ws;
            beta  = beta_ws;
        }

        if (direct_) {
            RunDirect(static_cast<uint8_t *>(x_data), static_cast<uint8_t *>(y_data), alpha, beta, worker_id,
                      worker_num);
        } else {
            RunStrided(x_data, y_data, alpha, beta, worker_id, worker_num);
        }
    }

  private:
    void RunDirect(uint8_t *     x_data,
                   uint8_t *     y_data,
                   const float * alpha,
                   const float * beta,
                   int64_t       worker_id,
                   int64_t       worker_num) const {
        if (channel_last_) {
            const int64_t total_spatial = batch_ * spatial_;
            if (total_spatial >= worker_num || channels_ <= 1) {
                const int64_t begin = detail::PartitionStart(total_spatial, worker_id, worker_num);
                const int64_t end   = detail::PartitionStart(total_spatial, worker_id + 1, worker_num);
                for (int64_t pos = begin; pos < end;) {
                    const int64_t n     = pos / spatial_;
                    const int64_t s     = pos % spatial_;
                    const int64_t chunk = std::min(end - pos, spatial_ - s);
                    kernel_(x_data + n * in_view_.batch_stride + s * in_view_.spatial_stride, 0,
                            in_view_.spatial_stride, in_view_.channel_stride, alpha, beta,
                            y_data + n * out_view_.batch_stride + s * out_view_.spatial_stride, 0,
                            out_view_.spatial_stride, out_view_.channel_stride, chunk, channels_);
                    pos += chunk;
                }
            } else {
                const int64_t c_begin = detail::PartitionStart(channels_, worker_id, worker_num);
                const int64_t c_end   = detail::PartitionStart(channels_, worker_id + 1, worker_num);
                if (c_begin == c_end) {
                    return;
                }
                const int64_t c_count = c_end - c_begin;
                for (int64_t n = 0; n < batch_; ++n) {
                    kernel_(x_data + n * in_view_.batch_stride + c_begin * in_view_.channel_stride, 0,
                            in_view_.spatial_stride, in_view_.channel_stride, alpha + c_begin, beta + c_begin,
                            y_data + n * out_view_.batch_stride + c_begin * out_view_.channel_stride, 0,
                            out_view_.spatial_stride, out_view_.channel_stride, spatial_, c_count);
                }
            }
            return;
        }

        const int64_t total_planes = batch_ * channels_;
        if (total_planes >= worker_num || spatial_ <= 1) {
            const int64_t begin = detail::PartitionStart(total_planes, worker_id, worker_num);
            const int64_t end   = detail::PartitionStart(total_planes, worker_id + 1, worker_num);
            for (int64_t pos = begin; pos < end;) {
                const int64_t n       = pos / channels_;
                const int64_t c_begin = pos % channels_;
                const int64_t c_count = std::min(end - pos, channels_ - c_begin);
                kernel_(x_data + n * in_view_.batch_stride + c_begin * in_view_.channel_stride, 0,
                        in_view_.spatial_stride, in_view_.channel_stride, alpha + c_begin, beta + c_begin,
                        y_data + n * out_view_.batch_stride + c_begin * out_view_.channel_stride, 0,
                        out_view_.spatial_stride, out_view_.channel_stride, spatial_, c_count);
                pos += c_count;
            }
        } else {
            const int64_t s_begin = detail::PartitionStart(spatial_, worker_id, worker_num);
            const int64_t s_end   = detail::PartitionStart(spatial_, worker_id + 1, worker_num);
            if (s_begin == s_end) {
                return;
            }
            const int64_t s_count = s_end - s_begin;
            for (int64_t n = 0; n < batch_; ++n) {
                kernel_(x_data + n * in_view_.batch_stride + s_begin * in_view_.spatial_stride, 0,
                        in_view_.spatial_stride, in_view_.channel_stride, alpha, beta,
                        y_data + n * out_view_.batch_stride + s_begin * out_view_.spatial_stride, 0,
                        out_view_.spatial_stride, out_view_.channel_stride, s_count, channels_);
            }
        }
    }

    void RunStrided(const void *  x_data,
                    void *        y_data,
                    const float * alpha,
                    const float * beta,
                    int64_t       worker_id,
                    int64_t       worker_num) const {
        const int64_t begin = detail::PartitionStart(in_layout_.count, worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(in_layout_.count, worker_id + 1, worker_num);
        const auto *  in_b  = static_cast<const uint8_t *>(x_data);
        auto *        out_b = static_cast<uint8_t *>(y_data);
        if (dtype_ == core::dtype::kFloat16) {
            for (int64_t i = begin; i < end; ++i) {
                const int64_t c = (i / channel_divisor_) % channels_;
                const float v = static_cast<float>(*reinterpret_cast<const _spe_fp16_ *>(in_b + in_layout_.Offset(i)));
                *reinterpret_cast<_spe_fp16_ *>(out_b + out_layout_.Offset(i)) =
                    static_cast<_spe_fp16_>(alpha[c] * v + beta[c]);
            }
        } else {
            for (int64_t i = begin; i < end; ++i) {
                const int64_t c = (i / channel_divisor_) % channels_;
                const float   v = *reinterpret_cast<const float *>(in_b + in_layout_.Offset(i));
                *reinterpret_cast<float *>(out_b + out_layout_.Offset(i)) = alpha[c] * v + beta[c];
            }
        }
    }

    const uint64_t               arch_;
    const DLDataType             dtype_, scale_dtype_, stats_dtype_;
    const int64_t                channel_axis_attr_;
    const float                  epsilon_;
    BatchNormKernel              kernel_{ nullptr };
    bool                         const_coeffs_{ false };
    int64_t                      const_channels_{ 0 };
    std::vector<float>           const_alpha_, const_beta_;
    TensorLayout                 in_layout_, out_layout_;
    std::array<TensorLayout, 4>  param_layouts_;
    SpatialView                  in_view_, out_view_;
    detail::NormalizationScratch scratch_;
    int64_t                      channel_axis_{ 0 }, batch_{ 1 }, spatial_{ 1 }, channels_{ 0 }, channel_divisor_{ 1 };
    int64_t                      workers_{ 1 }, alpha_offset_{ 0 }, beta_offset_{ 0 };
    bool                         channel_last_{ true }, direct_{ false };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateBatchNormDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return std::make_unique<SpineBatchNormDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
