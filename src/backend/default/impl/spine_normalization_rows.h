// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl::detail {
// Geometry and byte movement only. The templated normalization dispatch owns
// arithmetic selection, operand contracts and optional outputs.
class NormalizationRows {
  public:
    void Suffix(const SpineTensorInfo & input, int64_t axis) {
        shape_   = input.shape;
        axis_    = TensorAxis(axis, shape_.size());
        columns_ = 1;
        for (size_t i = axis_; i < shape_.size(); ++i) {
            columns_ = Multiply(columns_, shape_[i]);
        }
        SPINE_EXPECT(columns_ > 0, "Normalization region must be nonempty");
        rows_    = Product(shape_) / columns_;
        spatial_ = false;
        linear_  = true;
    }

    void Spatial(const SpineTensorInfo & input, int64_t channel_axis, int64_t groups, bool group_affine) {
        shape_          = input.shape;
        const auto axis = TensorAxis(channel_axis, shape_.size());
        SPINE_EXPECT(shape_.size() >= 3 && (axis == 1 || axis == int64_t(shape_.size()) - 1),
                     "Normalization channel axis invalid");
        axis_         = axis;
        spatial_      = true;
        channel_last_ = axis == int64_t(shape_.size()) - 1;
        features_     = shape_[axis];
        groups_       = groups;
        group_affine_ = group_affine;
        SPINE_EXPECT(groups_ > 0 && features_ > 0 && features_ % groups_ == 0, "Normalization group/channel mismatch");
        group_channels_   = features_ / groups_;
        spatial_elements_ = 1;
        for (size_t i = 1; i < shape_.size(); ++i) {
            if (int64_t(i) != axis) {
                spatial_elements_ = Multiply(spatial_elements_, shape_[i]);
            }
        }
        columns_ = Multiply(group_channels_, spatial_elements_);
        SPINE_EXPECT(columns_ > 0, "Normalization region must be nonempty");
        rows_   = Multiply(shape_[0], groups_);
        linear_ = !channel_last_ || groups_ == 1 || spatial_elements_ == 1;
    }

    int64_t Count() const { return rows_; }

    int64_t Columns() const { return columns_; }

    int64_t AffineCount() const { return group_affine_ ? groups_ : features_; }

    int64_t Groups() const { return groups_; }

    int64_t Features() const { return features_; }

    int64_t GroupChannels() const { return group_channels_; }

    int64_t SpatialElements() const { return spatial_elements_; }

    bool ChannelLast() const { return channel_last_; }

    bool DirectRow(const TensorLayout & layout) const { return Direct(layout); }

    bool DirectBroadcast(const TensorLayout & layout) const { return LinearBroadcast(layout); }

    int64_t RowOffset(const TensorLayout & layout, int64_t row) const { return layout.Offset(Index(row, 0)); }

    struct SpatialView {
        int64_t batch_stride{ 0 }, spatial_stride{ 0 }, channel_stride{ 0 };
        bool    valid{ false };
    };

    SpatialView Matrix(const TensorLayout & layout) const {
        SpatialView result;
        result.batch_stride   = layout.strides[0];
        result.channel_stride = layout.strides[axis_];
        int64_t extent        = 1;
        for (size_t i = shape_.size(); i-- > 1;) {
            if (int64_t(i) == axis_ || shape_[i] == 1) {
                continue;
            }
            if (!result.spatial_stride) {
                result.spatial_stride = layout.strides[i];
            } else if (layout.strides[i] != Multiply(extent, result.spatial_stride)) {
                return result;
            }
            extent = Multiply(extent, shape_[i]);
        }
        if (!result.spatial_stride) {
            result.spatial_stride = layout.element_bytes;
        }
        result.valid = true;
        return result;
    }

    // Consecutive prefix rows can be batched only up to a real pitch break.
    int64_t RowRun(const TensorLayout & layout, int64_t row, int64_t end, int64_t & pitch) const {
        pitch              = Multiply(columns_, layout.element_bytes);
        int64_t count      = 1;
        bool    have_pitch = false;
        for (size_t i = axis_; i-- > 0;) {
            if (shape_[i] == 1) {
                continue;
            }
            if (!have_pitch) {
                pitch      = layout.strides[i];
                have_pitch = true;
            } else if (layout.strides[i] != Multiply(count, pitch)) {
                break;
            }
            count = Multiply(count, shape_[i]);
        }
        return std::min(end - row, count - row % count);
    }

    int64_t AffineRun(const TensorLayout & layout, int64_t row, int64_t end) const {
        const auto missing = shape_.size() - layout.shape.size();
        int64_t    count   = 1;
        for (size_t i = axis_; i-- > 0;) {
            if (i >= missing && layout.shape[i - missing] != 1) {
                break;
            }
            count = Multiply(count, shape_[i]);
        }
        return std::min(end - row, count - row % count);
    }

    void ValidateBroadcast(const TensorLayout & parameter) const {
        SPINE_EXPECT(parameter.shape.size() <= shape_.size(), "Normalization broadcast rank mismatch");
        const auto missing = shape_.size() - parameter.shape.size();
        for (size_t i = 0; i < parameter.shape.size(); ++i) {
            SPINE_EXPECT(parameter.shape[i] == 1 || parameter.shape[i] == shape_[i + missing],
                         "Normalization broadcast shape mismatch");
        }
    }

    void * Gather(void * source, const TensorLayout & layout, int64_t row, void * scratch) const {
        if (Direct(layout)) {
            return static_cast<uint8_t *>(source) + layout.Offset(Index(row, 0));
        }
        for (int64_t c = 0; c < columns_; ++c) {
            Copy(scratch, c * layout.element_bytes, source, layout.Offset(Index(row, c)), layout.element_bytes);
        }
        return scratch;
    }

    void * GatherBroadcast(void * source, const TensorLayout & layout, int64_t row, void * scratch) const {
        if (LinearBroadcast(layout)) {
            return static_cast<uint8_t *>(source) + layout.Offset(BroadcastIndex(Index(row, 0), layout.shape));
        }
        for (int64_t c = 0; c < columns_; ++c) {
            Copy(scratch, c * layout.element_bytes, source, layout.Offset(BroadcastIndex(Index(row, c), layout.shape)),
                 layout.element_bytes);
        }
        return scratch;
    }

    void * Output(void * target, const TensorLayout & layout, int64_t row, void * scratch) const {
        return Direct(layout) ? static_cast<uint8_t *>(target) + layout.Offset(Index(row, 0)) : scratch;
    }

    void Scatter(void * source, void * target, const TensorLayout & layout, int64_t row) const {
        if (source == Output(target, layout, row, nullptr)) {
            return;
        }
        for (int64_t c = 0; c < columns_; ++c) {
            Copy(target, layout.Offset(Index(row, c)), source, c * layout.element_bytes, layout.element_bytes);
        }
    }

  private:
    static void Copy(void * target, int64_t target_offset, void * source, int64_t source_offset, int64_t bytes) {
        spe_memcpy(static_cast<uint8_t *>(target) + target_offset, static_cast<const uint8_t *>(source) + source_offset,
                   bytes);
    }

    bool Direct(const TensorLayout & layout) const { return linear_ && layout.ContiguousElements() >= columns_; }

    bool LinearBroadcast(const TensorLayout & layout) const {
        if (layout.ContiguousElements() < columns_) {
            return false;
        }
        const auto missing = shape_.size() - layout.shape.size();
        for (size_t i = axis_; i < shape_.size(); ++i) {
            if (shape_[i] != 1 && (i < missing || layout.shape[i - missing] != shape_[i])) {
                return false;
            }
        }
        return true;
    }

    int64_t Index(int64_t row, int64_t column) const {
        if (!spatial_ || !channel_last_) {
            return row * columns_ + column;
        }
        return (row / groups_ * spatial_elements_ + column / group_channels_) * features_ +
               row % groups_ * group_channels_ + column % group_channels_;
    }

    int64_t BroadcastIndex(int64_t index, const core::SpineDims & parameter) const {
        int64_t    result = 0, pitch = 1;
        const auto missing = shape_.size() - parameter.size();
        for (size_t i = shape_.size(); i-- > 0;) {
            const auto coordinate = index % shape_[i];
            index /= shape_[i];
            if (i >= missing) {
                const auto extent = parameter[i - missing];
                result += (extent == 1 ? 0 : coordinate) * pitch;
                pitch *= extent;
            }
        }
        return result;
    }

    core::SpineDims shape_;
    int64_t         rows_{ 0 }, columns_{ 0 }, axis_{ 0 }, groups_{ 1 }, features_{ 1 }, group_channels_{ 1 },
        spatial_elements_{ 1 };
    bool spatial_{ false }, channel_last_{ false }, group_affine_{ false }, linear_{ false };
};

// Every worker has a complete row. TCM is optional; the external memory plan
// always reserves the fallback, including context-free execution.
class NormalizationScratch {
  public:
    void Reset(const NativeKernelOptions & options) {
        worker_bytes_ = 0;
        workers_      = options.workers;
        tcm_bytes_    = options.shared_mem_bytes;
    }

    int64_t Reserve(int64_t bytes) {
        const auto offset = worker_bytes_;
        worker_bytes_     = Add(worker_bytes_, Align(bytes));
        return offset;
    }

    size_t WorkspaceBytes() const { return Multiply(worker_bytes_, workers_); }

    uint8_t * Storage(void * workspace, int64_t worker, spert::Context * context) const {
        if (!worker_bytes_) {
            return nullptr;
        }
        if (context && tcm_bytes_ >= size_t(worker_bytes_)) {
            const auto shared = context->shared_buffer();
            if (shared.data && shared.size >= size_t(worker_bytes_) &&
                reinterpret_cast<uintptr_t>(shared.data) % core::kSpineMemoryAlignment == 0) {
                return static_cast<uint8_t *>(shared.data);
            }
        }
        SPINE_EXPECT(workspace, "missing externally planned normalization workspace");
        return static_cast<uint8_t *>(workspace) + worker * worker_bytes_;
    }

  private:
    int64_t worker_bytes_{ 0 }, workers_{ 1 };
    size_t  tcm_bytes_{ 0 };
};

// Encodings are copied once; redispatch validates metadata without dereferencing
// initializer storage. This helper never invokes a normalization kernel.
struct NormalizationQdq {
    std::array<float, 3>   scales{ 1, 1, 1 };
    std::array<int32_t, 3> zeros{ 0, 0, 0 };
    Dequantize2DFunction   decode{ nullptr };
    Quantize2DFunction     encode{ nullptr };
    Cast2DFunction         cast_affine{ nullptr };

    void Initialize(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    size_t                               base_slots,
                    size_t                               data_count,
                    DLDataType                           affine_dtype,
                    uint64_t                             arch) {
        base_slots_ = base_slots;
        data_count_ = data_count;
        specs_      = inputs;
        division_   = QuantizeDivisionDtype(item);
        Validate(item, inputs);
        for (size_t i = 0; i <= data_count_; ++i) {
            const auto slot = base_slots_ + 2 * i;
            SPINE_EXPECT(item.GetInput(slot).data && item.GetInput(slot + 1).data,
                         "Normalization encoding storage missing");
            scales[i] = *static_cast<const float *>(item.GetInput(slot).data);
            zeros[i]  = *static_cast<const int8_t *>(item.GetInput(slot + 1).data);
            SPINE_EXPECT(std::isfinite(scales[i]) && scales[i] > 0, "Normalization scale must be finite and positive");
        }
        if (division_ == core::dtype::kFloat16) {
            const auto scale = float(_spe_fp16_(scales[data_count_]));
            SPINE_EXPECT(std::isfinite(scale) && scale > 0, "Normalization half quantization scale is invalid");
        }
        decode = SelectDequantize2D(arch, core::dtype::kInt8, core::dtype::kFloat16);
        encode = SelectQuantize2D(arch, core::dtype::kFloat16, core::dtype::kInt8, division_);
        if (affine_dtype == core::dtype::kFloat32) {
            cast_affine = SelectCast2D(arch, affine_dtype, core::dtype::kFloat16);
        }
    }

    void Validate(const OperatorItem & item, const std::vector<SpineTensorInfo> & inputs) const {
        SPINE_EXPECT(inputs.size() == base_slots_ + 2 * (data_count_ + 1) &&
                         item.GetStringAttribute("precision") == "int8" && QuantizeDivisionDtype(item) == division_,
                     "Normalization QDQ requires fixed encoded slots and quantization precision");
        for (size_t i = base_slots_; i < inputs.size(); i += 2) {
            SPINE_EXPECT(item.HasInput(i) && item.HasInput(i + 1) && item.IsConstantInput(i) &&
                             item.IsConstantInput(i + 1) && inputs[i].dtype == core::dtype::kFloat32 &&
                             inputs[i + 1].dtype == core::dtype::kInt8 && Product(inputs[i].shape) == 1 &&
                             Product(inputs[i + 1].shape) == 1 && inputs[i].shape == specs_[i].shape &&
                             inputs[i + 1].shape == specs_[i + 1].shape,
                         "Normalization encodings must be immutable per-tensor F32/I8 values");
        }
    }

  private:
    size_t                       base_slots_{ 0 }, data_count_{ 0 };
    DLDataType                   division_{ core::dtype::kUndefined };
    std::vector<SpineTensorInfo> specs_;
};
}  // namespace spacemit::operator_impl::detail
