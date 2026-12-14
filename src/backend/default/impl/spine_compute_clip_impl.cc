// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace spacemit::operator_impl {
namespace {

template <typename T> uint64_t PackTypedValue(T value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    return bits;
}

template <typename T> uint64_t DefaultClipBoundBits(bool is_min) {
    if constexpr (std::is_floating_point_v<T>) {
        return PackTypedValue(is_min ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity());
    } else {
        return PackTypedValue(is_min ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max());
    }
}

template <typename T> uint64_t FloatAttrToClipBoundBits(double attr, bool is_min) {
    if constexpr (std::is_floating_point_v<T>) {
        return PackTypedValue(static_cast<T>(attr));
    } else {
        if (std::isnan(attr)) {
            return DefaultClipBoundBits<T>(is_min);
        }
        const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        if (attr <= lo) {
            return PackTypedValue(std::numeric_limits<T>::lowest());
        }
        if (attr >= hi) {
            return PackTypedValue(std::numeric_limits<T>::max());
        }
        return PackTypedValue(static_cast<T>(attr));
    }
}

uint64_t InitTypedClipBound(const OperatorItem & item, DLDataType dtype, const char * attr_name, bool is_min) {
    const bool   has_attr = item.HasAttribute(attr_name);
    const double attr_val = has_attr ? item.GetDoubleAttribute(attr_name, 0.0) : 0.0;
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat16):
            {
                const float value = has_attr ? static_cast<float>(attr_val) :
                                               (is_min ? -std::numeric_limits<float>::infinity() :
                                                         std::numeric_limits<float>::infinity());
                return PackTypedValue(static_cast<_spe_fp16_>(value));
            }
        case core::DTypeKey(core::dtype::kFloat32):
            return has_attr ? FloatAttrToClipBoundBits<float>(attr_val, is_min) : DefaultClipBoundBits<float>(is_min);
        case core::DTypeKey(core::dtype::kFloat64):
            return has_attr ? FloatAttrToClipBoundBits<double>(attr_val, is_min) : DefaultClipBoundBits<double>(is_min);
        case core::DTypeKey(core::dtype::kInt8):
            return has_attr ? FloatAttrToClipBoundBits<int8_t>(attr_val, is_min) : DefaultClipBoundBits<int8_t>(is_min);
        case core::DTypeKey(core::dtype::kUInt8):
            return has_attr ? FloatAttrToClipBoundBits<uint8_t>(attr_val, is_min) :
                              DefaultClipBoundBits<uint8_t>(is_min);
        case core::DTypeKey(core::dtype::kInt16):
            return has_attr ? FloatAttrToClipBoundBits<int16_t>(attr_val, is_min) :
                              DefaultClipBoundBits<int16_t>(is_min);
        case core::DTypeKey(core::dtype::kUInt16):
            return has_attr ? FloatAttrToClipBoundBits<uint16_t>(attr_val, is_min) :
                              DefaultClipBoundBits<uint16_t>(is_min);
        case core::DTypeKey(core::dtype::kInt32):
            return has_attr ? FloatAttrToClipBoundBits<int32_t>(attr_val, is_min) :
                              DefaultClipBoundBits<int32_t>(is_min);
        case core::DTypeKey(core::dtype::kUInt32):
            return has_attr ? FloatAttrToClipBoundBits<uint32_t>(attr_val, is_min) :
                              DefaultClipBoundBits<uint32_t>(is_min);
        case core::DTypeKey(core::dtype::kInt64):
            return has_attr ? FloatAttrToClipBoundBits<int64_t>(attr_val, is_min) :
                              DefaultClipBoundBits<int64_t>(is_min);
        case core::DTypeKey(core::dtype::kUInt64):
            return has_attr ? FloatAttrToClipBoundBits<uint64_t>(attr_val, is_min) :
                              DefaultClipBoundBits<uint64_t>(is_min);
        default:
            SPINE_THROW_INVALID_ARGUMENT("Default clip dtype unsupported");
    }
}

class SpineClipDispatch final : public ComputeDispatch {
  public:
    SpineClipDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        arch_(options.arch) {
        ValidateMetadata(item, inputs, output);
        min_input_    = item.HasInput(1);
        max_input_    = item.HasInput(2);
        constant_min_ = min_input_ && item.IsConstantInput(1);
        constant_max_ = max_input_ && item.IsConstantInput(2);
        dtype_        = inputs[0].dtype;
        bytes_        = core::DTypeBytes(dtype_);
        min_bits_     = InitTypedClipBound(item, dtype_, "min", true);
        max_bits_     = InitTypedClipBound(item, dtype_, "max", false);
        if (constant_min_) {
            min_bits_ = ReadTypedBound(item.GetInput(1).data);
        }
        if (constant_max_) {
            max_bits_ = ReadTypedBound(item.GetInput(2).data);
        }
        function_ = detail::SelectClip2D(arch_, dtype_);
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default clip kernel unavailable");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "clip"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateMetadata(item, inputs, output);
        if (options.arch != arch_ || inputs[0].dtype != dtype_ || item.HasInput(1) != min_input_ ||
            item.HasInput(2) != max_input_ || (min_input_ && item.IsConstantInput(1) != constant_min_) ||
            (max_input_ && item.IsConstantInput(2) != constant_max_)) {
            SPINE_THROW_INVALID_ARGUMENT("Default clip redispatch cannot change its kernel or constant contract");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        staging_.Prepare(dtype_, options);
        count_   = TensorBytes(output) / bytes_;
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing clip binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, dtype_);
        }
        uint64_t min_bits = min_bits_;
        uint64_t max_bits = max_bits_;
        if (min_input_ && !constant_min_) {
            min_bits = ReadTypedBound(detail::BufferData(inputs[1]));
        }
        if (max_input_ && !constant_max_) {
            max_bits = ReadTypedBound(detail::BufferData(inputs[2]));
        }
        for (auto pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            staging_.ComputeUnary(function_, rectangle, input, output, context, &min_bits, &max_bits);
            pos += rectangle.Count();
        }
    }

  private:
    void ValidateMetadata(const OperatorItem &                 item,
                          const std::vector<SpineTensorInfo> & inputs,
                          const SpineTensorInfo &              output) const {
        if (item.OpType() != "pd_op.clip" || inputs.empty() || !item.HasInput(0) || inputs[0].dtype != output.dtype ||
            inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("Default clip metadata mismatch");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (item.HasInput(i) && (i > 2 || inputs[i].dtype != inputs[0].dtype ||
                                     !(inputs[i].shape.empty() || inputs[i].shape == core::SpineDims{ 1 }))) {
                SPINE_THROW_INVALID_ARGUMENT("Default Clip bounds must be optional matching scalar tensors");
            }
        }
    }

    uint64_t ReadTypedBound(const void * data) const {
        if (!data) {
            SPINE_THROW_INVALID_ARGUMENT("missing Clip bound binding");
        }
        uint64_t bits = 0;
        std::memcpy(&bits, data, static_cast<size_t>(bytes_));
        return bits;
    }

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseTcmStaging staging_;
    const uint64_t              arch_;
    detail::Clip2DFunction      function_{ nullptr };
    uint64_t                    min_bits_{ 0 }, max_bits_{ 0 };
    DLDataType                  dtype_{ core::dtype::kInt32 };
    int64_t                     bytes_{ 0 }, count_{ 0 }, workers_{ 1 };
    bool                        min_input_{ false }, max_input_{ false };
    bool                        constant_min_{ false }, constant_max_{ false };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateClipDispatch(const OperatorItem &                 item,
                                                    const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &          options) {
    return std::make_unique<SpineClipDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
