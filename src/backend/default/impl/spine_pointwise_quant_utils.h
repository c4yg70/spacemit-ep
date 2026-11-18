// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"
#include "paddle/common/pointwise_quantization.h"

namespace spacemit::operator_impl::detail {
struct PointwiseEncoding {
    float   lhs_scale{ 1 }, rhs_scale{ 1 }, output_scale{ 1 };
    int32_t lhs_zero{ 0 }, rhs_zero{ 0 }, output_zero{ 0 };
};

inline PointwiseEncoding ReadPointwiseEncoding(const OperatorItem &            item,
                                               const std::vector<TensorSpec> & inputs,
                                               const TensorSpec &              output,
                                               bool                            binary) {
    const size_t data_count = binary ? 2 : 1, count = binary ? 8 : 5;
    if (inputs.size() != count || output.dtype != core::SpineDType::kInt8) {
        SPINE_THROW_INVALID_ARGUMENT("Default static INT8 pointwise requires canonical encoding slots");
    }
    for (size_t i = 0; i < data_count; ++i) {
        if (!item.HasInput(i) || inputs[i].dtype != core::SpineDType::kInt8) {
            SPINE_THROW_INVALID_ARGUMENT("Default static pointwise requires signed INT8 data");
        }
    }
    PointwiseEncoding result;
    for (size_t i = 0; i < data_count + 1; ++i) {
        size_t slot = data_count + i * 2;
        if (!item.HasInput(slot) || !item.HasInput(slot + 1) || !item.IsConstantInput(slot) ||
            !item.IsConstantInput(slot + 1) || inputs[slot].dtype != core::SpineDType::kFloat32 ||
            inputs[slot + 1].dtype != core::SpineDType::kInt8 || inputs[slot].shape != inputs[slot + 1].shape ||
            !(inputs[slot].shape.empty() || inputs[slot].shape == core::SpineDims{ 1 }) ||
            item.GetStringAttribute("quantize_type_" + (i == data_count ? std::string("out") : std::to_string(i)),
                                    "pertensor") != "pertensor" ||
            !item.GetInput(slot).base || !item.GetInput(slot + 1).base) {
            SPINE_THROW_INVALID_ARGUMENT("Default INT8 pointwise requires immutable per-tensor F32/I8 encoding");
        }
        const auto scale = *static_cast<const float *>(item.GetInput(slot).base);
        const auto zero  = *static_cast<const int8_t *>(item.GetInput(slot + 1).base);
        if (i == data_count) {
            result.output_scale = scale;
            result.output_zero  = zero;
        } else if (i == 0) {
            result.lhs_scale = scale;
            result.lhs_zero  = zero;
        } else {
            result.rhs_scale = scale;
            result.rhs_zero  = zero;
        }
    }
    if (!::common::pointwise_quantization::ValidEncoding(result.lhs_scale, result.rhs_scale, result.output_scale,
                                                         result.output_zero, binary)) {
        SPINE_THROW_INVALID_ARGUMENT("Default INT8 pointwise requires finite positive Q/DQ scales");
    }
    if (item.GetStringAttribute("quantize_dtype", "") == "float16") {
        const float half_scale = static_cast<float>(static_cast<_spe_fp16_>(result.output_scale));
        SPINE_EXPECT(std::isfinite(half_scale) && half_scale > 0,
                     "Default half quantization scale must remain finite and positive after its half cast");
    }
    return result;
}

inline core::SpineDType PointwiseComputeDtype(const OperatorItem & item) {
    const auto dtype = item.GetStringAttribute("compute_dtype", "float32");
    if (dtype == "float16") {
        return core::SpineDType::kFloat16;
    }
    SPINE_EXPECT(dtype == "float32", "unsupported Default pointwise compute dtype: {}", dtype);
    return core::SpineDType::kFloat32;
}

// Native fixed-point/convert bounds select a kernel, not whether an operation
// can consume a legal QDQ boundary through its floating bridge.
inline bool NativePointwiseEncodingSupported(const OperatorItem & item, const PointwiseEncoding & encoding) {
    return item.OpType() == "pd_op.clip" ?
               ::common::pointwise_quantization::NativeClipEncodingSupported(
                   encoding.lhs_scale, encoding.lhs_zero, encoding.output_scale, encoding.output_zero,
                   { item.GetFloatAttribute("min", -INFINITY), item.GetFloatAttribute("max", INFINITY) }) :
               ::common::pointwise_quantization::NativeEncodingSupported(
                   item.OpType(), encoding.lhs_scale, encoding.rhs_scale, encoding.output_scale, encoding.output_zero);
}

// Each worker owns bounded compact rectangles (FP32 by default, or explicit
// byte staging). TCM is preferred; the same external workspace is always
// planned for context-free or undersized TCM.
class PointwiseQdqScratch {
  public:
    void Schedule(int64_t                     count,
                  const NativeKernelOptions & options,
                  int64_t                     buffers,
                  int64_t                     element_bytes = sizeof(float)) {
        capacity_ = buffer_bytes_ = worker_bytes_ = workspace_bytes_ = 0;
        tcm_bytes_                                                   = options.shared_mem_bytes;
        if (!count) {
            return;
        }
        SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "pointwise TCM size overflow");
        const int64_t alignment = core::kSpineMemoryAlignment;
        const int64_t budget    = std::max<int64_t>(alignment, (int64_t(tcm_bytes_) / buffers / alignment) * alignment);
        capacity_               = std::min(CeilDivide(count, options.workers), budget / element_bytes);
        buffer_bytes_           = Align(Multiply(capacity_, element_bytes));
        worker_bytes_           = Multiply(buffer_bytes_, buffers);
        workspace_bytes_        = Multiply(worker_bytes_, options.workers);
    }

    size_t WorkspaceBytes() const { return workspace_bytes_; }

    int64_t Capacity() const { return capacity_; }

    void * Buffer(void * base, int64_t index) const { return static_cast<uint8_t *>(base) + index * buffer_bytes_; }

    void * Storage(void * workspace, int64_t worker, spert::Context * context) const {
        if (context && tcm_bytes_ >= size_t(worker_bytes_)) {
            const auto shared = context->shared_buffer();
            if (shared.data && shared.size >= size_t(worker_bytes_) &&
                reinterpret_cast<uintptr_t>(shared.data) % core::kSpineMemoryAlignment == 0) {
                return shared.data;
            }
        }
        SPINE_EXPECT(workspace, "missing externally planned pointwise QDQ workspace");
        return static_cast<uint8_t *>(workspace) + worker * worker_bytes_;
    }

  private:
    int64_t capacity_{ 0 }, buffer_bytes_{ 0 }, worker_bytes_{ 0 }, workspace_bytes_{ 0 };
    size_t  tcm_bytes_{ 0 };
};
}  // namespace spacemit::operator_impl::detail
