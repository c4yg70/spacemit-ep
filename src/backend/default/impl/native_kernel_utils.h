// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/tensor_layout.h"

#include "backend/default/native_kernel.h"
#include "spe_kernel_cxx_helper.h"
#include "spine_arch_info.h"

namespace spacemit::operator_impl::detail {
inline TensorLayout Layout(const TensorSpec & spec) {
    SPINE_EXPECT(spec.strides.empty() || spec.strides.size() == spec.shape.size(), "tensor stride rank mismatch");
    return TensorLayout(spec.shape, spec.dtype, spec.strides.empty() ? nullptr : spec.strides.data());
}

inline void ValidateElementwiseAlias(const void *         input,
                                     const TensorLayout & source,
                                     const void *         output,
                                     const TensorLayout & destination,
                                     core::SpineDType     dtype) {
    source.ValidateBase(input);
    destination.ValidateBase(output);
    SPINE_EXPECT(!LayoutsOverlap(input, source.span, output, destination.span) ||
                     (input == output && source.SameMapping(destination, dtype)),
                 "Default elementwise alias requires identical physical mapping");
}

// Optional IR operands keep null slots. Runtime kernels currently consume
// actual layouts cached by dispatch from executor-owned descriptor metadata.
inline void * BufferData(const core::SpineMemref * view) noexcept {
    return view ? view->base : nullptr;
}

// Preparation runs on the common core. Retain only generic RVV capability;
// matrix extensions and AI-core vector/architecture specialization are invalid here.
inline uint64_t PreparationArch(uint64_t compute_arch) {
    const SpineArchInfoDef compute{ compute_arch };
    SpineArchInfoDef       common{};
    common.fields.core_ext_info.fields.rvv = compute.fields.core_ext_info.fields.rvv;
    return common.value;
}

inline int64_t Multiply(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        SPINE_THROW_INVALID_ARGUMENT("negative native kernel dimension");
    }
    if (a && b > INT64_MAX / a) {
        SPINE_THROW_OVERFLOW("native kernel size overflow");
    }
    return a * b;
}

inline int64_t Add(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        SPINE_THROW_INVALID_ARGUMENT("negative native kernel size");
    }
    if (b > INT64_MAX - a) {
        SPINE_THROW_OVERFLOW("native kernel size overflow");
    }
    return a + b;
}

inline int64_t Product(const core::SpineDims & shape) {
    for (auto dim : shape) {
        if (dim < 0) {
            SPINE_THROW_INVALID_ARGUMENT("unresolved native tensor dimension");
        }
    }
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        return 0;
    }
    int64_t count = 1;
    for (auto dim : shape) {
        count = Multiply(count, dim);
    }
    return count;
}

inline int64_t CeilDivide(int64_t value, int64_t block) {
    return value / block + (value % block != 0);
}

inline int64_t Align(int64_t bytes) {
    return Multiply(CeilDivide(bytes, core::kSpineMemoryAlignment), core::kSpineMemoryAlignment);
}

inline const std::type_info & FloatingType(core::SpineDType dtype) {
    if (dtype == core::SpineDType::kFloat32) {
        return typeid(float);
    }
    if (dtype == core::SpineDType::kFloat16) {
        return typeid(_spe_fp16_);
    }
    SPINE_THROW_INVALID_ARGUMENT("native PIR kernels support only FP32 and FP16");
}

inline const std::type_info & PointwiseType(core::SpineDType dtype) {
    switch (dtype) {
        case core::SpineDType::kFloat32:
            return typeid(float);
        case core::SpineDType::kFloat16:
            return typeid(_spe_fp16_);
        case core::SpineDType::kInt8:
            return typeid(int8_t);
        case core::SpineDType::kUInt8:
            return typeid(uint8_t);
        case core::SpineDType::kInt32:
            return typeid(int32_t);
        case core::SpineDType::kInt64:
            SPINE_THROW_INVALID_ARGUMENT(
                "Default int64 binary is unavailable: SPE scalar fallback loses integer precision");
        default:
            SPINE_THROW_INVALID_ARGUMENT("Default pointwise dtype has no migrated SPE dispatch");
    }
}

inline void ValidateOptions(const NativeKernelOptions & options) {
    if (options.workers <= 0) {
        SPINE_THROW_INVALID_ARGUMENT("native worker count must be positive");
    }
}

inline void ValidateWorker(int64_t worker, int64_t workers, int64_t capacity) {
    if (worker < 0 || worker >= workers || workers <= 0 || workers > capacity) {
        SPINE_THROW_INVALID_ARGUMENT("native worker index/count exceeds prepared capacity");
    }
}

inline int64_t PartitionStart(int64_t total, int64_t worker, int64_t workers) {
    return (total / workers) * worker + std::min(worker, total % workers);
}
}  // namespace spacemit::operator_impl::detail
