// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::operator_impl {
// Checked positive row-major byte layout. This describes reachable storage,
// never the capacity of a borrowed allocation.
class TensorLayout {
  public:
    core::SpineDims shape, strides;
    int64_t         element_bytes{ 1 }, count{ 0 }, span{ 0 };

    TensorLayout() = default;

    TensorLayout(const core::SpineDims & dims, core::SpineDType dtype, const int64_t * pitches = nullptr) :
        shape(dims),
        element_bytes(core::SpineDTypeToBytes(dtype)) {
        SPINE_EXPECT(element_bytes > 0, "tensor requires a byte-addressable dtype");
        bool empty = false;
        for (auto dim : shape) {
            SPINE_EXPECT(dim >= 0, "unresolved tensor extent");
            empty = empty || !dim;
        }
        strides.assign(shape.size(), element_bytes);
        if (empty) {
            return;
        }
        count = 1;
        for (auto dim : shape) {
            count = Multiply(count, dim);
        }
        int64_t occupied = element_bytes;
        for (size_t i = shape.size(); i-- > 0;) {
            const auto stride = pitches && shape[i] > 1 ? pitches[i] : occupied;
            SPINE_EXPECT(stride > 0 && stride % element_bytes == 0, "invalid tensor byte pitch");
            SPINE_EXPECT(shape[i] <= 1 || stride >= occupied, "tensor rows overlap");
            SPINE_EXPECT(i + 1 != shape.size() || shape[i] <= 1 || stride == element_bytes,
                         "tensor final axis must be contiguous");
            strides[i] = stride;
            occupied   = Add(occupied, Multiply(shape[i] - 1, stride));
        }
        span                 = occupied;
        contiguous_elements_ = 1;
        for (size_t i = shape.size(); i-- > 0;) {
            if (shape[i] == 1) {
                continue;
            }
            if (strides[i] != contiguous_elements_ * element_bytes) {
                break;
            }
            contiguous_elements_ *= shape[i];
        }
        row_stride_ = shape.empty() ? element_bytes : Multiply(shape.back(), element_bytes);
        for (size_t i = shape.size() > 0 ? shape.size() - 1 : 0; i-- > 0;) {
            if (shape[i] > 1) {
                row_stride_ = strides[i];
                break;
            }
        }
        contiguous_rows_ = 1;
        for (size_t i = shape.size() > 0 ? shape.size() - 1 : 0; i-- > 0;) {
            if (shape[i] == 1) {
                continue;
            }
            if (strides[i] != Multiply(contiguous_rows_, row_stride_)) {
                break;
            }
            contiguous_rows_ = Multiply(contiguous_rows_, shape[i]);
        }
    }

    static int64_t Multiply(int64_t a, int64_t b) {
        SPINE_EXPECT(a >= 0 && b >= 0 && (!a || b <= INT64_MAX / a), "tensor size overflow");
        return a * b;
    }

    static int64_t Add(int64_t a, int64_t b) {
        SPINE_EXPECT(a >= 0 && b >= 0 && b <= INT64_MAX - a, "tensor span overflow");
        return a + b;
    }

    int64_t Offset(int64_t flat) const {
        if (Compact()) {
            return flat * element_bytes;
        }
        int64_t offset = 0;
        for (size_t i = shape.size(); i-- > 0;) {
            offset += (flat % shape[i]) * strides[i];
            flat /= shape[i];
        }
        return offset;
    }

    int64_t ContiguousElements() const { return contiguous_elements_; }

    int64_t Run(int64_t flat, int64_t end) const {
        if (flat == end) {
            return 0;
        }
        const auto inner = ContiguousElements();
        return std::min(end - flat, inner - flat % inner);
    }

    int64_t RowStride() const { return row_stride_; }

    int64_t RowRun(int64_t row, int64_t end) const {
        return row == end ? 0 : std::min(end - row, contiguous_rows_ - row % contiguous_rows_);
    }

    bool Compact() const { return !count || ContiguousElements() == count; }

    void ValidateBase(const void * base) const {
        if (!span) {
            return;
        }
        const auto address = reinterpret_cast<uintptr_t>(base);
        SPINE_EXPECT(base && address % element_bytes == 0 && uint64_t(span - 1) <= UINTPTR_MAX - address &&
                         uint64_t(span - 1) <= uint64_t(PTRDIFF_MAX),
                     "invalid tensor storage span");
    }

    bool TryReshape(const core::SpineDims & dims, core::SpineDType dtype, TensorLayout & result) const {
        TensorLayout compact(dims, dtype);
        if (compact.count != count || compact.element_bytes != element_bytes) {
            return false;
        }
        if (!count) {
            result = std::move(compact);
            return true;
        }
        core::SpineDims next(dims.size(), element_bytes);
        int64_t         axis  = int64_t(dims.size()) - 1;
        int64_t         chunk = 1, inner_stride = element_bytes;
        auto            assign = [&]() {
            int64_t used = 1;
            while (axis >= 0 && (used < chunk || dims[axis] == 1)) {
                next[axis] = Multiply(used, inner_stride);
                used       = Multiply(used, dims[axis--]);
            }
            return used == chunk;
        };
        bool have_chunk = false;
        for (size_t i = shape.size(); i-- > 0;) {
            if (shape[i] == 1) {
                continue;
            }
            if (have_chunk && strides[i] != Multiply(chunk, inner_stride)) {
                if (!assign()) {
                    return false;
                }
                chunk      = 1;
                have_chunk = false;
            }
            if (!have_chunk) {
                inner_stride = strides[i];
            }
            chunk      = Multiply(chunk, shape[i]);
            have_chunk = true;
        }
        if (!assign() || axis >= 0) {
            return false;
        }
        try {
            result = TensorLayout(dims, dtype, next.data());
        } catch (const std::exception &) {
            return false;
        }
        return true;
    }

    bool SameMapping(const TensorLayout & other, core::SpineDType dtype) const {
        if (count != other.count || element_bytes != other.element_bytes) {
            return false;
        }
        TensorLayout mapped;
        if (!TryReshape(other.shape, dtype, mapped)) {
            return false;
        }
        return mapped.strides == other.strides;
    }

  private:
    int64_t contiguous_elements_{ 0 }, row_stride_{ 0 }, contiguous_rows_{ 1 };
};

inline bool LayoutsOverlap(const void * a, int64_t a_span, const void * b, int64_t b_span) {
    if (!a_span || !b_span) {
        return false;
    }
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? y - x < uint64_t(a_span) : x - y < uint64_t(b_span);
}
}  // namespace spacemit::operator_impl
