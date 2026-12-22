// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/native_kernel_utils.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace spacemit::operator_impl::detail {

// Element-based geometry for the byte-pitch N-ary 2D ABI (N >= 1).
// Generalizes BinaryBroadcastSchedule across an arbitrary number of inputs
// while keeping per-input element offsets, pitches, and 2D extents exact.
class NaryBroadcastSchedule {
  public:
    struct SliceResult {
        int64_t              rows{ 0 }, cols{ 0 };
        int64_t              output_offset{ 0 }, output_pitch{ 0 };
        std::vector<int64_t> in_offsets;
        std::vector<int64_t> in_pitches;
        std::vector<int64_t> in_rows;
        std::vector<int64_t> in_cols;
    };

    void ScheduleTensors(const std::vector<SpineTensorInfo> & in_specs, const SpineTensorInfo & out_spec) {
        SPINE_EXPECT(!in_specs.empty(), "native n-ary requires at least one input");
        const size_t num_inputs = in_specs.size();
        const auto & output     = out_spec.shape;
        const auto   out_layout = Layout(out_spec);

        std::vector<TensorLayout> in_layouts;
        in_layouts.reserve(num_inputs);
        size_t rank = 0;
        for (const auto & spec : in_specs) {
            Product(spec.shape);
            rank = std::max(rank, spec.shape.size());
            in_layouts.push_back(Layout(spec));
        }
        count_ = Product(output);
        if (output.size() != rank) {
            SPINE_THROW_INVALID_ARGUMENT("native n-ary output rank mismatch");
        }

        shape_ = output;
        in_strides_.assign(num_inputs, core::SpineDims(rank, 0));
        output_stride_.resize(rank);

        for (size_t d = rank; d-- > 0;) {
            int64_t expected = 1;
            for (size_t i = 0; i < num_inputs; ++i) {
                const auto &  in_shape = in_specs[i].shape;
                const int64_t extent   = d >= rank - in_shape.size() ? in_shape[d - (rank - in_shape.size())] : 1;
                if (extent != 1) {
                    if (expected != 1 && expected != extent) {
                        SPINE_THROW_INVALID_ARGUMENT("invalid native n-ary broadcast shape");
                    }
                    expected = extent;
                }
                in_strides_[i][d] =
                    extent == 1 ? 0 : in_layouts[i].strides[d - (rank - in_shape.size())] / in_layouts[i].element_bytes;
            }
            if (output[d] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("invalid native n-ary broadcast shape");
            }
            output_stride_[d] = out_layout.strides[d] / out_layout.element_bytes;
        }

        inner_ = 1;
        if (!count_) {
            return;
        }

        for (size_t d = rank; d-- > 0;) {
            if (shape_[d] == 1) {
                bool removable = true;
                if (d + 1 == shape_.size()) {
                    for (size_t previous = d; previous-- > 0;) {
                        if (shape_[previous] == 1) {
                            continue;
                        }
                        removable = output_stride_[previous] == 1;
                        for (size_t i = 0; i < num_inputs && removable; ++i) {
                            removable = (in_strides_[i][previous] == 0 || in_strides_[i][previous] == 1);
                        }
                        break;
                    }
                }
                if (removable) {
                    Erase(d);
                }
            } else if (d + 1 < shape_.size()) {
                bool can_coalesce = output_stride_[d] == Multiply(output_stride_[d + 1], shape_[d + 1]);
                for (size_t i = 0; i < num_inputs && can_coalesce; ++i) {
                    can_coalesce = in_strides_[i][d] == Multiply(in_strides_[i][d + 1], shape_[d + 1]);
                }
                if (can_coalesce) {
                    shape_[d]         = Multiply(shape_[d], shape_[d + 1]);
                    output_stride_[d] = output_stride_[d + 1];
                    for (size_t i = 0; i < num_inputs; ++i) {
                        in_strides_[i][d] = in_strides_[i][d + 1];
                    }
                    Erase(d + 1);
                }
            }
        }
        if (!shape_.empty() && shape_.back() > 1) {
            SPINE_EXPECT(output_stride_.back() == 1, "native n-ary requires contiguous innermost output axis");
            for (size_t i = 0; i < num_inputs; ++i) {
                SPINE_EXPECT(in_strides_[i].back() == 0 || in_strides_[i].back() == 1,
                             "native n-ary requires contiguous or broadcast innermost input axis");
            }
        }
        inner_ = shape_.empty() ? 1 : shape_.back();
    }

    int64_t Count() const { return count_; }

    size_t NumInputs() const { return in_strides_.size(); }

    void Slice(int64_t begin, int64_t end, SliceResult & result, int64_t capacity = INT64_MAX) const {
        const size_t  rank       = shape_.size();
        const size_t  num_inputs = in_strides_.size();
        const int64_t column     = begin % inner_;
        int64_t       row        = begin / inner_;

        result.cols = std::min({ end - begin, inner_ - column, capacity });
        result.rows = 1;
        if (column == 0 && result.cols == inner_ && rank >= 2) {
            result.rows = std::min((end - begin) / inner_, shape_[rank - 2] - row % shape_[rank - 2]);
        }
        result.rows          = std::min(result.rows, capacity / result.cols);
        result.output_offset = column;
        result.output_pitch  = rank < 2 ? result.cols : output_stride_[rank - 2];

        result.in_offsets.resize(num_inputs);
        result.in_pitches.resize(num_inputs);
        result.in_rows.resize(num_inputs);
        result.in_cols.resize(num_inputs);

        for (size_t i = 0; i < num_inputs; ++i) {
            const bool col_scalar = rank == 0 || in_strides_[i].back() == 0;
            const bool row_scalar = rank < 2 || in_strides_[i][rank - 2] == 0;
            result.in_offsets[i]  = col_scalar ? 0 : column;
            result.in_cols[i]     = col_scalar ? 1 : result.cols;
            result.in_rows[i]     = row_scalar ? 1 : result.rows;
            result.in_pitches[i]  = row_scalar ? result.in_cols[i] : in_strides_[i][rank - 2];
        }

        for (size_t d = rank ? rank - 1 : 0; d-- > 0;) {
            const int64_t coordinate = row % shape_[d];
            row /= shape_[d];
            result.output_offset += coordinate * output_stride_[d];
            for (size_t i = 0; i < num_inputs; ++i) {
                result.in_offsets[i] += coordinate * in_strides_[i][d];
            }
        }
    }

  private:
    void Erase(size_t axis) {
        shape_.erase(shape_.begin() + axis);
        output_stride_.erase(output_stride_.begin() + axis);
        for (auto & stride : in_strides_) {
            stride.erase(stride.begin() + axis);
        }
    }

    core::SpineDims              shape_, output_stride_;
    std::vector<core::SpineDims> in_strides_;
    int64_t                      count_{ 0 }, inner_{ 1 };
};

}  // namespace spacemit::operator_impl::detail
