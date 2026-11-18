// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/tensor_layout.h"

namespace spacemit::operator_impl::detail {
// Same-shape logical ranges expressed as physical rectangles. Keep the largest
// common contiguous suffix, so batching rows does not change a kernel's column
// width or cross independent outer pitch gaps. Schedule owns no tensor storage.
class PhysicalRowSchedule {
  public:
    struct Rectangle {
        int64_t rows, columns, input_offset, output_offset, input_pitch, output_pitch;

        int64_t Count() const { return rows * columns; }
    };

    void Schedule(const TensorLayout & input, const TensorLayout & output) {
        SPINE_EXPECT(input.shape == output.shape, "physical row schedule requires equal logical shapes");
        columns_     = std::min(input.ContiguousElements(), output.ContiguousElements());
        input_rows_  = Rows(input, columns_, input_pitch_);
        output_rows_ = Rows(output, columns_, output_pitch_);
    }

    Rectangle Slice(const TensorLayout & input,
                    const TensorLayout & output,
                    int64_t              begin,
                    int64_t              end,
                    int64_t              capacity = INT64_MAX) const {
        const auto column = begin % columns_;
        Rectangle  result{ 1,
                          std::min({ end - begin, columns_ - column, capacity }),
                          input.Offset(begin),
                          output.Offset(begin),
                          input_pitch_,
                          output_pitch_ };
        if (column == 0 && result.columns == columns_) {
            const auto row = begin / columns_;
            result.rows    = std::min({ (end - begin) / columns_, capacity / columns_, input_rows_ - row % input_rows_,
                                        output_rows_ - row % output_rows_ });
        }
        return result;
    }

  private:
    static int64_t Rows(const TensorLayout & layout, int64_t columns, int64_t & pitch) {
        pitch = columns * layout.element_bytes;
        if (!columns) {
            return 1;
        }
        size_t  axis   = layout.shape.size();
        int64_t suffix = 1;
        while (axis && suffix < columns) {
            suffix *= layout.shape[--axis];
        }
        int64_t rows  = 1;
        bool    first = true;
        while (axis) {
            --axis;
            if (layout.shape[axis] == 1) {
                continue;
            }
            if (first) {
                pitch = layout.strides[axis];
                first = false;
            }
            if (layout.strides[axis] != rows * pitch) {
                break;
            }
            rows *= layout.shape[axis];
        }
        return rows;
    }

    int64_t columns_{ 0 }, input_rows_{ 1 }, output_rows_{ 1 }, input_pitch_{ 0 }, output_pitch_{ 0 };
};
}  // namespace spacemit::operator_impl::detail
