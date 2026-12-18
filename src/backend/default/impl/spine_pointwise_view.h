// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace spacemit::operator_impl::detail {

// Kernel addresses are always expressed relative to the unshifted base.
// Physical row schedules already carry bytes. Broadcast schedules use elements.
template <typename T> struct StridedView {
    T *     base;
    int64_t offset_bytes;
    int64_t pitch_bytes;

    static StridedView FromElements(T * base, int64_t offset, int64_t pitch, int64_t width) {
        // The layout and schedule have already validated the full span.
        return { base, offset * width, pitch * width };
    }
};

using InputView  = StridedView<const void>;
using OutputView = StridedView<void>;

// Only the legacy flat kernel ABI drops const on read-only arguments.
template <class Kernel, class... Args>
inline void CallUnary2D(Kernel kernel, InputView in, OutputView out, int64_t rows, int64_t cols, Args... args) {
    kernel(const_cast<void *>(in.base), in.offset_bytes, in.pitch_bytes, out.base, out.offset_bytes, out.pitch_bytes,
           rows, cols, args...);
}

template <class Kernel, class... Args>
inline void CallBinary2D(Kernel     kernel,
                         InputView  lhs,
                         InputView  rhs,
                         OutputView out,
                         int64_t    lhs_rows,
                         int64_t    lhs_cols,
                         int64_t    rhs_rows,
                         int64_t    rhs_cols,
                         Args... args) {
    kernel(const_cast<void *>(lhs.base), lhs.offset_bytes, lhs.pitch_bytes, const_cast<void *>(rhs.base),
           rhs.offset_bytes, rhs.pitch_bytes, out.base, out.offset_bytes, out.pitch_bytes, lhs_rows, lhs_cols, rhs_rows,
           rhs_cols, args...);
}

}  // namespace spacemit::operator_impl::detail
