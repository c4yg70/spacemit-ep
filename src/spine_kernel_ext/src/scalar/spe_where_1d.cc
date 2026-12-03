// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"

#include <array>
#include <cstring>

namespace mlir::speir::spekernel_ext::scalar {

template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void *    x,
                  const void *    y,
                  void *          output,
                  int64_t         count,
                  bool            condition_broadcast,
                  bool            x_broadcast,
                  bool            y_broadcast) {
    if (count <= 0) {
        return;
    }

    auto * destination = static_cast<uint8_t *>(output);
    if (condition_broadcast || count == 1) {
        const bool   select_x = *condition != 0;
        const auto * source   = select_x ? x : y;
        if (count == 1 || !(select_x ? x_broadcast : y_broadcast)) {
            if (source != output) {
                std::memcpy(output, source, count * ElementBytes);
            }
            return;
        }
        std::array<uint8_t, ElementBytes> value;
        std::memcpy(value.data(), source, ElementBytes);
        for (int64_t i = 0; i < count; ++i) {
            std::memcpy(destination + i * ElementBytes, value.data(), ElementBytes);
        }
        return;
    }

    auto *     x_element = static_cast<const uint8_t *>(x);
    auto *     y_element = static_cast<const uint8_t *>(y);
    const auto x_step    = x_broadcast ? 0 : ElementBytes;
    const auto y_step    = y_broadcast ? 0 : ElementBytes;
    for (int64_t i = 0; i < count; ++i) {
        std::memmove(destination, condition[i] ? x_element : y_element, ElementBytes);
        destination += ElementBytes;
        x_element += x_step;
        y_element += y_step;
    }
}

#define INSTANTIATE_WHERE(BYTES) \
    template void spe_where_1d<BYTES>(const uint8_t *, const void *, const void *, void *, int64_t, bool, bool, bool)
INSTANTIATE_WHERE(1);
INSTANTIATE_WHERE(2);
INSTANTIATE_WHERE(4);
INSTANTIATE_WHERE(8);
#undef INSTANTIATE_WHERE

}  // namespace mlir::speir::spekernel_ext::scalar
