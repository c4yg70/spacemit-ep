// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {

template <size_t element_bytes, typename Index>
void spe_gather(const void * data,
                const void * indices,
                void *       output,
                int64_t      axis_extent,
                int64_t      axis_stride,
                int64_t      data_step,
                int64_t      index_step,
                int64_t      output_step,
                int64_t      count) {
    static_assert(element_bytes == 1 || element_bytes == 2 || element_bytes == 4 || element_bytes == 8);
    static_assert(std::is_same_v<Index, int32_t> || std::is_same_v<Index, int64_t>);
    if (count < 0) {
        throw std::invalid_argument("Gather count must be nonnegative");
    }
    if (count == 0) {
        return;
    }
    if (axis_extent <= 0 || (count > 1 && output_step == 0)) {
        throw std::invalid_argument("Gather requires positive axis extent and disjoint output lanes");
    }
    const auto *      source       = static_cast<const uint8_t *>(data);
    const auto *      index_source = static_cast<const uint8_t *>(indices);
    auto *            destination  = static_cast<uint8_t *>(output);
    // Signed multipliers preserve reverse views. Allocation spans and all
    // offset products/sums are caller-proven; index bounds are checked here.
    constexpr int64_t bytes        = static_cast<int64_t>(element_bytes);
    constexpr int64_t index_bytes  = static_cast<int64_t>(sizeof(Index));
    // One checked index selects an entire contiguous retained stripe. Keep
    // the element-count ABI and signed-stride fallback for arbitrary views.
    const int64_t     chunk        = index_step == 0 && data_step == 1 && output_step == 1 ? count : 1;
    if (chunk > std::numeric_limits<int64_t>::max() / bytes) {
        throw std::invalid_argument("Gather contiguous byte count overflows int64");
    }
    const int64_t copy_bytes = chunk * bytes;
    for (int64_t t = 0; t < count; t += chunk) {
        Index stored_index;
        std::memcpy(&stored_index, index_source + t * index_step * index_bytes, sizeof(Index));
        int64_t index = stored_index;
        if (index < -axis_extent || index >= axis_extent) {
            throw std::out_of_range("Gather index is outside [-axis_extent, axis_extent)");
        }
        if (index < 0) {
            index += axis_extent;
        }
        const int64_t source_offset = (t * data_step + index * axis_stride) * bytes;
        const int64_t output_offset = t * output_step * bytes;
        spekernel::rvv::spe_memcpy(destination + output_offset, source + source_offset, copy_bytes);
    }
}

#define INSTANTIATE_GATHER(BYTES, INDEX)                                                                           \
    template void spe_gather<BYTES, INDEX>(const void *, const void *, void *, int64_t, int64_t, int64_t, int64_t, \
                                           int64_t, int64_t)
INSTANTIATE_GATHER(1, int32_t);
INSTANTIATE_GATHER(2, int32_t);
INSTANTIATE_GATHER(4, int32_t);
INSTANTIATE_GATHER(8, int32_t);
INSTANTIATE_GATHER(1, int64_t);
INSTANTIATE_GATHER(2, int64_t);
INSTANTIATE_GATHER(4, int64_t);
INSTANTIATE_GATHER(8, int64_t);
#undef INSTANTIATE_GATHER

}  // namespace mlir::speir::spekernel_ext::rvv
