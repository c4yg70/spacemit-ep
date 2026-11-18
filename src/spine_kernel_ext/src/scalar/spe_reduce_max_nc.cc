// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t n,
                       int64_t c,
                       int64_t c_start,
                       void *  epilogue) {
    static_assert(
        std::is_same_v<in_type, out_type> &&
        (std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_> || std::is_same_v<in_type, int8_t>) );
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE);
    (void) c_start;
    (void) epilogue;
    assert(n > 0 && c > 0);
    assert(in_stride[1] == static_cast<int64_t>(sizeof(in_type)));
    assert(out_stride[0] == static_cast<int64_t>(sizeof(out_type)));
    const auto * input  = reinterpret_cast<const int8_t *>(in) + in_offset;
    auto *       output = reinterpret_cast<int8_t *>(out) + out_offset;
    for (int64_t channel = 0; channel < c; ++channel) {
        auto maximum = *reinterpret_cast<const in_type *>(input + channel * in_stride[1]);
        for (int64_t row = 1; row < n; ++row) {
            const auto value = *reinterpret_cast<const in_type *>(input + row * in_stride[0] + channel * in_stride[1]);
            if constexpr (std::is_same_v<in_type, int8_t>) {
                maximum = std::max(maximum, value);
            } else {
                maximum = static_cast<in_type>(std::fmax(static_cast<float>(maximum), static_cast<float>(value)));
            }
        }
        *reinterpret_cast<out_type *>(output + channel * out_stride[0]) = maximum;
    }
}

template void spe_reduce_max_nc<float, float, EPILOGUE_TYPE_NONE>(void *,
                                                                  int64_t,
                                                                  const std::array<int64_t, 2> &,
                                                                  void *,
                                                                  int64_t,
                                                                  const std::array<int64_t, 2> &,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);
template void spe_reduce_max_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>(void *,
                                                                            int64_t,
                                                                            const std::array<int64_t, 2> &,
                                                                            void *,
                                                                            int64_t,
                                                                            const std::array<int64_t, 2> &,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *);
template void spe_reduce_max_nc<int8_t, int8_t, EPILOGUE_TYPE_NONE>(void *,
                                                                    int64_t,
                                                                    const std::array<int64_t, 2> &,
                                                                    void *,
                                                                    int64_t,
                                                                    const std::array<int64_t, 2> &,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int64_t,
                                                                    void *);

}  // namespace mlir::speir::spekernel_ext::scalar
