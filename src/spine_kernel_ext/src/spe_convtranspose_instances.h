// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

// Private instance inventory shared by scalar/RVV definitions. Public headers
// retain only primary declarations; dispatch validates this exact geometry set.
#define SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, KH, KW, SH, SW)                                      \
    template void spe_col2im_2d_nc<IN, OUT, KH, KW, SH, SW>(                                       \
        const IN *, OUT *, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t);
#define SPE_COL2IM_INSTANTIATE(IN, OUT)                                                            \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 2, 2, 2, 2)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 3, 3, 3, 3)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 4, 4, 4, 4)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 8, 8, 8, 8)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 1, 4, 1, 1)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 1, 8, 1, 8)                                              \
    template void spe_col2im_2d_nc_common<IN, OUT>(                                                \
        const IN *, OUT *, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
#define SPE_CONVTRANSPOSE_INSTANTIATE_PACK(T, PI)                                                                 \
    template void spe_conv2d_transpose_mmt4d_pack_weight<T, 32, 8, PI>(const T *, T *, int64_t, int64_t, int64_t, \
                                                                       int64_t, int64_t);
#define SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(T)                                                                  \
    template void spe_conv2d_transpose_finalize<T>(const float *, const float *, T *, std::array<int64_t, 2>,      \
                                                   std::array<int64_t, 2>, std::array<int64_t, 2>, int64_t, float, \
                                                   float);
