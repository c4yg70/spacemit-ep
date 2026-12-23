// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/native_kernel_utils.h"

namespace spacemit::operator_impl::detail {
inline std::array<int64_t, 5> PackedCorrectionShape(const SpineTensorInfo & weight, const std::string & format) {
    const auto & dims = weight.shape;
    if (format == "nc_kh_kw_m_nb") {
        SPINE_EXPECT(dims.size() == 5, "Default invalid GDW packed correction weight");
        for (auto extent : dims) {
            SPINE_EXPECT(extent > 0, "Default correction weight requires positive extents");
        }
        return { dims[0], 1, Multiply(dims[1], dims[2]), Multiply(dims[3], dims[4]), 1 };
    }
    const size_t rank = format == "nc_kc_kh_kw_nb_kb" ? 6 : format == "nc_kc_kw_nb_kb" ? 5 : 4;
    SPINE_EXPECT(dims.size() >= rank && (format == "nc_kc_nb_kb" || dims.size() <= rank + 1),
                 "Default invalid packed correction weight");
    for (auto extent : dims) {
        SPINE_EXPECT(extent > 0, "Default correction weight requires positive extents");
    }
    const size_t extra = dims.size() - rank;
    int64_t      nc    = 1;
    for (size_t i = 0; i <= extra; ++i) {
        nc = Multiply(nc, dims[i]);
    }
    if (format == "nc_kc_nb_kb") {
        return { nc, dims[1 + extra], 1, dims[2 + extra], dims[3 + extra] };
    }
    if (format == "nc_kc_kb_nb") {
        return { nc, dims[1 + extra], dims[2 + extra], dims[3 + extra], 1 };
    }
    if (format == "nc_kh_kw_nb") {
        return { nc, 1, Multiply(dims[1 + extra], dims[2 + extra]), dims[3 + extra], 1 };
    }
    if (format == "nc_kc_kw_nb_kb") {
        return { nc, dims[1 + extra], dims[2 + extra], dims[3 + extra], dims[4 + extra] };
    }
    SPINE_EXPECT(format == "nc_kc_kh_kw_nb_kb", "Default unknown packed correction format");
    return { nc, dims[1 + extra], Multiply(dims[2 + extra], dims[3 + extra]), dims[4 + extra], dims[5 + extra] };
}

inline void RequirePreparationScalar(const SpineTensorInfo & tensor) {
    SPINE_EXPECT(Product(tensor.shape) == 1, "Default preparation parameter must be scalar");
}
}  // namespace spacemit::operator_impl::detail
