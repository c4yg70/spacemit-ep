// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <limits>
#include <stdexcept>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace paddle::dialect {

// The permute-expand whole-operator contract, shared by PIR inference and the
// lowering so hand-authored PIR cannot bypass it.
//
// The op performs ONE single-axis move (the NCHW -> NHWC channel move), then
// pads the two spatial axes and zero-extends the channel axis to
// `channel_align`. The padding layout is the OUTPUT (NHWC) layout:
// paddings = [top, left, bottom, right], so the result is
//   [N, H + top + bottom, W + left + right, align_up(C, channel_align)].
//
// `channel_align` is what makes the result consumable by the IME2 fused im2col
// pack, whose channel stride is fixed: every added channel is filled with the
// activation zero point, exactly like every padded spatial position.
struct PermuteExpandShape {
    std::vector<int64_t> output;
};

inline std::vector<int64_t> ValidatePermuteExpandSingleAxis(const std::vector<::pir::Type> & inputs,
                                                            const ::pir::AttributeMap &      attrs, bool require_static = true) {
    const auto require = [](bool condition, const char * message) {
        if (!condition) throw std::invalid_argument(std::string("pd_op.permute_expand_single_axis: ") + message);
    };
    require(inputs.size() == 2, "requires the feature and the fill value");
    const auto integer = [&](const char * name, int64_t fallback) {
        auto it = attrs.find(name);
        if (it == attrs.end()) return fallback;
        auto value = it->second.dyn_cast<::pir::Int64Attribute>();
        require(static_cast<bool>(value), "integer attributes must be int64");
        return value.data();
    };

    const auto feature = inputs[0].dyn_cast<::pir::DenseTensorType>();
    require(static_cast<bool>(feature), "the feature must be a tensor");
    require(feature.dtype().isa<::pir::Int8Type>(), "only the int8 transport is supported");
    const auto dims = ::common::vectorize(feature.dims());
    require(dims.size() == 4, "the feature must have rank four");
    for (auto d : dims) require((!require_static && d < 0) || d > 0, "requires positive static dimensions");

    const auto fill = inputs[1].dyn_cast<::pir::DenseTensorType>();
    require(static_cast<bool>(fill), "the fill value must be a tensor");
    require(fill.dtype() == feature.dtype(), "the fill value must share the feature dtype");
    const auto fill_dims = ::common::vectorize(fill.dims());
    require(!fill_dims.empty(), "the fill value must be a non-empty tensor");

    const int64_t from = integer("from", -1);
    const int64_t to   = integer("to", -1);
    require(from >= 0 && to >= 0 && from < to && to == 3,
            "only a single-axis move whose destination is the last axis is supported");
    const int64_t channel_align = integer("channel_align", 0);
    require(channel_align > 0 && channel_align <= 64, "channel_align must be a positive channel count");

    std::vector<int64_t> pads(4, 0);
    if (auto it = attrs.find("paddings"); it != attrs.end()) {
        auto array = it->second.dyn_cast<::pir::ArrayAttribute>();
        require(static_cast<bool>(array) && array.size() == 4, "paddings must have four entries");
        for (std::size_t i = 0; i < 4; ++i) {
            auto value = array.at(i).dyn_cast<::pir::Int64Attribute>();
            require(static_cast<bool>(value), "paddings must be int64");
            pads[i] = value.data();
            require(pads[i] >= 0, "paddings must be non-negative");
        }
    }

    const int64_t channels = dims[from];
    require(channels <= channel_align, "channel_align must not shrink the channel axis");
    require(channels + (channel_align - 1) <= std::numeric_limits<int64_t>::max(),
            "aligned channel count overflows");
    const int64_t aligned = channels < 0 ? -1 : ((channels + channel_align - 1) / channel_align) * channel_align;

    // The move is [N,C,H,W] -> [N,H,W,C]; the pads act on the moved layout's H
    // and W. Derive the output extents from the INPUT axis order so the check
    // does not depend on the caller having permuted already.
    std::vector<int64_t> moved;
    moved.reserve(4);
    for (int64_t axis = 0; axis < 4; ++axis) {
        if (axis == from) continue;
        moved.push_back(dims[axis]);
    }
    moved.insert(moved.begin() + to, channels);
    require(moved.size() == 4, "the moved shape must have rank four");
    for (int64_t i = 0; i < 4; ++i) {
        require(moved[i] <= std::numeric_limits<int64_t>::max() - pads[i],
                "padded extent overflows");
    }
    return { moved[0], moved[1] < 0 ? -1 : moved[1] + pads[0] + pads[2],
             moved[2] < 0 ? -1 : moved[2] + pads[1] + pads[3], aligned };
}

}  // namespace paddle::dialect
