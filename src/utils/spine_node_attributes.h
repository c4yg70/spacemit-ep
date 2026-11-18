// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "framework/spine_graph.h"
#include "utils/node_helper.h"

namespace spacemit::utils {
// Attribute access is semantic graph logic. Lowerings must not instantiate or
// depend on another backend's executable operators to read this metadata.
struct SpineNodeAttributes {
    template <typename T>
    static T GetAttributes(framework::SpineNode * node, const std::string & name, std::optional<T> fallback) {
        const auto found = node->Attributes().find(name);
        if (found == node->Attributes().end()) {
            SPINE_EXPECT(fallback.has_value(), "attribute {} is missing on {}", name, node->Name());
            return *fallback;
        }
        if constexpr (std::is_same_v<T, core::SpineDims>) {
            return core::SpineDims(found->second.ints().begin(), found->second.ints().end());
        } else if constexpr (std::is_same_v<T, std::string>) {
            return found->second.s();
        } else if constexpr (std::is_floating_point_v<T>) {
            return found->second.f();
        } else {
            return found->second.i();
        }
    }

    static core::SpineDims GetKernelShape(framework::SpineNode * node) {
        if (node->Attributes().count("kernel_shape")) {
            return GetAttributes(node, "kernel_shape", std::optional<core::SpineDims>{});
        }
        SPINE_EXPECT(node->InputCount() > 1, "kernel_shape is missing on {}", node->Name());
        const auto dims = node->Input(1).Dim();
        SPINE_EXPECT(dims.size() >= 2, "kernel input rank is invalid on {}", node->Name());
        return core::SpineDims(dims.begin() + 2, dims.end());
    }

    static core::SpineDims GetStrides(framework::SpineNode * node, size_t rank) {
        return GetAttributes(node, "strides", std::optional<core::SpineDims>(core::SpineDims(rank, 1)));
    }

    static core::SpineDims GetDilations(framework::SpineNode * node, size_t rank) {
        return GetAttributes(node, "dilations", std::optional<core::SpineDims>(core::SpineDims(rank, 1)));
    }

    static core::SpineDims GetPads(framework::SpineNode * node, size_t rank) {
        return GetAttributes(node, "pads", std::optional<core::SpineDims>(core::SpineDims(rank * 2, 0)));
    }

    static utils::AutoPadType GetAutoPad(framework::SpineNode * node) {
        return utils::StringToAutoPadType(GetAttributes(node, "auto_pad", std::optional<std::string>("NOTSET")));
    }

    static int64_t GetGroup(framework::SpineNode * node) {
        return GetAttributes(node, "group", std::optional<int64_t>(1));
    }

    static int64_t GetAxis(framework::SpineNode * node, int64_t fallback) {
        return GetAttributes(node, "axis", std::optional<int64_t>(fallback));
    }
};
}  // namespace spacemit::utils
