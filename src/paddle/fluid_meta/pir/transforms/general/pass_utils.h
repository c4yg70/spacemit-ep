// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shared helpers for the frontend optimization passes.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace pir {

/// Pass attribute key carrying the graph output values (std::vector<pir::Value>),
/// set by the optimizer so fusion passes can re-point outputs they replace and
/// dead-code elimination knows which values are live.
inline constexpr char kGraphOutputsAttr[] = "graph_outputs";
inline constexpr char kGraphInputsAttr[] = "graph_inputs";

// Diagnostic provenance is non-semantic and must not affect matcher attribute
// schemas or CSE. The source graph owns this pointer for the program lifetime.
inline constexpr char kSourceNodeProperty[] = "spine.source_node";
inline void CopySourceProvenance(::pir::Value from, ::pir::Value to) {
    if (from && to && to.defining_op() && !to.property(kSourceNodeProperty)) {
        if (auto * source = from.property(kSourceNodeProperty)) {
            to.set_property(kSourceNodeProperty, { source, [](void *) {} });
        }
    }
}

/// Replace all uses of `from` with `to` and re-point any graph output that
/// referenced `from`. `outputs` is the optimizer's graph-output list (may be
/// nullptr when the pass runs without one); `Value::ReplaceAllUsesWith` only
/// rewires IR uses, so the external output handles must be updated here to keep
/// them consistent with the rewritten graph — otherwise a later pass (DCE)
/// seeded from those handles sees a dangling value and erases the whole graph.
inline void ReplaceValueAndOutputs(::pir::Value            from,
                                   ::pir::Value            to,
                                   std::vector<::pir::Value> * outputs) {
    CopySourceProvenance(from, to);
    from.ReplaceAllUsesWith(to);
    if (outputs != nullptr) {
        for (auto & v : *outputs) {
            if (v == from) {
                v = to;
            }
        }
    }
}

/// A dimension is dynamic when it is negative (Paddle uses -1; the Spine
/// graph uses kSpineDynamicDim == INT64_MIN).
inline bool IsDynamicDim(int64_t dim) {
    return dim < 0;
}

inline ::pir::DenseTensorType AsTensorType(::pir::Value v) {
    return v.type().dyn_cast<::pir::DenseTensorType>();
}

inline std::vector<int64_t> ValueDims(::pir::Value v) {
    auto dt = AsTensorType(v);
    return dt ? ::common::vectorize(dt.dims()) : std::vector<int64_t>{};
}

inline ::pir::Type ValueDtype(::pir::Value v) {
    auto dt = AsTensorType(v);
    return dt ? dt.dtype() : ::pir::Type();
}

inline ::pir::DenseTensorType MakeTensorType(::pir::IrContext *           ctx,
                                             ::pir::Type                  dtype,
                                             const std::vector<int64_t> & dims) {
    return ::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
}

/// Read an int64 array attribute as std::vector<int64_t>; empty if absent.
inline std::vector<int64_t> IntArrayAttr(::pir::Operation * op, const std::string & key) {
    auto attr = op->attribute(key);
    if (!attr) {
        return {};
    }
    auto arr = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        return {};
    }
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        out.push_back(arr.at(i).dyn_cast<::pir::Int64Attribute>().data());
    }
    return out;
}

/// Read an int64 scalar attribute; returns `default_value` when absent.
inline int64_t IntAttr(::pir::Operation * op, const std::string & key, int64_t default_value = 0) {
    auto attr = op->attribute(key);
    if (!attr) {
        return default_value;
    }
    return attr.dyn_cast<::pir::Int64Attribute>().data();
}

}  // namespace pir
