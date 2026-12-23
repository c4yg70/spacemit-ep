// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../operator/utils/shape_analysis_utils.h. Only
// GetOutputShape is used by the CINN lowering; the grad-shape helpers were not.

#pragma once

#include <set>
#include <string>
#include <unordered_map>

#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace paddle {
namespace dialect {

inline const std::unordered_map<std::string, std::set<std::string>> & GetAllOpOriginalAttributes() {
    static const std::unordered_map<std::string, std::set<std::string>> attributes{
        { "pd_op.concat",    { "axis" }                                               },
        { "pd_op.reshape",   {}                                                       },
        { "pd_op.slice",     { "axes", "decrease_axis", "infer_flags" }               },
        { "pd_op.sum",       { "axis", "keepdim", "dtype" }                           },
        { "pd_op.max",       { "axis", "keepdim" }                                    },
        { "pd_op.reduce_l2", { "axis", "keepdim" }                                    },
        { "pd_op.min",       { "axis", "keepdim" }                                    },
        { "pd_op.prod",      { "axis", "keepdim", "dtype" }                           },
        { "pd_op.transpose", { "perm" }                                               },
        { "pd_op.pool2d_avg", { "kernel_size", "strides", "paddings", "dilations", "ceil_mode", "padding_algorithm", "data_format" } },
        { "pd_op.pool2d_max", { "kernel_size", "strides", "paddings", "dilations", "ceil_mode", "padding_algorithm", "data_format" } },
        { "pd_op.poolnd_global_avg", { "data_format" } },
        { "pd_op.poolnd_global_max", { "data_format" } }
    };
    return attributes;
}

const symbol::ShapeOrDataDimExprs & GetOutputShape(const pir::InferSymbolicShapeContext * infer_context,
                                                   pir::Operation *                       op,
                                                   int                                    index);

}  // namespace dialect
}  // namespace paddle
