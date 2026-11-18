// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../pir/utils/general_functions.h. Only the helpers the
// CINN lowering calls (GetUsedExternalValue / GetValueDtype / GetTensorDtype)
// are kept; the Scope/Variable helpers were dropped (no framework Scope).

#pragma once

#include <unordered_set>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/phi_meta/common/data_type.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace pir {

inline phi::DataType GetTensorDtype(Type type) {
    if (!type) {
        return phi::DataType::UNDEFINED;
    }
    if (auto dense = type.dyn_cast<paddle::dialect::DenseTensorType>()) {
        return paddle::dialect::TransToPhiDataType(dense.dtype());
    }
    if (auto coo = type.dyn_cast<paddle::dialect::SparseCooTensorType>()) {
        return paddle::dialect::TransToPhiDataType(coo.dtype());
    }
    if (auto csr = type.dyn_cast<paddle::dialect::SparseCsrTensorType>()) {
        return paddle::dialect::TransToPhiDataType(csr.dtype());
    }
    if (auto sr = type.dyn_cast<paddle::dialect::SelectedRowsType>()) {
        return paddle::dialect::TransToPhiDataType(sr.dtype());
    }
    if (auto arr = type.dyn_cast<paddle::dialect::DenseTensorArrayType>()) {
        return paddle::dialect::TransToPhiDataType(arr.dtype());
    }
    return phi::DataType::UNDEFINED;
}

inline phi::DataType GetValueDtype(const Value & val) {
    return GetTensorDtype(val.type());
}

inline void GetUsedExternalValueImpl(std::unordered_set<Value> & defined_values,
                                     std::vector<Value> &        used_values,
                                     const Operation &           op) {
    for (size_t index = 0; index < op.num_operands(); ++index) {
        Value value = op.operand_source(index);
        if (defined_values.find(value) == defined_values.end()) {
            used_values.push_back(value);
            defined_values.insert(value);
        }
    }
    for (const auto & region : op) {
        for (const auto & block : region) {
            for (auto value : block.args()) {
                defined_values.insert(value);
            }
            for (const auto & [_, value] : block.kwargs()) {
                defined_values.insert(value);
            }
        }
        for (const auto & block : region) {
            for (const auto & inner_op : block) {
                GetUsedExternalValueImpl(defined_values, used_values, inner_op);
            }
        }
    }
}

inline std::vector<Value> GetUsedExternalValue(const Operation & op) {
    std::unordered_set<Value> defined_values{ nullptr };
    std::vector<Value>        used_values;
    GetUsedExternalValueImpl(defined_values, used_values, op);
    return used_values;
}

inline std::vector<Value> GetUsedExternalValue(const Block & block) {
    auto &                    args = block.args();
    std::unordered_set<Value> defined_values(args.begin(), args.end());
    std::vector<Value>        used_values;
    for (const auto & op : block) {
        GetUsedExternalValueImpl(defined_values, used_values, op);
    }
    return used_values;
}

template <typename TargetOpT, typename SourceOpT> bool IsDefinedBy(const SourceOpT & op, const size_t input_index) {
    const Operation * defined_op = op->operand_source(input_index).defining_op();
    return defined_op && defined_op->isa<TargetOpT>();
}

template <typename TargetOpT, typename SourceOpT> TargetOpT CastDefinedTo(const SourceOpT & op, const size_t idx) {
    Operation * defined_op = op->operand_source(idx).defining_op();
    return defined_op ? defined_op->dyn_cast<TargetOpT>() : TargetOpT();
}

}  // namespace pir
