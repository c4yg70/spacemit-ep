// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../interface/infer_symbolic_shape/infer_sym_utils.h.
// Only the header-only helpers the CINN lowering calls (GetVectorAttr /
// HasCompleteData / GetExprVecFromData / GetExprVecFromShape) are kept; the
// functions needing infer_sym_utils.cc were unused and dropped.

#pragma once

#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/common/errors.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

// To make codes shorter
using ExprVec         = std::vector<symbol::DimExpr>;
using ShapeOrData     = symbol::ShapeOrDataDimExprs;
using TensorExprs     = symbol::TensorShapeOrDataDimExprs;
using TensorListExprs = symbol::TensorListShapeOrDataDimExprs;

namespace paddle {
namespace dialect {
namespace details {

template <typename T> struct AttributeTrait;

template <> struct AttributeTrait<std::int64_t> {
    using value_type = pir::Int64Attribute;
};

template <> struct AttributeTrait<int> {
    using value_type = pir::Int32Attribute;
};

template <> struct AttributeTrait<float> {
    using value_type = pir::FloatAttribute;
};

template <> struct AttributeTrait<double> {
    using value_type = pir::DoubleAttribute;
};

template <typename T = int64_t> std::vector<T> GetVectorAttr(const pir::Operation * op, const std::string & name) {
    using value_type = typename AttributeTrait<T>::value_type;

    const auto & attr_map = op->attributes();
    PADDLE_ENFORCE(attr_map.count(name),
                   common::errors::PreconditionNotMet("attr [%s] MUST in attribute map for [%s] op", name, op->name()));
    const auto & val = attr_map.at(name);

    PADDLE_ENFORCE(val.isa<pir::ArrayAttribute>(),
                   common::errors::PreconditionNotMet("axis Type MUST ArrayAttribute for [%s] op", op->name()));
    auto           array_list = val.dyn_cast<pir::ArrayAttribute>().AsVector();
    std::vector<T> vec_res;
    if (array_list.size() > 0) {
        PADDLE_ENFORCE_EQ(array_list[0].isa<value_type>(), true,
                          common::errors::Unimplemented("the 0th elementwise MUST be ir::Int64Attribute"));
        for (size_t i = 0; i < array_list.size(); ++i) {
            vec_res.push_back(array_list[i].dyn_cast<value_type>().data());
        }
    }
    return vec_res;
}

// Complete means that all the items in tensor or tensor_list have symbolic data
// representations.
inline bool HasCompleteData(const ShapeOrData & shapeordata) {
    return shapeordata.Match([&](const symbol::TensorShapeOrDataDimExprs & impl) { return impl.data().has_value(); },
                             [&](const symbol::TensorListShapeOrDataDimExprs & impl) {
                                 for (size_t i = 0; i < impl.size(); i++) {
                                     if (!impl[i].data().has_value()) {
                                         return false;
                                     }
                                 }
                                 return true;
                             },
                             [&](const symbol::RankedTensorArrayShapeOrDataDimExprs & impl) { return false; },
                             [&](const symbol::NullShapeOrDataDimExpr & impl) { return false; });
}

inline ExprVec GetExprVecFromData(const ShapeOrData & shapeordata) {
    PADDLE_ENFORCE_EQ(HasCompleteData(shapeordata), true,
                      common::errors::Fatal("ShapeOrDataDimExprs must have complete data info "
                                            "when calling GetExprVecFromData"));
    ExprVec result;
    shapeordata.Match([&](const symbol::TensorShapeOrDataDimExprs & impl) { result = impl.data().value(); },
                      [&](const symbol::TensorListShapeOrDataDimExprs & impl) {
                          for (size_t i = 0; i < impl.size(); i++) {
                              for (auto expr : impl[i].data().value()) {
                                  result.emplace_back(expr);
                              }
                          }
                      },
                      [&](const symbol::RankedTensorArrayShapeOrDataDimExprs & impl) { return; },
                      [&](const symbol::NullShapeOrDataDimExpr & impl) { return; });
    return result;
}

inline ExprVec GetExprVecFromShape(const ShapeOrData & shapeordata) {
    const auto GetShapeExprsFromList = [&]() {
        ExprVec         result;
        TensorListExprs list = shapeordata.dyn_cast<symbol::TensorListShapeOrDataDimExprs>();
        for (size_t i = 0; i < list.size(); i++) {
            for (auto expr : list[i].data().value()) {
                result.emplace_back(expr);
            }
        }
        return result;
    };
    if (shapeordata.isa<TensorListExprs>()) {
        return GetShapeExprsFromList();
    } else {
        return shapeordata.shape();
    }
}

}  // namespace details
}  // namespace dialect
}  // namespace paddle
