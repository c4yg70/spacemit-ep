// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/op_attribute.cc.

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"

#include "paddle/common/enforce.h"
#include "paddle/common/errors.h"

namespace paddle {
namespace dialect {

const phi::IntArray & IntArrayAttribute::data() const {
    return storage()->GetAsKey();
}

phi::DataType DataTypeAttribute::data() const {
    return storage()->GetAsKey();
}

phi::Place PlaceAttribute::data() const {
    return storage()->GetAsKey();
}

DataLayout DataLayoutAttribute::data() const {
    return storage()->GetAsKey();
}

phi::Scalar ScalarAttribute::data() const {
    if (isa<pir::FloatAttribute>()) {
        return phi::Scalar(dyn_cast<pir::FloatAttribute>().data());
    } else if (isa<pir::DoubleAttribute>()) {
        return phi::Scalar(dyn_cast<pir::DoubleAttribute>().data());
    } else if (isa<pir::Int32Attribute>()) {
        return phi::Scalar(dyn_cast<pir::Int32Attribute>().data());
    } else if (isa<pir::IndexAttribute>()) {
        return phi::Scalar(dyn_cast<pir::IndexAttribute>().data());
    } else if (isa<pir::Int64Attribute>()) {
        return phi::Scalar(dyn_cast<pir::Int64Attribute>().data());
    } else if (isa<pir::BoolAttribute>()) {
        return phi::Scalar(dyn_cast<pir::BoolAttribute>().data());
    } else if (isa<pir::StrAttribute>()) {
        return phi::Scalar(dyn_cast<pir::StrAttribute>().AsString());
    } else if (isa<pir::Complex64Attribute>()) {
        return phi::Scalar(dyn_cast<pir::Complex64Attribute>().data());
    } else if (isa<pir::Complex128Attribute>()) {
        return phi::Scalar(dyn_cast<pir::Complex128Attribute>().data());
    } else {
        PADDLE_THROW(
            common::errors::Unimplemented("Unsupported ir attribute when casting it into "
                                          "phi scalar."));
    }
}

}  // namespace dialect
}  // namespace paddle

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::IntArrayAttribute)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ScalarAttribute)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::DataTypeAttribute)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::PlaceAttribute)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::DataLayoutAttribute)
