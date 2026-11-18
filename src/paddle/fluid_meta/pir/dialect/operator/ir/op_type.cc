// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/op_type.cc.

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"

namespace paddle {
namespace dialect {

bool SelectedRowsType::classof(Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return true;
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return classof(wrap_type.prim_type());
        }
    }
    return false;
}

SelectedRowsType SelectedRowsType::dyn_cast_impl(Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return SelectedRowsType(type.storage());
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return dyn_cast_impl(wrap_type.prim_type());
        }
    }
    return nullptr;
}

bool DenseTensorArrayType::classof(Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return true;
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return classof(wrap_type.prim_type());
        }
    }
    return false;
}

DenseTensorArrayType DenseTensorArrayType::dyn_cast_impl(Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return DenseTensorArrayType(type.storage());
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return dyn_cast_impl(wrap_type.prim_type());
        }
    }
    return nullptr;
}

bool SparseCooTensorType::classof(pir::Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return true;
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return classof(wrap_type.prim_type());
        }
    }
    return false;
}

SparseCooTensorType SparseCooTensorType::dyn_cast_impl(pir::Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return SparseCooTensorType(type.storage());
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return dyn_cast_impl(wrap_type.prim_type());
        }
    }
    return nullptr;
}

bool SparseCsrTensorType::classof(pir::Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return true;
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return classof(wrap_type.prim_type());
        }
    }
    return false;
}

SparseCsrTensorType SparseCsrTensorType::dyn_cast_impl(pir::Type type) {
    if (type) {
        if (type.type_id() == type_id()) {
            return SparseCsrTensorType(type.storage());
        }
        if (auto wrap_type = type.dyn_cast<pir::WrapTypeInterface>()) {
            return dyn_cast_impl(wrap_type.prim_type());
        }
    }
    return nullptr;
}

}  // namespace dialect
}  // namespace paddle

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::SelectedRowsType)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::DenseTensorArrayType)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::SparseCooTensorType)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::SparseCsrTensorType)
