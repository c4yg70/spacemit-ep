// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/op_attribute.h.

#pragma once

#include "paddle/fluid_meta/pir/dialect/operator/ir/attribute_storage.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/phi_meta/common/scalar.h"
#include "paddle/phi_meta/core/enforce.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/dll_decl.h"

namespace paddle {
namespace dialect {
inline const char kForceBackendAttr[] = "__force_backend__";
inline const char kCanRunTrtAttr[]    = "__l_trt__";

class IR_API IntArrayAttribute : public pir::Attribute {
  public:
    using Attribute::Attribute;

    DECLARE_ATTRIBUTE_UTILITY_FUNCTOR(IntArrayAttribute, IntArrayAttributeStorage);

    bool operator<(const IntArrayAttribute & right) const { return storage() < right.storage(); }

    const phi::IntArray & data() const;

    static std::string name() { return "a_intarray"; }
};

class IR_API ScalarAttribute : public pir::Attribute {
  public:
    using Attribute::Attribute;

    static bool classof(pir::Attribute val) {
        return (val.type_id() == pir::BoolAttribute::type_id()) || (val.type_id() == pir::FloatAttribute::type_id()) ||
               (val.type_id() == pir::DoubleAttribute::type_id()) ||
               (val.type_id() == pir::Int32Attribute::type_id()) || (val.type_id() == pir::IndexAttribute::type_id()) ||
               (val.type_id() == pir::Int64Attribute::type_id()) || (val.type_id() == pir::StrAttribute::type_id()) ||
               (val.type_id() == pir::Complex64Attribute::type_id()) ||
               (val.type_id() == pir::Complex128Attribute::type_id());
    }

    static pir::Attribute get(pir::IrContext * ctx, phi::Scalar scalar) { return TransToIrAttribute(scalar, ctx); }

    phi::Scalar data() const;

    static std::string name() { return "a_scalar"; }
};

class IR_API DataTypeAttribute : public pir::Attribute {
  public:
    using Attribute::Attribute;

    DECLARE_ATTRIBUTE_UTILITY_FUNCTOR(DataTypeAttribute, DataTypeAttributeStorage);

    bool operator<(const DataTypeAttribute & right) const { return storage() < right.storage(); }

    phi::DataType data() const;

    static std::string name() { return "a_dtype"; }
};

class IR_API PlaceAttribute : public pir::Attribute {
  public:
    using Attribute::Attribute;

    DECLARE_ATTRIBUTE_UTILITY_FUNCTOR(PlaceAttribute, PlaceAttributeStorage);

    bool operator<(const PlaceAttribute & right) const { return storage() < right.storage(); }

    phi::Place data() const;

    static std::string name() { return "a_place"; }
};

class IR_API DataLayoutAttribute : public pir::Attribute {
  public:
    using Attribute::Attribute;

    DECLARE_ATTRIBUTE_UTILITY_FUNCTOR(DataLayoutAttribute, DataLayoutAttributeStorage);

    bool operator<(const DataLayoutAttribute & right) const { return storage() < right.storage(); }

    DataLayout data() const;

    static std::string name() { return "a_layout"; }
};

}  // namespace dialect
}  // namespace paddle

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::IntArrayAttribute)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::ScalarAttribute)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::DataTypeAttribute)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::PlaceAttribute)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::DataLayoutAttribute)
