// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "paddle/phi_meta/common/scalar.h"
#include "paddle/pir/include/core/operation_utils.h"
#include "paddle/pir/include/core/type.h"
#include "paddle/pir/include/core/value.h"

namespace pir {
class Builder;
class IrContext;
class Operation;
}  // namespace pir

namespace paddle::dialect {

struct AssignValueData {
    int64_t              count;
    std::size_t          element_bytes;
    // One native element for a splat, count native elements for explicit data.
    // A zero-element result has no payload.
    std::vector<uint8_t> bytes;
};

AssignValueData                     ReadAssignValueData(const ::pir::Operation & op);
// Static shape readers accept rank-one INT32 or INT64 literals. The result
// contains every integer, including repeated elements of a broadcast.
std::optional<std::vector<int64_t>> ReadAssignValueIntegers(::pir::Value value, bool allow_scalar = false);
// Returns the single literal converted to the result's element type.
std::optional<::phi::Scalar>        ReadAssignValueSplat(::pir::Value value);
::pir::Value                        BuildAssignValue(::pir::Builder &,
                                                     const ::phi::Scalar &        value,
                                                     const std::vector<int64_t> & shape,
                                                     ::pir::Type                  dtype);

// Hooks used by the generated PIR op.
::pir::Attribute MakeAssignValueScalarAttribute(::pir::IrContext * ctx, const ::phi::Scalar & value);
::pir::Type      InferAssignValueType(const ::pir::AttributeMap & attrs);
void             VerifyAssignValue(const ::pir::Operation & op);

}  // namespace paddle::dialect
