// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/stmt.h"
#include "spacemit_epc_core.h"

namespace cinn::hlir::framework {

// One source of truth for grouping, lowering and EmitC symbol resolution.
// This table is independent of the spine-kernel artifact/template registry.
enum class GroupExecutionKind { kTileKernel, kWholeOperator };

struct OperatorCallSpec {
    const char *       pir_name;
    const char *       name_space;
    const char *       func_name;
    // The second entry point of the same operator, called once per region
    // compile on the host thread (never per worker). Declared and called by the
    // generated ForwardPrepare; both symbols share the registry's abi_version.
    const char *       prepare_name;
    int                abi_version;
    int                min_input_count;
    int                max_input_count;
    int                output_count;
    GroupExecutionKind execution;
};

const OperatorCallSpec * FindOperatorCallSpec(const std::string & pir_name);
void                     ValidateWholeOperator(const ::pir::Operation & op, bool require_static = true);

// The op's attributes, serialized as `key=value;...` in sorted key order. This
// is how a whole operator receives the parameters its descriptors cannot carry
// (a declared layout, a class count, ...): the text is baked into the generated
// unit as a literal, and Prepare parses it once per region compile.
std::string SerializeOperatorAttributes(const ::pir::Operation & op);
ir::Expr    MakeOperatorAttributes(const ::pir::Operation & op);

// The array is a traversable IR value, not a C++ string embedded in an attr.
ir::Expr MakeMetadataArray(std::vector<ir::Expr> values);

// base is the address of logical index zero. The bufferization/slot binding
// has already applied the view offset. Never add view.offset_bytes again.
// Descriptor/array declarations must dominate uses in the same worker scope.
ir::Expr   MakeTensorDescriptor(ir::Expr              base,
                                std::vector<ir::Expr> shape,
                                std::vector<ir::Expr> strides_elements,
                                DLDataType            dtype,
                                std::string           local_name);
DLDataType DecodeOperatorDType(const ir::Expr & expression);

ir::Expr MakeTensorDescriptorFromView(const SpineBufferView & view, std::string local_name);

// Resolve and validate the final base through immutable descriptor updates.
ir::Expr ResolveTensorDescriptorBase(const ir::Expr & descriptor);

enum class MemrefField { kBase, kShape, kStrides };

// Immutable IR chain; EmitC materializes ordered mutations of a local value.
// Shape/stride updates must preserve rank. Metadata arrays own their storage
// in generated code, never std::array{...}.data() temporaries across statements.
ir::Expr MakeTensorDescriptorUpdate(const ir::Expr & previous, MemrefField field, ir::Expr value);
ir::Expr MakeTensorDescriptorArray(std::vector<ir::Expr> values, std::string local_name);
ir::Expr MakeOperatorContext();

// The call site's own prepared context, resolved by EmitC to the local holding
// this site's contrib_operator_ctx slot. It carries the site ordinal the
// lowering assigned: that ordinal is the site's identity, so the generated
// unit can index the table, name the Forward local, and check that the ordinals
// it sees are exactly [0, count).
ir::Expr MakeOperatorCtxSlot(int64_t site_ordinal);

// read_args = [ctx, ctx_slot, inputs, input_size, outputs, output_size,
// attributes]: the six ABI operands Forward takes, plus the serialized attribute
// string that only Prepare takes. write_args = actual output tensor identities
// for effects/lifetime analysis. Output descriptor arrays in read_args DO NOT
// replace write_args.
ir::Expr MakeOperatorCall(const OperatorCallSpec & spec,
                          ir::Expr                 context,
                          ir::Expr                 ctx_slot,
                          ir::Expr                 inputs,
                          ir::Expr                 outputs,
                          ir::Expr                 attributes,
                          std::vector<ir::Expr>    written_tensors);

// Validate ABI metadata and output descriptor / write-set storage identity.
const OperatorCallSpec & ValidateOperatorCall(const ir::Call & call);

// The caller validates static schema, allocation reachability and disjoint writes.
// Every worker executes this body once; it adds no worker-zero guard.
// The site ordinal is the group's whole-operator ordinal within the region (0-based,
// contiguous in program order), assigned by the group-lowering driver before its
// parallel fan-out so the value cannot depend on which worker lowers which group.
ir::stmt::BlockRef BuildWholeOperatorCallBody(const ::pir::Operation &                     op,
                                              const std::vector<const SpineBufferView *> & inputs,
                                              const std::vector<const SpineBufferView *> & outputs,
                                              const std::string &                          local_prefix,
                                              int64_t                                      site_ordinal);

}  // namespace cinn::hlir::framework
