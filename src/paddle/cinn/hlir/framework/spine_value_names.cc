// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_value_names.h"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework {

::pir::Value ResolveTensorViewSource(::pir::Value value) {
    while (value && value.defining_op()) {
        auto * def = value.defining_op();
        if (def->isa<paddle::dialect::ExtractTensorOp>()) {
            value = def->operand_source(0);
            continue;
        }
        break;
    }
    return value;
}

namespace {

void CollectBlockValues(const ::pir::Block & block, std::vector<::pir::Value> * values) {
    for (const auto & op : block) {
        for (auto value : op.operands_source()) {
            values->push_back(value);
        }
        for (auto value : op.results()) {
            values->push_back(value);
        }
        for (uint32_t region = 0; region < op.num_regions(); ++region) {
            for (const auto & nested : op.region(region)) {
                CollectBlockValues(nested, values);
            }
        }
    }
}

// Every value a Stage-4 lowering can ask a name for: the group buffer
// interfaces (what the composer stitches across groups) plus every operand and
// result anywhere in the program, each together with the DDR source it resolves
// to (the lowering names an extract view after the buffer it reads).
std::vector<::pir::Value> CollectNameableValues(const SpineBufferizationResult & buffers,
                                                const ::pir::Program &           program) {
    std::vector<::pir::Value> values;
    for (const auto & group : buffers.groups()) {
        values.insert(values.end(), group.inputs.begin(), group.inputs.end());
        values.insert(values.end(), group.outputs.begin(), group.outputs.end());
        for (const auto & entry : group.output_full_values) {
            values.push_back(entry.first);
            values.push_back(entry.second);
        }
    }
    CollectBlockValues(*program.block(), &values);
    const std::size_t distinct = values.size();
    for (std::size_t i = 0; i < distinct; ++i) {
        values.push_back(ResolveTensorViewSource(values[i]));
    }
    return values;
}

}  // namespace

SpineValueNames::SpineValueNames(const SpineBufferizationResult & buffers, const ::pir::Program & program) {
    const std::vector<::pir::Value> values = CollectNameableValues(buffers, program);

    // Names the bufferized descriptors already carry. A freshly minted name must
    // not collide with one of them, or two unrelated tensors would merge.
    std::unordered_set<std::string> storage_names;
    storage_names.reserve(values.size());
    for (auto value : values) {
        if (value && buffers.Contains(value)) {
            storage_names.insert(buffers.Tensor(value)->name);
        }
    }

    std::size_t fresh = 0;
    names_.reserve(values.size());
    for (auto value : values) {
        if (!value || names_.count(value) != 0) {
            continue;
        }
        if (buffers.Contains(value)) {
            names_.emplace(value, buffers.Tensor(value)->name);
            continue;
        }
        const auto source = ResolveTensorViewSource(value);
        if (source && buffers.Contains(source)) {
            names_.emplace(value, buffers.Tensor(source)->name);
            continue;
        }
        const std::string hint = pir::CompatibleInfo::kNamePrefix;
        std::string       name;
        do {
            name = fresh == 0 ? hint : hint + "_" + std::to_string(fresh);
            ++fresh;
        } while (storage_names.count(name) != 0);
        names_.emplace(value, std::move(name));
    }
}

const std::string & SpineValueNames::Name(::pir::Value value) const {
    const auto it = names_.find(value);
    PADDLE_ENFORCE_NE(it, names_.end(),
                      ::common::errors::InvalidArgument(
                          "SpineValueNames has no entry for a value the lowering is naming; "
                          "the pre-walk missed a naming site"));
    return it->second;
}

}  // namespace cinn::hlir::framework
