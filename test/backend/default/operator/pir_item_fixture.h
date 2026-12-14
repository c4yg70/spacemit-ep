// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/operator_manager.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builder.h"

#include <unordered_map>

namespace spacemit::test {
// Declare before the items. PIR owns logical types and SSA edges, while the
// test keeps control of each descriptor's pitches, address and scratch.
class PirItems {
    pir::IrContext *                                 ctx_ = pir::IrContext::Instance();
    pir::Program                                     program_{ ctx_ };
    std::unordered_map<const DLTensor *, pir::Value> values_;

    pir::Type Type(const DLTensor & view) const {
        core::SpineDims shape;
        if (view.ndim) {
            shape.assign(view.shape, view.shape + view.ndim);
        }
        return pir::MakeTensorType(ctx_, cinn::tile_compiler::DTypeToPirType(view.dtype, ctx_), shape);
    }

  public:
    PirItems() { paddle::dialect::RegisterOperatorDialect(); }

    pir::Builder builder{ ctx_, program_.block() };

    pir::Attribute Ints(const core::SpineDims & values) const {
        return paddle::dialect::IntArrayAttribute::get(ctx_, phi::IntArray(values));
    }

    std::unique_ptr<operator_impl::OperatorItem> Wire(const std::string &           kind,
                                                      std::vector<DLTensor *>       inputs,
                                                      std::vector<DLTensor *>       outputs,
                                                      std::initializer_list<size_t> constants  = {},
                                                      const pir::AttributeMap &     attributes = {}) {
        const auto info = ctx_->GetRegisteredOpInfo(kind);
        SPINE_EXPECT(info, "Unregistered PIR test operation {}", kind);
        std::vector<pir::Value> operands;
        for (const auto * input : inputs) {
            if (!input) {
                operands.emplace_back();
                continue;
            }
            auto & value = values_[input];
            if (!value) {
                value = program_.block()->AddArg(Type(*input));
            }
            operands.push_back(value);
        }
        std::vector<pir::Type> types;
        for (const auto * output : outputs) {
            types.push_back(Type(*output));
        }
        auto * op = builder.Build(operands, attributes, types, info);
        for (size_t i = 0; i < outputs.size(); ++i) {
            values_[outputs[i]] = op->result(i);
        }
        auto item          = operator_impl::OperatorManager::CreateOperator(*op);
        item->GetInputs()  = std::move(inputs);
        item->GetOutputs() = std::move(outputs);
        item->GetConstantInputs().assign(item->InputCount(), false);
        for (auto slot : constants) {
            item->GetConstantInputs().at(slot) = true;
        }
        return item;
    }
};
}  // namespace spacemit::test
