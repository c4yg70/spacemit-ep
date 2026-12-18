// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/constant_folding_pass.h"

#include <string>
#include <algorithm>
#include <cstring>
#include <limits>

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include <vector>
#include <unordered_set>

#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/operation.h"

namespace pir {

namespace {

// Replace all uses of `op` with `input`, re-point any graph output that
// referenced `op`'s result, and erase `op`.
void FoldToInput(::pir::Operation * op, ::pir::Value input, std::vector<::pir::Value> * outputs) {
    ReplaceValueAndOutputs(op->result(0), input, outputs);
    op->Erase();
}

// Evaluate only the unfused floating point semantic operations. Quantized
// operands/attributes remain explicit and are outside this evaluator's contract.
bool FoldPointwise(::pir::Operation * op, std::vector<::pir::Value> * outputs,
                   TensorDataContext * constants, std::unordered_set<Value> & generated) {
    if (!constants || op->num_results() != 1) return false;
    const auto & name = op->name();
    const bool unary = name == "pd_op.relu";
    if (!unary && name != "pd_op.add" && name != "pd_op.subtract" &&
        name != "pd_op.multiply" && name != "pd_op.divide") return false;
    const size_t input_count = unary ? 1 : 2;
    if (op->num_operands() < input_count) return false;
    // Accept short floating forms and legacy empty optional encoding slots.
    for (size_t i = input_count; i < op->num_operands(); ++i)
        if (op->operand_source(i)) return false;
    if (op->HasAttribute("precision") && op->attribute<::pir::StrAttribute>("precision").AsString() != "float") return false;
    // This evaluator implements only ordinary broadcast arithmetic and Relu.
    // Legacy axis/broadcast and fused activation change those semantics; keep
    // such operations visible for consumer validation instead of guessing.
    for (const auto & attribute : op->attributes()) {
        if (attribute.first != "precision" && attribute.first != "sym_shape_str") return false;
    }
    auto result_type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    // An unranked descriptor cannot prove either the element count or
    // broadcasting. In particular, it must not produce an empty constant.
    if (!result_type || result_type.dims().size() < 0) return false;
    auto dtype = result_type.dtype();
    const bool f16 = dtype.isa<::pir::Float16Type>();
    if (!f16 && !dtype.isa<::pir::Float32Type>()) return false;
    const size_t width = f16 ? sizeof(phi::dtype::float16) : sizeof(float);
    const auto dims = common::vectorize(result_type.dims());
    const auto count = [](const std::vector<int64_t> & shape, size_t * size) {
        *size = 1;
        for (int64_t dim : shape) {
            if (dim < 0 || (dim != 0 && *size > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) return false;
            *size *= static_cast<size_t>(dim);
        }
        return true;
    };
    size_t elements;
    if (!count(dims, &elements)) return false;
    std::vector<std::vector<int64_t>> input_dims;
    std::vector<TensorDataContext::ByteView> input_bytes;
    for (size_t i = 0; i < input_count; ++i) {
        auto value = op->operand_source(i);
        auto type = value.type().dyn_cast<::pir::DenseTensorType>();
        const auto bytes = constants->Find(value);
        if (!type || type.dims().size() < 0 || type.dtype() != dtype || !bytes) return false;
        auto shape = common::vectorize(type.dims());
        size_t size;
        if (shape.size() > dims.size() || !count(shape, &size) || size > std::numeric_limits<size_t>::max() / width || bytes->size() != size * width) return false;
        for (size_t axis = 0; axis < shape.size(); ++axis)
            if (shape[axis] != 1 && shape[axis] != dims[dims.size() - shape.size() + axis]) return false;
        input_dims.push_back(std::move(shape));
        input_bytes.push_back(*bytes);
    }
    const auto read = [&](size_t input, size_t linear) {
        const auto & shape = input_dims[input];
        size_t index = 0, stride = 1;
        for (size_t reverse = 0; reverse < dims.size(); ++reverse) {
            const size_t axis = dims.size() - reverse - 1;
            const size_t coordinate = linear % dims[axis];
            linear /= dims[axis];
            if (reverse < shape.size()) {
                const auto extent = shape[shape.size() - reverse - 1];
                if (extent != 1) index += coordinate * stride;
                stride *= extent;
            }
        }
        if (f16) {
            phi::dtype::float16 value;
            std::memcpy(&value, input_bytes[input].data() + index * width, width);
            return static_cast<float>(value);
        }
        float value;
        std::memcpy(&value, input_bytes[input].data() + index * width, width);
        return value;
    };
    if (elements > std::numeric_limits<size_t>::max() / width) return false;
    auto values = constants->CreateConstantWriter(elements * width);
    for (size_t i = 0; i < elements; ++i) {
        const float x = read(0, i);
        const float y = unary ? 0.0f : read(1, i);
        const float result = unary ? (x < 0.0f ? 0.0f : x) :
                             name == "pd_op.add" ? x + y : name == "pd_op.subtract" ? x - y :
                             name == "pd_op.multiply" ? x * y : x / y;
        if (f16) {
            const phi::dtype::float16 half(result);
            std::memcpy(values.data() + i * width, &half, width);
        } else {
            std::memcpy(values.data() + i * width, &result, width);
        }
    }
    auto folded = constants->RegisterBuffer(*op->GetParent(), result_type, std::move(values).Finish());
    const auto operands = op->operands_source();
    FoldToInput(op, folded, outputs);
    generated.insert(folded);
    // Only values produced by this pass can be retired here. A graph output
    // can have no SSA use, and a fixture may not supply an output list.
    if (outputs) {
        for (auto operand : operands) {
            if (operand && generated.count(operand) && operand.use_empty() &&
                std::find(outputs->begin(), outputs->end(), operand) == outputs->end()) {
                constants->ReleasePayload(operand);
                generated.erase(operand);
            }
        }
    }
    return true;
}

bool TryFold(::pir::Operation * op, std::vector<::pir::Value> * outputs) {
    const std::string & name = op->name();

    // QDQ round trips include rounding and saturation and are not identities.

    // reshape to the same shape -> input
    if (name == "pd_op.reshape") {
        // A declaration is a semantic boundary even when the shape is equal.
        // Shape operands are resolved by TensorViewCanonicalizePass.
        if (paddle::dialect::GetReshapeResultRoles(op) || op->num_operands() != 1) return false;
        auto shape   = ReadIntegerArrayAttr(op->attribute("shape"));
        const auto type = AsTensorType(op->operand_source(0));
        if (!type || type.dims().size() < 0) return false;
        auto in_dims = ::common::vectorize(type.dims());
        if (shape && *shape == in_dims) {
            FoldToInput(op, op->operand_source(0), outputs);
            return true;
        }
        return false;
    }

    return false;
}

}  // namespace

ConstantFoldingPass::ConstantFoldingPass() : ::pir::Pass("constant_folding_pass", 1) {}

void ConstantFoldingPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = ::pir::GraphOutputs(*this);

    auto * constants = ::pir::GraphTensors(*this);
    std::vector<::pir::Operation *> ops;
    for (auto & o : block) {
        ops.push_back(&o);
    }
    std::unordered_set<Value> generated;
    for (auto * o : ops) {
        if (o == nullptr || o->GetParent() == nullptr) {
            continue;
        }
        if (!FoldPointwise(o, outputs, constants, generated)) TryFold(o, outputs);
    }
}

std::unique_ptr<::pir::Pass> CreateConstantFoldingPass() {
    return std::make_unique<ConstantFoldingPass>();
}

}  // namespace pir

REGISTER_IR_PASS(constant_folding_pass, pir::ConstantFoldingPass);
