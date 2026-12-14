// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/external_port_copy_pass.h"

#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"

namespace pir {
namespace {

using ::paddle::dialect::CopyOp;

// The two atomic view ops whose caller-port edges need a materializing copy.
// Their names are the only dispatch key: the importer emits them as raw
// pd_op.concat / pd_op.split and the specialization pass leaves them alone.
constexpr char kConcat[] = "pd_op.concat";
constexpr char kSplit[]  = "pd_op.split";

// A concat reads its operands and writes one output. Every operand bound to a
// caller port is first moved into a private buffer: the concat then only sees
// internal producers, which bufferization can fold onto its output sections
// (or, when it cannot, materialize without holding up a whole atomic group).
void MaterializeConcatOperands(Builder & builder, Operation * concat, const std::unordered_set<Value> & ports) {
    const uint32_t operands = concat->num_operands();
    for (uint32_t i = 0; i < operands; ++i) {
        const Value operand = concat->operand_source(i);
        if (!operand || ports.count(operand) == 0) {
            continue;
        }
        builder.set_insertion_point(concat);
        auto copy = builder.Build<CopyOp>(operand);
        concat->operand(i).set_source(copy.result(0));
    }
}

// A split reads one operand and writes its results, each section bound to its
// own address. A result that is ALSO a graph output keeps the caller's output
// port: the copy is inserted right after the split (before every consumer, so
// dominance holds) and the graph-output handle is re-pointed at it, exactly as
// the weight copy does for a constant output.
void MaterializeSplitResults(Builder & builder, Operation * split, std::vector<Value> * outputs) {
    for (uint32_t r = 0; r < split->num_results(); ++r) {
        const Value result    = split->result(r);
        bool        is_output = false;
        for (const auto & output : *outputs) {
            is_output |= output == result;
        }
        if (!is_output) {
            continue;
        }
        builder.SetInsertionPointAfter(split);
        const Value copy = builder.Build<CopyOp>(result).result(0);
        for (auto & output : *outputs) {
            if (output == result) {
                output = copy;
            }
        }
    }
}

}  // namespace

ExternalPortCopyPass::ExternalPortCopyPass(std::vector<::pir::Value> inputs) :
    ::pir::Pass("external_port_copy_pass", /*opt_level=*/2),
    inputs_(std::move(inputs)) {}

void ExternalPortCopyPass::Run(::pir::Operation * op) {
    auto *                    outputs = ::pir::GraphOutputs(*this);
    std::unordered_set<Value> ports(inputs_.begin(), inputs_.end());
    if (outputs != nullptr) {
        ports.insert(outputs->begin(), outputs->end());
    }
    if (ports.empty()) {
        return;
    }

    Block &                  block = op->dyn_cast<ModuleOp>().block();
    // Snapshot the block before mutating it so an inserted copy is never
    // revisited as a view op (the copies themselves need no adaptation).
    std::vector<Operation *> ops;
    for (auto & sub : block) {
        ops.push_back(&sub);
    }

    Builder builder(::pir::IrContext::Instance(), &block);
    for (auto * view_op : ops) {
        if (view_op->name() == kConcat) {
            MaterializeConcatOperands(builder, view_op, ports);
        } else if (view_op->name() == kSplit && outputs != nullptr) {
            MaterializeSplitResults(builder, view_op, outputs);
        }
    }
}

std::unique_ptr<::pir::Pass> CreateExternalPortCopyPass(std::vector<::pir::Value> inputs) {
    return std::make_unique<ExternalPortCopyPass>(std::move(inputs));
}

}  // namespace pir

REGISTER_IR_PASS(external_port_copy_pass, pir::ExternalPortCopyPass);
