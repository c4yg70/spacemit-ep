// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT.

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <glog/logging.h>

#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

// Ops whose result is NOT a function of (operands, attributes): uniform draws
// randomness and empty returns uninitialized memory. Two of them can share a
// key yet must stay separate ops, so they never merge.
bool IsReferentiallyTransparent(const Operation * op) {
    const std::string name = op->name();
    return name != "pd_op.uniform" && name != "pd_op.empty";
}

// Equality key: ops with the same name, operands, attributes, and result
// types produce the same value. PIR attributes and types are interned in the
// IrContext storage uniquer (equal content => equal storage), so pointer
// equality is content equality. Result types are implied by the rest through
// InferMeta but are compared defensively, so an op whose type depends on
// state outside the key can never merge.
struct OpKey {
    std::string        name;
    std::vector<Value> operands;
    AttributeMap       attributes;
    std::vector<Type>  result_types;
};

std::size_t CombineHash(std::size_t seed, std::size_t value) {
    return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

struct OpKeyHash {
    std::size_t operator()(const OpKey & key) const {
        std::size_t seed = std::hash<std::string>{}(key.name);
        for (const Value & operand : key.operands) {
            seed = CombineHash(seed, std::hash<Value>{}(operand));
        }
        // AttributeMap equality ignores iteration order. Hash each name/value
        // pair together, then combine pairs without depending on that order.
        std::size_t attributes_hash = 0;
        for (const auto & [name, attribute] : key.attributes) {
            attributes_hash += CombineHash(std::hash<std::string>{}(name), attribute.hash());
        }
        seed = CombineHash(seed, key.attributes.size());
        seed = CombineHash(seed, attributes_hash);
        for (const Type & type : key.result_types) {
            seed = CombineHash(seed, std::hash<Type>{}(type));
        }
        return seed;
    }
};

struct OpKeyEqual {
    bool operator()(const OpKey & key, const OpKey & other) const {
        return key.name == other.name && key.operands == other.operands &&
               key.attributes == other.attributes && key.result_types == other.result_types;
    }
};

}  // namespace

class CommonSubexpressionEliminationPass : public Pass {
  public:
    explicit CommonSubexpressionEliminationPass(std::vector<Value> protected_values = {})
        : Pass("common_subexpression_elimination_pass", /*opt_level=*/1),
          protected_(protected_values.begin(), protected_values.end()) {}

    bool CanApplyOn(Operation * op) const override { return op->isa<ModuleOp>(); }

    void Run(Operation * op) override {
        int64_t merged{ 0 };
        current_protected_ = protected_;
        // Earlier passes may replace output Values. Read binding tables when
        // CSE executes, not when its pass manager is assembled.
        if (auto * graph = PirGraphContext::Find(*this)) {
            current_protected_.insert(graph->outputs.begin(), graph->outputs.end());
            for (const auto * values : {GraphInputs(*this), GraphInitializers(*this)}) {
                if (values) current_protected_.insert(values->begin(), values->end());
            }
        }
        unique_storage_ = InplaceStorageRoots(op->dyn_cast<ModuleOp>().block());
        EliminateInBlock(op->dyn_cast<ModuleOp>().block(), &merged);
        AddStatistics(merged);
    }

  private:
    // A mergeable op computes a deterministic value from its operands and
    // attributes only, exposes at least one replaceable result, and carries no
    // region: a region may hold control flow the flat key cannot summarize.
    bool IsMergeable(Operation * op) const {
        for (auto result : op->results()) {
            if (unique_storage_.count(result)) return false;
        }
        return op->num_results() != 0 && op->num_regions() == 0 && !op->HasTrait<SideEffectTrait>() &&
               IsReferentiallyTransparent(op);
    }

    // An op defining a protected result is still a valid canonical (later
    // duplicates merge ONTO it), but is never erased itself: the caller holds
    // that handle outside the IR, and erasing it would leave the handle
    // dangling.
    bool DefinesProtectedResult(Operation * op) const {
        for (uint32_t i = 0; i < op->num_results(); ++i) {
            if (current_protected_.count(op->result(i)) != 0) {
                return true;
            }
        }
        return false;
    }

    static OpKey MakeKey(Operation * op) {
        OpKey key;
        key.name = op->name();
        for (uint32_t i = 0; i < op->num_operands(); ++i) {
            key.operands.push_back(op->operand_source(i));
        }
        key.attributes = op->attributes();
        for (uint32_t i = 0; i < op->num_results(); ++i) {
            key.result_types.push_back(op->result(i).type());
        }
        return key;
    }

    // Deduplicate one block. The map keys hold only canonical ops (first
    // occurrence per key); those are never erased, so the borrowed operands
    // and interned attributes in the stored keys stay valid. Erases are
    // deferred until the scan finishes so the block is never mutated while
    // being walked. Uses are rewired with ReplaceAllUsesWith BEFORE the
    // erase, which leaves the op use-empty for Erase().
    void EliminateInBlock(Block & block, int64_t * merged) {
        std::vector<Operation *> ops;
        for (Operation & op : block) {
            ops.push_back(&op);
        }

        std::unordered_map<OpKey, Operation *, OpKeyHash, OpKeyEqual> seen;
        std::vector<Operation *>                                      duplicates;
        for (Operation * op : ops) {
            for (uint32_t i = 0; i < op->num_regions(); ++i) {
                for (Block & inner_block : op->region(i)) {
                    EliminateInBlock(inner_block, merged);
                }
            }
            if (!IsMergeable(op)) {
                continue;
            }
            auto [it, inserted] = seen.emplace(MakeKey(op), op);
            if (inserted) {
                continue;  // first occurrence defines the canonical op
            }
            if (DefinesProtectedResult(op)) {
                continue;
            }
            Operation *        canonical = it->second;
            std::vector<Value> replacements;
            replacements.reserve(canonical->num_results());
            for (uint32_t i = 0; i < canonical->num_results(); ++i) {
                replacements.push_back(canonical->result(i));
            }
            op->ReplaceAllUsesWith(replacements);
            duplicates.push_back(op);
        }

        for (Operation * op : duplicates) {
            VLOG(4) << "cse: erase duplicate " << op->name();
            op->Erase();
            ++(*merged);
        }
    }

    std::unordered_set<Value> protected_;
    std::unordered_set<Value> current_protected_;
    std::unordered_set<Value> unique_storage_;
};

std::unique_ptr<Pass> CreateCommonSubexpressionEliminationPass(std::vector<Value> protected_values) {
    return std::make_unique<CommonSubexpressionEliminationPass>(std::move(protected_values));
}

}  // namespace pir

REGISTER_IR_PASS(common_subexpression_elimination_pass, pir::CommonSubexpressionEliminationPass);
