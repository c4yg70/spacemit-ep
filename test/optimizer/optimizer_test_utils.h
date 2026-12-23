// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstring>
#include <unordered_set>

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/frontend_optimize.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/passes_target_specialization.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "spine_graph_test_builder.h"
#include <gtest/gtest.h>

namespace spacemit::optimizer_test {
using core::SpineDims;
using onnxruntime::spacemit::SpineGraphTestBuilder;
using InitializerData = std::unordered_map<std::string, std::vector<uint8_t>>;

inline pir::TensorDataContext::Payloads SnapshotConstants(const pir::TensorDataContext & context) {
    pir::TensorDataContext::Payloads result;
    for (auto value : context.Initializers()) {
        if (const auto bytes = context.Find(value)) {
            result[value] = pir::TensorDataContext::Bytes(bytes->begin(), bytes->end());
        }
    }
    return result;
}

// Scheduled pass fixtures must remain valid before testing a rewrite. These
// flat imported blocks have only block arguments and earlier results in scope.
inline ::testing::AssertionResult HasValidSsaOrder(const pir::Block & block) {
    std::unordered_set<pir::Value> available;
    for (auto arg : block.args()) {
        available.insert(arg);
    }
    for (const auto & op : block) {
        for (auto input : op.operands_source()) {
            if (input && !available.count(input)) {
                return ::testing::AssertionFailure() << op.name() << " reads a value before its definition";
            }
        }
        for (auto result : op.results()) {
            available.insert(result);
        }
    }
    return ::testing::AssertionSuccess();
}

inline cinn::common::Target DefaultTestTarget() {
    return cinn::common::MakeSpacemiTTarget(spert::default_backend());
}

inline cinn::hlir::framework::TargetCapabilities DefaultTestCapabilities() {
    return cinn::hlir::framework::MakeTargetCapabilities(DefaultTestTarget());
}

template <typename T> std::vector<uint8_t> Bytes(const std::vector<T> & values) {
    std::vector<uint8_t> result(values.size() * sizeof(T));
    if (!result.empty()) {
        std::memcpy(result.data(), values.data(), result.size());
    }
    return result;
}

inline void AddEncoding(SpineGraphTestBuilder & builder,
                        InitializerData &       data,
                        const std::string &     name,
                        float                   scale,
                        int8_t                  zero,
                        SpineDims               dims = { 1 }) {
    builder.AddInitializer(name + "_scale", dims, core::dtype::kFloat32);
    builder.AddInitializer(name + "_zero", dims, core::dtype::kInt8);
    data[name + "_scale"] = Bytes<float>({ scale });
    data[name + "_zero"]  = Bytes<int8_t>({ zero });
}

inline void AddI64Init(SpineGraphTestBuilder &      builder,
                       InitializerData &            data,
                       const std::string &          name,
                       const std::vector<int64_t> & values) {
    builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, core::dtype::kInt64);
    data[name] = Bytes<int64_t>(values);
}

inline std::vector<pir::Operation *> FindOps(const pir::Program & program, const std::string & name) {
    std::vector<pir::Operation *> found;
    for (auto & op : *program.block()) {
        if (op.name() == name) {
            found.push_back(&op);
        }
    }
    return found;
}

inline void RunPirPass(cinn::tile_compiler::SpineGraphImportResult & imported, std::unique_ptr<pir::Pass> pass) {
    ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data, &imported.inputs };
    pass_graph.Attach(*pass);
    pir::PassManager pm(imported.program->module_op().ir_context());
    pm.AddPass(std::move(pass));
    ASSERT_TRUE(pm.Run(imported.program.get()));
    ASSERT_TRUE(HasValidSsaOrder(*imported.program->block()));
}

// Source provenance borrows graph nodes, so graph must outlive imported.
struct OptimizedGraph {
    std::unique_ptr<framework::SpineGraph>      graph;
    cinn::tile_compiler::SpineGraphImportResult imported;

    explicit OptimizedGraph(std::unique_ptr<framework::SpineGraph> source,
                            const InitializerData &                data             = {},
                            bool                                   default_consumer = false) :
        graph(std::move(source)) {
        imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        if (default_consumer) {
            cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
        } else {
            cinn::tile_compiler::RunPassesFrontendCommon(imported);
            cinn::hlir::framework::RunPassesTargetSpecialization(imported, DefaultTestTarget());
        }
    }

    std::vector<pir::Operation *> Forward(const std::string & name) const { return FindOps(*imported.program, name); }

    std::vector<pir::Operation *> Prepared(const std::string & name) const {
        std::vector<pir::Operation *> found;
        for (auto * op : Forward("pd_op.module_init")) {
            for (auto & nested : *op->dyn_cast<paddle::dialect::ModuleInitOp>().body()) {
                if (nested.name() == name) {
                    found.push_back(&nested);
                }
            }
        }
        return found;
    }

    static bool OwnedByInit(pir::Value value) {
        return value && value.defining_op() && value.defining_op()->name() == "pd_op.module_init";
    }

    // Inspect the real preparation dependency without evaluating or rewriting IR.
    static pir::Value PreparedSource(pir::Value value) {
        while (value && value.defining_op()) {
            auto * producer = value.defining_op();
            if (producer->name() == "pd_op.copy") {
                value = producer->operand_source(0);
            } else if (auto init = producer->dyn_cast<paddle::dialect::ModuleInitOp>()) {
                for (uint32_t i = 0; i < init.num_results(); ++i) {
                    if (init.result(i) == value) {
                        value = init.body()->back().operand_source(i);
                        break;
                    }
                }
            } else {
                break;
            }
        }
        return value;
    }

    std::vector<double> PreparedData(pir::Value value) const {
        return imported.tensor_data.Read(PreparedSource(value));
    }

    void ExpectInitIndependentOfInputs() const {
        for (auto * op : Forward("pd_op.module_init")) {
            for (auto & nested : *op->dyn_cast<paddle::dialect::ModuleInitOp>().body()) {
                for (auto operand : nested.operands_source()) {
                    EXPECT_EQ(std::count(imported.inputs.begin(), imported.inputs.end(), operand), 0) << nested.name();
                }
            }
        }
    }
};
}  // namespace spacemit::optimizer_test
