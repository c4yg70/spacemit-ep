// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/pir/include/pass/pass.h"

namespace pir {

// A view of the live graph bindings for one synchronous pass pipeline. Inputs
// only describe external ownership. Outputs are rewritten together with SSA.
// Isolated pattern tests can supply just the bindings relevant to their pass.
struct PirGraphContext {
    std::vector<Value> & outputs;
    TensorDataContext * tensors = nullptr;
    const std::vector<Value> * inputs = nullptr;

    static constexpr char kKey[] = "spine.graph_context";
    void Attach(Pass & pass) & { pass.SetNotOwned(kKey, this); }

    std::unique_ptr<Pass> Bind(std::unique_ptr<Pass> pass) & {
        Attach(*pass);
        return pass;
    }

    static PirGraphContext * Find(const Pass & pass) {
        return pass.Has(kKey) ? &pass.Get<PirGraphContext>(kKey) : nullptr;
    }
};

inline std::vector<Value> * GraphOutputs(const Pass & pass) {
    auto * graph = PirGraphContext::Find(pass);
    return graph ? &graph->outputs : nullptr;
}
inline const std::vector<Value> * GraphInputs(const Pass & pass) {
    auto * graph = PirGraphContext::Find(pass);
    return graph ? graph->inputs : nullptr;
}
inline TensorDataContext * GraphTensors(const Pass & pass) {
    auto * graph = PirGraphContext::Find(pass);
    return graph ? graph->tensors : nullptr;
}
inline const std::vector<Value> * GraphInitializers(const Pass & pass) {
    auto * tensors = GraphTensors(pass);
    return tensors ? &tensors->Initializers() : nullptr;
}

}  // namespace pir
