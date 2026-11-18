// Copyright (c) 2021 CINN Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Host (no-LLVM) replacement for the upstream LLVM-JIT backend compiler.
//
// The retained compiler infrastructure depends on this abstract interface to
// turn a lowered CINN ir::Module into host-executable code. The upstream
// implementation lived in compiler.cc and drove LLVM JIT; in this SpacemiT EP
// integration LLVM is intentionally not bundled, so only the interface is kept.
// A host EmitC implementation of Compiler::Create is the integration point for
// the TileCompiler backend.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

#include "paddle/cinn/backends/global_symbol_registry.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/ir/module.h"

namespace cinn {
namespace backends {

class Compiler {
  public:
    static std::shared_ptr<Compiler> Create(const common::Target & target);

    virtual ~Compiler() = default;

    virtual void Build(const ir::Module & module, const std::string & code = "") = 0;
    virtual void AppendCX86(const ir::Module & module)                           = 0;
    virtual void AppendBroadcastSwitchModule(const ir::Module & module)          = 0;
    virtual void EndCompile()                                                    = 0;
    virtual void SetFusionHash(size_t hash)                                      = 0;
    virtual void LoadAndRegisterFromCache()                                      = 0;

    /// Retrieve a host function by \p fn_name (returns null if not registered).
    /// The EmitC path registers extern functions through GlobalSymbolRegistry.
    void * Lookup(std::string_view fn_name) const {
        return GlobalSymbolRegistry::Global().Lookup(std::string(fn_name));
    }
};

}  // namespace backends
}  // namespace cinn
