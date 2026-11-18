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

// Host-side replacement for the LLVM-JIT runtime symbol registry. The EmitC
// path links extern functions directly through the host compiler, so this only
// needs to record name -> address mappings; no LLVM is involved.
#pragma once

#include <string>
#include <unordered_map>

namespace cinn {
namespace backends {

class GlobalSymbolRegistry {
 public:
  static GlobalSymbolRegistry& Global() {
    static GlobalSymbolRegistry instance;
    return instance;
  }

  void* Lookup(const std::string& name) const {
    auto it = symbols_.find(name);
    return it == symbols_.end() ? nullptr : it->second;
  }

  void RegisterFn(const std::string& name, void* fn) { symbols_[name] = fn; }

 private:
  GlobalSymbolRegistry() = default;
  std::unordered_map<std::string, void*> symbols_;
};

}  // namespace backends
}  // namespace cinn
