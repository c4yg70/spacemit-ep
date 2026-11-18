// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::framework {
class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirLoweringContext;

// Maps an ONNX/Spine operator type to its MLIR lowering callback.
//
// The registry is deliberately independent from the graph-building loop. The
// callback receives a narrow lowering context rather than the builder itself,
// so lookup and registration semantics remain stable as builder internals grow.
class SpineMlirLoweringRegistry {
  public:
    using LoweringFn = std::function<bool(SpineMlirLoweringContext &, SpineNode *)>;

    enum class RegistrationResult {
        kRegistered,
        kEmptyOperatorType,
        kEmptyCallback,
        kInvalidOperatorType,
        kDuplicateOperatorType,
    };

    struct Entry {
        LoweringFn  lowering;
        std::string source;
    };

    // Register a lowering exactly once. The optional source is included in
    // diagnostics and makes ownership visible when the registry grows.
    RegistrationResult Register(std::string op_type, LoweringFn lowering, std::string source = {});

    // Compatibility helper for call sites that only need a boolean result.
    bool RegisterIfAbsent(std::string op_type, LoweringFn lowering, std::string source = {}) {
        return Register(std::move(op_type), std::move(lowering), std::move(source)) == RegistrationResult::kRegistered;
    }

    // Returns an empty callback when no lowering is registered.
    LoweringFn Lookup(const std::string & op_type) const;

    // Returns a copy of the entry so callers never hold a reference across a
    // concurrent registration.
    Entry LookupEntry(const std::string & op_type) const;

    bool Contains(const std::string & op_type) const;

    std::size_t Size() const;

    std::string LastError() const;

  private:
    static bool IsValidOperatorType(const std::string & op_type);

    mutable std::shared_mutex              mutex_;
    std::unordered_map<std::string, Entry> lowerings_;
    std::string                            last_error_;
};

}  // namespace spacemit::backend
