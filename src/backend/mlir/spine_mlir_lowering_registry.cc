// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_lowering_registry.h"

namespace spacemit::backend {

SpineMlirLoweringRegistry::RegistrationResult SpineMlirLoweringRegistry::Register(std::string op_type,
                                                                                  LoweringFn  lowering,
                                                                                  std::string source) {
    std::unique_lock lock(mutex_);
    if (op_type.empty()) {
        last_error_ = "MLIR lowering registration rejected: operator type is empty";
        return RegistrationResult::kEmptyOperatorType;
    }
    if (!IsValidOperatorType(op_type)) {
        last_error_ = "MLIR lowering registration rejected: invalid operator type '" + op_type + "'";
        return RegistrationResult::kInvalidOperatorType;
    }
    if (!lowering) {
        last_error_ = "MLIR lowering registration rejected for '" + op_type + "': callback is empty";
        return RegistrationResult::kEmptyCallback;
    }
    if (lowerings_.find(op_type) != lowerings_.end()) {
        last_error_ = "MLIR lowering registration rejected for '" + op_type + "': duplicate operator type";
        return RegistrationResult::kDuplicateOperatorType;
    }

    lowerings_.emplace(std::move(op_type), Entry{ std::move(lowering), std::move(source) });
    last_error_.clear();
    return RegistrationResult::kRegistered;
}

SpineMlirLoweringRegistry::LoweringFn SpineMlirLoweringRegistry::Lookup(const std::string & op_type) const {
    std::shared_lock lock(mutex_);
    const auto       it = lowerings_.find(op_type);
    return it == lowerings_.end() ? LoweringFn{} : it->second.lowering;
}

SpineMlirLoweringRegistry::Entry SpineMlirLoweringRegistry::LookupEntry(const std::string & op_type) const {
    std::shared_lock lock(mutex_);
    const auto       it = lowerings_.find(op_type);
    return it == lowerings_.end() ? Entry{} : it->second;
}

bool SpineMlirLoweringRegistry::Contains(const std::string & op_type) const {
    std::shared_lock lock(mutex_);
    return lowerings_.find(op_type) != lowerings_.end();
}

std::size_t SpineMlirLoweringRegistry::Size() const {
    std::shared_lock lock(mutex_);
    return lowerings_.size();
}

std::string SpineMlirLoweringRegistry::LastError() const {
    std::shared_lock lock(mutex_);
    return last_error_;
}

bool SpineMlirLoweringRegistry::IsValidOperatorType(const std::string & op_type) {
    for (unsigned char c : op_type) {
        if (std::isspace(c) || std::iscntrl(c)) {
            return false;
        }
    }
    return true;
}

}  // namespace spacemit::backend
