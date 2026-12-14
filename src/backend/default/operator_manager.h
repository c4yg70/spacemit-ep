// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
// Borrowed for a single factory invocation. The dispatch owns its selected
// kernel and configuration, never these per-call vectors or options.
struct DispatchInputs {
    const OperatorItem &                 item;
    const std::vector<SpineTensorInfo> & inputs;
    const std::vector<SpineTensorInfo> & outputs;
    const NativeKernelOptions &          options;

    const SpineTensorInfo & SingleOutput() const;
};

using DispatchFactory = std::unique_ptr<ComputeDispatch> (*)(const DispatchInputs &);
enum class LayoutRule { kGeneral, kChannelsLast };

struct OperatorSpec {
    DispatchFactory create{ nullptr };
    LayoutRule      layout{ LayoutRule::kGeneral };
};

class OperatorManager {
  public:
    static bool                          Register(const std::string &, OperatorSpec);
    static bool                          Has(const std::string &);
    static std::unique_ptr<OperatorItem> CreateOperator(const pir::Operation &);
};
}  // namespace spacemit::operator_impl
