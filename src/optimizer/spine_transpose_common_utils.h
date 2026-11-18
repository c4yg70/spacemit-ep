// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "framework/spine_graph.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;

namespace transpose_utils {

inline bool GetTransposePermAttr(SpineNode * trans, std::vector<int64_t> & perm) {
    if (!trans || trans->OpType() != "Transpose") {
        return false;
    }

    perm.clear();
    auto it = trans->Attributes().find("perm");
    if (it == trans->Attributes().end() || it->second.ints_size() == 0) {
        return true;
    }

    perm.reserve(static_cast<size_t>(it->second.ints_size()));
    for (int i = 0; i < it->second.ints_size(); ++i) {
        perm.push_back(it->second.ints(i));
    }
    return true;
}

inline bool IsValidPerm(const std::vector<int64_t> & perm) {
    const size_t         n    = perm.size();
    std::vector<int64_t> seen = perm;
    std::sort(seen.begin(), seen.end());
    for (size_t i = 0; i < n; ++i) {
        if (seen[i] != static_cast<int64_t>(i)) {
            return false;
        }
    }
    return true;
}

inline bool TryGetRankFromOnnx(const SpineGraph & view, const std::string & tensor_name, size_t & rank) {
    const auto * arg = view.GetSpineTensor(tensor_name);
    if (!arg) {
        return false;
    }
    const auto * tp = arg->GetDeclaredType();
    if (!tp || !tp->has_tensor_type()) {
        return false;
    }
    const auto & tt = tp->tensor_type();
    if (!tt.has_shape()) {
        return false;
    }
    rank = static_cast<size_t>(tt.shape().dim_size());
    return rank > 0;
}

}  // namespace transpose_utils
}  // namespace spacemit::optimizer
