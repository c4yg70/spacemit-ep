// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <vector>

namespace cinn::hlir::framework {

// Compatibility shape projection consumed by existing budget/schedule APIs.
// Only ProjectLegacyHalos(GroupWindowPlan) derives these values.
struct GroupHalo {
    std::vector<int64_t> before;
    std::vector<int64_t> after;
};

}  // namespace cinn::hlir::framework
