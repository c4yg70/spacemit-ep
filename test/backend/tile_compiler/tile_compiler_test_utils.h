// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace onnxruntime::spacemit::test_helpers {

// Every finite element must meet at least one tolerance. Checking only the
// largest absolute error can hide a smaller, relatively unacceptable error.
inline ::testing::AssertionResult CompareOutputs(const std::vector<float> & actual,
                                                 const std::vector<float> & reference,
                                                 double                     atol,
                                                 double                     rtol) {
    if (actual.size() != reference.size() || actual.empty()) {
        return ::testing::AssertionFailure()
               << "invalid output sizes: actual=" << actual.size() << ", reference=" << reference.size();
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(reference[i])) {
            return ::testing::AssertionFailure() << "nonfinite output at index " << i << " (actual=" << actual[i]
                                                 << ", reference=" << reference[i] << ")";
        }
        const double diff = std::fabs(static_cast<double>(actual[i]) - reference[i]);
        const double rel  = diff / (std::fabs(static_cast<double>(reference[i])) + 1e-8);
        if (diff > atol && rel > rtol) {
            return ::testing::AssertionFailure() << "output mismatch at index " << i << ": abs diff=" << diff
                                                 << " (atol " << atol << "), rel diff=" << rel << " (rtol " << rtol
                                                 << "), actual=" << actual[i] << ", reference=" << reference[i];
        }
    }
    return ::testing::AssertionSuccess();
}

}  // namespace onnxruntime::spacemit::test_helpers
