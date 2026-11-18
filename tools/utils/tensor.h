// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace spacemit::testing {
struct Tensor {
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

struct Comparison {
    bool        passed     = false;
    size_t      mismatches = 0, nonfinite = 0;
    long double max_abs = 0, max_rel = 0;
    long double cosine = std::numeric_limits<long double>::quiet_NaN();
};

size_t                                  ElementSize(const std::string & dtype);
size_t                                  ElementCount(const std::vector<int64_t> & shape);
std::map<size_t, std::filesystem::path> IndexedNpyFiles(const std::filesystem::path & dir, const std::string & prefix);
Tensor                                  ReadNpy(const std::filesystem::path & path);
void                                    WriteNpy(const std::filesystem::path & path, const Tensor & tensor);
Comparison       Compare(const Tensor & actual, const Tensor & expected, double atol, double rtol);
std::vector<int> TopK(const Tensor & tensor, size_t k);
void             Normalize(Tensor & tensor, const std::vector<double> & mean, const std::vector<double> & scale);
}  // namespace spacemit::testing
