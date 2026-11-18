// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "options.h"
#include "tensor.h"
#include <map>

namespace spacemit::testing {
struct Sample {
    std::string              id;
    std::vector<Tensor>      inputs;
    std::map<size_t, Tensor> references;
    size_t                   label = 0;
};

std::vector<Sample> LoadTestDataset(const Options & options);
std::vector<Sample> LoadImageNetDataset(const Options & options);
}  // namespace spacemit::testing
