// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "dataset.h"
#include <memory>

namespace spacemit::testing {
class Session {
  public:
    virtual ~Session()                                                  = default;
    virtual std::vector<Tensor> Run(const std::vector<Tensor> & inputs) = 0;
};

std::unique_ptr<Session> CreateEpcSession(const Options & options);
std::unique_ptr<Session> CreateOnnxSession(const Options & options);

struct RunResult {
    std::vector<Tensor> outputs;
    double              milliseconds = 0;
};

std::vector<RunResult> RunDataset(const Options & options, const std::vector<Sample> & samples, bool epc);
void                   SaveOutputs(const std::filesystem::path &  root,
                                   const std::string &            side,
                                   const std::vector<Sample> &    samples,
                                   const std::vector<RunResult> & results);
}  // namespace spacemit::testing
