// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#include <onnxruntime_cxx_api.h>

namespace spacemit::test_runner {

class Unsupported : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct NamedTensor {
    std::string name;
    Ort::Value  value;
};

NamedTensor LoadTensor(const std::filesystem::path & path);
std::string CompareTensors(const Ort::Value &    actual,
                           const Ort::Value &    expected,
                           double                atol,
                           double                rtol,
                           std::optional<double> cosine);

}  // namespace spacemit::test_runner
