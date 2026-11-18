// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream .../operator/utils/op_yaml_info_util.h. Only the fields
// the CINN lowering reads (name / inplace) are kept.

#pragma once

#include <string>
#include <utility>
#include <vector>

namespace paddle {
namespace dialect {

struct OpInputInfo {
    std::string name;
};

struct OpOutputInfo {
    std::string name;
};

struct OpAttributeInfo {
    std::string name;
};

struct OpRunTimeInfo {
    std::vector<std::pair<std::string, std::string>> inplace;
};

}  // namespace dialect
}  // namespace paddle
