// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <istream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace spacemit::tools {

inline void ReadProviderOptions(std::istream & input, std::unordered_map<std::string, std::string> & options) {
    std::string pair;
    while (input >> pair) {
        const auto pos = pair.find('|');
        if (pos == std::string::npos || pos == 0 || pos + 1 == pair.size() ||
            pair.find('|', pos + 1) != std::string::npos) {
            throw std::runtime_error("Invalid provider option: " + pair);
        }
        if (!options.emplace(pair.substr(0, pos), pair.substr(pos + 1)).second) {
            throw std::runtime_error("Duplicate provider option: " + pair.substr(0, pos));
        }
    }
    if (input.bad() || !input.eof()) {
        throw std::runtime_error("Failed to read provider options");
    }
}

}  // namespace spacemit::tools
