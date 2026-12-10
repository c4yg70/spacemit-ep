// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace common {

struct EinsumLabels {
    std::vector<std::string> inputs;
    std::string output;
};

// Parse named ONNX axes. An implicit RHS contains the labels appearing once,
// in alphabetical order. Equations with ellipses retain their declared result.
inline std::optional<EinsumLabels> ParseEinsumLabels(std::string equation) {
    equation.erase(std::remove(equation.begin(), equation.end(), ' '), equation.end());
    const auto arrow = equation.find("->");
    const auto lhs = equation.substr(0, arrow);
    std::array<size_t, 26> counts{};
    EinsumLabels labels;
    size_t start = 0;
    for (;;) {
        const auto comma = lhs.find(',', start);
        auto & term = labels.inputs.emplace_back(lhs.substr(start, comma - start));
        for (char c : term) {
            if (c < 'a' || c > 'z') return {};
            ++counts[c - 'a'];
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (arrow == std::string::npos) {
        for (size_t i = 0; i < counts.size(); ++i) {
            if (counts[i] == 1) labels.output += static_cast<char>('a' + i);
        }
    } else {
        labels.output = equation.substr(arrow + 2);
        for (size_t i = 0; i < labels.output.size(); ++i) {
            const auto c = labels.output[i];
            if (c < 'a' || c > 'z' || !counts[c - 'a'] || labels.output.find(c) != i) return {};
        }
    }
    return labels;
}

template <typename Dim, typename Broadcast, typename Equal>
std::optional<std::vector<Dim>> EinsumOutputShape(const std::string & equation,
                                                  const std::vector<std::vector<Dim>> & shapes,
                                                  Broadcast broadcast, Equal equal) {
    const auto labels = ParseEinsumLabels(equation);
    if (!labels || labels->inputs.size() != shapes.size()) return {};
    std::array<std::optional<Dim>, 26> dimensions;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto & term = labels->inputs[i];
        if (term.size() != shapes[i].size()) return {};
        std::array<std::optional<Dim>, 26> local;
        for (size_t axis = 0; axis < term.size(); ++axis) {
            auto & dim = local[term[axis] - 'a'];
            dim = dim ? equal(*dim, shapes[i][axis]) : shapes[i][axis];
        }
        for (size_t j = 0; j < local.size(); ++j) {
            if (local[j]) dimensions[j] = dimensions[j] ? broadcast(*dimensions[j], *local[j]) : *local[j];
        }
    }
    std::vector<Dim> output;
    for (char c : labels->output) output.push_back(*dimensions[c - 'a']);
    return output;
}
}  // namespace common
