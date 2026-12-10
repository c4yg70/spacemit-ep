// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/common/einsum_shape.h"

namespace common {

struct EinsumContraction {
    struct Operand {
        size_t input;
        std::vector<int64_t> permutation, matrix_shape;
        bool transpose;
    };
    std::array<Operand, 2> operands;
    std::vector<int64_t> output_shape, expanded_shape, output_permutation;
};

// A binary contraction is a batched GEMM when both sides supply free labels and
// every reduced label occurs once in each operand. An outer product has K=1.
// Diagonals, one-sided reductions and ellipses need different semantics.
inline std::optional<EinsumContraction> PlanEinsumContraction(
    std::string equation, const std::array<std::vector<int64_t>, 2> & shapes, int64_t element_bytes) {
    const auto parsed = ParseEinsumLabels(std::move(equation));
    if (element_bytes <= 0 || !parsed || parsed->inputs.size() != 2) return {};
    const auto & terms = parsed->inputs;
    const auto & output = parsed->output;
    const auto unique_labels = [](const std::string & labels) {
        if (labels.empty() || labels.size() > ::common::DDim::kMaxRank) return false;
        for (size_t i = 0; i < labels.size(); ++i) {
            if (labels.find(labels[i]) != i) return false;
        }
        return true;
    };
    const auto fits = [&](const std::vector<int64_t> & shape) {
        int64_t bytes = element_bytes;
        for (auto dim : shape) {
            if (dim <= 0 || dim > std::numeric_limits<int64_t>::max() / bytes) return false;
            bytes *= dim;
        }
        return true;
    };
    for (size_t i = 0; i < terms.size(); ++i) {
        if (!unique_labels(terms[i]) || terms[i].size() != shapes[i].size() || !fits(shapes[i])) return {};
    }
    if (!unique_labels(output)) return {};

    std::string batch, contracted;
    std::array<std::string, 2> free;
    std::vector<int64_t> result;
    for (char label : output) {
        const auto left = terms[0].find(label), right = terms[1].find(label);
        if (left == std::string::npos && right == std::string::npos) return {};
        if (left != std::string::npos && right != std::string::npos) {
            const auto a = shapes[0][left], b = shapes[1][right];
            if (a != b && a != 1 && b != 1) return {};
            batch += label;
            result.push_back(std::max(a, b));
        } else {
            const size_t side = left == std::string::npos ? 1 : 0;
            free[side] += label;
            result.push_back(shapes[side][side == 0 ? left : right]);
        }
    }
    if (free[0].empty() || free[1].empty() || !fits(result)) return {};
    for (char label : terms[0]) {
        if (output.find(label) != std::string::npos) continue;
        const auto right = terms[1].find(label);
        if (right == std::string::npos || shapes[0][terms[0].find(label)] != shapes[1][right]) return {};
        contracted += label;
    }
    if (terms[1].size() != batch.size() + free[1].size() + contracted.size()) return {};

    const auto permutation = [](const std::string & from, const std::string & to) {
        std::vector<int64_t> axes;
        if (from != to) {
            for (char label : to) axes.push_back(static_cast<int64_t>(from.find(label)));
        }
        return axes;
    };
    EinsumContraction plan;
    // Swapping the operands makes the first free output label a row axis. In
    // particular a text-by-position score map can leave the image channels in place.
    const size_t first = output.find(free[0][0]) < output.find(free[1][0]) ? 0 : 1;
    for (size_t index = 0; index < 2; ++index) {
        auto & operand = plan.operands[index];
        const size_t side = index == 0 ? first : 1 - first;
        operand.input = side;
        auto rows = index == 0 ? free[side] : contracted;
        auto cols = index == 0 ? contracted : free[side];
        const auto & labels = terms[side];
        // Preserve a trailing contiguous group using the MatMul transpose flag.
        operand.transpose = !rows.empty() && !cols.empty() &&
                            labels.compare(labels.size() - rows.size(), rows.size(), rows) == 0;
        if (operand.transpose) std::swap(rows, cols);
        operand.permutation = permutation(labels, batch + rows + cols);
        const auto extent = [&](char label) { return shapes[side][labels.find(label)]; };
        for (char label : batch) operand.matrix_shape.push_back(extent(label));
        for (const auto * group : {&rows, &cols}) {
            int64_t product = 1;
            for (char label : *group) product *= extent(label);
            operand.matrix_shape.push_back(product);
        }
    }
    const auto matrix_order = batch + free[first] + free[1 - first];
    for (char label : matrix_order) plan.expanded_shape.push_back(result[output.find(label)]);
    plan.output_permutation = permutation(matrix_order, output);
    plan.output_shape = std::move(result);
    return plan;
}

}  // namespace common
