// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

#include "paddle/common/slice_geometry.h"

namespace common::shape_expr {

// This limits the cost of evaluating intermediates, independently of the
// maximum rank accepted by the consumer of a final shape.
inline constexpr size_t kMaxElements = 64;

inline bool FitsInt32(int64_t value) {
    return value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max();
}

inline std::optional<int64_t> Binary(std::string_view op, int64_t a, int64_t b, bool int32) {
    int64_t result;
    bool overflow;
    if (op == "Add" || op == "pd_op.add") overflow = __builtin_add_overflow(a, b, &result);
    else if (op == "Sub" || op == "pd_op.subtract") overflow = __builtin_sub_overflow(a, b, &result);
    else if (op == "Mul" || op == "pd_op.multiply") overflow = __builtin_mul_overflow(a, b, &result);
    else if (op == "Div" || op == "pd_op.divide") {
        if (!b || (a == std::numeric_limits<int64_t>::min() && b == -1)) return std::nullopt;
        result = a / b;
        overflow = false;
    } else return std::nullopt;
    if (overflow || (int32 && !FitsInt32(result))) return std::nullopt;
    return result;
}

// Scalars contribute one element. In particular [0] broadcast with [1]
// produces [0], so neither vector is indexed in that case.
template <typename Term, typename Integer>
std::optional<std::vector<int64_t>> BroadcastBinary(std::string_view op, const std::vector<Term> & lhs,
                                                    const std::vector<Term> & rhs, bool int32, Integer integer) {
    if (lhs.size() > kMaxElements || rhs.size() > kMaxElements ||
        (lhs.size() != rhs.size() && lhs.size() != 1 && rhs.size() != 1)) return std::nullopt;
    const size_t n = lhs.size() == 1 ? rhs.size() : lhs.size();
    std::vector<int64_t> result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto a = integer(lhs[lhs.size() == 1 ? 0 : i]);
        auto b = integer(rhs[rhs.size() == 1 ? 0 : i]);
        if (!a || !b) return std::nullopt;
        const auto value = Binary(op, *a, *b, int32);
        if (!value) return std::nullopt;
        result.push_back(*value);
    }
    return result;
}

inline std::optional<size_t> Index(int64_t index, size_t length) {
    if (length > kMaxElements) return std::nullopt;
    if (index < 0) index += static_cast<int64_t>(length);
    if (index < 0 || static_cast<size_t>(index) >= length) return std::nullopt;
    return static_cast<size_t>(index);
}

template <typename Term>
bool AppendSlice(const std::vector<Term> & input, int64_t start, int64_t end, int64_t step, std::vector<Term> & out) {
    if (input.size() > kMaxElements || step == 0) return false;
    const auto range = NormalizeSliceRange(static_cast<int64_t>(input.size()), start, end, step);
    if (out.size() + static_cast<size_t>(range.size) > kMaxElements) return false;
    for (int64_t i = 0; i < range.size; ++i) out.push_back(input[static_cast<size_t>(range.start + i * step)]);
    return true;
}

// A symbolic target can pass through Reshape unchanged only if zero is
// literal or the zero branch would copy the very same extent.
inline bool PreservesDimension(bool allow_zero, bool same_axis) {
    return allow_zero || same_axis;
}

enum class Resolution { kInvalid, kRuntime, kStatic };

// A literal zero in the *target* remains zero. Replacing a symbolic extent
// with the zero marker requires proof from the caller's graph, never "-1 == -1".
template <typename Term, typename Integer, typename SameAxis>
Resolution ReshapeTarget(const std::vector<Term> & terms, size_t input_rank, bool allow_zero, Integer integer,
                         SameAxis same_axis, std::vector<int64_t> & shape) {
    bool dynamic = false, inferred = false, literal_zero = false;
    shape.clear();
    for (size_t i = 0; i < terms.size(); ++i) {
        if (auto value = integer(terms[i])) {
            if (*value < -1 || (*value == -1 && inferred)) return Resolution::kInvalid;
            if (*value == 0 && !allow_zero && i >= input_rank) return Resolution::kInvalid;
            literal_zero |= *value == 0 && allow_zero;
            inferred |= *value == -1;
            shape.push_back(*value);
        } else if (!allow_zero && i < input_rank && same_axis(terms[i], i)) {
            shape.push_back(0);
        } else {
            dynamic = true;
        }
    }
    if (literal_zero && inferred) return Resolution::kInvalid;
    return dynamic ? Resolution::kRuntime : Resolution::kStatic;
}

}  // namespace common::shape_expr
