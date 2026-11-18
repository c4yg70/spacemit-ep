// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "paddle/cinn/ir/ir.h"
#include <array>
#include <optional>

namespace cinn::hlir::spe {
// Runtime ABI coordinates are bytes, including offsets on mixed-dtype calls.
struct PointwiseAddress {
    ir::Expr tensor, offset_bytes, pitch_bytes;
};

struct PointwiseRectangle {
    ir::Expr rows, cols;
};

// Single runtime argument mapping for both binary 2D ABI families. Kernel
// selection remains in KernelAbi; encodings remain opaque and unchanged.
struct Binary2DCall {
    std::string                       kernel;
    std::array<PointwiseAddress, 3>   addresses;  // lhs, rhs, output
    std::array<PointwiseRectangle, 2> inputs;
    std::vector<ir::Expr>             parameters;
    std::map<std::string, ir::attr_t> attrs;

    ir::Expr                           Encode() const;
    static std::optional<Binary2DCall> Decode(const ir::Call & call);
};
}  // namespace cinn::hlir::spe
