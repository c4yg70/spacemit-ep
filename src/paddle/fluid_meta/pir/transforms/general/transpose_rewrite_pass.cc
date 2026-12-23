// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/transpose_rewrite_pass.h"

#include <algorithm>
#include <array>
#include <limits>

#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using ::paddle::dialect::DenseTensorType;
using ::paddle::dialect::PermuteSingleAxisOp;
using ::paddle::dialect::ReshapeOp;

// --- transpose -> permute_single_axis decomposition helpers ------------------

std::vector<int64_t> ReadPermAttr(const ::pir::Operation * op) {
    PADDLE_ENFORCE_EQ(op->HasAttribute("perm"), true,
                      ::common::errors::InvalidArgument("transpose op has no perm attribute"));
    const auto array = op->attribute("perm").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("transpose perm must be an array attribute"));
    std::vector<int64_t> perm;
    perm.reserve(array.size());
    for (std::size_t i = 0; i < array.size(); ++i) {
        if (const auto v = array.at(i).dyn_cast<::pir::Int32Attribute>()) {
            perm.push_back(v.data());
        } else if (const auto v = array.at(i).dyn_cast<::pir::Int64Attribute>()) {
            perm.push_back(v.data());
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("transpose perm element is not an integer"));
        }
    }
    return perm;
}

// Whether `perm` moves exactly one axis (the common NCHW<->NHWC / axis-slide
// cases); on success `from` is the input axis index and `to` the output position.
bool IsSingleAxisMove(const std::vector<int64_t> & perm, int64_t & from, int64_t & to) {
    auto check_moved_outwards = [&perm](int64_t cur, int64_t moved_from) {
        int64_t expected = cur - 1;
        for (int64_t end = static_cast<int64_t>(perm.size()); cur < end; ++cur) {
            if (perm[cur] != expected) {
                return false;
            }
            if (cur == moved_from) {
                ++expected;
            }
            ++expected;
        }
        return true;
    };
    auto check_moved_inwards = [&perm](int64_t cur, int64_t & moved_to) {
        int64_t started_at = cur;
        int64_t expected   = cur + 1;
        moved_to           = std::numeric_limits<int64_t>::max();
        for (int64_t end = static_cast<int64_t>(perm.size()); cur < end; ++cur) {
            if (perm[cur] != expected) {
                if (started_at != perm[cur]) {
                    return false;
                }
                moved_to = cur;
            } else {
                ++expected;
            }
        }
        return moved_to != std::numeric_limits<int64_t>::max();
    };

    for (int64_t i = 0, end = static_cast<int64_t>(perm.size()); i < end; ++i) {
        if (perm[i] != i) {
            if (check_moved_outwards(i + 1, perm[i])) {
                from = perm[i];
                to   = i;
                return true;
            }
            if (check_moved_inwards(i, to)) {
                from = i;
                return true;
            }
            break;
        }
    }
    return false;
}

// Decompose an arbitrary perm into a sequence of single-axis moves. Each entry
// in `from_to_pairs` is {from, to} (input axis -> output position) applied to
// the evolving intermediate shape, exactly matching the chain of
// pd_op.permute_single_axis ops the transpose rewrites to.
void DecomposePermutation(const std::vector<int64_t> &          perm,
                          std::vector<std::array<int64_t, 2>> & from_to_pairs) {
    int64_t from = 0, to = 0;
    if (IsSingleAxisMove(perm, from, to)) {
        from_to_pairs.push_back({ from, to });
        return;
    }

    std::vector<int64_t> new_perm(perm.size());
    size_t               offset = 0;
    for (int64_t i = 0; i < static_cast<int64_t>(perm.size()); ++i) {
        if (perm[i] != i && offset == 0) {
            offset += 1;
            new_perm[perm.size() - offset] = i;
        } else {
            new_perm[i - offset] = i;
        }
    }

    std::vector<int64_t> next_perm;
    next_perm.reserve(perm.size());
    for (auto perm_item : perm) {
        for (int64_t i = 0; i < static_cast<int64_t>(perm.size()); ++i) {
            if (perm_item == new_perm[i]) {
                next_perm.push_back(i);
            }
        }
    }

    PADDLE_ENFORCE_EQ(IsSingleAxisMove(new_perm, from, to), true,
                      ::common::errors::InvalidArgument("transpose perm decomposition failed"));
    from_to_pairs.push_back({ from, to });
    DecomposePermutation(next_perm, from_to_pairs);
}

// A single-axis move {from, to} relocates axis `from` to output position `to`.
// The move is byte-identical (a pure reshape) when either the moved axis is
// size-1 or every axis it slides across is size-1: in both cases the row-major
// byte stream is unchanged and only the shape metadata moves. Such a move is
// rewritten to pd_op.reshape (a zero-copy view) instead of permute_single_axis.
// Unresolved or zero-sized shapes keep the axis move so rebinding cannot freeze
// dimensions into the reshape target.
bool IsCopyOnlyMove(const std::vector<int64_t> & shape, int64_t from, int64_t to) {
    if (std::any_of(shape.begin(), shape.end(), [](int64_t dim) { return dim <= 0; })) {
        return false;
    }
    if (shape[static_cast<std::size_t>(from)] == 1) {
        return true;
    }
    for (int64_t axis = std::min(from, to); axis <= std::max(from, to); ++axis) {
        if (axis != from && shape[static_cast<std::size_t>(axis)] != 1) {
            return false;
        }
    }
    return true;
}

// The output shape of a single-axis move: axis `from` relocates to position
// `to`, every other axis keeps its relative order.
std::vector<int64_t> MoveAxisShape(const std::vector<int64_t> & shape, int64_t from, int64_t to) {
    std::vector<int64_t> out;
    out.reserve(shape.size());
    const int64_t rank = static_cast<int64_t>(shape.size());
    for (int64_t i = 0; i < rank; ++i) {
        if (from < to) {
            if (i == from) {
                continue;
            }
            out.push_back(shape[static_cast<std::size_t>(i)]);
            if (i == to) {
                out.push_back(shape[static_cast<std::size_t>(from)]);
            }
        } else {
            if (i == to) {
                out.push_back(shape[static_cast<std::size_t>(from)]);
            }
            if (i == from) {
                continue;
            }
            out.push_back(shape[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

}  // namespace

bool IsSingleOuterAxisMove(const std::vector<int64_t> & perm) {
    int64_t from, to;
    return !perm.empty() && perm.back() == static_cast<int64_t>(perm.size()) - 1 &&
           IsSingleAxisMove(perm, from, to);
}

void RewriteTranspose(::pir::Builder & builder, ::pir::Operation * transpose, std::vector<::pir::Value> * outputs) {
    PADDLE_ENFORCE_EQ(transpose->num_operands() == 1 && transpose->num_results() == 1, true,
                      ::common::errors::InvalidArgument("transpose requires one input and one output"));
    PADDLE_ENFORCE_EQ(static_cast<bool>(transpose->operand_source(0)), true,
                      ::common::errors::InvalidArgument("transpose input must be present"));
    const std::vector<int64_t> perm = ReadPermAttr(transpose);

    const auto input_type = transpose->operand_source(0).type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("transpose input must be a dense tensor"));
    PADDLE_ENFORCE_EQ(perm.size(), static_cast<size_t>(input_type.dims().size()),
                      ::common::errors::InvalidArgument("transpose permutation rank mismatch"));
    std::vector<bool> seen(perm.size(), false);
    for (auto axis : perm) {
        PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(perm.size()), true,
                          ::common::errors::InvalidArgument("transpose permutation axis is out of range"));
        PADDLE_ENFORCE_EQ(seen[axis], false,
                          ::common::errors::InvalidArgument("transpose permutation repeats an axis"));
        seen[axis] = true;
    }

    // An identity perm moves nothing — drop the transpose entirely and
    // re-point its result at the input (the importer should already have
    // removed these, but guard against the degenerate case).
    bool identity = true;
    for (std::size_t i = 0; i < perm.size(); ++i) {
        if (perm[i] != static_cast<int64_t>(i)) {
            identity = false;
            break;
        }
    }
    if (identity) {
        ::pir::ReplaceValueAndOutputs(transpose->result(0), transpose->operand_source(0), outputs);
        transpose->Erase();
        return;
    }

    std::vector<std::array<int64_t, 2>> from_to_pairs;
    DecomposePermutation(perm, from_to_pairs);

    builder.set_insertion_point(transpose);
    ::pir::Value           current   = transpose->operand_source(0);
    std::vector<int64_t>   cur_shape = ::common::vectorize<int64_t>(input_type.dims());
    for (const auto & pair : from_to_pairs) {
        const int64_t              from      = pair[0];
        const int64_t              to        = pair[1];
        const std::vector<int64_t> next_shape = MoveAxisShape(cur_shape, from, to);
        if (IsCopyOnlyMove(cur_shape, from, to)) {
            // A size-1 axis slide reorders nothing: rewrite to a zero-copy
            // reshape instead of materializing a permute. reshape lowers to
            // an empty view body (LowerFlatten), so the byte stream is
            // reinterpreted in place — no data movement, no memcpy2d.
            current = builder.Build<ReshapeOp>(current, next_shape).result(0);
        } else {
            current = builder.Build<PermuteSingleAxisOp>(current, from, to).result(0);
        }
        ::pir::CopySourceProvenance(transpose->result(0), current);
        cur_shape = next_shape;
    }
    ::pir::ReplaceValueAndOutputs(transpose->result(0), current, outputs);
    transpose->Erase();
}

TransposeRewritePass::TransposeRewritePass() : Pass("transpose_rewrite_pass", 1) {}

void TransposeRewritePass::Run(Operation * op) {
    auto & block = op->dyn_cast<ModuleOp>().block();
    auto * outputs = ::pir::GraphOutputs(*this);
    Builder builder(op->ir_context());
    for (auto it = block.begin(); it != block.end();) {
        auto * candidate = &*it++;
        if (candidate->name() == "pd_op.transpose") {
            RewriteTranspose(builder, candidate, outputs);
        }
    }
}

std::unique_ptr<Pass> CreateTransposeRewritePass() {
    return std::make_unique<TransposeRewritePass>();
}

}  // namespace pir

REGISTER_IR_PASS(transpose_rewrite_pass, pir::TransposeRewritePass);
