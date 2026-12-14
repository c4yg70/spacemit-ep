// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_transpose_elimination_pass.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using Dims = std::vector<int64_t>;

// The NHWC -> NCHW restore the EP's layout transform puts in front of every
// detector branch that flattens its spatial axes.
constexpr int64_t kChannelToFirst[] = { 0, 3, 1, 2 };

bool StaticallyShaped(const Dims & dims) {
    return !dims.empty() && std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim > 0; });
}

std::optional<std::string> String(const ::pir::Operation * op, const char * key) {
    auto attr = op->attribute(key);
    if (!attr) return std::nullopt;
    auto value = attr.dyn_cast<::pir::StrAttribute>();
    if (!value) return std::nullopt;
    return value.AsString();
}

std::optional<int64_t> Axis(const ::pir::Operation * op) {
    auto attr = op->attribute("axis");
    if (!attr) return std::nullopt;
    if (auto value = attr.dyn_cast<::pir::Int64Attribute>()) return value.data();
    if (auto value = attr.dyn_cast<::pir::Int32Attribute>()) return value.data();
    return std::nullopt;
}

// `op` is a single-result producer of exactly `value`.
bool Produces(::pir::Operation * op, const char * name, ::pir::Value value) {
    return IsNamed(op, name) && op->num_results() == 1 && op->result(0) == value;
}

bool IsGraphOutput(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs != nullptr && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

// The value is consumed by `consumer` and by nothing else. A chain node with a
// second reader would keep the transpose alive, and the rewrite would silently
// change what that reader sees.
bool SoleConsumer(::pir::Value value, ::pir::Operation * consumer, const std::vector<::pir::Value> * outputs) {
    if (!value || consumer == nullptr || IsGraphOutput(value, outputs)) return false;
    for (auto use = value.use_begin(); use != value.use_end(); ++use) {
        if (use->owner() != consumer) return false;
    }
    return true;
}

// One detector branch in front of the decoder's raw, from the join down to the
// rank-four tensor the branch reads. The quantized model puts a per-tensor
// quantize/dequantize round trip on both sides of the flattening reshape, so the
// chain is `... -> transpose -> [inner] -> reshape -> [outer] -> concat`: the
// conversions are elementwise and position independent, they stay where they
// are, and only the operand at the far end of the chain is retargeted.
struct Branch {
    ::pir::Operation *              transpose{ nullptr };
    ::pir::Operation *              reshape{ nullptr };
    std::vector<::pir::Operation *> inner;   // conversions between the transpose and the reshape, join-first
    std::vector<::pir::Operation *> outer;   // conversions between the reshape and the join, reshape-first
    ::pir::Value                    source;  // the rank-four NHWC tensor the branch reads
    Dims                            shape;   // the branch's shape after the rewrite, [N, F_i, C]
};

// Walks a run of per-tensor quantize/dequantize conversions, each consumed only
// by the next link of the chain. A per-axis or per-block encoding would have to
// move its axis with the layout, so it is not skipped.
std::optional<::pir::Value> PeelConversions(::pir::Value value, ::pir::Operation * consumer,
                                            const std::vector<::pir::Value> * outputs,
                                            std::vector<::pir::Operation *> * peeled) {
    while (IsNamed(value.defining_op(), "pd_op.quantize_linear") ||
           IsNamed(value.defining_op(), "pd_op.dequantize_linear")) {
        auto * op = value.defining_op();
        if (op->num_results() != 1 || op->result(0) != value || op->num_operands() < 1 || !op->operand_source(0) ||
            !SoleConsumer(value, peeled->empty() ? consumer : peeled->back(), outputs) ||
            paddle::dialect::QuantizationType(op) != "pertensor") {
            return std::nullopt;
        }
        peeled->push_back(op);
        value = op->operand_source(0);
    }
    return value;
}

bool MatchBranch(::pir::Value value, ::pir::Operation * consumer, const std::vector<::pir::Value> * outputs,
                 Branch * branch) {
    auto reshaped = PeelConversions(value, consumer, outputs, &branch->outer);
    if (!reshaped) return false;
    auto * reshape = reshaped->defining_op();
    auto * outer_consumer = branch->outer.empty() ? consumer : branch->outer.back();
    if (!Produces(reshape, "pd_op.reshape", *reshaped) || reshape->num_operands() < 1 || !reshape->operand_source(0) ||
        !SoleConsumer(*reshaped, outer_consumer, outputs)) {
        return false;
    }
    auto inner = PeelConversions(reshape->operand_source(0), reshape, outputs, &branch->inner);
    if (!inner) return false;
    auto * transpose = inner->defining_op();
    if (!Produces(transpose, "pd_op.transpose", *inner) || transpose->num_operands() != 1 ||
        !transpose->operand_source(0) ||
        !SoleConsumer(*inner, branch->inner.empty() ? reshape : branch->inner.back(), outputs)) {
        return false;
    }
    const auto perm = ReadIntegerArrayAttr(transpose->attribute("perm"));
    if (!perm || perm->size() != 4 || !std::equal(perm->begin(), perm->end(), kChannelToFirst)) return false;

    // The rewrite is exact only when the transpose is a plain NHWC -> NCHW
    // restore and the reshape only merges the two spatial axes:
    // [N, H, W, C] --transpose--> [N, C, H, W] --reshape--> [N, C, H*W], which
    // reads the same bytes as [N, H, W, C] --reshape--> [N, H*W, C].
    const auto          source = transpose->operand_source(0);
    const Dims          source_dims = ValueDims(source);
    const Dims          reduced = ValueDims(*reshaped);
    const int64_t       limit = std::numeric_limits<int64_t>::max();
    if (source_dims.size() != 4 || reduced.size() != 3 || !StaticallyShaped(source_dims) || !StaticallyShaped(reduced)) {
        return false;
    }
    const int64_t n = source_dims[0], h = source_dims[1], w = source_dims[2], c = source_dims[3];
    if (h > limit / w) return false;
    if (ValueDims(transpose->result(0)) != Dims{ n, c, h, w }) return false;
    if (reduced != Dims{ n, c, h * w }) return false;

    branch->transpose = transpose;
    branch->reshape   = reshape;
    branch->source    = source;
    branch->shape     = Dims{ n, h * w, c };
    return true;
}

::pir::AttributeMap ShapeAttribute(::pir::IrContext * ctx, const Dims & shape) {
    std::vector<::pir::Attribute> elements;
    elements.reserve(shape.size());
    for (const int64_t dim : shape) elements.push_back(::pir::Int64Attribute::get(ctx, dim));
    ::pir::AttributeMap attrs;
    attrs["shape"] = ::pir::ArrayAttribute::get(ctx, elements);
    return attrs;
}

bool TryRewrite(::pir::Operation * root, ::pir::Block & block, std::vector<::pir::Value> * outputs) {
    if (!IsNamed(root, "pd_op.yolo_decode") || root->num_results() != 1 || root->num_operands() != 6) return false;
    // Only a channel-major raw has a restore transpose in front of it: an
    // already-position-major raw is what this pass would produce.
    const auto data_format = String(root, "data_format");
    if (data_format && *data_format != "NCW") return false;
    const auto out_format = String(root, "out_format");
    if (out_format && *out_format != "NCW") return false;

    const auto raw = root->operand_source(0);
    if (!raw) return false;
    // Branches: the decoder's raw is either one branch's output, or the concat
    // that joins any number of them along the position axis.
    ::pir::Operation * concat = nullptr;
    std::vector<::pir::Value> branches{ raw };
    if (IsNamed(raw.defining_op(), "pd_op.concat")) {
        concat = raw.defining_op();
        const auto dims = ValueDims(raw);
        const auto axis = Axis(concat);
        if (!Produces(concat, "pd_op.concat", raw) || !axis || dims.size() != 3 ||
            *axis != static_cast<int64_t>(dims.size()) - 1) {
            return false;
        }
        branches = concat->operands_source();
        if (branches.empty() || IsGraphOutput(raw, outputs)) return false;
    }

    ::pir::IrContext * ctx = root->ir_context();
    const auto         consumer = concat != nullptr ? concat : root;
    std::vector<Branch> matched(branches.size());
    Dims                joined;
    for (size_t i = 0; i < branches.size(); ++i) {
        if (!branches[i] || !MatchBranch(branches[i], consumer, outputs, &matched[i])) return false;
        if (i == 0) {
            joined = Dims{ matched[i].shape[0], matched[i].shape[1], matched[i].shape[2] };
        } else if (matched[i].shape[0] != joined[0] || matched[i].shape[2] != joined[2] ||
                   matched[i].shape[1] > std::numeric_limits<int64_t>::max() - joined[1]) {
            return false;
        } else {
            joined[1] += matched[i].shape[1];
        }
    }

    // The rewritten operator must satisfy its own contract, and its result must
    // not move: the decoder always writes the NCW output the model declares.
    ::pir::AttributeMap attrs = root->attributes();
    attrs["data_format"]      = ::pir::StrAttribute::get(ctx, "NWC");
    attrs["out_format"]       = ::pir::StrAttribute::get(ctx, "NCW");
    std::vector<::pir::Type> inputs;
    for (uint32_t i = 0; i < root->num_operands(); ++i) {
        inputs.push_back(root->operand_source(i).type());
    }
    inputs[0] = MakeTensorType(ctx, ValueDtype(raw), joined);
    Dims result;
    try {
        result = paddle::dialect::ValidateYoloDecode(inputs, attrs);
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (result != ValueDims(root->result(0))) return false;

    for (const auto & branch : matched) {
        // The conversions on either side of the reshape stay in place; the chain
        // is re-anchored at its far end, where the transpose used to be, and the
        // reshape is replaced by one that flattens the same bytes straight into
        // [N, F_i, C].
        ::pir::Value inner = branch.inner.empty() ? branch.source : branch.inner.front()->result(0);
        if (!branch.inner.empty()) {
            branch.inner.back()->operand(0).set_source(branch.source);
            for (auto * conversion : branch.inner) {
                conversion->result(0).set_type(
                    MakeTensorType(ctx, ValueDtype(conversion->result(0)), ValueDims(branch.source)));
            }
        }
        auto * reshape = CreateOpBefore(branch.reshape, block, "pd_op.reshape", { inner },
                                        ShapeAttribute(ctx, branch.shape),
                                        MakeTensorType(ctx, ValueDtype(branch.reshape->result(0)), branch.shape));
        if (reshape == nullptr) return false;
        ReplaceValueAndOutputs(branch.reshape->result(0), reshape->result(0), outputs);
        for (auto * conversion : branch.outer) {
            conversion->result(0).set_type(MakeTensorType(ctx, ValueDtype(conversion->result(0)), branch.shape));
        }
        branch.reshape->Erase();
        branch.transpose->Erase();
    }
    if (concat != nullptr) {
        concat->set_attribute("axis", ::pir::Int64Attribute::get(ctx, 1));
        concat->result(0).set_type(MakeTensorType(ctx, ValueDtype(concat->result(0)), joined));
    }
    root->set_attribute("data_format", ::pir::StrAttribute::get(ctx, "NWC"));
    root->set_attribute("out_format", ::pir::StrAttribute::get(ctx, "NCW"));
    return true;
}
}  // namespace

YoloDecodeTransposeEliminationPass::YoloDecodeTransposeEliminationPass() :
    ::pir::Pass("yolo_decode_transpose_elimination_pass", 2) {}

void YoloDecodeTransposeEliminationPass::Run(::pir::Operation * op) {
    auto &        block   = op->dyn_cast<::pir::ModuleOp>().block();
    auto *        outputs = ::pir::GraphOutputs(*this);
    std::vector<::pir::Operation *> candidates;
    for (auto & candidate : block) {
        candidates.push_back(&candidate);
    }
    for (auto * candidate : candidates) {
        if (candidate == nullptr || candidate->GetParent() == nullptr) {
            continue;
        }
        TryRewrite(candidate, block, outputs);
    }
}

std::unique_ptr<::pir::Pass> CreateYoloDecodeTransposeEliminationPass() {
    return std::make_unique<YoloDecodeTransposeEliminationPass>();
}
}  // namespace pir
REGISTER_IR_PASS(yolo_decode_transpose_elimination_pass, pir::YoloDecodeTransposeEliminationPass);
