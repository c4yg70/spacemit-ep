// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/layernorm_fusion_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

namespace {

constexpr double kExponentTwo  = 2.0;
constexpr double kTolerance    = 1.0e-6;

// Read an op's scalar float initializer. Rank-0 and one-element tensors both
// count: the exporters materialize these constants either way.
std::optional<double> ScalarConstant(::pir::Value value, const QuantizationContext * constants) {
    if (constants == nullptr || !value || !constants->IsInitializer(value)) {
        return std::nullopt;
    }
    const auto data = constants->Read(value);
    if (data.size() != 1) {
        return std::nullopt;
    }
    return data[0];
}

bool IsScalarConstant(::pir::Value value, double expected, const QuantizationContext * constants) {
    const auto data = ScalarConstant(value, constants);
    return data && std::abs(*data - expected) <= kTolerance * std::max(1.0, std::abs(expected));
}

// Keep the original single-axis forms and recognize actual contiguous suffix
// reductions. Other axis sets do not describe this canonical LayerNorm.
std::optional<std::vector<int64_t>> ReductionAxes(::pir::Operation * op,
                                                  const std::vector<int64_t> & input_dims) {
    if (input_dims.empty()) return std::nullopt;
    const auto axes_attr = op->attribute("axes");
    const auto axis_attr = op->attribute("axis");
    const auto legacy_axes = ReadIntegerArrayAttr(axes_attr);
    auto axes = ReadIntegerArrayAttr(axis_attr);
    if ((axes_attr && !legacy_axes) || (axis_attr && !axes)) return std::nullopt;
    if (legacy_axes && !legacy_axes->empty()) {
        if (axes && *axes != *legacy_axes) return std::nullopt;
        axes = legacy_axes;
    }
    if (!axes || axes->empty()) return std::nullopt;
    if (const auto keepdims = op->attribute("keepdims")) {
        const auto value = ReadIntegerAttr(keepdims);
        if (!value || *value == 0) return std::nullopt;
    }
    if (const auto keepdim = op->attribute("keepdim")) {
        const auto flag = keepdim.dyn_cast<::pir::BoolAttribute>();
        if (flag ? !flag.data() : ReadIntegerAttr(keepdim) != 1) return std::nullopt;
    }
    const auto rank = static_cast<int64_t>(input_dims.size());
    for (auto & axis : *axes) {
        if (axis < -rank || axis >= rank) return std::nullopt;
        if (axis < 0) axis += rank;
    }
    std::sort(axes->begin(), axes->end());
    if (std::adjacent_find(axes->begin(), axes->end()) != axes->end()) return std::nullopt;
    if (axes->size() > 1) {
        if (axes->back() != rank - 1 || axes->size() != static_cast<size_t>(rank - axes->front())) return std::nullopt;
        for (size_t i = 1; i < axes->size(); ++i) if ((*axes)[i] != (*axes)[i-1] + 1) return std::nullopt;
    }
    return axes;
}

bool IsGraphOutput(const std::vector<::pir::Value> * outputs, ::pir::Value value) {
    if (outputs == nullptr) {
        return false;
    }
    for (const auto & output : *outputs) {
        if (output == value) {
            return true;
        }
    }
    return false;
}

// The single consumer of `value`, or nullptr when it is not exactly one op.
::pir::Operation * SoleConsumer(::pir::Value value) {
    if (!value || !value.HasOneUse()) {
        return nullptr;
    }
    for (auto it = value.use_begin(); it != value.use_end(); ++it) {
        return it->owner();
    }
    return nullptr;
}

// gamma / beta are the normalized axis's per-channel parameters. Their shape
// must broadcast against the operand with the normalized axis as the only
// non-singleton dimension, so a parameter written rank-1 over the trailing
// axis ([C]) and one written in the operand's own rank ([1,C,1], the
// channels-first form) are both accepted. Any other alignment would broadcast
// over a different axis and silently reinterpret the kernel's per-channel
// reads.
bool NormalizesAxis(::pir::Value parameter, const std::vector<int64_t> & operand_dims, int64_t axis) {
    const auto dims = ValueDims(parameter);
    if (dims.empty() || dims.size() > operand_dims.size()) {
        return false;
    }
    const auto offset = static_cast<int64_t>(operand_dims.size() - dims.size());
    if (axis < offset) {
        return false;
    }
    for (size_t i = 0; i < dims.size(); ++i) {
        const auto operand_axis = static_cast<int64_t>(i) + offset;
        if (operand_axis == axis ? dims[i] != operand_dims[axis] : dims[i] != 1) {
            return false;
        }
    }
    return true;
}

// `transpose(input, perm)` carrying `result_type`, inserted immediately before
// `anchor`.
::pir::Operation * CreateTransposeBefore(::pir::Operation *          anchor,
                                         ::pir::Block &              block,
                                         ::pir::Value                input,
                                         const std::vector<int64_t> & perm,
                                         ::pir::Type                 result_type) {
    auto * ctx = anchor->ir_context();
    std::vector<::pir::Attribute> elements;
    elements.reserve(perm.size());
    for (int64_t axis : perm) {
        elements.push_back(::pir::Int64Attribute::get(ctx, axis));
    }
    ::pir::AttributeMap attrs;
    attrs["perm"] = ::pir::ArrayAttribute::get(ctx, elements);
    return CreateOpBefore(anchor, block, "pd_op.transpose", { input }, attrs, result_type);
}

//   mean1 = ReduceMean(x, axes=[-1], keepdims=1)
//   d     = Sub(x, mean1)
//   p     = Pow(d, 2)
//   mean2 = ReduceMean(p, axes=[-1], keepdims=1)
//   v     = Add(mean2, eps)
//   s     = Sqrt(v)
//   n     = Div(d, s)
//   y     = Mul(n, gamma)
//   out   = Add(y, beta)          -> LayerNormalization(x, gamma, beta, eps)
//
// This is the export form of ONNX LayerNormalization with axis=-1. The whole
// chain is a single normalization whose only externally visible operands are x,
// gamma and beta, so collapsing it removes eight intermediate tensors and their
// kernel launches. Every intermediate must be private to the chain: a shared
// value would leave a live producer behind after the erase.
bool TryFuseLayerNorm(::pir::Operation *          candidate,
                      ::pir::Block &              block,
                      std::vector<::pir::Value> * outputs,
                      const QuantizationContext * constants) {
    if (constants == nullptr || !IsNamed(candidate, "pd_op.mean")) {
        return false;
    }
    const auto & input_dims = ValueDims(candidate->operand_source(0));
    const auto   norm_axes  = ReductionAxes(candidate, input_dims);
    if (!norm_axes) {
        return false;
    }
    const ::pir::Value x = candidate->operand_source(0);

    auto * sub = SoleConsumer(candidate->result(0));
    if (!IsNamed(sub, "pd_op.subtract") || sub->operand_source(0) != x) {
        return false;
    }
    const ::pir::Value centred = sub->result(0);
    if (IsGraphOutput(outputs, centred)) {
        return false;
    }
    // An export may read the centred value through a permuting view: a ViT
    // export keeps its first block's tensors position-major, so the centring
    // stays in the operand's own layout while the square and the division work
    // on a transposed one. A permutation that leaves the normalized axis in
    // place maps channels to channels, so it commutes with the per-channel
    // normalization and the fused op reproduces the original by transposing its
    // own result back. Any other permutation would regroup the channels.
    ::pir::Value            pivot     = centred;
    ::pir::Operation *      view      = nullptr;
    std::vector<int64_t>    view_perm;
    if (centred.use_count() != 2) {
        auto * candidate_view = SoleConsumer(centred);
        auto perm = IsNamed(candidate_view, "pd_op.transpose") ?
            ReadIntegerArrayAttr(candidate_view->attribute("perm")) : std::nullopt;
        if (perm && perm->size() == input_dims.size() &&
            std::all_of(norm_axes->begin(), norm_axes->end(), [&](int64_t axis) { return (*perm)[axis] == axis; })) {
            view      = candidate_view;
            view_perm = std::move(*perm);
            pivot     = view->result(0);
        }
    }
    if (pivot.use_count() != 2 || IsGraphOutput(outputs, pivot)) {
        return false;
    }
    // The centered value feeds the base of the square and the numerator of
    // the final division. Pow is ordered: Pow(2, pivot) is not a square.
    ::pir::Operation * pow  = nullptr;
    ::pir::Operation * div  = nullptr;
    for (auto it = pivot.use_begin(); it != pivot.use_end(); ++it) {
        auto * user = it->owner();
        if (IsNamed(user, "pd_op.pow") && user->operand_source(0) == pivot &&
            IsScalarConstant(user->operand_source(1), kExponentTwo, constants)) {
            pow = user;
        } else if (IsNamed(user, "pd_op.divide") && user->operand_source(0) == pivot) {
            div = user;
        }
    }
    if (pow == nullptr || div == nullptr) {
        return false;
    }

    auto * mean2 = SoleConsumer(pow->result(0));
    if (!IsNamed(mean2, "pd_op.mean") ||
        ReductionAxes(mean2, ValueDims(pow->result(0))) != norm_axes) {
        return false;
    }
    auto * add_eps = SoleConsumer(mean2->result(0));
    if (!IsNamed(add_eps, "pd_op.add")) {
        return false;
    }
    const std::optional<double> epsilon =
        ScalarConstant(add_eps->operand_source(0), constants).has_value() ?
            ScalarConstant(add_eps->operand_source(0), constants) :
            ScalarConstant(add_eps->operand_source(1), constants);
    if (!epsilon) {
        return false;
    }
    auto * root = SoleConsumer(add_eps->result(0));
    if (!IsNamed(root, "pd_op.sqrt")) {
        return false;
    }
    if (div->operand_source(1) != root->result(0)) {
        return false;
    }
    auto * scale = SoleConsumer(div->result(0));
    if (!IsNamed(scale, "pd_op.multiply")) {
        return false;
    }
    const ::pir::Value gamma = scale->operand_source(0) == div->result(0) ? scale->operand_source(1) :
                                                                           scale->operand_source(0);
    auto * shift = SoleConsumer(scale->result(0));
    if (!IsNamed(shift, "pd_op.add")) {
        return false;
    }
    const ::pir::Value beta = shift->operand_source(0) == scale->result(0) ? shift->operand_source(1) :
                                                                             shift->operand_source(0);
    for (const auto & parameter : { gamma, beta }) {
        if (norm_axes->size() == 1 ? !NormalizesAxis(parameter, input_dims, norm_axes->front()) :
            !paddle::dialect::LayerNormAffineMatches(input_dims, norm_axes->front(), ValueDims(parameter), false)) {
            return false;
        }
    }
    // Only internal values must be private. The terminal result is replaced
    // together with its graph-output handles below.
    for (auto * op : { candidate, sub, pow, mean2, add_eps, root, div, scale }) {
        for (uint32_t i = 0; i < op->num_results(); ++i) {
            if (IsGraphOutput(outputs, op->result(i))) {
                return false;
            }
        }
    }
    const int64_t rank = input_dims.size();
    const int64_t axis = norm_axes->front();
    const bool move_axis = norm_axes->size() == 1 && axis != rank - 1;
    auto * ctx = candidate->ir_context();
    ::pir::Value norm_input = x, norm_gamma = gamma, norm_beta = beta;
    auto norm_type = sub->result(0).type();
    std::vector<int64_t> inverse;
    if (move_axis) {
        std::vector<int64_t> perm, transposed_dims;
        for (int64_t i = 0; i < rank; ++i) if (i != axis) perm.push_back(i);
        perm.push_back(axis);
        inverse.resize(rank);
        for (int64_t i = 0; i < rank; ++i) { inverse[perm[i]] = i; transposed_dims.push_back(input_dims[perm[i]]); }
        const auto tensor = x.type().cast<::pir::DenseTensorType>();
        norm_type = ::pir::DenseTensorType::get(ctx, tensor.dtype(), ::common::make_ddim(transposed_dims));
        norm_input = CreateTransposeBefore(shift, block, x, perm, norm_type)->result(0);
        const auto vector_type = ::pir::DenseTensorType::get(ctx, tensor.dtype(), ::common::make_ddim({input_dims[axis]}));
        const ::pir::AttributeMap reshape{
            {"shape", ::pir::ArrayAttribute::get(ctx, {::pir::Int64Attribute::get(ctx, input_dims[axis])})}};
        norm_gamma = CreateOpBefore(shift, block, "pd_op.reshape", {gamma}, reshape, vector_type)->result(0);
        norm_beta = CreateOpBefore(shift, block, "pd_op.reshape", {beta}, reshape, vector_type)->result(0);
    }
    ::pir::AttributeMap attrs;
    attrs["axis"] = ::pir::Int64Attribute::get(ctx, move_axis ? -1 : axis);
    attrs["epsilon"] = ::pir::FloatAttribute::get(ctx, static_cast<float>(*epsilon));
    // Insert at the terminal Add, after every retained runtime parameter.
    auto * fused = CreateOpBefore(shift, block, "pd_op.layer_norm", {norm_input, norm_gamma, norm_beta}, attrs, norm_type);
    ::pir::Value replacement = fused->result(0);
    if (move_axis)
        replacement = CreateTransposeBefore(shift, block, replacement, inverse, sub->result(0).type())->result(0);
    if (view != nullptr) {
        auto * transposed = CreateTransposeBefore(shift, block, replacement, view_perm, pivot.type());
        if (transposed == nullptr) {
            fused->Erase();
            return false;
        }
        replacement = transposed->result(0);
    }
    ReplaceValueAndOutputs(shift->result(0), replacement, outputs);
    // Reverse topological order: each op is unreferenced by the time it is
    // visited, because its only consumer has already been erased.
    std::vector<::pir::Operation *> dead{ shift, scale, div, root, add_eps, mean2, pow, view, sub, candidate };
    for (auto * op : dead) {
        if (op != nullptr && op->use_empty() && op->GetParent() != nullptr) {
            op->Erase();
        }
    }
    return true;
}


}  // namespace

LayerNormFusionPass::LayerNormFusionPass() : ::pir::Pass("layernorm_fusion_pass", 2) {}

void LayerNormFusionPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;
    auto *         constants = Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) :
                                                               nullptr;

    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseLayerNorm(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateLayerNormFusionPass() {
    return std::make_unique<LayerNormFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(layernorm_fusion_pass, pir::LayerNormFusionPass);
