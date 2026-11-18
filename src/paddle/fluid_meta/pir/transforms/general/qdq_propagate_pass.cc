// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"

#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using qdq::IsIdentityRoundTrip;
using qdq::IsPerTensorBoundary;
using qdq::WithDtype;

bool TryTransportDequantize(::pir::Operation *          view,
                            ::pir::Block &              block,
                            std::vector<::pir::Value> * outputs,
                            const QuantizationContext & constants, bool default_consumer) {
    const bool maximum = default_consumer && view->name() == "pd_op.max";
    const bool max_pool = paddle::dialect::IsLocalMaxPool(view->name()) || view->name() == "pd_op.poolnd_global_max";
    const bool concat = IsNamed(view, "pd_op.concat");
    const bool split = IsNamed(view, "pd_op.split");
    if (max_pool) {
        if (const auto activation = view->attribute("activation")) {
            const auto value = activation.dyn_cast<::pir::StrAttribute>();
            if (!value || (!value.AsString().empty() && value.AsString() != "None")) {
                return false;
            }
        }
    }
    if ((!max_pool && !maximum && !concat && !split && !paddle::dialect::IsQuantizationTransparentOp(view)) ||
        !view->num_results() || (!split && view->num_results() != 1) || !view->num_operands()) {
        return false;
    }
    for (size_t i = 0; i < view->num_results(); ++i) {
        if (!ValueDtype(view->result(i)).isa<::pir::Float32Type>()) return false;
    }
    auto * dq = view->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
        !ValueDtype(dq->result(0)).isa<::pir::Float32Type>()) {
        return false;
    }
    // Concat is a byte-copy operation only when every input code has the same
    // interpretation. Legalization leaves differing encodings in explicit QDQ.
    if (concat) {
        for (size_t i = 1; i < view->num_operands(); ++i) {
            auto * input_dq = view->operand_source(i).defining_op();
            if (!IsNamed(input_dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(input_dq, constants) ||
                !ValueDtype(input_dq->result(0)).isa<::pir::Float32Type>() ||
                !EncodingMatches(dq, input_dq, dq->operand_source(0), &constants)) return false;
        }
    }

    std::vector<std::vector<::pir::Operation *>> identity_quantizes(view->num_results());
    const bool identity = IsIdentityRoundTrip(dq, constants);
    for (size_t i = 0; identity && i < view->num_results(); ++i) {
        for (auto use = view->result(i).use_begin(); use != view->result(i).use_end(); ++use) {
            auto * q = use->owner();
            if (IsNamed(q, "pd_op.quantize_linear") && !q->HasAttribute("quantize_dtype") && q->num_operands() == 3 &&
                q->operand_source(0) == view->result(i) && ValueDtype(q->result(0)).isa<::pir::Int8Type>() &&
                EncodingMatches(q, dq, dq->operand_source(0), &constants)) {
                identity_quantizes[i].push_back(q);
            }
        }
    }

    std::vector<::pir::Value> operands;
    for (size_t i = 0; i < view->num_operands(); ++i) {
        operands.push_back(view->operand_source(i));
    }
    // Shape/axes remain at their original operand positions, including
    // runtime shape tensors. Only the data tensor changes storage domain.
    operands[0]             = dq->operand_source(0);
    if (concat) {
        for (size_t i = 1; i < operands.size(); ++i) operands[i] = operands[i].defining_op()->operand_source(0);
    }
    auto       attrs        = view->attributes();
    if (max_pool) {
        // Max selects an input code and preserves its encoding. Keep any
        // conversion to a different output encoding in the explicit Q/DQ.
        const size_t first_encoding = paddle::dialect::IsLocalMaxPool(view->name()) ? 2 : 1;
        if (operands.size() != first_encoding + 4) return false;
        operands[first_encoding] = operands[first_encoding + 2] = dq->operand_source(1);
        operands[first_encoding + 1] = operands[first_encoding + 3] = dq->operand_source(2);
        attrs["precision"] = ::pir::StrAttribute::get(view->ir_context(), "int8");
        attrs["quantize_type_0"] = ::pir::StrAttribute::get(view->ir_context(), "pertensor");
        attrs["quantize_type_out"] = attrs["quantize_type_0"];
    }
    std::vector<::pir::Type> integer_types;
    for (size_t i = 0; i < view->num_results(); ++i) integer_types.push_back(WithDtype(view->result(i), ValueDtype(operands[0])));
    paddle::dialect::NormalizeQuantizationOperands(view->name(), &operands, &attrs, view->ir_context());
    auto * integer_view = ::pir::Operation::Create(operands, attrs, integer_types,
                                                   view->ir_context()->GetRegisteredOpInfo(view->name()));
    block.insert(::pir::Block::Iterator(*view), integer_view);
    // The scalar map is independent of axes, but copied rank annotations and
    // shape caches from the source DQ may no longer describe the selected view.
    auto dq_attrs = dq->attributes();
    dq_attrs.erase("axis");
    dq_attrs.erase("quant_axis");
    dq_attrs.erase("sym_shape_str");
    dq_attrs["quantize_type"] = ::pir::StrAttribute::get(view->ir_context(), "pertensor");
    for (size_t i = 0; i < view->num_results(); ++i) {
        auto * real_view = CreateOpBefore(view, block, "pd_op.dequantize_linear",
                                           {integer_view->result(i), dq->operand_source(1), dq->operand_source(2)},
                                           dq_attrs, view->result(i).type());
        ReplaceValueAndOutputs(view->result(i), real_view->result(0), outputs);
        for (auto * q : identity_quantizes[i]) {
            ReplaceValueAndOutputs(q->result(0), integer_view->result(i), outputs);
            q->Erase();
        }
    }
    view->Erase();
    // Preserve real-domain graph outputs/fanout via the moved DQ. DCE removes
    // it only when all consumers can operate on the integer view directly.
    return true;
}

bool TryPropagateQuantizeThroughClip(Operation * q, Block & block,
                                    const std::vector<Value> * outputs, const QuantizationContext & constants) {
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3 || q->num_results() != 1) return false;
    auto * clip = q->operand_source(0).defining_op();
    if (!IsNamed(clip, "pd_op.clip") || clip->num_results() != 1 || !clip->num_operands() ||
        !clip->operand_source(0) || !ValueDtype(clip->result(0)).isa<Float32Type>() ||
        !ValueDtype(clip->operand_source(0)).isa<Float32Type>() ||
        ValueDims(clip->operand_source(0)) != ValueDims(clip->result(0)) ||
        ValueDims(q->result(0)) != ValueDims(clip->result(0))) return false;
    // Preserve any existing input encoding, including a different one. This
    // barrier also makes the newly inserted Q/DQ stable on repeated runs.
    if (IsNamed(clip->operand_source(0).defining_op(), "pd_op.dequantize_linear")) return false;
    if (auto precision = clip->attribute("precision").dyn_cast<StrAttribute>();
        precision && precision.AsString() == "int8") return false;
    ::common::pointwise_quantization::ClipBounds bounds;
    if (!ReadConstantClipBounds(clip, &constants, &bounds) || !IsPerTensorBoundary(q, constants) ||
        !IsIdentityRoundTrip(q, constants)) return false;
    const float scale = static_cast<float>(constants.Read(q->operand_source(1)).front());
    const int zero = static_cast<int>(constants.Read(q->operand_source(2)).front());
    if (!::common::pointwise_quantization::NativeClipEncodingSupported(scale, zero, scale, zero, bounds)) return false;

    // Q is monotone and Q(DQ(code)) is identity over the entire i8 domain, so
    // Q(Clip(x)) == Q(Clip(DQ(Q(x)))). Clone only this Q edge: float observers
    // still see the original Clip. Insert at Q so late encoding operands also
    // dominate every new use.
    auto operands = clip->operands_source();
    operands[0] = qdq::InsertQdqBefore(q, block, clip->operand_source(0), q);
    auto * propagated = CreateOpBefore(q, block, clip->name(), operands, clip->attributes(), clip->result(0).type());
    CopySourceProvenance(clip->result(0), propagated->result(0));
    q->operand(0).set_source(propagated->result(0));
    const bool observed = outputs && std::find(outputs->begin(), outputs->end(), clip->result(0)) != outputs->end();
    if (clip->result(0).use_empty() && !observed) clip->Erase();
    return true;
}
}  // namespace

QdqPropagatePass::QdqPropagatePass(bool default_consumer) : Pass("qdq_propagate_pass", 2), default_consumer_(default_consumer) {}

void QdqPropagatePass::Run(Operation * op) {
    if (!Has(kQuantizationContextAttr)) return;
    const auto & constants = Get<QuantizationContext>(kQuantizationContextAttr);
    auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
    auto & block = op->dyn_cast<ModuleOp>().block();
    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryTransportDequantize(&candidate, block, outputs, constants, default_consumer_) ||
                TryPropagateQuantizeThroughClip(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<Pass> CreateQdqPropagatePass(bool default_consumer) {
    return std::make_unique<QdqPropagatePass>(default_consumer);
}
}  // namespace pir

REGISTER_IR_PASS(qdq_propagate_pass, pir::QdqPropagatePass);
