// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/dialect/operator/transforms/spine_epilogue_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass_registry.h"
#include "paddle/pir/include/pattern_rewrite/pattern_applicator.h"
#include "paddle/pir/include/pattern_rewrite/pattern_match.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

namespace cinn::dialect::ir {
namespace {

using ::paddle::dialect::ClipOp;
using ::paddle::dialect::Conv2dDirectOp;
using ::paddle::dialect::Conv2dDwOp;
using ::paddle::dialect::Conv2dIm2colMmt4dOp;
using ::paddle::dialect::MatmulMmt4dConstantOp;
using ::paddle::dialect::ReluOp;
using ::paddle::dialect::SpineEpilogue;

// Static int64 dims of a single-result op (for rebuilding it with a new epilogue).
std::vector<int64_t> ResultShape(::pir::Operation * op) {
    const auto t = op->result(0).type().dyn_cast<::paddle::dialect::DenseTensorType>();
    return ::common::vectorize<int64_t>(t.dims());
}

// Materialize a [1]-shaped f32 scalar constant (a pd_op.full) at the current
// insertion point — the "exact min/max var" the epilogue slot expects. Rank-1
// (not 0-d) so the tile planner / extract machinery — which assumes rank >= 1 —
// treats it as a normal untiled constant; f32 matches the epilogue's f32 clip.
// A [1]-shaped f32 constant (the "exact min/max var" the epilogue slot
// expects), materialized as the shared SpineConstantFillOp: PrepackHoist sinks
// it into module_init, the init function allocates and fills the buffer, and
// the epilogue reads it at runtime exactly like an initializer bound.
::pir::Value MaterializeScalar(::pir::Builder & builder, float value) {
    auto *ctx = ::pir::IrContext::Instance();
    return builder.Build<::paddle::dialect::SpineConstantFillOp>(
               static_cast<double>(value), std::vector<int64_t>{ 1 },
               ::paddle::dialect::TransToIrDataType(::phi::DataType::FLOAT32))
        .result(0);
}

// Fuse a trailing relu into a spine compute epilogue. relu == clip(min=0, max=+inf),
// so the fold materializes a 0 scalar into the op's `min` slot and ORs the
// MinMaxClip bit. The producer is REBUILT (operands are fixed at construction,
// so filling a previously-null slot needs a fresh op); its uses move to the new
// result and the relu is erased.
class FoldReluIntoSpineEpiloguePattern : public ::pir::OpRewritePattern<ReluOp> {
  public:
    FoldReluIntoSpineEpiloguePattern(::pir::IrContext * context, std::vector<::pir::Value> * outputs) :
        ::pir::OpRewritePattern<ReluOp>(context),
        outputs_(outputs) {}

  private:
    std::vector<::pir::Value> * outputs_;

  public:
    bool MatchAndRewrite(ReluOp relu, ::pir::PatternRewriter & rewriter) const override {
        const ::pir::Value input = relu->operand_source(0);
        ::pir::Operation * producer = input.defining_op();
        if (producer == nullptr || producer->result(0).use_count() != 1) {
            return false;
        }

        // A graph output is an independent observer of the unactivated value.
        if (outputs_ && std::find(outputs_->begin(), outputs_->end(), input) != outputs_->end()) {
            return false;
        }

        // These patterns consume real-domain float bounds. An int8 producer
        // has already rounded and added its output zero-point; folding a
        // trailing activation through that boundary changes the operation.
        const auto precision = producer->attribute("precision").dyn_cast<::pir::StrAttribute>();
        if (precision && precision.AsString() == "int8") {
            return false;
        }

        rewriter.set_insertion_point(producer);
        if (producer->isa<Conv2dDirectOp>()) {
            auto old = producer->dyn_cast<Conv2dDirectOp>();
            if (old.result(0).use_count() != 1 || old.operand_source(3)) return false;
            ::pir::Value zero = MaterializeScalar(rewriter, 0.0);
            auto         n    = rewriter.Build<Conv2dDirectOp>(
                old.operand_source(0), old.operand_source(1), old.operand_source(2), zero, old.operand_source(4),
                old.operand_source(5), ResultShape(producer), old.mb(), old.nb(), old.kb(),
                old.epilogue() | SpineEpilogue::kRelu, old.data_format(), old.strides(), old.paddings(),
                old.dilations(), old.kernel_size(), old.group(), old.scale(), old.col_sum(), old.out_zp(),
                old.precision());
            n.operation()->set_attribute(
                "output_channels",
                ::pir::Int64Attribute::get(::pir::IrContext::Instance(), old.output_channels()));
            for (const char * attr : { "logical_weight_shape", "padding_algorithm" }) {
                if (producer->HasAttribute(attr)) n->set_attribute(attr, producer->attribute(attr));
            }
            rewriter.ReplaceOp(producer, { n.result(0) });
            if (outputs_) {
                for (auto & output : *outputs_) {
                    if (output == relu->result(0)) {
                        output = n.result(0);
                    }
                }
            }
            rewriter.ReplaceAllUsesWith(relu->result(0), n.result(0));
            rewriter.EraseOp(relu);
            return true;
        }
        if (producer->isa<Conv2dIm2colMmt4dOp>()) {
            auto old = producer->dyn_cast<Conv2dIm2colMmt4dOp>();
            if (old.operand_source(3)) return false;  // relu already folded
            ::pir::Value zero = MaterializeScalar(rewriter, 0.0);
            auto         n    = rewriter.Build<Conv2dIm2colMmt4dOp>(
                old.operand_source(0), old.operand_source(1), old.operand_source(2), zero, old.operand_source(4),
                old.operand_source(5), ResultShape(producer), old.mb(), old.nb(), old.kb(),
                old.epilogue() | SpineEpilogue::kRelu, old.data_format(), old.strides(), old.paddings(),
                old.dilations(), old.kernel_size(), old.group(), old.perm_inner(), old.scale(), old.col_sum(),
                old.out_zp(), old.precision());
            n.operation()->set_attribute(
                "output_channels",
                ::pir::Int64Attribute::get(::pir::IrContext::Instance(), old.output_channels()));
            for (const char * attr : { "logical_weight_shape", "padding_algorithm" }) {
                if (producer->HasAttribute(attr)) n->set_attribute(attr, producer->attribute(attr));
            }
            rewriter.ReplaceOp(producer, { n.result(0) });
            if (outputs_) {
                for (auto & output : *outputs_) {
                    if (output == relu->result(0)) {
                        output = n.result(0);
                    }
                }
            }
            rewriter.ReplaceAllUsesWith(relu->result(0), n.result(0));
            rewriter.EraseOp(relu);
            return true;
        }
        if (producer->isa<MatmulMmt4dConstantOp>()) {
            auto old = producer->dyn_cast<MatmulMmt4dConstantOp>();
            if (old.operand_source(3)) return false;  // relu already folded
            ::pir::Value zero = MaterializeScalar(rewriter, 0.0);
            auto         n    = rewriter.Build<MatmulMmt4dConstantOp>(
                old.operand_source(0), old.operand_source(1), old.operand_source(2), zero, old.operand_source(4),
                old.operand_source(5), ResultShape(producer), old.mb(), old.nb(), old.kb(),
                old.epilogue() | SpineEpilogue::kRelu, old.transB(), old.perm_inner(), old.scale(), old.col_sum(),
                old.out_zp(), old.precision());
            for (const char * attr : { "logical_weight_shape", "padding_algorithm" }) {
                if (producer->HasAttribute(attr)) n->set_attribute(attr, producer->attribute(attr));
            }
            rewriter.ReplaceOp(producer, { n.result(0) });
            if (outputs_) {
                for (auto & output : *outputs_) {
                    if (output == relu->result(0)) {
                        output = n.result(0);
                    }
                }
            }
            rewriter.ReplaceAllUsesWith(relu->result(0), n.result(0));
            rewriter.EraseOp(relu);
            return true;
        }
        return false;
    }
};

// Ordinary Clip consumes real bounds; encoded Clip consumes real attributes
// plus encoding operands. Only equal input/output encodings may become dense
// integer-code min/max fields. Fused Conv+Add has separate pre/post-Add domains
// and deliberately does not match this producer set.
class FoldClipIntoSpineEpiloguePattern : public ::pir::OpRewritePattern<ClipOp> {
  public:
    FoldClipIntoSpineEpiloguePattern(::pir::IrContext * context, std::vector<::pir::Value> * outputs,
                                    const ::pir::QuantizationContext * constants) :
        ::pir::OpRewritePattern<ClipOp>(context), outputs_(outputs), constants_(constants) {}

    bool MatchAndRewrite(ClipOp clip, ::pir::PatternRewriter & rewriter) const override {
        // Dense clipping cannot absorb a separate explicit division rounding.
        if (clip->HasAttribute("quantize_dtype")) return false;
        const auto input = clip->operand_source(0);
        auto * producer = input.defining_op();
        ::pir::Operation * dq = nullptr;
        ::pir::Operation * q = nullptr;
        if (::pir::IsNamed(producer, "pd_op.dequantize_linear")) {
            dq = producer;
            if (dq->num_operands() != 3 || !Exclusive(input) || !Exclusive(clip->result(0))) return false;
            producer = dq->operand_source(0).defining_op();
            q = clip->result(0).use_begin()->owner();
            if (!::pir::IsNamed(q, "pd_op.quantize_linear") || q->HasAttribute("quantize_dtype") || q->num_operands() != 3 ||
                q->operand_source(0) != clip->result(0)) return false;
        }
        if (!SupportedProducer(producer) || !Exclusive(producer->result(0))) return false;
        const auto precision = producer->attribute("precision").dyn_cast<::pir::StrAttribute>();
        const bool quantized = precision && precision.AsString() == "int8";
        const auto clip_precision = clip->attribute("precision").dyn_cast<::pir::StrAttribute>();
        const bool encoded_clip = clip_precision && clip_precision.AsString() == "int8";
        ::common::pointwise_quantization::ClipBounds bounds;
        const auto bounds_status = ::pir::ReadClipBounds(clip.operation(), constants_, &bounds);
        if (bounds_status == ::pir::ClipBoundsStatus::kInvalid) return false;
        const bool constant_bounds = bounds_status == ::pir::ClipBoundsStatus::kConstant;
        auto clip_min = !encoded_clip && clip->num_operands() > 1 ? clip->operand_source(1) : ::pir::Value();
        auto clip_max = !encoded_clip && clip->num_operands() > 2 ? clip->operand_source(2) : ::pir::Value();
        bool materialize = constant_bounds;
        if (quantized) {
            if (!constants_ || !constant_bounds || !::pir::ValueDtype(producer->result(0)).isa<::pir::Int8Type>())
                return false;
            const auto encoding = ReadDenseOutputEncoding(producer, *constants_);
            if (!encoding) return false;
            float scale;
            int zero;
            if (!ReadEncoding(*encoding, &scale, &zero)) return false;
            if (encoded_clip) {
                if (dq || clip->num_operands() != 5 || clip->result(0).type() != producer->result(0).type()) return false;
                for (const char * key : { "quantize_type_0", "quantize_type_out" }) {
                    const auto type = clip->attribute(key).dyn_cast<::pir::StrAttribute>();
                    if (type && type.AsString() != "pertensor") return false;
                }
                if (!MatchesEncoding({ clip->operand_source(1), clip->operand_source(2) }, scale, zero) ||
                    !MatchesEncoding({ clip->operand_source(3), clip->operand_source(4) }, scale, zero)) return false;
            } else {
                // Raw integer Clip has no proven standalone code-domain ABI.
                if (!dq || q->result(0).type() != producer->result(0).type() ||
                    !::pir::ValueDtype(input).isa<::pir::Float32Type>() ||
                    ::paddle::dialect::QuantizationType(dq) != "pertensor" ||
                    ::paddle::dialect::QuantizationType(q) != "pertensor" ||
                    !MatchesEncoding({ dq->operand_source(1), dq->operand_source(2) }, scale, zero) ||
                    !MatchesEncoding({ q->operand_source(1), q->operand_source(2) }, scale, zero)) return false;
            }
            if (!::common::pointwise_quantization::NativeClipEncodingSupported(scale, zero, scale, zero, bounds)) return false;
            bounds.minimum = ::common::pointwise_quantization::QuantizeClipBound(bounds.minimum, scale, zero);
            bounds.maximum = ::common::pointwise_quantization::QuantizeClipBound(bounds.maximum, scale, zero);
        } else {
            if (dq || encoded_clip || input.type() != producer->result(0).type() ||
                (!::pir::ValueDtype(input).isa<::pir::Float32Type>() &&
                 !::pir::ValueDtype(input).isa<::pir::Float16Type>())) return false;
            // Preserve the existing floating runtime-bound path when there is
            // no earlier clamp. Composition requires compile-time scalars.
            if (!constant_bounds && ((!clip_min && clip->HasAttribute("min")) ||
                                     (!clip_max && clip->HasAttribute("max")))) return false;
        }
        if (producer->operand_source(3) || producer->operand_source(4)) {
            if (!constant_bounds) return false;
            ::common::pointwise_quantization::ClipBounds previous;
            if (quantized) previous = { -128.f, 127.f };
            if ((producer->operand_source(3) && !::pir::ReadClipScalar(producer->operand_source(3), constants_, &previous.minimum)) ||
                (producer->operand_source(4) && !::pir::ReadClipScalar(producer->operand_source(4), constants_, &previous.maximum)) ||
                !::common::pointwise_quantization::NormalizeClipBounds(&previous)) return false;
            // Function composition is ordered. Intersection would turn two
            // disjoint intervals into the wrong constant (or an invalid clamp).
            bounds = { std::clamp(previous.minimum, bounds.minimum, bounds.maximum),
                       std::clamp(previous.maximum, bounds.minimum, bounds.maximum) };
            materialize = true;
        }

        // Bounds can be defined after Conv. Rebuild at Clip, preserving every
        // algorithm attribute and preparation edge; only min/max fields change.
        rewriter.set_insertion_point(clip.operation());
        if (materialize) {
            clip_min = MaterializeScalar(rewriter, bounds.minimum);
            clip_max = MaterializeScalar(rewriter, bounds.maximum);
        }
        ::pir::OperationArgument argument(producer->info());
        for (uint32_t slot = 0; slot < producer->num_operands(); ++slot)
            argument.AddInput(slot == 3 ? clip_min : slot == 4 ? clip_max : producer->operand_source(slot));
        auto attrs = producer->attributes();
        attrs["epilogue"] = ::pir::Int64Attribute::get(producer->ir_context(),
            ::pir::IntAttr(producer, "epilogue") | SpineEpilogue::kRelu);
        argument.AddAttributes(attrs);
        argument.AddOutput(producer->result(0).type());
        const auto result = rewriter.Build(std::move(argument))->result(0);
        ::pir::CopySourceProvenance(producer->result(0), result);
        auto * terminal = q ? q : clip.operation();
        if (outputs_) {
            for (auto & output : *outputs_) if (output == terminal->result(0)) output = result;
        }
        rewriter.ReplaceOp(terminal, { result });
        if (dq) {
            rewriter.EraseOp(clip);
            rewriter.EraseOp(dq);
        }
        rewriter.EraseOp(producer);
        return true;
    }

  private:
    static bool SupportedProducer(::pir::Operation * op) {
        using namespace ::paddle::dialect;
        return op && (op->isa<Conv1dIm2colMmt4dOp>() || op->isa<Conv2dIm2colMmt4dOp>() ||
                      op->isa<Conv3dIm2colMmt4dOp>() || op->isa<Conv2dExpandIm2colMmt4dOp>() ||
                      op->isa<Conv1dDirectOp>() || op->isa<Conv2dDirectOp>() || op->isa<Conv2dDwOp>());
    }

    bool Exclusive(::pir::Value value) const {
        return value.use_count() == 1 &&
               (!outputs_ || std::find(outputs_->begin(), outputs_->end(), value) == outputs_->end());
    }

    bool ReadEncoding(DenseOutputEncoding encoding, float * scale, int * zero) const {
        if (!encoding.scale || !encoding.zero_point ||
            !::pir::ValueDtype(encoding.scale).isa<::pir::Float32Type>() ||
            !::pir::ValueDtype(encoding.zero_point).isa<::pir::Int8Type>()) return false;
        for (const auto value : { encoding.scale, encoding.zero_point }) {
            const auto dims = ::pir::ValueDims(value);
            if (!dims.empty() && dims != std::vector<int64_t>{ 1 }) return false;
        }
        float zp;
        if (!::pir::ReadClipScalar(encoding.scale, constants_, scale) ||
            !::pir::ReadClipScalar(encoding.zero_point, constants_, &zp) || !std::isfinite(*scale) || *scale <= 0 ||
            !std::isfinite(zp) || zp < -128 || zp > 127 || zp != std::floor(zp)) return false;
        *zero = static_cast<int>(zp);
        return true;
    }

    bool MatchesEncoding(DenseOutputEncoding encoding, float scale, int zero) const {
        float other_scale;
        int other_zero;
        return ReadEncoding(encoding, &other_scale, &other_zero) && other_scale == scale && other_zero == zero;
    }

    std::vector<::pir::Value> * outputs_;
    const ::pir::QuantizationContext * constants_;
};

class EpilogueFusionPass : public ::pir::PatternRewritePass {
  public:
    EpilogueFusionPass() : ::pir::PatternRewritePass("spine_epilogue_fusion_pass", /*opt_level=*/2) {}

    ::pir::RewritePatternSet InitializePatterns(::pir::IrContext * context) override {
        ::pir::RewritePatternSet ps(context);
        auto *                   outputs =
            Has(::pir::kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr) : nullptr;
        ps.Add<FoldReluIntoSpineEpiloguePattern>(context, outputs);
        auto * constants = Has(::pir::kQuantizationContextAttr) ?
            &Get<::pir::QuantizationContext>(::pir::kQuantizationContextAttr) : nullptr;
        ps.Add<FoldClipIntoSpineEpiloguePattern>(context, outputs, constants);
        return ps;
    }
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateEpilogueFusionPass() {
    return std::make_unique<EpilogueFusionPass>();
}

}  // namespace cinn::dialect::ir

REGISTER_IR_PASS(spine_epilogue_fusion_pass, ::cinn::dialect::ir::EpilogueFusionPass);
