// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "utils/node_helper.h"

namespace cinn::dialect::ir {
namespace {
using ::paddle::dialect::Conv2dIm2colMmt4dOp;
using ::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp;
using ::paddle::dialect::SpineConstantFillOp;
using ::paddle::dialect::SpineEpilogue;

std::optional<double> ReadScalar(::pir::Value value, const ::pir::QuantizationContext & constants) {
    if (!value) {
        return {};
    }
    const auto dims = ::pir::ValueDims(value);
    if (!std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; })) {
        return {};
    }
    const auto data = constants.Read(value);
    if (data.size() == 1) {
        return data[0];
    }
    auto * producer = value.defining_op();
    if (producer && producer->isa<SpineConstantFillOp>()) {
        return producer->dyn_cast<SpineConstantFillOp>().value();
    }
    return {};
}

bool SameEncoding(::pir::Value                       scale,
                  ::pir::Value                       zero,
                  const DenseOutputEncoding &        other,
                  const ::pir::QuantizationContext & constants) {
    const auto a = ReadScalar(scale, constants), b = ReadScalar(zero, constants);
    const auto c = ReadScalar(other.scale, constants), d = ReadScalar(other.zero_point, constants);
    return a && b && c && d && *a == *c && *b == *d;
}

bool PositiveScalar(::pir::Value value, const ::pir::QuantizationContext & constants) {
    const auto scalar = ReadScalar(value, constants);
    return ::pir::ValueDtype(value).isa<::pir::Float32Type>() && scalar && std::isfinite(*scalar) && *scalar > 0 &&
           std::isfinite(1.f / static_cast<float>(*scalar));
}

bool IntegerZero(::pir::Value value, const ::pir::QuantizationContext & constants) {
    const auto scalar = ReadScalar(value, constants);
    return ::pir::ValueDtype(value).isa<::pir::Int8Type>() && scalar && *scalar >= -128 && *scalar <= 127 &&
           std::trunc(*scalar) == *scalar;
}

class ConvAddFusionPass final : public ::pir::Pass {
  public:
    ConvAddFusionPass(const common::Target & target, bool disable_hp) :
        Pass("spine_conv_add_fusion_pass", 2),
        caps_(hlir::framework::MakeTargetCapabilities(target)),
        disable_hp_(disable_hp) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * module) override {
        if (!Has(::pir::kGraphOutputsAttr) || !Has(::pir::kQuantizationContextAttr) || !Has(::pir::kGraphInputsAttr) ||
            !Has(::pir::kQuantizationInitializersAttr)) {
            return;
        }
        auto &       block        = module->dyn_cast<::pir::ModuleOp>().block();
        auto &       outputs      = Get<std::vector<::pir::Value>>(::pir::kGraphOutputsAttr);
        auto &       context      = Get<::pir::QuantizationContext>(::pir::kQuantizationContextAttr);
        const auto & initializers = Get<std::vector<::pir::Value>>(::pir::kQuantizationInitializersAttr);
        std::unordered_set<::pir::Value> constants(initializers.begin(), initializers.end());
        for (auto & op : block) {
            if (HasConstantPreparationInputs(&op, constants)) {
                for (auto result : op.results()) {
                    constants.insert(result);
                }
            }
        }
        auto immutable = constants;
        for (auto input : Get<std::vector<::pir::Value>>(::pir::kGraphInputsAttr)) {
            immutable.insert(input);
        }
        std::vector<::pir::Operation *> adds;
        for (auto & op : block) {
            if (op.name() == "pd_op.add") {
                adds.push_back(&op);
            }
        }
        for (auto * add : adds) {
            if (!TryFuse(add, 0, block, outputs, context, constants, immutable)) {
                TryFuse(add, 1, block, outputs, context, constants, immutable);
            }
        }
    }

  private:
    bool TryFuse(::pir::Operation *                       add,
                 size_t                                   side,
                 ::pir::Block &                           block,
                 std::vector<::pir::Value> &              outputs,
                 const ::pir::QuantizationContext &       context,
                 const std::unordered_set<::pir::Value> & constants,
                 const std::unordered_set<::pir::Value> & immutable) const {
        if (add->num_operands() != 8 || add->num_results() != 1 || !add->attribute<::pir::StrAttribute>("precision") ||
            add->attribute<::pir::StrAttribute>("precision").AsString() != "int8" || add->HasAttribute("activation") ||
            add->HasAttribute("fused_activation")) {
            return false;
        }
        const auto result = add->operand_source(side);
        auto *     conv   = result ? result.defining_op() : nullptr;
        if (!conv || !conv->isa<Conv2dIm2colMmt4dOp>() || result.use_count() != 1 ||
            std::find(outputs.begin(), outputs.end(), result) != outputs.end()) {
            return false;
        }
        auto old = conv->dyn_cast<Conv2dIm2colMmt4dOp>();
        if (old.precision() != "int8" || old.data_format() != "NHWC" || old.group() != 1 || old.perm_inner() ||
            old.kernel_size() != std::vector<int64_t>{ 1, 1 } || old.strides() != std::vector<int64_t>{ 1, 1 } ||
            old.dilations() != std::vector<int64_t>{ 1, 1 } || old.paddings() != std::vector<int64_t>{ 0, 0, 0, 0 }) {
            return false;
        }
        auto recipe = ReadQuantizedConvRecipe(conv, context);
        if (!recipe) {
            return false;
        }
        const auto residual = add->operand_source(1 - side);
        const auto shape    = ::pir::ValueDims(result);
        if (shape.size() != 4 || std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d <= 0; }) ||
            ::pir::ValueDims(residual) != shape || ::pir::ValueDims(add->result(0)) != shape ||
            !::pir::ValueDtype(residual).isa<::pir::Int8Type>() ||
            !::pir::ValueDtype(add->result(0)).isa<::pir::Int8Type>()) {
            return false;
        }
        const size_t lhs_scale = 2 + 2 * side, rhs_scale = 2 + 2 * (1 - side);
        if (!SameEncoding(add->operand_source(lhs_scale), add->operand_source(lhs_scale + 1),
                          { recipe->output_scale, recipe->output_zero }, context)) {
            return false;
        }
        for (auto slot : { size_t(2), size_t(4), size_t(6) }) {
            if (!constants.count(add->operand_source(slot)) || !constants.count(add->operand_source(slot + 1)) ||
                !PositiveScalar(add->operand_source(slot), context) ||
                !IntegerZero(add->operand_source(slot + 1), context)) {
                return false;
            }
        }
        for (auto value : { recipe->bias, recipe->feature_scale, recipe->weight_scale, recipe->feature_zero,
                            recipe->output_scale, recipe->output_zero, recipe->packed_weight }) {
            if (!constants.count(value)) {
                return false;
            }
        }
        if (!PositiveScalar(recipe->feature_scale, context) || !IntegerZero(recipe->feature_zero, context)) {
            return false;
        }
        const auto feature = old.operand_source(0);
        if (!::pir::CanOverwriteBuffer(residual, add, outputs, immutable, { feature })) {
            return false;
        }
        // Moving the Conv read to Add must not cross an already fused write to
        // that feature's older storage version.
        bool after_conv = false;
        for (auto & between : block) {
            if (&between == conv) {
                after_conv = true;
            } else if (&between == add) {
                break;
            } else if (after_conv && ::pir::IsInplaceConvAdd(&between) &&
                       ::pir::InplaceStorageRoot(between.operand_source(9)) == ::pir::InplaceStorageRoot(feature)) {
                return false;
            }
        }
        const auto xs           = ReadScalar(recipe->feature_scale, context);
        const auto ys           = ReadScalar(add->operand_source(6), context);
        const auto ws           = context.Read(recipe->weight_scale);
        const auto weight_shape = ::pir::ValueDims(recipe->logical_weight);
        if (!xs || !ys || weight_shape.size() != 4 || weight_shape[1] <= 0 || ws.empty()) {
            return false;
        }
        bool hp_safe = true;
        for (auto scale : ws) {
            if (!std::isfinite(scale) || scale <= 0) {
                return false;
            }
            hp_safe &= ::spacemit::utils::IsInt8HpRequantScaleSafe(
                static_cast<float>(*xs) * static_cast<float>(scale) / static_cast<float>(*ys), weight_shape[1]);
        }
        const auto tile = hlir::framework::DecideConvInplaceAddTile(caps_, weight_shape[1], hp_safe, disable_hp_);
        if (!tile || tile->nb != old.nb() || tile->kb != old.kb()) {
            return false;
        }
        const auto os = ReadScalar(recipe->output_scale, context), oz = ReadScalar(recipe->output_zero, context);
        const auto lo =
            old.operand_source(3) ? ReadScalar(old.operand_source(3), context) : std::optional<double>(-128);
        const auto hi = old.operand_source(4) ? ReadScalar(old.operand_source(4), context) : std::optional<double>(127);
        if (!os || !oz || !lo || !hi || !std::isfinite(*lo) || !std::isfinite(*hi) || *lo < -128 || *hi > 127 ||
            *lo > *hi || std::trunc(*lo) != *lo || std::trunc(*hi) != *hi) {
            return false;
        }

        ::pir::Builder builder(add->ir_context(), &block);
        builder.set_insertion_point(add);
        const auto scalar = [&](double value, ::pir::Type dtype) {
            return builder.Build<SpineConstantFillOp>(value, std::vector<int64_t>{ 1 }, dtype).result(0);
        };
        const auto f32       = ::pir::Float32Type::get(add->ir_context());
        const auto i8        = ::pir::Int8Type::get(add->ir_context());
        const auto minimum   = scalar(static_cast<float>(*lo - *oz) * static_cast<float>(*os), f32);
        const auto maximum   = scalar(static_cast<float>(*hi - *oz) * static_cast<float>(*os), f32);
        recipe->output_scale = scalar(1, f32);
        recipe->output_zero  = scalar(0, i8);
        const auto prepared  = BuildDenseQuantization(builder, *recipe, tile->hp_epilogue, false);
        auto       attrs     = conv->attributes();
        attrs["mb"]          = ::pir::Int64Attribute::get(add->ir_context(), tile->mb);
        attrs["binary_type"] = ::pir::StrAttribute::get(add->ir_context(), "add");
        const auto flags     = (tile->hp_epilogue ? SpineEpilogue::kHpAddBias | SpineEpilogue::kHpRequant :
                                                    SpineEpilogue::kAddBias | SpineEpilogue::kRequant) |
                           SpineEpilogue::kRelu | SpineEpilogue::kInplaceAdd;
        attrs["epilogue"] = ::pir::Int64Attribute::get(add->ir_context(), flags);
        std::vector<::pir::Value> operands{ feature,
                                            recipe->packed_weight,
                                            prepared.bias,
                                            minimum,
                                            maximum,
                                            old.operand_source(5),
                                            prepared.scale,
                                            prepared.correction,
                                            recipe->output_zero,
                                            residual,
                                            add->operand_source(rhs_scale),
                                            add->operand_source(rhs_scale + 1),
                                            add->operand_source(6),
                                            add->operand_source(7) };
        auto fused = builder.Build<Conv2dIm2colMmt4dWithBinaryOp>(operands, attrs, add->result(0).type());
        ::pir::ReplaceValueAndOutputs(add->result(0), fused.result(0), &outputs);
        add->Erase();
        conv->Erase();
        return true;
    }

    hlir::framework::TargetCapabilities caps_;
    bool                                disable_hp_;
};
}  // namespace

std::unique_ptr<::pir::Pass> CreateConvAddFusionPass(const common::Target & target, bool disable_hp) {
    return std::make_unique<ConvAddFusionPass>(target, disable_hp);
}
}  // namespace cinn::dialect::ir
