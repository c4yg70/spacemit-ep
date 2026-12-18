// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/se_module_fusion_pass.h"

#include <string>
#include <vector>
#include <cmath>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include <algorithm>

namespace pir {

namespace {

bool EmptyExtraOperands(::pir::Operation * op, size_t data_count) {
    if (!op || op->num_operands() < data_count || op->num_results() != 1) return false;
    for (size_t i = 0; i < data_count; ++i) if (!op->operand_source(i)) return false;
    for (size_t i = data_count; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
    return true;
}

bool Integer(::pir::Attribute attr, int64_t * value) {
    if (const auto x = attr.dyn_cast<::pir::Int64Attribute>()) { *value = x.data(); return true; }
    if (const auto x = attr.dyn_cast<::pir::Int32Attribute>()) { *value = x.data(); return true; }
    return false;
}

bool IntegerIs(::pir::Operation * op, const char * name, int64_t expected) {
    const auto attr = op->attribute(name);
    int64_t value;
    return !attr || (Integer(attr, &value) && value == expected);
}

bool ArrayIs(::pir::Operation * op, const char * name, const std::vector<int64_t> & expected) {
    const auto attr = op->attribute(name);
    if (!attr) return true;
    const auto array = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!array || array.size() != expected.size()) return false;
    for (size_t i = 0; i < expected.size(); ++i) {
        int64_t value;
        if (!Integer(array[i], &value) || value != expected[i]) return false;
    }
    return true;
}

bool StringIs(::pir::Operation * op, const char * name, const std::string & expected, bool optional = false) {
    const auto attr = op->attribute(name);
    if (!attr) return optional;
    const auto value = attr.dyn_cast<::pir::StrAttribute>();
    return value && value.AsString() == expected;
}

// Conv/Pool specialization executes these epilogues before the explicit unary.
// The SE ABI cannot compose or replay an extra clipping boundary.
bool NoActivationEpilogue(::pir::Operation * op) {
    if (!(StringIs(op, "activation", "", true) || StringIs(op, "activation", "None"))) return false;
    const auto params = op->attribute("activation_params");
    if (!params) return true;
    const auto array = params.dyn_cast<::pir::ArrayAttribute>();
    return array && array.empty();
}

bool SpatialAxes(::pir::Attribute attr) {
    const auto array = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!array || array.size() != 2) return false;
    int64_t axes[2];
    for (int i = 0; i < 2; ++i) {
        if (!Integer(array[i], &axes[i])) return false;
        if (axes[i] < 0) axes[i] += 4;
    }
    return (axes[0] == 1 && axes[1] == 2) || (axes[0] == 2 && axes[1] == 1);
}

bool IsGlobalAvgPool(::pir::Operation * op) {
    if (!EmptyExtraOperands(op, 1)) return false;
    const auto input = ValueDims(op->operand_source(0));
    const auto output = ValueDims(op->result(0));
    if (input.size() != 4 || output.size() != 4 ||
        (input[0] != -1 && input[0] <= 0) ||
        std::any_of(input.begin() + 1, input.end(), [](int64_t d) { return d <= 0; }) ||
        output != std::vector<int64_t>{ input[0], 1, 1, input[3] } ||
        ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) return false;
    if (IsNamed(op, "pd_op.poolnd_global_avg")) {
        return NoActivationEpilogue(op) && StringIs(op, "data_format", "NHWC");
    }
    if (!IsNamed(op, "pd_op.mean")) return false;
    const auto axes = op->attribute("axes"), axis = op->attribute("axis");
    if ((!axes && !axis) || (axes && !SpatialAxes(axes)) || (axis && !SpatialAxes(axis))) return false;
    const auto keepdims = op->attribute("keepdims"), keepdim = op->attribute("keepdim");
    if (!keepdims && !keepdim) return false;
    for (auto attr : { keepdims, keepdim }) {
        if (!attr) continue;
        if (const auto flag = attr.dyn_cast<::pir::BoolAttribute>()) {
            if (!flag.data()) return false;
        } else {
            int64_t value;
            if (!Integer(attr, &value) || value != 1) return false;
        }
    }
    return true;
}

std::string ActivationKind(::pir::Operation * op) {
    if (!EmptyExtraOperands(op, 1) || ValueDims(op->operand_source(0)) != ValueDims(op->result(0)) ||
        ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0)) ||
        !StringIs(op, "precision", "float", true)) return {};
    if (IsNamed(op, "pd_op.relu")) return "relu";
    if (IsNamed(op, "pd_op.sigmoid")) return "sigmoid";
    // The fused Swish operation is alpha=1 and has no parameter attributes.
    if (IsNamed(op, "pd_op.swish") && !op->attribute("alpha") && !op->attribute("beta") &&
        !op->attribute("precision_mode")) return "swish";
    return {};
}

// Exporters can encode ReLU in a signed INT8 QDQ with zero_point=-128:
// its real lower bound is exactly zero. Preserve that activation while
// promoting away rounding and the upper saturation bound inside SE.
bool EncodedRelu(::pir::Value wrapped, ::pir::Value real, const TensorDataContext * constants) {
    if (!constants) return false;
    auto * dq = wrapped.defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || dq->num_results() != 1) return false;
    auto * q = dq->operand_source(0).defining_op();
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3 || q->num_results() != 1 || q->operand_source(0) != real ||
        !ValueDtype(q->result(0)).isa<::pir::Int8Type>() ||
        !ValueDtype(q->operand_source(2)).isa<::pir::Int8Type>() ||
        !constants->IsInitializer(q->operand_source(1)) || !constants->IsInitializer(q->operand_source(2)) ||
        paddle::dialect::QuantizationType(q) != "pertensor" ||
        !EncodingMatches(q, dq, q->result(0), constants)) return false;
    const auto scale = constants->Read(q->operand_source(1));
    const auto zero = constants->Read(q->operand_source(2));
    return scale.size() == 1 && std::isfinite(scale[0]) && scale[0] > 0 &&
           zero == std::vector<double>{ -128 };
}

bool ConstantRealParameter(::pir::Value value, const TensorDataContext * constants) {
    auto * producer = value.defining_op();
    if (IsNamed(producer, "pd_op.dequantize_linear")) {
        if (!constants || producer->num_operands() != 3) return false;
        // The binder evaluates these parameters with their own encoding. Only
        // activation QDQ is bypassed by the half-interior precision policy.
        for (auto operand : producer->operands_source()) {
            if (!constants->IsInitializer(operand) || !constants->HasNonemptyPayload(operand)) return false;
        }
        return true;
    }
    return constants ? constants->IsInitializer(value) : producer == nullptr;
}

// Pointwise real-domain FC with constant OIHW weights and bias, including DQ.
bool IsSeFcConv(::pir::Operation * op, const TensorDataContext * constants) {
    if (!IsNamed(op, "pd_op.conv2d") || !EmptyExtraOperands(op, 3) ||
        !NoActivationEpilogue(op) || !StringIs(op, "data_format", "NHWC") || !StringIs(op, "weight_format", "OIHW", true) ||
        !StringIs(op, "precision", "float", true) || !IntegerIs(op, "group", 1) ||
        !ArrayIs(op, "kernel_shape", { 1, 1 }) || !ArrayIs(op, "strides", { 1, 1 }) ||
        !ArrayIs(op, "dilations", { 1, 1 }) || !ArrayIs(op, "pads", { 0, 0, 0, 0 }) ||
        !(StringIs(op, "auto_pad", "NOTSET", true) || StringIs(op, "auto_pad", "VALID"))) return false;
    const auto weight = op->operand_source(1);
    if (!ConstantRealParameter(weight, constants)) return false;
    const auto dims = ValueDims(weight);
    const auto input = ValueDims(op->operand_source(0)), output = ValueDims(op->result(0));
    if (dims.size() != 4 || dims[2] != 1 || dims[3] != 1 || dims[0] <= 0 || dims[1] <= 0 ||
        input.size() != 4 || input[1] != 1 || input[2] != 1 || input[3] != dims[1] ||
        output != std::vector<int64_t>{ input[0], 1, 1, dims[0] }) return false;
    const auto dtype = ValueDtype(op->operand_source(0));
    return (dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Float16Type>()) &&
           ValueDtype(weight) == dtype && ValueDtype(op->operand_source(2)) == dtype &&
           ValueDtype(op->result(0)) == dtype;
}

//   Mul(Activation1(Conv(Activation0(Conv(GAP(x))))), x) -> SEModule(x, W0, B0, W1, B1).
bool TryFuseSEModule(::pir::Operation *          mul,
                     ::pir::Block &              block,
                     std::vector<::pir::Value> * outputs,
                     TensorDataContext *       constants, bool bind_qdq) {
    if (!IsNamed(mul, "pd_op.multiply") || !EmptyExtraOperands(mul, 2) ||
        !StringIs(mul, "precision", "float", true)) {
        return false;
    }

    // The scale side is the operand whose producer chain is Activation1 -> Conv ->
    // Activation0 -> Conv -> GAP; the input side is the residual x.
    for (int attempt = 0; attempt < 2; ++attempt) {
        ::pir::Value scale_side = mul->operand_source(attempt);
        ::pir::Value input_side = mul->operand_source(1 - attempt);

        std::vector<::pir::Operation *> to_erase;

        ::pir::Value v       = SkipQdq(scale_side, &to_erase, constants);
        auto *       activation1 = v.defining_op();
        const auto kind1 = ActivationKind(activation1);
        if (kind1.empty()) {
            continue;
        }
        // The gate's encoding is an input to the final quantized multiply,
        // even though Activation1 itself is computed inside the fused SE.
        auto * gate_dq = scale_side.defining_op();
        auto * gate_q =
            IsNamed(gate_dq, "pd_op.dequantize_linear") ? gate_dq->operand_source(0).defining_op() : nullptr;
        const bool has_gate_encoding =
            IsNamed(gate_q, "pd_op.quantize_linear") && ValueDtype(gate_q->result(0)).isa<::pir::Int8Type>();
        if (has_gate_encoding && (!bind_qdq || gate_q->HasAttribute("quantize_dtype"))) continue;
        if (IsNamed(input_side.defining_op(), "pd_op.dequantize_linear") && !has_gate_encoding) {
            continue;
        }
        to_erase.push_back(activation1);

        v            = SkipQdq(activation1->operand_source(0), &to_erase, constants);
        auto * conv2 = v.defining_op();
        if (!IsSeFcConv(conv2, constants)) {
            continue;
        }
        to_erase.push_back(conv2);

        v            = SkipQdq(conv2->operand_source(0), &to_erase, constants);
        auto * activation0 = v.defining_op();
        auto kind0 = ActivationKind(activation0);
        if (kind0.empty()) {
            if (!EncodedRelu(conv2->operand_source(0), v, constants)) continue;
            kind0 = "relu";
        } else {
            to_erase.push_back(activation0);
            v = SkipQdq(activation0->operand_source(0), &to_erase, constants);
        }
        auto * conv1 = v.defining_op();
        if (!IsSeFcConv(conv1, constants)) {
            continue;
        }
        to_erase.push_back(conv1);

        v          = SkipQdq(conv1->operand_source(0), &to_erase, constants);
        auto * gap = v.defining_op();
        if (!IsGlobalAvgPool(gap) || !SameDequantizedValue(gap->operand_source(0), input_side, constants) ||
            ValueDims(mul->result(0)) != ValueDims(input_side) ||
            ValueDtype(mul->result(0)) != ValueDtype(input_side) ||
            ValueDims(conv2->result(0)) != ValueDims(gap->result(0))) {
            continue;
        }
        to_erase.push_back(gap);

        // Quantized SE deliberately promotes its interior to half precision.
        // Partial encodings cannot become an unencoded floating SE: its input,
        // gate and output boundaries must be committed together by the binder.
        const auto is_dq = [](const ::pir::Value & value) {
            return IsNamed(value.defining_op(), "pd_op.dequantize_linear");
        };
        const bool encoded = is_dq(input_side) || is_dq(conv1->operand_source(1)) || is_dq(conv2->operand_source(1)) ||
            std::any_of(to_erase.begin(), to_erase.end(), [](::pir::Operation * op) {
                return IsNamed(op, "pd_op.quantize_linear") || IsNamed(op, "pd_op.dequantize_linear");
            });
        // Floating SE preserves a symbolic batch and binds it in Forward.
        // Encoded SE requires static specialization for its FP16 parameters.
        if (encoded && ValueDims(gap->operand_source(0)).front() < 0) continue;
        if (encoded && (!has_gate_encoding || !is_dq(input_side) || !is_dq(conv1->operand_source(1)) ||
                        !is_dq(conv2->operand_source(1)))) {
            continue;
        }

        // FC1 is the conv right after the GAP (c -> c0), FC2 the one after Activation0
        // (c0 -> c1). W0 = [c0, c, 1, 1], W1 = [c1, c0, 1, 1].
        const ::pir::Value w0      = conv1->operand_source(1);
        const ::pir::Value b0      = conv1->operand_source(2);
        const ::pir::Value w1      = conv2->operand_source(1);
        const ::pir::Value b1      = conv2->operand_source(2);
        const auto         w0_dims = ValueDims(w0);
        const auto         w1_dims = ValueDims(w1);
        const int64_t      c0      = w0_dims[0];
        const int64_t      c1      = w1_dims[0];

        const std::string data_format = conv1->attribute("data_format") ?
                                            conv1->attribute("data_format").dyn_cast<::pir::StrAttribute>().AsString() :
                                            "NHWC";

        auto *              ctx = mul->ir_context();
        ::pir::AttributeMap attrs;
        attrs["data_format"] = ::pir::StrAttribute::get(ctx, data_format);
        attrs["c0"]          = ::pir::Int64Attribute::get(ctx, c0);
        attrs["c1"]          = ::pir::Int64Attribute::get(ctx, c1);
        attrs["activation0"] = ::pir::StrAttribute::get(ctx, kind0);
        attrs["activation1"] = ::pir::StrAttribute::get(ctx, kind1);

        std::vector<::pir::Value> operands(11);
        operands[0] = input_side;
        operands[1] = w0;
        operands[2] = b0;
        operands[3] = w1;
        operands[4] = b1;
        if (has_gate_encoding) {
            operands[7] = gate_q->operand_source(1);
            operands[8] = gate_q->operand_source(2);
        }
        ::pir::Operation * output_q = nullptr;
        if (has_gate_encoding) {
            // A gate-bearing real SE is only a transient candidate. Retain the
            // source chain unless the ordinary QDQ binder can commit int8 SE.
            const bool observable = outputs &&
                std::find(outputs->begin(), outputs->end(), mul->result(0)) != outputs->end();
            if (!constants || observable || mul->result(0).use_count() != 1) {
                continue;
            }
            output_q = mul->result(0).use_begin()->owner();
            if (!IsNamed(output_q, "pd_op.quantize_linear") || output_q->num_operands() != 3 ||
                output_q->operand_source(0) != mul->result(0)) {
                continue;
            }
        }
        auto * fused = CreateOpBefore(mul, block, "pd_op.se_module", operands, attrs, mul->result(0).type());
        if (fused == nullptr) {
            return false;
        }
        CopySourceProvenance(mul->result(0), fused->result(0));
        if (output_q) {
            output_q->operand(0).set_source(fused->result(0));
            bool committed      = false;
            bool commit_started = false;
            try {
                committed = TryFuseQdq(output_q, block, outputs, *constants, &commit_started);
            } catch (...) {
                // The binder may have erased output_q/fused once commit starts.
                // Never dereference them to pretend a commit failure rolled back.
                if (!commit_started) {
                    output_q->operand(0).set_source(mul->result(0));
                    fused->Erase();
                }
                throw;
            }
            if (!committed) {
                output_q->operand(0).set_source(mul->result(0));
                fused->Erase();
                continue;
            }
        } else {
            ReplaceValueAndOutputs(mul->result(0), fused->result(0), outputs);
        }
        mul->Erase();
        for (auto * op : to_erase) {
            const bool graph_output = outputs && std::any_of(outputs->begin(), outputs->end(),
                                                             [&](::pir::Value v) { return v.defining_op() == op; });
            if (op->use_empty() && !graph_output) {
                op->Erase();
            }
        }
        return true;
    }
    return false;
}

}  // namespace

SEModuleFusionPass::SEModuleFusionPass(bool bind_qdq) : ::pir::Pass("se_module_fusion_pass", 2), bind_qdq_(bind_qdq) {}

void SEModuleFusionPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = ::pir::GraphOutputs(*this);

    auto * constants = ::pir::GraphTensors(*this);
    bool   changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseSEModule(&candidate, block, outputs, constants, bind_qdq_)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateSEModuleFusionPass(bool bind_qdq) {
    return std::make_unique<SEModuleFusionPass>(bind_qdq);
}

}  // namespace pir

REGISTER_IR_PASS(se_module_fusion_pass, pir::SEModuleFusionPass);
