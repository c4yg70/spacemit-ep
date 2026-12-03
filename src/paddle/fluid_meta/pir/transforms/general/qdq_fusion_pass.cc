// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "paddle/common/conv_transpose_quantization.h"
#include "paddle/common/conv_quantization.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using qdq::ValidateQuantization;
using qdq::IsIdentityRoundTrip;
using qdq::WithDtype;
using qdq::IsPerTensorBoundary;
using qdq::InsertQdqBefore;

bool IsOutput(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

bool IsSourceProvenance(std::string_view key) {
    return key == "source_name" || key == "source_domain" || key == "source_opset";
}

}  // namespace

bool EvaluateBias(::pir::Value                bias,
                  const QuantizationContext & constants,
                  ::pir::Value *              direct,
                  std::vector<float> *        folded,
                  bool                        allow_extended_dq) {
    if (!bias) {
        return true;
    }
    if (ValueDtype(bias).isa<::pir::Float32Type>() && constants.IsInitializer(bias)) {
        *direct = bias;
        return true;
    }
    auto *              dq = bias.defining_op();
    std::vector<double> values;
    if (IsNamed(dq, "pd_op.dequantize_linear")) {
        if (dq->num_operands() != 3) {
            return false;
        }
        values      = constants.Read(dq->operand_source(0));
        auto scales = constants.Read(dq->operand_source(1));
        auto zps    = constants.Read(dq->operand_source(2));
        if (values.empty() || scales.empty() || zps.empty()) {
            return false;
        }
        const auto dtype = ValueDtype(dq->operand_source(0));
        const auto scale_dtype = ValueDtype(dq->operand_source(1));
        if ((!dtype.isa<::pir::Int32Type>() && !dtype.isa<::pir::Int8Type>() &&
             !(allow_extended_dq && dtype.isa<::pir::Int16Type>())) ||
            ValueDtype(dq->operand_source(2)) != dtype ||
            (!scale_dtype.isa<::pir::Float32Type>() &&
             !(allow_extended_dq && scale_dtype.isa<::pir::Float16Type>()))) {
            throw std::invalid_argument("bias DQ storage or scale dtype is unsupported by this consumer");
        }
        if ((scales.size() != 1 && scales.size() != values.size()) || scales.size() != zps.size() ||
            ValueDims(bias).size() != 1) {
            throw std::invalid_argument("bias DQ broadcast must be scalar or channel vector");
        }
        const auto quantize_type = paddle::dialect::QuantizationType(dq);
        if (quantize_type == "perblock") {
            return false;
        }
        if (quantize_type == "pertensor" && scales.size() != 1) {
            throw std::invalid_argument("per-tensor bias DQ requires scalar parameters");
        }
        if (quantize_type == "perchannel") {
            const auto axis = paddle::dialect::QuantizationAxis(dq->attributes());
            if (axis != 0 && axis != -1) {
                throw std::invalid_argument("bias DQ axis must select its channel dimension");
            }
        }
        for (size_t i = 0; i < values.size(); ++i) {
            const auto j = scales.size() == 1 ? 0 : i;
            if (!std::isfinite(scales[j]) || scales[j] <= 0) {
                throw std::invalid_argument("invalid bias DQ scale");
            }
            values[i] = (values[i] - zps[j]) * scales[j];
            if (allow_extended_dq && ValueDtype(bias).isa<::pir::Float16Type>()) {
                // Fold the original DQ result before widening the Conv bias.
                values[i] = static_cast<float>(phi::dtype::float16(static_cast<float>(values[i])));
            }
        }
    } else if (ValueDtype(bias).isa<::pir::Float32Type>()) {
        // A real-domain runtime bias already has the required representation.
        // Keep its explicit dependency; never register its current contents as
        // an initializer. Known DQ biases still use the folding path above.
        *direct = bias;
        return true;
    } else if (ValueDtype(bias).isa<::pir::Float16Type>()) {
        values = constants.Read(bias);
    } else if (ValueDtype(bias).isa<::pir::Int32Type>()) {
        throw std::invalid_argument("QDQ bias requires real-domain f32 or an explicit bias dequantize operation");
    } else {
        return false;
    }
    if (values.empty()) {
        return false;
    }
    folded->assign(values.begin(), values.end());
    return true;
}

bool HasPackedMatmulWeight(Value weight, Value zero_point, const QuantizationContext & constants) {
    if (!constants.IsInitializer(weight) || !phi::IsFixedPositiveMatrix(ValueDims(weight))) return false;
    if (!ValueDtype(weight).isa<Int8Type>() || !zero_point || !ValueDtype(zero_point).isa<Int8Type>()) return true;
    // An asymmetric RHS needs row corrections from A in addition to column
    // corrections from B. The unpacked matrix implementation computes both.
    const auto zeros = constants.Read(zero_point);
    return std::all_of(zeros.begin(), zeros.end(), [](double value) { return value == 0; });
}

namespace {

bool IsConv(const Operation * op) {
    return op && (op->name() == "pd_op.conv1d" || op->name() == "pd_op.conv2d" || op->name() == "pd_op.conv2d_expand" || op->name() == "pd_op.conv3d");
}

bool IsConvTranspose(const Operation * op) {
    return IsNamed(op, "pd_op.conv1d_transpose") || IsNamed(op, "pd_op.conv2d_transpose") ||
           IsNamed(op, "pd_op.conv3d_transpose");
}

bool HasQuantizeConsumer(Operation * op) {
    for (auto use = op->result(0).use_begin(); use != op->result(0).use_end(); ++use) {
        if (IsNamed(use->owner(), "pd_op.quantize_linear")) return true;
    }
    return false;
}

bool ConvBoundarySupported(const Operation * boundary, const QuantizationContext & constants, int64_t weight_axis,
                           bool allow_half_scale = false, bool allow_division_dtype = false) {
    if (!boundary || boundary->num_operands() != 3 || boundary->num_results() != 1) return false;
    const bool quantize = boundary->name() == "pd_op.quantize_linear";
    if (!quantize && boundary->name() != "pd_op.dequantize_linear") return false;
    const auto integer = quantize ? boundary->result(0) : boundary->operand_source(0);
    if (!integer || !boundary->operand_source(1) || !boundary->operand_source(2) ||
        !ValueDtype(integer).isa<Int8Type>() ||
        (!ValueDtype(boundary->operand_source(1)).isa<Float32Type>() &&
         !(allow_half_scale && ValueDtype(boundary->operand_source(1)).isa<Float16Type>())) ||
        !ValueDtype(boundary->operand_source(2)).isa<Int8Type>()) return false;
    for (const auto & attr : boundary->attributes()) {
        const auto & key = attr.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || key == "quantize_type" ||
            key == "axis" || key == "quant_axis" || key == "dtype") continue;
        if (key == "quantize_dtype" && quantize && allow_division_dtype) {
            const auto dtype = attr.second.dyn_cast<StrAttribute>();
            if (dtype && (dtype.AsString() == "float16" || dtype.AsString() == "float32")) continue;
        }
        if (key == "block_size") {
            const auto i64 = attr.second.dyn_cast<Int64Attribute>();
            const auto i32 = attr.second.dyn_cast<Int32Attribute>();
            if ((i64 && i64.data() == 0) || (i32 && i32.data() == 0)) continue;
        }
        return false;
    }
    for (uint32_t slot : { 1u, 2u }) if (!constants.IsInitializer(boundary->operand_source(slot))) return false;
    const auto scales = constants.Read(boundary->operand_source(1));
    const auto zps = constants.Read(boundary->operand_source(2));
    const auto shape = ValueDims(boundary->operand_source(1));
    if (scales.empty() || scales.size() != zps.size() || shape != ValueDims(boundary->operand_source(2)) ||
        std::any_of(scales.begin(), scales.end(), [](double v) { return !std::isfinite(v) || v <= 0; })) return false;
    const auto mode = paddle::dialect::QuantizationType(boundary);
    if (mode == "pertensor") return scales.size() == 1 && (shape.empty() || shape == std::vector<int64_t>{1});
    if (weight_axis < 0 || mode != "perchannel" || shape.size() != 1) return false;
    const auto dims = ValueDims(integer);
    auto axis = paddle::dialect::QuantizationAxis(boundary->attributes());
    if (axis < 0) axis += dims.size();
    return axis == weight_axis && axis < static_cast<int64_t>(dims.size()) && dims[axis] == static_cast<int64_t>(scales.size());
}

bool HasNonzeroWeightZeroPoint(const Operation * dq, const QuantizationContext & constants) {
    if (!dq || dq->num_operands() != 3) return false;
    const auto zeros = constants.Read(dq->operand_source(2));
    return std::any_of(zeros.begin(), zeros.end(), [](double z) { return z != 0; });
}

// Eliminating a DQ must preserve its real operand values. Check all possible
// activation codes and only the codes present in each immutable weight channel.
bool DecodesPreserveRealValues(const Operation * xdq, const Operation * wdq,
                               const QuantizationContext & constants, size_t weight_axis) {
    const bool half = ValueDtype(xdq->result(0)).isa<Float16Type>();
    const auto exact = [half](float value) {
        return std::isfinite(value) && (!half || static_cast<float>(phi::dtype::float16(value)) == value);
    };
    const float xs = constants.Read(xdq->operand_source(1)).front();
    const int xz = static_cast<int>(constants.Read(xdq->operand_source(2)).front());
    const auto scales = constants.Read(wdq->operand_source(1));
    if (half) {
        for (int code = -128; code <= 127; ++code) {
            if (!exact((code - xz) * xs)) return false;
        }
    } else {
        if (!std::isfinite(std::max(128 + xz, 127 - xz) * xs)) return false;
        // In the usual FP32 range every signed weight decodes to a finite
        // value, independent of the (potentially large) initializer payload.
        if (std::all_of(scales.begin(), scales.end(), [](double s) { return std::isfinite(128.f * float(s)); })) return true;
    }
    const auto weight = wdq->operand_source(0);
    const auto dims = ValueDims(weight);
    const auto weights = constants.Read(weight);
    if (weights.empty()) return false;
    size_t inner = 1;
    for (size_t axis = weight_axis + 1; axis < dims.size(); ++axis) inner *= dims[axis];
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto channel = scales.size() == 1 ? 0 : (i / inner) % scales.size();
        if (!exact(static_cast<float>(weights[i]) * static_cast<float>(scales[channel]))) return false;
    }
    return true;
}

bool ValidateConvTransposeQdq(const Operation * compute, const Operation * q, const QuantizationContext & constants) {
    if (!IsConvTranspose(compute) || compute->num_operands() != 9 || compute->num_results() != 1 ||
        !compute->operand_source(0) || !compute->operand_source(1)) return false;
    const auto real = ValueDtype(compute->result(0));
    if (!real.isa<Float32Type>() && (q || !real.isa<Float16Type>())) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (compute->operand_source(slot)) return false;
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }

    auto * xdq = compute->operand_source(0).defining_op();
    auto * wdq = compute->operand_source(1).defining_op();
    if (!IsNamed(xdq, "pd_op.dequantize_linear") || !IsNamed(wdq, "pd_op.dequantize_linear") ||
        !ConvBoundarySupported(wdq, constants, 1, !q) || !constants.IsInitializer(wdq->operand_source(0)) ||
        HasNonzeroWeightZeroPoint(wdq, constants) ||
        ValueDtype(wdq->result(0)) != real || ValueDtype(xdq->result(0)) != real) return false;
    if (q) {
        if (!IsPerTensorBoundary(const_cast<Operation *>(q), constants) || !IsPerTensorBoundary(xdq, constants)) return false;
    } else if (!ConvBoundarySupported(xdq, constants, -1, true)) return false;

    const auto dims = ValueDims(wdq->operand_source(0));
    const auto out = ValueDims(compute->result(0));
    if (dims.size() < 3 || dims.size() > 5 || out.size() != dims.size() ||
        ValueDims(xdq->operand_source(0)) != ValueDims(xdq->result(0)) || dims != ValueDims(wdq->result(0))) return false;
    if (const auto bias = compute->operand_source(2)) {
        if (ValueDims(bias) != std::vector<int64_t>{out.back()} ||
            (!ValueDtype(bias).isa<Float32Type>() && !ValueDtype(bias).isa<Float16Type>())) return false;
    }
    const auto xs = constants.Read(xdq->operand_source(1));
    const auto ws = constants.Read(wdq->operand_source(1));
    const auto ys = q ? constants.Read(q->operand_source(1)) : std::vector<double>{1.0};
    if (!::common::conv_transpose::QuantizedScaleSafe(xs, ws, ys)) return false;
    const std::vector<int64_t> unit(dims.size() - 2, 1);
    const auto strides = ReadIntegerArrayAttr(compute->attribute("strides"));
    const auto dilations = ReadIntegerArrayAttr(compute->attribute("dilations"));
    const auto groups = ReadIntegerAttr(compute->attribute("groups"));
    if ((compute->HasAttribute("strides") && !strides) || (compute->HasAttribute("dilations") && !dilations) ||
        (compute->HasAttribute("groups") && !groups)) return false;
    return ::common::conv_transpose::Int32AccumulationSafe(
               constants.Read(wdq->operand_source(0)), dims, groups.value_or(1), strides.value_or(unit),
               dilations.value_or(unit), constants.Read(xdq->operand_source(2)).front()) &&
           (q || DecodesPreserveRealValues(xdq, wdq, constants, 1));
}

bool ValidateConvQdq(const Operation * compute, const Operation * q, const QuantizationContext & constants,
                     bool default_consumer) {
    if (!IsConv(compute) || compute->num_operands() != 9 || compute->num_results() != 1) return false;
    const auto real_dtype = ValueDtype(compute->result(0));
    if (!real_dtype.isa<Float32Type>() && !real_dtype.isa<Float16Type>()) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (compute->operand_source(slot)) return false;
    const auto precision = compute->attribute<StrAttribute>("precision");
    if (precision && precision.AsString() != "float") return false;
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }
    const auto rank = compute->name() == "pd_op.conv1d" ? 3u : compute->name() == "pd_op.conv3d" ? 5u : 4u;
    for (uint32_t slot : { 0u, 1u }) {
        const auto input = compute->operand_source(slot);
        const auto * dq = input ? input.defining_op() : nullptr;
        if (!ConvBoundarySupported(dq, constants, slot == 1 ? 0 : -1, default_consumer && !q) || ValueDtype(input) != real_dtype ||
            ValueDims(input).size() != rank || ValueDims(input) != ValueDims(dq->operand_source(0))) return false;
        if (slot == 1 && (HasNonzeroWeightZeroPoint(dq, constants) || !constants.IsInitializer(dq->operand_source(0)) ||
                          constants.Read(dq->operand_source(0)).empty()))
            return false;
    }
    const auto xdims = ValueDims(compute->operand_source(0));
    const auto wdims = ValueDims(compute->operand_source(1));
    const auto format = compute->attribute<StrAttribute>("data_format");
    const std::string first[] = {"NCW", "NCHW", "NCDHW"}, last[] = {"NWC", "NHWC", "NDHWC"};
    if (!format || (format.AsString() != first[rank - 3] && format.AsString() != last[rank - 3])) return false;
    int64_t groups = 1;
    if (const auto attr = compute->attribute("groups")) {
        if (const auto i = attr.dyn_cast<Int64Attribute>()) groups = i.data();
        else if (const auto i = attr.dyn_cast<Int32Attribute>()) groups = i.data();
        else return false;
    }
    const auto channels = xdims[format.AsString() == first[rank - 3] ? 1 : rank - 1];
    if (groups <= 0 || wdims[0] % groups != 0 ||
        std::any_of(wdims.begin(), wdims.end(), [](int64_t d) { return d <= 0; }) ||
        (channels >= 0 && (channels % groups != 0 || channels / groups != wdims[1]))) return false;
    auto geometry = [&](const char * key, bool padding) {
        const auto array = compute->attribute<ArrayAttribute>(key);
        if (!array || (array.size() != rank - 2 && (!padding || array.size() != 2 * (rank - 2)))) return false;
        for (const auto attr : array.AsVector()) {
            const auto i64 = attr.dyn_cast<Int64Attribute>();
            const auto i32 = attr.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            if ((i64 ? i64.data() : i32.data()) < (padding ? 0 : 1)) return false;
        }
        return true;
    };
    if (!geometry("strides", false) || !geometry("dilations", false) || !geometry("paddings", true)) return false;
    // The selected kernels accumulate centered i8 products into signed i32.
    int64_t reduction = 1;
    constexpr int64_t max_reduction = std::numeric_limits<int32_t>::max() / (255 * 255);
    for (size_t axis = 1; axis < wdims.size(); ++axis) {
        if (wdims[axis] > max_reduction / reduction) return false;
        reduction *= wdims[axis];
    }
    if (q && (!ConvBoundarySupported(q, constants, -1) || !real_dtype.isa<Float32Type>() ||
              q->operand_source(0) != compute->result(0) || ValueDims(q->result(0)) != ValueDims(compute->result(0)))) return false;
    const auto * xdq = compute->operand_source(0).defining_op();
    const auto * wdq = compute->operand_source(1).defining_op();
    if (!q && !DecodesPreserveRealValues(xdq, wdq, constants, 0)) return false;
    const float xs = constants.Read(xdq->operand_source(1))[0];
    const float ys = q ? constants.Read(q->operand_source(1))[0] : 1.0f;
    for (double weight_scale : constants.Read(wdq->operand_source(1))) {
        const float combined = xs * static_cast<float>(weight_scale) / ys;
        if (!std::isfinite(combined) || combined <= 0) return false;
    }
    std::vector<double> real_bias(wdims[0], 0);
    const auto bias = compute->operand_source(2);
    if (bias) {
        if (ValueDims(bias) != std::vector<int64_t>{ ValueDims(compute->operand_source(1))[0] }) return false;
        if (!q && default_consumer) return ValueDtype(bias).isa<Float32Type>() || ValueDtype(bias).isa<Float16Type>();
        const auto * dq = bias.defining_op();
        if (!constants.IsInitializer(bias)) {
            if (!dq || dq->name() != "pd_op.dequantize_linear" || dq->num_operands() != 3) return false;
            for (uint32_t slot = 0; slot < 3; ++slot) if (!constants.IsInitializer(dq->operand_source(slot))) return false;
        }
        Value direct;
        std::vector<float> folded;
        if (!EvaluateBias(bias, constants, &direct, &folded)) return false;
        real_bias = direct ? constants.Read(direct) : std::vector<double>(folded.begin(), folded.end());
        if (real_bias.empty() || std::any_of(real_bias.begin(), real_bias.end(), [ys](double value) {
                return !std::isfinite(static_cast<float>(value) / ys);
            })) return false;
    }
    if (q) {
        const auto weights = constants.Read(wdq->operand_source(0));
        const auto weight_scales = constants.Read(wdq->operand_source(1));
        const auto weight_zeros = constants.Read(wdq->operand_source(2));
        const auto xzero = static_cast<int32_t>(constants.Read(xdq->operand_source(2))[0]);
        const auto yzero = static_cast<int32_t>(constants.Read(q->operand_source(2))[0]);
        for (int64_t channel = 0; channel < wdims[0]; ++channel) {
            const size_t encoding = weight_scales.size() == 1 ? 0 : channel;
            int64_t raw_l1 = 0, centered_sum = 0;
            const auto weight_zero = static_cast<int32_t>(weight_zeros[encoding]);
            for (int64_t i = 0; i < reduction; ++i) {
                const auto weight = static_cast<int32_t>(weights[channel * reduction + i]);
                raw_l1 += std::abs(weight);
                centered_sum += weight - weight_zero;
            }
            const float scale = xs * static_cast<float>(weight_scales[encoding]) / ys;
            const float bias = static_cast<float>(real_bias[channel]) / ys;
            if (!::common::conv_quantization::Int32RequantizationSafe(
                    raw_l1, centered_sum, reduction, xzero, weight_zero, scale, bias, yzero)) return false;
        }
    }
    return true;
}

bool TryFuseConv(Operation * compute, Operation * q, Block & block, std::vector<Value> * outputs,
                 QuantizationContext & constants, std::vector<Value> * initializers, bool default_consumer = false) {
    if (!SupportsConvQdq(compute, q, constants, default_consumer)) return false;
    if (q && (compute->result(0).use_count() != 1 || IsOutput(compute->result(0), outputs))) return false;
    std::vector<Value> operands(9);
    const auto bias = compute->operand_source(2);
    std::vector<float> folded;
    if (default_consumer && !q) {
        // No output quantizer rescales this bias. Preserve the real operand,
        // including the rounding of an explicit DQ and runtime dependencies.
        operands[2] = bias;
    } else if (!EvaluateBias(bias, constants, &operands[2], &folded, !q)) {
        return false;
    }
    if (!initializers && (!folded.empty() ||
        ValueDtype(compute->operand_source(0).defining_op()->operand_source(1)).isa<Float16Type>() ||
        ValueDtype(compute->operand_source(1).defining_op()->operand_source(1)).isa<Float16Type>())) return false;

    // Commit only after both encodings, the accumulator bound and bias are valid.
    // Keep runtime real bias as an SSA dependency. Widening a half bias preserves
    // any rounding in its producer before the F32 finalizer consumes it.
    if (!folded.empty()) {
        operands[2] = constants.RegisterF32(&block, initializers, ValueDims(bias), folded);
    } else if (operands[2] && ValueDtype(operands[2]).isa<Float16Type>()) {
        operands[2] = CreateOpBefore(compute, block, "pd_op.cast", {operands[2]},
            {{"dtype", paddle::dialect::DataTypeAttribute::get(compute->ir_context(), phi::DataType::FLOAT32)}},
            WithDtype(operands[2], Float32Type::get(compute->ir_context())))->result(0);
    }
    auto attrs = compute->attributes();
    for (uint32_t slot : { 0u, 1u }) {
        const auto * dq = compute->operand_source(slot).defining_op();
        operands[slot] = dq->operand_source(0);
        auto scale = dq->operand_source(1);
        if (ValueDtype(scale).isa<Float16Type>()) {
            const auto values = constants.Read(scale);
            scale = constants.RegisterF32(&block, initializers, ValueDims(scale), {values.begin(), values.end()});
        }
        operands[3 + slot * 2] = scale;
        operands[4 + slot * 2] = dq->operand_source(2);
        const auto suffix = std::to_string(slot);
        const auto mode = paddle::dialect::QuantizationType(dq);
        attrs["quantize_type_" + suffix] = StrAttribute::get(compute->ir_context(), mode);
        if (mode == "perchannel") attrs["quant_axis_" + suffix] = Int64Attribute::get(compute->ir_context(), IsConvTranspose(compute) ? 1 : 0);
        else attrs.erase("quant_axis_" + suffix);
    }
    attrs["precision"] = StrAttribute::get(compute->ir_context(), "int8");
    attrs.erase("out_dtype");
    attrs.erase("quantize_type_out");
    attrs.erase("quant_axis_out");
    if (q) {
        operands[7] = q->operand_source(1);
        operands[8] = q->operand_source(2);
        attrs["quantize_type_out"] = StrAttribute::get(compute->ir_context(), "pertensor");
    } else {
        attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(compute->ir_context(),
            ValueDtype(compute->result(0)).isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32);
    }
    const auto result = (q ? q : compute)->result(0);
    auto * fused = CreateOpBefore(q ? q : compute, block, compute->name(), operands, attrs, result.type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(result, fused->result(0), outputs);
    if (q) q->Erase();
    compute->Erase();
    return true;
}

// Authorized dense-bias approximation: remove the private pre-bias rounding,
// then let the ordinary binder select the Add's final output encoding.
bool TryFoldSingleMatmulBias(Operation * q, Block & block, std::vector<Value> * outputs,
                            QuantizationContext & constants, std::vector<Value> * initializers) {
    auto ordinary_boundary = [](Operation * op) {
        if (!op || op->num_operands() != 3 || op->num_results() != 1 || !op->operand_source(0) ||
            ValueDims(op->operand_source(0)) != ValueDims(op->result(0))) return false;
        const auto real = IsNamed(op, "pd_op.quantize_linear") ? op->operand_source(0) : op->result(0);
        if (!ValueDtype(real).isa<Float32Type>()) return false;
        for (const auto & item : op->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            if (key == "quantize_type" && item.second.isa<StrAttribute>()) continue;
            if (key == "axis" || key == "quant_axis" || key == "block_size") {
                const auto i64 = item.second.dyn_cast<Int64Attribute>();
                const auto i32 = item.second.dyn_cast<Int32Attribute>();
                if (!i64 && !i32) return false;
                const auto value = i64 ? i64.data() : i32.data();
                const auto rank = static_cast<int64_t>(ValueDims(real).size());
                if (key == "block_size" ? value != 0 : (value < -rank || value >= rank)) return false;
                continue;
            }
            return false;
        }
        return true;
    };
    if (!IsNamed(q, "pd_op.quantize_linear") || !ordinary_boundary(q) || !IsPerTensorBoundary(q, constants)) return false;
    auto * add = q->operand_source(0).defining_op();
    if (!IsNamed(add, "pd_op.add") || add->num_operands() < 2 || add->num_results() != 1 ||
        !static_tensor::Private(add->result(0), outputs) || !ValueDtype(add->result(0)).isa<Float32Type>()) return false;
    auto plain = [](Operation * op, uint32_t count, bool matrix) {
        for (uint32_t i = count; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
        for (const auto & item : op->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            if (key == "precision" && item.second.isa<StrAttribute>() &&
                item.second.dyn_cast<StrAttribute>().AsString() == "float") continue;
            if (matrix && (key == "transA" || key == "transB") && item.second.isa<BoolAttribute>() &&
                (key != "transA" || !item.second.dyn_cast<BoolAttribute>().data())) continue;
            if (matrix && (key == "alpha" || key == "beta") && item.second.isa<FloatAttribute>() &&
                item.second.dyn_cast<FloatAttribute>().data() == 1.0f) continue;
            return false;
        }
        return true;
    };
    if (!plain(add, 2, false)) return false;
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        if (IsNamed(use->owner(), "pd_op.dequantize_linear") &&
            !EncodingMatches(q, use->owner(), q->result(0), &constants)) return false;
    }
    for (uint32_t side = 0; side < 2; ++side) {
        auto * dq = add->operand_source(side).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !ordinary_boundary(dq) || !IsPerTensorBoundary(dq, constants) ||
            !static_tensor::Private(dq->result(0), outputs)) continue;
        auto * inner_q = dq->operand_source(0).defining_op();
        if (!IsNamed(inner_q, "pd_op.quantize_linear") || !ordinary_boundary(inner_q) || !IsPerTensorBoundary(inner_q, constants) ||
            !EncodingMatches(inner_q, dq, inner_q->result(0), &constants) ||
            !static_tensor::Private(inner_q->result(0), outputs)) continue;
        auto * mm = inner_q->operand_source(0).defining_op();
        if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 3 || mm->num_results() != 1 ||
            mm->operand_source(2) || !plain(mm, 3, true) || !static_tensor::Private(mm->result(0), outputs)) continue;
        const auto a = ValueDims(mm->operand_source(0)), w = ValueDims(mm->operand_source(1));
        const auto y = ValueDims(mm->result(0));
        const auto trans = mm->attribute("transB");
        const bool trans_b = trans && trans.dyn_cast<BoolAttribute>().data();
        int64_t count;
        if (a.size() < 2 || w.size() != 2 || y.size() != a.size() ||
            !static_tensor::Product(a, &count) || !static_tensor::Product(w, &count) ||
            !static_tensor::Product(y, &count) || a.back() != w[trans_b ? 1 : 0] ||
            y.back() != w[trans_b ? 0 : 1] || !std::equal(a.begin(), a.end()-1, y.begin()) ||
            ValueDims(add->result(0)) != y || ValueDims(dq->result(0)) != y ||
            ValueDims(inner_q->result(0)) != y || ValueDims(q->result(0)) != y) continue;
        auto * lhs = mm->operand_source(0).defining_op();
        auto * rhs = mm->operand_source(1).defining_op();
        if (!IsNamed(lhs, "pd_op.dequantize_linear") || !IsNamed(rhs, "pd_op.dequantize_linear") ||
            !ordinary_boundary(lhs) || !ordinary_boundary(rhs) ||
            !HasPackedMatmulWeight(rhs->operand_source(0), rhs->operand_source(2), constants) ||
            !IsPerTensorBoundary(lhs, constants) || !ValidateQuantization(rhs, constants, trans_b ? 0 : 1, true)) continue;
        if (!ValueDtype(mm->result(0)).isa<Float32Type>() || !ValueDtype(lhs->result(0)).isa<Float32Type>() ||
            !ValueDtype(rhs->result(0)).isa<Float32Type>() || !ValueDtype(dq->result(0)).isa<Float32Type>()) continue;
        const auto bias = add->operand_source(1-side);
        if (ValueDims(bias) != std::vector<int64_t>{y.back()} || !ValueDtype(bias).isa<Float32Type>()) continue;
        auto * bias_dq = bias.defining_op();
        if (!constants.IsInitializer(bias) &&
            (!IsNamed(bias_dq, "pd_op.dequantize_linear") || !ordinary_boundary(bias_dq) ||
             !constants.IsInitializer(bias_dq->operand_source(0)) ||
             !ValueDtype(bias_dq->operand_source(0)).isa<Int8Type>())) continue;
        Value direct;
        std::vector<float> folded;
        if (!EvaluateBias(bias, constants, &direct, &folded) ||
            std::any_of(folded.begin(), folded.end(), [](float v) { return !std::isfinite(v); })) continue;
        // All graph and constant validation precedes this commit point.
        if (!folded.empty()) direct = constants.RegisterF32(&block, initializers, ValueDims(bias), folded);
        auto operands = mm->operands_source();
        operands[2] = direct;
        auto * fused = CreateOpBefore(add, block, mm->name(), operands, mm->attributes(), mm->result(0).type());
    CopySourceProvenance(mm->result(0), fused->result(0));
        ReplaceValueAndOutputs(add->result(0), fused->result(0), outputs);
        add->Erase();
        dq->Erase();
        inner_q->Erase();
        mm->Erase();
        return true;
    }
    return false;
}

// Only arithmetic producers can choose a new output encoding. Views and max
// pooling preserve existing integer codes and cannot absorb a conversion.
bool HasConfigurableOutputEncoding(::pir::Operation * op) {
    if (!op || op->num_results() != 1 || op->HasAttribute("quantize_dtype") ||
        !paddle::dialect::QuantizationOperandCount(op->name())) return false;
    if (paddle::dialect::IsLocalMaxPool(op->name()) || op->name() == "pd_op.poolnd_global_max") return false;
    const auto kind = op->name();
    if ((::common::pointwise_quantization::DefaultUnaryKind(kind) ||
         ::common::pointwise_quantization::DefaultBinaryKind(kind)) &&
        !::common::pointwise_quantization::TileCompilerUnaryKind(kind) &&
        !::common::pointwise_quantization::TileCompilerBinaryKind(kind)) return false;
    if (const auto activation = op->attribute("activation")) {
        const auto value = activation.dyn_cast<::pir::StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }
    // LayerNorm binding preserves its original Q map; producer retargeting
    // is not part of the frontend-only quantized LayerNorm contract.
    return !paddle::dialect::IsExtendedNormalization(op->name()) && op->name() != "pd_op.subtract" && op->name() != "pd_op.divide" && op->name() != "pd_op.layer_norm" &&
           op->name() != "pd_op.conv1d_transpose" && op->name() != "pd_op.conv2d_transpose" && op->name() != "pd_op.conv3d_transpose";
}

::pir::Operation * ExclusiveConcatProducer(::pir::Value input,
                                           const std::vector<::pir::Value> * outputs,
                                           const QuantizationContext & constants) {
    auto * dq = input.defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
        input.use_count() != 1 || IsOutput(input, outputs)) return {};
    const auto integer = dq->operand_source(0);
    auto * producer = integer.defining_op();
    if (!producer || producer->num_results() != 1 || integer.use_count() != 1 || IsOutput(integer, outputs)) return {};
    const bool quantize = IsNamed(producer, "pd_op.quantize_linear");
    if (quantize) {
        if (!IsPerTensorBoundary(producer, constants) || !EncodingMatches(producer, dq, integer, &constants)) return {};
        const auto real = producer->operand_source(0);
        if (!HasConfigurableOutputEncoding(real.defining_op()) || real.use_count() != 1 || IsOutput(real, outputs)) return {};
    } else {
        const auto count = paddle::dialect::QuantizationOperandCount(producer->name());
        if (!HasConfigurableOutputEncoding(producer) || producer->num_operands() != count ||
            !ValueDtype(integer).isa<::pir::Int8Type>()) return {};
        const auto precision = producer->attribute("precision").dyn_cast<::pir::StrAttribute>();
        const auto encoding = producer->attribute("quantize_type_out").dyn_cast<::pir::StrAttribute>();
        if (!precision || precision.AsString() != "int8" || !encoding || encoding.AsString() != "pertensor" ||
            !SameParameter(producer->operand_source(count - 2), dq->operand_source(1), &constants) ||
            !SameParameter(producer->operand_source(count - 1), dq->operand_source(2), &constants)) return {};
    }
    return producer;
}

::pir::Value RetargetConcatInput(::pir::Value input,
                                 ::pir::Operation * producer,
                                 ::pir::Operation * canonical,
                                 ::pir::Block & block) {
    const bool quantize = IsNamed(producer, "pd_op.quantize_linear");
    std::vector<::pir::Value> operands;
    for (size_t i = 0; i < producer->num_operands(); ++i) operands.push_back(producer->operand_source(i));
    operands[operands.size() - 2] = canonical->operand_source(1);
    operands.back() = canonical->operand_source(2);
    auto attrs = quantize ? canonical->attributes() : producer->attributes();
    if (!quantize) {
        attrs["quantize_type_out"] = ::pir::StrAttribute::get(producer->ir_context(), "pertensor");
        attrs.erase("quant_axis_out");
    }
    // This deliberately removes an intermediate rounding/saturation boundary.
    // Clone after the canonical parameters, never relabel existing bytes or
    // mutate initializers that may also describe another branch.
    auto * replacement = CreateOpBefore(canonical, block, producer->name(), operands, attrs, producer->result(0).type());
    auto * real = CreateOpBefore(canonical, block, "pd_op.dequantize_linear",
                                  {replacement->result(0), canonical->operand_source(1), canonical->operand_source(2)},
                                  canonical->attributes(), input.type());
    return real->result(0);
}

bool TryLegalizeConcat(::pir::Operation * concat,
                       ::pir::Block & block,
                       const std::vector<::pir::Value> * outputs,
                       const QuantizationContext & constants) {
    if (!IsNamed(concat, "pd_op.concat") || concat->num_results() != 1 || !concat->num_operands() ||
        !ValueDtype(concat->result(0)).isa<::pir::Float32Type>() || IsOutput(concat->result(0), outputs)) {
        return false;
    }
    // Choose the earliest output Q: its parameters dominate the newly placed
    // conversions and concat, even when produced after the original concat.
    ::pir::Operation * canonical = nullptr;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.quantize_linear") && candidate.num_operands() == 3 &&
            candidate.operand_source(0) == concat->result(0)) {
            canonical = &candidate;
            break;
        }
    }
    if (!IsPerTensorBoundary(canonical, constants) || !IsIdentityRoundTrip(canonical, constants)) {
        return false;
    }
    // Moving output quantization onto each concat input preserves only this
    // quantized observation. A real fanout or another encoding retains the
    // original graph rather than changing an observable floating-point value.
    for (auto use = concat->result(0).use_begin(); use != concat->result(0).use_end(); ++use) {
        auto * q = use->owner();
        if (!IsNamed(q, "pd_op.quantize_linear") || !IsPerTensorBoundary(q, constants) ||
            q->operand_source(0) != concat->result(0) || !EncodingMatches(q, canonical, q->result(0), &constants)) {
            return false;
        }
    }
    std::vector<::pir::Value> inputs;
    std::vector<bool> needs_conversion;
    std::vector<::pir::Operation *> producers;
    bool changed = false;
    for (size_t i = 0; i < concat->num_operands(); ++i) {
        const auto input = concat->operand_source(i);
        if (!ValueDtype(input).isa<::pir::Float32Type>()) return false;
        auto * dq = input.defining_op();
        const bool matches = IsNamed(dq, "pd_op.dequantize_linear") && IsPerTensorBoundary(dq, constants) &&
                             EncodingMatches(dq, canonical, dq->operand_source(0), &constants);
        inputs.push_back(input);
        needs_conversion.push_back(!matches);
        producers.push_back(matches ? nullptr : ExclusiveConcatProducer(input, outputs, constants));
        changed |= !matches;
    }
    if (!changed) return false;
    std::vector<::pir::Operation *> obsolete;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!needs_conversion[i]) continue;
        if (producers[i]) {
            obsolete.push_back(inputs[i].defining_op());
            obsolete.push_back(producers[i]);
            inputs[i] = RetargetConcatInput(inputs[i], producers[i], canonical, block);
        } else {
            inputs[i] = InsertQdqBefore(canonical, block, inputs[i], canonical);
        }
    }
    auto * legalized = CreateOpBefore(canonical, block, concat->name(), inputs, concat->attributes(), concat->result(0).type());
    concat->result(0).ReplaceAllUsesWith(legalized->result(0));
    concat->Erase();
    for (auto * old : obsolete) old->Erase();
    return true;
}

bool TryLegalizeSplit(::pir::Operation * split,
                      ::pir::Block & block,
                      const QuantizationContext & constants) {
    if (!IsNamed(split, "pd_op.split") || !split->num_operands() || !split->num_results()) return false;
    auto * dq = split->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
        !ValueDtype(dq->result(0)).isa<::pir::Float32Type>() || !IsIdentityRoundTrip(dq, constants)) {
        return false;
    }
    std::vector<::pir::Operation *> quantizes;
    for (size_t i = 0; i < split->num_results(); ++i) {
        const auto result = split->result(i);
        if (!ValueDtype(result).isa<::pir::Float32Type>()) return false;
        for (auto use = result.use_begin(); use != result.use_end(); ++use) {
            auto * q = use->owner();
            if (IsNamed(q, "pd_op.quantize_linear") && IsPerTensorBoundary(q, constants) &&
                q->operand_source(0) == result && !EncodingMatches(q, dq, dq->operand_source(0), &constants)) {
                quantizes.push_back(q);
            }
        }
    }
    for (auto * q : quantizes) {
        q->operand(0).set_source(InsertQdqBefore(q, block, q->operand_source(0), dq));
    }
    return !quantizes.empty();
}

bool EvaluateSeWeight(::pir::Operation *                 dq,
                      const QuantizationContext &        constants,
                      std::vector<phi::dtype::float16> * folded) {
    const auto values = constants.Read(dq->operand_source(0));
    const auto scales = constants.Read(dq->operand_source(1));
    const auto zps    = constants.Read(dq->operand_source(2));
    if (values.empty() || scales.empty() || zps.empty()) {
        return false;
    }
    const auto dims = ValueDims(dq->operand_source(0));
    if (dims.size() != 4 || dims[0] <= 0 || values.size() % dims[0] != 0) {
        throw std::invalid_argument("SE weight must have a static logical output-channel axis");
    }
    const size_t channel_size = values.size() / dims[0];
    folded->reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t channel = scales.size() == 1 ? 0 : i / channel_size;
        const float  real =
            (static_cast<float>(values[i]) - static_cast<float>(zps[channel])) * static_cast<float>(scales[channel]);
        phi::dtype::float16 value(real);
        if (!std::isfinite(static_cast<float>(value))) {
            throw std::invalid_argument("SE dequantized weight must be finite in fp16");
        }
        folded->push_back(value);
    }
    return true;
}

bool ValidateSeGateEncoding(::pir::Operation * se, const QuantizationContext & constants) {
    const auto scale = se->operand_source(7);
    const auto zp    = se->operand_source(8);
    if (!scale || !zp) {
        return false;
    }
    if (!ValueDtype(scale).isa<::pir::Float32Type>() || !ValueDtype(zp).isa<::pir::Int8Type>()) {
        throw std::invalid_argument("SE sigmoid encoding requires f32 scale and i8 zero point");
    }
    const auto scales = constants.Read(scale);
    const auto zps    = constants.Read(zp);
    if (scales.empty() || zps.empty()) {
        return false;
    }
    if (scales.size() != 1 || zps.size() != 1 || !std::isfinite(scales[0]) || scales[0] <= 0) {
        throw std::invalid_argument("SE sigmoid encoding must be per-tensor with a finite positive scale");
    }
    return true;
}

// Collapse an int8 -> f32 -> int8 boundary into one pd_op.requantize_linear.
// Both halves must be ordinary per-tensor boundaries with readable scalar
// parameters, and the real-valued middle must not be observable (a graph
// output), because the rewrite removes it. A DQ with other real consumers
// stays; only the consuming Q is replaced, so one shared DQ feeding several
// target encodings becomes one requantize per edge.
bool TryFuseRequantize(::pir::Operation *          q,
                       ::pir::Block &              block,
                       std::vector<::pir::Value> * outputs,
                       const QuantizationContext & constants) {
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3 || q->num_results() != 1) {
        return false;
    }
    auto * dq = q->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || dq->num_results() != 1) {
        return false;
    }
    // The requant kernel models f32 DQ/Q arithmetic, not an intervening
    // half rounding stage introduced by a closed precision-adjusted region.
    if (!IsPerTensorBoundary(dq, constants) || !IsPerTensorBoundary(q, constants) ||
        !ValueDtype(dq->result(0)).isa<Float32Type>()) {
        return false;
    }
    if (IsOutput(dq->result(0), outputs)) {
        return false;
    }
    if (EncodingMatches(q, dq, q->result(0), &constants) &&
        dq->operand_source(0).type() == q->result(0).type() &&
        ValueDtype(dq->result(0)).isa<Float32Type>() && IsIdentityRoundTrip(dq, constants)) {
        ReplaceValueAndOutputs(q->result(0), dq->operand_source(0), outputs);
        q->Erase();
        return true;
    }
    // The complete per-tensor map lives on the one operator: the replaced DQ->Q
    // pair contributes (in_scale, in_zp) and (out_scale, out_zp). The kernel
    // applies it in a single pass over the integer bytes, so the f32
    // intermediate never exists; the per-implementation arithmetic is
    // documented in doc/tile_compiler/spe_kernel.md.
    auto * requantize = CreateOpBefore(q, block, "pd_op.requantize_linear",
                                       { dq->operand_source(0), dq->operand_source(1), dq->operand_source(2),
                                         q->operand_source(1), q->operand_source(2) },
                                       {}, q->result(0).type());
    ReplaceValueAndOutputs(q->result(0), requantize->result(0), outputs);
    q->Erase();
    // The DQ is left for DCE: it may still have real-domain consumers.
    return true;
}

// Default owns this FP16-intermediate contract. Auxiliary real outputs are
// observable semantics, so leave their original floating normalization intact.
bool TryFuseExtendedNormalization(Operation * compute, Operation * q, Block & block,
                                  std::vector<Value> * outputs, QuantizationContext & constants,
                                  std::vector<Value> * initializers) {
    if (!initializers || !compute || !paddle::dialect::IsExtendedNormalization(compute->name()) ||
        compute->num_results() == 0 || compute->result(0).use_count() != 1 || IsOutput(compute->result(0), outputs)) return false;
    for (uint32_t i = 1; i < compute->num_results(); ++i) {
        if (compute->result(i).use_count() || IsOutput(compute->result(i), outputs)) return false;
    }
    const auto floating = [] (Type t) { return t.isa<Float32Type>() || t.isa<Float16Type>(); };
    if (!floating(ValueDtype(compute->result(0)))) return false;
    const auto boundary = [&](Operation * op, bool quantize) {
        if (!op || op->num_operands() != 3 || op->num_results() != 1 ||
            !IsNamed(op, quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear")) return false;
        const auto integer = quantize ? op->result(0) : op->operand_source(0);
        if (!ValueDtype(integer).isa<Int8Type>() || !ValueDtype(op->operand_source(2)).isa<Int8Type>() ||
            !floating(ValueDtype(op->operand_source(1))) || paddle::dialect::QuantizationType(op) != "pertensor" ||
            !constants.IsInitializer(op->operand_source(1)) || !constants.IsInitializer(op->operand_source(2))) return false;
        const auto scalar_shape = [](Value value) {
            const auto shape = ValueDims(value);
            return shape.empty() || shape == std::vector<int64_t>{1};
        };
        if (!scalar_shape(op->operand_source(1)) || !scalar_shape(op->operand_source(2))) return false;
        const auto scale = constants.Read(op->operand_source(1)), zero = constants.Read(op->operand_source(2));
        if (const auto attr = op->attribute("quantize_dtype")) {
            const auto division = attr.dyn_cast<StrAttribute>();
            if (!quantize || !division ||
                (division.AsString() != "float16" && division.AsString() != "float32")) return false;
            if (division.AsString() == "float16" && scale.size() == 1) {
                const float half_scale = static_cast<float>(phi::dtype::float16(static_cast<float>(scale[0])));
                if (!std::isfinite(half_scale) || half_scale <= 0) return false;
            }
        }
        return scale.size() == 1 && zero.size() == 1 && std::isfinite(scale[0]) && scale[0] > 0 &&
               std::isfinite(float(1.0 / scale[0])) && zero[0] >= -128 && zero[0] <= 127;
    };
    if (!boundary(q, true)) return false;
    const bool skip = compute->name() == "pd_op.skip_simplified_layer_norm";
    const size_t base = skip ? 4 : (compute->name() == "pd_op.instance_norm" || compute->name() == "pd_op.group_norm") ? 3 : 2;
    std::vector<Operation *> dqs;
    for (size_t slot = 0; slot < (skip ? 2 : 1); ++slot) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!boundary(dq, false) || !floating(ValueDtype(dq->result(0)))) return false;
        dqs.push_back(dq);
    }
    auto operands = compute->operands_source();
    if (operands.size() != base + (skip ? 6 : 4)) return false;
    for (size_t i = base; i < operands.size(); ++i) if (operands[i]) return false;
    for (size_t i = skip ? 2 : 1; i < base; ++i) {
        if (operands[i] && !floating(ValueDtype(operands[i]))) return false;
    }
    auto attrs = compute->attributes();
    attrs["precision"] = StrAttribute::get(q->ir_context(), "int8");
    if (const auto division = q->attribute("quantize_dtype")) attrs["quantize_dtype"] = division;
    if (skip || compute->name() == "pd_op.simplified_layer_norm") {
        attrs["output_mask"] = Int64Attribute::get(q->ir_context(), 1);
    }
    const auto scale = [&](Value value) {
        if (ValueDtype(value).isa<Float32Type>()) return value;
        const auto v = constants.Read(value);
        return constants.RegisterF32(&block, initializers, ValueDims(value), {float(v[0])});
    };
    size_t param = base;
    for (size_t i = 0; i < dqs.size(); ++i) {
        operands[i] = dqs[i]->operand_source(0);
        operands[param++] = scale(dqs[i]->operand_source(1));
        operands[param++] = dqs[i]->operand_source(2);
        attrs["quantize_type_" + std::to_string(i)] = StrAttribute::get(q->ir_context(), "pertensor");
    }
    operands[param++] = scale(q->operand_source(1));
    operands[param] = q->operand_source(2);
    attrs["quantize_type_out"] = StrAttribute::get(q->ir_context(), "pertensor");
    auto * fused = CreateOpBefore(q, block, compute->name(), operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    return true;
}

bool QuantizableLayerNorm(Operation * op) {
    if (op->num_operands() < 3 || op->num_results() != 1 || !op->operand_source(0) ||
        !op->operand_source(1) || !op->operand_source(2)) return false;
    const auto input = op->operand_source(0);
    const auto shape = ValueDims(input);
    int64_t elements;
    if (!ValueDtype(input).isa<Float32Type>() || op->result(0).type() != input.type() ||
        shape.empty() || !static_tensor::Product(shape, &elements)) return false;
    int64_t axis = -1;
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
        if (key == "precision") {
            const auto value = item.second.dyn_cast<StrAttribute>();
            if (!value || value.AsString() != "float") return false;
        } else if (key == "axis" || key == "stash_type") {
            const auto i64 = item.second.dyn_cast<Int64Attribute>();
            const auto i32 = item.second.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            const int64_t value = i64 ? i64.data() : i32.data();
            if (key == "axis") axis = value;
            else if (value != 0 && value != 1) return false;
        } else if (key == "epsilon") {
            const auto f32 = item.second.dyn_cast<FloatAttribute>();
            const auto f64 = item.second.dyn_cast<DoubleAttribute>();
            if (!f32 && !f64) return false;
            const double value = f32 ? f32.data() : f64.data();
            if (!std::isfinite(value) || value < 0) return false;
        } else return false;
    }
    if (axis < -static_cast<int64_t>(shape.size()) || axis >= static_cast<int64_t>(shape.size())) return false;
    axis = paddle::dialect::LayerNormAxis(shape.size(), axis);
    for (uint32_t slot = 1; slot < 3; ++slot) {
        const auto parameter = op->operand_source(slot);
        if (!ValueDtype(parameter).isa<Float32Type>() ||
            !paddle::dialect::LayerNormAffineMatches(shape, axis, ValueDims(parameter))) return false;
    }
    for (uint32_t slot = 3; slot < op->num_operands(); ++slot) if (op->operand_source(slot)) return false;
    return true;
}


// Default keeps the floating source domain explicit. Promote immutable half
// scales only after all validation; the runtime encoding ABI stays F32/I8.
bool TryFuseDefaultPointwise(Operation * q, Block & block, std::vector<Value> * outputs,
                             QuantizationContext & constants, std::vector<Value> * initializers,
                             bool * commit_started) {
    auto * compute = q->operand_source(0).defining_op();
    if (!initializers || !SupportsDefaultPointwiseQdq(compute, q, constants)) return false;
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        auto * dq = use->owner();
        if (IsNamed(dq, "pd_op.dequantize_linear") && !EncodingMatches(q, dq, q->result(0), &constants)) return false;
    }
    const auto name = compute->name();
    const size_t data_count = ::common::pointwise_quantization::DefaultUnaryKind(name) ? 1 : 2;
    auto attrs = compute->attributes();
    attrs["compute_dtype"] = StrAttribute::get(q->ir_context(),
        ValueDtype(compute->result(0)).isa<Float16Type>() ? "float16" : "float32");
    attrs["precision"] = StrAttribute::get(q->ir_context(), "int8");
    if (const auto division = q->attribute("quantize_dtype")) attrs["quantize_dtype"] = division;
    if (name == "pd_op.clip") {
        ::common::pointwise_quantization::ClipBounds bounds;
        if (!ReadConstantClipBounds(compute, &constants, &bounds)) return false;
        attrs["min"] = FloatAttribute::get(q->ir_context(), bounds.minimum);
        attrs["max"] = FloatAttribute::get(q->ir_context(), bounds.maximum);
    }
    std::vector<Value> operands(paddle::dialect::QuantizationOperandCount(name));
    std::vector<Operation *> boundaries;
    for (size_t i = 0; i < data_count; ++i) {
        auto * dq = compute->operand_source(i).defining_op();
        operands[i] = dq->operand_source(0);
        boundaries.push_back(dq);
    }
    boundaries.push_back(q);
    // No mutation precedes this point. Folded scales are owned initializers;
    // observed source DQ operations retain their original encodings and dtype.
    if (commit_started) *commit_started = true;
    for (size_t i = 0; i < boundaries.size(); ++i) {
        auto scale = boundaries[i]->operand_source(1);
        if (ValueDtype(scale).isa<Float16Type>()) {
            scale = constants.RegisterF32(&block, initializers, ValueDims(scale),
                                           { static_cast<float>(constants.Read(scale)[0]) });
        }
        operands[data_count + 2 * i] = scale;
        operands[data_count + 2 * i + 1] = boundaries[i]->operand_source(2);
        const auto suffix = i == data_count ? std::string("out") : std::to_string(i);
        attrs["quantize_type_" + suffix] = StrAttribute::get(q->ir_context(), "pertensor");
        attrs.erase("quant_axis_" + suffix);
    }
    auto * fused = CreateOpBefore(q, block, name, operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    return true;
}

bool TryFuse(::pir::Operation *          q,
             ::pir::Block &              block,
             std::vector<::pir::Value> * outputs,
             QuantizationContext &       constants,
             std::vector<::pir::Value> * initializers,
             bool *                      commit_started,
             bool                        consumer_scoped = false) {
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3) {
        return false;
    }
    auto * compute = q->operand_source(0).defining_op();
    // Default pointwise and extended normalization preserve explicit division rounding.
    if (q->HasAttribute("quantize_dtype") &&
        (!consumer_scoped || !compute ||
         !(::common::pointwise_quantization::DefaultUnaryKind(compute->name()) ||
           ::common::pointwise_quantization::DefaultBinaryKind(compute->name()) ||
           paddle::dialect::IsExtendedNormalization(compute->name())))) return false;
    if (compute && paddle::dialect::IsExtendedNormalization(compute->name())) {
        return consumer_scoped && TryFuseExtendedNormalization(compute, q, block, outputs, constants, initializers);
    }
    const bool pointwise_clip = IsNamed(compute, "pd_op.clip") && SupportsDefaultPointwiseQdq(compute, q, constants);
    if (IsNamed(compute, "pd_op.clip") && !pointwise_clip) return false;
    if (!compute || compute->num_results() != 1 || compute->result(0).use_count() != 1 ||
        IsOutput(compute->result(0), outputs)) {
        return false;
    }
    const auto   name  = compute->name();
    const bool pointwise = ::common::pointwise_quantization::DefaultUnaryKind(name) ||
                           ::common::pointwise_quantization::DefaultBinaryKind(name);
    if (consumer_scoped && pointwise)
        return TryFuseDefaultPointwise(q, block, outputs, constants, initializers, commit_started);

    if ((name == "pd_op.mean" || name == "pd_op.sum") &&
        (!consumer_scoped || !SupportsDefaultReductionQdq(compute, q, constants))) return false;
    // IR encoding slots describe syntax. Each execution consumer has its own
    // explicit pointwise capability; schema expansion cannot widen TileCompiler.
    if ((::common::pointwise_quantization::DefaultUnaryKind(name) ||
         ::common::pointwise_quantization::DefaultBinaryKind(name)) &&
        !(consumer_scoped ? SupportsDefaultPointwiseQdq(compute, q, constants) :
                            SupportsTileCompilerPointwiseQdq(compute, q, constants))) return false;
    if (paddle::dialect::IsLocalMaxPool(name) || name == "pd_op.poolnd_global_max") {
        return false;  // Transport DQ through MaxPool; never fuse output requantization into it.
    }
    if (name == "pd_op.conv1d" || name == "pd_op.conv3d") {
        const bool fused = TryFuseConv(compute, q, block, outputs, constants, initializers);
        if (fused && commit_started) *commit_started = true;
        return fused;
    }
    if (name == "pd_op.gelu") {
        if (compute->num_operands() < 1 || !compute->operand_source(0)) return false;
        if (!ValueDtype(compute->operand_source(0)).isa<Float32Type>() ||
            compute->result(0).type() != compute->operand_source(0).type()) return false;
        for (uint32_t i = 1; i < compute->num_operands(); ++i) if (compute->operand_source(i)) return false;
        for (const auto & item : compute->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            if (consumer_scoped && IsSourceProvenance(key)) continue;
            const auto value = item.second.dyn_cast<StrAttribute>();
            if (key == "precision" && value && value.AsString() == "float") continue;
            if (key == "approximate" && value && (value.AsString() == "none" || value.AsString() == "tanh")) continue;
            if (consumer_scoped && key == "approximate" && item.second.isa<BoolAttribute>()) continue;
            return false;
        }
    }
    const bool layer_norm = name == "pd_op.layer_norm";
    if (layer_norm && !QuantizableLayerNorm(compute)) return false;
    const size_t count = paddle::dialect::QuantizationOperandCount(name);
    if (!count) {
        return false;
    }
    // Explicit real-domain activation bounds are not implied by the output
    // encoding. Keep that computation and its QDQ when the integer epilogue
    // cannot preserve it; reject before registering any folded constants.
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<::pir::StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) {
            return false;
        }
    }
    auto precision = compute->attribute("precision");
    if (precision && precision.dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
        return false;
    }

    const bool transpose = IsConvTranspose(compute);
    const bool                      dense      = name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" || name == "pd_op.matmul" || transpose;
    const bool                      se         = name == "pd_op.se_module";
    const bool                      unary      = count == 5 || paddle::dialect::IsLocalAveragePool(name);
    std::vector<size_t>             data_slots = dense ? std::vector<size_t>{ 0, 1 } :
                                                 se    ? std::vector<size_t>{ 0, 1, 3 } :
                                                 (unary || layer_norm) ? std::vector<size_t>{ 0 } :
                                                         std::vector<size_t>{ 0, 1 };
    std::vector<::pir::Operation *> dqs;
    for (size_t slot : data_slots) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear")) {
            return false;
        }
        dqs.push_back(dq);
    }
    const bool runtime_matmul = name == "pd_op.matmul" &&
        !HasPackedMatmulWeight(dqs[1]->operand_source(0), dqs[1]->operand_source(2), constants);
    const bool scoped_runtime_matmul = consumer_scoped && runtime_matmul && SupportsRuntimeMatmulQdq(compute, q, constants);
    if (runtime_matmul && !scoped_runtime_matmul) return false;
    if (transpose && !ValidateConvTransposeQdq(compute, q, constants)) return false;
    // A valid asymmetric signed convolution retains both decodes and the
    // original bias. Other dense kernels keep their own weight contracts.
    if (IsConv(compute) && ConvBoundarySupported(dqs[1], constants, 0, true) &&
        constants.IsInitializer(dqs[1]->operand_source(0)) && HasNonzeroWeightZeroPoint(dqs[1], constants)) return false;
    if (layer_norm && (!IsPerTensorBoundary(q, constants) || !IsPerTensorBoundary(dqs[0], constants) ||
        ValueDims(dqs[0]->operand_source(0)) != ValueDims(dqs[0]->result(0)) ||
        ValueDims(q->result(0)) != ValueDims(compute->result(0)))) return false;
    if (!ValidateQuantization(q, constants, -1, false)) {
        return false;
    }
    // A following DQ must interpret the encoding actually performed by Q.
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        auto * dq = use->owner();
        if (IsNamed(dq, "pd_op.dequantize_linear") &&
            !EncodingMatches(q, dq, q->result(0), &constants)) {
            return false;
        }
    }
    for (size_t i = 0; i < dqs.size(); ++i) {
        const bool weight = (dense || se) && i > 0 && !scoped_runtime_matmul;
        int64_t    axis   = weight ? (transpose ? 1 : 0) : -1;
        if (name == "pd_op.matmul" && weight) {
            const auto trans = compute->attribute("transB");
            axis             = trans && trans.dyn_cast<::pir::BoolAttribute>().data() ? 0 : 1;
        }
        // SE folds real weights to FP16; it does not use symmetric integer FC
        // arithmetic. Preserve nonzero weight zero points during that fold.
        if (!ValidateQuantization(dqs[i], constants, axis, weight && !se)) {
            return false;
        }
        if (weight && !constants.IsInitializer(dqs[i]->operand_source(0))) {
            return false;
        }
    }
    std::vector<std::vector<phi::dtype::float16>> folded_weights(2);
    if (se) {
        if (!ValidateSeGateEncoding(compute, constants) || !EvaluateSeWeight(dqs[1], constants, &folded_weights[0]) ||
            !EvaluateSeWeight(dqs[2], constants, &folded_weights[1])) {
            return false;
        }
    }
    std::vector<::pir::Value> operands(count);
    for (size_t i = 0; i < data_slots.size(); ++i) {
        operands[data_slots[i]] = dqs[i]->operand_source(0);
    }
    if (paddle::dialect::IsLocalAveragePool(name)) operands[1] = compute->operand_source(1);
    if (layer_norm) {
        // Affine parameters stay in the real domain, including runtime SSA
        // dependencies. They are neither feature maps nor folded dense bias.
        operands[1] = compute->operand_source(1);
        operands[2] = compute->operand_source(2);
    }
    std::vector<std::vector<float>> folded_biases(count);
    if (dense || se) {
        const std::vector<size_t> bias_slots = se ? std::vector<size_t>{ 2, 4 } : std::vector<size_t>{ 2 };
        for (size_t slot : bias_slots) {
            auto bias = compute->num_operands() > slot ? compute->operand_source(slot) : ::pir::Value();
            if (!bias) {
                continue;
            }
            if (transpose) {
                const auto bd = ValueDims(bias);
                const auto od = ValueDims(compute->result(0));
                if (bd.size() != 1 || od.size() < 3 || od.size() > 5 || bd[0] != od.back()) return false;
            }
            if (name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" || se) {
                const auto weight_dims = ValueDims(operands[slot - 1]);
                const auto bias_dims   = ValueDims(bias);
                if (weight_dims.size() != 4 || bias_dims.size() != 1 || bias_dims[0] != weight_dims[0]) {
                    throw std::invalid_argument("QDQ Conv/SE bias must have one value per logical output channel");
                }
            }
            if (!EvaluateBias(bias, constants, &operands[slot], &folded_biases[slot])) {
                return false;
            }
        }
    }
    // From here exceptions are compilation failures, not validation rejection.
    // The structural SE caller may only roll back before this point.
    if (commit_started) {
        *commit_started = true;
    }
    // Commit folded initializers only after every boundary and bias is valid.
    // A rejected SE candidate must not accumulate orphaned FC1 bias constants.
    for (size_t slot = 0; slot < folded_biases.size(); ++slot) {
        if (!folded_biases[slot].empty()) {
            operands[slot] = constants.RegisterF32(&block, initializers, ValueDims(compute->operand_source(slot)),
                                                   folded_biases[slot]);
        }
    }
    if (se) {
        for (size_t i = 0; i < folded_weights.size(); ++i) {
            const size_t slot = data_slots[i + 1];
            operands[slot]    = constants.RegisterF16(&block, initializers, ValueDims(compute->operand_source(slot)),
                                                      folded_weights[i]);
        }
    }
    size_t param = (dense || layer_norm) ? 3 : se ? 5 : paddle::dialect::IsLocalAveragePool(name) ? 2 : unary ? 1 : 2;
    auto   attrs = compute->attributes();
    if (pointwise_clip) {
        ::common::pointwise_quantization::ClipBounds bounds;
        if (!ReadConstantClipBounds(compute, &constants, &bounds)) return false;
        attrs["min"] = FloatAttribute::get(q->ir_context(), bounds.minimum);
        attrs["max"] = FloatAttribute::get(q->ir_context(), bounds.maximum);
    }
    for (size_t i = 0; i < (se ? 1 : dqs.size()); ++i) {
        operands[param++] = dqs[i]->operand_source(1);
        operands[param++] = dqs[i]->operand_source(2);
        const auto suffix = std::to_string(data_slots[i]);
        const auto quantize_type = paddle::dialect::QuantizationType(dqs[i]);
        attrs["quantize_type_" + suffix] = ::pir::StrAttribute::get(q->ir_context(), quantize_type);
        if (quantize_type == "perchannel") {
            attrs["quant_axis_" + suffix] = ::pir::Int64Attribute::get(
                q->ir_context(), paddle::dialect::QuantizationAxis(dqs[i]->attributes()));
        } else {
            attrs.erase("quant_axis_" + suffix);
        }
    }
    if (se) {
        operands[param++] = compute->operand_source(7);
        operands[param++] = compute->operand_source(8);
    }
    operands[param++]       = q->operand_source(1);
    operands[param]         = q->operand_source(2);
    attrs["precision"]      = ::pir::StrAttribute::get(q->ir_context(), "int8");
    if (pointwise) attrs["compute_dtype"] = StrAttribute::get(q->ir_context(), "float32");
    attrs["quantize_type_out"] = ::pir::StrAttribute::get(q->ir_context(), paddle::dialect::QuantizationType(q));
    attrs.erase("quant_axis_out");  // Fused activation outputs are per-tensor.
    auto * fused = CreateOpBefore(q, block, name, operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    // DCE owns input cleanup, including shared DQs and graph-output roots.
    return true;
}

}  // namespace

bool SupportsDefaultReductionQdq(const Operation * compute, const Operation * output,
                                 const QuantizationContext & constants) {
    if (!compute || (compute->name() != "pd_op.mean" && compute->name() != "pd_op.sum") ||
        compute->num_operands() != 1 || compute->num_results() != 1 || !output ||
        output->name() != "pd_op.quantize_linear" ||
        !ValueDtype(compute->result(0)).isa<Float32Type>() ||
        !IsPerTensorBoundary(const_cast<Operation *>(output), constants)) return false;
    auto * dq = compute->operand_source(0).defining_op();
    return IsNamed(dq, "pd_op.dequantize_linear") && IsPerTensorBoundary(dq, constants) &&
           ValueDtype(dq->result(0)).isa<Float32Type>();
}

bool SupportsRuntimeMatmulQdq(const Operation * compute, const Operation * output, const QuantizationContext & constants) {
    if (!compute || compute->name() != "pd_op.matmul" || compute->num_operands() != 9 ||
        compute->num_results() != 1 || !output || output->name() != "pd_op.quantize_linear") return false;
    auto * q = const_cast<Operation *>(output);
    if (!IsPerTensorBoundary(q, constants)) return false;
    const auto real_type = ValueDtype(compute->result(0));
    if (!real_type.isa<Float32Type>()) return false;
    std::vector<double> scales;
    for (size_t slot : {size_t(0), size_t(1)}) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
            ValueDtype(dq->result(0)) != real_type || ValueDims(dq->operand_source(0)).empty()) return false;
        if (slot == 1 && HasPackedMatmulWeight(dq->operand_source(0), dq->operand_source(2), constants)) return false;
        scales.push_back(constants.Read(dq->operand_source(1)).front());
    }
    for (const char * name : {"alpha", "beta"}) {
        const auto attr = compute->attribute(name);
        if (attr && (!attr.isa<FloatAttribute>() || attr.dyn_cast<FloatAttribute>().data() != 1.0f)) return false;
    }
    const auto output_scale = constants.Read(output->operand_source(1)).front();
    const float combined = scales[0] * scales[1] / output_scale;
    if (!std::isfinite(combined) || combined <= 0 || !std::isfinite(float(1.0 / output_scale))) return false;
    if (const auto bias = compute->operand_source(2)) {
        const auto dims = ValueDims(bias), result = ValueDims(compute->result(0));
        if (dims.size() != 1 || result.empty() || dims[0] < 0 || dims[0] != result.back()) return false;
        Value direct; std::vector<float> folded;
        if (!EvaluateBias(bias, constants, &direct, &folded)) return false;
    }
    return true;
}

static bool ValidatePointwiseQdq(const Operation * compute, const Operation * output,
                                 const QuantizationContext & constants, bool default_backend) {
    if (!compute || !output || compute->num_results() != 1) return false;
    const auto & kind = compute->name();
    const bool supported_kind = default_backend ?
        (::common::pointwise_quantization::DefaultUnaryKind(kind) || ::common::pointwise_quantization::DefaultBinaryKind(kind)) :
        (::common::pointwise_quantization::TileCompilerUnaryKind(kind) || ::common::pointwise_quantization::TileCompilerBinaryKind(kind));
    if (!supported_kind) return false;
    try {
        const bool unary = ::common::pointwise_quantization::DefaultUnaryKind(kind);
        const size_t data_count = unary ? 1 : 2;
        const auto compute_dtype = ValueDtype(compute->result(0));
        if (compute->num_operands() < data_count ||
            (!compute_dtype.isa<Float32Type>() && !(default_backend && compute_dtype.isa<Float16Type>())) ||
            !ConvBoundarySupported(output, constants, -1, default_backend, default_backend) || output->name() != "pd_op.quantize_linear" ||
            output->operand_source(0) != compute->result(0) ||
            ValueDims(output->result(0)) != ValueDims(compute->result(0))) return false;
        ::common::pointwise_quantization::ClipBounds clip_bounds;
        if (kind == "pd_op.clip") {
            if (!ReadConstantClipBounds(compute, &constants, &clip_bounds)) return false;
        } else {
            for (size_t slot = data_count; slot < compute->num_operands(); ++slot)
                if (compute->operand_source(slot)) return false;
        }
        for (const auto & attribute : compute->attributes()) {
            const auto & key = attribute.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || IsSourceProvenance(key)) continue;
            if (key == "precision") {
                const auto precision = attribute.second.dyn_cast<StrAttribute>();
                if (precision && precision.AsString() == "float") continue;
            }
            // Pointwise dispatch consumes the canonical pd_op attributes.
            const bool float_parameter =
                (kind == "pd_op.leaky_relu" && key == "negative_slope") ||
                ((kind == "pd_op.elu" || kind == "pd_op.celu") && key == "alpha") ||
                (kind == "pd_op.selu" && (key == "alpha" || key == "scale")) ||
                (kind == "pd_op.hard_sigmoid" && (key == "slope" || key == "offset")) ||
                (kind == "pd_op.swish" && key == "beta") ||
                (kind == "pd_op.clip" && (key == "min" || key == "max"));
            if (kind == "pd_op.clip" && (key == "min" || key == "max")) {
                // ReadConstantClipBounds already applied operand precedence and
                // validated the bound that actually participates in execution.
                continue;
            }
            if (float_parameter) {
                if (auto value = attribute.second.dyn_cast<FloatAttribute>()) {
                    if (!std::isnan(value.data()) && (kind == "pd_op.clip" || std::isfinite(value.data()))) continue;
                }
                if (auto value = attribute.second.dyn_cast<DoubleAttribute>()) {
                    if (!std::isnan(value.data()) && (kind == "pd_op.clip" || std::isfinite(value.data()))) continue;
                }
            }
            if (kind == "pd_op.softplus" && (key == "beta" || key == "threshold")) {
                const double expected = key == "beta" ? 1.0 : 20.0;
                if (auto value = attribute.second.dyn_cast<FloatAttribute>()) { if (value.data() == expected) continue; }
                if (auto value = attribute.second.dyn_cast<DoubleAttribute>()) { if (value.data() == expected) continue; }
            }
            if (kind == "pd_op.gelu" && key == "approximate") {
                if (attribute.second.isa<BoolAttribute>()) continue;
                if (auto value = attribute.second.dyn_cast<StrAttribute>()) {
                    if (value.AsString() == "none" || value.AsString() == "tanh") continue;
                }
            }
            return false;
        }
        float scales[2] = {1, 1};
        int input_zero = 0;
        for (size_t slot = 0; slot < data_count; ++slot) {
            const auto value = compute->operand_source(slot);
            const auto * dq = value ? value.defining_op() : nullptr;
            if (!ConvBoundarySupported(dq, constants, -1, default_backend) || dq->name() != "pd_op.dequantize_linear" ||
                ValueDtype(value) != compute_dtype || ValueDims(value) != ValueDims(dq->operand_source(0))) return false;
            scales[slot] = static_cast<float>(constants.Read(dq->operand_source(1))[0]);
            if (slot == 0) input_zero = static_cast<int>(constants.Read(dq->operand_source(2))[0]);
        }
        const float output_scale = static_cast<float>(constants.Read(output->operand_source(1))[0]);
        const int output_zero = static_cast<int>(constants.Read(output->operand_source(2))[0]);
        if (const auto division = output->attribute("quantize_dtype").dyn_cast<StrAttribute>();
            division && division.AsString() == "float16") {
            const float half_scale = static_cast<float>(phi::dtype::float16(output_scale));
            if (!std::isfinite(half_scale) || half_scale <= 0) return false;
        }
        if (default_backend)
            return ::common::pointwise_quantization::ValidEncoding(scales[0], scales[1], output_scale, output_zero, !unary);
        if (kind == "pd_op.clip")
            return ::common::pointwise_quantization::NativeClipEncodingSupported(
                scales[0], input_zero, output_scale, output_zero, clip_bounds);
        return ::common::pointwise_quantization::NativeEncodingSupported(
            kind, scales[0], scales[1], output_scale, output_zero);
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool SupportsDefaultPointwiseQdq(const Operation * compute, const Operation * output, const QuantizationContext & constants) {
    return ValidatePointwiseQdq(compute, output, constants, true);
}

bool SupportsTileCompilerPointwiseQdq(const Operation * compute, const Operation * output, const QuantizationContext & constants) {
    return ValidatePointwiseQdq(compute, output, constants, false);
}

bool IsQdqConvolution(const Operation * op) {
    return IsConv(op) || IsConvTranspose(op);
}

bool SupportsConvQdq(const Operation * compute, const Operation * output, const QuantizationContext & constants,
                     bool default_consumer) {
    try {
        if (IsConvTranspose(compute)) return (output || default_consumer) && ValidateConvTransposeQdq(compute, output, constants);
        return ValidateConvQdq(compute, output, constants, default_consumer);
    } catch (const std::invalid_argument &) {
        return false;
    }
}

static bool SupportsDynamicMatmulQdq(const Operation * mm, const QuantizationContext & constants) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() != 9 || mm->num_results() != 1 ||
        !mm->operand_source(0) || !mm->operand_source(1) ||
        !ValueDtype(mm->result(0)).isa<Float32Type>()) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (mm->operand_source(slot)) return false;
    for (const auto & [key, attr] : mm->attributes()) {
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || IsSourceProvenance(key)) continue;
        if (key == "precision" && attr.isa<StrAttribute>() &&
            attr.dyn_cast<StrAttribute>().AsString() == "float") continue;
        if (key == "out_dtype" && attr.isa<paddle::dialect::DataTypeAttribute>() &&
            attr.dyn_cast<paddle::dialect::DataTypeAttribute>().data() == phi::DataType::FLOAT32) continue;
        if (key == "transB" && attr.isa<BoolAttribute>()) continue;
        if (key == "transA" && attr.isa<BoolAttribute>() && !attr.dyn_cast<BoolAttribute>().data()) continue;
        return false;
    }
    auto * lhs = mm->operand_source(0).defining_op();
    auto * rhs = mm->operand_source(1).defining_op();
    for (auto * dq : { lhs, rhs }) {
        if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || dq->num_results() != 1 ||
            !dq->operand_source(0) || !dq->operand_source(1) || !dq->operand_source(2) ||
            !ValueDtype(dq->result(0)).isa<Float32Type>() || !ValueDtype(dq->operand_source(0)).isa<Int8Type>() ||
            !ValueDtype(dq->operand_source(1)).isa<Float32Type>() || !ValueDtype(dq->operand_source(2)).isa<Int8Type>() ||
            ValueDims(dq->result(0)) != ValueDims(dq->operand_source(0))) {
            return false;
        }
    }
    auto * dynq = lhs->operand_source(0).defining_op();
    if (!IsNamed(dynq, "pd_op.dynamic_quantize_linear") || dynq->num_results() != 3 ||
        !ValueDims(lhs->operand_source(1)).empty() || !ValueDims(lhs->operand_source(2)).empty()) return false;
    for (uint32_t i = 0; i < 3; ++i) if (lhs->operand_source(i) != dynq->result(i)) return false;

    const auto weight = rhs->operand_source(0);
    const auto dims = ValueDims(weight);
    const auto transposed = mm->attribute<BoolAttribute>("transB");
    const bool trans_b = transposed && transposed.data();
    if (!constants.IsInitializer(weight) || !constants.IsInitializer(rhs->operand_source(1)) ||
        !constants.IsInitializer(rhs->operand_source(2)) || dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0) return false;
    const int64_t columns = dims[trans_b ? 0 : 1];
    const auto lhs_dims = ValueDims(lhs->result(0));
    const auto reduction = dims[trans_b ? 1 : 0];
    if (lhs_dims.size() < 2 || (lhs_dims.back() >= 0 && lhs_dims.back() != reduction)) return false;
    const auto bias = mm->operand_source(2);
    if (bias && (!ValueDtype(bias).isa<Float32Type>() || ValueDims(bias) != std::vector<int64_t>{ columns })) return false;
    try {
        if (paddle::dialect::QuantizationType(lhs) != "pertensor" ||
            !ValidateQuantization(rhs, constants, trans_b ? 0 : 1, true)) return false;
    } catch (const std::invalid_argument &) {
        return false;
    }
    // A centered INT8 input has magnitude at most 255. The column L1 bound
    // also covers the raw partial sums and correction independently.
    const auto weights = constants.Read(weight);
    if (weights.size() / columns != static_cast<size_t>(reduction) || weights.size() % columns != 0) return false;
    std::vector<int64_t> magnitudes(columns);
    for (size_t i = 0; i < weights.size(); ++i) {
        auto & magnitude = magnitudes[trans_b ? i / reduction : i % columns];
        magnitude += std::abs(static_cast<int64_t>(weights[i]));
        if (magnitude > std::numeric_limits<int32_t>::max() / 255) return false;
    }
    // Default DynQ accepts a finite F32 scale and reciprocal. Preflight the
    // full range so multiplying by a constant weight scale remains nonzero
    // and finite in the existing F32 dequantization epilogue.
    constexpr float max_float = std::numeric_limits<float>::max();
    const auto scales = constants.Read(rhs->operand_source(1));
    return std::all_of(scales.begin(), scales.end(), [](double scale) {
        return scale >= double(std::numeric_limits<float>::denorm_min()) * max_float &&
               scale * double(max_float / 255.f) <= max_float;
    });
}

static void BindDynamicMatmulQdq(Operation * mm, Block & block, std::vector<Value> * outputs) {
    const auto real = mm->result(0);
    auto * output = mm;
    // Keep the ONNX composite FP32 contract. A private conversion can use the
    // INT8 kernel's final FP16 store after the same FP32 DEQUANT epilogue.
    if (ValueDtype(real).isa<Float32Type>() && real.use_count() == 1 && !IsOutput(real, outputs)) {
        auto * user = real.first_use().owner();
        if (IsNamed(user, "pd_op.cast") && user->num_operands() == 1 && user->num_results() == 1 &&
            ValueDtype(user->result(0)).isa<Float16Type>() && ValueDims(real) == ValueDims(user->result(0))) {
            output = user;
        }
    }
    auto operands = mm->operands_source();
    auto attrs = mm->attributes();
    const auto * lhs = operands[0].defining_op();
    const auto * rhs = operands[1].defining_op();
    for (uint32_t i = 0; i < 2; ++i) {
        const auto * dq = i == 0 ? lhs : rhs;
        operands[i] = dq->operand_source(0);
        operands[3 + 2 * i] = dq->operand_source(1);
        operands[4 + 2 * i] = dq->operand_source(2);
    }
    auto * ctx = mm->ir_context();
    attrs["precision"] = StrAttribute::get(ctx, "int8");
    attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(ctx,
        ValueDtype(output->result(0)).isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32);
    attrs["quantize_type_0"] = StrAttribute::get(ctx, "pertensor");
    const auto rhs_mode = paddle::dialect::QuantizationType(rhs);
    attrs["quantize_type_1"] = StrAttribute::get(ctx, rhs_mode);
    if (rhs_mode == "perchannel") {
        attrs["quant_axis_1"] = Int64Attribute::get(ctx, paddle::dialect::QuantizationAxis(rhs->attributes()));
    }
    auto * fused = CreateOpBefore(mm, block, mm->name(), operands, attrs, output->result(0).type());
    CopySourceProvenance(real, fused->result(0));
    ReplaceValueAndOutputs(output->result(0), fused->result(0), outputs);
    if (output != mm) output->Erase();
    mm->Erase();
}

bool TryFuseQdq(::pir::Operation *          q,
                ::pir::Block &              block,
                std::vector<::pir::Value> * outputs,
                QuantizationContext &       constants,
                std::vector<::pir::Value> * initializers,
                bool *                      commit_started) {
    if (commit_started) {
        *commit_started = false;
    }
    return TryFuse(q, block, outputs, constants, initializers, commit_started);
}

QdqFusionPass::QdqFusionPass(QdqFusionPredicate accepts_quantized, bool dynamic_matmul)
    : ::pir::Pass("qdq_fusion_pass", 2), accepts_quantized_(std::move(accepts_quantized)),
      dynamic_matmul_(dynamic_matmul) {}

void QdqFusionPass::Run(::pir::Operation * op) {
    if (!Has(kQuantizationContextAttr)) {
        return;
    }
    auto & constants = Get<QuantizationContext>(kQuantizationContextAttr);
    auto * outputs   = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;
    auto * initializers =
        Has(kQuantizationInitializersAttr) ? &Get<std::vector<::pir::Value>>(kQuantizationInitializersAttr) : nullptr;
    auto & block = op->dyn_cast<::pir::ModuleOp>().block();
    // A target-scoped binder cannot introduce other operation families via
    // dequantize transport, requantization or composite bias fusion.
    if (accepts_quantized_) {
        bool changed;
        do {
            changed = false;
            for (auto & candidate : block) {
                if (!IsNamed(&candidate, "pd_op.quantize_linear") || candidate.num_operands() != 3) continue;
                auto * compute = candidate.operand_source(0).defining_op();
                if (compute && accepts_quantized_(compute, &candidate) &&
                    (IsConv(compute) ? TryFuseConv(compute, &candidate, block, outputs, constants, initializers) :
                                      TryFuse(&candidate, block, outputs, constants, initializers, nullptr, true))) {
                    changed = true;
                    break;
                }
            }
        } while (changed);
        do {
            changed = false;
            for (auto & candidate : block) {
                if (dynamic_matmul_ && SupportsDynamicMatmulQdq(&candidate, constants)) {
                    BindDynamicMatmulQdq(&candidate, block, outputs);
                    changed = true;
                    break;
                }
                if (IsQdqConvolution(&candidate) && !HasQuantizeConsumer(&candidate) && accepts_quantized_(&candidate, nullptr) &&
                    TryFuseConv(&candidate, nullptr, block, outputs, constants, initializers, /*default_consumer=*/true)) {
                    changed = true;
                    break;
                }
            }
        } while (changed);
        return;
    }
    // Fold only single-path dense bias before producer Qs are bound to INT8.
    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFoldSingleMatmulBias(&candidate, block, outputs, constants, initializers)) {
                changed = true;
                break;
            }
        }
    } while (changed);
    // Restart after a successful rewrite: no snapshot can retain erased ops.
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseQdq(&candidate, block, outputs, constants, initializers) ||
                (IsConv(&candidate) && !HasQuantizeConsumer(&candidate) &&
                 TryFuseConv(&candidate, nullptr, block, outputs, constants, initializers))) {
                changed = true;
                break;
            }
        }
    } while (changed);
    // The remaining explicit DQ->Q boundaries are real requantizations: no
    // operator above could consume them, so this is the end of the pass. The
    // rewrite only removes operations, so it cannot open a new fusion or
    // transport opportunity and needs no second fixpoint round.
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryFuseRequantize(&candidate, block, outputs, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateQdqFusionPass(QdqFusionPredicate accepts_quantized, bool dynamic_matmul) {
    return std::make_unique<QdqFusionPass>(std::move(accepts_quantized), dynamic_matmul);
}

QdqLegalizePass::QdqLegalizePass() : ::pir::Pass("qdq_legalize_pass", 2) {}

void QdqLegalizePass::Run(::pir::Operation * op) {
    if (!Has(kQuantizationContextAttr)) return;
    const auto & constants = Get<QuantizationContext>(kQuantizationContextAttr);
    auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<::pir::Value>>(kGraphOutputsAttr) : nullptr;
    auto & block = op->dyn_cast<::pir::ModuleOp>().block();
    bool changed;
    do {
        changed = false;
        for (auto & candidate : block) {
            if (TryLegalizeConcat(&candidate, block, outputs, constants) || TryLegalizeSplit(&candidate, block, constants)) {
                changed = true;
                break;
            }
        }
    } while (changed);
}

std::unique_ptr<::pir::Pass> CreateQdqLegalizePass() {
    return std::make_unique<QdqLegalizePass>();
}

}  // namespace pir

REGISTER_IR_PASS(qdq_fusion_pass, pir::QdqFusionPass);
REGISTER_IR_PASS(qdq_legalize_pass, pir::QdqLegalizePass);
