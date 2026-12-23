// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Bridge from the pd_op IR to phi_meta shape inference. InferMetaForOp reads the
// op name + operand types + attributes, dispatches to phi_meta/infermeta, and
// returns the recomputed result types. RunInferMeta is the thin operation-level
// wrapper that writes those types back via Value::set_type.

#include "core/spine_exception.h"
#include "paddle/common/deform_conv_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/grid_sample_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/rotary_embedding_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"

#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/common/einsum_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "paddle/phi_meta/core/meta_tensor.h"
#include "paddle/phi_meta/core/tensor_meta.h"
#include "paddle/phi_meta/infermeta/infermeta.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"

namespace paddle {
namespace dialect {

namespace {

// --- type bridge: pir <-> phi -------------------------------------------------

phi::DataType PirToPhiDtype(::pir::Type t) {
    if (t.isa<::pir::Float32Type>()) {
        return phi::DataType::FLOAT32;
    }
    if (t.isa<::pir::Float16Type>()) {
        return phi::DataType::FLOAT16;
    }
    if (t.isa<::pir::Float64Type>()) {
        return phi::DataType::FLOAT64;
    }
    if (t.isa<::pir::Int8Type>()) {
        return phi::DataType::INT8;
    }
    if (t.isa<::pir::UInt8Type>()) {
        return phi::DataType::UINT8;
    }
    if (t.isa<::pir::Int16Type>()) {
        return phi::DataType::INT16;
    }
    if (t.isa<::pir::UInt16Type>()) {
        return phi::DataType::UINT16;
    }
    if (t.isa<::pir::Int32Type>()) {
        return phi::DataType::INT32;
    }
    if (t.isa<::pir::UInt32Type>()) {
        return phi::DataType::UINT32;
    }
    if (t.isa<::pir::Int64Type>()) {
        return phi::DataType::INT64;
    }
    if (t.isa<::pir::UInt64Type>()) {
        return phi::DataType::UINT64;
    }
    if (t.isa<::pir::BoolType>()) {
        return phi::DataType::BOOL;
    }
    return phi::DataType::UNDEFINED;
}

::pir::Type PhiToPirDtype(phi::DataType dt, ::pir::IrContext * ctx) {
    switch (dt) {
        case phi::DataType::FLOAT32:
            return ::pir::Float32Type::get(ctx);
        case phi::DataType::FLOAT16:
            return ::pir::Float16Type::get(ctx);
        case phi::DataType::FLOAT64:
            return ::pir::Float64Type::get(ctx);
        case phi::DataType::INT8:
            return ::pir::Int8Type::get(ctx);
        case phi::DataType::UINT8:
            return ::pir::UInt8Type::get(ctx);
        case phi::DataType::INT16:
            return ::pir::Int16Type::get(ctx);
        case phi::DataType::UINT16:
            return ::pir::UInt16Type::get(ctx);
        case phi::DataType::INT32:
            return ::pir::Int32Type::get(ctx);
        case phi::DataType::UINT32:
            return ::pir::UInt32Type::get(ctx);
        case phi::DataType::INT64:
            return ::pir::Int64Type::get(ctx);
        case phi::DataType::UINT64:
            return ::pir::UInt64Type::get(ctx);
        case phi::DataType::BOOL:
            return ::pir::BoolType::get(ctx);
        default:
            return ::pir::Type();
    }
}

// --- attribute readers -------------------------------------------------------

std::vector<int64_t> IntArrayAttr(const ::pir::AttributeMap & attrs, const std::string & key) {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
        return {};
    }
    if (auto values = it->second.dyn_cast<paddle::dialect::IntArrayAttribute>()) return values.data().GetData();
    auto arr = it->second.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        throw std::invalid_argument("PIR shape attribute requires an integer array");
    }
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        if (auto value = arr.at(i).dyn_cast<::pir::Int64Attribute>()) out.push_back(value.data());
        else if (auto value = arr.at(i).dyn_cast<::pir::Int32Attribute>()) out.push_back(value.data());
        else throw std::invalid_argument("PIR shape attribute requires integer elements");
    }
    return out;
}

std::optional<std::vector<int64_t>> ViewParameter(const std::vector<::pir::Value> & inputs,
                                                 const ::pir::AttributeMap & attrs, const std::string & name) {
    if (attrs.count(name)) return IntArrayAttr(attrs, name);
    if (inputs.size() > 1) return ReadAssignValueIntegers(inputs[1]);
    return std::nullopt;
}

int64_t IntAttr(const ::pir::AttributeMap & attrs, const std::string & key, int64_t def = 0) {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
        return def;
    }
    if (auto value = it->second.dyn_cast<::pir::Int64Attribute>()) return value.data();
    if (auto value = it->second.dyn_cast<::pir::Int32Attribute>()) return value.data();
    throw std::invalid_argument("PIR shape attribute requires an integer");
}

std::string StrAttr(const ::pir::AttributeMap & attrs, const std::string & key, const std::string & def = "") {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
        return def;
    }
    return it->second.dyn_cast<::pir::StrAttribute>().AsString();
}

bool BoolAttr(const ::pir::AttributeMap & attrs, const std::string & key, bool def = false) {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
        return def;
    }
    if (auto value = it->second.dyn_cast<::pir::BoolAttribute>()) return value.data();
    const auto integer = IntAttr(attrs, key);
    if (integer != 0 && integer != 1) throw std::invalid_argument("PIR boolean shape attribute must be zero or one");
    return integer != 0;
}

// --- meta tensor helpers -----------------------------------------------------

phi::MetaTensor MakeMeta(::pir::Value v) {
    auto            dt = v.type().dyn_cast<::pir::DenseTensorType>();
    phi::TensorMeta meta(common::make_ddim(common::vectorize(dt.dims())), PirToPhiDtype(dt.dtype()));
    return phi::MetaTensor(meta);
}

::pir::Type MakeType(const phi::MetaTensor & m, ::pir::IrContext * ctx) {
    auto dt = PhiToPirDtype(m.dtype(), ctx);
    if (!dt) {
        return ::pir::Type();
    }
    return ::pir::DenseTensorType::get(ctx, dt, m.dims());
}

bool IsUnary(const std::string & n) {
    static const std::unordered_set<std::string> ops = {
        "pd_op.relu",     "pd_op.sigmoid",       "pd_op.tanh",       "pd_op.exp",        "pd_op.expm1",
        "pd_op.log",      "pd_op.log1p",
        "pd_op.sqrt",     "pd_op.rsqrt",         "pd_op.abs",        "pd_op.neg",        "pd_op.reciprocal",
        "pd_op.sin",      "pd_op.cos",           "pd_op.tan",        "pd_op.sinh",       "pd_op.cosh",
        "pd_op.erf",      "pd_op.floor",         "pd_op.ceil",       "pd_op.round",      "pd_op.sign",
        "pd_op.mish",     "pd_op.shrink",        "pd_op.thresholded_relu", "pd_op.gelu", "pd_op.leaky_relu",
        "pd_op.swish",    "pd_op.hard_sigmoid",  "pd_op.hard_swish", "pd_op.elu",        "pd_op.celu",
        "pd_op.selu",     "pd_op.softplus",      "pd_op.softsign",   "pd_op.is_nan",     "pd_op.clip",
        "pd_op.softmax",  "pd_op.log_softmax",   "pd_op.layer_norm", "pd_op.batch_norm", "pd_op.group_norm",
        "pd_op.rms_norm", "pd_op.instance_norm", "pd_op.scatter_nd", "pd_op.assign", "pd_op.bitwise_not",
    };
    return ops.count(n) > 0;
}

bool IsBinary(const std::string & n) {
    static const std::unordered_set<std::string> ops = {
        "pd_op.add",         "pd_op.subtract", "pd_op.multiply", "pd_op.divide",
        "pd_op.mod",         "pd_op.pow",      "pd_op.elementwise_pow", "pd_op.prelu",
        "pd_op.bitwise_and",  "pd_op.bitwise_or",   "pd_op.bitwise_xor",
        "pd_op.bitwise_left_shift", "pd_op.bitwise_right_shift",
    };
    return ops.count(n) > 0;
}

bool IsNary(const std::string & n) {
    return n == "pd_op.sum_n" || n == "pd_op.mean_n" || n == "pd_op.max_n" || n == "pd_op.min_n";
}

}  // namespace

std::vector<::pir::Type> InferMetaForOp(const std::string &               name,
                                        const std::vector<::pir::Value> & inputs,
                                        const ::pir::AttributeMap &       attrs,
                                        ::pir::AttributeMap *             refined) {
    auto * ctx         = ::pir::IrContext::Instance();
    auto   make_single = [&](const phi::MetaTensor & m) -> std::vector<::pir::Type> {
        return { MakeType(m, ctx) };
    };

    if (name == "pd_op.einsum") {
        const auto eq = attrs.find("equation");
        if (inputs.empty() || eq == attrs.end() || !eq->second.isa<::pir::StrAttribute>()) return {};
        ::pir::Type dtype;
        std::vector<std::vector<int64_t>> shapes;
        for (auto input : inputs) {
            if (!input) return {};
            const auto type = input.type().dyn_cast<::pir::DenseTensorType>();
            if (!type || (dtype && type.dtype() != dtype)) return {};
            dtype = type.dtype();
            shapes.push_back(::common::vectorize(type.dims()));
        }
        const auto dims = ::common::EinsumOutputShape(eq->second.dyn_cast<::pir::StrAttribute>().AsString(), shapes,
            [](int64_t a, int64_t b) { return phi::BroadcastDims({a}, {b}).front(); },
            [](int64_t a, int64_t b) {
                if (a >= 0 && b >= 0 && a != b) throw std::invalid_argument("Einsum diagonal extents must agree");
                return a < 0 ? b : a;
            });
        if (!dims || dims->size() > ::common::DDim::kMaxRank) return {};
        return {::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(*dims))};
    }

    if (name == "pd_op.assign_value") {
        if (!inputs.empty()) throw std::invalid_argument("pd_op.assign_value takes no operands");
        return { InferAssignValueType(attrs) };
    }

    if (IsExtendedNormalization(name)) {
        std::vector<::pir::Type> types;
        for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
        return InferExtendedNormalization(name, types, attrs);
    }

    if (name == "pd_op.layer_norm") {
        std::vector<::pir::Type> types;
        for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
        const auto dims = ValidateLayerNorm(types, attrs);
        return {::pir::DenseTensorType::get(ctx, types[0].cast<::pir::DenseTensorType>().dtype(),
                                           ::common::make_ddim(dims))};
    }

    if (name == "pd_op.deform_conv2d" || name == "pd_op.deform_conv2d_mmt4d") {
        if (inputs.size() != 4 || StrAttr(attrs, "data_format") != "NHWC")
            throw std::invalid_argument("DeformConv requires four operands and NHWC");
        const auto tensor = [&](size_t index) {
            const auto v = inputs[index];
            if (!v || !v.type().isa<::pir::DenseTensorType>())
                throw std::invalid_argument("DeformConv requires dense tensors");
            return v.type().cast<::pir::DenseTensorType>();
        };
        const auto x = tensor(0), w = tensor(1), offset = tensor(2), bias = tensor(3);
        if ((!x.dtype().isa<::pir::Float16Type>() && !x.dtype().isa<::pir::Float32Type>()) ||
            w.dtype() != x.dtype() || offset.dtype() != x.dtype() || !bias.dtype().isa<::pir::Float32Type>() ||
            bias.dims().size() != 1)
            throw std::invalid_argument("DeformConv requires matching floats and a prepared FP32 bias vector");
        const ::common::DeformConvGeometry geometry{IntArrayAttr(attrs, "kernel_size"), IntArrayAttr(attrs, "strides"),
                                                     IntArrayAttr(attrs, "paddings"), IntArrayAttr(attrs, "dilations")};
        const auto channels = bias.dims()[0];
        auto dims = geometry.Output(::common::vectorize(x.dims()), ::common::vectorize(offset.dims()), channels, true);
        if (dims.empty()) throw std::invalid_argument("invalid DeformConv geometry");
        const auto ic = x.dims()[3];
        std::vector<int64_t> expected{channels, ic, geometry.kernel[0], geometry.kernel[1]};
        if (name == "pd_op.deform_conv2d_mmt4d") {
            if (IntArrayAttr(attrs, "logical_weight_shape") != expected)
                throw std::invalid_argument("DeformConv activation and logical weight disagree");
            const auto nb = IntAttr(attrs, "nb"), kb = IntAttr(attrs, "kb");
            if (nb <= 0 || kb <= 0 || IntAttr(attrs, "mb") <= 0)
                throw std::invalid_argument("invalid DeformConv block size");
            const auto k = ic * geometry.kernel[0] * geometry.kernel[1];
            expected = {1, (channels - 1) / nb + 1, (k - 1) / kb + 1, nb, kb};
            if (BoolAttr(attrs, "perm_inner")) std::swap(expected[3], expected[4]);
        }
        if (::common::vectorize(w.dims()) != expected)
            throw std::invalid_argument("invalid DeformConv weight layout");
        return {::pir::DenseTensorType::get(ctx, x.dtype(), ::common::make_ddim(dims))};
    }

    if (name == "pd_op.grid_sample" || name == "pd_op.rotary_embedding") {
        std::vector<::pir::Type> types;
        for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
        auto dims = name == "pd_op.grid_sample" ? ValidateGridSample(types, attrs, false) :
                                                  ValidateRotaryEmbedding(types, attrs, false);
        return {::pir::DenseTensorType::get(ctx, types[0].cast<::pir::DenseTensorType>().dtype(),
                                           ::common::make_ddim(dims))};
    }

    if (name == "pd_op.attention" || name == "pd_op.swin_attention") {
        std::vector<::pir::Type> types;
        for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
        auto dims = name == "pd_op.swin_attention" ? ValidateSwinAttention(types, attrs, false) : ValidateAttention(types, attrs, false);
        return {::pir::DenseTensorType::get(ctx, types[0].cast<::pir::DenseTensorType>().dtype(),
                                           ::common::make_ddim(dims))};
    }

    if (name == "pd_op.yolo_decode") {
        std::vector<::pir::Type> types;
        for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
        auto dims = ValidateYoloDecode(types, attrs, false);
        return {::pir::DenseTensorType::get(ctx, types[0].cast<::pir::DenseTensorType>().dtype(),
                                           ::common::make_ddim(dims))};
    }

    if ((name == "pd_op.quantize_linear" || name == "pd_op.dequantize_linear") && inputs.size() >= 3) {
        const auto data = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto parameter =
            inputs[name == "pd_op.quantize_linear" ? 2 : 1].type().dyn_cast<::pir::DenseTensorType>();
        if (data && parameter) {
            const auto dtype = name == "pd_op.dequantize_linear" ?
                DequantizeResultDtype(attrs, parameter.dtype()) : parameter.dtype();
            return { ::pir::DenseTensorType::get(ctx, dtype, data.dims(), data.data_layout(), data.lod(),
                                                 data.offset()) };
        }
        return {};
    }

    if (name == "pd_op.geglu" || name == "pd_op.swiglu") {
        if (inputs.size() != 2 || !inputs[0] || !inputs[1]) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires two tensor inputs (x, gate)", name);
        }
        const auto x    = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto gate = inputs[1].type().dyn_cast<::pir::DenseTensorType>();
        if (!x || !gate) {
            SPINE_THROW_INVALID_ARGUMENT("{} inputs must be DenseTensorType", name);
        }
        if ((!x.dtype().isa<::pir::Float32Type>() && !x.dtype().isa<::pir::Float16Type>()) ||
            x.dtype() != gate.dtype()) {
            SPINE_THROW_INVALID_ARGUMENT("{} supports matching FP32 or FP16 inputs only", name);
        }
        if (const auto it = attrs.find("precision"); it != attrs.end()) {
            const auto prec = it->second.dyn_cast<::pir::StrAttribute>();
            if (!prec || prec.AsString() != "float") {
                SPINE_THROW_INVALID_ARGUMENT("{} does not support quantized execution", name);
            }
        }
        if (name == "pd_op.geglu") {
            if (const auto it = attrs.find("approximate"); it != attrs.end()) {
                const auto approx = it->second.dyn_cast<::pir::StrAttribute>();
                if (!approx || (approx.AsString() != "none" && approx.AsString() != "tanh")) {
                    SPINE_THROW_INVALID_ARGUMENT("pd_op.geglu approximate must be \"none\" or \"tanh\"");
                }
            }
        }
        if (x.dims().size() < 0 || gate.dims().size() < 0) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires ranked inputs", name);
        }
        const auto x_dims    = ::common::vectorize<int64_t>(x.dims());
        const auto gate_dims = ::common::vectorize<int64_t>(gate.dims());
        if (x_dims.size() != gate_dims.size()) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires same-rank inputs without broadcasting", name);
        }
        std::vector<int64_t> out_dims(x_dims.size(), -1);
        for (size_t i = 0; i < x_dims.size(); ++i) {
            if (x_dims[i] >= 0 && gate_dims[i] >= 0 && x_dims[i] != gate_dims[i]) {
                SPINE_THROW_INVALID_ARGUMENT("{} requires identical input shapes without broadcasting", name);
            }
            out_dims[i] = x_dims[i] >= 0 ? x_dims[i] : gate_dims[i];
        }
        return { ::pir::DenseTensorType::get(ctx, x.dtype(), ::common::make_ddim(out_dims), x.data_layout(), x.lod(),
                                             x.offset()) };
    }

    if (IsUnary(name) && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::UnaryInferMeta(x, &out);
        return make_single(out);
    }

    if (IsBinary(name) && inputs.size() >= 2) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor y = MakeMeta(inputs[1]);
        phi::MetaTensor out;
        phi::BinaryInferMeta(x, y, &out);
        return make_single(out);
    }

    if (IsNary(name)) {
        if (inputs.empty() || !inputs[0]) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires at least one tensor operand", name);
        }
        const auto first_type = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        if (!first_type) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires dense tensor operands", name);
        }
        phi::MetaTensor out = MakeMeta(inputs[0]);
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (!inputs[i]) {
                SPINE_THROW_INVALID_ARGUMENT("{} has an absent operand at slot {}", name, i);
            }
            const auto rhs_type = inputs[i].type().dyn_cast<::pir::DenseTensorType>();
            if (!rhs_type || rhs_type.dtype() != first_type.dtype()) {
                SPINE_THROW_INVALID_ARGUMENT("{} requires matching operand dtypes", name);
            }
            phi::MetaTensor rhs = MakeMeta(inputs[i]);
            phi::MetaTensor merged;
            phi::BinaryInferMeta(out, rhs, &merged);
            out = merged;
        }
        return make_single(out);
    }

    if ((name == "pd_op.mean" || name == "pd_op.sum" || name == "pd_op.max" || name == "pd_op.min" ||
         name == "pd_op.reduce_l2") &&
        inputs.size() >= 1) {
        const auto parameter = ViewParameter(inputs, attrs, "axis");
        if (!parameter && inputs.size() > 1 && inputs[1])
            SPINE_THROW_INVALID_ARGUMENT("Reduction axes must be a constant integer array");
        const auto axis = parameter.value_or(std::vector<int64_t>{});
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::ReduceInferMeta(x, axis, BoolAttr(attrs, "keepdim"), axis.empty(), &out);
        if (name == "pd_op.sum") {
            if (const auto it = attrs.find("dtype"); it != attrs.end()) {
                const auto dtype = it->second.dyn_cast<DataTypeAttribute>();
                if (!dtype) SPINE_THROW_INVALID_ARGUMENT("Sum dtype must be DataTypeAttribute");
                if (dtype.data() != phi::DataType::UNDEFINED) out.set_dtype(dtype.data());
            }
        }
        return make_single(out);
    }

    if (name == "pd_op.dynamic_quantize_linear") {
        if (inputs.size() != 1 || !inputs[0]) SPINE_THROW_INVALID_ARGUMENT("DynamicQuantizeLinear requires one input");
        const auto input = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        auto dtype = phi::DataType::UINT8;
        if (const auto it = attrs.find("dtype"); it != attrs.end()) {
            const auto value = it->second.dyn_cast<DataTypeAttribute>();
            if (!value) SPINE_THROW_INVALID_ARGUMENT("DynamicQuantizeLinear dtype must be DataTypeAttribute");
            dtype = value.data();
        }
        if (!input || (!input.dtype().isa<::pir::Float32Type>() && !input.dtype().isa<::pir::Float16Type>()) ||
            (dtype != phi::DataType::UINT8 && dtype != phi::DataType::INT8))
            SPINE_THROW_INVALID_ARGUMENT("DynamicQuantizeLinear requires F16/F32 to U8 or I8");
        auto * ctx = inputs[0].type().ir_context();
        const auto quantized = PhiToPirDtype(dtype, ctx);
        return {::pir::DenseTensorType::get(ctx, quantized, input.dims()),
                ::pir::DenseTensorType::get(ctx, ::pir::Float32Type::get(ctx), common::make_ddim({})),
                ::pir::DenseTensorType::get(ctx, quantized, common::make_ddim({}))};
    }

    if (name == "pd_op.lstm_recurrence") {
        // Optional bias/initial_h/initial_c slots may be omitted or null placeholders.
        if (inputs.size() < 2 || inputs.size() > 5 || !inputs[0] || !inputs[1])
            SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence requires xw, r and at most 5 operands");
        const auto xw = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto r = inputs[1].type().dyn_cast<::pir::DenseTensorType>();
        if (!xw || !r || (!xw.dtype().isa<::pir::Float32Type>() && !xw.dtype().isa<::pir::Float16Type>()) ||
            (!r.dtype().isa<::pir::Float32Type>() && !r.dtype().isa<::pir::Float16Type>()))
            SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence requires FP32/FP16 xw and r");
        const auto xd = ::common::vectorize(xw.dims());
        const auto rd = ::common::vectorize(r.dims());
        if (xd.size() != 3 || (rd.size() != 2 && rd.size() != 5))
            SPINE_THROW_INVALID_ARGUMENT(
                "pd_op.lstm_recurrence requires rank-3 xw[S,B,4H] and rank-2 r[4H,H] or packed rank-5 r");
        int64_t hidden = 0;
        if (rd.size() == 2) {
            hidden = rd[1];
            if (hidden <= 0 || hidden > std::numeric_limits<int64_t>::max() / 8)
                SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence requires positive non-overflowing hidden_size");
            const int64_t gate = hidden * 4;
            if (rd[0] != gate || (xd[2] >= 0 && xd[2] != gate))
                SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence xw/r dimensions mismatch hidden_size");
        } else {
            if (xd[2] <= 0 || xd[2] % 4 != 0)
                SPINE_THROW_INVALID_ARGUMENT(
                    "pd_op.lstm_recurrence with packed r requires static positive xw[2] divisible by 4");
            hidden = xd[2] / 4;
            if (hidden > std::numeric_limits<int64_t>::max() / 8)
                SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence requires positive non-overflowing hidden_size");
            const bool r_f32 = r.dtype().isa<::pir::Float32Type>();
            const int64_t nb = r_f32 ? 16 : 32;
            const int64_t kb = 8;
            const bool valid_inner = r_f32 ? (rd[3] == kb && rd[4] == nb)
                                           : ((rd[3] == nb && rd[4] == kb) || (rd[3] == kb && rd[4] == nb));
            const int64_t nc = (hidden + nb - 1) / nb;
            const int64_t kc = (hidden + kb - 1) / kb;
            if (rd[0] != 4 || !valid_inner || rd[1] != nc || rd[2] != kc)
                SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence packed r shape mismatch");
        }
        if (inputs.size() > 2 && inputs[2]) {
            const auto b = inputs[2].type().dyn_cast<::pir::DenseTensorType>();
            const auto bd = b ? ::common::vectorize(b.dims()) : std::vector<int64_t>{};
            if (!b || !b.dtype().isa<::pir::Float32Type>() || bd != std::vector<int64_t>{1, hidden * 8})
                SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence bias must be FP32 [1,8*hidden_size]");
        }
        int64_t batch = xd[1];
        for (size_t slot : {size_t(3), size_t(4)}) {
            if (inputs.size() > slot && inputs[slot]) {
                const auto s = inputs[slot].type().dyn_cast<::pir::DenseTensorType>();
                const auto sd = s ? ::common::vectorize(s.dims()) : std::vector<int64_t>{};
                if (!s || s.dtype() != xw.dtype() || sd.size() != 3 || sd[0] != 1 || sd[2] != hidden ||
                    (batch >= 0 && sd[1] >= 0 && batch != sd[1]))
                    SPINE_THROW_INVALID_ARGUMENT("pd_op.lstm_recurrence initial state must be [1, batch, hidden_size]");
                if (batch < 0 && sd[1] >= 0) batch = sd[1];
            }
        }
        auto * ctx = xw.ir_context();
        const auto y_type = ::pir::DenseTensorType::get(ctx, xw.dtype(), ::common::make_ddim({xd[0], 1, batch, hidden}));
        const auto state_type = ::pir::DenseTensorType::get(ctx, xw.dtype(), ::common::make_ddim({1, batch, hidden}));
        return {y_type, state_type, state_type};
    }

    if ((name == "pd_op.argmax" || name == "pd_op.argmin") && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::ArgReduceInferMeta(x, IntAttr(attrs, "axis", 0), BoolAttr(attrs, "keepdims", false), &out);
        if (const auto it = attrs.find("dtype"); it != attrs.end()) {
            const auto dtype = it->second.dyn_cast<DataTypeAttribute>();
            if (!dtype || (dtype.data() != phi::DataType::INT32 && dtype.data() != phi::DataType::INT64))
                SPINE_THROW_INVALID_ARGUMENT("Arg output dtype must be I32 or I64");
            out.set_dtype(dtype.data());
        }
        return make_single(out);
    }

    if (name == "pd_op.logical_not" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::UnaryInferMeta(x, &out);
        out.set_dtype(phi::DataType::BOOL);
        return make_single(out);
    }

    if ((name == "pd_op.equal" || name == "pd_op.greater_than" || name == "pd_op.greater_equal" ||
         name == "pd_op.less_than" || name == "pd_op.less_equal" || name == "pd_op.logical_and" ||
         name == "pd_op.logical_or" || name == "pd_op.logical_xor") &&
        inputs.size() >= 2) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor y = MakeMeta(inputs[1]);
        phi::MetaTensor out;
        phi::BinaryInferMeta(x, y, &out);
        out.set_dtype(phi::DataType::BOOL);
        return make_single(out);
    }

    if (name == "pd_op.where" && inputs.size() >= 3) {
        phi::MetaTensor cond = MakeMeta(inputs[0]);
        phi::MetaTensor x    = MakeMeta(inputs[1]);
        phi::MetaTensor y    = MakeMeta(inputs[2]);
        phi::MetaTensor out;
        phi::WhereInferMeta(cond, x, y, &out);
        return make_single(out);
    }

    if (name == "pd_op.pad" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::PadInferMeta(x, IntArrayAttr(attrs, "paddings"), StrAttr(attrs, "mode", "constant"), &out);
        return make_single(out);
    }

    if (name == "pd_op.tile" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::TileInferMeta(x, IntArrayAttr(attrs, "repeat_times"), &out);
        return make_single(out);
    }

    if (((name == "pd_op.resize1d" || name == "pd_op.resize2d" || name == "pd_op.resize3d") || name == "pd_op.depth_to_space") && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::ResizeInferMeta(x, IntArrayAttr(attrs, "out_shape"), &out);
        return make_single(out);
    }

    if ((name == "pd_op.conv1d_transpose" || name == "pd_op.conv2d_transpose" || name == "pd_op.conv3d_transpose") && inputs.size() >= 2) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor w = MakeMeta(inputs[1]);
        phi::MetaTensor out;
        phi::ConvTransposeInferMeta(x, w, IntArrayAttr(attrs, "strides"), IntArrayAttr(attrs, "paddings"),
                                    IntArrayAttr(attrs, "output_padding"),
                                    IntAttr(attrs, "groups", 1), IntArrayAttr(attrs, "dilations"),
                                    IntArrayAttr(attrs, "output_size"), StrAttr(attrs, "data_format", "NCHW"),
                                    StrAttr(attrs, "padding_algorithm", "NOTSET"), &out);
        out.set_dtype(PirToPhiDtype(QuantizedDenseResultDtype(inputs, attrs)));
        return make_single(out);
    }

    if (name == "pd_op.gather") {
        if (inputs.size() != 2) throw std::invalid_argument("Gather requires data and index operands");
        phi::MetaTensor x = MakeMeta(inputs[0]);
        const auto index_type = inputs[1].type().dyn_cast<::pir::DenseTensorType>();
        if (!index_type || (!index_type.dtype().isa<::pir::Int32Type>() &&
                            !index_type.dtype().isa<::pir::Int64Type>())) {
            throw std::invalid_argument("Gather indices must be an INT32 or INT64 tensor");
        }
        auto index_shape = ::common::vectorize<int64_t>(index_type.dims());
        if (GatherIndexIsScalar(attrs, index_shape)) index_shape.clear();
        phi::TensorMeta index_meta(common::make_ddim(index_shape), PirToPhiDtype(index_type.dtype()));
        phi::MetaTensor index(index_meta), out;
        phi::GatherInferMeta(x, index, GatherAxis(attrs, static_cast<int64_t>(x.dims().size())), &out);
        return make_single(out);
    }

    if (name == "pd_op.gather_elements") {
        if (inputs.size() != 2 || !inputs[0] || !inputs[1])
            throw std::invalid_argument("GatherElements requires data and index operands");
        const auto data_type  = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto index_type = inputs[1].type().dyn_cast<::pir::DenseTensorType>();
        if (!data_type || !index_type ||
            (!index_type.dtype().isa<::pir::Int32Type>() && !index_type.dtype().isa<::pir::Int64Type>())) {
            throw std::invalid_argument("GatherElements indices must be an INT32 or INT64 tensor");
        }
        const auto data_rank  = static_cast<int64_t>(data_type.dims().size());
        const auto index_rank = static_cast<int64_t>(index_type.dims().size());
        if (data_rank <= 0 || data_rank != index_rank) {
            throw std::invalid_argument("GatherElements requires matching rank >= 1");
        }
        (void) GatherAxis(attrs, data_rank);
        return { ::pir::DenseTensorType::get(ctx, data_type.dtype(), index_type.dims(), data_type.data_layout(),
                                             data_type.lod(), data_type.offset()) };
    }

    if (name == "pd_op.slice" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::SliceInferMeta(x, IntArrayAttr(attrs, "starts"), IntArrayAttr(attrs, "ends"), IntArrayAttr(attrs, "axes"),
                            IntArrayAttr(attrs, "strides"), &out);
        return make_single(out);
    }

    if (name == "pd_op.squeeze" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        const auto argument = ViewParameter(inputs, attrs, "axis");
        if (!argument && inputs.size() > 1 && inputs[1]) return {};
        const auto axes = argument.value_or(std::vector<int64_t>{});
        // Omitted axes can change rank when a symbolic extent later becomes one.
        // Keep the declared result until current runtime extents are available.
        const auto dims = ::common::vectorize(x.dims());
        if (axes.empty() && std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d < 0; })) return {};
        phi::SqueezeInferMeta(x, axes, &out);
        return make_single(out);
    }

    if (name == "pd_op.unsqueeze" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        const auto argument = ViewParameter(inputs, attrs, "axis");
        if (!argument) return {};
        phi::UnsqueezeInferMeta(x, *argument, &out);
        return make_single(out);
    }

    if ((name == "pd_op.matmul" || name == "pd_op.matmul_integer") && inputs.size() >= 2) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor y = MakeMeta(inputs[1]);
        phi::MetaTensor out;
        // InferMeta and InferSymbolicShape share the canonical transpose flags;
        // RHS logical N is its free axis, not always the trailing physical dim.
        phi::MatMulInferMeta(x, y, BoolAttr(attrs, "transA", false), BoolAttr(attrs, "transB", false), &out);
        out.set_dtype(name == "pd_op.matmul_integer" ? ::phi::DataType::INT32 : PirToPhiDtype(MatmulResultDtype(inputs, attrs)));
        return make_single(out);
    }

    if ((name == "pd_op.conv1d" || name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" ||
         name == "pd_op.conv3d") && inputs.size() >= 2) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor w = MakeMeta(inputs[1]);
        const int expected_rank = name == "pd_op.conv1d" ? 3 : name == "pd_op.conv3d" ? 5 : 4;
        if (x.dims().size() != expected_rank || w.dims().size() != expected_rank)
            throw std::invalid_argument("Conv operand ranks must match the semantic op's spatial rank");
        phi::MetaTensor out;
        std::vector<int64_t> pads;
        phi::ConvInferMeta(x, w, IntArrayAttr(attrs, "strides"), IntArrayAttr(attrs, attrs.count("paddings") ? "paddings" : "pads"),
                             IntArrayAttr(attrs, "dilations"), static_cast<int>(IntAttr(attrs, "groups", IntAttr(attrs, "group", 1))),
                             StrAttr(attrs, "data_format", "NCHW"), &out, StrAttr(attrs, "padding_algorithm", "NOTSET"), &pads);
        if (refined && !pads.empty()) {
            std::vector<::pir::Attribute> values;
            for (auto pad : pads) values.push_back(::pir::Int64Attribute::get(ctx, pad));
            (*refined)["paddings"] = (*refined)["pads"] = ::pir::ArrayAttribute::get(ctx, values);
        }
        out.set_dtype(PirToPhiDtype(QuantizedDenseResultDtype(inputs, attrs)));
        return make_single(out);
    }

    if ((IsLocalAveragePool(name) || IsLocalMaxPool(name) ||
         name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max") && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        const auto ceil_mode = IntAttr(attrs, "ceil_mode", 0);
        if (ceil_mode != 0 && ceil_mode != 1) throw std::invalid_argument("Pool ceil_mode must be zero or one");
        phi::PoolNdInferMeta(x, IntArrayAttr(attrs, "kernel_size"), IntArrayAttr(attrs, "strides"),
                             IntArrayAttr(attrs, "paddings"), name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max",
                             StrAttr(attrs, "data_format", "NCHW"), &out, IntArrayAttr(attrs, "dilations"), ceil_mode != 0,
                             StrAttr(attrs, "padding_algorithm", "NOTSET"));
        return make_single(out);
    }

    if (name == "pd_op.concat" && !inputs.empty()) {
        std::vector<const phi::MetaTensor *> xs;
        std::vector<phi::MetaTensor>         storage;
        storage.reserve(inputs.size());
        for (auto v : inputs) {
            storage.push_back(MakeMeta(v));
            xs.push_back(&storage.back());
        }
        phi::MetaTensor out;
        phi::ConcatInferMeta(xs, IntAttr(attrs, "axis", 0), &out);
        return make_single(out);
    }

    if (name == "pd_op.split" && inputs.size() >= 1) {
        phi::MetaTensor              x = MakeMeta(inputs[0]);
        auto sections = IntArrayAttr(attrs, "split");
        if (sections.empty()) sections = IntArrayAttr(attrs, "sections");
        // A symbolic-only import can retain its unloaded section operand.
        if (sections.empty() && inputs.size() > 1 && inputs[1]) return {};
        const auto count = sections.empty() ? IntAttr(attrs, "num_outputs", IntAttr(attrs, "num", 0)) :
                                             static_cast<int64_t>(sections.size());
        if (count <= 0) return {};
        std::vector<phi::TensorMeta> outs(static_cast<size_t>(count));
        phi::SplitInferMeta(x, sections, IntAttr(attrs, "axis", 0), &outs, attrs.count("num_outputs") != 0);
        std::vector<::pir::Type> types;
        types.reserve(outs.size());
        for (auto & m : outs) {
            types.push_back(MakeType(phi::MetaTensor(m), ctx));
        }
        return types;
    }

    if (name == "pd_op.transpose" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::TransposeInferMeta(x, IntArrayAttr(attrs, "perm"), &out);
        return make_single(out);
    }

    if (name == "pd_op.shape64" && inputs.size() == 1) {
        const auto source = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        return {::pir::DenseTensorType::get(ctx, ::pir::Int64Type::get(ctx),
                                           common::make_ddim({static_cast<int64_t>(source.dims().size())}))};
    }

    if (name == "pd_op.reshape" && inputs.size() >= 1) {
        if (!attrs.count("shape") && inputs.size() == 2 && inputs[1]) {
            auto * source = inputs[1].defining_op();
            if (source && source->name() == "pd_op.shape64" && source->num_operands() == 1) {
                const auto shape = source->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
                const auto input = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
                // Unknown source dimensions are values, not multiple inferred
                // reshape slots. Preserve their rank until runtime inference.
                auto dims = common::vectorize(shape.dims());
                if (!BoolAttr(attrs, "allowzero", false)) {
                    for (size_t i = 0; i < dims.size(); ++i) {
                        if (dims[i] == 0) {
                            if (i >= static_cast<size_t>(input.dims().size()))
                                throw std::invalid_argument("Reshape zero axis exceeds input rank");
                            dims[i] = input.dims()[i];
                        }
                    }
                }
                const auto type = ::pir::DenseTensorType::get(ctx, input.dtype(), common::make_ddim(dims));
                (void)GetReshapeResultRoles(attrs, type);
                return {type};
            }
        }
        // A runtime shape operand does not describe a scalar reshape. Keep
        // the imported result type until that operand's values are known.
        const auto shape = ViewParameter(inputs, attrs, "shape");
        if (!shape) {
            return {};
        }
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::ReshapeInferMeta(x, *shape, &out, BoolAttr(attrs, "allowzero", false));
        auto types = make_single(out);
        (void)GetReshapeResultRoles(attrs, types.front());
        return types;
    }

    if (name == "pd_op.flatten" && inputs.size() >= 1) {
        phi::MetaTensor x = MakeMeta(inputs[0]);
        phi::MetaTensor out;
        phi::FlattenInferMeta(x, IntAttr(attrs, "start_axis", 0), IntAttr(attrs, "stop_axis", -1), &out);
        return make_single(out);
    }

    if (name == "pd_op.cast" && inputs.size() >= 1 && inputs[0]) {
        const auto input = inputs[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto it    = attrs.find("dtype");
        if (!input || it == attrs.end()) return {};
        const auto dtype_attr = it->second.dyn_cast<paddle::dialect::DataTypeAttribute>();
        if (!dtype_attr) return {};
        const auto out_dtype = PhiToPirDtype(dtype_attr.data(), ctx);
        if (!out_dtype) return {};
        return { ::pir::DenseTensorType::get(ctx, out_dtype, input.dims(), input.data_layout(),
                                             input.lod(), input.offset()) };
    }

    // TODO(shape-infer): the following pd_op have no static InferMeta yet —
    //   - gather_nd.
    //   - SpacemiT custom: window_partition / window_reverse.
    return {};
}

}  // namespace dialect
}  // namespace paddle

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::InferMetaInterface)
