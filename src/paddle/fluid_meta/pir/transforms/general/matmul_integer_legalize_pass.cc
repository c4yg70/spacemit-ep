// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_integer_legalize_pass.h"

#include "paddle/common/matmul_integer.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using static_tensor::Dims;

bool IsMetadata(const std::string & key) {
    return key == "sym_shape_str" || key == "source_name" || key == "source_domain" ||
           key == "source_opset" || key.rfind("spine.", 0) == 0;
}

bool MatrixOperands(Operation * dot, const TensorDataContext & constants, int * product_bound) {
    if (dot->num_operands() != 4 || dot->num_results() != 1 || !dot->operand_source(0) ||
        !dot->operand_source(1) || !ValueDtype(dot->result(0)).isa<Int32Type>()) return false;
    for (const auto & attr : dot->attributes()) if (!IsMetadata(attr.first)) return false;
    const auto a = ValueDims(dot->operand_source(0)), b = ValueDims(dot->operand_source(1));
    if (a.size() < 2 || b.size() != 2 || b[0] <= 0 || b[1] <= 0 || (a.back() >= 0 && a.back() != b[0]))
        return false;
    const auto output = ValueDims(dot->result(0));
    if (output.size() != a.size()) return false;
    for (size_t i = 0; i < output.size(); ++i) {
        const auto expected = i + 1 == output.size() ? b[1] : a[i];
        if (output[i] >= 0 && expected >= 0 && output[i] != expected) return false;
    }
    *product_bound = 1;
    for (unsigned slot : {0u, 1u}) {
        const auto dtype = ValueDtype(dot->operand_source(slot));
        if (!dtype.isa<Int8Type>() && !dtype.isa<UInt8Type>()) return false;
        const auto zero = dot->operand_source(slot + 2);
        std::string_view bytes;
        if (zero) {
            if (ValueDtype(zero) != dtype) return false;
            const auto shape = ValueDims(zero);
            if (shape.size() > 1 || (!shape.empty() && shape.front() != 1 &&
                (slot == 0 || shape.front() != b[1] || !constants.IsInitializer(zero)))) return false;
            if (const auto * data = constants.Find(zero); data && constants.IsInitializer(zero)) {
                if (data->size() != static_cast<size_t>(shape.empty() ? 1 : shape.front())) return false;
                bytes = {reinterpret_cast<const char *>(data->data()), data->size()};
            }
        }
        *product_bound *= ::common::matmul_integer::Magnitude(dtype.isa<Int8Type>(), bool(zero), bytes);
    }
    return true;
}

Value ScalarZero(Type dtype, Block & block, TensorDataContext & constants) {
    auto zero = constants.RegisterConstant(block, DenseTensorType::get(
        dtype.ir_context(), dtype, ::common::make_ddim({})), {0});
    return zero;
}

void LowerExactDot(Operation * dot, Block & block, TensorDataContext & constants, std::vector<Value> & outputs) {
    auto * ctx = dot->ir_context();
    const auto f32 = Float32Type::get(ctx);
    const auto centered = [&](unsigned slot) {
        auto data = dot->operand_source(slot), zero = dot->operand_source(slot + 2);
        if (!zero) zero = ScalarZero(ValueDtype(data), block, constants);
        auto dims = ValueDims(zero);
        if (dims == Dims{1}) {
            Builder builder(ctx, &block, Block::Iterator(*dot));
            zero = builder.Build<paddle::dialect::SqueezeOp>(zero, Dims{0}).result(0);
            dims.clear();
        }
        const auto count = dims.empty() ? 1 : dims.front();
        auto scale = constants.RegisterF32(&block, dims, std::vector<float>(count, 1.f));
        AttributeMap attrs{{"quantize_type", StrAttribute::get(ctx, dims.empty() ? "pertensor" : "perchannel")},
                           {"dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32)}};
        if (!dims.empty()) attrs["axis"] = Int64Attribute::get(ctx, 1);
        return CreateOpBefore(dot, block, "pd_op.dequantize_linear", {data, scale, zero}, attrs,
                              qdq::WithDtype(data, f32))->result(0);
    };
    auto * mm = CreateOpBefore(dot, block, "pd_op.matmul", {centered(0), centered(1)},
                               {{"transA", BoolAttribute::get(ctx, false)}, {"transB", BoolAttribute::get(ctx, false)}},
                               qdq::WithDtype(dot->result(0), f32));
    CopySourceProvenance(dot->result(0), mm->result(0));
    Builder builder(ctx, &block, Block::Iterator(*dot));
    auto cast = builder.Build<paddle::dialect::CastOp>(mm->result(0), phi::DataType::INT32);
    ReplaceValueAndOutputs(dot->result(0), cast.result(0), &outputs);
    dot->Erase();
}

// A source Mul is ordinary FP32 multiplication. Encoded, activated or legacy
// axis-broadcast forms cannot supply the dequantization multiplier.
Value OtherMulOperand(Operation * op, Value input) {
    if (!IsNamed(op, "pd_op.multiply") || op->num_operands() != 2 || op->num_results() != 1 ||
        !ValueDtype(op->result(0)).isa<Float32Type>()) return {};
    for (const auto & [key, attr] : op->attributes()) {
        if (IsMetadata(key)) continue;
        if (key == "precision" && attr.isa<StrAttribute>() && attr.dyn_cast<StrAttribute>().AsString() == "float") continue;
        return {};
    }
    if (op->operand_source(0) == input) return op->operand_source(1);
    if (op->operand_source(1) == input) return op->operand_source(0);
    return {};
}

bool FuseScaledDot(Operation * dot, Block & block, TensorDataContext & constants,
                   std::vector<Value> & outputs, std::unordered_map<Operation *, Operation *> & signed_quantizers) {
    const auto codes = dot->operand_source(0), weight = dot->operand_source(1);
    auto * quantizer = codes.defining_op();
    if (!IsNamed(quantizer, "pd_op.dynamic_quantize_linear") || quantizer->num_results() != 3 ||
        quantizer->num_operands() != 1 || quantizer->HasAttribute("min_scale") || codes != quantizer->result(0) ||
        dot->operand_source(2) != quantizer->result(2) || !ValueDtype(quantizer->result(1)).isa<Float32Type>() ||
        !static_tensor::Private(dot->result(0), &outputs)) return false;
    auto * cast = dot->result(0).first_use().owner();
    if (!IsNamed(cast, "pd_op.cast") || cast->num_operands() != 1 || cast->num_results() != 1 ||
        !ValueDtype(cast->result(0)).isa<Float32Type>() || !static_tensor::Private(cast->result(0), &outputs)) return false;
    auto * scaled = cast->result(0).first_use().owner();
    const auto multiplier = OtherMulOperand(scaled, cast->result(0));
    if (!multiplier || ValueDims(scaled->result(0)) != ValueDims(dot->result(0))) return false;
    const auto weight_scale = OtherMulOperand(multiplier.defining_op(), quantizer->result(1));
    if (!weight_scale || !ValueDtype(weight_scale).isa<Float32Type>() || !constants.IsInitializer(weight_scale)) return false;
    const auto shape = ValueDims(weight_scale);
    const auto columns = ValueDims(weight)[1];
    if ((!shape.empty() && shape != Dims{1} && shape != Dims{columns}) ||
        !MatmulInt32AccumulationSafe(weight, false, constants))
        return false;
    const auto scales = constants.Read(weight_scale);
    if (scales.size() != static_cast<size_t>(shape.empty() ? 1 : shape.front())) return false;
    const auto max_scale = MaxDynamicActivationScale(quantizer);
    const bool fuse_scale = std::all_of(scales.begin(), scales.end(), [max_scale](double w) {
        return DynamicDenseScaleSafe(w, max_scale);
    });
    auto weight_zero = dot->operand_source(3);
    if (weight_zero) {
        const auto zeros = constants.Read(weight_zero);
        if (!constants.IsInitializer(weight_zero) || zeros.empty() ||
            std::any_of(zeros.begin(), zeros.end(), [](double v) { return v != 0; })) return false;
    }
    // The signed DQL subtracts 128 from both the U8 codes and zero point.
    // Preserve the U8 producer for any other observers, and share its signed
    // counterpart across projections fed by the same activation.
    auto * ctx = dot->ir_context();
    auto * signed_q = quantizer;
    if (ValueDtype(codes).isa<UInt8Type>()) {
        auto & cached = signed_quantizers[quantizer];
        if (!cached) {
            Builder builder(ctx, &block, Block::Iterator(*quantizer));
            auto attrs = quantizer->attributes();
            attrs["dtype"] = paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT8);
            cached = builder.Build<paddle::dialect::DynamicQuantizeLinearOp>(
                quantizer->operand_source(0), attrs).operation();
        }
        signed_q = cached;
    }
    // An arbitrary ONNX Mul can carry a signed multiplier or one whose FP32
    // product underflows/overflows. Keep that Mul on the original cast dot.
    const auto unit = fuse_scale ? Value{} : constants.RegisterF32(&block, {}, {1.f});
    const bool per_channel = fuse_scale && !shape.empty() && shape[0] > 1;
    if (!weight_zero || (!per_channel && ValueDims(weight_zero).size() == 1 && ValueDims(weight_zero)[0] > 1))
        weight_zero = ScalarZero(ValueDtype(weight), block, constants);
    auto * output = fuse_scale ? DenseRealOutput(scaled, &outputs) : cast;
    auto result = output->result(0);
    AttributeMap attrs{{"transA", BoolAttribute::get(ctx, false)}, {"transB", BoolAttribute::get(ctx, false)},
                       {"precision", StrAttribute::get(ctx, "int8")},
                       {"out_dtype", paddle::dialect::DataTypeAttribute::get(ctx,
                           ValueDtype(result).isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32)},
                       {"quantize_type_0", StrAttribute::get(ctx, "pertensor")},
                       {"quantize_type_1", StrAttribute::get(ctx, per_channel ? "perchannel" : "pertensor")}};
    if (per_channel) attrs["quant_axis_1"] = Int64Attribute::get(ctx, 1);
    auto * mm = CreateOpBefore(cast, block, "pd_op.matmul",
        {signed_q->result(0), weight, {}, fuse_scale ? signed_q->result(1) : unit, signed_q->result(2),
         fuse_scale ? weight_scale : unit, weight_zero, {}, {}}, attrs, result.type());
    CopySourceProvenance(dot->result(0), mm->result(0));
    ReplaceValueAndOutputs(result, mm->result(0), &outputs);
    if (fuse_scale) {
        if (output != scaled) output->Erase();
        scaled->Erase();
    }
    cast->Erase();
    dot->Erase();
    return true;
}

class MatmulIntegerLegalizePass : public Pass {
 public:
    explicit MatmulIntegerLegalizePass(bool allow_scaled_dot) :
        Pass("matmul_integer_legalize_pass", 1), allow_scaled_dot_(allow_scaled_dot) {}
    void Run(Operation * module) override {
        if (!::pir::GraphTensors(*this) || !::pir::GraphOutputs(*this)) return;
        auto & block = module->dyn_cast<ModuleOp>().block();
        auto & constants = *::pir::GraphTensors(*this);
        auto & outputs = *::pir::GraphOutputs(*this);
        std::vector<Operation *> matrices;
        for (auto & op : block) if (IsNamed(&op, "pd_op.matmul_integer")) matrices.push_back(&op);
        std::unordered_map<Operation *, Operation *> signed_quantizers;
        for (auto * dot : matrices) {
            int product_bound;
            if (!MatrixOperands(dot, constants, &product_bound)) continue;
            if (allow_scaled_dot_ && FuseScaledDot(dot, block, constants, outputs, signed_quantizers)) continue;
            if (::common::matmul_integer::ExactInFloat(ValueDims(dot->operand_source(1))[0], product_bound))
                LowerExactDot(dot, block, constants, outputs);
        }
        // Source scales are identical in either encoding. Delay remapping until
        // every MatMulInteger has matched its own original DQL's three SSA results.
        for (const auto & [source, rebased] : signed_quantizers) {
            if (source->result(1).type() != rebased->result(1).type()) continue;
            // A U8 DQ consuming the same DQL triplet computes (q - zp) * scale,
            // which is bit-identical to ((q - 128) - (zp - 128)) * scale on the
            // signed DQL, allowing DCE to drop the duplicate U8 quantizer.
            std::vector<Operation *> dq_users;
            for (auto use = source->result(0).use_begin(); use != source->result(0).use_end(); ++use) {
                auto * dq = use->owner();
                if (use->index() == 0 && IsNamed(dq, "pd_op.dequantize_linear") && dq->num_operands() == 3 &&
                    dq->operand_source(1) == source->result(1) && dq->operand_source(2) == source->result(2)) {
                    dq_users.push_back(dq);
                }
            }
            for (auto * dq : dq_users) {
                dq->operand(0).set_source(rebased->result(0));
                dq->operand(1).set_source(rebased->result(1));
                dq->operand(2).set_source(rebased->result(2));
            }
            ReplaceValueAndOutputs(source->result(1), rebased->result(1), &outputs);
        }
    }

 private:
    bool allow_scaled_dot_;
};
}  // namespace

std::unique_ptr<Pass> CreateMatmulIntegerLegalizePass(bool allow_scaled_dot) {
    return std::make_unique<MatmulIntegerLegalizePass>(allow_scaled_dot);
}
}  // namespace pir
