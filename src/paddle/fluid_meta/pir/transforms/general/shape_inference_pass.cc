// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"

#include <algorithm>
#include <sstream>
#include <vector>

#include "core/spine_exception.h"
#include "paddle/common/shape_expression.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

bool ShapeInputData::TryApply(const Block & current, InferSymbolicShapeContext & context,
                              const TensorDataContext & source) const {
    if (&current != block || &source != constants || current.args_size() != arg_count) return false;
    // Validate every slot before writing any fact to the new context.
    for (const auto & entry : entries) {
        const auto arg = current.arg(entry.index);
        if (arg != entry.arg || arg.type() != entry.type || !context.HasShapeOrDataForValue(arg)) return false;
    }
    for (const auto & entry : entries) {
        const auto & shape = context.GetShapeOrDataForValue(entry.arg).shape();
        context.SetShapeOrDataForValue(entry.arg, symbol::TensorShapeOrDataDimExprs(shape, entry.data));
    }
    return true;
}

void SeedShapeData(const Block & block, InferSymbolicShapeContext & context, const TensorDataContext * constants,
                   const TensorDataContext::RuntimeDataScope * runtime, ShapeInputData * inputs) {
    if (!constants && !runtime) return;
    if (runtime) inputs = nullptr;
    if (inputs && inputs->block) {
        if (inputs->TryApply(block, context, *constants)) return;
        inputs = nullptr;
    }
    for (uint32_t i = 0; i < block.args_size(); ++i) {
        const auto arg = block.arg(i);
        if (!context.HasShapeOrDataForValue(arg)) continue;
        const auto & entry = context.GetShapeOrDataForValue(arg);
        if (!entry.isa<symbol::TensorShapeOrDataDimExprs>() || entry.shape().size() > 1) continue;
        const auto dtype = ValueDtype(arg);
        if (!dtype.isa<Int32Type>() && !dtype.isa<Int64Type>()) continue;
        std::vector<int64_t> values;
        constexpr auto limit = ::common::shape_expr::kMaxElements;
        const bool read = runtime ? runtime->ReadInt64(arg, &values, limit) :
                                    constants->IsInitializer(arg) && constants->ReadInt64(arg, &values, limit);
        if (!read) continue;
        std::vector<symbol::DimExpr> data(values.begin(), values.end());
        context.SetShapeOrDataForValue(arg, symbol::TensorShapeOrDataDimExprs(entry.shape(), data));
        if (inputs) inputs->entries.push_back({i, arg, arg.type(), std::move(data)});
    }
    if (inputs) {
        inputs->block = &block;
        inputs->constants = constants;
        inputs->arg_count = block.args_size();
    }
}

namespace {
using Dims = std::vector<int64_t>;

bool Concrete(const Dims & dims) {
    return std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d >= 0; });
}

// Only this invocation's target can authorize an operand-driven Reshape. A
// previous result type or a partially resolved vector cannot serve as evidence.
bool ReadTarget(Operation & op, const InferSymbolicShapeContext & context, AttributeMap & attrs) {
    if (op.num_operands() != 2 || !op.operand_source(1) || op.num_results() != 1) return false;
    const auto value = op.operand_source(1);
    const auto type = AsTensorType(value);
    if (!type || type.dims().size() != 1 || type.dims()[0] < 0 || type.dims()[0] > ::common::DDim::kMaxRank ||
        (!type.dtype().isa<Int32Type>() && !type.dtype().isa<Int64Type>()) ||
        !context.HasShapeOrDataForValue(value)) return false;
    const auto & entry = context.GetShapeOrDataForValue(value);
    if (!entry.isa<symbol::TensorShapeOrDataDimExprs>() || !entry.data() ||
        entry.data()->size() != static_cast<size_t>(type.dims()[0])) return false;
    std::vector<Attribute> target;
    for (const auto & dim : *entry.data()) {
        if (!dim.isa<int64_t>()) return false;
        target.push_back(Int64Attribute::get(op.ir_context(), dim.Get<int64_t>()));
    }
    // AttributeMap is local. InferMeta validates zero/-1, divisibility and
    // overflow the same way for constants and dynamically supplied targets.
    attrs["shape"] = ArrayAttribute::get(op.ir_context(), target);
    return true;
}

std::string PrintShape(const Dims & dims) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < dims.size(); ++i) out << (i ? "," : "") << dims[i];
    return out.str() + "]";
}

void CommitShape(Operation & op, uint32_t i, DenseTensorType meta, InferSymbolicShapeContext & context, bool bound) {
    auto result = op.result(i);
    const auto type = AsTensorType(result);
    if (!type) return;
    const auto * fact = context.HasShapeOrDataForValue(result) ? &context.GetShapeOrDataForValue(result) : nullptr;
    const bool symbolic = fact && fact->isa<symbol::TensorShapeOrDataDimExprs>();
    if (!meta && !symbolic) {
        SPINE_EXPECT(!bound, "{} #{} result {} lacks shape inference", op.name(), op.id(), i);
        return;
    }
    Dims dims;
    if (meta) dims = ::common::vectorize(meta.dims());
    if (symbolic) {
        Dims inferred;
        for (const auto & d : fact->shape()) inferred.push_back(d.isa<int64_t>() ? d.Get<int64_t>() : -1);
        if (!meta) dims = inferred;
        bool conflict = dims.size() != inferred.size();
        for (size_t axis = 0; axis < dims.size() && !conflict; ++axis) {
            conflict = dims[axis] >= 0 && inferred[axis] >= 0 && dims[axis] != inferred[axis];
        }
        if (conflict)
            SPINE_THROW_INVALID_ARGUMENT("{} #{} result {} InferMeta {} conflicts with symbolic shape {}",
                                         op.name(), op.id(), i, PrintShape(dims), PrintShape(inferred));
        for (size_t axis = 0; axis < dims.size(); ++axis)
            if (dims[axis] < 0) dims[axis] = inferred[axis];
    }
    SPINE_EXPECT(!bound || Concrete(dims), "{} #{} result {} has unresolved shape {}",
                 op.name(), op.id(), i, PrintShape(dims));
    result.set_type(DenseTensorType::get(op.ir_context(), type.dtype(), ::common::make_ddim(dims),
                                         type.data_layout(), type.lod(), type.offset()));
    if (!symbolic) {
        context.SetSymbolForValueByStaticShape(result);
    } else if (meta) {
        auto refined = fact->shape();
        bool changed = false;
        for (size_t axis = 0; axis < dims.size(); ++axis) {
            if (dims[axis] >= 0 && !refined[axis].isa<int64_t>()) {
                refined[axis] = symbol::DimExpr(dims[axis]);
                changed = true;
            }
        }
        if (changed) {
            symbol::TensorShapeOrDataDimExprs updated(refined);
            if (fact->data()) updated.SetData(*fact->data());
            context.SetShapeOrDataForValue(result, updated);
        }
    }
}

void InferBlock(Block & block, InferSymbolicShapeContext & context, bool bound) {
    for (auto & op : block) {
        for (auto & region : op)
            for (auto & nested : region) InferBlock(nested, context, bound);
        if (auto init = op.dyn_cast<paddle::dialect::ModuleInitOp>()) {
            SPINE_EXPECT(!init.body()->empty(), "module_init must end with cf.yield");
            auto & yield = init.body()->back();
            SPINE_EXPECT(yield.isa<YieldOp>() && yield.num_operands() == op.num_results(),
                         "module_init yield/result count mismatch");
            for (uint32_t i = 0; i < op.num_results(); ++i) {
                const auto value = yield.operand_source(i);
                op.result(i).set_type(value.type());
                context.SetShapeOrDataForValue(op.result(i), context.GetShapeOrDataForValue(value));
            }
            continue;
        }
        if (!op.num_results()) continue;
        // DDim(-1) has no axes to vectorize. Defer the dependent chain until
        // binding supplies its rank instead of manufacturing a scalar or [0].
        if (!bound) {
            const auto operands = op.operands_source();
            if (std::any_of(operands.begin(), operands.end(), [](Value value) {
                    if (!value) return false;
                    auto type = AsTensorType(value);
                    return type && type.dims().size() < 0;
                })) continue;
        }
        auto attrs = op.attributes();
        const bool dynamic = op.name() == "pd_op.reshape" && !op.HasAttribute("shape");
        const bool ready = !dynamic || ReadTarget(op, context, attrs);
        if (bound && !ready)
            SPINE_THROW_INVALID_ARGUMENT("pd_op.reshape #{} requires a resolved I32/I64 vector of rank <= {} "
                                         "(missing binding, invalid index/cast/arithmetic or {}-element analysis limit)",
                                         op.id(), ::common::DDim::kMaxRank, ::common::shape_expr::kMaxElements);
        auto meta = op.dyn_cast<paddle::dialect::InferMetaInterface>();
        std::vector<Type> types;
        if (meta && ready) {
            types = meta.InferMeta(op.operands_source(), &attrs);
            SPINE_EXPECT(types.empty() || types.size() == op.num_results(), "{} #{} result count mismatch", op.name(), op.id());
            for (const char * key : { "paddings", "pads" }) {
                if (attrs.count(key) && attrs.at(key) != op.attribute(key)) op.set_attribute(key, attrs.at(key));
            }
        }
        if (auto symbolic = op.dyn_cast<InferSymbolicShapeInterface>()) {
            SPINE_EXPECT(symbolic.InferSymbolicShape(&context), "{} #{} symbolic shape inference failed", op.name(), op.id());
        }
        for (uint32_t i = 0; i < op.num_results(); ++i) {
            const auto inferred = types.empty() || !types[i] ? DenseTensorType{} : types[i].dyn_cast<DenseTensorType>();
            CommitShape(op, i, inferred, context, bound);
        }
    }
}

class ShapeInferencePass : public Pass {
  public:
    ShapeInferencePass(const TensorDataContext * constants = nullptr, bool bound = false,
                       const TensorDataContext::RuntimeDataScope * runtime = nullptr, ShapeInputData * inputs = nullptr) :
        Pass("shape_inference_pass", 1), constants_(constants), bound_(bound), runtime_(runtime),
        inputs_(bound ? nullptr : inputs) {}

    bool CanApplyOn(Operation * op) const override { return op->isa<ModuleOp>(); }

    void Run(Operation * op) override {
        auto module = op->dyn_cast<ModuleOp>();
        auto & analysis = ShapeAnalysisManager::Instance().Get(module.program());
        auto context = analysis.NewInferenceContext(module.block());
        const auto * constants = constants_ ? constants_ :
            (::pir::GraphTensors(*this));
        if (bound_) {
            for (auto arg : module.block().args()) {
                const auto type = AsTensorType(arg);
                SPINE_EXPECT(!type || (type.dims().size() >= 0 && Concrete(ValueDims(arg))),
                             "Shape binding requires known input ranks and dimensions");
            }
        }
        SeedShapeData(module.block(), *context, constants, runtime_, inputs_);
        InferBlock(module.block(), *context, bound_);
        if (runtime_) {
            // Never publish the payload or any derived values, including
            // Shape/Gather/Concat intermediates and module_init results.
            context->ClearData();
            SeedShapeData(module.block(), *context, constants);
        }
        analysis.PublishInference(std::move(context));
    }

  private:
    const TensorDataContext * constants_;
    bool bound_;
    const TensorDataContext::RuntimeDataScope * runtime_;
    ShapeInputData * inputs_;
};

}  // namespace

std::unique_ptr<Pass> CreateShapeInferencePass(const TensorDataContext * data, bool bound,
                                               const TensorDataContext::RuntimeDataScope * runtime, ShapeInputData * inputs) {
    return std::make_unique<ShapeInferencePass>(data, bound, runtime, inputs);
}
}  // namespace pir

REGISTER_IR_PASS(shape_inference_pass, pir::ShapeInferencePass);
