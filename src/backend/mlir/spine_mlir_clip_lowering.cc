// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_clip_lowering.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

namespace {

mlir::AffineMap ScalarMap(mlir::OpBuilder &   builder,
                          mlir::MLIRContext & context,
                          unsigned            scalar_rank,
                          unsigned            result_rank) {
    llvm::SmallVector<mlir::AffineExpr, 1> expressions(scalar_rank, builder.getAffineConstantExpr(0));
    return mlir::AffineMap::get(result_rank, 0, expressions, &context);
}

bool IsScalarTensor(mlir::RankedTensorType type) {
    return type.hasStaticShape() && type.getNumElements() == 1;
}

}  // namespace

bool SpineMlirClipLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr) {
        context.SetError("Clip: null node");
        return false;
    }
    if (node->InputCount() < 1 || node->InputCount() > 3 || node->OutputCount() != 1) {
        context.SetError("Clip '" + node->Name() + "': expects one input, optional min/max inputs, and one output");
        return false;
    }

    mlir::Value input = context.ValueOf(node->Input(0).Name());
    if (!input) {
        context.SetError("Clip '" + node->Name() + "': unresolved input SSA value");
        return false;
    }
    auto input_type  = input ? mlir::dyn_cast<mlir::RankedTensorType>(input.getType()) : nullptr;
    auto output_type = context.TensorType(node->Output(0).Dim(), node->Output(0).Type());
    if (!input_type || !output_type || input_type != output_type || !input_type.hasStaticShape() ||
        input_type.getRank() == 0 || !mlir::isa<mlir::FloatType>(input_type.getElementType())) {
        context.SetError("Clip '" + node->Name() +
                         "': requires matching static, non-scalar floating-point ranked tensors");
        return false;
    }

    auto &         builder      = context.builder();
    auto &         mlir_context = context.mlir_context();
    const auto     element_type = input_type.getElementType();
    const unsigned result_rank  = input_type.getRank();
    auto           input_map    = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &mlir_context);
    auto           output_map   = mlir::AffineMap::getMultiDimIdentityMap(result_rank, &mlir_context);
    llvm::SmallVector<mlir::utils::IteratorType, 4> iterators(result_rank, mlir::utils::IteratorType::parallel);

    auto attribute_bound = [&](const char * name, float default_value) -> mlir::Value {
        auto        attribute   = node->Attributes().find(name);
        auto        scalar_type = mlir::RankedTensorType::get({}, element_type);
        const float value       = attribute == node->Attributes().end() ? default_value : attribute->second.f();
        auto        dense       = mlir::DenseElementsAttr::get(scalar_type, builder.getFloatAttr(element_type, value));
        return builder.create<mlir::arith::ConstantOp>(context.loc(), scalar_type, dense);
    };
    bool bound_error = false;
    auto input_bound = [&](size_t index, const char * name, float default_value) -> mlir::Value {
        if (node->InputCount() <= index || !node->Input(index).Exists()) {
            return attribute_bound(name, default_value);
        }
        mlir::Value value = context.ValueOf(node->Input(index).Name());
        auto        type  = value ? mlir::dyn_cast<mlir::RankedTensorType>(value.getType()) : nullptr;
        if (!type || !IsScalarTensor(type) || type.getElementType() != element_type) {
            context.SetError("Clip '" + node->Name() + "': " + name +
                             " must be a static scalar with the input element type");
            bound_error = true;
            return {};
        }
        return value;
    };

    mlir::Value min = input_bound(1, "min", -std::numeric_limits<float>::infinity());
    if (bound_error) {
        return false;
    }
    mlir::Value max = input_bound(2, "max", std::numeric_limits<float>::infinity());
    if (bound_error) {
        return false;
    }

    auto clamp = [&](mlir::Value value, mlir::Value bound, bool lower) -> mlir::Value {
        auto bound_type = mlir::cast<mlir::RankedTensorType>(bound.getType());
        auto bound_map  = ScalarMap(builder, mlir_context, bound_type.getRank(), result_rank);
        auto generic    = builder.create<mlir::linalg::GenericOp>(
            context.loc(node->Name()), mlir::TypeRange{ output_type }, mlir::ValueRange{ value, bound },
            mlir::ValueRange{ context.MakeEmpty(output_type) },
            llvm::ArrayRef<mlir::AffineMap>{ input_map, bound_map, output_map }, iterators);
        mlir::OpBuilder::InsertionGuard guard(builder);
        auto * body = builder.createBlock(&generic.getRegion(), {}, { element_type, element_type, element_type },
                                          { context.loc(), context.loc(), context.loc() });
        builder.setInsertionPointToStart(body);
        mlir::Value result;
        if (lower) {
            result = builder.create<mlir::arith::MaximumFOp>(context.loc(), body->getArgument(0), body->getArgument(1))
                         .getResult();
        } else {
            auto cmp = builder
                           .create<mlir::arith::CmpFOp>(context.loc(), mlir::arith::CmpFPredicate::OGT,
                                                        body->getArgument(0), body->getArgument(1))
                           .getResult();
            result =
                builder.create<mlir::arith::SelectOp>(context.loc(), cmp, body->getArgument(1), body->getArgument(0))
                    .getResult();
        }
        builder.create<mlir::linalg::YieldOp>(context.loc(), result);
        return generic.getResult(0);
    };

    context.BindValue(node->Output(0).Name(), clamp(clamp(input, min, true), max, false));
    return true;
}

}  // namespace spacemit::backend
