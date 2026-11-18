// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_cast_lowering.h"

#include "backend/mlir/spine_mlir_attributes.h"
#include "backend/mlir/spine_mlir_lowering_context.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"

#include "llvm/ADT/SmallVector.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

// Returns the MLIR element type corresponding to ONNX data type integer.
// Returns nullptr for unsupported types.
static mlir::Type OnnxDataTypeToMlirType(int32_t onnx_dtype, mlir::MLIRContext & ctx) {
    // ONNX data type enum values (from onnx.proto TensorProto::DataType)
    switch (onnx_dtype) {
        case 1:
            return mlir::Float32Type::get(&ctx);      // FLOAT
        case 2:
            return mlir::IntegerType::get(&ctx, 8);   // UINT8  (unsigned via signless convention)
        case 3:
            return mlir::IntegerType::get(&ctx, 8);   // INT8
        case 4:
            return mlir::IntegerType::get(&ctx, 16);  // UINT16
        case 5:
            return mlir::IntegerType::get(&ctx, 16);  // INT16
        case 6:
            return mlir::IntegerType::get(&ctx, 32);  // INT32
        case 7:
            return mlir::IntegerType::get(&ctx, 64);  // INT64
        case 9:
            return mlir::IntegerType::get(&ctx, 1);   // BOOL
        case 10:
            return mlir::Float16Type::get(&ctx);      // FLOAT16
        case 11:
            return mlir::Float64Type::get(&ctx);      // DOUBLE
        case 12:
            return mlir::IntegerType::get(&ctx, 32);  // UINT32
        case 13:
            return mlir::IntegerType::get(&ctx, 64);  // UINT64
        case 16:
            return mlir::BFloat16Type::get(&ctx);     // BFLOAT16
        default:
            return nullptr;
    }
}

// Build a single cast op inside a linalg.generic body from src_elem to dst_elem.
// Returns nullptr when the cast pair is unsupported (caller should set error and return false).
static mlir::Value BuildCastOp(mlir::OpBuilder & builder, mlir::Location loc, mlir::Value src, mlir::Type dst_elem) {
    mlir::Type src_elem = src.getType();

    if (src_elem == dst_elem) {
        // Identity cast — just forward the value
        return src;
    }

    bool src_float = mlir::isa<mlir::FloatType>(src_elem);
    bool dst_float = mlir::isa<mlir::FloatType>(dst_elem);
    bool src_int   = mlir::isa<mlir::IntegerType>(src_elem);
    bool dst_int   = mlir::isa<mlir::IntegerType>(dst_elem);

    if (src_float && dst_float) {
        unsigned src_width = mlir::cast<mlir::FloatType>(src_elem).getWidth();
        unsigned dst_width = mlir::cast<mlir::FloatType>(dst_elem).getWidth();
        if (dst_width > src_width) {
            return builder.create<mlir::arith::ExtFOp>(loc, dst_elem, src);
        } else {
            return builder.create<mlir::arith::TruncFOp>(loc, dst_elem, src);
        }
    }

    if (src_float && dst_int) {
        // ONNX Cast from float to int is truncation toward zero (signed).
        return builder.create<mlir::arith::FPToSIOp>(loc, dst_elem, src);
    }

    if (src_int && dst_float) {
        return builder.create<mlir::arith::SIToFPOp>(loc, dst_elem, src);
    }

    if (src_int && dst_int) {
        unsigned src_width = mlir::cast<mlir::IntegerType>(src_elem).getWidth();
        unsigned dst_width = mlir::cast<mlir::IntegerType>(dst_elem).getWidth();
        if (dst_width > src_width) {
            // Use sign-extension; ONNX signedness is carried in the op attribute,
            // but for the MLIR signless integer the caller is expected to have
            // chosen the correct interpretation already.
            return builder.create<mlir::arith::ExtSIOp>(loc, dst_elem, src);
        } else if (dst_width < src_width) {
            return builder.create<mlir::arith::TruncIOp>(loc, dst_elem, src);
        } else {
            // Same bit-width, different signedness — treat as no-op in IR.
            return src;
        }
    }

    // Unsupported combination (e.g., complex types).
    return nullptr;
}

bool SpineMlirCastLowering::Apply(SpineMlirLoweringContext & context, SpineNode * node) {
    if (node == nullptr || node->InputCount() < 1 || node->OutputCount() != 1) {
        context.SetError("Cast '" + node->Name() + "': expects one input and one output");
        return false;
    }

    auto & input  = node->Input(0);
    auto & output = node->Output(0);

    mlir::Value input_val = context.ValueOf(input.Name());
    if (!input_val) {
        context.SetError("Cast '" + node->Name() + "': unresolved input SSA value");
        return false;
    }

    auto input_type = mlir::dyn_cast<mlir::RankedTensorType>(input_val.getType());
    if (!input_type) {
        context.SetError("Cast '" + node->Name() + "': only ranked tensor inputs are supported");
        return false;
    }

    // Resolve destination type from the ONNX 'to' attribute.
    // Default -1 signals missing; Cast 'to' is always present in a valid model.
    auto to_dtype_val = MlirNodeAttributes::GetAttributes(node, "to", std::optional<int64_t>{ -1 });
    if (to_dtype_val < 0) {
        context.SetError("Cast '" + node->Name() + "': missing 'to' attribute");
        return false;
    }
    int32_t to_dtype = static_cast<int32_t>(to_dtype_val);

    mlir::Type dst_elem = OnnxDataTypeToMlirType(to_dtype, context.mlir_context());
    if (!dst_elem) {
        context.SetError("Cast '" + node->Name() + "': unsupported destination dtype " + std::to_string(to_dtype));
        return false;
    }

    mlir::Type src_elem = input_type.getElementType();

    // Verify the cast combination is supported before building IR.
    if (src_elem != dst_elem) {
        bool sf = mlir::isa<mlir::FloatType>(src_elem);
        bool df = mlir::isa<mlir::FloatType>(dst_elem);
        bool si = mlir::isa<mlir::IntegerType>(src_elem);
        bool di = mlir::isa<mlir::IntegerType>(dst_elem);
        if (!((sf && df) || (sf && di) || (si && df) || (si && di))) {
            context.SetError("Cast '" + node->Name() + "': unsupported cast combination");
            return false;
        }
    }

    auto output_type = context.TensorType(output.Dim(), output.Type());
    if (!output_type) {
        context.SetError("Cast '" + node->Name() + "': cannot construct output tensor type");
        return false;
    }

    const unsigned rank    = output_type.getRank();
    auto &         builder = context.builder();
    auto           loc     = context.loc(node->Name());
    auto &         ctx     = context.mlir_context();

    auto identity_map = mlir::AffineMap::getMultiDimIdentityMap(rank, &ctx);

    mlir::Value                                     init = context.MakeEmpty(output_type);
    llvm::SmallVector<mlir::utils::IteratorType, 4> iterators(rank, mlir::utils::IteratorType::parallel);

    auto generic = builder.create<mlir::linalg::GenericOp>(
        loc, mlir::TypeRange{ output_type }, mlir::ValueRange{ input_val }, mlir::ValueRange{ init },
        llvm::ArrayRef<mlir::AffineMap>{ identity_map, identity_map }, iterators);

    {
        mlir::OpBuilder::InsertionGuard guard(builder);
        mlir::Block * body = builder.createBlock(&generic.getRegion(), {}, { src_elem, dst_elem }, { loc, loc });
        builder.setInsertionPointToStart(body);

        mlir::Value cast_result = BuildCastOp(builder, loc, body->getArgument(0), dst_elem);
        if (!cast_result) {
            context.SetError("Cast '" + node->Name() + "': BuildCastOp returned nullptr");
            return false;
        }
        builder.create<mlir::linalg::YieldOp>(loc, cast_result);
    }

    context.BindValue(output.Name(), generic.getResult(0));
    return true;
}

}  // namespace spacemit::backend
