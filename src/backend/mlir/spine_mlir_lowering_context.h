// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

class SpineMlirBuilder;

// Controlled interface exposed to operator-specific MLIR lowerings.
//
// Lowerings should use this class instead of reaching into SpineMlirBuilder's
// construction and ABI state. It keeps operator lowering modules independent
// from the builder's private representation while retaining a concise API for
// SSA bindings, common tensor helpers, locations, and diagnostics. Direct
// OpBuilder access is retained for dialect-specific operations not yet wrapped
// by this facade and should be reduced as those operations become reusable.
class SpineMlirLoweringContext {
  public:
    SpineMlirLoweringContext(SpineMlirBuilder & builder, const framework::SpineGraph & graph);

    mlir::Value                         ValueOf(const std::string & tensor_name) const;
    bool                                IsConstant(const std::string & tensor_name) const;
    const ONNX_NAMESPACE::TensorProto * ConstantInitializer(const std::string & tensor_name) const;
    bool ReadScalarInitializer(const SpineNode & node, size_t input, int64_t & value) const;
    void BindValue(const std::string & tensor_name, mlir::Value value);

    mlir::RankedTensorType TensorType(const SpineDims & dims, DLDataType dtype);
    mlir::Value            MakeEmpty(mlir::RankedTensorType type);
    mlir::Value            MakeAccInit(mlir::RankedTensorType acc_type, mlir::Value bias = {});
    mlir::Value            Transpose(mlir::Value src, llvm::ArrayRef<int64_t> perm);
    mlir::Value PadSpatialNhwc(mlir::Value src, llvm::ArrayRef<int64_t> pad_begin, llvm::ArrayRef<int64_t> pad_end);

    mlir::OpBuilder &   builder();
    mlir::MLIRContext & mlir_context();
    mlir::Location      loc();
    mlir::Location      loc(const std::string & name);
    mlir::Location      LocForOutputs(SpineNode * node);

    void SetError(std::string error);

  private:
    SpineMlirBuilder &            builder_;
    const framework::SpineGraph & graph_;
};

}  // namespace spacemit::backend
