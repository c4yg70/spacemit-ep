// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/mlir/spine_mlir_lowering_context.h"

#include "backend/mlir/spine_mlir_builder.h"
#include "backend/mlir/spine_mlir_capability.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;

SpineMlirLoweringContext::SpineMlirLoweringContext(SpineMlirBuilder & builder, const framework::SpineGraph & graph) :
    builder_(builder),
    graph_(graph) {}

mlir::Value SpineMlirLoweringContext::ValueOf(const std::string & tensor_name) const {
    return builder_.ValueOf(tensor_name);
}

bool SpineMlirLoweringContext::IsConstant(const std::string & tensor_name) const {
    mlir::Value       value       = builder_.ValueOf(tensor_name);
    mlir::Operation * defining_op = value ? value.getDefiningOp() : nullptr;
    return defining_op != nullptr && defining_op->getName().getStringRef() == "tensor_ext.assume_const";
}

const ONNX_NAMESPACE::TensorProto * SpineMlirLoweringContext::ConstantInitializer(
    const std::string & tensor_name) const {
    return graph_.GetConstantInitializer(tensor_name);
}

bool SpineMlirLoweringContext::ReadScalarInitializer(const SpineNode & node, size_t input, int64_t & value) const {
    return ReadMlirScalarInitializer(graph_, node.InputPtr(input), value);
}

void SpineMlirLoweringContext::BindValue(const std::string & tensor_name, mlir::Value value) {
    builder_.BindValue(tensor_name, value);
}

mlir::RankedTensorType SpineMlirLoweringContext::TensorType(const SpineDims & dims, DLDataType dtype) {
    return builder_.TensorType(dims, dtype);
}

mlir::Value SpineMlirLoweringContext::MakeEmpty(mlir::RankedTensorType type) {
    return builder_.MakeEmpty(type);
}

mlir::Value SpineMlirLoweringContext::MakeAccInit(mlir::RankedTensorType acc_type, mlir::Value bias) {
    return builder_.MakeAccInit(acc_type, bias);
}

mlir::Value SpineMlirLoweringContext::Transpose(mlir::Value src, llvm::ArrayRef<int64_t> perm) {
    return builder_.Transpose(src, perm);
}

mlir::Value SpineMlirLoweringContext::PadSpatialNhwc(mlir::Value             src,
                                                     llvm::ArrayRef<int64_t> pad_begin,
                                                     llvm::ArrayRef<int64_t> pad_end) {
    return builder_.PadSpatialNhwc(src, pad_begin, pad_end);
}

mlir::OpBuilder & SpineMlirLoweringContext::builder() {
    return *builder_.builder_;
}

mlir::MLIRContext & SpineMlirLoweringContext::mlir_context() {
    return *builder_.context_;
}

mlir::Location SpineMlirLoweringContext::loc() {
    return builder_.loc();
}

mlir::Location SpineMlirLoweringContext::loc(const std::string & name) {
    return builder_.loc(name);
}

mlir::Location SpineMlirLoweringContext::LocForOutputs(SpineNode * node) {
    return builder_.LocForOutputs(node);
}

void SpineMlirLoweringContext::SetError(std::string error) {
    builder_.error_ = std::move(error);
}

}  // namespace spacemit::backend
