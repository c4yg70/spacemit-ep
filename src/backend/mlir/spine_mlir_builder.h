// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_lowering_registry.h"
#include "backend/mlir/spine_mlir_types.h"
#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "utils/utils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

// Route A: in-process MLIR builder.
//
// SpineMlirBuilder walks a SpineGraph subgraph and constructs a `builtin.module`
// in memory via mlir::OpBuilder, targeting the `func`, `linalg`, `arith`,
// `tensor` and `linalg_ext` dialects. The resulting ModuleOp is handed to an
// in-process pass pipeline.
//
// Supported lowerings are dispatched in BuildModule. Unsupported constructs
// are reported through ok()/error(); the selected backend fails compilation
// explicitly rather than switching an executable graph to another backend.
class SpineMlirBuilder {
  public:
    struct Options {
        std::string arch_id;           // e.g. "0xA064"
        int         num_threads{ 1 };  // intra-op thread count
    };

    explicit SpineMlirBuilder(const Options & options);
    ~SpineMlirBuilder();

    bool ok() const { return ok_; }

    const std::string & error() const { return error_; }

    // Register an MLIR lowering for an ONNX/Spine operator type. Registration
    // is rejected for empty names, null callbacks, or duplicate operator
    // names, so a new lowering cannot silently replace an existing one.
    bool RegisterLowering(std::string op_type, SpineMlirLoweringRegistry::LoweringFn lowering, std::string source = {});

    // Build a `func.func` from the subgraph and return the owning ModuleOp.
    // Uses non-constant graph inputs and graph outputs as the ABI signature.
    // Constants are materialized through tensor_ext.assume_const and their
    // tensor-name -> runtime index map is written to `constant_indices`.
    mlir::ModuleOp BuildModule(SpineGraph &        subgraph,
                               ConstantIndexMap &  constant_indices,
                               const std::string & func_name = "main");

    // Build a `func.func` from the subgraph with an explicit ABI signature.
    //
    // The func signature order is fixed by the caller, not inferred from the
    // graph, so the runtime can bind arguments/results by position:
    //   - `variable_inputs`: names of the runtime-fed (non-constant) inputs, in
    //     the exact order the caller will supply them. Become `%arg0..`.
    //   - `variable_outputs`: names of the graph outputs, in the order the func
    //     `return` (and thus the result types) will use.
    // Constants are not ABI inputs. They are materialized through
    // tensor_ext.assume_const and bound by name via ConstantIndexMap.
    //
    // Every listed name must exist in `subgraph`. On any unsupported construct
    // or a name mismatch, sets ok=false, records the reason, and returns null.
    mlir::ModuleOp BuildModule(SpineGraph &                     subgraph,
                               ConstantIndexMap &               constant_indices,
                               const std::vector<std::string> & variable_inputs,
                               const std::vector<std::string> & variable_outputs,
                               const std::string &              func_name = "main");

    mlir::MLIRContext * context() { return context_.get(); }

    // Map a spacemit data_type to an MLIR element type. Null on unsupported.
    mlir::Type ElementType(SpineDType dtype);

    // Build a ranked tensor type. Unknown (<0) dims become ShapedType::kDynamic.
    mlir::RankedTensorType TensorType(const SpineDims & dims, SpineDType dtype);

  private:
    friend class SpineMlirLoweringContext;

    // Fetch the SSA Value bound to a tensor (must have been produced/declared).
    mlir::Value ValueOf(const std::string & tensor_name);
    void        BindValue(const std::string & tensor_name, mlir::Value value);

    // Resolve a caller-provided, ordered list of tensor names to MLIR types and
    // append them to `arg_types` (preserving the given order). Used for both the
    // variable-input and constant-input segments. Verifies each name exists in
    // the subgraph (and, when `require_constant`, that it is actually a constant
    // initializer). Sets ok=false + error_ on any mismatch.
    void AppendArgTypes(SpineGraph &                     subgraph,
                        const std::vector<std::string> & names,
                        std::vector<mlir::Type> &        arg_types);

    // Verify the caller's lists fully cover the subgraph in both directions:
    //  - every graph input/initializer appears in variable_inputs or
    //    constant_inputs (otherwise an op consuming it would dangle, or a
    //    value would be silently dropped);
    //  - every graph output appears in variable_outputs (otherwise the func
    //    would silently compute less than the graph promises);
    //  - no listed name is absent from / duplicated within the graph.
    // Sets ok=false + a message naming the offending tensors on any mismatch.
    void ReconcileCoverage(SpineGraph &                     subgraph,
                           const std::vector<std::string> & variable_inputs,
                           const std::vector<std::string> & variable_outputs);

    std::vector<std::string> CollectConstantNames(SpineGraph & subgraph);

    bool MaterializeConstant(SpineGraph &             subgraph,
                             const std::string &      name,
                             const ConstantIndexMap & constant_indices);

    // Op lowerings translate one SpineNode into MLIR ops through
    // SpineMlirLoweringContext. Return false + set error_ when the op or one
    // of its attributes is unsupported so BuildModule can abort with a clear
    // reason.
    //
    // A new lowering should implement the registry callback contract in its own
    // module, use SpineMlirLoweringContext for SSA/type/helper access, and bind
    // every produced output through the context. RegisterBuiltinLowerings() or
    // the public RegisterLowering() API adds the callback; BuildModule() only
    // performs lookup and dispatch.

    void RegisterBuiltinLowerings();

    // Build a contraction accumulator init tensor of type `acc_type`: broadcast
    // `bias` into it when present, otherwise zero-fill.
    mlir::Value MakeAccInit(mlir::RankedTensorType acc_type, mlir::Value bias);

    mlir::Value MakeEmpty(mlir::RankedTensorType type);

    // Emit linalg.transpose applying `perm` to `src`.
    mlir::Value Transpose(mlir::Value src, llvm::ArrayRef<int64_t> perm);

    // Pad the spatial dims (dims 1..rank-2) of NHWC `src` with `pad_begin`/
    // `pad_end` (per spatial dim) using tensor.pad with a zero constant. Returns
    // `src` unchanged when all pads are zero.
    mlir::Value PadSpatialNhwc(mlir::Value src, llvm::ArrayRef<int64_t> pad_begin, llvm::ArrayRef<int64_t> pad_end);

    // A generic unknown location for emitted ops.
    mlir::Location loc();

    // A readable location for dumped MLIR.
    mlir::Location loc(const std::string & name);

    // Location helpers that carry tensor names through the IR.
    mlir::Location NameLocFor(const std::string & name);
    mlir::Location FusedLocFor(llvm::ArrayRef<std::string> names);
    mlir::Location LocForOutputs(SpineNode * node);

    mlir::ArrayAttr StringArrayAttr(const std::vector<std::string> & values);

    Options     options_;
    bool        ok_{ true };
    std::string error_;

    std::unique_ptr<mlir::MLIRContext>           context_;
    std::unique_ptr<mlir::OpBuilder>             builder_;
    mlir::ModuleOp                               module_;
    std::unordered_map<std::string, mlir::Value> value_map_;  // tensor name -> Value
    SpineMlirLoweringRegistry                    lowering_registry_;
};

}  // namespace spacemit::backend
