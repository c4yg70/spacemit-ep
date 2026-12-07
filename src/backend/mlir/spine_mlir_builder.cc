// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/process_runner.h"
#include "utils/utils.h"

#include "backend/mlir/spine_mlir_add_lowering.h"
#include "backend/mlir/spine_mlir_batch_gemm_lowering.h"
#include "backend/mlir/spine_mlir_builder.h"
#include "backend/mlir/spine_mlir_cast_lowering.h"
#include "backend/mlir/spine_mlir_clip_lowering.h"
#include "backend/mlir/spine_mlir_concat_lowering.h"
#include "backend/mlir/spine_mlir_conv_lowering.h"
#include "backend/mlir/spine_mlir_div_lowering.h"
#include "backend/mlir/spine_mlir_flatten_lowering.h"
#include "backend/mlir/spine_mlir_gather_lowering.h"
#include "backend/mlir/spine_mlir_gelu_lowering.h"
#include "backend/mlir/spine_mlir_gemm_lowering.h"
#include "backend/mlir/spine_mlir_global_average_pool_lowering.h"
#include "backend/mlir/spine_mlir_hardsigmoid_lowering.h"
#include "backend/mlir/spine_mlir_layer_normalization_lowering.h"
#include "backend/mlir/spine_mlir_lowering_context.h"
#include "backend/mlir/spine_mlir_matmul_lowering.h"
#include "backend/mlir/spine_mlir_max_pool_lowering.h"
#include "backend/mlir/spine_mlir_mul_lowering.h"
#include "backend/mlir/spine_mlir_readable_dump.h"
#include "backend/mlir/spine_mlir_relu_lowering.h"
#include "backend/mlir/spine_mlir_reshape_lowering.h"
#include "backend/mlir/spine_mlir_resize_lowering.h"
#include "backend/mlir/spine_mlir_sigmoid_lowering.h"
#include "backend/mlir/spine_mlir_slice_lowering.h"
#include "backend/mlir/spine_mlir_softmax_lowering.h"
#include "backend/mlir/spine_mlir_split_lowering.h"
#include "backend/mlir/spine_mlir_sub_lowering.h"
#include "backend/mlir/spine_mlir_transpose_lowering.h"
#include "backend/mlir/spine_mlir_types.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Verifier.h"

#include "mlir/Bytecode/BytecodeWriter.h"

#include "backend/mlir/spine_mlir_env.h"
#include "core/env.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

// spine-mlir TensorExt dialect (out-of-tree frontend dialect).
#include "speir/Frontend/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "speir/Frontend/Dialect/TensorExt/IR/TensorExtOps.h"

// spine-mlir LinalgExt dialect (out-of-tree).
#include "speir/Midend/Shared/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "speir/Midend/Shared/Dialect/LinalgExt/IR/LinalgExtOps.h"

// Static attribute/shape helpers (GetKernelShape/GetStrides/GetPads/... ).
#include "backend/mlir/spine_mlir_attributes.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDims;

namespace {
namespace le = ::mlir::speir::midend::linalg_ext;
namespace te = ::mlir::speir::frontend::tensor_ext;

int64_t ElementTypeSizeBytes(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kInt16):
            return 2;
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kInt32):
            return 4;
        case core::DTypeKey(core::dtype::kFloat64):
        case core::DTypeKey(core::dtype::kInt64):
            return 8;
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
            return 1;
        default:
            return 0;
    }
}
}  // namespace

SpineMlirBuilder::SpineMlirBuilder(const Options & options) : options_(options) {
    context_ = std::make_unique<mlir::MLIRContext>();
    // Suppress auto-attaching op prints to diagnostics. When a verify fails on
    // a malformed op, MLIR's emitOpError path calls Operation::print ->
    // AsmState::AsmState -> MLIRContext::getLoadedDialects -> qsort_r, which
    // crashes inside glibc msort_with_tmp on RISC-V (K3). Disabling the op
    // print keeps the diagnostic text-only, so we still get the verify error
    // message without the print-side crash. The error message alone is enough
    // to diagnose the underlying IR problem.
    context_->printOpOnDiagnostic(false);
    context_->getOrLoadDialect<mlir::func::FuncDialect>();
    context_->getOrLoadDialect<mlir::arith::ArithDialect>();
    context_->getOrLoadDialect<mlir::tensor::TensorDialect>();
    context_->getOrLoadDialect<mlir::linalg::LinalgDialect>();
    context_->getOrLoadDialect<mlir::math::MathDialect>();
    context_->getOrLoadDialect<mlir::scf::SCFDialect>();
    context_->getOrLoadDialect<mlir::DLTIDialect>();
    context_->getOrLoadDialect<te::TensorExtDialect>();
    context_->getOrLoadDialect<le::LinalgExtDialect>();
    context_->allowUnregisteredDialects();
    builder_ = std::make_unique<mlir::OpBuilder>(context_.get());
    RegisterBuiltinLowerings();
}

SpineMlirBuilder::~SpineMlirBuilder() {
    if (module_) {
        module_.erase();
    }
}

bool SpineMlirBuilder::RegisterLowering(std::string                           op_type,
                                        SpineMlirLoweringRegistry::LoweringFn lowering,
                                        std::string                           source) {
    return lowering_registry_.RegisterIfAbsent(std::move(op_type), std::move(lowering), std::move(source));
}

void SpineMlirBuilder::RegisterBuiltinLowerings() {
    if (!RegisterLowering("Conv", SpineMlirConvLowering::Apply, "builtin/conv") ||
        !RegisterLowering("Relu", SpineMlirReluLowering::Apply, "builtin/relu") ||
        !RegisterLowering("Sigmoid", SpineMlirSigmoidLowering::Apply, "builtin/sigmoid") ||
        !RegisterLowering("Softmax", SpineMlirSoftmaxLowering::Apply, "builtin/softmax") ||
        !RegisterLowering("Div", SpineMlirDivLowering::Apply, "builtin/div") ||
        !RegisterLowering("Clip", SpineMlirClipLowering::Apply, "builtin/clip") ||
        !RegisterLowering("Add", SpineMlirAddLowering::Apply, "builtin/add") ||
        !RegisterLowering("Mul", SpineMlirMulLowering::Apply, "builtin/mul") ||
        !RegisterLowering("HardSigmoid", SpineMlirHardSigmoidLowering::Apply, "builtin/hardsigmoid") ||
        !RegisterLowering("MaxPool", SpineMlirMaxPoolLowering::Apply, "builtin/max_pool") ||
        !RegisterLowering("Transpose", SpineMlirTransposeLowering::Apply, "builtin/transpose") ||
        !RegisterLowering("GlobalAveragePool", SpineMlirGlobalAveragePoolLowering::Apply,
                          "builtin/global_average_pool") ||
        !RegisterLowering("Flatten", SpineMlirFlattenLowering::Apply, "builtin/flatten") ||
        !RegisterLowering("Gemm", SpineMlirGemmLowering::Apply, "builtin/gemm") ||
        !RegisterLowering("BatchGemm", SpineMlirBatchGemmLowering::Apply, "builtin/batch_gemm") ||
        !RegisterLowering("MatMul", SpineMlirMatMulLowering::Apply, "builtin/matmul") ||
        !RegisterLowering("Reshape", SpineMlirReshapeLowering::Apply, "builtin/reshape") ||
        !RegisterLowering("Gelu", SpineMlirGeluLowering::Apply, "builtin/gelu") ||
        !RegisterLowering("Concat", SpineMlirConcatLowering::Apply, "builtin/concat") ||
        !RegisterLowering("Split", SpineMlirSplitLowering::Apply, "builtin/split") ||
        !RegisterLowering("Gather", SpineMlirGatherLowering::Apply, "builtin/gather") ||
        !RegisterLowering("LayerNormalization", SpineMlirLayerNormalizationLowering::Apply,
                          "builtin/layer_normalization") ||
        !RegisterLowering("Cast", SpineMlirCastLowering::Apply, "builtin/cast") ||
        !RegisterLowering("Sub", SpineMlirSubLowering::Apply, "builtin/sub") ||
        !RegisterLowering("Resize", SpineMlirResizeLowering::Apply, "builtin/resize") ||
        !RegisterLowering("Slice", SpineMlirSliceLowering::Apply, "builtin/slice")) {
        ok_    = false;
        error_ = lowering_registry_.LastError();
    }
}

mlir::Location SpineMlirBuilder::loc() {
    return mlir::UnknownLoc::get(context_.get());
}

mlir::Location SpineMlirBuilder::loc(const std::string & name) {
    return NameLocFor(name);
}

mlir::Location SpineMlirBuilder::NameLocFor(const std::string & name) {
    if (name.empty()) {
        return loc();
    }
    return mlir::NameLoc::get(builder_->getStringAttr(name));
}

mlir::Location SpineMlirBuilder::FusedLocFor(llvm::ArrayRef<std::string> names) {
    llvm::SmallVector<mlir::Location> locs;
    locs.reserve(names.size());
    for (const std::string & n : names) {
        if (!n.empty()) {
            locs.push_back(NameLocFor(n));
        }
    }
    if (locs.empty()) {
        return loc();
    }
    if (locs.size() == 1) {
        return locs.front();
    }
    return mlir::FusedLoc::get(context_.get(), locs, /*metadata=*/mlir::Attribute());
}

mlir::Location SpineMlirBuilder::LocForOutputs(SpineNode * node) {
    llvm::SmallVector<std::string> names;
    names.reserve(node->OutputCount());
    for (int i = 0; i < static_cast<int>(node->OutputCount()); ++i) {
        names.push_back(node->Output(i).Name());
    }
    return FusedLocFor(names);
}

mlir::ArrayAttr SpineMlirBuilder::StringArrayAttr(const std::vector<std::string> & values) {
    llvm::SmallVector<mlir::Attribute> attrs;
    attrs.reserve(values.size());
    for (const auto & value : values) {
        attrs.push_back(builder_->getStringAttr(value));
    }
    return builder_->getArrayAttr(attrs);
}

mlir::Type SpineMlirBuilder::ElementType(DLDataType dtype) {
    mlir::Builder b(context_.get());
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat16):
            return b.getF16Type();
        case core::DTypeKey(core::dtype::kFloat32):
            return b.getF32Type();
        case core::DTypeKey(core::dtype::kFloat64):
            return b.getF64Type();
        case core::DTypeKey(core::dtype::kInt32):
            return b.getIntegerType(32);
        case core::DTypeKey(core::dtype::kInt16):
            return b.getIntegerType(16);
        case core::DTypeKey(core::dtype::kInt8):
            return b.getIntegerType(8);
        case core::DTypeKey(core::dtype::kUInt8):
            return b.getIntegerType(8, /*isSigned=*/false);
        case core::DTypeKey(core::dtype::kInt64):
            return b.getIntegerType(64);
        default:
            return {};  // signals unsupported
    }
}

mlir::RankedTensorType SpineMlirBuilder::TensorType(const SpineDims & dims, DLDataType dtype) {
    mlir::Type et = ElementType(dtype);
    if (!et) {
        return {};
    }
    llvm::SmallVector<int64_t> shape;
    shape.reserve(dims.size());
    for (auto d : dims) {
        shape.push_back(d < 0 ? mlir::ShapedType::kDynamic : d);
    }
    return mlir::RankedTensorType::get(shape, et);
}

mlir::Value SpineMlirBuilder::ValueOf(const std::string & tensor_name) {
    auto it = value_map_.find(tensor_name);
    return it == value_map_.end() ? mlir::Value() : it->second;
}

void SpineMlirBuilder::BindValue(const std::string & tensor_name, mlir::Value value) {
    value_map_[tensor_name] = value;
}

mlir::Value SpineMlirBuilder::MakeEmpty(mlir::RankedTensorType type) {
    return builder_->create<mlir::tensor::EmptyOp>(loc(), type.getShape(), type.getElementType());
}

// Resolve a caller-provided, ordered list of runtime input tensor names to MLIR
// types, appending them to `arg_types` in the given order. Order is the
// caller's contract, not inferred here.
void SpineMlirBuilder::AppendArgTypes(SpineGraph &                     subgraph,
                                      const std::vector<std::string> & names,
                                      std::vector<mlir::Type> &        arg_types) {
    for (const std::string & name : names) {
        SpineTensor * t = subgraph.GetSpineTensor(name);
        if (t == nullptr) {
            ok_    = false;
            error_ = "Arg '" + name + "': no such tensor in subgraph";
            return;
        }
        if (subgraph.IsInitializer(name)) {
            ok_    = false;
            error_ = "Runtime input '" + name + "': tensor is a constant initializer";
            return;
        }
        mlir::Type ty = TensorType(t->Dim(), t->Type());
        if (!ty) {
            ok_    = false;
            error_ = "Arg '" + name + "': unsupported element type";
            return;
        }
        arg_types.push_back(ty);
    }
}

void SpineMlirBuilder::ReconcileCoverage(SpineGraph &                     subgraph,
                                         const std::vector<std::string> & variable_inputs,
                                         const std::vector<std::string> & variable_outputs) {
    auto join = [](const std::set<std::string> & names) {
        std::string out;
        for (const std::string & n : names) {
            if (!out.empty()) {
                out += ", ";
            }
            out += "'" + n + "'";
        }
        return out;
    };

    // Build lookup sets from the caller's lists, rejecting duplicates as we go.
    // A duplicate would put the same tensor at two positions, breaking the
    // positional binding contract with the runtime.
    std::unordered_set<std::string> in_set;
    std::unordered_set<std::string> out_set;
    auto insert_unique = [&](const std::vector<std::string> & names, std::unordered_set<std::string> & dst,
                             const char * which) {
        for (const std::string & n : names) {
            if (!dst.insert(n).second) {
                ok_    = false;
                error_ = std::string("Duplicate name '") + n + "' in " + which + " list";
                return;
            }
        }
    };
    insert_unique(variable_inputs, in_set, "variable_inputs");
    if (!ok_) {
        return;
    }
    insert_unique(variable_outputs, out_set, "variable_outputs");
    if (!ok_) {
        return;
    }

    for (const std::string & n : variable_inputs) {
        SpineTensor * t = subgraph.GetSpineTensor(n);
        if (t == nullptr) {
            ok_    = false;
            error_ = "Runtime input '" + n + "': no such tensor in subgraph";
            return;
        }
        if (subgraph.IsInitializer(n)) {
            ok_    = false;
            error_ = "Runtime input '" + n + "': tensor is a constant initializer";
            return;
        }
    }

    // Forward coverage: every non-constant graph input must be claimed by
    // variable_inputs, and every graph output by variable_outputs. Constant
    // initializers are declared inside the func via tensor_ext.assume_const.
    std::set<std::string> uncovered_inputs;
    for (SpineTensor * t : subgraph.GetGraphInputs()) {
        if (t == nullptr) {
            continue;
        }
        const std::string & name = t->Name();
        if (subgraph.IsInitializer(name) || in_set.count(name)) {
            continue;
        }
        uncovered_inputs.insert(name);
    }

    if (!uncovered_inputs.empty()) {
        ok_    = false;
        error_ = "Graph runtime input(s) missing from variable_inputs: " + join(uncovered_inputs);
        return;
    }

    std::set<std::string> uncovered_outputs;
    for (SpineTensor * t : subgraph.GetGraphOutputs()) {
        if (t == nullptr) {
            continue;
        }
        const std::string & name = t->Name();
        if (!out_set.count(name)) {
            uncovered_outputs.insert(name);
        }
    }
    if (!uncovered_outputs.empty()) {
        ok_    = false;
        error_ = "Graph output(s) missing from variable_outputs: " + join(uncovered_outputs);
        return;
    }
}

std::vector<std::string> SpineMlirBuilder::CollectConstantNames(SpineGraph & subgraph) {
    std::vector<std::string>        constants;
    std::unordered_set<std::string> seen;

    auto add_constant = [&](SpineTensor * tensor) {
        if (tensor == nullptr || !tensor->Exists() || !subgraph.IsInitializer(tensor->Name())) {
            return;
        }
        const std::string & name = tensor->Name();
        if (seen.insert(name).second) {
            constants.push_back(name);
        }
    };

    for (SpineTensor * initializer : subgraph.GetGraphInitializers()) {
        add_constant(initializer);
    }

    for (size_t idx : subgraph.GetSpineNodesInTopologicalOrder()) {
        SpineNode * node = subgraph.GetSpineNode(idx);
        if (node == nullptr) {
            continue;
        }
        for (SpineTensor * input : node->Inputs()) {
            add_constant(input);
        }
    }

    return constants;
}

bool SpineMlirBuilder::MaterializeConstant(SpineGraph &             subgraph,
                                           const std::string &      name,
                                           const ConstantIndexMap & constant_indices) {
    SpineTensor * tensor = subgraph.GetSpineTensor(name);
    if (tensor == nullptr) {
        error_ = "Constant '" + name + "': no such tensor in subgraph";
        return false;
    }
    if (!subgraph.IsInitializer(name)) {
        error_ = "Constant '" + name + "': tensor is not a constant initializer";
        return false;
    }

    mlir::RankedTensorType type = TensorType(tensor->Dim(), tensor->Type());
    if (!type) {
        error_ = "Constant '" + name + "': unsupported element type";
        return false;
    }
    // The target's fused scale operation reads a singleton divisor at index zero.
    // Other consumers may depend on the ONNX scalar rank (for example Gather).
    const auto & uses = tensor->GetConsumers();
    if (type.getRank() == 0 && !tensor->IsGraphOutput() && !uses.empty() &&
        llvm::all_of(uses, [](const auto & use) { return use.GetIndex() == 1 && use.GetNode()->OpType() == "Div"; })) {
        type = mlir::RankedTensorType::get({ 1 }, type.getElementType());
    }

    auto index_it = constant_indices.find(name);
    if (index_it == constant_indices.end()) {
        error_ = "Constant '" + name + "': missing runtime binding index";
        return false;
    }

    auto op =
        builder_->create<te::AssumeConstOp>(NameLocFor(name), type, builder_->getI64IntegerAttr(index_it->second));
    value_map_[name] = op.getResult();
    return true;
}

// Build a contraction accumulator init of type `acc_type`: broadcast `bias`
// into it when present, otherwise zero-fill. linalg conv/matmul ops accumulate
// onto this init, so folding the bias here yields Y = bias + <contraction> with
// no extra add op.
mlir::Value SpineMlirBuilder::MakeAccInit(mlir::RankedTensorType acc_type, mlir::Value bias) {
    mlir::Type  et    = acc_type.getElementType();
    mlir::Value empty = builder_->create<mlir::tensor::EmptyOp>(loc(), acc_type.getShape(), et);

    if (!bias) {
        mlir::TypedAttr zero_attr;
        if (mlir::isa<mlir::FloatType>(et)) {
            zero_attr = builder_->getFloatAttr(et, 0.0);
        } else {
            zero_attr = builder_->getIntegerAttr(et, 0);
        }
        mlir::Value zero = builder_->create<mlir::arith::ConstantOp>(loc(), et, zero_attr);
        return builder_
            ->create<mlir::linalg::FillOp>(loc(), mlir::TypeRange{ acc_type }, mlir::ValueRange{ zero },
                                           mlir::ValueRange{ empty })
            .getResult(0);
    }

    // Broadcast bias into every acc dim it does not already cover. For Conv the
    // bias is 1-D [OC] mapped to the last (channel) dim of NHWC output; for a 2-D
    // matmul it is [N] mapped to the last dim. The broadcast set is the leading
    // acc dims not covered by bias.
    auto    bias_type = mlir::cast<mlir::RankedTensorType>(bias.getType());
    int64_t acc_rank  = acc_type.getRank();
    int64_t bias_rank = bias_type.getRank();

    llvm::SmallVector<int64_t> dims;  // acc dims added by the broadcast
    for (int64_t i = 0; i < acc_rank - bias_rank; ++i) {
        dims.push_back(i);
    }
    return builder_->create<mlir::linalg::BroadcastOp>(loc(), bias, empty, dims).getResult().front();
}

mlir::Value SpineMlirBuilder::Transpose(mlir::Value src, llvm::ArrayRef<int64_t> perm) {
    auto                       src_type = mlir::cast<mlir::RankedTensorType>(src.getType());
    llvm::ArrayRef<int64_t>    in_shape = src_type.getShape();
    llvm::SmallVector<int64_t> out_shape(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        out_shape[i] = in_shape[perm[i]];
    }
    // A vector with singleton spatial axes needs only a shape change between
    // NCHW and NHWC. A materialized transpose would require an extra dispatch.
    if (src_type.hasStaticShape() && llvm::count_if(in_shape, [](int64_t extent) { return extent != 1; }) <= 1) {
        if (in_shape == llvm::ArrayRef<int64_t>(out_shape)) {
            return src;
        }
        mlir::ReassociationIndices all_dims;
        for (int64_t dim = 0; dim < src_type.getRank(); ++dim) {
            all_dims.push_back(dim);
        }
        llvm::SmallVector<mlir::ReassociationIndices> reassociation{ all_dims };
        auto flat_type   = mlir::RankedTensorType::get({ src_type.getNumElements() }, src_type.getElementType());
        auto flat        = builder_->create<mlir::tensor::CollapseShapeOp>(loc(), flat_type, src, reassociation);
        auto result_type = mlir::RankedTensorType::get(out_shape, src_type.getElementType());
        return builder_->create<mlir::tensor::ExpandShapeOp>(loc(), result_type, flat, reassociation);
    }
    mlir::Value init = builder_->create<mlir::tensor::EmptyOp>(loc(), out_shape, src_type.getElementType());
    return builder_->create<mlir::linalg::TransposeOp>(loc(), src, init, perm).getResult().front();
}

// Zero-pad the spatial dims (1..rank-2) of an NHWC tensor. Returns src unchanged
// when every pad is zero.
mlir::Value SpineMlirBuilder::PadSpatialNhwc(mlir::Value             src,
                                             llvm::ArrayRef<int64_t> pad_begin,
                                             llvm::ArrayRef<int64_t> pad_end) {
    bool any = false;
    for (size_t i = 0; i < pad_begin.size(); ++i) {
        if (pad_begin[i] != 0 || pad_end[i] != 0) {
            any = true;
            break;
        }
    }
    if (!any) {
        return src;
    }

    auto       src_type = mlir::cast<mlir::RankedTensorType>(src.getType());
    mlir::Type et       = src_type.getElementType();
    int64_t    rank     = src_type.getRank();

    // Map per-spatial pads onto the full rank (N and C dims stay 0).
    llvm::SmallVector<int64_t> low(rank, 0);
    llvm::SmallVector<int64_t> high(rank, 0);
    for (size_t i = 0; i < pad_begin.size(); ++i) {
        low[i + 1]  = pad_begin[i];
        high[i + 1] = pad_end[i];
    }

    llvm::ArrayRef<int64_t>    in_shape = src_type.getShape();
    llvm::SmallVector<int64_t> out_shape(in_shape.begin(), in_shape.end());
    for (int64_t i = 0; i < rank; ++i) {
        if (out_shape[i] != mlir::ShapedType::kDynamic) {
            out_shape[i] += low[i] + high[i];
        }
    }
    auto res_type = mlir::RankedTensorType::get(out_shape, et);

    llvm::SmallVector<mlir::OpFoldResult> low_pad;
    llvm::SmallVector<mlir::OpFoldResult> high_pad;
    low_pad.reserve(rank);
    high_pad.reserve(rank);
    for (int64_t i = 0; i < rank; ++i) {
        low_pad.push_back(builder_->getIndexAttr(low[i]));
        high_pad.push_back(builder_->getIndexAttr(high[i]));
    }

    auto pad = builder_->create<mlir::tensor::PadOp>(loc(), res_type, src, low_pad, high_pad);
    {
        mlir::OpBuilder::InsertionGuard guard(*builder_);
        mlir::Block *                   body = builder_->createBlock(&pad.getRegion());
        body->addArguments(llvm::SmallVector<mlir::Type>(rank, builder_->getIndexType()),
                           llvm::SmallVector<mlir::Location>(rank, loc()));
        builder_->setInsertionPointToStart(body);

        mlir::TypedAttr zero_attr;
        if (mlir::isa<mlir::FloatType>(et)) {
            zero_attr = builder_->getFloatAttr(et, 0.0);
        } else {
            zero_attr = builder_->getIntegerAttr(et, 0);
        }
        mlir::Value zero = builder_->create<mlir::arith::ConstantOp>(loc(), et, zero_attr);
        builder_->create<mlir::tensor::YieldOp>(loc(), zero);
    }
    return pad.getResult();
}

// The caller owns the complete semantic graph and the boundary ABI order.
mlir::ModuleOp SpineMlirBuilder::BuildModule(SpineGraph &        subgraph,
                                             ConstantIndexMap &  constant_indices,
                                             const std::string & func_name) {
    std::vector<std::string> variable_inputs;
    for (SpineTensor * input : subgraph.GetGraphInputs()) {
        if (input != nullptr && !subgraph.IsInitializer(input->Name())) {
            variable_inputs.push_back(input->Name());
        }
    }

    std::vector<std::string> variable_outputs;
    for (SpineTensor * output : subgraph.GetGraphOutputs()) {
        if (output != nullptr) {
            variable_outputs.push_back(output->Name());
        }
    }

    return BuildModule(subgraph, constant_indices, variable_inputs, variable_outputs, func_name);
}

mlir::ModuleOp SpineMlirBuilder::BuildModule(SpineGraph &                     subgraph,
                                             ConstantIndexMap &               constant_indices,
                                             const std::vector<std::string> & variable_inputs,
                                             const std::vector<std::string> & variable_outputs,
                                             const std::string &              func_name) {
    ok_ = true;
    error_.clear();
    value_map_.clear();

    ReconcileCoverage(subgraph, variable_inputs, variable_outputs);
    if (!ok_) {
        return {};
    }

    std::vector<std::string> constants = CollectConstantNames(subgraph);
    constant_indices.clear();
    for (uint32_t i = 0; i < constants.size(); ++i) {
        constant_indices[constants[i]] = i;
    }

    if (module_) {
        module_.erase();
    }
    module_ = mlir::ModuleOp::create(loc(func_name));

    // Target info via DLTI so downstream passes can query arch/threads through
    // the standard DataLayout/DLTI query interface.
    {
        auto ctx     = context_.get();
        auto strAttr = [&](llvm::StringRef s) {
            return builder_->getStringAttr(s);
        };

        mlir::DataLayoutEntryInterface archEntry =
            mlir::DataLayoutEntryAttr::get(strAttr("arch_id"), strAttr(options_.arch_id));
        mlir::DataLayoutEntryInterface threadEntry =
            mlir::DataLayoutEntryAttr::get(strAttr("num_threads"), builder_->getI32IntegerAttr(options_.num_threads));

        auto deviceSpec = mlir::TargetDeviceSpecAttr::get(
            ctx, llvm::ArrayRef<mlir::DataLayoutEntryInterface>{ archEntry, threadEntry });

        mlir::DataLayoutEntryInterface cpuEntry = mlir::DataLayoutEntryAttr::get(strAttr("CPU"), deviceSpec);
        auto                           systemSpec =
            mlir::TargetSystemSpecAttr::get(ctx, llvm::ArrayRef<mlir::DataLayoutEntryInterface>{ cpuEntry });

        module_->setAttr(mlir::DLTIDialect::kTargetSystemDescAttrName, systemSpec);
    }

    std::vector<mlir::Type> arg_types;
    AppendArgTypes(subgraph, variable_inputs, arg_types);
    if (!ok_) {
        return {};
    }

    std::vector<mlir::Type> ret_types;
    for (const std::string & name : variable_outputs) {
        SpineTensor * output = subgraph.GetSpineTensor(name);
        if (output == nullptr) {
            ok_    = false;
            error_ = "Graph output '" + name + "': no such tensor in subgraph";
            return {};
        }
        mlir::Type type = TensorType(output->Dim(), output->Type());
        if (!type) {
            ok_    = false;
            error_ = "Graph output '" + name + "': unsupported element type";
            return {};
        }
        ret_types.push_back(type);
    }

    auto func_type = builder_->getFunctionType(arg_types, ret_types);
    builder_->setInsertionPointToEnd(module_.getBody());
    auto          func  = builder_->create<mlir::func::FuncOp>(loc(func_name), func_name, func_type);
    mlir::Block * entry = func.addEntryBlock();
    builder_->setInsertionPointToStart(entry);
    llvm::SmallVector<int64_t> input_ranks;
    input_ranks.reserve(arg_types.size());
    for (const auto & type : arg_types) {
        input_ranks.push_back(mlir::cast<mlir::RankedTensorType>(type).getRank());
    }
    llvm::SmallVector<int64_t> output_ranks;
    llvm::SmallVector<int64_t> output_element_bytes;
    output_ranks.reserve(ret_types.size());
    output_element_bytes.reserve(ret_types.size());
    for (const auto & type : ret_types) {
        output_ranks.push_back(mlir::cast<mlir::RankedTensorType>(type).getRank());
    }
    for (const std::string & name : variable_outputs) {
        SpineTensor * output = subgraph.GetSpineTensor(name);
        const auto    bytes  = output == nullptr ? 0 : ElementTypeSizeBytes(output->Type());
        if (bytes == 0) {
            ok_    = false;
            error_ = "Graph output '" + name + "': unsupported element byte size";
            return {};
        }
        output_element_bytes.push_back(bytes);
    }

    func->setAttr("__require_context__", builder_->getUnitAttr());

    // Entry metadata consumed by the WrapSpineMLIRMemrefEntry pass: it looks
    // for these attributes to identify the model entry function and generate
    // the SpineMlirRunFn-ABI wrapper. Without them the wrapper pass skips the
    // module and dlsym returns the raw memref-returning impl, which does not
    // match the SpineMlirRunFn signature.
    func->setAttr("spert.entry_input_ranks", mlir::DenseI64ArrayAttr::get(builder_->getContext(), input_ranks));
    func->setAttr("spert.entry_output_ranks", mlir::DenseI64ArrayAttr::get(builder_->getContext(), output_ranks));
    func->setAttr("spert.entry_output_element_bytes",
                  mlir::DenseI64ArrayAttr::get(builder_->getContext(), output_element_bytes));

    for (size_t i = 0; i < variable_inputs.size(); ++i) {
        mlir::BlockArgument arg = entry->getArgument(i);
        arg.setLoc(NameLocFor(variable_inputs[i]));
        value_map_[variable_inputs[i]] = arg;
    }

    for (const std::string & name : constants) {
        if (!MaterializeConstant(subgraph, name, constant_indices)) {
            ok_ = false;
            return {};
        }
    }

    for (size_t idx : subgraph.GetSpineNodesInTopologicalOrder()) {
        SpineNode * node = subgraph.GetSpineNode(idx);
        if (node == nullptr) {
            continue;
        }
        const std::string & op       = node->OpType();
        auto                lowering = lowering_registry_.Lookup(op);
        if (!lowering) {
            ok_    = false;
            error_ = "Unsupported op in this cut: " + op;
            return {};
        }
        SpineMlirLoweringContext lowering_context(*this, subgraph);
        if (!lowering(lowering_context, node)) {
            ok_ = false;
            return {};
        }
    }

    llvm::SmallVector<mlir::Value> ret_vals;
    for (const std::string & name : variable_outputs) {
        mlir::Value value = ValueOf(name);
        if (!value) {
            ok_    = false;
            error_ = "Graph output '" + name + "' has no producer";
            return {};
        }
        ret_vals.push_back(value);
    }
    builder_->create<mlir::func::ReturnOp>(loc(), ret_vals);

    // DEBUG: dump module before verify to inspect malformed ops. Writes to
    // SPACEMIT_EP_MLIR_CACHE_DIR (same dir as the JIT artifacts) so the dump
    // lives next to the .ll / .s / .so outputs using the configured runtime cache.
    //
    // Always bytecode: MLIR's text printer hits a qsort_r crash in RISC-V
    // glibc msort_with_tmp when printing certain ops (notably linalg.generic
    // with 0-D tensor operands from the GAP/Relu lowerings). The bytecode
    // writer bypasses Operation::print/AsmState entirely.
    //
    // When SPACEMIT_EP_MLIR_DUMP_PREVERIFY=1 is set, also produce a text IR
    // alongside the bytecode by round-tripping through spine-graph-opt
    // (its text printer does not hit the qsort_r crash on round-tripped IR).
    // Best-effort: a round-trip failure only logs a warning, it must not
    // break the JIT compile.
    if (auto * env = std::getenv(SPACEMIT_EP_MLIR_DUMP_PREVERIFY)) {
        if (atoi(env) > 0) {
            auto cache_dir =
                ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(SPACEMIT_EP_MLIR_CACHE_DIR, "");
            if (cache_dir.empty()) {
                cache_dir = (std::filesystem::temp_directory_path() / "spacemit_ep_mlir_modules").string();
            }
            std::filesystem::create_directories(cache_dir);
            std::string dump_path =
                (std::filesystem::path(cache_dir) / ("mlir_preverify_" + func_name + ".mlir")).string();
            std::error_code      ec;
            llvm::raw_fd_ostream os(dump_path, ec);
            if (!ec) {
                auto result = mlir::writeBytecodeToFile(module_, os);
                if (mlir::failed(result)) {
                    llvm::errs() << "[MLIR] pre-verify bytecode write FAILED path " << dump_path << "\n";
                } else {
                    llvm::errs() << "[MLIR] pre-verify dump -> " << dump_path << " (bytecode)\n";
                }
                os.flush();

                if (mlir::succeeded(result)) {
                    auto        spine_graph_opt = ResolveMlirTool(SPACEMIT_EP_MLIR_GRAPH_OPT, "spine-graph-opt");
                    std::string text_path       = dump_path + "_text.mlir";
                    const auto  text_cmd =
                        ::spacemit::utils::RunProcess({ spine_graph_opt, "--mlir-print-debuginfo",
                                                        "--mlir-print-local-scope", dump_path, "-o", text_path });
                    const auto cmd = fmt::format("{} --mlir-print-debuginfo --mlir-print-local-scope {} -o {}",
                                                 spine_graph_opt, dump_path, text_path);
                    if (text_cmd.exited && text_cmd.exit_code == 0) {
                        std::string readable_error;
                        if (!SimplifyReadableMlirDump(text_path, readable_error)) {
                            llvm::errs() << "[MLIR] pre-verify text cleanup FAILED " << readable_error << "\n";
                        }
                        llvm::errs() << "[MLIR] pre-verify text dump -> " << text_path << "\n";
                    } else {
                        llvm::errs() << "[MLIR] pre-verify text round-trip FAILED cmd=" << cmd << "\n";
                    }
                }
            }
        }
    }

    if (auto * env = std::getenv(SPACEMIT_EP_MLIR_SKIP_VERIFY)) {
        if (atoi(env) > 0) {
            llvm::errs() << "[MLIR] skipping verify (" << SPACEMIT_EP_MLIR_SKIP_VERIFY << "=1)\n";
            return module_;
        }
    }
    if (mlir::failed(mlir::verify(module_))) {
        ok_    = false;
        error_ = "MLIR verification failed for constructed module";
        return {};
    }
    return module_;
}

}  // namespace spacemit::backend
