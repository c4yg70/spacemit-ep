// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "frontend/spacemit_op_manager.h"

#include "frontend/spacemit_node_capability.h"

namespace onnxruntime {
namespace spacemit {

namespace {
std::string GetNodeType(const ::spacemit::framework::SpineNode * node) {
    auto node_domain    = node->OpDomain();
    auto node_type      = node->OpType();
    auto node_spec_name = node_type;
    if (node_domain != ::spacemit::framework::kOnnxDomain && node_domain != ::spacemit::framework::kOnnxDomainAlias &&
        node_domain != ::spacemit::framework::kMSInternalNHWCDomain &&
        node_domain != ::spacemit::framework::kMSDomain) {
        node_spec_name = node_domain + "." + node_type;
    }
    return node_spec_name;
}
}  // namespace

SpineOpManager::SpineOpManager(const std::vector<std::string> disable_op_types,
                               const std::vector<std::string> disable_op_names) {
    ops_map_.emplace("DepthToSpace", std::make_unique<SpineDepthToSpaceNodeCapability>());
    for (auto op_name : disable_op_names) {
        disable_op_names_.emplace(op_name, 1);
    }

    const auto full_dtype = { type_float32, type_float16, type_int32, type_uint32, type_int8, type_uint8, type_bool };

    const auto float_dtype = { type_float32, type_float16 };

    const std::vector<ORT_DataType> all_numeric_dtype = {
        type_float32, type_float16, type_double, type_int8,  type_uint8,  type_int16,
        type_uint16,  type_int32,   type_uint32, type_int64, type_uint64,
    };

    const std::vector<ORT_DataType> all_scalar_dtype = {
        type_float32, type_float16, type_double, type_int8,  type_uint8,  type_int16,
        type_uint16,  type_int32,   type_uint32, type_int64, type_uint64, type_bool,
    };

    ops_map_.emplace(std::make_pair(
        "DynamicQuantizeMatMul",
        std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability({ type_float32 }, { type_float32 }))));
    ops_map_.emplace(std::make_pair(
        "DynamicQuantizeLSTM",
        std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability({ type_float32 }, { type_float32 }))));
    ops_map_.emplace(std::make_pair(
        "LSTM", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype, float_dtype))));
    ops_map_.emplace(
        std::make_pair("MatMulInteger", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(
                                            { type_int8, type_uint8 }, { type_int32 }))));

    // QDQ
    ops_map_.emplace(std::make_pair(
        "QuantizeLinear",
        std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype, { type_int8, type_uint8 }))));

    ops_map_.emplace(std::make_pair(
        "DynamicQuantizeLinear",
        std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype, { type_int8, type_uint8 }))));

    ops_map_.emplace(
        std::make_pair("DequantizeLinear", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(
                                               { type_int8, type_uint8, type_int32 }, float_dtype))));

    // Conv
    ops_map_.emplace(
        std::make_pair("Conv", std::unique_ptr<SpineNodeCapability>(new SpineConvNodeCapability(float_dtype))));
    // Gemm
    ops_map_.emplace(
        std::make_pair("Gemm", std::unique_ptr<SpineNodeCapability>(new SpineGemmNodeCapability(float_dtype))));
    ops_map_.emplace(
        std::make_pair("BatchGemm", std::unique_ptr<SpineNodeCapability>(new SpineGemmNodeCapability(float_dtype))));

    // ConvTranspose
    ops_map_.emplace(std::make_pair("ConvTranspose",
                                    std::unique_ptr<SpineNodeCapability>(new SpineConvNodeCapability(float_dtype))));

    // MatMul
    ops_map_.emplace(
        std::make_pair("MatMul", std::unique_ptr<SpineNodeCapability>(new SpineGemmNodeCapability(float_dtype))));
    ops_map_.emplace(std::make_pair("MultiHeadMatMul",
                                    std::unique_ptr<SpineNodeCapability>(new SpineGemmNodeCapability(float_dtype))));

    // Pooling
    ops_map_.emplace(
        std::make_pair("MaxPool", std::unique_ptr<SpineNodeCapability>(new SpinePoolNodeCapability(float_dtype))));

    ops_map_.emplace(std::make_pair(
        "AveragePool", std::unique_ptr<SpineNodeCapability>(new SpinePoolNodeCapability(float_dtype, {}, true))));

    ops_map_.emplace(std::make_pair("GlobalMaxPool",
                                    std::unique_ptr<SpineNodeCapability>(new SpinePoolNodeCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("GlobalAveragePool",
                                    std::unique_ptr<SpineNodeCapability>(new SpinePoolNodeCapability(float_dtype))));

    // Reduce
    ops_map_.emplace(
        std::make_pair("ReduceMean", std::unique_ptr<SpineNodeCapability>(new SpineReduceNodeCapability(float_dtype))));

    ops_map_.emplace(std::make_pair(
        "ReduceSum", std::unique_ptr<SpineNodeCapability>(new SpineReduceNodeCapability(all_numeric_dtype))));

    ops_map_.emplace(
        std::make_pair("ReduceMax", std::unique_ptr<SpineNodeCapability>(new SpineReduceNodeCapability(
                                        std::vector<ORT_DataType>{ type_float32, type_float16, type_int8 }))));

    ops_map_.emplace(std::make_pair("ArgMax", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(
                                                  { type_float32, type_float16, type_int8 }, { type_int64 }))));

    ops_map_.emplace(std::make_pair("ArgMin", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(
                                                  { type_float32, type_float16, type_int8 }, { type_int64 }))));

    // Binary
    const auto binary_arith_dtype = { type_float32, type_float16, type_int64 };

    ops_map_.emplace(
        std::make_pair("Sum", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair(
        "Add", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(binary_arith_dtype))));

    ops_map_.emplace(std::make_pair(
        "Sub", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(binary_arith_dtype))));

    ops_map_.emplace(std::make_pair(
        "Mul", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(binary_arith_dtype))));

    ops_map_.emplace(
        std::make_pair("Einsum", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("PRelu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair(
        "Div", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(binary_arith_dtype))));

    ops_map_.emplace(
        std::make_pair("Pow", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("LayerNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("RMSNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    // SimplifiedLayerNormalization and SkipSimplifiedLayerNormalization are handled by
    // SpineLayerNormOperator, which already selects the simplified code path and treats the absent
    // beta input accordingly. They only need capability entries here; without them
    // SpineOpManager::IsNodeSupported finds nothing in ops_map_ and rejects the node, which sends
    // every LayerNorm of an LLM back to the CPU EP.
    ops_map_.emplace(std::make_pair("SimplifiedLayerNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));
    ops_map_.emplace(std::make_pair("SkipSimplifiedLayerNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("InstanceNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("BatchNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("GroupNormalization",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    // Tensors
    std::vector<ORT_DataType> full_with_int64(full_dtype);
    full_with_int64.push_back(type_int64);

    ops_map_.emplace(std::make_pair("Shape", std::unique_ptr<SpineNodeCapability>(
                                                 new SpineNodeDefaultCapability(full_with_int64, { type_int64 }))));

    ops_map_.emplace(std::make_pair("Cast", std::unique_ptr<SpineNodeCapability>(
                                                new SpineNodeDefaultCapability(all_scalar_dtype, all_scalar_dtype))));

    ops_map_.emplace(
        std::make_pair("Concat", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_with_int64))));

    ops_map_.emplace(
        std::make_pair("Split", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_dtype))));

    ops_map_.emplace(std::make_pair(
        "Transpose", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(all_scalar_dtype))));

    ops_map_.emplace(std::make_pair(
        "Unsqueeze", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_with_int64))));

    ops_map_.emplace(std::make_pair(
        "Squeeze", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_with_int64))));

    ops_map_.emplace(std::make_pair(
        "Reshape", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_with_int64))));

    ops_map_.emplace(
        std::make_pair("Identity", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_dtype))));

    ops_map_.emplace(
        std::make_pair("Flatten", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_dtype))));

    std::vector<ORT_DataType> gather_dtype(full_with_int64);
    gather_dtype.insert(gather_dtype.end(), { type_double, type_int16, type_uint16, type_uint32, type_uint64 });
    ops_map_.emplace(
        std::make_pair("Gather", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(gather_dtype))));
    ops_map_.emplace("GatherElements", std::make_unique<SpineGatherElementsNodeCapability>());
    ops_map_.emplace("ConstantOfShape", std::make_unique<SpineConstantOfShapeNodeCapability>());

    ops_map_.emplace(std::make_pair(
        "ScatterND", std::unique_ptr<SpineNodeCapability>(new SpineScatterNDNodeCapability(full_dtype))));

    ops_map_.emplace(
        std::make_pair("GatherND", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_dtype))));

    ops_map_.emplace(
        std::make_pair("Slice", std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability(full_with_int64))));

    ops_map_.emplace("Pad",
                     std::make_unique<SpinePadNodeCapability>(std::vector<ORT_DataType>{
                         type_float32, type_float16, type_int32, type_int8, type_uint8, type_int64, type_bool }));
    ops_map_.emplace("Tile", std::make_unique<SpineTensorNodeCapability>(full_with_int64));
    ops_map_.emplace("Expand", std::make_unique<SpineTensorNodeCapability>(full_with_int64));

    ops_map_.emplace(std::make_pair(
        "spacemit_functions.WindowPartition",
        std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability({ type_float32, type_float16 }))));

    ops_map_.emplace(std::make_pair(
        "spacemit_functions.WindowReverse",
        std::unique_ptr<SpineNodeCapability>(new SpineTensorNodeCapability({ type_float32, type_float16 }))));

    ops_map_.emplace("GridSample", std::make_unique<SpineGridSampleNodeCapability>());

    ops_map_.emplace(std::make_pair("Resize", std::unique_ptr<SpineNodeCapability>(new SpineResizeNodeCapability(
                                                  { type_float32, type_float16, type_int8 }))));

    ops_map_.emplace(std::make_pair("RotaryEmbedding",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Softmax", std::unique_ptr<SpineNodeCapability>(new SpineSoftmaxNodeCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("LogSoftmax",
                                    std::unique_ptr<SpineNodeCapability>(new SpineSoftmaxNodeCapability(float_dtype))));

    // Unary
    ops_map_.emplace(
        std::make_pair("LeakyRelu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Relu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair(
        "Clip", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(all_numeric_dtype))));

    ops_map_.emplace(
        std::make_pair("Sigmoid", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Swish", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("HardSigmoid",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("HardSwish", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Elu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Gelu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Celu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Selu", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Erf", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Sqrt", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Abs", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(all_numeric_dtype))));

    ops_map_.emplace(
        std::make_pair("Neg", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Log", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(std::make_pair("Reciprocal",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Softplus", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Softsign", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Sin", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Cos", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Tan", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Sinh", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Cosh", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Tanh", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Floor", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace(
        std::make_pair("Ceil", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    ops_map_.emplace("Where", std::make_unique<SpineWhereNodeCapability>());

    ops_map_.emplace(std::make_pair(
        "IsNaN", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype, { type_bool }))));

    ops_map_.emplace("Equal", std::make_unique<SpineCompareNodeCapability>());

    ops_map_.emplace("Greater", std::make_unique<SpineCompareNodeCapability>());

    ops_map_.emplace("GreaterOrEqual", std::make_unique<SpineCompareNodeCapability>());

    ops_map_.emplace("Less", std::make_unique<SpineCompareNodeCapability>());

    ops_map_.emplace("LessOrEqual", std::make_unique<SpineCompareNodeCapability>());
    ops_map_.emplace("Not", std::make_unique<SpineLogicalNodeCapability>());
    ops_map_.emplace("And", std::make_unique<SpineLogicalNodeCapability>());
    ops_map_.emplace("Or", std::make_unique<SpineLogicalNodeCapability>());
    ops_map_.emplace("Xor", std::make_unique<SpineLogicalNodeCapability>());
    ops_map_.emplace("BitwiseNot", std::make_unique<SpineBitwiseNodeCapability>());
    ops_map_.emplace("BitwiseAnd", std::make_unique<SpineBitwiseNodeCapability>());
    ops_map_.emplace("BitwiseOr", std::make_unique<SpineBitwiseNodeCapability>());
    ops_map_.emplace("BitwiseXor", std::make_unique<SpineBitwiseNodeCapability>());
    ops_map_.emplace(
        std::make_pair("Attention", std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    // Custom
    ops_map_.emplace(std::make_pair("spacemit_functions.YoloDecode",
                                    std::unique_ptr<SpineNodeCapability>(new SpineNodeDefaultCapability(float_dtype))));

    for (auto disable_op : disable_op_types) {
        auto it = ops_map_.erase(disable_op);
        if (it) {
            std::cerr << "operator [" << disable_op << "] has been disabled.";
        }
    }
}

std::pair<bool, int64_t> SpineOpManager::IsNodeSupported(const ::spacemit::framework::SpineNode *  node,
                                                         const ::spacemit::framework::SpineGraph & graph) const {
    auto node_spec_name = GetNodeType(node);
    auto node_name      = node->Name();
    if (auto disable_it = disable_op_names_.find(node_name); disable_it != disable_op_names_.end()) {
        std::cerr << "operator " << node_name << " [" << node_spec_name << "] has been disabled.";
        return std::make_pair(false, static_cast<int64_t>(0));
    }

    // ── Check plugin ops (FullOperator only — DispatchOnly plugins are handled in AddKernels) ──
    auto plugin_it = plugin_ops_map_.find(node_spec_name);
    if (plugin_it != plugin_ops_map_.end()) {
        auto [p_ok, p_score] = plugin_it->second->Supported(node, graph);
        if (!p_ok) {
            std::cerr << "operator " << node_spec_name << " " << node_name << " (FullOperator) not supported";
        }
        return std::make_pair(p_ok, static_cast<int64_t>(p_score));
    }

    // ── Check built-in ops map ──
    auto builtin_it = ops_map_.find(node_spec_name);
    if (builtin_it == ops_map_.end()) {
        std::cerr << "operator " << node_spec_name << " " << node_name << " not supported";
        return std::make_pair(false, static_cast<int64_t>(0));
    }

    return builtin_it->second->Supported(node, graph);
}

bool SpineOpManager::IsOpTypeAvalible(const ::spacemit::framework::SpineNode * node) const {
    auto name = GetNodeType(node);
    if (ops_map_.find(name) != ops_map_.end()) {
        return true;
    }
    return plugin_ops_map_.find(name) != plugin_ops_map_.end();
}

bool SpineOpManager::RegisterPluginCapability(const std::string &                  op_type,
                                              std::unique_ptr<SpineNodeCapability> capability) {
    auto [it, inserted] = plugin_ops_map_.emplace(op_type, std::move(capability));
    if (!inserted) {
        std::cerr << "Plugin capability for op_type [" << op_type << "] already registered, skipping.";
    }
    return inserted;
}

void SpineOpManager::UnregisterPluginCapability(const std::string & op_type) {
    plugin_ops_map_.erase(op_type);
}

}  // namespace spacemit
}  // namespace onnxruntime
