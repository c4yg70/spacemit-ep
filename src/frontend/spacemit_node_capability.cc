// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "frontend/spacemit_node_capability.h"
#include "paddle/frontend/bitwise.h"
#include "paddle/frontend/compare.h"
#include "paddle/frontend/constant_of_shape.h"
#include "paddle/frontend/grid_sample.h"
#include "paddle/frontend/logical.h"
#include "paddle/frontend/lstm.h"
#include "paddle/frontend/tensor_movement.h"
#include "paddle/frontend/utils.h"
#include "paddle/frontend/where.h"
#include "utils/node_helper.h"

namespace onnxruntime {

namespace spacemit {

std::pair<bool, int64_t> SpineDepthToSpaceNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                                    const ::spacemit::framework::SpineGraph &) const {
    const auto & inputs  = node->Inputs();
    const auto & outputs = node->Outputs();
    if (inputs.size() != 1 || outputs.size() != 1 || !inputs[0] || !outputs[0] || !inputs[0]->GetShape() ||
        !outputs[0]->GetShape() || !inputs[0]->GetDeclaredType() || !outputs[0]->GetDeclaredType()) {
        return { false, 0 };
    }
    const auto type = inputs[0]->GetDeclaredType()->tensor_type().elem_type();
    if (type != outputs[0]->GetDeclaredType()->tensor_type().elem_type()) {
        return { false, 0 };
    }
    const int64_t        bytes = type == type_float32 || type == type_int32 ? 4 :
                                 type == type_float16                       ? 2 :
                                 type == type_int8 || type == type_uint8    ? 1 :
                                                                              0;
    std::vector<int64_t> input, output;
    for (const auto & dim : inputs[0]->GetShape()->dim()) {
        input.push_back(dim.has_dim_value() ? dim.dim_value() : -1);
    }
    for (const auto & dim : outputs[0]->GetShape()->dim()) {
        output.push_back(dim.has_dim_value() ? dim.dim_value() : -1);
    }
    const bool supported = ResolveDepthToSpace(node->Attributes(), node->OpDomain(), input, output, bytes, nullptr);
    return { supported, supported ? 1 : 0 };
}

SpineNodeDefaultCapability::SpineNodeDefaultCapability() {
    input_types_.push_back(type_float32);
    output_types_.push_back(type_float32);
}

SpineNodeDefaultCapability::SpineNodeDefaultCapability(std::vector<ORT_DataType> input_types,
                                                       std::vector<ORT_DataType> output_types) {
    for (ORT_DataType datatype : input_types) {
        input_types_.push_back(datatype);
    }
    for (ORT_DataType datatype : output_types) {
        output_types_.push_back(datatype);
    }

    if (output_types_.size() == 0) {
        for (ORT_DataType datatype : input_types) {
            output_types_.push_back(datatype);
        }
    }
}

std::pair<bool, int64_t> SpineNodeDefaultCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                               const ::spacemit::framework::SpineGraph & graph) const {
    // A plugin EP is only shown nodes that are not yet assigned, so there is no
    // EProvider-type pre-check here.
    // The LSTM family is implemented by the Default backend. Its source contract
    // checks every dtype itself, and the generic check below would reject a node
    // that omits Y and keeps only Y_h or Y_c.
    if (node->OpType() == "LSTM" || node->OpType() == "DynamicQuantizeLSTM") {
        return ResolveDefaultLstm(*node, graph) ? std::make_pair<bool, int64_t>(true, 10) :
                                                  std::make_pair<bool, int64_t>(false, 0);
    }
    if (!IsTypeSupported(node, graph)) {
        return std::make_pair<bool, int64_t>(false, 0);
    }
    int64_t score     = 0;
    auto    node_type = node->OpType();

    static const std::unordered_map<std::string_view, int64_t> node_score_map = {
        { "Conv",                  10 },
        { "ConvTranspose",         10 },
        { "Gemm",                  10 },
        { "MatMul",                10 },
        { "Einsum",                10 },
        { "DynamicQuantizeMatMul", 10 },
        { "DynamicQuantizeLSTM",   10 },
        { "LSTM",                  10 },
        { "MatMulInteger",         10 },
        { "Equal",                 10 },
        { "Attention",             10 },
        { "YoloDecode",            10 },
        { "MaxPool",               5  },
        { "GlobalMaxPool",         5  },
        { "AveragePool",           5  },
        { "GlobalAveragePool",     5  },
    };

    auto it = node_score_map.find(node_type);
    if (it != node_score_map.end()) {
        score = it->second;
    } else {
        score = 1;
    }

    if (node_type == "Attention") {
        const auto & attrs = node->Attributes();

        auto is_causal_it = attrs.find("is_causal");
        if (is_causal_it != attrs.end() && is_causal_it->second.i() != 0) {
            return std::make_pair<bool, int64_t>(false, 0);
        }

        auto softcap_it = attrs.find("softcap");
        if (softcap_it != attrs.end() && softcap_it->second.f() != 0.0f) {
            return std::make_pair<bool, int64_t>(false, 0);
        }
    }

    if (node_type == "Shape") {
        return ResolveShape(*node) ? std::make_pair<bool, int64_t>(true, std::move(score)) :
                                     std::make_pair<bool, int64_t>(false, 0);
    }

    return std::make_pair<bool, int64_t>(true, std::move(score));
}

bool SpineNodeDefaultCapability::IsTypeSupported(const ::spacemit::framework::SpineNode *  node,
                                                 const ::spacemit::framework::SpineGraph & graph) const {
    const auto * input       = node->InputPtr(0);
    const auto * output      = node->OutputCount() ? node->OutputPtr(0) : nullptr;
    const auto * input_type  = input ? input->GetDeclaredType() : nullptr;
    const auto * output_type = output ? output->GetDeclaredType() : nullptr;
    if (!input_type || !output_type || !input_type->has_tensor_type() || !output_type->has_tensor_type()) {
        return false;
    }
    const bool input_dtype_check  = std::find(input_types_.begin(), input_types_.end(),
                                              input_type->tensor_type().elem_type()) != input_types_.end();
    const bool output_dtype_check = std::find(output_types_.begin(), output_types_.end(),
                                              output_type->tensor_type().elem_type()) != output_types_.end();
    return output_dtype_check && input_dtype_check;
}

std::pair<bool, int64_t> SpineConvNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                            const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    if (supported) {
        const auto & attrs  = node->Attributes();
        const auto * weight = node->InputPtr(1);
        if (attrs.find("kernel_shape") != attrs.end()) {
            auto & kernel_shape_attr = attrs.at("kernel_shape");
            if (kernel_shape_attr.ints_size() > 3) {
                supported = false;
            }
        } else if (weight && weight->Exists()) {
            // ONNX defaults kernel_shape to the spatial dimensions of W for both convolutions.
            const auto & dims = weight->Dim();
            supported         = dims.size() >= 3 && dims.size() <= 5 &&
                        std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim > 0; });
        } else {
            supported = false;
        }
        bool check_b_constant = weight && weight->Exists() && graph.IsConstantInitializer(weight->Name());
        if (weight && weight->GetProducer().Exists()) {
            const auto * producer = weight->GetProducer().GetNode();
            check_b_constant =
                producer->OpType() == "DequantizeLinear" &&
                std::all_of(producer->Inputs().begin(), producer->Inputs().end(),
                            [&](const auto * input) { return !input || graph.IsConstantInitializer(input->Name()); });
        }

        supported = supported && check_b_constant;
    }
    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineGemmNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                            const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    auto node_type             = node->OpType();

    if (supported) {
        const auto & attrs  = node->Attributes();
        int64_t      transA = 0, transB = 0;
        float        alpha = 1.0f, beta = 1.0f;
        if (attrs.find("transA") != attrs.end()) {
            transA = attrs.at("transA").i();
        }

        if (attrs.find("transB") != attrs.end()) {
            transB = attrs.at("transB").i();
        }

        if (attrs.find("alpha") != attrs.end()) {
            alpha = attrs.at("alpha").f();
        }

        if (attrs.find("beta") != attrs.end()) {
            beta = attrs.at("beta").f();
        }

        supported = supported && transA == 0 && alpha == 1.0f && beta == 1.0f;
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpinePoolNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                            const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    auto node_type             = node->OpType();

    if (supported) {
        const auto &                   attrs             = node->Attributes();
        bool                           count_include_pad = false;
        bool                           pads_zero         = true;
        ::spacemit::utils::AutoPadType auto_pad          = ::spacemit::utils::AutoPadType::NOTSET;
        if (attrs.find("count_include_pad") != attrs.end()) {
            count_include_pad = attrs.at("count_include_pad").i() != 0;
        }

        if (attrs.find("auto_pad") != attrs.end()) {
            auto_pad = ::spacemit::utils::StringToAutoPadType(attrs.at("auto_pad").s());
        }

        if (attrs.find("pads") != attrs.end()) {
            auto & pads_attr = attrs.at("pads");
            for (int i = 0; i < pads_attr.ints_size(); ++i) {
                pads_zero = pads_attr.ints(i) == 0 && pads_zero;
            }
        }

        // SAME may introduce padding even when no explicit pads are present.
        const bool may_have_padding = !pads_zero || auto_pad == ::spacemit::utils::AutoPadType::SAME_UPPER ||
                                      auto_pad == ::spacemit::utils::AutoPadType::SAME_LOWER;
        if (node_type == "AveragePool" && !count_include_pad && may_have_padding && !allow_padded_exclude_) {
            supported = false;
        }
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineReduceNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                              const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    auto node_type             = node->OpType();

    if (supported) {
        int  input_idx   = 0;
        auto node_inputs = node->Inputs();
        for (auto input_def : node_inputs) {
            auto input_name = input_def ? input_def->Name() : std::string();
            if (input_idx != 0) {
                supported = supported && (!input_def || graph.IsConstantInitializer(input_name));
            }
            ++input_idx;
        }
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineResizeNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                              const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    auto node_type             = node->OpType();

    if (supported) {
        const auto & attrs = node->Attributes();
        if (attrs.find("coordinate_transformation_mode") != attrs.end()) {
            auto coordinate_transform_mode = attrs.at("coordinate_transformation_mode").s();
            supported =
                (coordinate_transform_mode == "asymmetric" || coordinate_transform_mode == "half_pixel") && supported;
        }

        if (attrs.find("mode") != attrs.end()) {
            auto mode = attrs.at("mode").s();
            supported = (mode == "nearest" || mode == "linear") && supported;
        }
    }

    if (supported) {
        supported = ResizeScaleSupported(node, graph);
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

bool SpineResizeNodeCapability::ResizeScaleSupported(const ::spacemit::framework::SpineNode *  node,
                                                     const ::spacemit::framework::SpineGraph & graph) const {
    auto is_factor_supported = [](float factor) {
        if (factor <= 0.0f) {
            return false;
        }
        bool is_integer = (factor == std::floor(factor)) && (factor <= 32.0f) && (factor >= 1.0f);
        bool is_half    = std::fabs(factor - 0.5f) < 1e-6f;
        return is_integer || is_half;
    };

    auto read_constant_floats = [&](const std::string & name, std::vector<float> & out) {
        const ONNX_NAMESPACE::TensorProto * tp = graph.GetConstantInitializer(name);
        if (tp == nullptr) {
            return false;
        }
        size_t n = 1;
        for (int i = 0; i < tp->dims_size(); ++i) {
            n *= static_cast<size_t>(tp->dims(i));
        }
        out.clear();
        if (tp->has_raw_data()) {
            const float * data = reinterpret_cast<const float *>(tp->raw_data().data());
            out.assign(data, data + n);
        } else {
            out.assign(tp->float_data().begin(), tp->float_data().end());
        }
        return !out.empty();
    };

    auto read_constant_int64s = [&](const std::string & name, std::vector<int64_t> & out) {
        const ONNX_NAMESPACE::TensorProto * tp = graph.GetConstantInitializer(name);
        if (tp == nullptr) {
            return false;
        }
        size_t n = 1;
        for (int i = 0; i < tp->dims_size(); ++i) {
            n *= static_cast<size_t>(tp->dims(i));
        }
        out.clear();
        if (tp->has_raw_data()) {
            const int64_t * data = reinterpret_cast<const int64_t *>(tp->raw_data().data());
            out.assign(data, data + n);
        } else {
            out.assign(tp->int64_data().begin(), tp->int64_data().end());
        }
        return !out.empty();
    };

    auto node_inputs = node->Inputs();

    if (node_inputs.size() > 2 && node_inputs[2] && node_inputs[2]->Exists()) {
        std::vector<float> scales;
        if (read_constant_floats(node_inputs[2]->Name(), scales)) {
            for (float s : scales) {
                if (!is_factor_supported(s)) {
                    return false;
                }
            }
            return true;
        }
        if (!graph.IsConstantInitializer(node_inputs[2]->Name())) {
            return false;
        }
    }

    if (node_inputs.size() > 3 && node_inputs[3] && node_inputs[3]->Exists()) {
        std::vector<int64_t> sizes;
        if (read_constant_int64s(node_inputs[3]->Name(), sizes)) {
            const ONNX_NAMESPACE::TensorShapeProto * in_shape = node_inputs[0]->GetShape();
            if (in_shape == nullptr || static_cast<size_t>(in_shape->dim_size()) != sizes.size()) {
                return false;
            }
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (!in_shape->dim(static_cast<int>(i)).has_dim_value()) {
                    return false;
                }
                int64_t in_dim = in_shape->dim(static_cast<int>(i)).dim_value();
                if (in_dim <= 0) {
                    return false;
                }
                if (!is_factor_supported(static_cast<float>(sizes[i]) / static_cast<float>(in_dim))) {
                    return false;
                }
            }
            return true;
        }
        if (!graph.IsConstantInitializer(node_inputs[3]->Name())) {
            return false;
        }
    }

    return true;
}

std::pair<bool, int64_t> SpineTensorNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                              const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);
    auto node_type             = node->OpType();

    if (supported) {
        auto & op_type = node->OpType();
        auto & op_name = node->Name();
        if (op_type == "Reshape" || op_type == "Squeeze" || op_type == "Unsqueeze" || op_type == "Split" ||
            op_type == "Slice" || op_type == "Tile" || op_type == "Expand") {
            const bool shape_derived_reshape =
                op_type == "Reshape" && ResolveShapeDerivedReshape(*node, graph, nullptr, /*allow_runtime_shape=*/true);
            const bool shape_derived_slice = op_type == "Slice" && ResolveShapeDerivedSlice(*node, graph);
            if (!shape_derived_slice) {
                int  input_idx   = 0;
                auto node_inputs = node->Inputs();
                for (auto input_def : node_inputs) {
                    auto input_name = input_def ? input_def->Name() : std::string();
                    if (input_idx != 0 && !(shape_derived_reshape && input_idx == 1)) {
                        supported = supported && (!input_def || graph.IsConstantInitializer(input_name));
                    }
                    ++input_idx;
                }
            }
        }
        if (op_type == "Slice") {
            // Plugin graphs provide the node's schema version, not the model's opset imports.
            supported = supported && node->SinceVersion() >= 10;
        }
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineScatterNDNodeCapability::Supported(
    const ::spacemit::framework::SpineNode *  node,
    const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);

    if (!supported) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    const auto & attrs        = node->Attributes();
    auto         reduction_it = attrs.find("reduction");
    if (reduction_it != attrs.end()) {
        if (reduction_it->second.s() != "none") {
            return std::make_pair<bool, int64_t>(false, 0);
        }
    }

    auto node_inputs = node->Inputs();
    if (node_inputs.size() < 3 || node_inputs[0] == nullptr || node_inputs[2] == nullptr ||
        node_inputs[0]->GetDeclaredType() == nullptr || node_inputs[2]->GetDeclaredType() == nullptr) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    const auto data_type    = node_inputs[0]->GetDeclaredType()->tensor_type().elem_type();
    const auto updates_type = node_inputs[2]->GetDeclaredType()->tensor_type().elem_type();
    if (data_type != updates_type) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineGridSampleNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                                  const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveGridSample(*node);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpineWhereNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                             const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveWhere(*node);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpineCompareNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                               const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveCompare(*node);
    if (!supported) {
        return { false, 0 };
    }
    return { true, node->OpType() == "Equal" ? 10 : 1 };
}

std::pair<bool, int64_t> SpineLogicalNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                               const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveLogical(*node);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpineBitwiseNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                               const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveBitwise(*node);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpineConstantOfShapeNodeCapability::Supported(
    const ::spacemit::framework::SpineNode *  node,
    const ::spacemit::framework::SpineGraph & graph) const {
    const bool supported = ResolveConstantOfShape(*node, graph);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpineGatherElementsNodeCapability::Supported(const ::spacemit::framework::SpineNode * node,
                                                                      const ::spacemit::framework::SpineGraph &) const {
    const bool supported = ResolveGatherElements(*node, nullptr, /*allow_dynamic=*/true);
    return { supported, supported ? 1 : 0 };
}

std::pair<bool, int64_t> SpinePadNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                           const ::spacemit::framework::SpineGraph & graph) const {
    bool    supported          = false;
    int64_t score              = 0;
    std::tie(supported, score) = SpineNodeDefaultCapability::Supported(node, graph);

    if (!supported) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    const auto & attrs = node->Attributes();
    if (auto mode_it = attrs.find("mode"); mode_it != attrs.end()) {
        const auto & mode = mode_it->second.s();
        if (mode != "constant" && mode != "reflect" && mode != "edge") {
            return std::make_pair<bool, int64_t>(false, 0);
        }
    }

    auto node_inputs = node->Inputs();
    if (node_inputs.size() < 2 || node_inputs[1] == nullptr || node_inputs[1]->Name().empty()) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    if (!graph.IsConstantInitializer(node_inputs[1]->Name())) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    if (node_inputs.size() > 2 && node_inputs[2] != nullptr && !node_inputs[2]->Name().empty() &&
        !graph.IsConstantInitializer(node_inputs[2]->Name())) {
        return std::make_pair<bool, int64_t>(false, 0);
    }

    return std::make_pair<bool, int64_t>(std::move(supported), std::move(score));
}

std::pair<bool, int64_t> SpineSoftmaxNodeCapability::Supported(const ::spacemit::framework::SpineNode *  node,
                                                               const ::spacemit::framework::SpineGraph & graph) const {
    const auto [supported, score] = SpineNodeDefaultCapability::Supported(node, graph);
    return supported && ResolveSoftmaxAxis(*node) ? std::make_pair(true, score) : std::make_pair(false, int64_t{ 0 });
}

}  // namespace spacemit
}  // namespace onnxruntime
