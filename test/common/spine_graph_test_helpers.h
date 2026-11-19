// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shared graph-building helpers for tile-compiler tests. These wrap every
// node type that carries attributes (Conv, Pool, Transpose, Concat, Split,
// Flatten, Gemm, Reshape, QDQ) so test files declare only the DAG topology
// (tensor names + node + inputs → outputs) without exposing attribute
// details.
//
// The `nhwc` parameter (default false) controls whether `data_format=NHWC`
// is emitted.  NHWC graphs (spine_model_test_builder, e2e, lowering) pass
// nhwc=true; NCHW graphs (frontend_test) pass the default false.

#pragma once

#include <string>
#include <vector>

#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace test_helpers {

using Dims = SpineDims;

// ---------------------------------------------------------------------------
// QDQ helpers (layout-agnostic — no data_format attribute)
// ---------------------------------------------------------------------------

/// Wrap an existing f32 activation tensor `name` in a QuantizeLinear +
/// DequantizeLinear pair. Creates the `<name>_scale`/`<name>_zp` initializers
/// and `<name>_q` (i8) / `<name>_dq` (f32) tensors. Returns the dequantized
/// (f32) tensor name.
inline std::string AddActivationQdq(SpineGraphTestBuilder & builder, const std::string & name, Dims shape) {
    builder.AddInitializer(name + "_scale", { 1 }, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer(name + "_zp", { 1 }, ::spacemit::core::dtype::kInt8);
    builder.AddTensor(name + "_q", shape, ::spacemit::core::dtype::kInt8);
    builder.AddTensor(name + "_dq", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("q_" + name, "QuantizeLinear", { name, name + "_scale", name + "_zp" }, { name + "_q" });
    builder.AddNode("dq_" + name, "DequantizeLinear", { name + "_q", name + "_scale", name + "_zp" }, { name + "_dq" });
    return name + "_dq";
}

/// Same as above but reuses existing `scale_name`/`zp_name` initializers
/// (shared scale/zp pattern, e.g. SEModuleFusionWithQdq).  The caller must
/// have already created those initializers.  Creates `<name>_q` (i8) and
/// `<name>_dq` (f32) tensors.  Returns the dequantized (f32) tensor name.
inline std::string AddActivationQdq(SpineGraphTestBuilder & builder,
                                    const std::string &     name,
                                    Dims                    shape,
                                    const std::string &     scale_name,
                                    const std::string &     zp_name) {
    builder.AddTensor(name + "_q", shape, ::spacemit::core::dtype::kInt8);
    builder.AddTensor(name + "_dq", shape, ::spacemit::core::dtype::kFloat32);
    builder.AddNode("q_" + name, "QuantizeLinear", { name, scale_name, zp_name }, { name + "_q" });
    builder.AddNode("dq_" + name, "DequantizeLinear", { name + "_q", scale_name, zp_name }, { name + "_dq" });
    return name + "_dq";
}

/// Dequantize a per-channel quantized conv weight. Creates the `<name>_q` (i8)
/// initializer with `weight_dims`, per-channel `<name>_scale` (f32) and
/// `<name>_zp` (i8) initializers with `scale_dims`, and the `<name>_dq` (f32)
/// tensor. Returns the dequantized (f32) weight name.
inline std::string AddWeightDequantize(SpineGraphTestBuilder & builder,
                                       const std::string &     name,
                                       Dims                    weight_dims,
                                       Dims                    scale_dims) {
    builder.AddInitializer(name + "_q", weight_dims, ::spacemit::core::dtype::kInt8);
    builder.AddInitializer(name + "_scale", scale_dims, ::spacemit::core::dtype::kFloat32);
    builder.AddInitializer(name + "_zp", scale_dims, ::spacemit::core::dtype::kInt8);
    builder.AddTensor(name + "_dq", weight_dims, ::spacemit::core::dtype::kFloat32);
    auto & dq = builder.AddNode("dq_" + name, "DequantizeLinear", { name + "_q", name + "_scale", name + "_zp" },
                                { name + "_dq" });
    // Logical ONNX weights are [OC, IC/group, KH, KW] (or [N, K]
    // for transB Gemm), so output-channel quantization uses axis zero.
    dq.AddAttribute("axis", 0);
    return name + "_dq";
}

// ---------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------

/// Emit a Conv node with standard attributes. `pads` is [t,l,b,r];
/// kernel_shape is inferred from pads when square. `group > 1` enables
/// depthwise.  When `nhwc=true`, `data_format=NHWC` is added.
inline ::spacemit::framework::SpineNode & AddConvNode(SpineGraphTestBuilder &          builder,
                                                      const std::string &              name,
                                                      const std::vector<std::string> & inputs,
                                                      const std::vector<std::string> & outputs,
                                                      const std::vector<int> &         pads,
                                                      int                              group                 = 1,
                                                      const std::vector<int> &         strides               = { 1, 1 },
                                                      const std::vector<int> &         dilations             = { 1, 1 },
                                                      bool                             nhwc                  = false,
                                                      const std::vector<int> &         explicit_kernel_shape = {}) {
    auto & node = builder.AddNode(name, "Conv", inputs, outputs);
    if (nhwc) {
        node.AddAttribute("data_format", "NHWC");
    }
    std::vector<int> kernel_shape = explicit_kernel_shape;
    if (kernel_shape.empty()) {
        kernel_shape = { 1, 1 };
        // No explicit kernel_shape: assume SAME padding (kernel = 2*pad+1). A
        // dilated kernel breaks that assumption (3x3 d2 needs pad 2), so pass
        // the explicit shape there.
        if (pads.size() == 4 && pads[0] == pads[1] && pads[1] == pads[2] && pads[2] == pads[3] &&
            dilations == std::vector<int>{ 1, 1 }) {
            const int kernel_size = 2 * pads[0] + 1;
            kernel_shape          = { kernel_size, kernel_size };
        }
    }
    node.AddAttribute("kernel_shape", kernel_shape);
    node.AddAttribute("strides", strides);
    node.AddAttribute("pads", pads);
    node.AddAttribute("dilations", dilations);
    if (group > 1) {
        node.AddAttribute("group", group);
    }
    return node;
}

// ---------------------------------------------------------------------------
// Pooling
// ---------------------------------------------------------------------------

/// Emit a MaxPool or AveragePool node. When `nhwc=true`, `data_format=NHWC`
/// is added.
inline ::spacemit::framework::SpineNode & AddPoolNode(SpineGraphTestBuilder &          builder,
                                                      const std::string &              name,
                                                      const std::string &              op_type,
                                                      const std::vector<std::string> & inputs,
                                                      const std::vector<std::string> & outputs,
                                                      const std::vector<int> &         kernel_shape,
                                                      const std::vector<int> &         strides,
                                                      const std::vector<int> &         pads = { 0, 0, 0, 0 },
                                                      int                              count_include_pad = -1,
                                                      bool                             nhwc              = false) {
    auto & node = builder.AddNode(name, op_type, inputs, outputs);
    if (nhwc) {
        node.AddAttribute("data_format", "NHWC");
    }
    node.AddAttribute("kernel_shape", kernel_shape);
    node.AddAttribute("strides", strides);
    node.AddAttribute("pads", pads);
    // Only AveragePool carries count_include_pad; -1 leaves the attribute off
    // (the importer default applies).
    if (count_include_pad >= 0) {
        node.AddAttribute("count_include_pad", count_include_pad);
    }
    return node;
}

/// Emit a GlobalAveragePool node. When `nhwc=true`, `data_format=NHWC` is
/// added.
inline ::spacemit::framework::SpineNode & AddGlobalAveragePoolNode(SpineGraphTestBuilder &          builder,
                                                                   const std::string &              name,
                                                                   const std::vector<std::string> & inputs,
                                                                   const std::vector<std::string> & outputs,
                                                                   bool                             nhwc = false) {
    auto & node = builder.AddNode(name, "GlobalAveragePool", inputs, outputs);
    if (nhwc) {
        node.AddAttribute("data_format", "NHWC");
    }
    return node;
}

// ---------------------------------------------------------------------------
// Transpose
// ---------------------------------------------------------------------------

/// Emit a Transpose node with the given permutation. When `nhwc=true`,
/// `data_format=NHWC` is added.
inline ::spacemit::framework::SpineNode & AddTransposeNode(SpineGraphTestBuilder &          builder,
                                                           const std::string &              name,
                                                           const std::vector<std::string> & inputs,
                                                           const std::vector<std::string> & outputs,
                                                           const std::vector<int> &         perm,
                                                           bool                             nhwc = false) {
    auto & node = builder.AddNode(name, "Transpose", inputs, outputs);
    if (nhwc) {
        node.AddAttribute("data_format", "NHWC");
    }
    node.AddAttribute("perm", perm);
    return node;
}

// ---------------------------------------------------------------------------
// Concat
// ---------------------------------------------------------------------------

/// Emit a Concat node along the given axis. When `nhwc=true`,
/// `data_format=NHWC` is added.
inline ::spacemit::framework::SpineNode & AddConcatNode(SpineGraphTestBuilder &          builder,
                                                        const std::string &              name,
                                                        const std::vector<std::string> & inputs,
                                                        const std::vector<std::string> & outputs,
                                                        int                              axis,
                                                        bool                             nhwc = false) {
    auto & node = builder.AddNode(name, "Concat", inputs, outputs);
    if (nhwc) {
        node.AddAttribute("data_format", "NHWC");
    }
    node.AddAttribute("axis", axis);
    return node;
}

// ---------------------------------------------------------------------------
// Split
// ---------------------------------------------------------------------------

/// Emit a Split node along the given axis.
inline ::spacemit::framework::SpineNode & AddSplitNode(SpineGraphTestBuilder &          builder,
                                                       const std::string &              name,
                                                       const std::vector<std::string> & inputs,
                                                       const std::vector<std::string> & outputs,
                                                       int                              axis) {
    auto & node = builder.AddNode(name, "Split", inputs, outputs);
    node.AddAttribute("axis", axis);
    return node;
}

// ---------------------------------------------------------------------------
// Flatten
// ---------------------------------------------------------------------------

/// Emit a Flatten node with the given axis (default 1 = collapse all but
/// the batch dim).
inline ::spacemit::framework::SpineNode & AddFlattenNode(SpineGraphTestBuilder &          builder,
                                                         const std::string &              name,
                                                         const std::vector<std::string> & inputs,
                                                         const std::vector<std::string> & outputs,
                                                         int                              axis = 1) {
    auto & node = builder.AddNode(name, "Flatten", inputs, outputs);
    node.AddAttribute("axis", axis);
    return node;
}

// ---------------------------------------------------------------------------
// Gemm
// ---------------------------------------------------------------------------

/// Emit a Gemm node with optional transB (default 0).  alpha and beta
/// default to 1.0.
inline ::spacemit::framework::SpineNode & AddGemmNode(SpineGraphTestBuilder &          builder,
                                                      const std::string &              name,
                                                      const std::vector<std::string> & inputs,
                                                      const std::vector<std::string> & outputs,
                                                      int                              transB = 0,
                                                      float                            alpha  = 1.0f,
                                                      float                            beta   = 1.0f) {
    auto & node = builder.AddNode(name, "Gemm", inputs, outputs);
    node.AddAttribute("alpha", alpha);
    node.AddAttribute("beta", beta);
    node.AddAttribute("transA", 0);
    node.AddAttribute("transB", transB);
    return node;
}

// ---------------------------------------------------------------------------
// Reshape
// ---------------------------------------------------------------------------

/// Emit a Reshape node with the given target shape.
inline ::spacemit::framework::SpineNode & AddReshapeNode(SpineGraphTestBuilder &          builder,
                                                         const std::string &              name,
                                                         const std::vector<std::string> & inputs,
                                                         const std::vector<std::string> & outputs,
                                                         const std::vector<int> &         shape) {
    auto & node = builder.AddNode(name, "Reshape", inputs, outputs);
    node.AddAttribute("shape", shape);
    return node;
}

}  // namespace test_helpers
}  // namespace spacemit
}  // namespace onnxruntime
