// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/frontend/op_utils.h"
#include "paddle/frontend/spine_graph_importer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "framework/spine_graph.h"
#include "paddle/common/ddim.h"
#include "paddle/common/shape_expression.h"
#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace cinn {
namespace tile_compiler {

using ::spacemit::framework::NodeAttributes;
using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

::pir::Type DTypeToPirType(DLDataType dtype, ::pir::IrContext * ctx) {
    switch (::spacemit::core::DTypeKey(dtype)) {
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat32):
            return ::pir::Float32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat64):
            return ::pir::Float64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat16):
            return ::pir::Float16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt32):
            return ::pir::Int32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt32):
            return ::pir::UInt32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt8):
            return ::pir::Int8Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt8):
            return ::pir::UInt8Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt16):
            return ::pir::Int16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt16):
            return ::pir::UInt16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt64):
            return ::pir::Int64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt64):
            return ::pir::UInt64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kBool):
            return ::pir::BoolType::get(ctx);
        default:
            throw std::invalid_argument("SpineGraphImporter: unsupported data type " +
                                        ::spacemit::core::DTypeName(dtype));
    }
}

DLDataType PirTypeToDType(::pir::Type dtype) {
    if (dtype.isa<::pir::Float32Type>()) {
        return ::spacemit::core::dtype::kFloat32;
    }
    if (dtype.isa<::pir::Float64Type>()) {
        return ::spacemit::core::dtype::kFloat64;
    }
    if (dtype.isa<::pir::Float16Type>()) {
        return ::spacemit::core::dtype::kFloat16;
    }
    if (dtype.isa<::pir::Int32Type>()) {
        return ::spacemit::core::dtype::kInt32;
    }
    if (dtype.isa<::pir::UInt32Type>()) {
        return ::spacemit::core::dtype::kUInt32;
    }
    if (dtype.isa<::pir::Int8Type>()) {
        return ::spacemit::core::dtype::kInt8;
    }
    if (dtype.isa<::pir::UInt8Type>()) {
        return ::spacemit::core::dtype::kUInt8;
    }
    if (dtype.isa<::pir::Int16Type>()) {
        return ::spacemit::core::dtype::kInt16;
    }
    if (dtype.isa<::pir::UInt16Type>()) {
        return ::spacemit::core::dtype::kUInt16;
    }
    if (dtype.isa<::pir::Int64Type>()) {
        return ::spacemit::core::dtype::kInt64;
    }
    if (dtype.isa<::pir::UInt64Type>()) {
        return ::spacemit::core::dtype::kUInt64;
    }
    if (dtype.isa<::pir::BoolType>()) {
        return ::spacemit::core::dtype::kBool;
    }
    throw std::invalid_argument("Unsupported PIR element type for DLDataType");
}

namespace {

// ONNX op type → canonical Paddle dialect op name.
const std::unordered_map<std::string, std::string> & OpTypeMap() {
    static const std::unordered_map<std::string, std::string> kMap = {
        // Binary
        { "Add",                                "pd_op.add"                     },
        { "Sub",                                "pd_op.subtract"                },
        { "Mul",                                "pd_op.multiply"                },
        { "Div",                                "pd_op.divide"                  },
        { "Mod",                                "pd_op.mod"                     },
        { "Pow",                                "pd_op.pow"                     },
        { "Sum",                                "pd_op.sum_n"                   },
        { "Mean",                               "pd_op.mean_n"                  },
        { "Max",                                "pd_op.max_n"                   },
        { "Min",                                "pd_op.min_n"                   },
        { "PRelu",                              "pd_op.prelu"                   },
        { "SwiGLU",                             "pd_op.swiglu"                  },
        { "GeGLU",                              "pd_op.geglu"                   },
        // Unary
        { "Relu",                               "pd_op.relu"                    },
        { "Sigmoid",                            "pd_op.sigmoid"                 },
        { "Tanh",                               "pd_op.tanh"                    },
        { "Exp",                                "pd_op.exp"                     },
        { "Expm1",                              "pd_op.expm1"                   },
        { "Log",                                "pd_op.log"                     },
        { "Log1p",                              "pd_op.log1p"                   },
        { "RSqrt", "pd_op.rsqrt" },
        { "Sqrt",                               "pd_op.sqrt"                    },
        { "Abs",                                "pd_op.abs"                     },
        { "Neg",                                "pd_op.neg"                     },
        { "Reciprocal",                         "pd_op.reciprocal"              },
        { "Sin",                                "pd_op.sin"                     },
        { "Cos",                                "pd_op.cos"                     },
        { "Tan",                                "pd_op.tan"                     },
        { "Sinh",                               "pd_op.sinh"                    },
        { "Cosh",                               "pd_op.cosh"                    },
        { "Erf",                                "pd_op.erf"                     },
        { "Floor",                              "pd_op.floor"                   },
        { "Ceil",                               "pd_op.ceil"                    },
        { "Round",                              "pd_op.round"                   },
        { "Sign",                               "pd_op.sign"                    },
        { "Mish",                               "pd_op.mish"                    },
        { "Shrink",                             "pd_op.shrink"                  },
        { "ThresholdedRelu",                    "pd_op.thresholded_relu"        },
        { "Clip",                               "pd_op.clip"                    },
        { "Gelu",                               "pd_op.gelu"                    },
        { "LeakyRelu",                          "pd_op.leaky_relu"              },
        { "Swish",                              "pd_op.swish"                   },
        { "HardSigmoid",                        "pd_op.hard_sigmoid"            },
        { "HardSwish",                          "pd_op.hard_swish"              },
        { "Elu",                                "pd_op.elu"                     },
        { "Celu",                               "pd_op.celu"                    },
        { "Selu",                               "pd_op.selu"                    },
        { "Softplus",                           "pd_op.softplus"                },
        { "Softsign",                           "pd_op.softsign"                },
        { "Softmax",                            "pd_op.softmax"                 },
        { "LogSoftmax",                         "pd_op.log_softmax"             },
        { "IsNaN",                              "pd_op.is_nan"                  },
        // Reduce
        { "ReduceMean",                         "pd_op.mean"                    },
        { "ReduceL2",                           "pd_op.reduce_l2"               },
        { "ReduceSum",                          "pd_op.sum"                     },
        { "ReduceMax",                          "pd_op.max"                     },
        { "ArgMax",                             "pd_op.argmax"                  },
        { "ArgMin",                             "pd_op.argmin"                  },
        // Compare
        { "Equal",                              "pd_op.equal"                   },
        { "Greater",                            "pd_op.greater_than"            },
        { "GreaterOrEqual",                     "pd_op.greater_equal"           },
        { "Less",                               "pd_op.less_than"               },
        { "LessOrEqual",                        "pd_op.less_equal"              },
        { "Where",                              "pd_op.where"                   },
        // Logical & Bitwise
        { "Not",                                "pd_op.logical_not"             },
        { "And",                                "pd_op.logical_and"             },
        { "Or",                                 "pd_op.logical_or"              },
        { "Xor",                                "pd_op.logical_xor"             },
        { "BitwiseNot",                         "pd_op.bitwise_not"             },
        { "BitwiseAnd",                         "pd_op.bitwise_and"             },
        { "BitwiseOr",                          "pd_op.bitwise_or"              },
        { "BitwiseXor",                         "pd_op.bitwise_xor"             },
        { "BitShift",                           "pd_op.bitwise_left_shift"      },
        // Normalization
        { "LayerNormalization",                 "pd_op.layer_norm"              },
        { "RMSNormalization",                   "pd_op.rms_norm"                },
        { "SimplifiedLayerNormalization", "pd_op.simplified_layer_norm" },
        { "SkipSimplifiedLayerNormalization", "pd_op.skip_simplified_layer_norm" },
        { "BatchNormalization",                 "pd_op.batch_norm"              },
        { "GroupNormalization",                 "pd_op.group_norm"              },
        { "InstanceNormalization",              "pd_op.instance_norm"           },
        // MatMul / Gemm / Conv
        { "MatMul",                             "pd_op.matmul"                  },
        { "Einsum",                             "pd_op.einsum"                  },
        { "MatMulInteger",                      "pd_op.matmul_integer"          },
        { "LSTM",                             "pd_op.lstm_recurrence"         },
        { "DynamicQuantizeLSTM",              "pd_op.lstm_recurrence"         },
        { "DynamicQuantizeMatMul",              "pd_op.matmul"                  },
        { "Gemm",                               "pd_op.matmul"                  },
        { "BatchGemm",                          "pd_op.matmul"                  },
        { "Conv",                               "pd_op.conv2d"                  },
        { "ConvTranspose",                      "pd_op.conv2d_transpose"        },
        // Pooling
        { "MaxPool",                            "pd_op.pool2d_max"                  },
        { "AveragePool",                        "pd_op.pool2d_avg"                  },
        { "GlobalMaxPool",                      "pd_op.poolnd_global_max"                  },
        { "GlobalAveragePool",                  "pd_op.poolnd_global_avg"                  },
        // Tensor
        { "Shape",                              "pd_op.shape64"                 },
        { "Cast",                               "pd_op.cast"                    },
        { "Concat",                             "pd_op.concat"                  },
        { "Split",                              "pd_op.split"                   },
        { "Transpose",                          "pd_op.transpose"               },
        { "Reshape",                            "pd_op.reshape"                 },
        { "Flatten",                            "pd_op.flatten"                 },
        { "Unsqueeze",                          "pd_op.unsqueeze"               },
        { "Squeeze",                            "pd_op.squeeze"                 },
        { "Identity",                           "pd_op.assign"                  },
        { "Gather",                             "pd_op.gather"                  },
        { "GatherElements",                     "pd_op.gather_elements"         },
        { "ConstantOfShape",                    "pd_op.assign_value"            },
        { "GatherND",                           "pd_op.gather_nd"               },
        { "ScatterND",                          "pd_op.scatter_nd"              },
        { "Slice",                              "pd_op.slice"                   },
        { "Pad",                                "pd_op.pad"                     },
        { "Tile",                               "pd_op.tile"                    },
        { "Expand",                             "pd_op.tile"                    },
        { "GridSample",                         "pd_op.grid_sample"             },
        { "DeformConv",                         "pd_op.deform_conv2d"           },
        { "DepthToSpace", "pd_op.depth_to_space" },
        { "Resize",                             "pd_op.resize2d"                  },
        // Quantize / Dequantize
        { "QuantizeLinear",                     "pd_op.quantize_linear"         },
        { "DequantizeLinear",                   "pd_op.dequantize_linear"       },
        { "DynamicQuantizeLinear",              "pd_op.dynamic_quantize_linear" },
        // Custom
        { "RotaryEmbedding",                    "pd_op.rotary_embedding"        },
        { "Attention",                          "pd_op.attention"               },
        { "spacemit_functions.WindowPartition", "pd_op.window_partition"        },
        { "spacemit_functions.WindowReverse",   "pd_op.window_reverse"          },
        { "spacemit_functions.YoloDecode",      "pd_op.yolo_decode"             },
    };
    return kMap;
}

::pir::DenseTensorType ConvertTensorType(const SpineTensor & tensor, ::pir::IrContext * ctx) {
    const auto elem_type = DTypeToPirType(tensor.Type(), ctx);
    if (!tensor.HasKnownRank()) {
        return ::pir::DenseTensorType::get(ctx, elem_type, ::common::DDim());
    }
    auto raw_dims = tensor.Dim();
    for (auto & d : raw_dims) {
        if (d < 0) d = ::pir::ShapedTypeInterface::kDynamic;
    }
    return ::pir::DenseTensorType::get(ctx, elem_type, ::common::make_ddim(raw_dims));
}

::pir::AttributeMap ConvertAttributes(const ::spacemit::framework::SpineNode & node, ::pir::IrContext * ctx) {
    ::pir::AttributeMap    attrs;
    const ::spacemit::framework::NodeAttributes & onnx_attrs = node.Attributes();

    for (const auto & [name, proto] : onnx_attrs) {
        switch (proto.type()) {
            case ONNX_NAMESPACE::AttributeProto::INT:
                attrs[name] = ::pir::Int64Attribute::get(ctx, proto.i());
                break;
            case ONNX_NAMESPACE::AttributeProto::FLOAT:
                attrs[name] = ::pir::FloatAttribute::get(ctx, static_cast<float>(proto.f()));
                break;
            case ONNX_NAMESPACE::AttributeProto::STRING:
                attrs[name] = ::pir::StrAttribute::get(ctx, proto.s());
                break;
            case ONNX_NAMESPACE::AttributeProto::INTS:
                {
                    std::vector<::pir::Attribute> int_attrs;
                    int_attrs.reserve(proto.ints_size());
                    for (int64_t v : proto.ints()) {
                        int_attrs.push_back(::pir::Int64Attribute::get(ctx, v));
                    }
                    attrs[name] = ::pir::ArrayAttribute::get(ctx, int_attrs);
                    break;
                }
            case ONNX_NAMESPACE::AttributeProto::FLOATS:
                {
                    std::vector<::pir::Attribute> float_attrs;
                    float_attrs.reserve(proto.floats_size());
                    for (float v : proto.floats()) {
                        float_attrs.push_back(::pir::FloatAttribute::get(ctx, v));
                    }
                    attrs[name] = ::pir::ArrayAttribute::get(ctx, float_attrs);
                    break;
                }
            default:
                // Unsupported attribute kind: leave it out rather than fail the
                // whole graph (matches the frontend's best-effort contract).
                break;
        }
    }
    return attrs;
}

// Import semantic attributes together with the concrete pd_op type.
void ImportPadValue(const ONNX_NAMESPACE::TensorProto & value, DLDataType type,
                    ::pir::IrContext * ctx, ::pir::AttributeMap & attrs) {
    using namespace ::spacemit::core;
    const auto read = [&](auto scalar) {
        std::memcpy(&scalar, value.raw_data().data(), sizeof(scalar));
        return scalar;
    };
    if (type == dtype::kFloat32 || type == dtype::kFloat16) {
        // Preserve the fill bytes, including signed zero, through attribute uniquing.
        const int64_t bits = type == dtype::kFloat32 ? read(uint32_t{}) : read(uint16_t{});
        attrs["pad_value_bits"] = ::pir::Int64Attribute::get(ctx, bits);
        return;
    }
    int64_t integer;
    if (type == dtype::kInt64) integer = read(int64_t{});
    else if (type == dtype::kInt32) integer = read(int32_t{});
    else if (type == dtype::kInt8) integer = read(int8_t{});
    else integer = read(uint8_t{});
    attrs["pad_value"] = ::pir::Int64Attribute::get(ctx, integer);
}

::pir::AttributeMap ConvertNodeAttributes(const ::spacemit::framework::SpineNode & node, const ::spacemit::framework::SpineGraph & graph, ::pir::IrContext * ctx) {
    ::pir::AttributeMap attrs   = ConvertAttributes(node, ctx);
    const std::string & op_type = node.OpType();
    if (onnxruntime::spacemit::IsExtendedNormalization(op_type)) {
        SPINE_EXPECT(onnxruntime::spacemit::SupportsExtendedNormalization(node), "Unsupported normalization schema");
        if (op_type == "SimplifiedLayerNormalization" || op_type == "SkipSimplifiedLayerNormalization") {
            int64_t mask = 0;
            for (size_t i = 0; i < node.OutputCount(); ++i) {
                if (node.OutputPtr(i) && !node.Output(i).Name().empty()) mask |= int64_t(1) << i;
            }
            attrs["output_mask"] = ::pir::Int64Attribute::get(ctx, mask);
        }
        if (!attrs.count("epsilon")) attrs["epsilon"] = ::pir::FloatAttribute::get(ctx,
            op_type == "SkipSimplifiedLayerNormalization" ? 1e-12f : 1e-5f);
        attrs["stash_type"] = ::pir::Int64Attribute::get(ctx, 1);
        if (op_type == "GroupNormalization" || op_type == "InstanceNormalization") {
            attrs["channel_axis"] = ::pir::Int64Attribute::get(ctx, onnxruntime::spacemit::NormalizationChannelAxis(node));
            attrs.erase("data_format");
        }
        if (op_type == "GroupNormalization") {
            attrs["groups"] = attrs.at("num_groups");
            attrs.erase("num_groups");
            const bool legacy_affine = node.SinceVersion() > 0 && node.SinceVersion() < 21;
            attrs["group_affine"] = ::pir::Int64Attribute::get(ctx, legacy_affine ? 1 : 0);
            attrs["round_normalized"] = ::pir::Int64Attribute::get(ctx, legacy_affine ? 0 : 1);
        }
    }
    if (op_type == "BatchNormalization") {
        SPINE_EXPECT(onnxruntime::spacemit::SupportsBatchNormalization(node),
                     "Unsupported BatchNormalization schema");
        if (!attrs.count("epsilon")) attrs["epsilon"] = ::pir::FloatAttribute::get(ctx, 1e-5f);
        attrs["channel_axis"] = ::pir::Int64Attribute::get(ctx, onnxruntime::spacemit::BatchNormChannelAxis(node));
        attrs.erase("training_mode");
        attrs.erase("spatial");
        attrs.erase("data_format");
    }
    if (op_type == "Squeeze" || op_type == "Unsqueeze") {
        const auto axes = attrs.find("axes");
        if (axes != attrs.end()) {
            attrs["axis"] = axes->second;
            attrs.erase(axes);
        }
    }
    if (op_type == "PRelu") {
        if (node.InputCount() < 2 || !node.InputPtr(0) || !node.InputPtr(1))
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu requires input and slope");
        const auto input = node.Input(0).Dim();
        const auto slope = node.Input(1).Dim();
        // The imported pd_op.prelu always broadcasts slope into X. Source
        // diagnostic provenance must not change that operation's semantics.
        // Runtime dimensions are checked again after shape binding.
        if (slope.size() > input.size())
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu slope rank exceeds input rank");
        for (size_t i = 0; i < slope.size(); ++i) {
            const auto x = input[input.size() - slope.size() + i];
            const auto a = slope[i];
            if (x >= 0 && a >= 0 && a != 1 && a != x)
                SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu slope must broadcast into input without expansion");
        }
    }
    if (op_type == "ArgMax" || op_type == "ArgMin") {
        onnxruntime::spacemit::ArgReductionConfig config;
        if (!onnxruntime::spacemit::ResolveArgReduction(node, &config))
            SPINE_THROW_INVALID_ARGUMENT("Unsupported Arg reduction schema");
        attrs["axis"] = ::pir::Int64Attribute::get(ctx, config.axis);
        attrs["keepdims"] = ::pir::BoolAttribute::get(ctx, config.keepdims);
        attrs["select_last_index"] = ::pir::BoolAttribute::get(ctx, config.select_last_index);
        attrs["flatten"] = ::pir::BoolAttribute::get(ctx, false);
        attrs["dtype"] = paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT64);
    }
    if (op_type == "DynamicQuantizeLinear") {
        if (!onnxruntime::spacemit::ResolveDynamicQuantizeLinear(node))
            SPINE_THROW_INVALID_ARGUMENT("Unsupported DynamicQuantizeLinear schema");
        attrs["dtype"] = paddle::dialect::DataTypeAttribute::get(
            ctx, node.Output(0).Type() == ::spacemit::core::dtype::kInt8 ? phi::DataType::INT8 : phi::DataType::UINT8);
    }
    // ONNX HardSigmoid spells the parameters alpha/beta, while pd_op uses
    // slope/offset. Materialize the ONNX defaults as well: generic PIR ops do
    // not inherit the source dialect's optional-attribute defaults.
    if (op_type == "HardSigmoid") {
        const auto read_float = [&attrs](const char * name, float fallback) {
            const auto it = attrs.find(name);
            if (it == attrs.end()) {
                return fallback;
            }
            const auto value = it->second.dyn_cast<::pir::FloatAttribute>();
            if (!value) {
                throw std::invalid_argument(std::string("SpineGraphImporter: HardSigmoid attribute '") + name +
                                            "' must be float");
            }
            return value.data();
        };
        attrs["slope"]  = ::pir::FloatAttribute::get(ctx, read_float("alpha", 0.2f));
        attrs["offset"] = ::pir::FloatAttribute::get(ctx, read_float("beta", 0.5f));
        attrs.erase("alpha");
        attrs.erase("beta");
    }
    // Preserve ONNX defaults while publishing only the pd_op attribute names.
    const auto rename_float = [&](const char * source, const char * target, float fallback) {
        const auto it = attrs.find(source);
        float value = fallback;
        if (it != attrs.end()) {
            const auto attr = it->second.dyn_cast<::pir::FloatAttribute>();
            SPINE_EXPECT(attr, "SpineGraphImporter: {} attribute {} must be float", op_type, source);
            value = attr.data();
            attrs.erase(it);
        }
        attrs[target] = ::pir::FloatAttribute::get(ctx, value);
    };
    if (op_type == "LeakyRelu") rename_float("alpha", "negative_slope", 0.01f);
    if (op_type == "Swish") rename_float("alpha", "beta", 1.f);
    if (op_type == "Selu") rename_float("gamma", "scale", 1.0507f);
    // pd_op.hard_swish has fixed 1/6, 0.5 semantics and no attributes. Legacy
    // graph fusion may copy the source HardSigmoid's ONNX attrs onto the fused
    // node; do not leak those foreign attrs into the Paddle op.
    if (op_type == "HardSwish") {
        attrs.erase("alpha");
        attrs.erase("beta");
    }
    if (op_type == "Cast") {
        if (node.OutputCount() != 1U || node.OutputPtr(0) == nullptr) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Cast '{}' must have one typed output", node.Name());
        }
        const auto output = node.Output(0).Type();
        if (const auto to = node.Attributes().find("to"); to != node.Attributes().end() &&
            (to->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
             to->second.i() != SpineTensor::ConvertToOnnxDataType(output))) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Cast '{}' target disagrees with output '{}'",
                                         node.Name(), node.Output(0).Name());
        }
        const ::pir::Type output_dtype = DTypeToPirType(output, ctx);
        attrs["dtype"] =
            paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(output_dtype));
        attrs.erase("to");
    }
    if (op_type == "MaxPool" || op_type == "AveragePool" || op_type == "GlobalMaxPool" ||
        op_type == "GlobalAveragePool") {
        const bool global = op_type == "GlobalMaxPool" || op_type == "GlobalAveragePool";
        const size_t rank = node.Input(0).Dim().size();
        SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: Pool requires rank 3/4/5");
        const size_t spatial = rank - 2;
        SPINE_EXPECT(node.OutputCount() == 1, "SpineGraphImporter: Pool indices outputs are unsupported");
        if (!global) {
            for (const auto * key : {"storage_order", "adaptive"}) {
                const auto found = attrs.find(key);
                if (found != attrs.end()) {
                    const auto value = found->second.dyn_cast<::pir::Int64Attribute>();
                    SPINE_EXPECT(value && value.data() == 0, "SpineGraphImporter: unsupported Pool {}", key);
                }
            }
            const auto array = [&](const char * source, const char * target, size_t count, int64_t fallback) {
                const auto found = attrs.find(source);
                const auto value = found == attrs.end() ?
                    ::pir::ArrayAttribute::get(ctx, std::vector<::pir::Attribute>(count, ::pir::Int64Attribute::get(ctx, fallback))) :
                    found->second.dyn_cast<::pir::ArrayAttribute>();
                SPINE_EXPECT(value && value.size() == count, "SpineGraphImporter: invalid Pool {}", source);
                for (const auto item : value.AsVector()) {
                    const auto integer = item.dyn_cast<::pir::Int64Attribute>();
                    SPINE_EXPECT(integer && (std::string(source) == "pads" ? integer.data() >= 0 : integer.data() > 0),
                                 "SpineGraphImporter: invalid Pool {} element", source);
                }
                attrs[target] = value;
                if (std::string(source) != target) attrs.erase(source);
            };
            SPINE_EXPECT(attrs.count("kernel_shape"), "SpineGraphImporter: local Pool requires kernel_shape");
            array("kernel_shape", "kernel_size", spatial, 1);
            array("strides", "strides", spatial, 1);
            array("pads", "paddings", spatial * 2, 0);
            array("dilations", "dilations", spatial, 1);
            const auto integer = [&](const char * name, int64_t fallback) {
                const auto it = attrs.find(name);
                const auto value = it == attrs.end() ? ::pir::Int64Attribute::get(ctx, fallback) :
                                                        it->second.dyn_cast<::pir::Int64Attribute>();
                SPINE_EXPECT(value && (value.data() == 0 || value.data() == 1),
                             "SpineGraphImporter: Pool {} must be zero or one", name);
                attrs[name] = value;
            };
            integer("ceil_mode", 0);
            if (op_type == "AveragePool") integer("count_include_pad", 0);
            attrs["padding_algorithm"] = attrs.count("auto_pad") ? attrs.at("auto_pad") :
                                                ::pir::StrAttribute::get(ctx, "NOTSET");
            const auto mode = attrs.at("padding_algorithm").dyn_cast<::pir::StrAttribute>();
            SPINE_EXPECT(mode && (mode.AsString() == "NOTSET" || mode.AsString() == "EXPLICIT" ||
                                  mode.AsString() == "VALID" || mode.AsString() == "SAME_UPPER" ||
                                  mode.AsString() == "SAME_LOWER"), "SpineGraphImporter: unsupported Pool auto_pad");
            attrs.erase("auto_pad");
        }
        // Avg/max and local/global semantics are carried by the operation type.
        attrs.erase("pool_type");
        attrs.erase("global_pooling");
    }
    if (op_type == "Conv") {
        const size_t rank = node.Input(0).Dim().size();
        if (rank < 3 || rank > 5 || node.Input(1).Dim().size() != rank)
            throw std::invalid_argument("SpineGraphImporter: Conv requires matching rank 3, 4, or 5 tensors");
        const size_t spatial = rank - 2;
        const char * weight_formats[] = {"OIW", "OIHW", "OIDHW"};
        attrs["weight_format"] = ::pir::StrAttribute::get(ctx, weight_formats[spatial - 1]);
        const auto array = [&](const char * name, size_t count, int64_t fallback) {
            if (attrs.count(name)) return;
            attrs[name] = ::pir::ArrayAttribute::get(ctx, std::vector<::pir::Attribute>(count, ::pir::Int64Attribute::get(ctx, fallback)));
        };
        array("strides", spatial, 1);
        array("dilations", spatial, 1);
        array("pads", spatial * 2, 0);
        const auto ints = [&](const char * name) {
            std::vector<int64_t> values;
            auto array = attrs.at(name).dyn_cast<::pir::ArrayAttribute>();
            if (!array) throw std::invalid_argument("SpineGraphImporter: Conv geometry must be integer arrays");
            for (auto value : array.AsVector()) {
                auto integer = value.dyn_cast<::pir::Int64Attribute>();
                if (!integer) throw std::invalid_argument("SpineGraphImporter: Conv geometry must be integer arrays");
                values.push_back(integer.data());
            }
            return values;
        };
        if (attrs.count("kernel_shape")) {
            const auto kernel = ints("kernel_shape");
            const auto weight = node.Input(1).Dim();
            if (kernel.size() != spatial)
                throw std::invalid_argument("SpineGraphImporter: Conv kernel_shape rank conflicts with weight");
            for (size_t axis = 0; axis < spatial; ++axis) {
                if (kernel[axis] <= 0 || (weight[axis + 2] >= 0 && kernel[axis] != weight[axis + 2]))
                    throw std::invalid_argument("SpineGraphImporter: Conv kernel_shape conflicts with weight");
            }
        }
        auto strides = ints("strides"), dilations = ints("dilations"), pads = ints("pads");
        if (strides.size() != spatial || dilations.size() != spatial || pads.size() != spatial * 2)
            throw std::invalid_argument("SpineGraphImporter: Conv geometry rank mismatch");
        attrs["padding_algorithm"] = attrs.count("auto_pad") ? attrs.at("auto_pad") : ::pir::StrAttribute::get(ctx, "NOTSET");
        const auto algorithm_attr = attrs.at("padding_algorithm").dyn_cast<::pir::StrAttribute>();
        if (!algorithm_attr) throw std::invalid_argument("SpineGraphImporter: Conv auto_pad must be a string");
        const auto algorithm = algorithm_attr.AsString();
        if (algorithm != "NOTSET" && algorithm != "EXPLICIT" && algorithm != "VALID" &&
            algorithm != "SAME_UPPER" && algorithm != "SAME_LOWER")
            throw std::invalid_argument("SpineGraphImporter: unsupported Conv auto_pad");
        for (size_t axis = 0; axis < spatial; ++axis) {
            if (strides[axis] <= 0 || dilations[axis] <= 0)
                throw std::invalid_argument("SpineGraphImporter: Conv stride/dilation must be positive");
        }
        // Auto padding is materialized after shared shape inference has updated
        // SSA operand types. Source graph intermediate metadata may be stale
        // when a new runtime input shape is specialized.
        // Keep ONNX aliases for the existing 2D TileCompiler consumers.
        attrs["paddings"] = attrs.at("pads");
        attrs["groups"] = attrs.count("group") ? attrs.at("group") : ::pir::Int64Attribute::get(ctx, 1);
        attrs["group"] = attrs.at("groups");
    }
    if (op_type == "ConvTranspose") {
        ::common::ConvTransposeGeometry geometry;
        if (!::onnxruntime::spacemit::ResolveConvTranspose(node, &geometry, &graph, /*allow_half_weight_scale=*/true,
                                                           /*allow_dynamic=*/true)) {
            throw std::invalid_argument("SpineGraphImporter: unsupported ConvTranspose geometry or operand schema");
        }
        const auto array = [&](const char * name, const auto & values) {
            std::vector<::pir::Attribute> elements;
            for (auto value : values) elements.push_back(::pir::Int64Attribute::get(ctx, value));
            attrs[name] = ::pir::ArrayAttribute::get(ctx, elements);
        };
        attrs["data_format"] = ::pir::StrAttribute::get(ctx, geometry.kernel.size() == 1 ? "NWC" : geometry.kernel.size() == 3 ? "NDHWC" : "NHWC");
        attrs["weight_format"] = ::pir::StrAttribute::get(ctx, geometry.kernel.size() == 1 ? "IOW" : geometry.kernel.size() == 3 ? "IODHW" : "IOHW");
        attrs["groups"] = ::pir::Int64Attribute::get(ctx, geometry.groups);
        const auto pad = attrs.find("auto_pad");
        attrs["padding_algorithm"] = pad == attrs.end() ? ::pir::StrAttribute::get(ctx, "NOTSET") : pad->second;
        array("kernel_shape", geometry.kernel);
        array("strides", geometry.strides);
        array("dilations", geometry.dilations);
        array("paddings", geometry.pads);
        array("output_padding", geometry.output_padding);
        if (const auto it = attrs.find("output_shape"); it != attrs.end()) {
            attrs["output_size"] = it->second;
            attrs.erase("output_shape");
        }
        attrs.erase("pads");
        attrs.erase("group");
        attrs.erase("auto_pad");
    }
    // ORT's transformed domain takes priority. Standard-domain nodes may
    // specify a layout explicitly. Both execution paths default to channels-last.
    if (op_type == "Conv" || op_type.find("Pool") != std::string::npos) {
        const size_t rank = node.Input(0).Dim().size();
        const char * last_formats[] = {"NWC", "NHWC", "NDHWC"};
        if (node.OpDomain() == ::spacemit::framework::kMSInternalNHWCDomain || !attrs.count("data_format")) {
            attrs["data_format"] = ::pir::StrAttribute::get(ctx, last_formats[rank - 3]);
        }
    }
    // Matrix flags keep the same transA/transB names across SpineGraph and PIR.
    // Only their representation changes from integer attributes to booleans.
    if (op_type == "MatMul" || op_type == "DynamicQuantizeMatMul" || op_type == "Gemm" || op_type == "BatchGemm") {
        if (op_type == "Gemm" && node.Input(1).Dim().size() != 2) {
            throw std::invalid_argument("Gemm requires a rank-two B operand");
        }
        for (const char * name : { "transA", "transB" }) {
            const auto it = attrs.find(name);
            bool flag = false;
            if (it != attrs.end()) {
                const auto value = it->second.dyn_cast<::pir::Int64Attribute>();
                if (!value) {
                    throw std::invalid_argument(std::string("SpineGraphImporter: matrix flag '") + name +
                                                "' must be an integer");
                }
                flag = value.data() != 0;
            }
            attrs[name] = ::pir::BoolAttribute::get(ctx, flag);
        }
    }
    if (op_type == "Pad") {
        onnxruntime::spacemit::PadConfig config;
        SPINE_EXPECT(onnxruntime::spacemit::ResolvePad(node, graph, &config),
                     "SpineGraphImporter: Pad requires supported immutable parameters");
        std::vector<::pir::Attribute> paddings;
        for (auto value : config.paddings) paddings.push_back(::pir::Int32Attribute::get(ctx, value));
        attrs["paddings"] = ::pir::ArrayAttribute::get(ctx, paddings);
        attrs["mode"] = ::pir::StrAttribute::get(ctx, config.mode);
        if (config.value) ImportPadValue(*config.value, node.Input(0).Type(), ctx, attrs);
    }
    if (op_type == "Tile" || op_type == "Expand") {
        std::vector<int64_t> repeats;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveTile(node, graph, &repeats),
                     "SpineGraphImporter: {} requires supported immutable parameters", op_type);
        std::vector<::pir::Attribute> values;
        for (auto repeat : repeats) values.push_back(::pir::Int64Attribute::get(ctx, repeat));
        attrs["repeat_times"] = ::pir::ArrayAttribute::get(ctx, values);
    }
    return attrs;
}

void CheckConstantIndices(const ::pir::TensorDataContext & data, ::pir::Value indices,
                          int64_t extent, const std::string & op) {
    if (!data.IsInitializer(indices)) return;
    std::vector<int64_t> values;
    if (!data.ReadInt64(indices, &values))
        throw std::invalid_argument(op + " requires the complete constant index payload");
    if (extent > 0 && std::any_of(values.begin(), values.end(),
                                   [extent](int64_t index) { return index < -extent || index >= extent; }))
        throw std::invalid_argument(op + " constant index is out of bounds");
}

::pir::Operation * ImportGather(const ::spacemit::framework::SpineNode & node, ::pir::Block * block,
                                ::pir::IrContext * ctx, ::pir::Value data,
                                ::pir::Value indices, SpineGraphImportResult * imported,
                                int64_t axis) {
    const auto index_shape = node.Input(1).Dim();
    CheckConstantIndices(imported->tensor_data, indices, node.Input(0).Dim().at(axis), "Gather");
    ::pir::AttributeMap attrs{{"axis", ::pir::Int64Attribute::get(ctx, axis)},
                              {"index_is_scalar", ::pir::BoolAttribute::get(ctx, index_shape.empty())}};
    const auto output_type = ConvertTensorType(node.Output(0), ctx);
    auto * result = ::pir::Operation::Create({data, indices}, attrs, {output_type},
                                             ctx->GetRegisteredOpInfo("pd_op.gather"));
    block->push_back(result);
    return result;
}

::pir::Operation * ImportGatherElements(const ::spacemit::framework::SpineNode & node,
                                        ::pir::Block *                           block,
                                        ::pir::IrContext *                       ctx,
                                        ::pir::Value                             data,
                                        ::pir::Value                             indices,
                                        SpineGraphImportResult *                 imported,
                                        int64_t                                  axis) {
    CheckConstantIndices(imported->tensor_data, indices, node.Input(0).Dim().at(axis), "GatherElements");
    ::pir::AttributeMap attrs{ { "axis", ::pir::Int64Attribute::get(ctx, axis) } };
    const auto output_type = ConvertTensorType(node.Output(0), ctx);
    auto * result = ::pir::Operation::Create({ data, indices }, attrs, { output_type },
                                             ctx->GetRegisteredOpInfo("pd_op.gather_elements"));
    block->push_back(result);
    return result;
}

::pir::Operation * ConvertNode(::spacemit::framework::SpineNode &                   node,
                               const ::spacemit::framework::SpineGraph &            graph,
                               ::pir::Block *                                        block,
                               ::pir::IrContext *                                    ctx,
                               const std::unordered_map<std::string, ::pir::Value> & value_map,
                               SpineGraphImportResult *                             imported) {
    const std::string source_op = onnxruntime::spacemit::IsYoloDecodeSource(node)
                                      ? node.OpDomain() + "." + node.OpType() : node.OpType();
    const auto * mapped = SpineGraphImporter::LookupPdOp(source_op);
    if (!mapped) throw std::invalid_argument("SpineGraphImporter: unsupported op type '" + source_op + "'");
    std::string pd_op_name = *mapped;
    if (node.OpType() == "BitShift") {
        std::string direction;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveBitShift(node, &direction),
                     "SpineGraphImporter: unsupported BitShift schema or geometry at {}", node.Name());
        pd_op_name = direction == "LEFT" ? "pd_op.bitwise_left_shift" : "pd_op.bitwise_right_shift";
    }
    if (node.OpType() == "AveragePool" || node.OpType() == "MaxPool") {
        const auto rank = node.Input(0).Dim().size();
        SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: local Pool requires rank 3/4/5");
        pd_op_name = "pd_op.pool" + std::to_string(rank - 2) + (node.OpType() == "AveragePool" ? "d_avg" : "d_max");
    }
    if (node.OpType() == "Resize") {
        const auto rank = node.Input(0).Dim().size();
        SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: Resize requires rank 3/4/5");
        pd_op_name = "pd_op.resize" + std::to_string(rank - 2) + "d";
    }
    if (node.OpType() == "ConvTranspose") {
        pd_op_name = "pd_op.conv" + std::to_string(node.Input(0).Dim().size() - 2) + "d_transpose";
    }
    if (node.OpType() == "Conv") {
        const auto rank = node.Input(0).Dim().size();
        if (rank < 3 || rank > 5) throw std::invalid_argument("SpineGraphImporter: unsupported Conv rank");
        pd_op_name = "pd_op.conv" + std::to_string(rank - 2) + "d";
    }
    ::pir::OpInfo     op_info    = ctx->GetRegisteredOpInfo(pd_op_name);
    if (!op_info) {
        throw std::invalid_argument("SpineGraphImporter: pd_op '" + pd_op_name + "' is not registered");
    }

    if (node.OpType() == "ConstantOfShape") {
        onnxruntime::spacemit::ConstantOfShapeConfig config;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveConstantOfShape(node, graph, &config),
                     "SpineGraphImporter: ConstantOfShape requires constant INT64 shape and valid value at {}",
                     node.Name());
        const ::pir::Type elem_type = DTypeToPirType(config.dtype, ctx);
        const auto        phi_dtype = paddle::dialect::TransToPhiDataType(elem_type);
        std::vector<::pir::Attribute> shape_attrs;
        shape_attrs.reserve(config.shape.size());
        for (const int64_t dim : config.shape) {
            shape_attrs.push_back(::pir::Int64Attribute::get(ctx, dim));
        }
        ::pir::AttributeMap literal_attrs{
            { "shape", ::pir::ArrayAttribute::get(ctx, std::move(shape_attrs)) },
            { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi_dtype) },
            { "values",
              ::pir::ArrayAttribute::get(ctx, { paddle::dialect::MakeAssignValueScalarAttribute(ctx, config.value) }) },
            { "place", paddle::dialect::PlaceAttribute::get(ctx, ::phi::CPUPlace()) },
        };
        const auto result_type = ::pir::DenseTensorType::get(ctx, elem_type, ::common::make_ddim(config.shape));
        auto *     op          = ::pir::Operation::Create({}, std::move(literal_attrs), { result_type }, op_info);
        block->push_back(op);
        return op;
    }

    // Compute attributes first: a Reshape / Squeeze / Unsqueeze whose shape /
    // axes initializer was folded into an attribute (FoldShapeOpConstantAttrs)
    // must not ALSO emit that initializer as a tensor operand — pd_op.reshape
    // carries shape as an IntArray attribute OR a tensor operand, never both.
    ::pir::AttributeMap attrs = ConvertNodeAttributes(node, graph, ctx);
    const bool          shape_is_attr =
        (pd_op_name == "pd_op.reshape" && attrs.find("shape") != attrs.end()) ||
        ((pd_op_name == "pd_op.squeeze" || pd_op_name == "pd_op.unsqueeze") && attrs.find("axis") != attrs.end());
    const auto operand_count = pd_op_name == "pd_op.pad" || pd_op_name == "pd_op.tile" ? 1 : node.InputCount();

    std::vector<::pir::Value> operands;
    operands.reserve(operand_count);
    for (size_t i = 0; i < operand_count; ++i) {
        if (shape_is_attr && i == 1) {
            // shape/axes already carried as an attribute — drop the operand.
            continue;
        }
        const ::spacemit::framework::SpineTensor * input_tensor = node.InputPtr(i);
        if (input_tensor == nullptr || input_tensor->Name().empty()) {
            operands.push_back(::pir::Value());
            continue;
        }
        auto it = value_map.find(input_tensor->Name());
        if (it == value_map.end()) {
            throw std::invalid_argument("SpineGraphImporter: input tensor '" + input_tensor->Name() +
                                        "' not found in value map for op '" + pd_op_name + "'");
        }
        operands.push_back(it->second);
    }

    const auto integer_parameter = [&](::pir::Value value) {
        const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
        std::vector<int64_t> decoded;
        if (!type || type.dims().size() != 1 || !imported->tensor_data.ReadInt64(value, &decoded)) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape/axis parameter must be a constant integer vector");
        }
        std::vector<::pir::Attribute> values;
        for (auto v : decoded) values.push_back(::pir::Int64Attribute::get(ctx, v));
        return ::pir::ArrayAttribute::get(ctx, values);
    };
    if (node.OpType() == "Softmax" || node.OpType() == "LogSoftmax") {
        int64_t axis;
        if (!onnxruntime::spacemit::ResolveSoftmaxAxis(node, &axis)) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires matching floating tensors, known rank and valid axis",
                                         node.OpType());
        }
        attrs["axis"] = ::pir::Int32Attribute::get(ctx, axis);
    }

    if (node.OpType() == "ReduceMean" || node.OpType() == "ReduceMax" || node.OpType() == "ReduceSum" ||
        node.OpType() == "ReduceL2") {
        std::vector<int64_t> decoded;
        const std::vector<int64_t> * payload = nullptr;
        if (operands.size() == 2 && operands[1]) {
            const auto values = integer_parameter(operands[1]);
            for (auto value : values.AsVector()) decoded.push_back(value.dyn_cast<::pir::Int64Attribute>().data());
            payload = &decoded;
        }
        onnxruntime::spacemit::ReductionConfig config;
        if (!onnxruntime::spacemit::ResolveReduction(node, &config, nullptr, payload))
            SPINE_THROW_INVALID_ARGUMENT("Reduction requires valid axes and complete immutable initializer payload");
        std::vector<::pir::Attribute> axes;
        for (auto axis : config.axes) axes.push_back(::pir::Int64Attribute::get(ctx, axis));
        attrs.erase("axes");
        attrs.erase("keepdims");
        attrs.erase("noop_with_empty_axes");
        attrs["axis"] = ::pir::ArrayAttribute::get(ctx, axes);
        attrs["keepdim"] = ::pir::BoolAttribute::get(ctx, config.keepdims);
        operands.resize(1);
        if (config.noop) {
            // An empty axis list skips only the reduction in sqrt(sum(x*x)).
            pd_op_name = node.OpType() == "ReduceL2" ? "pd_op.abs" : "pd_op.copy";
            op_info = ctx->GetRegisteredOpInfo(pd_op_name);
            attrs.clear();
        }
    }

    if (pd_op_name == "pd_op.shape64") {
        int64_t start = 0, end = 0;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveShape(node, &start, &end),
                     "SpineGraphImporter: unsupported Shape schema");
        const auto rank = static_cast<int64_t>(node.Input(0).Dim().size());
        attrs.erase("start");
        attrs.erase("end");
        const auto full_type = ::pir::DenseTensorType::get(ctx, ::pir::Int64Type::get(ctx), ::common::make_ddim({ rank }));
        auto * shape_op = ::pir::Operation::Create({ operands[0] }, attrs, { full_type }, op_info);
        block->push_back(shape_op);
        if (start == 0 && end == rank) {
            return shape_op;
        }
        const auto array = [&](int64_t v) {
            return ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, v) });
        };
        ::pir::AttributeMap slice_attrs{
            { "axes", array(0) },
            { "starts", array(start) },
            { "ends", array(end) },
            { "strides", array(1) },
        };
        auto * slice_op =
            ::pir::Operation::Create({ shape_op->result(0) }, slice_attrs,
                                     { ConvertTensorType(node.Output(0), ctx) },
                                     ctx->GetRegisteredOpInfo("pd_op.slice"));
        block->push_back(slice_op);
        return slice_op;
    }

    if (pd_op_name == "pd_op.reshape" && operands.size() == 2 && operands[1] &&
        imported->tensor_data.IsInitializer(operands[1]) && imported->tensor_data.Find(operands[1])) {
        attrs["shape"] = integer_parameter(operands[1]);
        operands.resize(1);
    }

    if (pd_op_name == "pd_op.gather") {
        int64_t axis;
        if (!onnxruntime::spacemit::ResolveGather(node, &axis, /*allow_dynamic=*/true)) {
            throw std::invalid_argument("Gather requires valid geometry and integer indices");
        }
        return ImportGather(node, block, ctx, operands[0], operands[1], imported, axis);
    }

    if (pd_op_name == "pd_op.gather_elements") {
        int64_t axis;
        if (!onnxruntime::spacemit::ResolveGatherElements(node, &axis, /*allow_dynamic=*/true)) {
            throw std::invalid_argument("GatherElements requires valid geometry and integer indices");
        }
        return ImportGatherElements(node, block, ctx, operands[0], operands[1], imported, axis);
    }

    if (node.OpType() == "Squeeze" || node.OpType() == "Unsqueeze") {
        if (operands.empty() || !operands[0] || operands.size() > 2 || node.OutputCount() != 1 ||
            node.Input(0).Type() != node.Output(0).Type()) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape view requires one data tensor and optional constant axes");
        }
        if (operands.size() == 2 && operands[1]) {
            attrs["axis"] = integer_parameter(operands[1]);
        }
        operands.resize(1);
        if (!attrs.count("axis")) {
            if (node.OpType() == "Unsqueeze")
                SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Unsqueeze requires axes");
            attrs["axis"] = ::pir::ArrayAttribute::get(ctx, std::vector<::pir::Attribute>{});
        }
        if (!attrs.at("axis").isa<::pir::ArrayAttribute>()) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape-view axes must be an integer array");
        }
        // Use the same axis checks as inference. Omitted Squeeze axes can
        // leave the rank unresolved until symbolic extents are bound.
        if (node.Input(0).HasKnownRank()) {
            const auto inferred = paddle::dialect::InferMetaForOp(pd_op_name, operands, attrs);
            if (!inferred.empty() && !onnxruntime::spacemit::MatchesLogicalShape(
                    node.Output(0), ::common::vectorize(inferred[0].cast<::pir::DenseTensorType>().dims()))) {
                SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape view '{}' disagrees with its axes", node.Name());
            }
        }
    }

    if (pd_op_name == "pd_op.split") {
        SPINE_EXPECT(!operands.empty() && operands.size() <= 2 && operands[0] && node.OutputCount() > 0,
                     "Split requires data, optional constant sections and outputs");
        const bool section_input = operands.size() == 2 && operands[1];
        if (section_input) {
            SPINE_EXPECT(!attrs.count("split") && !attrs.count("num_outputs"), "Split has conflicting section specifications");
            // Symbolic-only imports may not load initializer payloads. Keep that
            // operand and the declared output shapes until executable import.
            if (imported->tensor_data.Find(operands[1])) {
                attrs["split"] = integer_parameter(operands[1]);
                operands.resize(1);
            }
        }
        if (attrs.count("split")) {
            SPINE_EXPECT(!attrs.count("num_outputs"), "Split cannot combine sections and num_outputs");
            const auto sections = attrs.at("split").dyn_cast<::pir::ArrayAttribute>();
            SPINE_EXPECT(sections && sections.size() == node.OutputCount(), "Split section/result counts differ");
            for (auto value : sections.AsVector()) {
                const auto integer = value.dyn_cast<::pir::Int64Attribute>();
                SPINE_EXPECT(integer && integer.data() >= 0, "Split sections must be nonnegative integers");
            }
        } else if (!section_input) {
            const auto count = static_cast<int64_t>(node.OutputCount());
            if (attrs.count("num_outputs")) {
                const auto declared = attrs.at("num_outputs").dyn_cast<::pir::Int64Attribute>();
                SPINE_EXPECT(declared && declared.data() == count, "Split num_outputs does not match result count");
            } else {
                // The implicit legacy split requires equal parts. num_outputs
                // is reserved for ONNX's ceil-sized parts and smaller last part.
                attrs["num"] = ::pir::Int64Attribute::get(ctx, count);
            }
            operands.resize(1);
        }
    }

    if (pd_op_name == "pd_op.slice") {
        SPINE_EXPECT(!operands.empty() && operands[0], "Slice requires data");
        std::vector<int64_t> starts, ends, axes, steps;
        if (!onnxruntime::spacemit::ResolveShapeDerivedSlice(node, graph, &starts, &ends, &axes, &steps)) {
            const auto read = [&](size_t index, const char * name) {
                ::pir::ArrayAttribute array;
                if (index < operands.size() && operands[index]) array = integer_parameter(operands[index]);
                else if (attrs.count(name)) array = attrs.at(name).dyn_cast<::pir::ArrayAttribute>();
                std::vector<int64_t> values;
                if (array) {
                    for (auto value : array.AsVector()) {
                        const auto integer = value.dyn_cast<::pir::Int64Attribute>();
                        SPINE_EXPECT(integer, "Slice parameters must be integer vectors");
                        values.push_back(integer.data());
                    }
                }
                return values;
            };
            starts = read(1, "starts");
            ends   = read(2, "ends");
            axes   = read(3, "axes");
            steps  = read(4, "steps");
        }
        if (axes.empty()) for (size_t i = 0; i < starts.size(); ++i) axes.push_back(i);
        if (steps.empty()) steps.assign(starts.size(), 1);
        SPINE_EXPECT(starts.size() == ends.size() && axes.size() == starts.size() && steps.size() == starts.size(),
                     "Slice parameter length mismatch");
        const auto shape = node.Input(0).Dim();
        auto output = shape;
        std::unordered_set<int64_t> seen;
        for (size_t i = 0; i < axes.size(); ++i) {
            auto & axis = axes[i];
            if (axis < 0) axis += shape.size();
            SPINE_EXPECT(axis >= 0 && axis < static_cast<int64_t>(shape.size()) && seen.insert(axis).second && steps[i] != 0,
                         "Slice requires unique axes and nonzero steps");
            if (shape[axis] >= 0) {
                const auto range = ::common::NormalizeSliceRange(shape[axis], starts[i], ends[i], steps[i]);
                output[axis] = range.size;
                // Retain the established canonical contract for TC views and
                // frontend fusion. Negative/dynamic ranges stay raw so their
                // lower-end sentinel or shape-relative bounds are not lost.
                if (steps[i] > 0) {
                    starts[i] = range.start;
                    ends[i] = std::max(range.start, range.end);
                }
            } else output[axis] = -1;
        }
        const auto declared = node.Output(0).Dim();
        SPINE_EXPECT(output.size() == declared.size(), "Slice result rank mismatch");
        for (size_t d = 0; d < output.size(); ++d) {
            SPINE_EXPECT(output[d] < 0 || declared[d] < 0 || output[d] == declared[d], "Slice output shape disagrees with parameters");
        }
        const auto array = [&](const std::vector<int64_t> & values) {
            std::vector<::pir::Attribute> items;
            for (auto value : values) items.push_back(::pir::Int64Attribute::get(ctx, value));
            return ::pir::ArrayAttribute::get(ctx, items);
        };
        attrs["axes"] = array(axes);
        attrs["starts"] = array(starts);
        attrs["ends"] = array(ends);
        attrs["strides"] = array(steps);
        attrs.erase("steps");
        operands.resize(1);
    }

    if (pd_op_name == "pd_op.round") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveRound(node), "Unsupported Round schema or geometry at {}",
                     node.Name());
    }
    if (pd_op_name == "pd_op.sign") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveSign(node), "Unsupported Sign schema or geometry at {}",
                     node.Name());
    }
    if (pd_op_name == "pd_op.mish") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveMish(node), "Unsupported Mish schema or geometry at {}",
                     node.Name());
    }
    if (pd_op_name == "pd_op.shrink") {
        float bias  = 0.0f;
        float lambd = 0.5f;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveShrink(node, &bias, &lambd),
                     "Unsupported Shrink schema or geometry at {}", node.Name());
        attrs["bias"]  = ::pir::FloatAttribute::get(ctx, bias);
        attrs["lambd"] = ::pir::FloatAttribute::get(ctx, lambd);
    }
    if (pd_op_name == "pd_op.thresholded_relu") {
        float alpha = 1.0f;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveThresholdedRelu(node, &alpha),
                     "Unsupported ThresholdedRelu schema or geometry at {}", node.Name());
        attrs["alpha"] = ::pir::FloatAttribute::get(ctx, alpha);
    }
    if (pd_op_name == "pd_op.expm1") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveExpm1(node), "Unsupported Expm1 schema or geometry at {}",
                     node.Name());
    }
    if (pd_op_name == "pd_op.log1p") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveLog1p(node), "Unsupported Log1p schema or geometry at {}",
                     node.Name());
    }

    if (pd_op_name == "pd_op.bitwise_left_shift" || pd_op_name == "pd_op.bitwise_right_shift") {
        attrs.erase("direction");
    }
    if (pd_op_name == "pd_op.mod") {
        int64_t fmod = 0;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveMod(node, &fmod),
                     "SpineGraphImporter: unsupported Mod schema or geometry at {}", node.Name());
        attrs["fmod"] = ::pir::Int64Attribute::get(ctx, fmod);
    }

    if (pd_op_name == "pd_op.sum_n" || pd_op_name == "pd_op.mean_n" || pd_op_name == "pd_op.max_n" ||
        pd_op_name == "pd_op.min_n") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveNaryElementwise(node),
                     "Unsupported {} schema or geometry at {}", node.OpType(), node.Name());
    }

    if (pd_op_name == "pd_op.swiglu" || pd_op_name == "pd_op.geglu") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveGlu(node), "Unsupported {} schema or geometry at {}",
                     node.OpType(), node.Name());
        // pd_op.swiglu has no alpha attribute. ResolveGlu has already checked the unit value.
        attrs.erase("alpha");
    }

    if (pd_op_name == "pd_op.where") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveWhere(node), "Unsupported Where schema or geometry at {}", node.Name());
    }

    if (pd_op_name == "pd_op.equal" || pd_op_name == "pd_op.greater_than" || pd_op_name == "pd_op.greater_equal" ||
        pd_op_name == "pd_op.less_than" || pd_op_name == "pd_op.less_equal") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveCompare(node), "Unsupported compare schema or geometry at {}",
                     node.Name());
    }

    if (pd_op_name == "pd_op.logical_not" || pd_op_name == "pd_op.logical_and" || pd_op_name == "pd_op.logical_or" ||
        pd_op_name == "pd_op.logical_xor") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveLogical(node), "Unsupported logical schema or geometry at {}",
                     node.Name());
    }

    if (pd_op_name == "pd_op.bitwise_not" || pd_op_name == "pd_op.bitwise_and" || pd_op_name == "pd_op.bitwise_or" ||
        pd_op_name == "pd_op.bitwise_xor") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveBitwise(node), "Unsupported bitwise schema or geometry at {}",
                     node.Name());
    }

    if (pd_op_name == "pd_op.grid_sample") {
        onnxruntime::spacemit::GridSampleConfig config;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveGridSample(node, &config), "Unsupported GridSample schema or geometry");
        attrs["mode"] = ::pir::StrAttribute::get(ctx, config.mode);
        attrs["padding_mode"] = ::pir::StrAttribute::get(ctx, "zeros");
        attrs["align_corners"] = ::pir::BoolAttribute::get(ctx, config.align_corners);
        attrs["data_format"] = ::pir::StrAttribute::get(ctx, config.channels_last ? "NHWC" : "NCHW");
    }

    if (pd_op_name == "pd_op.depth_to_space") {
        onnxruntime::spacemit::DepthToSpaceConfig config;
        if (!onnxruntime::spacemit::ResolveDepthToSpace(node, &config)) {
            throw std::invalid_argument("DepthToSpace requires static rank-four geometry, supported dtype and DCR/CRD mode");
        }
        attrs["blocksize"] = ::pir::Int64Attribute::get(ctx, config.blocksize);
        attrs["mode"] = ::pir::StrAttribute::get(ctx, config.mode);
        attrs["data_format"] = ::pir::StrAttribute::get(ctx, config.data_format);
        std::vector<::pir::Attribute> shape;
        for (auto extent : node.Output(0).Dim()) shape.push_back(::pir::Int64Attribute::get(ctx, extent));
        attrs["out_shape"] = ::pir::ArrayAttribute::get(ctx, shape);
    }

    if (node.OpType() == "Resize") {
        SPINE_EXPECT(operands.size() == 3 && operands[0] && operands[2] &&
                         node.Input(2).Type() == ::spacemit::core::dtype::kFloat32 &&
                         imported->tensor_data.IsInitializer(operands[2]),
                     "Resize requires a constant channels-last scales input");
        const auto scales = imported->tensor_data.Read(operands[2]);
        const auto in = node.Input(0).Dim(), out = node.Output(0).Dim();
        const auto rank = in.size();
        SPINE_EXPECT(rank >= 3 && rank <= 5 && scales.size() == rank && out.size() == rank &&
                         scales.front() == 1 && scales.back() == 1,
                     "Resize supports spatial-only channels-last scales");
        std::vector<::pir::Attribute> shape;
        for (size_t i = 0; i < rank; ++i) {
            // Keep explicit ONNX scales equal to the ratio-based kernel map.
            SPINE_EXPECT(in[i] > 0 && std::isfinite(scales[i]) && scales[i] >= 1 &&
                             scales[i] == std::floor(scales[i]) && double(in[i]) * scales[i] == double(out[i]),
                         "Resize requires integral upsampling scales matching its output shape");
            shape.push_back(::pir::Int64Attribute::get(ctx, out[i]));
        }
        attrs["out_shape"] = ::pir::ArrayAttribute::get(ctx, shape);
        const char * formats[] = {"NWC", "NHWC", "NDHWC"};
        for (const auto & [key, value] : std::vector<std::pair<std::string, std::string>>{
                {"data_format", formats[rank - 3]}, {"mode", "nearest"},
                {"coordinate_transformation_mode", "half_pixel"}, {"nearest_mode", "round_prefer_floor"}}) {
            if (!attrs.count(key)) attrs[key] = ::pir::StrAttribute::get(ctx, value);
        }
        // Geometry is immutable IR metadata, not a runtime scale/ROI buffer.
        operands.resize(1);
    }

    const auto emit = [&](const char * name, const std::vector<::pir::Value> & inputs,
                          const ::pir::AttributeMap & attributes) {
        const auto types = paddle::dialect::InferMetaForOp(name, inputs, attributes);
        auto * op = ::pir::Operation::Create(inputs, attributes, types, ctx->GetRegisteredOpInfo(name));
        block->push_back(op);
        return op;
    };
    const auto int_array = [&](const std::vector<int64_t> & values) {
        std::vector<::pir::Attribute> attrs;
        for (auto value : values) attrs.push_back(::pir::Int64Attribute::get(ctx, value));
        return ::pir::ArrayAttribute::get(ctx, attrs);
    };
    const auto cast_to = [&](::pir::Value value, ::pir::Type dtype) {
        if (!value) return value;
        const auto type = value.type().cast<::pir::DenseTensorType>();
        if (type.dtype() == dtype) return value;
        auto * cast = ::pir::Operation::Create(
            {value}, {{"dtype", paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(dtype))}},
            {::pir::DenseTensorType::get(ctx, dtype, type.dims())}, ctx->GetRegisteredOpInfo("pd_op.cast"));
        block->push_back(cast);
        return cast->result(0);
    };

    if (pd_op_name == "pd_op.deform_conv2d") {
        ::common::DeformConvGeometry geometry;
        SPINE_EXPECT(onnxruntime::spacemit::ResolveDeformConv(node, graph, &geometry),
                     "Unsupported DeformConv schema or geometry");
        // ORT leaves DeformConv in its source layout. Convert both feature
        // inputs locally so other consumers still see the original tensors.
        const auto to_nhwc = [&](::pir::Value value) {
            return emit("pd_op.transpose", {value}, {{"perm", int_array({0, 2, 3, 1})}})->result(0);
        };
        const int64_t channels = node.Input(1).Dim()[0];
        const auto bias = operands.size() > 3 && operands[3] ?
            cast_to(operands[3], ::pir::Float32Type::get(ctx)) :
            imported->tensor_data.RegisterF32(block, {channels}, std::vector<float>(channels, 0.f));
        auto * conv = emit("pd_op.deform_conv2d", {to_nhwc(operands[0]), operands[1], to_nhwc(operands[2]), bias},
                           {{"kernel_size", int_array(geometry.kernel)}, {"strides", int_array(geometry.strides)},
                            {"paddings", int_array(geometry.pads)}, {"dilations", int_array(geometry.dilations)},
                            {"data_format", ::pir::StrAttribute::get(ctx, "NHWC")}});
        ::pir::SetSource(*conv, node);
        return emit("pd_op.transpose", {conv->result(0)}, {{"perm", int_array({0, 3, 1, 2})}});
    }

    if (pd_op_name == "pd_op.matmul_integer") {
        SPINE_EXPECT((node.OpDomain().empty() || node.OpDomain() == ::spacemit::framework::kOnnxDomainAlias) &&
                         (node.SinceVersion() <= 0 || node.SinceVersion() >= 10) && node.Attributes().empty() &&
                         operands.size() >= 2 && operands.size() <= 4 && operands[0] && operands[1] &&
                         node.OutputCount() == 1,
                     "SpineGraphImporter: invalid ONNX MatMulInteger signature");
        operands.resize(4);
    }

    if (onnxruntime::spacemit::IsYoloDecodeSource(node)) {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveYoloDecode(node),
                     "SpineGraphImporter: unsupported YoloDecode schema at {}", node.Name());
        const auto dtype = operands[0].type().cast<::pir::DenseTensorType>().dtype();
        for (size_t i = 1; i < operands.size(); ++i) operands[i] = cast_to(operands[i], dtype);
        const auto bins = attrs.at("reg_max").dyn_cast<::pir::Int64Attribute>().data();
        operands[1] = emit("pd_op.reshape", {operands[1]}, {{"shape", int_array({1, bins, 1, 1})}})->result(0);
        auto & constants = imported->tensor_data;
        const auto divisor = dtype.isa<::pir::Float16Type>()
            ? constants.RegisterF16(block, {1}, {phi::dtype::float16(2.f)})
            : constants.RegisterF32(block, {1}, {2.f});
        operands.insert(operands.begin() + 4, divisor);
        return emit("pd_op.yolo_decode", operands,
                    {{"classnum", attrs.at("num_class")}, {"gridnum", ::pir::Int64Attribute::get(ctx, 4)},
                     {"data_format", ::pir::StrAttribute::get(ctx, "NCW")}, {"out_format", ::pir::StrAttribute::get(ctx, "NCW")}});
    }

    // LSTM lowers to independent ops: the input projection X*W is an ordinary
    // matmul (so weight preparation reuses the matmul pipeline) and only the
    // recurrence is the LSTM-specific op.
    if (pd_op_name == "pd_op.lstm_recurrence") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveDefaultLstm(node, graph),
                     "SpineGraphImporter: unsupported LSTM schema at {}", node.Name());
        const bool dynamic_quantized = node.OpType() == "DynamicQuantizeLSTM";
        const auto squeeze_direction = [&](::pir::Value value) {
            return emit("pd_op.squeeze", {value}, {{"axis", int_array({0})}})->result(0);
        };
        const auto rank_of = [](::pir::Value value) {
            return value.type().dyn_cast<::pir::DenseTensorType>().dims().size();
        };
        // The importer declares the input-projection weight and its encoding
        // without the unit direction axis (see DirectionFreeLstmWeights); any
        // operand that still carries it loses it here.
        const auto without_direction = [&](::pir::Value value, size_t onnx_rank) {
            return static_cast<size_t>(rank_of(value)) == onnx_rank ? squeeze_direction(value) : value;
        };
        // Dequantizes an encoded weight with the encoding the ONNX schema carries.
        // The result has the weight's own rank: a weight declared without the
        // direction axis stays a matrix, so matmul can fuse the dequantization.
        const auto dequantize_weight = [&](size_t slot, size_t scale_slot,
                                           phi::DataType out_dtype = phi::DataType::FLOAT32) {
            const bool per_gate = node.Input(scale_slot).Dim().size() == 2;
            const auto scale = per_gate ? without_direction(operands[scale_slot], 2) : operands[scale_slot];
            const auto zero = per_gate ? without_direction(operands[scale_slot + 1], 2) : operands[scale_slot + 1];
            const auto weight = operands[slot];
            ::pir::AttributeMap dequantize{
                {"quantize_type", ::pir::StrAttribute::get(ctx, per_gate ? "perchannel" : "pertensor")},
                {"dtype", paddle::dialect::DataTypeAttribute::get(ctx, out_dtype)},
            };
            // Gates run along the last axis of both [K,4H] and [1,K,4H].
            if (per_gate) dequantize["axis"] = ::pir::Int64Attribute::get(ctx, rank_of(weight) - 1);
            return emit("pd_op.dequantize_linear", {weight, scale, zero}, dequantize)->result(0);
        };
        const auto optional = [&](size_t slot) { return slot < operands.size() ? operands[slot] : ::pir::Value{}; };

        // Input projection. The ONNX layouts are W [1,4H,K] and, when encoded, [1,K,4H];
        // matmul transB absorbs the former, so no transpose op is needed here.
        ::pir::Value activation = operands[0];
        if (dynamic_quantized) {
            // Same activation encoding as DynamicQuantizeMatMul. INT8 is the
            // UINT8 encoding of ONNX with the zero point shifted by 128 and the
            // same scale, so every dequantized value is identical, and an INT8
            // weight lets QDQ fusion run the projection as an integer matmul.
            const auto quantize = emit("pd_op.dynamic_quantize_linear", {activation},
                                       {{"dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT8)}});
            activation = emit("pd_op.dequantize_linear",
                              {quantize->result(0), quantize->result(1), quantize->result(2)},
                              {{"quantize_type", ::pir::StrAttribute::get(ctx, "pertensor")},
                               {"dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32)}})
                             ->result(0);
        }
        const ::pir::Value input_weight =
            without_direction(dynamic_quantized ? dequantize_weight(1, 8) : operands[1], 3);
        std::vector<::pir::Value> projection_operands{activation, input_weight};
        ::pir::AttributeMap projection_attrs{
            {"transA", ::pir::BoolAttribute::get(ctx, false)},
            {"transB", ::pir::BoolAttribute::get(ctx, !dynamic_quantized)},
        };
        paddle::dialect::NormalizeQuantizationOperands("pd_op.matmul", &projection_operands, &projection_attrs, ctx);
        const ::pir::Value projection =
            emit("pd_op.matmul", projection_operands, projection_attrs)->result(0);

        // Recurrent weight: canonical row-major FP32 or FP16 [4H,H].
        // FP16 LSTM keeps its native FP16 R; DynamicQuantizeLSTM decodes 8-bit R
        // to FP16 when every encoded value fits in normal FP16 range, cutting R
        // bandwidth in half and enabling the IME2 FP16 MV kernel.
        const auto r_dtype = dynamic_quantized && onnxruntime::spacemit::CanDecodeLstmRecurrentWeightAsFp16(node, graph)
                                 ? phi::DataType::FLOAT16
                                 : phi::DataType::FLOAT32;
        ::pir::Value recurrent_weight =
            squeeze_direction(dynamic_quantized ? dequantize_weight(2, 10, r_dtype) : operands[2]);
        if (dynamic_quantized) {
            recurrent_weight = emit("pd_op.transpose", {recurrent_weight}, {{"perm", int_array({1, 0})}})->result(0);
        }
        return emit("pd_op.lstm_recurrence",
                    {projection, recurrent_weight, cast_to(optional(3), ::pir::Float32Type::get(ctx)), optional(5), optional(6)}, {});
    }

    if (node.OpType() == "DynamicQuantizeMatMul") {
        SPINE_EXPECT(onnxruntime::spacemit::ResolveDynamicQuantizeMatMul(node),
                     "SpineGraphImporter: unsupported DynamicQuantizeMatMul schema at {}", node.Name());
        const auto lhs = operands[0];
        const char * dynq_name = "pd_op.dynamic_quantize_linear";
        const ::pir::AttributeMap dynq_attrs{
            { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT8) }
        };
        const auto dynq_types = paddle::dialect::InferMetaForOp(dynq_name, { lhs }, dynq_attrs);
        auto * dynq = ::pir::Operation::Create({ lhs }, dynq_attrs, dynq_types, ctx->GetRegisteredOpInfo(dynq_name));
        block->push_back(dynq);
        auto * lhs_dq = ::pir::Operation::Create(
            { dynq->result(0), dynq->result(1), dynq->result(2) },
            { { "quantize_type", ::pir::StrAttribute::get(ctx, "pertensor") } }, { lhs.type() },
            ctx->GetRegisteredOpInfo("pd_op.dequantize_linear"));
        block->push_back(lhs_dq);

        ::spacemit::framework::SpineTensor weight(node.Name() + "_dequant_b_output");
        weight.SetDim(node.Input(1).Dim());
        weight.SetType(::spacemit::core::dtype::kFloat32);
        ::spacemit::framework::SpineNode dequantize;
        dequantize.Name()   = node.Name() + "_dequant_b";
        dequantize.OpType() = "DequantizeLinear";
        dequantize.AddAttribute("axis", -1);
        dequantize.Inputs() = { node.Inputs()[1], node.Inputs()[2] };
        if (node.InputCount() > 3) {
            dequantize.Inputs().push_back(node.Inputs()[3]);
        }
        dequantize.Outputs().push_back(&weight);
        auto *     rhs_dq = ConvertNode(dequantize, graph, block, ctx, value_map, imported);
        const auto bias = operands.size() == 5 ? operands[4] : ::pir::Value{};
        operands = { lhs_dq->result(0), rhs_dq->result(0), bias };
    }

    if (node.OpType() == "QuantizeLinear" || node.OpType() == "DequantizeLinear") {
        SPINE_EXPECT(onnxruntime::spacemit::SupportsQdqAttributes(node),
                     "SpineGraphImporter: unsupported ONNX QDQ precision, output dtype or blocked encoding");
        // ORT materializes schema defaults. Consume ONNX-only attributes before
        // PIR interprets its unrelated string-valued computation precision.
        // The declared result type below carries output_dtype through InferMeta.
        const auto division = onnxruntime::spacemit::QuantizeDivisionDtype(node);
        if (division != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
            attrs["quantize_dtype"] = ::pir::StrAttribute::get(ctx,
                division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? "float16" : "float32");
        }
        attrs.erase("precision");
        attrs.erase("output_dtype");
        attrs.erase("saturate");
    }

    paddle::dialect::NormalizeQuantizationOperands(pd_op_name, &operands, &attrs, ctx);

    std::vector<::pir::Type> result_types;
    result_types.reserve(node.OutputCount());
    for (size_t i = 0; i < node.OutputCount(); ++i) {
        const ::spacemit::framework::SpineTensor * out_tensor = node.OutputPtr(i);
        if (out_tensor == nullptr || out_tensor->Name().empty()) {
            result_types.push_back(::pir::UndefinedType::get(ctx));
        } else {
            result_types.push_back(ConvertTensorType(*out_tensor, ctx));
        }
    }

    if (paddle::dialect::IsExtendedNormalization(pd_op_name)) {
        std::vector<::pir::Type> input_types;
        for (auto input : operands) input_types.push_back(input ? input.type() : ::pir::Type{});
        result_types = paddle::dialect::InferExtendedNormalization(pd_op_name, input_types, attrs);
    } else if (pd_op_name == "pd_op.batch_norm") {
        result_types = { operands[0].type() };
    }

    if (pd_op_name == "pd_op.quantize_linear" || pd_op_name == "pd_op.dequantize_linear") {
        // ONNX result precision is independent from the scale storage precision.
        // Preserve it explicitly before InferMeta applies scale-derived defaults.
        if (pd_op_name == "pd_op.dequantize_linear" && !result_types.empty()) {
            const auto type = result_types[0].dyn_cast<::pir::DenseTensorType>();
            const auto scale = operands.size() > 1 && operands[1] ? operands[1].type().dyn_cast<::pir::DenseTensorType>() :
                                                                      ::pir::DenseTensorType{};
            if (type && (!scale || type.dtype() != scale.dtype() || attrs.count("dtype")))
                attrs["dtype"] = paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(type.dtype()));
        }

        const auto block_size = attrs.find("block_size");
        if (block_size != attrs.end() &&
            (!block_size->second.isa<::pir::Int64Attribute>() ||
             block_size->second.dyn_cast<::pir::Int64Attribute>().data() != 0)) {
            throw std::invalid_argument("SpineGraphImporter: blocked QDQ is not supported");
        }
        if (pd_op_name == "pd_op.dequantize_linear" &&
            (operands.size() == 2 || (operands.size() == 3 && !operands[2])) && operands[0] && operands[1]) {
            const auto integer = operands[0].type().dyn_cast<::pir::DenseTensorType>().dtype();
            const auto scale = operands[1].type().dyn_cast<::pir::DenseTensorType>();
            const auto dims = ::common::vectorize(scale.dims());
            if ((!integer.isa<::pir::Int8Type>() && !integer.isa<::pir::UInt8Type>() &&
                 !integer.isa<::pir::Int16Type>() && !integer.isa<::pir::Int32Type>()) ||
                dims.size() > 1 || (!dims.empty() && dims[0] <= 0)) {
                throw std::invalid_argument("SpineGraphImporter: implicit DQ zero point requires i8/u8/i16/i32 and scalar/vector scale");
            }
            // Keep PIR's explicit three-operand contract. Append an owned
            // initializer, just like region-local folded bias constants; never
            // promote a parent runtime buffer based on its current contents.
            const size_t count = dims.empty() ? 1 : static_cast<size_t>(dims[0]);
            const size_t width = integer.isa<::pir::Int32Type>() ? sizeof(int32_t) : integer.isa<::pir::Int16Type>() ? sizeof(int16_t) : sizeof(int8_t);
            if (count > std::numeric_limits<size_t>::max() / width) {
                throw std::invalid_argument("SpineGraphImporter: implicit DQ zero point size overflows");
            }
            auto zero = imported->tensor_data.RegisterConstant(
                *block, ::pir::DenseTensorType::get(ctx, integer, scale.dims()), std::vector<uint8_t>(count * width, 0));
            operands.resize(3);
            operands[2] = zero;
        }
        if (operands.size() != 3 || !operands[0] || !operands[1] || !operands[2]) {
            throw std::invalid_argument("SpineGraphImporter: static QDQ requires three explicit operands");
        }
        const auto data_type  = operands[0].type().dyn_cast<::pir::DenseTensorType>();
        const auto scale_type = operands[1].type().dyn_cast<::pir::DenseTensorType>();
        const auto zp_type    = operands[2].type().dyn_cast<::pir::DenseTensorType>();
        const auto scale_dims = ::common::vectorize(scale_type.dims());
        if (scale_dims != ::common::vectorize(zp_type.dims()) || scale_dims.size() > 1 ||
            (!scale_dims.empty() && scale_dims[0] <= 0)) {
            throw std::invalid_argument("SpineGraphImporter: QDQ parameters must be matching scalar or vector tensors");
        }
        const auto quantize_type =
            paddle::dialect::QuantizationType(attrs, scale_dims.empty() || scale_dims[0] == 1);
        attrs["quantize_type"] = ::pir::StrAttribute::get(ctx, quantize_type);
        if (quantize_type == "perblock") {
            throw std::invalid_argument("SpineGraphImporter: blocked QDQ is not supported");
        }
        if (quantize_type == "perchannel") {
            int64_t    axis = paddle::dialect::QuantizationAxis(attrs);
            const auto dims = ::common::vectorize(data_type.dims());
            if (axis < 0) {
                axis += static_cast<int64_t>(dims.size());
            }
            if (scale_dims.size() != 1 || axis < 0 || axis >= static_cast<int64_t>(dims.size()) ||
                (dims[axis] >= 0 && dims[axis] != scale_dims[0])) {
                throw std::invalid_argument("SpineGraphImporter: QDQ axis does not match the parameter vector for " +
                                            node.Name());
            }
            attrs["axis"] = ::pir::Int64Attribute::get(ctx, axis);
        } else {
            if (!scale_dims.empty() && scale_dims[0] != 1) {
                throw std::invalid_argument("SpineGraphImporter: per-tensor QDQ requires scalar parameters; "
                                            "per-channel QDQ requires an explicit axis for " + node.Name());
            }
            attrs.erase("axis");
            attrs.erase("quant_axis");
        }
    }

    if ((pd_op_name == "pd_op.softmax" || pd_op_name == "pd_op.log_softmax") && node.SinceVersion() > 0 &&
        node.SinceVersion() < 13) {
        // Old ONNX schemas reduce the complete suffix. When axis is already the
        // last dimension, single-axis semantics match directly without wrapping
        // in redundant identity views (which would otherwise block downstream
        // Attention fusion before identity cleanup runs).
        const auto source = operands[0];
        const auto source_type = source.type().dyn_cast<::pir::DenseTensorType>();
        const auto source_shape = ::common::vectorize(source_type.dims());
        const auto axis = attrs.at("axis").dyn_cast<::pir::Int32Attribute>().data();
        if (axis + 1 < static_cast<int64_t>(source_shape.size())) {
            const auto shape_attr = [&](const std::vector<int64_t> & shape) {
                std::vector<::pir::Attribute> values;
                for (auto dim : shape) values.push_back(::pir::Int64Attribute::get(ctx, dim));
                return ::pir::ArrayAttribute::get(ctx, values);
            };
            const auto append = [&](const char * name, const std::vector<::pir::Value> & inputs,
                                    const ::pir::AttributeMap & attributes) {
                const auto types = paddle::dialect::InferMetaForOp(name, inputs, attributes);
                SPINE_EXPECT(types.size() == 1, "Softmax canonicalization requires one inferred result");
                auto * op = ::pir::Operation::Create(inputs, attributes, types, ctx->GetRegisteredOpInfo(name));
                block->push_back(op);
                return op;
            };
            std::vector<int64_t> collapsed(axis, 0);
            collapsed.push_back(-1);
            auto * reshape = append("pd_op.reshape", {source}, {{"shape", shape_attr(collapsed)}});
            auto * softmax = append(pd_op_name.c_str(), {reshape->result(0)},
                                   {{"axis", ::pir::Int32Attribute::get(ctx, -1)}});
            if (std::all_of(source_shape.begin(), source_shape.end(), [](int64_t dim) { return dim >= 0; })) {
                return append("pd_op.reshape", {softmax->result(0)},
                              {{"shape", shape_attr(source_shape)}, {"allowzero", ::pir::Int64Attribute::get(ctx, 1)}});
            }
            auto * shape = append("pd_op.shape64", {source}, {});
            return append("pd_op.reshape", {softmax->result(0), shape->result(0)},
                          {{"allowzero", ::pir::Int64Attribute::get(ctx, 1)}});
        }
    }

    if (pd_op_name == "pd_op.flatten") {
        // ONNX Flatten forms two products around axis; Paddle Flatten collapses
        // an inclusive axis range. Express the two products with real Paddle
        // operations so symbolic extents retain their correct dependencies.
        if (operands.size() != 1 || !operands[0] || result_types.size() != 1)
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Flatten requires one input and output");
        int64_t axis = 0, rank = 0;
        if (!onnxruntime::spacemit::ResolveFlatten(node, &axis, &rank))
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Flatten requires known input rank and axis in [-rank, rank]");
        ::pir::Value current = operands[0];
        ::pir::Operation * last = nullptr;
        const auto append = [&](const char * name, ::pir::AttributeMap attributes) {
            const std::vector<::pir::Value> input{current};
            auto types = paddle::dialect::InferMetaForOp(name, input, attributes);
            last = ::pir::Operation::Create(input, attributes, types, ctx->GetRegisteredOpInfo(name));
            block->push_back(last);
            current = last->result(0);
        };
        const auto flatten = [&](int64_t first, int64_t final) {
            append("pd_op.flatten", {{"start_axis", ::pir::Int32Attribute::get(ctx, first)},
                                     {"stop_axis", ::pir::Int32Attribute::get(ctx, final)}});
        };
        const auto unsqueeze = [&](const std::vector<int64_t> & axes) {
            std::vector<::pir::Attribute> values;
            for (auto dim : axes) values.push_back(::pir::Int64Attribute::get(ctx, dim));
            append("pd_op.unsqueeze", {{"axis", ::pir::ArrayAttribute::get(ctx, values)}});
        };
        if (rank == 0) {
            unsqueeze({0, 1});
        } else if (axis == 0 || axis == rank) {
            flatten(0, rank - 1);
            unsqueeze({axis == 0 ? 0 : 1});
        } else {
            flatten(axis, rank - 1);
            if (axis > 1) flatten(0, axis - 1);
        }
        return last;
    }

    ::pir::Operation * op = ::pir::Operation::Create(operands, attrs, result_types, op_info);
    block->push_back(op);
    return op;
}


// DynamicQuantizeLSTM stores the input-projection weight W [1,K,4H] and its
// per-gate encoding [1,4H] with a unit direction axis. Declaring those
// initializers without it lets the projection's DequantizeLinear feed matmul
// directly, which is what QDQ fusion needs to run an INT8 W as an integer
// matmul; a squeeze between them would block it. The stored bytes are the same.
// An initializer qualifies only if every consumer reads it in one of those roles.
std::unordered_set<std::string> DirectionFreeLstmWeights(const ::spacemit::framework::SpineGraph & graph) {
    constexpr int kWeight = 1, kWeightScale = 8, kWeightZeroPoint = 9;
    std::unordered_set<std::string> candidates, others;
    for (auto index : graph.GetSpineNodesInTopologicalOrder()) {
        const auto * node = graph.GetSpineNode(index);
        if (node == nullptr) {
            continue;
        }
        const bool lstm = node->OpType() == "DynamicQuantizeLSTM" &&
                          onnxruntime::spacemit::ResolveDefaultLstm(*node, graph);
        for (size_t slot = 0; slot < node->InputCount(); ++slot) {
            const auto * input = node->InputPtr(static_cast<int>(slot));
            if (input == nullptr || input->Name().empty()) {
                continue;
            }
            const bool role = lstm && (slot == kWeight || slot == kWeightScale || slot == kWeightZeroPoint);
            const auto dims = input->Dim();
            (role && dims.size() >= 2 && dims.front() == 1 ? candidates : others).insert(input->Name());
        }
    }
    for (const auto & name : others) {
        candidates.erase(name);
    }
    return candidates;
}

::pir::DenseTensorType DropLeadingUnitAxis(::pir::DenseTensorType type, ::pir::IrContext * ctx) {
    auto dims = ::common::vectorize(type.dims());
    dims.erase(dims.begin());
    return ::pir::DenseTensorType::get(ctx, type.dtype(), ::common::make_ddim(dims));
}

bool IsSemanticOnnxDimParam(const std::string & param) {
    return !param.empty() && param != "?" && param != "*" && param != "None";
}

void SeedInputSymbolicShape(const ::spacemit::framework::SpineTensor & tensor,
                            ::pir::Value                               arg,
                            ::pir::ShapeConstraintIRAnalysis &         shape_analysis,
                            std::unordered_map<std::string, std::string> & param_to_sym,
                            std::unordered_map<std::string, std::string> & sym_to_param) {
    const auto type = arg.type().dyn_cast<::pir::DenseTensorType>();
    if (!type || !tensor.HasKnownRank()) {
        return;
    }
    const auto * declared_shape = tensor.GetShape();
    const int    rank           = type.dims().size();
    std::vector<symbol::DimExpr> sym_dims;
    sym_dims.reserve(static_cast<size_t>(rank));
    for (int i = 0; i < rank; ++i) {
        const int64_t dim = type.dims()[i];
        if (dim >= 0) {
            sym_dims.emplace_back(dim);
            continue;
        }
        std::string param;
        if (declared_shape != nullptr && declared_shape->dim_size() == rank &&
            declared_shape->dim(i).has_dim_param()) {
            param = declared_shape->dim(i).dim_param();
        }
        if (IsSemanticOnnxDimParam(param)) {
            auto [it, inserted] = param_to_sym.emplace(param, std::string{});
            if (inserted) {
                it->second             = shape_analysis.GetNextSymName();
                sym_to_param[it->second] = param;
            }
            sym_dims.emplace_back(it->second);
        } else {
            sym_dims.emplace_back(shape_analysis.GetNextSymName());
        }
    }
    shape_analysis.SetShapeOrDataForValue(arg, symbol::TensorShapeOrDataDimExprs(std::move(sym_dims)));
}

void SeedSmallIntInitializerData(const ::pir::TensorDataContext & constants, ::pir::Value arg,
                                 ::pir::ShapeConstraintIRAnalysis & shape_analysis) {
    const auto type = arg.type().dyn_cast<::pir::DenseTensorType>();
    std::vector<int64_t> values;
    if (!type || type.dims().size() > 1 || !constants.ReadInt64(arg, &values, ::common::shape_expr::kMaxElements)) return;
    std::vector<symbol::DimExpr> shape;
    for (int i = 0; i < type.dims().size(); ++i) {
        if (type.dims()[i] < 0) return;
        shape.emplace_back(type.dims()[i]);
    }
    std::vector<symbol::DimExpr> data;
    data.reserve(values.size());
    for (int64_t v : values) {
        data.emplace_back(v);
    }
    shape_analysis.SetShapeOrDataForValue(arg, symbol::TensorShapeOrDataDimExprs(std::move(shape), std::move(data)));
}
}  // namespace

const std::string * SpineGraphImporter::LookupPdOp(const std::string & onnx_op_type) {
    const auto & map = OpTypeMap();
    auto         it  = map.find(onnx_op_type);
    return it == map.end() ? nullptr : &it->second;
}

namespace {
SpineGraphImportResult ImportGraph(const ::spacemit::framework::SpineGraph & graph,
                                   const SpineGraphImporter::InitializerData * sidecar) {
    paddle::dialect::RegisterOperatorDialect();

    auto *         ctx     = ::pir::IrContext::Instance();
    auto           program = std::make_unique<::pir::Program>(ctx);
    ::pir::Block * block   = program->block();

    std::unordered_map<std::string, ::pir::Value> value_map;
    SpineGraphImportResult result;
    // Runtime defaults are inputs. Only the graph's immutable list becomes
    // initializer arguments, in its original (not map iteration) order.
    auto & shape_analysis = ::pir::ShapeAnalysisManager::Instance().Get(program.get());
    std::unordered_map<std::string, std::string> onnx_param_to_sym;
    std::unordered_map<std::string, std::string> sym_to_onnx_param;
    for (auto * tensor : graph.GetGraphInputs()) {
        if (tensor == nullptr || tensor->Name().empty() || graph.IsConstantInitializer(tensor->Name())) {
            continue;
        }
        auto arg = block->AddArg(ConvertTensorType(*tensor, ctx));
        result.inputs.push_back(arg);
        result.input_names.push_back(tensor->Name());
        value_map[tensor->Name()] = arg;
        SeedInputSymbolicShape(*tensor, arg, shape_analysis, onnx_param_to_sym, sym_to_onnx_param);
    }
    const auto direction_free = DirectionFreeLstmWeights(graph);
    for (auto * tensor : graph.GetGraphInitializers()) {
        if (tensor == nullptr || tensor->Name().empty()) {
            continue;
        }
        auto type = ConvertTensorType(*tensor, ctx);
        if (direction_free.count(tensor->Name()) != 0) {
            type = DropLeadingUnitAxis(type, ctx);
        }
        const auto & name = tensor->Name();
        ::pir::Value arg;
        const auto * source = graph.GetInitializer(name);
        if (sidecar && sidecar->count(name)) {
            arg = result.tensor_data.RegisterConstant(*block, type, sidecar->at(name), name);
        } else if (source && source->is_constant && source->data) {
            arg = result.tensor_data.RegisterBuffer(*block, type, source->Buffer(), name);
        } else if (sidecar) {
            arg = block->AddArg(type);
            result.tensor_data.DeclareInitializer(arg, name);
        } else {
            throw std::invalid_argument("SpineGraphImporter: missing constant payload for " + name);
        }
        value_map[name] = arg;
        SeedSmallIntInitializerData(result.tensor_data, arg, shape_analysis);
    }
    result.program = std::move(program);
    result.symbolic_dim_names = std::move(sym_to_onnx_param);

    // Graph normalization can append producers after an existing consumer.
    for (auto index : graph.GetSpineNodesInTopologicalOrder()) {
        auto * node = graph.GetSpineNode(index);
        if (node == nullptr) {
            continue;
        }
        ::pir::Operation * op = ConvertNode(*node, graph, block, ctx, value_map, &result);
        ::pir::SetSource(*op, *node);
        for (size_t i = 0; i < node->OutputCount(); ++i) {
            const auto * out = node->OutputPtr(i);
            if (out && !out->Name().empty()) {
                value_map[out->Name()] = op->result(i);
            }
        }
    }

    for (auto * tensor : graph.GetGraphOutputs()) {
        if (tensor != nullptr && !tensor->Name().empty()) {
            result.outputs.push_back(value_map.at(tensor->Name()));
            result.output_names.push_back(tensor->Name());
        }
    }
    return result;
}
}  // namespace

SpineGraphImportResult SpineGraphImporter::Import(const ::spacemit::framework::SpineGraph & graph) {
    return ImportGraph(graph, nullptr);
}

SpineGraphImportResult SpineGraphImporter::ImportForAnalysis(const ::spacemit::framework::SpineGraph & graph,
                                                           const InitializerData & data) {
    return ImportGraph(graph, &data);
}

}  // namespace tile_compiler
}  // namespace cinn
