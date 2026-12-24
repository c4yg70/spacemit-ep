// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace spacemit::optimizer_test {
namespace {

namespace fe = ::cinn::tile_compiler;

template <typename T>
std::shared_ptr<ONNX_NAMESPACE::TensorProto> MakeTensorProto(const std::string &                  name,
                                                             ONNX_NAMESPACE::TensorProto_DataType elem_type,
                                                             const std::vector<int64_t> &         dims,
                                                             const std::vector<T> &               values) {
    auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    proto->set_name(name);
    proto->set_data_type(elem_type);
    for (int64_t d : dims) {
        proto->add_dims(d);
    }
    if (!values.empty()) {
        proto->set_raw_data(values.data(), values.size() * sizeof(T));
    }
    return proto;
}

template <typename T>
void AttachConstantInit(framework::SpineGraph &              graph,
                        const std::string &                  name,
                        ONNX_NAMESPACE::TensorProto_DataType elem_type,
                        const std::vector<int64_t> &         dims,
                        const std::vector<T> &               values) {
    graph.AddInitializerData(MakeTensorProto(name, elem_type, dims, values), /*is_constant=*/true);
}

std::vector<int64_t> Int64ArrayAttr(const pir::Operation * op, const char * name) {
    std::vector<int64_t> values;
    const auto           arr = op->attribute<pir::ArrayAttribute>(name);
    for (const auto item : arr.AsVector()) {
        values.push_back(item.dyn_cast<pir::Int64Attribute>().data());
    }
    return values;
}

std::vector<int32_t> Int32ArrayAttr(const pir::Operation * op, const char * name) {
    std::vector<int32_t> values;
    const auto           arr = op->attribute<pir::ArrayAttribute>(name);
    for (const auto item : arr.AsVector()) {
        values.push_back(item.dyn_cast<pir::Int32Attribute>().data());
    }
    return values;
}

std::vector<std::string> BlockOpNames(const pir::Program & program) {
    std::vector<std::string> names;
    for (const auto & op : *program.block()) {
        names.push_back(op.name());
    }
    return names;
}

}  // namespace

TEST(SpineGraphImporterDispatch, LookupPdOpCoversAllMappingsAndRejectsUnknown) {
    const std::vector<std::pair<std::string, std::string>> expected{
        // Binary
        { "Add",                                "pd_op.add"                        },
        { "Sub",                                "pd_op.subtract"                   },
        { "Mul",                                "pd_op.multiply"                   },
        { "Div",                                "pd_op.divide"                     },
        { "Mod",                                "pd_op.mod"                        },
        { "Pow",                                "pd_op.pow"                        },
        { "Sum",                                "pd_op.sum_n"                      },
        { "Mean",                               "pd_op.mean_n"                     },
        { "Max",                                "pd_op.max_n"                      },
        { "Min",                                "pd_op.min_n"                      },
        { "PRelu",                              "pd_op.prelu"                      },
        { "SwiGLU",                             "pd_op.swiglu"                     },
        { "GeGLU",                              "pd_op.geglu"                      },
        // Unary
        { "Relu",                               "pd_op.relu"                       },
        { "Sigmoid",                            "pd_op.sigmoid"                    },
        { "Tanh",                               "pd_op.tanh"                       },
        { "Exp",                                "pd_op.exp"                        },
        { "Expm1",                              "pd_op.expm1"                      },
        { "Log",                                "pd_op.log"                        },
        { "Log1p",                              "pd_op.log1p"                      },
        { "RSqrt",                              "pd_op.rsqrt"                      },
        { "Sqrt",                               "pd_op.sqrt"                       },
        { "Abs",                                "pd_op.abs"                        },
        { "Neg",                                "pd_op.neg"                        },
        { "Reciprocal",                         "pd_op.reciprocal"                 },
        { "Sin",                                "pd_op.sin"                        },
        { "Cos",                                "pd_op.cos"                        },
        { "Tan",                                "pd_op.tan"                        },
        { "Sinh",                               "pd_op.sinh"                       },
        { "Cosh",                               "pd_op.cosh"                       },
        { "Erf",                                "pd_op.erf"                        },
        { "Floor",                              "pd_op.floor"                      },
        { "Ceil",                               "pd_op.ceil"                       },
        { "Round",                              "pd_op.round"                      },
        { "Sign",                               "pd_op.sign"                       },
        { "Mish",                               "pd_op.mish"                       },
        { "Shrink",                             "pd_op.shrink"                     },
        { "ThresholdedRelu",                    "pd_op.thresholded_relu"           },
        { "Clip",                               "pd_op.clip"                       },
        { "Gelu",                               "pd_op.gelu"                       },
        { "LeakyRelu",                          "pd_op.leaky_relu"                 },
        { "Swish",                              "pd_op.swish"                      },
        { "HardSigmoid",                        "pd_op.hard_sigmoid"               },
        { "HardSwish",                          "pd_op.hard_swish"                 },
        { "Elu",                                "pd_op.elu"                        },
        { "Celu",                               "pd_op.celu"                       },
        { "Selu",                               "pd_op.selu"                       },
        { "Softplus",                           "pd_op.softplus"                   },
        { "Softsign",                           "pd_op.softsign"                   },
        { "Softmax",                            "pd_op.softmax"                    },
        { "LogSoftmax",                         "pd_op.log_softmax"                },
        { "IsNaN",                              "pd_op.is_nan"                     },
        // Reduce
        { "ReduceMean",                         "pd_op.mean"                       },
        { "ReduceL2",                           "pd_op.reduce_l2"                  },
        { "ReduceSum",                          "pd_op.sum"                        },
        { "ReduceMax",                          "pd_op.max"                        },
        { "ArgMax",                             "pd_op.argmax"                     },
        { "ArgMin",                             "pd_op.argmin"                     },
        // Compare
        { "Equal",                              "pd_op.equal"                      },
        { "Greater",                            "pd_op.greater_than"               },
        { "GreaterOrEqual",                     "pd_op.greater_equal"              },
        { "Less",                               "pd_op.less_than"                  },
        { "LessOrEqual",                        "pd_op.less_equal"                 },
        { "Where",                              "pd_op.where"                      },
        // Logical & Bitwise
        { "Not",                                "pd_op.logical_not"                },
        { "And",                                "pd_op.logical_and"                },
        { "Or",                                 "pd_op.logical_or"                 },
        { "Xor",                                "pd_op.logical_xor"                },
        { "BitwiseNot",                         "pd_op.bitwise_not"                },
        { "BitwiseAnd",                         "pd_op.bitwise_and"                },
        { "BitwiseOr",                          "pd_op.bitwise_or"                 },
        { "BitwiseXor",                         "pd_op.bitwise_xor"                },
        { "BitShift",                           "pd_op.bitwise_left_shift"         },
        // Normalization
        { "LayerNormalization",                 "pd_op.layer_norm"                 },
        { "RMSNormalization",                   "pd_op.rms_norm"                   },
        { "SimplifiedLayerNormalization",       "pd_op.simplified_layer_norm"      },
        { "SkipSimplifiedLayerNormalization",   "pd_op.skip_simplified_layer_norm" },
        { "BatchNormalization",                 "pd_op.batch_norm"                 },
        { "GroupNormalization",                 "pd_op.group_norm"                 },
        { "InstanceNormalization",              "pd_op.instance_norm"              },
        // MatMul / Gemm / Conv
        { "MatMul",                             "pd_op.matmul"                     },
        { "Einsum",                             "pd_op.einsum"                     },
        { "MatMulInteger",                      "pd_op.matmul_integer"             },
        { "LSTM",                               "pd_op.lstm_recurrence"            },
        { "DynamicQuantizeLSTM",                "pd_op.lstm_recurrence"            },
        { "DynamicQuantizeMatMul",              "pd_op.matmul"                     },
        { "Gemm",                               "pd_op.matmul"                     },
        { "BatchGemm",                          "pd_op.matmul"                     },
        { "Conv",                               "pd_op.conv2d"                     },
        { "ConvTranspose",                      "pd_op.conv2d_transpose"           },
        // Pooling
        { "MaxPool",                            "pd_op.pool2d_max"                 },
        { "AveragePool",                        "pd_op.pool2d_avg"                 },
        { "GlobalMaxPool",                      "pd_op.poolnd_global_max"          },
        { "GlobalAveragePool",                  "pd_op.poolnd_global_avg"          },
        // Tensor
        { "Shape",                              "pd_op.shape64"                    },
        { "Cast",                               "pd_op.cast"                       },
        { "Concat",                             "pd_op.concat"                     },
        { "Split",                              "pd_op.split"                      },
        { "Transpose",                          "pd_op.transpose"                  },
        { "Reshape",                            "pd_op.reshape"                    },
        { "Flatten",                            "pd_op.flatten"                    },
        { "Unsqueeze",                          "pd_op.unsqueeze"                  },
        { "Squeeze",                            "pd_op.squeeze"                    },
        { "Identity",                           "pd_op.assign"                     },
        { "Gather",                             "pd_op.gather"                     },
        { "GatherElements",                     "pd_op.gather_elements"            },
        { "ConstantOfShape",                    "pd_op.assign_value"               },
        { "GatherND",                           "pd_op.gather_nd"                  },
        { "ScatterND",                          "pd_op.scatter_nd"                 },
        { "Slice",                              "pd_op.slice"                      },
        { "Pad",                                "pd_op.pad"                        },
        { "Tile",                               "pd_op.tile"                       },
        { "Expand",                             "pd_op.tile"                       },
        { "GridSample",                         "pd_op.grid_sample"                },
        { "DeformConv",                         "pd_op.deform_conv2d"              },
        { "DepthToSpace",                       "pd_op.depth_to_space"             },
        { "Resize",                             "pd_op.resize2d"                   },
        // Quantize / Dequantize
        { "QuantizeLinear",                     "pd_op.quantize_linear"            },
        { "DequantizeLinear",                   "pd_op.dequantize_linear"          },
        { "DynamicQuantizeLinear",              "pd_op.dynamic_quantize_linear"    },
        // Custom
        { "RotaryEmbedding",                    "pd_op.rotary_embedding"           },
        { "Attention",                          "pd_op.attention"                  },
        { "spacemit_functions.WindowPartition", "pd_op.window_partition"           },
        { "spacemit_functions.WindowReverse",   "pd_op.window_reverse"             },
        { "spacemit_functions.YoloDecode",      "pd_op.yolo_decode"                },
    };
    ASSERT_EQ(expected.size(), 125U);
    for (const auto & [source, target] : expected) {
        SCOPED_TRACE(source);
        const std::string * first  = fe::SpineGraphImporter::LookupPdOp(source);
        const std::string * second = fe::SpineGraphImporter::LookupPdOp(source);
        ASSERT_NE(first, nullptr);
        EXPECT_EQ(first, second);
        EXPECT_EQ(*first, target);
    }
    for (const std::string & unknown : { "", "UnknownOp", "YoloDecode", "pd_op.add" }) {
        EXPECT_EQ(fe::SpineGraphImporter::LookupPdOp(unknown), nullptr);
    }

    SpineGraphTestBuilder b("unsupported_op");
    b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
    b.AddNode("bad", "NonExistentOp", { "x" }, { "y" });
    auto graph = b.Build();
    EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
}

TEST(SpineGraphImporterDispatch, Stage1DynamicTargetResolutionAndErrors) {
    // BitShift resolves direction -> left/right shift and erases "direction".
    for (const auto & [dir, expected_op] : std::vector<std::pair<std::string, std::string>>{
             { "LEFT",  "pd_op.bitwise_left_shift"  },
             { "RIGHT", "pd_op.bitwise_right_shift" }
    }) {
        SCOPED_TRACE(dir);
        SpineGraphTestBuilder b("bitshift");
        b.AddInput("a", { 2, 3 }, core::dtype::kUInt8);
        b.AddInput("s", { 2, 3 }, core::dtype::kUInt8);
        b.AddOutput("y", { 2, 3 }, core::dtype::kUInt8);
        auto & n = b.AddNode("bs", "BitShift", { "a", "s" }, { "y" });
        n.SetSinceVersion(11);
        n.AddAttribute("direction", dir);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), expected_op);
        EXPECT_FALSE(op->HasAttribute("direction"));
    }
    {
        SpineGraphTestBuilder b("bad_bitshift");
        b.AddInput("a", { 2, 3 }, core::dtype::kUInt8);
        b.AddInput("s", { 2, 3 }, core::dtype::kUInt8);
        b.AddOutput("y", { 2, 3 }, core::dtype::kUInt8);
        auto & n = b.AddNode("bs", "BitShift", { "a", "s" }, { "y" });
        n.SetSinceVersion(11);
        n.AddAttribute("direction", "UP");
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::runtime_error);
    }

    // Conv resolves rank 3/4/5 -> conv1d/2d/3d and rejects rank 2.
    for (int spatial : { 1, 2, 3 }) {
        SpineDims x_dims(spatial + 2, 4);
        SpineDims w_dims(spatial + 2, 1);
        x_dims[0]           = 1;
        x_dims[spatial + 1] = 2;
        w_dims[0]           = 3;
        w_dims[1]           = 2;
        SpineDims y_dims    = x_dims;
        y_dims[spatial + 1] = 3;
        SpineGraphTestBuilder b("conv_rank");
        b.AddInput("x", x_dims, core::dtype::kFloat32);
        b.AddInitializer("w", w_dims, core::dtype::kFloat32);
        b.AddOutput("y", y_dims, core::dtype::kFloat32);
        b.AddNode("c", "Conv", { "x", "w" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.conv" + std::to_string(spatial) + "d");
        EXPECT_EQ(op->num_operands(), 9U);
        EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), spatial == 1 ? "NWC" :
                                                                              spatial == 2 ? "NHWC" :
                                                                                             "NDHWC");
        EXPECT_EQ(op->attribute<pir::StrAttribute>("weight_format").AsString(), spatial == 1 ? "OIW" :
                                                                                spatial == 2 ? "OIHW" :
                                                                                               "OIDHW");
    }
    {
        SpineGraphTestBuilder b("bad_conv_rank");
        b.AddInput("x", { 1, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 4, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 4 }, core::dtype::kFloat32);
        b.AddNode("c", "Conv", { "x", "w" }, { "y" });
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }

    // ConvTranspose resolves rank 3/4/5 and rejects invalid rank.
    for (int spatial : { 1, 2, 3 }) {
        SpineDims x_dims(spatial + 2, 4);
        SpineDims w_dims(spatial + 2, 1);
        x_dims[0]           = 1;
        x_dims[spatial + 1] = 2;
        w_dims[0]           = 2;
        w_dims[1]           = 3;
        SpineDims y_dims    = x_dims;
        y_dims[spatial + 1] = 3;
        SpineGraphTestBuilder b("convt_rank");
        b.AddInput("x", x_dims, core::dtype::kFloat32);
        b.AddInitializer("w", w_dims, core::dtype::kFloat32);
        b.AddOutput("y", y_dims, core::dtype::kFloat32);
        auto & n     = b.AddNode("ct", "ConvTranspose", { "x", "w" }, { "y" });
        n.OpDomain() = framework::kMSInternalNHWCDomain;
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.conv" + std::to_string(spatial) + "d_transpose");
        EXPECT_EQ(op->num_operands(), 9U);
        EXPECT_EQ(op->attribute<pir::StrAttribute>("weight_format").AsString(), spatial == 1 ? "IOW" :
                                                                                spatial == 2 ? "IOHW" :
                                                                                               "IODHW");
    }
    {
        SpineGraphTestBuilder b("bad_convt_rank");
        b.AddInput("x", { 1, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 4, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 4 }, core::dtype::kFloat32);
        b.AddNode("ct", "ConvTranspose", { "x", "w" }, { "y" });
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }
}

TEST(SpineGraphImporterDispatch, Stage2AttributeNormalizationAndOperandPolicies) {
    // HardSigmoid defaults + rename + erase.
    {
        SpineGraphTestBuilder b("hardsigmoid");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("hs", "HardSigmoid", { "x" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.hard_sigmoid");
        EXPECT_FLOAT_EQ(op->attribute<pir::FloatAttribute>("slope").data(), 0.2f);
        EXPECT_FLOAT_EQ(op->attribute<pir::FloatAttribute>("offset").data(), 0.5f);
        EXPECT_FALSE(op->HasAttribute("alpha"));
        EXPECT_FALSE(op->HasAttribute("beta"));
    }

    // LeakyRelu / Swish / Selu / HardSwish.
    {
        SpineGraphTestBuilder b("activations");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("t1", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("t2", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("t3", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("lr", "LeakyRelu", { "x" }, { "t1" });
        b.AddNode("sw", "Swish", { "t1" }, { "t2" });
        b.AddNode("se", "Selu", { "t2" }, { "t3" });
        auto & hsw = b.AddNode("hsw", "HardSwish", { "t3" }, { "y" });
        hsw.AddAttribute("alpha", 0.2f);
        hsw.AddAttribute("beta", 0.5f);
        auto   graph  = b.Build();
        auto   ir     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * hsw_op = ir.outputs[0].defining_op();
        auto * se_op  = hsw_op->operand_source(0).defining_op();
        auto * sw_op  = se_op->operand_source(0).defining_op();
        auto * lr_op  = sw_op->operand_source(0).defining_op();
        EXPECT_FLOAT_EQ(lr_op->attribute<pir::FloatAttribute>("negative_slope").data(), 0.01f);
        EXPECT_FALSE(lr_op->HasAttribute("alpha"));
        EXPECT_FLOAT_EQ(sw_op->attribute<pir::FloatAttribute>("beta").data(), 1.0f);
        EXPECT_FALSE(sw_op->HasAttribute("alpha"));
        EXPECT_FLOAT_EQ(se_op->attribute<pir::FloatAttribute>("scale").data(), 1.0507f);
        EXPECT_FALSE(se_op->HasAttribute("gamma"));
        EXPECT_FALSE(hsw_op->HasAttribute("alpha"));
        EXPECT_FALSE(hsw_op->HasAttribute("beta"));
    }

    // Cast validates `to` vs output dtype and publishes DataTypeAttribute.
    {
        SpineGraphTestBuilder b("cast_ok");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kInt64);
        b.AddNode("c", "Cast", { "x" }, { "y" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::INT64));
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data(), phi::DataType::INT64);
        EXPECT_FALSE(op->HasAttribute("to"));
    }
    {
        SpineGraphTestBuilder b("cast_mismatch");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kInt64);
        b.AddNode("cast_bad", "Cast", { "x" }, { "y" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::FLOAT16));
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }

    // PRelu rejects expanding slope; Gemm rejects non-rank-2 B; MatMul converts transA/transB to Bool.
    {
        SpineGraphTestBuilder b("prelu_bad");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddInput("s", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("p", "PRelu", { "x", "s" }, { "y" });
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }
    {
        SpineGraphTestBuilder b("gemm_ok_and_bad");
        b.AddInput("a", { 2, 3 }, core::dtype::kFloat32);
        b.AddInput("b", { 4, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        auto & g = b.AddNode("g", "Gemm", { "a", "b" }, { "y" });
        g.AddAttribute("transB", 1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.matmul");
        EXPECT_FALSE(op->attribute<pir::BoolAttribute>("transA").data());
        EXPECT_TRUE(op->attribute<pir::BoolAttribute>("transB").data());
        EXPECT_EQ(op->num_operands(), 9U);
    }
    {
        SpineGraphTestBuilder b("gemm_rank3_b");
        b.AddInput("a", { 2, 3 }, core::dtype::kFloat32);
        b.AddInput("b", { 1, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        b.AddNode("g", "Gemm", { "a", "b" }, { "y" });
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }

    // Conv data_format: standard domain respects explicit NCHW; kMSInternalNHWCDomain forces NHWC.
    for (bool nhwc_domain : { false, true }) {
        SpineGraphTestBuilder b("conv_layout");
        b.AddInput("x", { 1, 2, 4, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 3, 2, 1, 1 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 4, 4 }, core::dtype::kFloat32);
        auto & c = b.AddNode("c", "Conv", { "x", "w" }, { "y" });
        if (nhwc_domain) {
            c.OpDomain() = framework::kMSInternalNHWCDomain;
        }
        c.AddAttribute("data_format", "NCHW");
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->attribute<pir::StrAttribute>("data_format").AsString(), nhwc_domain ? "NHWC" : "NCHW");
    }

    // Pad preserves signed negative zero bits and collects only operand 0 (kFirstOnly).
    {
        SpineGraphTestBuilder b("pad_neg_zero");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddInitializer("pads", { 4 }, core::dtype::kInt64);
        b.AddInitializer("val", {}, core::dtype::kFloat32);
        b.AddOutput("y", { 4, 5 }, core::dtype::kFloat32);
        auto & n = b.AddNode("p", "Pad", { "x", "pads", "val" }, { "y" });
        n.SetSinceVersion(11);
        auto graph = b.Build();
        AttachConstantInit<int64_t>(*graph, "pads", ONNX_NAMESPACE::TensorProto::INT64, { 4 }, { 1, 1, 1, 1 });
        AttachConstantInit<float>(*graph, "val", ONNX_NAMESPACE::TensorProto::FLOAT, {}, { -0.0f });
        auto   ir = fe::SpineGraphImporter::Import(*graph);
        auto * op = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.pad");
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int32ArrayAttr(op, "paddings"), (std::vector<int32_t>{ 1, 1, 1, 1 }));
        uint32_t    expected_bits = 0;
        const float neg_zero      = -0.0f;
        std::memcpy(&expected_bits, &neg_zero, sizeof(expected_bits));
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("pad_value_bits").data(), static_cast<int64_t>(expected_bits));
    }

    // Tile & Expand both map to pd_op.tile with repeat_times and only 1 operand (kFirstOnly).
    {
        SpineGraphTestBuilder b("tile_to_tile");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddInitializer("repeats", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 4, 9 }, core::dtype::kFloat32);
        b.AddNode("t", "Tile", { "x", "repeats" }, { "y" }).SetSinceVersion(13);
        auto graph = b.Build();
        AttachConstantInit<int64_t>(*graph, "repeats", ONNX_NAMESPACE::TensorProto::INT64, { 2 }, { 2, 3 });
        auto   ir = fe::SpineGraphImporter::Import(*graph);
        auto * op = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.tile");
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "repeat_times"), (std::vector<int64_t>{ 2, 3 }));
    }
    {
        SpineGraphTestBuilder b("expand_to_tile");
        b.AddInput("x", { 1, 3 }, core::dtype::kFloat32);
        b.AddInitializer("shape", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("e", "Expand", { "x", "shape" }, { "y" }).SetSinceVersion(13);
        auto graph = b.Build();
        AttachConstantInit<int64_t>(*graph, "shape", ONNX_NAMESPACE::TensorProto::INT64, { 2 }, { 2, 3 });
        auto   ir = fe::SpineGraphImporter::Import(*graph);
        auto * op = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.tile");
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "repeat_times"), (std::vector<int64_t>{ 2, 1 }));
    }

    // ArgMax / ArgMin and DynamicQuantizeLinear attribute normalization.
    {
        SpineGraphTestBuilder b("argmax_and_dynq");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("idx", { 2 }, core::dtype::kInt64);
        auto & am = b.AddNode("am", "ArgMax", { "x" }, { "idx" });
        am.SetSinceVersion(13);
        am.AddAttribute("axis", 1);
        am.AddAttribute("keepdims", 0);
        am.AddAttribute("select_last_index", 1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.argmax");
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("axis").data(), 1);
        EXPECT_FALSE(op->attribute<pir::BoolAttribute>("keepdims").data());
        EXPECT_TRUE(op->attribute<pir::BoolAttribute>("select_last_index").data());
        EXPECT_FALSE(op->attribute<pir::BoolAttribute>("flatten").data());
        EXPECT_EQ(op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data(), phi::DataType::INT64);
    }
    {
        SpineGraphTestBuilder b("dynq_linear");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("q", { 2, 3 }, core::dtype::kUInt8);
        b.AddOutput("s", {}, core::dtype::kFloat32);
        b.AddOutput("z", {}, core::dtype::kUInt8);
        b.AddNode("dq", "DynamicQuantizeLinear", { "x" }, { "q", "s", "z" }).SetSinceVersion(11);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.dynamic_quantize_linear");
        EXPECT_EQ(op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data(), phi::DataType::UINT8);
    }
}

TEST(SpineGraphImporterDispatch, Stage3OperandDropAndConstantOfShapeDirectEmitter) {
    // Reshape with pre-folded "shape" attr drops slot 1 without even looking it up in value_map.
    {
        SpineGraphTestBuilder b("reshape_folded_attr");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("unmapped_shape", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 3, 2 }, core::dtype::kFloat32);
        b.AddNode("r", "Reshape", { "x", "unmapped_shape" }, { "y" }).AddAttribute("shape", SpineDims{ 3, 2 });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.reshape");
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "shape"), (std::vector<int64_t>{ 3, 2 }));
    }

    // Reshape with initializer slot 1 folds into attr in Stage 4; runtime slot 1 stays operand.
    {
        SpineGraphTestBuilder b("reshape_init_fold");
        InitializerData       data;
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "s", { 3, 2 });
        b.AddOutput("y", { 3, 2 }, core::dtype::kFloat32);
        b.AddNode("r", "Reshape", { "x", "s" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "shape"), (std::vector<int64_t>{ 3, 2 }));
    }
    {
        SpineGraphTestBuilder b("reshape_runtime");
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        b.AddInput("s", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 3, 2 }, core::dtype::kFloat32);
        b.AddNode("r", "Reshape", { "x", "s" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->num_operands(), 2U);
        EXPECT_FALSE(op->HasAttribute("shape"));
    }

    // Squeeze renames axes -> axis in Stage 2 and drops slot 1 in Stage 3 without value_map lookup.
    {
        SpineGraphTestBuilder b("squeeze_attr");
        b.AddInput("x", { 2, 1, 3 }, core::dtype::kFloat32);
        b.AddTensor("unmapped_axes", { 1 }, core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("sq", "Squeeze", { "x", "unmapped_axes" }, { "y" }).AddAttribute("axes", SpineDims{ 1 });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_FALSE(op->HasAttribute("axes"));
        EXPECT_EQ(Int64ArrayAttr(op, "axis"), (std::vector<int64_t>{ 1 }));
    }
    {
        SpineGraphTestBuilder b("unsqueeze_operand");
        InitializerData       data;
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "axes", { 1 });
        b.AddOutput("y", { 2, 1, 3 }, core::dtype::kFloat32);
        b.AddNode("usq", "Unsqueeze", { "x", "axes" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "axis"), (std::vector<int64_t>{ 1 }));
    }

    // ConstantOfShape uses OperandPolicy::kNone and emits pd_op.assign_value with 0 operands.
    {
        SpineGraphTestBuilder b("constant_of_shape");
        b.AddInitializer("shape", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto & n = b.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        n.SetSinceVersion(9);
        auto graph = b.Build();
        AttachConstantInit<int64_t>(*graph, "shape", ONNX_NAMESPACE::TensorProto::INT64, { 2 }, { 2, 3 });
        auto   ir = fe::SpineGraphImporter::Import(*graph);
        auto * op = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.assign_value");
        EXPECT_EQ(op->num_operands(), 0U);
        EXPECT_EQ(Int64ArrayAttr(op, "shape"), (std::vector<int64_t>{ 2, 3 }));
        EXPECT_EQ(op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data(), phi::DataType::FLOAT32);
    }
    // ConstantOfShape skips value_map lookup (kNone) and reports ResolveConstantOfShape's error directly.
    {
        SpineGraphTestBuilder b("constant_of_shape_unmapped");
        b.AddTensor("unmapped_shape", { 2 }, core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("cos_bad", "ConstantOfShape", { "unmapped_shape" }, { "y" }).SetSinceVersion(9);
        auto graph = b.Build();
        try {
            (void) fe::SpineGraphImporter::ImportForAnalysis(*graph);
            FAIL() << "Expected ConstantOfShape to throw";
        } catch (const std::runtime_error & err) {
            EXPECT_NE(std::string(err.what()).find("ConstantOfShape"), std::string::npos);
        }
    }
}

TEST(SpineGraphImporterDispatch, Stage4NoopReductionsAndDirectEmitters) {
    // ReduceSum & ReduceL2 with empty axes + noop_with_empty_axes=1 switch op_name/op_info & clear attrs.
    for (const auto & [onnx_op, noop_pd] : std::vector<std::pair<std::string, std::string>>{
             { "ReduceSum", "pd_op.copy" },
             { "ReduceL2",  "pd_op.abs"  }
    }) {
        SCOPED_TRACE(onnx_op);
        SpineGraphTestBuilder b("reduce_noop");
        InitializerData       data;
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "axes", {});
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto & n = b.AddNode("r", onnx_op, { "x", "axes" }, { "y" });
        n.SetSinceVersion(18);
        n.AddAttribute("noop_with_empty_axes", 1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), noop_pd);
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_TRUE(op->attributes().empty());
    }

    // Shape: full vs sliced range.
    {
        SpineGraphTestBuilder b("shape_sliced");
        b.AddInput("x", { 2, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2 }, core::dtype::kInt64);
        auto & n = b.AddNode("sh", "Shape", { "x" }, { "y" });
        n.SetSinceVersion(15);
        n.AddAttribute("start", 1);
        n.AddAttribute("end", 3);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.shape64", "pd_op.slice" }));
    }

    // Gather scalar index + out-of-bounds constant index error.
    {
        SpineGraphTestBuilder b("gather_scalar");
        InitializerData       data;
        b.AddInput("x", { 4, 3 }, core::dtype::kFloat32);
        b.AddInitializer("idx", {}, core::dtype::kInt64);
        data["idx"] = Bytes<int64_t>({ 2 });
        b.AddOutput("y", { 3 }, core::dtype::kFloat32);
        b.AddNode("g", "Gather", { "x", "idx" }, { "y" }).AddAttribute("axis", 0);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.gather");
        EXPECT_TRUE(op->attribute<pir::BoolAttribute>("index_is_scalar").data());
    }
    {
        SpineGraphTestBuilder b("gather_oob");
        InitializerData       data;
        b.AddInput("x", { 4, 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "idx", { 4 });
        b.AddOutput("y", { 1, 3 }, core::dtype::kFloat32);
        b.AddNode("g", "Gather", { "x", "idx" }, { "y" }).AddAttribute("axis", 0);
        auto graph = b.Build();
        EXPECT_THROW(fe::SpineGraphImporter::ImportForAnalysis(*graph, data), std::invalid_argument);
    }

    // DeformConv preserves SetSource on both inner deform_conv2d and trailing transpose.
    {
        SpineGraphTestBuilder b("deform_conv_source");
        b.AddInput("x", { 1, 2, 4, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 3, 2, 3, 3 }, core::dtype::kFloat32);
        b.AddInput("off", { 1, 18, 2, 2 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 2, 2 }, core::dtype::kFloat32);
        auto & n = b.AddNode("dconv_node", "DeformConv", { "x", "w", "off" }, { "y" });
        n.SetSinceVersion(19);
        n.AddAttribute("kernel_shape", SpineDims{ 3, 3 });
        auto graph = b.Build();
        AttachConstantInit<float>(*graph, "w", ONNX_NAMESPACE::TensorProto::FLOAT, { 3, 2, 3, 3 },
                                  std::vector<float>(54, 0.5f));
        auto ir = fe::SpineGraphImporter::Import(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.transpose", "pd_op.transpose",
                                                                        "pd_op.deform_conv2d", "pd_op.transpose" }));
        auto dconvs = FindOps(*ir.program, "pd_op.deform_conv2d");
        ASSERT_EQ(dconvs.size(), 1U);
        ASSERT_NE(pir::SourceOf(*dconvs[0]), nullptr);
        EXPECT_EQ(pir::SourceOf(*dconvs[0])->Name(), "dconv_node");
        auto * out_op = ir.outputs[0].defining_op();
        ASSERT_NE(pir::SourceOf(*out_op), nullptr);
        EXPECT_EQ(pir::SourceOf(*out_op)->Name(), "dconv_node");
    }

    // DynamicQuantizeMatMul lowers LHS/RHS and falls through to 9-slot pd_op.matmul.
    {
        SpineGraphTestBuilder b("dqmatmul_import");
        InitializerData       data;
        b.AddInput("a", { 2, 4 }, core::dtype::kFloat32);
        b.AddInitializer("b", { 4, 3 }, core::dtype::kInt8);
        b.AddInitializer("bs", { 3 }, core::dtype::kFloat32);
        b.AddInitializer("bz", { 3 }, core::dtype::kInt8);
        data["b"]  = Bytes<int8_t>(std::vector<int8_t>(12, 1));
        data["bs"] = Bytes<float>({ 0.1f, 0.2f, 0.3f });
        data["bz"] = Bytes<int8_t>({ 0, 0, 0 });
        b.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
        auto & n     = b.AddNode("dqmm", "DynamicQuantizeMatMul", { "a", "b", "bs", "bz" }, { "y" });
        n.OpDomain() = framework::kMSDomain;
        n.SetSinceVersion(1);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        EXPECT_EQ(BlockOpNames(*ir.program),
                  (std::vector<std::string>{ "pd_op.dynamic_quantize_linear", "pd_op.dequantize_linear",
                                             "pd_op.dequantize_linear", "pd_op.matmul" }));
        auto * mm = ir.outputs[0].defining_op();
        EXPECT_EQ(mm->num_operands(), 9U);
        EXPECT_EQ(mm->attribute<pir::StrAttribute>("precision").AsString(), "float");
    }

    // YoloDecode custom-domain direct lowering vs literal op-type fallback without spacemit_functions domain.
    {
        SpineGraphTestBuilder b("yolo_decode_import");
        InitializerData       data;
        b.AddInput("raw", { 1, 9, 2 }, core::dtype::kFloat16);
        b.AddInitializer("proj", { 2 }, core::dtype::kFloat32);
        data["proj"] = Bytes<float>({ 1.f, 3.f });
        b.AddInput("left", { 1, 2, 2 }, core::dtype::kFloat32);
        b.AddInput("right", { 1, 2, 2 }, core::dtype::kFloat32);
        b.AddInput("scale", { 1, 2 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 5, 2 }, core::dtype::kFloat16);
        auto & n     = b.AddNode("yd", "YoloDecode", { "raw", "proj", "left", "right", "scale" }, { "y" });
        n.OpDomain() = "spacemit_functions";
        n.SetSinceVersion(1);
        n.AddAttribute("num_class", 1);
        n.AddAttribute("reg_max", 2);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.yolo_decode");
        EXPECT_EQ(op->num_operands(), 6U);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("classnum").data(), 1);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("gridnum").data(), 4);
    }
    {
        SpineGraphTestBuilder b("yolo_decode_literal_optype");
        b.AddInput("raw", { 1, 9, 2 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 5, 2 }, core::dtype::kFloat32);
        b.AddNode("yd_raw", "spacemit_functions.YoloDecode", { "raw" }, { "y" });
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.yolo_decode");
        EXPECT_EQ(op->num_operands(), 1U);
    }

    // Split, Slice, GatherElements, GridSample, DepthToSpace, MatMulInteger in Stage 4.
    {
        SpineGraphTestBuilder b("split_sections_fold");
        InitializerData       data;
        b.AddInput("x", { 2, 5 }, core::dtype::kFloat32);
        AddI64Init(b, data, "sec", { 2, 3 });
        b.AddOutput("y0", { 2, 2 }, core::dtype::kFloat32);
        b.AddOutput("y1", { 2, 3 }, core::dtype::kFloat32);
        b.AddNode("sp", "Split", { "x", "sec" }, { "y0", "y1" }).AddAttribute("axis", 1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.split");
        EXPECT_EQ(op->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(op, "split"), (std::vector<int64_t>{ 2, 3 }));
    }
    {
        SpineGraphTestBuilder b("slice_pos_and_neg_step");
        InitializerData       data;
        b.AddInput("x", { 6 }, core::dtype::kFloat32);
        AddI64Init(b, data, "s1", { -3 });
        AddI64Init(b, data, "e1", { 100 });
        AddI64Init(b, data, "a1", { 0 });
        AddI64Init(b, data, "st1", { 1 });
        b.AddTensor("t", { 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "s2", { 2 });
        AddI64Init(b, data, "e2", { -100 });
        AddI64Init(b, data, "a2", { 0 });
        AddI64Init(b, data, "st2", { -1 });
        b.AddOutput("y", { 3 }, core::dtype::kFloat32);
        b.AddNode("sl1", "Slice", { "x", "s1", "e1", "a1", "st1" }, { "t" }).SetSinceVersion(13);
        b.AddNode("sl2", "Slice", { "t", "s2", "e2", "a2", "st2" }, { "y" }).SetSinceVersion(13);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * sl2   = ir.outputs[0].defining_op();
        auto * sl1   = sl2->operand_source(0).defining_op();
        EXPECT_EQ(sl1->num_operands(), 1U);
        EXPECT_EQ(Int64ArrayAttr(sl1, "starts"), (std::vector<int64_t>{ 3 }));
        EXPECT_EQ(Int64ArrayAttr(sl1, "ends"), (std::vector<int64_t>{ 6 }));
        EXPECT_EQ(Int64ArrayAttr(sl1, "strides"), (std::vector<int64_t>{ 1 }));
        EXPECT_FALSE(sl1->HasAttribute("steps"));
        // Negative step keeps raw sentinel end bound.
        EXPECT_EQ(Int64ArrayAttr(sl2, "ends"), (std::vector<int64_t>{ -100 }));
        EXPECT_EQ(Int64ArrayAttr(sl2, "strides"), (std::vector<int64_t>{ -1 }));
    }
    {
        SpineGraphTestBuilder b("gather_elements_and_mmint");
        InitializerData       data;
        b.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddI64Init(b, data, "idx", { 0, 1, 0 });
        b.AddOutput("ge_y", { 1, 3 }, core::dtype::kFloat32);
        b.AddInput("a", { 2, 4 }, core::dtype::kInt8);
        b.AddInput("b", { 4, 3 }, core::dtype::kInt8);
        b.AddOutput("mm_y", { 2, 3 }, core::dtype::kInt32);
        b.AddNode("ge", "GatherElements", { "x", "idx" }, { "ge_y" });
        b.AddNode("mmi", "MatMulInteger", { "a", "b" }, { "mm_y" }).SetSinceVersion(10);
        // Set idx shape to [1, 3] for GatherElements rank match.
        auto graph = b.Build();
        graph->GetSpineTensor("idx")->SetDim({ 1, 3 });
        auto   ir  = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * ge  = ir.outputs[0].defining_op();
        auto * mmi = ir.outputs[1].defining_op();
        EXPECT_EQ(ge->name(), "pd_op.gather_elements");
        EXPECT_EQ(ge->attribute<pir::Int64Attribute>("axis").data(), 0);
        EXPECT_EQ(mmi->name(), "pd_op.matmul_integer");
        EXPECT_EQ(mmi->num_operands(), 4U);
        EXPECT_FALSE(mmi->operand_source(2));
        EXPECT_FALSE(mmi->operand_source(3));
    }
    {
        SpineGraphTestBuilder b("gridsample_and_d2s");
        b.AddInput("x", { 1, 4, 2, 2 }, core::dtype::kFloat32);
        b.AddInput("grid", { 1, 2, 2, 2 }, core::dtype::kFloat32);
        b.AddTensor("gs_out", { 1, 4, 2, 2 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 1, 4, 4 }, core::dtype::kFloat32);
        b.AddNode("gs", "GridSample", { "x", "grid" }, { "gs_out" }).SetSinceVersion(16);
        auto & d2s = b.AddNode("d2s", "DepthToSpace", { "gs_out" }, { "y" });
        d2s.SetSinceVersion(13);
        d2s.AddAttribute("blocksize", 2);
        auto   graph  = b.Build();
        auto   ir     = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * d2s_op = ir.outputs[0].defining_op();
        auto * gs_op  = d2s_op->operand_source(0).defining_op();
        EXPECT_EQ(gs_op->name(), "pd_op.grid_sample");
        EXPECT_EQ(gs_op->attribute<pir::StrAttribute>("data_format").AsString(), "NCHW");
        EXPECT_FALSE(gs_op->attribute<pir::BoolAttribute>("align_corners").data());
        EXPECT_EQ(d2s_op->name(), "pd_op.depth_to_space");
        EXPECT_EQ(Int64ArrayAttr(d2s_op, "out_shape"), (std::vector<int64_t>{ 1, 1, 4, 4 }));
    }

    // Pointwise/elementwise validators & attribute normalization in Stage 4.
    {
        SpineGraphTestBuilder b("stage4_elementwise");
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddInput("g", { 2, 4 }, core::dtype::kFloat32);
        b.AddTensor("t1", { 2, 4 }, core::dtype::kFloat32);
        b.AddTensor("t2", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        b.AddNode("sh", "Shrink", { "x" }, { "t1" }).SetSinceVersion(9);
        b.AddNode("tr", "ThresholdedRelu", { "t1" }, { "t2" }).SetSinceVersion(10);
        auto & sw = b.AddNode("sg", "SwiGLU", { "t2", "g" }, { "y" });
        sw.AddAttribute("alpha", 1.0f);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * sg_op = ir.outputs[0].defining_op();
        auto * tr_op = sg_op->operand_source(0).defining_op();
        auto * sh_op = tr_op->operand_source(0).defining_op();
        EXPECT_FALSE(sg_op->HasAttribute("alpha"));
        EXPECT_FLOAT_EQ(tr_op->attribute<pir::FloatAttribute>("alpha").data(), 1.0f);
        EXPECT_FLOAT_EQ(sh_op->attribute<pir::FloatAttribute>("bias").data(), 0.0f);
        EXPECT_FLOAT_EQ(sh_op->attribute<pir::FloatAttribute>("lambd").data(), 0.5f);
    }
}

TEST(SpineGraphImporterDispatch, Stage5And6NormQdqSoftmaxAndFlatten) {
    // ExtendedNormalization: SimplifiedLayerNormalization multi-output typing and GroupNorm legacy/v21 flags.
    {
        SpineGraphTestBuilder b("sln_multi_out");
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddInput("scale", { 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("inv", { 2, 1 }, core::dtype::kFloat32);
        auto & n     = b.AddNode("sln", "SimplifiedLayerNormalization", { "x", "scale" }, { "y", "inv" });
        n.OpDomain() = framework::kMSDomain;
        n.SetSinceVersion(1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.simplified_layer_norm");
        EXPECT_EQ(op->num_operands(), 6U);
        EXPECT_EQ(op->num_results(), 2U);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("output_mask").data(), 3);
    }
    for (int opset : { 18, 21 }) {
        const int64_t         affine = opset < 21 ? 2 : 4;
        SpineGraphTestBuilder b("gn_opset");
        b.AddInput("x", { 1, 4, 2, 2 }, core::dtype::kFloat32);
        b.AddInput("s", { affine }, core::dtype::kFloat32);
        b.AddInput("bi", { affine }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 4, 2, 2 }, core::dtype::kFloat32);
        auto & n = b.AddNode("gn", "GroupNormalization", { "x", "s", "bi" }, { "y" });
        n.SetSinceVersion(opset);
        n.AddAttribute("num_groups", 2);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.group_norm");
        EXPECT_EQ(op->num_operands(), 7U);
        EXPECT_FALSE(op->HasAttribute("num_groups"));
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("groups").data(), 2);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("group_affine").data(), opset < 21 ? 1 : 0);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("round_normalized").data(), opset < 21 ? 0 : 1);
    }

    // BatchNormalization: kFirstOperand result type + attribute cleanup.
    {
        SpineGraphTestBuilder b("bn");
        b.AddInput("x", { 1, 3, 4, 4 }, core::dtype::kFloat32);
        b.AddInput("s", { 3 }, core::dtype::kFloat32);
        b.AddInput("bi", { 3 }, core::dtype::kFloat32);
        b.AddInput("m", { 3 }, core::dtype::kFloat32);
        b.AddInput("v", { 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 3, 4, 4 }, core::dtype::kFloat32);
        auto & n = b.AddNode("bn", "BatchNormalization", { "x", "s", "bi", "m", "v" }, { "y" });
        n.SetSinceVersion(9);
        n.AddAttribute("training_mode", 0);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.batch_norm");
        EXPECT_FALSE(op->HasAttribute("training_mode"));
        EXPECT_EQ(op->result(0).type(), ir.inputs[0].type());
    }

    // QuantizeLinear: ONNX integer `precision` attr must be stripped before NormalizeQuantizationOperands.
    {
        SpineGraphTestBuilder b("q_opset23_precision");
        InitializerData       data;
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddInitializer("s", { 4 }, core::dtype::kFloat16);
        b.AddInitializer("z", { 4 }, core::dtype::kInt8);
        data["s"] = Bytes<uint16_t>({ 0x3c00, 0x3c00, 0x3c00, 0x3c00 });
        data["z"] = Bytes<int8_t>({ 0, 0, 0, 0 });
        b.AddOutput("y", { 2, 4 }, core::dtype::kInt8);
        auto & n = b.AddNode("q", "QuantizeLinear", { "x", "s", "z" }, { "y" });
        n.SetSinceVersion(23);
        n.AddAttribute("precision", static_cast<int>(ONNX_NAMESPACE::TensorProto::FLOAT16));
        n.AddAttribute("axis", -1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.quantize_linear");
        EXPECT_FALSE(op->HasAttribute("precision"));
        EXPECT_EQ(op->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
        EXPECT_EQ(op->attribute<pir::StrAttribute>("quantize_type").AsString(), "perchannel");
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("axis").data(), 1);
    }

    // DequantizeLinear: 2-operand implicit zero point + FP16 output vs FP32 scale preserves dtype attr.
    {
        SpineGraphTestBuilder b("dq_implicit_zp_f16");
        InitializerData       data;
        b.AddInput("x", { 2, 4 }, core::dtype::kInt8);
        b.AddInitializer("s", {}, core::dtype::kFloat32);
        data["s"] = Bytes<float>({ 0.25f });
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat16);
        b.AddNode("dq", "DequantizeLinear", { "x", "s" }, { "y" }).SetSinceVersion(19);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.dequantize_linear");
        EXPECT_EQ(op->num_operands(), 3U);
        EXPECT_TRUE(ir.tensor_data.IsInitializer(op->operand_source(2)));
        EXPECT_EQ(op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data(), phi::DataType::FLOAT16);
        EXPECT_EQ(op->attribute<pir::StrAttribute>("quantize_type").AsString(), "pertensor");
    }

    // Softmax: opset 11 non-last axis lowers to reshape->softmax->reshape; opset 11 last axis & opset 13 stay single.
    {
        SpineGraphTestBuilder b("softmax_opset11_mid");
        b.AddInput("x", { 2, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3, 4 }, core::dtype::kFloat32);
        auto & n = b.AddNode("sm", "Softmax", { "x" }, { "y" });
        n.SetSinceVersion(11);
        n.AddAttribute("axis", 1);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program),
                  (std::vector<std::string>{ "pd_op.reshape", "pd_op.softmax", "pd_op.reshape" }));
    }
    {
        SpineGraphTestBuilder b("softmax_opset13_mid");
        b.AddInput("x", { 2, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3, 4 }, core::dtype::kFloat32);
        auto & n = b.AddNode("sm", "Softmax", { "x" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("axis", 1);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.softmax" }));
        EXPECT_EQ(ir.outputs[0].defining_op()->attribute<pir::Int32Attribute>("axis").data(), 1);
    }

    // Flatten: rank 0 -> unsqueeze; axis 0 -> flatten + unsqueeze; axis 2 (rank 4) -> two flattens.
    {
        SpineGraphTestBuilder b("flatten_rank0");
        b.AddInput("x", {}, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 1 }, core::dtype::kFloat32);
        b.AddNode("fl", "Flatten", { "x" }, { "y" }).AddAttribute("axis", 0);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.unsqueeze" }));
    }
    {
        SpineGraphTestBuilder b("flatten_axis2");
        b.AddInput("x", { 2, 3, 4, 5 }, core::dtype::kFloat32);
        b.AddOutput("y", { 6, 20 }, core::dtype::kFloat32);
        b.AddNode("fl", "Flatten", { "x" }, { "y" }).AddAttribute("axis", 2);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.flatten", "pd_op.flatten" }));
    }

    // SkipSimplifiedLayerNormalization default epsilon (1e-12) + output_mask + multi-output kExtendedNorm,
    // RMSNormalization, InstanceNormalization, GlobalMaxPool, LogSoftmax opset 11, and LSTM direct lowering.
    {
        SpineGraphTestBuilder b("skip_sln");
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddInput("skip", { 2, 4 }, core::dtype::kFloat32);
        b.AddInput("scale", { 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("res", { 2, 4 }, core::dtype::kFloat32);
        auto & n =
            b.AddNode("ssln", "SkipSimplifiedLayerNormalization", { "x", "skip", "scale" }, { "y", "", "", "res" });
        n.OpDomain() = framework::kMSDomain;
        n.SetSinceVersion(1);
        auto   graph = b.Build();
        auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        auto * op    = ir.outputs[0].defining_op();
        EXPECT_EQ(op->name(), "pd_op.skip_simplified_layer_norm");
        EXPECT_EQ(op->num_operands(), 10U);
        EXPECT_EQ(op->num_results(), 4U);
        EXPECT_FLOAT_EQ(op->attribute<pir::FloatAttribute>("epsilon").data(), 1e-12f);
        EXPECT_EQ(op->attribute<pir::Int64Attribute>("output_mask").data(), 9);
    }
    {
        SpineGraphTestBuilder b("rms_inst_gpool_logsm");
        b.AddInput("x", { 1, 2, 3, 4 }, core::dtype::kFloat32);
        b.AddInput("rs", { 4 }, core::dtype::kFloat32);
        b.AddInput("is", { 2 }, core::dtype::kFloat32);
        b.AddInput("ib", { 2 }, core::dtype::kFloat32);
        b.AddTensor("t1", { 1, 2, 3, 4 }, core::dtype::kFloat32);
        b.AddTensor("t2", { 1, 2, 3, 4 }, core::dtype::kFloat32);
        b.AddTensor("t3", { 1, 2, 3, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 2, 1, 1 }, core::dtype::kFloat32);
        b.AddNode("rms", "RMSNormalization", { "x", "rs" }, { "t1" }).SetSinceVersion(23);
        b.AddNode("in", "InstanceNormalization", { "t1", "is", "ib" }, { "t2" }).SetSinceVersion(6);
        auto & lsm = b.AddNode("lsm", "LogSoftmax", { "t2" }, { "t3" });
        lsm.SetSinceVersion(11);
        lsm.AddAttribute("axis", 1);
        b.AddNode("gp", "GlobalMaxPool", { "t3" }, { "y" });
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program),
                  (std::vector<std::string>{ "pd_op.rms_norm", "pd_op.instance_norm", "pd_op.reshape",
                                             "pd_op.log_softmax", "pd_op.reshape", "pd_op.poolnd_global_max" }));
        auto * gp = ir.outputs[0].defining_op();
        EXPECT_EQ(gp->attribute<pir::StrAttribute>("data_format").AsString(), "NHWC");
    }
    {
        SpineGraphTestBuilder b("lstm_direct");
        b.AddInput("x", { 2, 1, 4 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 1, 12, 4 }, core::dtype::kFloat32);
        b.AddInitializer("r", { 1, 12, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 1, 1, 3 }, core::dtype::kFloat32);
        auto & n = b.AddNode("lstm", "LSTM", { "x", "w", "r" }, { "y" });
        n.SetSinceVersion(14);
        n.AddAttribute("hidden_size", 3);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        EXPECT_EQ(BlockOpNames(*ir.program), (std::vector<std::string>{ "pd_op.squeeze", "pd_op.matmul",
                                                                        "pd_op.squeeze", "pd_op.lstm_recurrence" }));
    }
}

}  // namespace spacemit::optimizer_test
