// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_manager.h"
#include "backend/default/ir_adapter.h"
#include "backend/default/operator_def.h"

namespace spacemit::operator_impl {
namespace {
std::unordered_map<std::string, OperatorManager::Creator> & Registry() {
    static std::unordered_map<std::string, OperatorManager::Creator> registry{
        { "pd_op.resize1d",                           CreateResize1DItem                    },
        { "pd_op.resize2d",                           CreateResize2DItem                    },
        { "pd_op.resize3d",                           CreateResize3DItem                    },
        { "pd_op.rms_norm",                           CreateRmsNormItem                     },
        { "pd_op.simplified_layer_norm",              CreateSimplifiedLayerNormItem         },
        { "pd_op.skip_simplified_layer_norm",         CreateSkipSimplifiedLayerNormItem     },
        { "pd_op.instance_norm",                      CreateInstanceNormItem                },
        { "pd_op.batch_norm",                         CreateBatchNormItem                   },
        { "pd_op.group_norm",                         CreateGroupNormItem                   },
        { "pd_op.layer_norm",                         CreateLayerNormItem                   },
        { "pd_op.gather",                             CreateGatherItem                      },
        { "pd_op.yolo_decode",                        CreateYoloDecodeItem                  },
        { "pd_op.attention",                          CreateAttentionItem                   },
        { "pd_op.swin_attention",                     CreateAttentionItem                   },
        { "pd_op.mean",                               CreateReduceItem                      },
        { "pd_op.sum",                                CreateReduceItem                      },
        { "pd_op.max",                                CreateReduceItem                      },
        { "pd_op.argmax",                             CreateArgReduceItem                   },
        { "pd_op.argmin",                             CreateArgReduceItem                   },
        { "pd_op.dynamic_quantize_linear",            CreateDynamicQuantizeItem             },
        { "pd_op.grid_sample",                        CreateGridSampleItem                  },
        { "pd_op.lstm_recurrence",                    CreateLstmRecurrenceItem              },
        { "pd_op.depth_to_space",                     CreateDepthToSpaceItem                },
        { "pd_op.rotary_embedding",                   CreateRotaryEmbeddingItem             },
        { "pd_op.softmax",                            CreateSoftmaxItem                     },
        { "pd_op.log_softmax",                        CreateSoftmaxItem                     },
        { "pd_op.se_module",                          CreateSEModuleItem                    },
        { "pd_op.split",                              CreateSplitItem                       },
        { "pd_op.concat",                             CreateConcatItem                      },
        { "pd_op.slice",                              CreateSliceItem                       },
        { "pd_op.relu",                               CreateUnaryItem                       },
        { "pd_op.leaky_relu",                         CreateUnaryItem                       },
        { "pd_op.hard_sigmoid",                       CreateUnaryItem                       },
        { "pd_op.hard_swish",                         CreateUnaryItem                       },
        { "pd_op.sigmoid",                            CreateUnaryItem                       },
        { "pd_op.swish",                              CreateUnaryItem                       },
        { "pd_op.gelu",                               CreateUnaryItem                       },
        { "pd_op.elu",                                CreateUnaryItem                       },
        { "pd_op.celu",                               CreateUnaryItem                       },
        { "pd_op.selu",                               CreateUnaryItem                       },
        { "pd_op.clip",                               CreateUnaryItem                       },
        { "pd_op.sqrt",                               CreateUnaryItem                       },
        { "pd_op.rsqrt",                              CreateUnaryItem                       },
        { "pd_op.abs",                                CreateUnaryItem                       },
        { "pd_op.neg",                                CreateUnaryItem                       },
        { "pd_op.log",                                CreateUnaryItem                       },
        { "pd_op.erf",                                CreateUnaryItem                       },
        { "pd_op.reciprocal",                         CreateUnaryItem                       },
        { "pd_op.softplus",                           CreateUnaryItem                       },
        { "pd_op.softsign",                           CreateUnaryItem                       },
        { "pd_op.sin",                                CreateUnaryItem                       },
        { "pd_op.cos",                                CreateUnaryItem                       },
        { "pd_op.tan",                                CreateUnaryItem                       },
        { "pd_op.sinh",                               CreateUnaryItem                       },
        { "pd_op.cosh",                               CreateUnaryItem                       },
        { "pd_op.tanh",                               CreateUnaryItem                       },
        { "pd_op.floor",                              CreateUnaryItem                       },
        { "pd_op.ceil",                               CreateUnaryItem                       },
        { "pd_op.add",                                CreateBinaryItem                      },
        { "pd_op.subtract",                           CreateBinaryItem                      },
        { "pd_op.multiply",                           CreateBinaryItem                      },
        { "pd_op.divide",                             CreateBinaryItem                      },
        { "pd_op.equal",                              CreateCompareItem                     },
        { "pd_op.greater_than",                       CreateCompareItem                     },
        { "pd_op.greater_equal",                      CreateCompareItem                     },
        { "pd_op.less_than",                          CreateCompareItem                     },
        { "pd_op.less_equal",                         CreateCompareItem                     },
        { "pd_op.where",                              CreateWhereItem                       },
        { "pd_op.pow",                                CreateBinaryItem                      },
        { "pd_op.prelu",                              CreateBinaryItem                      },
        { "pd_op.quantize_linear",                    CreateQuantizeLinearItem              },
        { "pd_op.dequantize_linear",                  CreateDequantizeLinearItem            },
        { "pd_op.cast",                               CreateCastItem                        },
        { "pd_op.pad",                                CreatePadItem                         },
        { "pd_op.tile",                               CreateTileItem                        },
        { "pd_op.flatten",                            CreateFlattenItem                     },
        { "pd_op.reshape",                            CreateReshapeItem                     },
        { "pd_op.shape64",                            CreateShape64Item                     },
        { "pd_op.squeeze",                            CreateSqueezeItem                     },
        { "pd_op.unsqueeze",                          CreateUnsqueezeItem                   },
        { "pd_op.assign",                             CreateAssignItem                      },
        { "pd_op.permute_single_axis",                CreatePermuteItem                     },
        { "pd_op.copy",                               CreateCopyItem                        },
        { "pd_op.assign_value",                       CreateAssignValueItem                 },
        { "pd_op.col_sum",                            CreateColSumItem                      },
        { "pd_op.col_scale",                          CreateColScaleItem                    },
        { "pd_op.colsum_colscale_hp",                 CreateColsumColscaleHpItem            },
        { "pd_op.conv1d_transpose_mmt4d",             CreateConv1DTransposeMmt4dItem        },
        { "pd_op.conv1d_transpose_mmt4d_pack_weight", CreateConv1DTransposePackWeightItem   },
        { "pd_op.conv2d_transpose_mmt4d",             CreateConv2DTransposeMmt4dItem        },
        { "pd_op.conv2d_transpose_mmt4d_pack_weight", CreateConv2DTransposePackWeightItem   },
        { "pd_op.conv3d_transpose_mmt4d",             CreateConv3DTransposeMmt4dItem        },
        { "pd_op.conv3d_transpose_mmt4d_pack_weight", CreateConv3DTransposePackWeightItem   },
        { "pd_op.conv1d_mmt4d_pack_weight",           CreateConv1DMmt4dPackWeightItem       },
        { "pd_op.conv3d_mmt4d_pack_weight",           CreateConv3DMmt4dPackWeightItem       },
        { "pd_op.conv1d_im2col_mmt4d",                CreateConv1DIm2colMmt4dItem           },
        { "pd_op.conv3d_im2col_mmt4d",                CreateConv3DIm2colMmt4dItem           },
        { "pd_op.conv2d_mmt4d_pack_weight",           CreateConv2DMmt4dPackWeightItem       },
        { "pd_op.conv1d_direct_pack_weight",          CreateConv1DDirectPackWeightItem      },
        { "pd_op.conv2d_direct_pack_weight",          CreateConv2DDirectPackWeightItem      },
        { "pd_op.conv2d_dw_pack_weight",              CreateConv2DDwPackWeightItem          },
        { "pd_op.matmul_mmt4d_pack_weight",           CreateMatmulMmt4dPackWeightItem       },
        { "pd_op.conv2d_im2col_mmt4d",                CreateConv2DIm2colMmt4dItem           },
        { "pd_op.conv2d_im2col_mmt4d_with_binary",    CreateConv2DIm2colMmt4dWithBinaryItem },
        { "pd_op.conv2d_expand_im2col_mmt4d",         CreateConv2DExpandIm2colMmt4dItem     },
        { "pd_op.conv1d_direct",                      CreateConv1DDirectItem                },
        { "pd_op.conv2d_direct",                      CreateConv2DDirectItem                },
        { "pd_op.conv2d_dw",                          CreateConv2DDwItem                    },
        { "pd_op.matmul_mmt4d",                       CreateMatmulMmt4dItem                 },
        { "pd_op.matmul_mmt4d_constant",              CreateMatmulMmt4dConstantItem         },
        { "pd_op.pool1d_max",                         CreatePool1DMaxItem                   },
        { "pd_op.pool1d_avg",                         CreatePool1DAvgItem                   },
        { "pd_op.pool3d_max",                         CreatePool3DMaxItem                   },
        { "pd_op.pool3d_avg",                         CreatePool3DAvgItem                   },
        { "pd_op.pool2d_max",                         CreatePool2DMaxItem                   },
        { "pd_op.pool2d_avg",                         CreatePool2DAvgItem                   },
        { "pd_op.poolnd_global_max",                  CreatePoolNdGlobalMaxItem             },
        { "pd_op.poolnd_global_avg",                  CreatePoolNdGlobalAvgItem             },
        { "pd_op.requantize_linear",                  CreateRequantizeLinearItem            },
        { "pd_op.permute_expand_single_axis",         CreatePermuteExpandSingleAxisItem     }
    };
    return registry;
}
}  // namespace

bool OperatorManager::Register(const std::string & kind, Creator creator) {
    if (kind.rfind("pd_op.", 0) != 0 || kind.size() == 6 || !creator) {
        SPINE_THROW_INVALID_ARGUMENT("invalid Default operator registration");
    }
    return Registry().emplace(kind, creator).second;
}

bool OperatorManager::Has(const std::string & kind) {
    return Registry().count(kind) != 0;
}

std::unique_ptr<OperatorItem> OperatorManager::CreateOperator(void * handle, IRHandleType type) {
    IRAdapter  ir(handle, type);
    const auto kind = ir.OpType();
    auto       it   = Registry().find(kind);
    if (it == Registry().end()) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported Default operator: name={} domain={} version={} kind={}", ir.Name(),
                                     ir.Domain(), ir.Version(), kind);
    }
    return it->second(handle, type);
}
}  // namespace spacemit::operator_impl
