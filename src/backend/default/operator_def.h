// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_manager.h"

namespace spacemit::operator_impl {
std::unique_ptr<OperatorItem> CreateResize1DItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateResize2DItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateResize3DItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateYoloDecodeItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateAttentionItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateRmsNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSimplifiedLayerNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSkipSimplifiedLayerNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateInstanceNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateGroupNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateLayerNormItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateGatherItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateReduceItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateArgReduceItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateDynamicQuantizeItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateDepthToSpaceItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateRotaryEmbeddingItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSoftmaxItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSEModuleItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateUnaryItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateBinaryItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePermuteItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateCastItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateFlattenItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateReshapeItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateShape64Item(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSqueezeItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateUnsqueezeItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateAssignItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DTransposeMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DTransposePackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DTransposeMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DTransposePackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv3DTransposeMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv3DTransposePackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DIm2colMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv3DIm2colMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DIm2colMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DIm2colMmt4dWithBinaryItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DExpandIm2colMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DDirectItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DDirectItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DDwItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateMatmulMmt4dItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateMatmulMmt4dConstantItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool1DMaxItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool1DAvgItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool3DMaxItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool3DAvgItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool2DMaxItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePool2DAvgItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateCopyItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateAssignValueItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateColSumItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateColScaleItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateColsumColscaleHpItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DMmt4dPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv3DMmt4dPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DMmt4dPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv1DDirectPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DDirectPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateConv2DDwPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateMatmulMmt4dPackWeightItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateQuantizeLinearItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateDequantizeLinearItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateRequantizeLinearItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePermuteExpandSingleAxisItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePoolNdGlobalMaxItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreatePoolNdGlobalAvgItem(void *, IRHandleType);
std::unique_ptr<OperatorItem> CreateSplitItem(void * handle, IRHandleType type);
std::unique_ptr<OperatorItem> CreateConcatItem(void * handle, IRHandleType type);
std::unique_ptr<OperatorItem> CreateSliceItem(void * handle, IRHandleType type);
}  // namespace spacemit::operator_impl
