// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"

namespace spacemit::framework {
class SpineNode;
}  // namespace spacemit::framework

namespace spacemit::backend {

using ::spacemit::framework::SpineNode;

class SpineMlirLoweringContext;

mlir::Value CastFloatTensor(SpineMlirLoweringContext & context, mlir::Value input, mlir::Type output_elem_type);
mlir::Value SamplePointwiseInput(SpineMlirLoweringContext & context,
                                 mlir::Value                input,
                                 mlir::RankedTensorType     output_type,
                                 int64_t                    stride_h,
                                 int64_t                    stride_w);
mlir::Value AddChannelBias(SpineMlirLoweringContext & context,
                           mlir::RankedTensorType     output_type,
                           mlir::Value                input,
                           mlir::Value                bias,
                           const SpineNode &          node);
mlir::Value EmitIm2ColMatmul(SpineMlirLoweringContext & context,
                             mlir::RankedTensorType     output_type,
                             mlir::Value                input,
                             mlir::Value                filter,
                             int64_t                    stride_h,
                             int64_t                    stride_w,
                             int64_t                    dil_h,
                             int64_t                    dil_w,
                             const SpineNode &          node);
mlir::Value EmitDepthwiseConv2D(SpineMlirLoweringContext & context,
                                mlir::RankedTensorType     output_type,
                                mlir::Value                input,
                                mlir::Value                filter,
                                int64_t                    stride_h,
                                int64_t                    stride_w,
                                int64_t                    dil_h,
                                int64_t                    dil_w,
                                const SpineNode &          node);
mlir::Value EmitGroupConv2D(SpineMlirLoweringContext & context,
                            mlir::RankedTensorType     output_type,
                            mlir::Value                input,
                            mlir::Value                filter,
                            int64_t                    groups,
                            int64_t                    stride_h,
                            int64_t                    stride_w,
                            int64_t                    dil_h,
                            int64_t                    dil_w,
                            const SpineNode &          node);

}  // namespace spacemit::backend
