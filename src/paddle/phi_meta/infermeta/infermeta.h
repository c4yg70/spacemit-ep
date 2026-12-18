// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shape inference for the ~90 supported ops. Each function computes the output
// TensorMeta from input metas + attributes; `out` is pre-created with the
// output dtype where the op changes it (cast / quantize / dequantize).

#pragma once

#include <string_view>
#include <vector>

#include "paddle/phi_meta/core/meta_tensor.h"
#include "paddle/phi_meta/core/tensor_meta.h"

namespace phi {

// --- unary / binary (element-wise) ---
void UnaryInferMeta(const MetaTensor & x, MetaTensor * out);
void BinaryInferMeta(const MetaTensor & x, const MetaTensor & y, MetaTensor * out);
void PreluInferMeta(const MetaTensor & x, const MetaTensor & alpha, MetaTensor * out);
void WhereInferMeta(const MetaTensor & cond, const MetaTensor & x, const MetaTensor & y, MetaTensor * out);

// --- reduce ---
void ReduceInferMeta(const MetaTensor & x,
                     const std::vector<int64_t> & axis,
                     bool keep_dim,
                     bool reduce_all,
                     MetaTensor * out);
void ArgReduceInferMeta(const MetaTensor & x, int64_t axis, bool keep_dim, MetaTensor * out);

// --- pool ---
void Pool2dInferMeta(const MetaTensor & x,
                     const std::vector<int64_t> & kernel,
                     const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings,
                     bool global_pooling,
                     const std::string & data_format,
                     MetaTensor * out,
                     const std::vector<int64_t> & dilations = {}, bool ceil_mode = false,
                     const std::string & padding_algorithm = "NOTSET");
void PoolNdInferMeta(const MetaTensor & x,
                     const std::vector<int64_t> & kernel,
                     const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings,
                     bool global_pooling,
                     const std::string & data_format,
                     MetaTensor * out,
                     const std::vector<int64_t> & dilations = {}, bool ceil_mode = false,
                     const std::string & padding_algorithm = "NOTSET");

// --- conv / matmul / gemm ---
void ConvInferMeta(const MetaTensor & x,
                     const MetaTensor & w,
                     const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings,
                     const std::vector<int64_t> & dilations,
                     int groups,
                     const std::string & data_format,
                     MetaTensor * out,
                     const std::string & padding_algorithm = "NOTSET",
                     std::vector<int64_t> * resolved_pads = nullptr);
void Conv2dInferMeta(const MetaTensor & x,
                     const MetaTensor & w,
                     const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings,
                     const std::vector<int64_t> & dilations,
                     int groups,
                     const std::string & data_format,
                     MetaTensor * out);
void ConvTransposeInferMeta(const MetaTensor & x,
                            const MetaTensor & w,
                            const std::vector<int64_t> & strides,
                            const std::vector<int64_t> & paddings,
                            const std::vector<int64_t> & output_padding,
                            int64_t groups,
                            const std::vector<int64_t> & dilations,
                            const std::vector<int64_t> & output_size,
                            const std::string & data_format,
                            const std::string & padding_algorithm,
                            MetaTensor * out);
void MatMulInferMeta(const MetaTensor & x, const MetaTensor & y, bool transA, bool transB, MetaTensor * out);
void GemmInferMeta(const MetaTensor & x, const MetaTensor & y, bool transA, bool transB, MetaTensor * out);

// --- norm / activation over a channel dim ---
void SoftmaxInferMeta(const MetaTensor & x, MetaTensor * out);
void BatchNormInferMeta(const MetaTensor & x, MetaTensor * out);
void LayerNormInferMeta(const MetaTensor & x, MetaTensor * out);

// --- tensor manipulation ---
void CastInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out);
void ConcatInferMeta(const std::vector<const MetaTensor *> & xs, int64_t axis, MetaTensor * out);
void SplitInferMeta(const MetaTensor & x, const std::vector<int64_t> & sections, int64_t axis, std::vector<TensorMeta> * outs, bool smaller_last = false);
void TransposeInferMeta(const MetaTensor & x, const std::vector<int64_t> & perm, MetaTensor * out);
void ReshapeInferMeta(const MetaTensor & x, const std::vector<int64_t> & shape, MetaTensor * out, bool allow_zero = false);
void FlattenInferMeta(const MetaTensor & x, int64_t start_axis, int64_t stop_axis, MetaTensor * out);
void SqueezeInferMeta(const MetaTensor & x, const std::vector<int64_t> & axes, MetaTensor * out);
void UnsqueezeInferMeta(const MetaTensor & x, const std::vector<int64_t> & axes, MetaTensor * out);
void SliceInferMeta(const MetaTensor & x,
                    const std::vector<int64_t> & starts,
                    const std::vector<int64_t> & ends,
                    const std::vector<int64_t> & axes,
                    const std::vector<int64_t> & strides,
                    MetaTensor * out);
void PadInferMeta(const MetaTensor & x, const std::vector<int64_t> & paddings,
                  std::string_view mode, MetaTensor * out);
void TileInferMeta(const MetaTensor & x, const std::vector<int64_t> & repeat, MetaTensor * out);
void GatherInferMeta(const MetaTensor & x, const MetaTensor & index, int64_t axis, MetaTensor * out);
void ResizeInferMeta(const MetaTensor & x, const std::vector<int64_t> & out_shape, MetaTensor * out);
void ShapeInferMeta(const MetaTensor & x, MetaTensor * out);

// --- quantization (dtype-changing, shape-preserving) ---
void QuantizeLinearInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out);
void DequantizeLinearInferMeta(const MetaTensor & x, DataType out_dtype, MetaTensor * out);

}  // namespace phi
