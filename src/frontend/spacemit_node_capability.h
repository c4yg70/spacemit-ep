// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "framework/spine_graph.h"

#include "utils/utils.h"

namespace onnxruntime {

namespace spacemit {

enum ORT_DataType : int {
    type_undefined  = ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED,
    type_float32    = ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
    type_uint8      = ONNX_NAMESPACE::TensorProto_DataType_UINT8,
    type_int8       = ONNX_NAMESPACE::TensorProto_DataType_INT8,
    type_uint16     = ONNX_NAMESPACE::TensorProto_DataType_UINT16,
    type_int16      = ONNX_NAMESPACE::TensorProto_DataType_INT16,
    type_int32      = ONNX_NAMESPACE::TensorProto_DataType_INT32,
    type_int64      = ONNX_NAMESPACE::TensorProto_DataType_INT64,
    type_string     = ONNX_NAMESPACE::TensorProto_DataType_STRING,
    type_bool       = ONNX_NAMESPACE::TensorProto_DataType_BOOL,
    type_float16    = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
    type_double     = ONNX_NAMESPACE::TensorProto_DataType_DOUBLE,
    type_uint32     = ONNX_NAMESPACE::TensorProto_DataType_UINT32,
    type_uint64     = ONNX_NAMESPACE::TensorProto_DataType_UINT64,
    type_complex64  = ONNX_NAMESPACE::TensorProto_DataType_COMPLEX64,
    type_complex128 = ONNX_NAMESPACE::TensorProto_DataType_COMPLEX128,
    type_bfloat16   = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
};

class SpineNodeCapability {
  public:
    virtual ~SpineNodeCapability() {}

    virtual std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                               const ::spacemit::framework::SpineGraph & graph) const = 0;
};

class SpineNodeDefaultCapability : public SpineNodeCapability {
  public:
    SpineNodeDefaultCapability();
    SpineNodeDefaultCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {});

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  protected:
    bool IsTypeSupported(const ::spacemit::framework::SpineNode *  node,
                         const ::spacemit::framework::SpineGraph & graph) const;

  private:
    std::vector<ORT_DataType> input_types_;
    std::vector<ORT_DataType> output_types_;
};

class SpineDepthToSpaceNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineConvNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineConvNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpineGemmNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineGemmNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpinePoolNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpinePoolNodeCapability(std::vector<ORT_DataType> input_types,
                            std::vector<ORT_DataType> output_types         = {},
                            bool                      allow_padded_exclude = false) :
        SpineNodeDefaultCapability(input_types, output_types),
        allow_padded_exclude_(allow_padded_exclude) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
    bool allow_padded_exclude_;
};

class SpineReduceNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineReduceNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpineResizeNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineResizeNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
    bool ResizeScaleSupported(const ::spacemit::framework::SpineNode *  node,
                              const ::spacemit::framework::SpineGraph & graph) const;
};

class SpineTensorNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineTensorNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpineScatterNDNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineScatterNDNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpineGridSampleNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineWhereNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineCompareNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineLogicalNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineBitwiseNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineConstantOfShapeNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpineGatherElementsNodeCapability : public SpineNodeCapability {
  public:
    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;
};

class SpinePadNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpinePadNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

class SpineSoftmaxNodeCapability : public SpineNodeDefaultCapability {
  public:
    SpineSoftmaxNodeCapability(std::vector<ORT_DataType> input_types, std::vector<ORT_DataType> output_types = {}) :
        SpineNodeDefaultCapability(input_types, output_types) {}

    std::pair<bool, int64_t> Supported(const ::spacemit::framework::SpineNode *  node,
                                       const ::spacemit::framework::SpineGraph & graph) const override;

  private:
};

}  // namespace spacemit
}  // namespace onnxruntime
