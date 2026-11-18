// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spine_graph_test_builder.h"
#include "utils/utils.h"

namespace spacemit::test {
using DType        = core::SpineDType;
using Dims         = core::SpineDims;
using GraphBuilder = ::onnxruntime::spacemit::SpineGraphTestBuilder;

// DynamicInt8 has INT8 inputs and an unencoded floating output (no output Q).
enum class Precision { F32, F16, StaticInt8, DynamicInt8 };
const char * PrecisionName(Precision precision);
DType        StorageType(Precision precision);
DType        OutputType(Precision precision, DType dynamic_output = DType::kFloat32);

struct Tensor {
    DType                dtype;
    Dims                 shape;
    std::vector<uint8_t> bytes;
};

using TensorMap = std::map<std::string, Tensor>;

// Common storage matrix for byte-preserving tensor movement operators.
inline constexpr std::array<DType, 7> kDataMovementTypes{ DType::kInt8,    DType::kUInt8, DType::kBool,   DType::kInt16,
                                                          DType::kFloat16, DType::kInt32, DType::kFloat32 };
Tensor                                MakeBytePatternTensor(DType dtype, const Dims & shape, uint8_t seed = 0);

Tensor              MakeTensor(DType dtype, const Dims & shape, const std::vector<double> & values);
std::vector<double> Values(const Tensor & tensor);
void                AddInitializer(GraphBuilder &              builder,
                                   TensorMap &                 initializers,
                                   const std::string &         name,
                                   DType                       dtype,
                                   const Dims &                shape,
                                   const std::vector<double> & values);

// Uses the provider's single-backend executor factory with owned initializers.
// It fails if a caller-owned output binding or either boundary guard changes.
TensorMap              RunGraph(std::unique_ptr<framework::SpineGraph> graph,
                                const TensorMap &                      inputs,
                                const TensorMap &                      initializers,
                                int64_t                                workers           = 3,
                                std::string_view                       expected_dispatch = {});
std::vector<TensorMap> RunGraphSequence(std::unique_ptr<framework::SpineGraph> graph,
                                        const std::vector<TensorMap> &         input_batches,
                                        const TensorMap &                      initializers,
                                        int64_t                                workers           = 3,
                                        std::string_view                       expected_dispatch = {});
void                   ExpectTensorNear(const Tensor &              actual,
                                        DType                       dtype,
                                        const Dims &                shape,
                                        const std::vector<double> & expected,
                                        double                      atol,
                                        double                      rtol = 0);
}  // namespace spacemit::test
