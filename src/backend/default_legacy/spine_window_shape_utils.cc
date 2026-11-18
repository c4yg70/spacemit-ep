// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_window_shape_utils.h"

namespace spacemit::operators {

using ::spacemit::operators::OnnxTensorData;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

SpineDims ReadInt64ShapeTensor(OnnxTensorData * tensor, const std::string & name) {
    SPINE_EXPECT(tensor != nullptr, "{} tensor is null", name);
    SPINE_EXPECT(tensor->IsConstant(), "{} tensor must be constant", name);
    SPINE_EXPECT(tensor->tensor_info.data_type == SpineDType::kInt64, "{} tensor must be int64", name);

    const int64_t numel = tensor->tensor_info.numel;
    SPINE_EXPECT(numel >= 0, "{} tensor numel must be non-negative, got {}", name, numel);
    SPINE_EXPECT(
        static_cast<uint64_t>(numel) <= static_cast<uint64_t>(std::numeric_limits<SpineDims::size_type>::max()),
        "{} tensor rank {} exceeds SpineDims capacity", name, numel);
    auto * data = tensor->GetBuffer<int64_t>();
    SPINE_EXPECT(data != nullptr, "{} tensor data is null", name);

    const auto shape_rank = static_cast<SpineDims::size_type>(numel);
    return SpineDims(data, data + shape_rank);
}

namespace {

std::optional<int64_t> ResolveOutputDim(const SpineDims & input_shape, const SpineDims & requested_shape) {
    int64_t input_numel =
        std::accumulate(input_shape.begin(), input_shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
    int64_t                known_prod  = int64_t{ 1 };
    int64_t                unknown_cnt = 0;
    std::optional<int64_t> inferred_dim;

    for (size_t i = 0; i < requested_shape.size(); ++i) {
        const int64_t dim = requested_shape[i];
        SPINE_EXPECT(dim >= -1, "shape tensor contains invalid dim {}", dim);
        if (dim == -1) {
            ++unknown_cnt;
        } else {
            known_prod *= dim;
        }
    }

    SPINE_EXPECT(unknown_cnt <= 1, "shape tensor contains more than one inferred dimension");
    if (unknown_cnt == 1) {
        SPINE_EXPECT(known_prod > 0 && input_numel % known_prod == 0,
                     "shape tensor cannot be resolved against input numel {}", input_numel);
        inferred_dim = input_numel / known_prod;
    } else {
        SPINE_EXPECT(input_numel > 0, "shape tensor cannot resolve zero-element input");
        SPINE_EXPECT(known_prod == input_numel, "shape tensor numel mismatch {} vs {}", known_prod, input_numel);
    }

    return inferred_dim;
}

}  // namespace

SpineDims MaterializeWindowShape(const SpineDims & input_shape, const SpineDims & requested_shape) {
    SpineDims output_shape = requested_shape;
    auto      inferred_dim = ResolveOutputDim(input_shape, requested_shape);
    if (inferred_dim.has_value()) {
        auto it = std::find(output_shape.begin(), output_shape.end(), int64_t{ -1 });
        if (it != output_shape.end()) {
            *it = *inferred_dim;
        }
    }
    return output_shape;
}

SpineDims ComputeWindowTransposedShape(const SpineDims & input_shape, const std::string & op_name) {
    SPINE_EXPECT(input_shape.size() == 6, "{} intermediate shape must be rank 6", op_name);
    return { input_shape[0], input_shape[1], input_shape[3], input_shape[2], input_shape[4], input_shape[5] };
}

void ValidateRequestedWindowShapeCompatible(const SpineDims &   actual_shape,
                                            const SpineDims &   requested_shape,
                                            const std::string & shape_name) {
    SPINE_EXPECT(actual_shape.size() == requested_shape.size(), "{} rank mismatch {} vs {}", shape_name,
                 actual_shape.size(), requested_shape.size());
    for (size_t i = 0; i < requested_shape.size(); ++i) {
        const int64_t requested_dim = requested_shape[i];
        if (requested_dim != -1) {
            SPINE_EXPECT(actual_shape[i] == requested_dim, "{} dim[{}] mismatch {} vs {}", shape_name, i,
                         actual_shape[i], requested_dim);
        }
    }
}

}  // namespace spacemit::operators
