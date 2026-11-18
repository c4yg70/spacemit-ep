// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_rotary_embedding.h"

#include "backend/default_legacy/impl/spine_compute_rotary_embedding_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

namespace {

bool IsFloatType(SpineDType type) {
    return type == SpineDType::kFloat32 || type == SpineDType::kFloat16;
}

}  // namespace

bool BindRotaryEmbeddingInputs(const std::vector<SpineDType> &    input_types,
                               SpineRotaryEmbeddingInputBinding & binding) {
    binding = {};

    if (input_types.size() < 3 || input_types.size() > 4) {
        return false;
    }

    const int64_t position_id_count = static_cast<int64_t>(std::count_if(
        input_types.begin(), input_types.end(), [](SpineDType type) { return type == SpineDType::kInt64; }));
    const int64_t float_count       = static_cast<int64_t>(
        std::count_if(input_types.begin(), input_types.end(), [](SpineDType type) { return IsFloatType(type); }));

    // com.microsoft : (X, position_ids, cos_cache, sin_cache)
    // ai.onnx  >=23 : (X, cos_cache, sin_cache, position_ids)
    // Both shapes put X first and the two float caches adjacent, so the dtype
    // counts pin the layout without guessing the domain.
    if (position_id_count == 1 && float_count == 3) {
        if (!IsFloatType(input_types[0])) {
            return false;
        }
        binding.input = 0;
        if (input_types[1] == SpineDType::kInt64) {
            binding.position_ids = 1;
            binding.cos_cache    = 2;
            binding.sin_cache    = 3;
        } else {
            binding.cos_cache    = 1;
            binding.sin_cache    = 2;
            binding.position_ids = 3;
        }
        return IsFloatType(input_types[binding.cos_cache]) && IsFloatType(input_types[binding.sin_cache]);
    }

    // Without position_ids the caches are the only two non-X inputs.
    if (position_id_count == 0 && float_count == 3) {
        binding.input        = 0;
        binding.position_ids = -1;
        binding.cos_cache    = 1;
        binding.sin_cache    = 2;
        return true;
    }

    return false;
}

void SpineRotaryEmbeddingOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const int64_t input_count = static_cast<int64_t>(GetNode()->InputCount());
    SPINE_EXPECT(input_count == 3 || input_count == 4, "RotaryEmbedding expects 3 or 4 inputs");
    SPINE_EXPECT(GetNode()->OutputCount() == 1, "RotaryEmbedding expects 1 output");

    input_tensors_.resize(static_cast<size_t>(input_count));
    output_tensors_.resize(1);

    std::vector<SpineDType> input_types;
    input_types.reserve(static_cast<size_t>(input_count));
    for (int64_t i = 0; i < input_count; ++i) {
        if (!GetNode()->Input(i).Exists()) {
            input_types.push_back(SpineDType::kUndefined);
            continue;
        }
        input_tensors_[static_cast<size_t>(i)].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
        SPINE_EXPECT(input_tensors_[static_cast<size_t>(i)].tensor != nullptr,
                     "RotaryEmbedding input {} memory is null", i);
        input_types.push_back(input_tensors_[static_cast<size_t>(i)].tensor->tensor_info.data_type);
    }

    SPINE_EXPECT(BindRotaryEmbeddingInputs(input_types, input_binding_),
                 "RotaryEmbedding could not resolve its input slots from dtypes ({}, {}, {}{})",
                 static_cast<int>(input_types[0]), static_cast<int>(input_types[1]), static_cast<int>(input_types[2]),
                 input_count == 4 ? absl::StrCat(", ", static_cast<int>(input_types[3])) : std::string());

    num_heads_attr_            = GetAttributes(GetNode(), "num_heads", std::optional<int64_t>(0));
    rotary_embedding_dim_attr_ = GetAttributes(GetNode(), "rotary_embedding_dim", std::optional<int64_t>(0));
    interleaved_               = GetAttributes(GetNode(), "interleaved", std::optional<int64_t>(0)) != 0;

    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineRotaryEmbeddingOperator::ValidateAndInfer(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    UNUSED_PARAMETER(subgraph_executor);

    auto & input_tensor = input_tensors_[static_cast<size_t>(input_binding_.input)];
    auto & cos_tensor   = input_tensors_[static_cast<size_t>(input_binding_.cos_cache)];
    auto & sin_tensor   = input_tensors_[static_cast<size_t>(input_binding_.sin_cache)];

    SPINE_EXPECT(input_tensor.tensor != nullptr && cos_tensor.tensor != nullptr && sin_tensor.tensor != nullptr,
                 "RotaryEmbedding input memory is null");

    auto * pos_tensor =
        input_binding_.has_position_ids() ? &input_tensors_[static_cast<size_t>(input_binding_.position_ids)] : nullptr;

    const auto input_type = input_tensor.tensor->tensor_info.data_type;
    SPINE_EXPECT(input_type == SpineDType::kFloat32 || input_type == SpineDType::kFloat16,
                 "RotaryEmbedding only supports f32/f16");
    SPINE_EXPECT(cos_tensor.tensor->tensor_info.data_type == input_type &&
                     sin_tensor.tensor->tensor_info.data_type == input_type,
                 "RotaryEmbedding requires input/cos/sin dtypes to match");
    if (pos_tensor != nullptr && pos_tensor->tensor != nullptr) {
        SPINE_EXPECT(pos_tensor->tensor->tensor_info.data_type == SpineDType::kInt64,
                     "RotaryEmbedding position_ids must be int64");
    }

    const auto & input_dims = input_tensor.tensor->tensor_info.shape;
    SPINE_EXPECT(input_dims.size() == 3 || input_dims.size() == 4, "RotaryEmbedding input must be rank 3 or 4");

    const auto & cos_dims = cos_tensor.tensor->tensor_info.shape;
    const auto & sin_dims = sin_tensor.tensor->tensor_info.shape;
    SPINE_EXPECT(cos_dims == sin_dims, "RotaryEmbedding cos_cache and sin_cache must have the same shape");
    SPINE_EXPECT(cos_dims.size() == 2 || cos_dims.size() == 3, "RotaryEmbedding cache tensors must be rank 2 or 3");

    const bool position_ids_present = pos_tensor != nullptr && pos_tensor->tensor != nullptr;
    SPINE_EXPECT(cos_dims.size() == (position_ids_present ? 2 : 3),
                 "RotaryEmbedding expects rank-2 cache tensors with position_ids and rank-3 without");

    auto & params      = runtime_params_;
    params             = {};
    params.interleaved = interleaved_;

    params.batch_size = static_cast<int64_t>(input_dims[0]);
    if (input_dims.size() == 4) {
        params.transposed      = true;
        params.num_heads       = static_cast<int64_t>(input_dims[1]);
        params.sequence_length = static_cast<int64_t>(input_dims[2]);
        params.head_size       = static_cast<int64_t>(input_dims[3]);
        params.hidden_size     = params.num_heads * params.head_size;
        if (num_heads_attr_ > 0) {
            SPINE_EXPECT(num_heads_attr_ == params.num_heads,
                         "RotaryEmbedding num_heads attribute must match rank-4 input shape");
        }
    } else {
        params.sequence_length = static_cast<int64_t>(input_dims[1]);
        params.hidden_size     = static_cast<int64_t>(input_dims[2]);

        // Attributes are optional. With `rotary_embedding_dim` present, head_size
        // follows from `num_heads`; without it head_size is read off the cache
        // (its trailing extent is head_size / 2) and num_heads is derived from the
        // hidden size. This mirrors ORT's own `CheckInputs`, which the CPU EP
        // reference implementation uses, so both providers infer the same shapes
        // for the same graph.
        if (rotary_embedding_dim_attr_ > 0) {
            SPINE_EXPECT(num_heads_attr_ > 0,
                         "RotaryEmbedding num_heads must be provided when rotary_embedding_dim is specified");
            SPINE_EXPECT(params.hidden_size % num_heads_attr_ == 0,
                         "RotaryEmbedding hidden_size must be divisible by num_heads");
            params.num_heads = num_heads_attr_;
            params.head_size = params.hidden_size / params.num_heads;
        } else {
            // The cache's trailing extent is rotary_embedding_dim / 2 (rank-2 form)
            // or head_size / 2 (rank-3 form), so head_size is twice the last dim.
            params.head_size = static_cast<int64_t>(cos_dims[cos_dims.size() - 1]) * 2;
            SPINE_EXPECT(params.head_size > 0 && params.hidden_size % params.head_size == 0,
                         "RotaryEmbedding hidden_size must be divisible by the head_size implied by the cos/sin cache");
            params.num_heads = params.hidden_size / params.head_size;
        }
    }

    SPINE_EXPECT(params.batch_size > 0 && params.sequence_length >= 0 && params.num_heads > 0 && params.head_size > 0,
                 "RotaryEmbedding has invalid inferred dimensions");

    params.rotary_embedding_dim = rotary_embedding_dim_attr_ > 0 ? rotary_embedding_dim_attr_ : params.head_size;
    SPINE_EXPECT(params.rotary_embedding_dim > 0 && params.rotary_embedding_dim <= params.head_size,
                 "RotaryEmbedding rotary_embedding_dim must be in (0, head_size]");
    SPINE_EXPECT((params.rotary_embedding_dim % 2) == 0, "RotaryEmbedding rotary_embedding_dim must be even");

    if (params.transposed) {
        params.seq_stride   = params.head_size;
        params.head_stride  = params.sequence_length * params.seq_stride;
        params.batch_stride = params.num_heads * params.head_stride;
    } else {
        params.head_stride  = params.head_size;
        params.seq_stride   = params.num_heads * params.head_stride;
        params.batch_stride = params.sequence_length * params.seq_stride;
    }

    const int64_t half_rotary_dim = params.rotary_embedding_dim / 2;

    if (!position_ids_present) {
        SPINE_EXPECT(static_cast<int64_t>(cos_dims[0]) == params.batch_size,
                     "RotaryEmbedding cache batch dimension must match input batch size");
        SPINE_EXPECT(
            static_cast<int64_t>(cos_dims[1]) == params.sequence_length,
            "RotaryEmbedding cache sequence dimension must match input sequence length when position_ids is absent");
        SPINE_EXPECT(static_cast<int64_t>(cos_dims[2]) == half_rotary_dim,
                     "RotaryEmbedding cache trailing dimension must equal rotary_embedding_dim / 2");
        params.position_mode       = SpineRotaryPositionMode::None;
        params.cache_is_3d         = true;
        params.max_sequence_length = static_cast<int64_t>(cos_dims[1]);
        params.position_ids_format = 0;
        return;
    }

    // ORT's own kernel requires rank-2 caches whenever the 4-input form is used,
    // so both position_ids formats live here:
    //   format 0: cache row for sequence s is position_ids[0] + s
    //   format 1: cache row for (b, s) is position_ids[b * seq + s]
    const auto & pos_dims = pos_tensor->tensor->tensor_info.shape;
    SPINE_EXPECT(static_cast<int64_t>(cos_dims[1]) == half_rotary_dim,
                 "RotaryEmbedding cache trailing dimension must equal rotary_embedding_dim / 2");

    // ORT's own kernel only ever treats a 1-element position_ids as format 0
    // (`position_ids[0] + s`); anything with a sequence dimension is a per-row
    // gather, including shape (1, sequence_length). Classifying by size here
    // would silently reinterpret a scattered (1, S) gather as a scalar seed.
    if (pos_dims.empty() || ::spacemit::core::ShapeSize(pos_dims) == 1) {
        params.position_ids_format = 0;
    } else {
        SPINE_EXPECT(pos_dims.size() == 2, "RotaryEmbedding position_ids must be rank 2");
        SPINE_EXPECT(static_cast<int64_t>(pos_dims[0]) == params.batch_size,
                     "RotaryEmbedding position_ids batch dimension must match input batch size");
        SPINE_EXPECT(static_cast<int64_t>(pos_dims[1]) == params.sequence_length,
                     "RotaryEmbedding position_ids sequence dimension must match input sequence length");
        params.position_ids_format = 1;
    }

    params.position_mode       = SpineRotaryPositionMode::Matrix;
    params.cache_is_3d         = false;
    params.max_sequence_length = static_cast<int64_t>(cos_dims[0]);
}

void SpineRotaryEmbeddingOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    ValidateAndInfer(subgraph_executor);

    auto * input_tensor = input_tensors_[static_cast<size_t>(input_binding_.input)].tensor;
    subgraph_executor.SetMemory(GetNode()->Output(0),
                                OnnxTensorInfo(input_tensor->tensor_info.data_type, input_tensor->tensor_info.shape),
                                nullptr);
}

void SpineRotaryEmbeddingOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineRotaryEmbeddingImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        dispatch->Dispatch(subgraph_executor, this);
        SetComputeDispatch(dispatch);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(RotaryEmbedding, SpineRotaryEmbeddingOperator)

}  // namespace spacemit::operators
