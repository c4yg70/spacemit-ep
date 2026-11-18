// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDType;

enum class SpineRotaryPositionMode : int64_t {
    None   = 0,
    Matrix = 1,
};

// RotaryEmbedding is registered under two domains whose input order differs:
//   com.microsoft : (X, position_ids, cos_cache, sin_cache)
//   ai.onnx >= 23 : (X, cos_cache, sin_cache, position_ids)
// The int64 input is position_ids; the remaining two float inputs are the caches.
// The binding is resolved from dtypes by `BindRotaryEmbeddingInputs` so the
// operator never hard-codes indices.
struct SpineRotaryEmbeddingInputBinding {
    int64_t input{ 0 };
    int64_t position_ids{ -1 };
    int64_t cos_cache{ 1 };
    int64_t sin_cache{ 2 };

    bool has_position_ids() const { return position_ids >= 0; }
};

// `input_types` is indexed by input slot. Position_ids is the single int64 slot;
// the two float slots are the caches, adjacent in both schemas. Returns false
// when the dtypes do not describe a recognisable RotaryEmbedding.
bool BindRotaryEmbeddingInputs(const std::vector<SpineDType> & input_types, SpineRotaryEmbeddingInputBinding & binding);

struct SpineRotaryEmbeddingRuntimeParams {
    int64_t                 batch_size{ 0 };
    int64_t                 sequence_length{ 0 };
    int64_t                 hidden_size{ 0 };
    int64_t                 head_size{ 0 };
    int64_t                 rotary_embedding_dim{ 0 };
    int64_t                 num_heads{ 0 };
    int64_t                 max_sequence_length{ 0 };
    int64_t                 head_stride{ 0 };
    int64_t                 seq_stride{ 0 };
    int64_t                 batch_stride{ 0 };
    SpineRotaryPositionMode position_mode{ SpineRotaryPositionMode::None };
    bool                    transposed{ false };
    bool                    interleaved{ false };
    bool                    cache_is_3d{ false };
    // 0 = scalar/1-element position_ids (`position_id = position_ids[0] + s`),
    // 1 = 2-D position_ids, one row index per (batch, sequence).
    int64_t                 position_ids_format{ 0 };
};

class SpineRotaryEmbeddingOperator final : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineRotaryEmbeddingOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                                  SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    ~SpineRotaryEmbeddingOperator() override = default;

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t NumHeadsAttr() const { return num_heads_attr_; }

    int64_t RotaryEmbeddingDimAttr() const { return rotary_embedding_dim_attr_; }

    bool Interleaved() const { return interleaved_; }

    const SpineRotaryEmbeddingRuntimeParams & RuntimeParams() const { return runtime_params_; }

    const SpineRotaryEmbeddingInputBinding & InputBinding() const { return input_binding_; }

  private:
    void ValidateAndInfer(SpineDefaultLegacyGraphExecutor & subgraph_executor);

  private:
    int64_t                           num_heads_attr_{ 0 };
    int64_t                           rotary_embedding_dim_attr_{ 0 };
    bool                              interleaved_{ false };
    SpineRotaryEmbeddingInputBinding  input_binding_{};
    SpineRotaryEmbeddingRuntimeParams runtime_params_{};
};

}  // namespace spacemit::operators
