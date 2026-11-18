// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_layernorm.h"

#include "backend/default_legacy/impl/spine_compute_layernorm_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

template <bool with_skip>
void SpineLayerNormOperator<with_skip>::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();
    if (node_type == "RMSNormalization" || node_type.find("Simplified") != std::string::npos) {
        simplified_ = true;
    }

    // input, skip, gamma, beta, bias
    // out, mean, inv_mean_square, skipout
    input_tensors_.resize(5);
    output_tensors_.resize(4);

    auto input_count = GetNode()->InputCount();

    input_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Input(0));
    if constexpr (with_skip) {
        input_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Input(1));
        input_tensors_[2].tensor = subgraph_executor.GetMemory(GetNode()->Input(2));

        if (simplified_) {
            input_tensors_[3].tensor = nullptr;
            input_tensors_[4].tensor = input_count > 3 ? subgraph_executor.GetMemory(GetNode()->Input(3)) : nullptr;
        } else {
            input_tensors_[3].tensor = input_count > 3 ? subgraph_executor.GetMemory(GetNode()->Input(3)) : nullptr;
            input_tensors_[4].tensor = input_count > 4 ? subgraph_executor.GetMemory(GetNode()->Input(4)) : nullptr;
        }
    } else {
        input_tensors_[1].tensor = nullptr;
        input_tensors_[2].tensor = input_count > 1 ? subgraph_executor.GetMemory(GetNode()->Input(1)) : nullptr;
        if (simplified_) {
            input_tensors_[3].tensor = nullptr;
            input_tensors_[4].tensor = nullptr;
        } else {
            input_tensors_[3].tensor = input_count > 2 ? subgraph_executor.GetMemory(GetNode()->Input(2)) : nullptr;
            input_tensors_[4].tensor = nullptr;
        }
    }

    axis_    = GetAxis(GetNode(), axis_);
    epsilon_ = GetAttributes(GetNode(), "epsilon", std::optional<float>(epsilon_));

    ReCompile(subgraph_executor);

    size_t output_idx = 0;
    for (; output_idx < GetNode()->OutputCount(); ++output_idx) {
        // Optional outputs may be omitted by the model, in which case the graph stores a null
        // tensor for that slot. Dereferencing it would crash, so leave the entry empty instead.
        if (GetNode()->Outputs()[output_idx] == nullptr) {
            output_tensors_[output_idx].tensor = nullptr;
            continue;
        }
        auto & output_desc                 = GetNode()->Output(output_idx);
        output_tensors_[output_idx].tensor = subgraph_executor.GetMemory(output_desc);
    }
    for (; output_idx < output_tensors_.size(); ++output_idx) {
        output_tensors_[output_idx].tensor = nullptr;
    }

    if constexpr (!with_skip) {
        if (!simplified_ && node_type == "LayerNormalization") {
            is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);
        }
    }
}

template <bool with_skip>
void SpineLayerNormOperator<with_skip>::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_dims  = input_memory->tensor_info.shape;
    auto output_type  = input_memory->tensor_info.data_type;

    auto format_axis = axis_ < 0 ? axis_ + output_dims.size() : axis_;

    int64_t batch =
        std::accumulate(output_dims.begin(), output_dims.begin() + format_axis, 1, std::multiplies<int64_t>());

    for (size_t output_idx = 0; output_idx < GetNode()->OutputCount(); ++output_idx) {
        // Skip optional outputs the model omitted; there is no tensor to describe for them.
        if (GetNode()->Outputs()[output_idx] == nullptr) {
            continue;
        }
        if (output_idx == 0 || output_idx == 3) {
            // layernorm output for 0, and skip output for 3
            subgraph_executor.SetMemory(GetNode()->Output(output_idx), OnnxTensorInfo(output_type, output_dims),
                                        nullptr);
        } else {
            subgraph_executor.SetMemory(GetNode()->Output(output_idx),
                                        OnnxTensorInfo(::spacemit::core::SpineDType::kFloat32, { batch }), nullptr);
        }
    }
}

template <bool with_skip>
void SpineLayerNormOperator<with_skip>::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto __kernel_dispatch = [&]() {
        {
            auto * dispatch = new SpineLayerNormImpl<with_skip>(subgraph_executor);
            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
        }
        {
            // TODO Ref dispatch
        }
        return false;
    };
    __kernel_dispatch();
}

ADD_SPINE_OPERATOR_IMPL(LayerNormalization, SpineLayerNormOperator<false>)
ADD_SPINE_OPERATOR_IMPL(RMSNormalization, SpineLayerNormOperator<false>)
ADD_SPINE_OPERATOR_IMPL(SimplifiedLayerNormalization, SpineLayerNormOperator<false>)
ADD_SPINE_OPERATOR_IMPL(SkipLayerNormalization, SpineLayerNormOperator<true>)
ADD_SPINE_OPERATOR_IMPL(SkipSimplifiedLayerNormalization, SpineLayerNormOperator<true>)

}  // namespace spacemit::operators
