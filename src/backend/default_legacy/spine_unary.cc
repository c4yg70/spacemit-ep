// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_unary.h"

#include "backend/default_legacy/impl/spine_compute_unary_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

namespace {

bool SupportUnaryQDQ(const std::string & unary_op_type) {
    return unary_op_type == "Relu" || unary_op_type == "LeakyRelu" || unary_op_type == "Tanh" ||
           unary_op_type == "Sigmoid" || unary_op_type == "Clip" || unary_op_type == "HardSigmoid" ||
           unary_op_type == "Swish" || unary_op_type == "HardSwish" || unary_op_type == "Elu" ||
           unary_op_type == "Gelu";
}

}  // namespace

void SpineUnaryOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   unary_op_type = GetNode()->OpType();
    auto & input_desc    = GetNode()->Input(0);
    input_tensors_.resize(1);
    output_tensors_.resize(1);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    if (unary_op_type == "LeakyRelu") {
        alpha_ = 0.01f;
    } else if (unary_op_type == "HardSigmoid") {
        alpha_ = 0.2f;
        beta_  = 0.5f;
    } else if (unary_op_type == "HardSwish") {
        alpha_ = 1.0f / 6.0f;
        beta_  = 0.5f;
    } else if (unary_op_type == "Elu") {
        alpha_ = 1.0f;
    } else if (unary_op_type == "Swish") {
        alpha_ = 1.0f;
    } else if (unary_op_type == "Celu") {
        alpha_ = 1.0f;
    }

    if (unary_op_type == "Selu") {
        alpha_ = GetAttributes(GetNode(), "alpha", std::optional<float>(1.67326f));
        beta_  = GetAttributes(GetNode(), "gamma", std::optional<float>(1.0507f));
    } else {
        alpha_ = GetAttributes(GetNode(), "alpha", std::optional<float>(alpha_));
        beta_  = GetAttributes(GetNode(), "beta", std::optional<float>(beta_));
    }

    max_         = GetAttributes(GetNode(), "max", std::optional<float>(max_));
    min_         = GetAttributes(GetNode(), "min", std::optional<float>(min_));
    approximate_ = GetAttributes(GetNode(), "approximate", approximate_);

    if (unary_op_type == "Clip" && GetNode()->InputCount() == 3) {
        auto & input_min_desc   = GetNode()->Input(1);
        auto & input_max_desc   = GetNode()->Input(2);
        auto   input_min_memory = subgraph_executor.GetMemory(input_min_desc);
        auto   input_max_memory = subgraph_executor.GetMemory(input_max_desc);

        SPINE_EXPECT(input_min_memory->GetBufferRaw() != nullptr && input_max_memory->GetBufferRaw() != nullptr,
                     "clip operator must have input_min and input_max");

        switch (core::DTypeKey(input_min_memory->tensor_info.dtype)) {
            case core::DTypeKey(core::dtype::kFloat32):
                min_ = input_min_memory->GetData<float>();
                max_ = input_max_memory->GetData<float>();
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                min_ = static_cast<float>(input_min_memory->GetData<_spe_fp16_>());
                max_ = static_cast<float>(input_max_memory->GetData<_spe_fp16_>());
                break;
            case core::DTypeKey(core::dtype::kInt8):
                min_ = input_min_memory->GetData<int8_t>();
                max_ = input_max_memory->GetData<int8_t>();
                break;
            case core::DTypeKey(core::dtype::kUInt8):
                min_ = input_min_memory->GetData<uint8_t>();
                max_ = input_max_memory->GetData<uint8_t>();
                break;
            default:
                throw std::invalid_argument("input_min and input_max must be float, float16, int8 or uint8");
        }
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = SupportUnaryQDQ(unary_op_type) && CheckQDQCommon(subgraph_executor, 1, 1);
}

void SpineUnaryOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto in_memory   = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_dims = in_memory->tensor_info.shape;
    auto output_type = in_memory->tensor_info.dtype;
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineUnaryOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (is_static_quantized_) {
        auto * dispatch = new SpineUnaryImpl<true>(subgraph_executor);
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        auto * dispatch = new SpineUnaryImpl<false>(subgraph_executor);
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    }
}

ADD_SPINE_OPERATOR_IMPL(Relu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(LeakyRelu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(HardSigmoid, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(HardSwish, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Sigmoid, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Swish, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Gelu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Elu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Celu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Selu, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Clip, SpineUnaryOperator)

ADD_SPINE_OPERATOR_IMPL(Sqrt, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(RSqrt, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Abs, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Neg, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Log, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Erf, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Reciprocal, SpineUnaryOperator)

ADD_SPINE_OPERATOR_IMPL(Softplus, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Softsign, SpineUnaryOperator)

ADD_SPINE_OPERATOR_IMPL(Sin, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Cos, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Tan, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Sinh, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Cosh, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Tanh, SpineUnaryOperator)

ADD_SPINE_OPERATOR_IMPL(Floor, SpineUnaryOperator)
ADD_SPINE_OPERATOR_IMPL(Ceil, SpineUnaryOperator)
}  // namespace spacemit::operators
