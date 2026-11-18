// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_gemm.h"

#include "backend/default_legacy/impl/spine_compute_dense_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

bool IsGemmWithBinary(const std::string & node_type) {
    return node_type == "GemmWithBinary" || node_type == "BatchGemmWithBinary";
}

bool IsBatchGemm(const std::string & node_type) {
    return node_type == "BatchGemm" || node_type == "BatchGemmWithBinary";
}

}  // namespace

void SpineGemmOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto node_type   = GetNode()->OpType();
    const bool with_binary = IsGemmWithBinary(node_type);

    input_tensors_.resize(GetNode()->InputCount());
    output_tensors_.resize(1);

    auto & input_desc        = GetNode()->Input(0);
    auto & input_weight_desc = GetNode()->Input(1);
    auto & output_desc       = GetNode()->Output(0);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    input_tensors_[1].tensor = subgraph_executor.GetMemory(input_weight_desc);

    if (GetNode()->InputCount() >= 3) {
        auto & input_bias_desc   = GetNode()->Input(2);
        input_tensors_[2].tensor = subgraph_executor.GetMemory(input_bias_desc);
    }
    if (with_binary) {
        SPINE_EXPECT(GetNode()->InputCount() == 4, "{0} expects four inputs", node_type);
        input_tensors_[3].tensor = subgraph_executor.GetMemory(GetNode()->Input(3));
    }

    alpha_   = GetAttributes(GetNode(), "alpha", std::optional<float>(alpha_));
    beta_    = GetAttributes(GetNode(), "beta", std::optional<float>(beta_));
    trans_a_ = GetAttributes(GetNode(), "transA", std::optional<int64_t>(trans_a_));
    trans_b_ = GetAttributes(GetNode(), "transB", std::optional<int64_t>(trans_b_));

    // for conv attrs wrap
    kernel_shape_ = { 1 };
    strides_      = { 1 };
    pads_         = { 0, 0 };
    dilations_    = { 1 };
    group_        = 1;

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    if (with_binary) {
        SPINE_EXPECT(input_tensors_[0].tensor != nullptr, "{0}: input tensor is missing", node_type);
        SPINE_EXPECT(input_tensors_[1].tensor != nullptr, "{0}: weight tensor is missing", node_type);
        SPINE_EXPECT(input_tensors_[2].tensor != nullptr, "{0}: bias tensor is missing", node_type);
        SPINE_EXPECT(input_tensors_[3].tensor != nullptr, "{0}: residual tensor is missing", node_type);
        SPINE_EXPECT(output_tensors_[0].tensor != nullptr, "{0}: output tensor is missing", node_type);
        SPINE_EXPECT(subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100 &&
                         input_tensors_[0].tensor->tensor_info.data_type == SpineDType::kFloat16 &&
                         input_tensors_[1].tensor->tensor_info.data_type == SpineDType::kFloat16 &&
                         input_tensors_[2].tensor->tensor_info.data_type == SpineDType::kFloat16 &&
                         input_tensors_[3].tensor->tensor_info.data_type == SpineDType::kFloat16 &&
                         output_tensors_[0].tensor->tensor_info.data_type == SpineDType::kFloat16,
                     "{0} requires the A100 fp16 custom MMT4D path", node_type);
        SPINE_EXPECT(GetNode()->Input(1).IsConstant() && GetNode()->Input(2).IsConstant(),
                     "{0} requires constant weight and bias", node_type);
        output_tensors_[0].tensor->SetDominator(input_tensors_[3].tensor);
    } else {
        CheckQDQDense(subgraph_executor);
    }
}

void SpineGemmOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const auto node_type    = GetNode()->OpType();
    auto       input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));

    auto & input_shape  = input_tensors_[0].tensor->tensor_info.shape;
    auto & weight_shape = input_tensors_[1].tensor->tensor_info.shape;

    int64_t   cur_ic = 0;
    int64_t   cur_oc = 0;
    SpineDims dst_dims;
    if (IsBatchGemm(node_type)) {
        if (input_shape.size() < 2 || weight_shape.size() < 2) {
            SPINE_THROW_EX("BatchGemm inputs must have rank >= 2");
        }
        if (trans_a_ != 0) {
            SPINE_THROW_EX("BatchGemm transA=1 not support");
        }
        const int64_t n          = trans_b_ ? weight_shape[weight_shape.size() - 2] : weight_shape.back();
        const size_t  batch_rank = input_shape.size() - 2;
        dst_dims.assign(input_shape.begin(), input_shape.end() - 2);
        dst_dims.push_back(input_shape[input_shape.size() - 2]);
        dst_dims.push_back(n);
        if (weight_shape.size() > 2) {
            if (weight_shape.size() - 2 != batch_rank) {
                SPINE_THROW_EX("BatchGemm batch ranks must match");
            }
            for (size_t i = 0; i < batch_rank; ++i) {
                if (weight_shape[i] != 1 && weight_shape[i] != input_shape[i]) {
                    SPINE_THROW_EX("BatchGemm batch dimensions must match");
                }
            }
        } else {
            // A 2D weight is shared by every input batch.
        }
        cur_ic = input_shape.back();
        cur_oc = n;

        if (node_type == "BatchGemmWithBinary") {
            SPINE_EXPECT(input_tensors_.size() == 4 && input_tensors_[3].tensor != nullptr,
                         "BatchGemmWithBinary residual tensor is missing");
            const auto & residual_shape = input_tensors_[3].tensor->tensor_info.shape;
            SPINE_EXPECT(residual_shape == dst_dims,
                         "BatchGemmWithBinary residual shape does not match BatchGemm output");
        }
    } else {
        dst_dims.resize(2);

        if (input_shape.size() != 2 && input_shape.size() != 1) {
            SPINE_THROW_EX("input shape rank error, must be 2 or 1");
        }

        if (weight_shape.size() != 2 && weight_shape.size() != 1) {
            SPINE_THROW_EX("weight shape rank error, must be 2 or 1");
        }

        if (trans_a_ == 0 && trans_b_ != 0) {
            // MK @ NK
            dst_dims[0] = input_shape.size() == 1 ? 1 : input_shape[0];
            dst_dims[1] = weight_shape[0];
        } else if (trans_a_ == 0 && trans_b_ == 0) {
            // MK @ KN
            dst_dims[0] = input_shape.size() == 1 ? 1 : input_shape[0];
            dst_dims[1] = weight_shape.size() == 1 ? 1 : weight_shape[1];
        } else {
            SPINE_THROW_EX("transA=1 not support");
        }

        cur_ic = input_shape.size() == 1 ? input_shape[0] : input_shape[1];
        cur_oc = dst_dims[dst_dims.size() - 1];

        if (node_type == "GemmWithBinary") {
            SPINE_EXPECT(input_tensors_.size() == 4 && input_tensors_[3].tensor != nullptr,
                         "GemmWithBinary residual tensor is missing");
            const auto & residual_shape = input_tensors_[3].tensor->tensor_info.shape;
            SPINE_EXPECT(!residual_shape.empty() && residual_shape.back() == dst_dims.back() &&
                             ::spacemit::core::ShapeSize(residual_shape) == ::spacemit::core::ShapeSize(dst_dims),
                         "GemmWithBinary residual shape does not match Gemm output");
            dst_dims = residual_shape;
        }
    }

    if (ic_ != 0 && oc_ != 0) {
        if (ic_ != cur_ic || oc_ != cur_oc) {
            SPINE_THROW_EX("input channel or output channel is changed, {1}X{2} .vs {3}X{4}", ic_, oc_, cur_ic, cur_oc);
        }
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(input_memory->tensor_info.data_type, dst_dims),
                                nullptr);

    ic_ = cur_ic;
    oc_ = cur_oc;
}

void SpineGemmOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto __kernel_dispatch = [&]() {
        const auto node_type   = GetNode()->OpType();
        const bool with_binary = IsGemmWithBinary(node_type);
        {
            auto * dispatch = new SpineGemmDispatchMMT4D(subgraph_executor);

            if (dispatch->Support(subgraph_executor, this)) {
                dispatch->Dispatch(subgraph_executor, this);
                SetComputeDispatch(dispatch);
                return true;
            }

            delete dispatch;
            SPINE_EXPECT(!with_binary, "{0} requires the A100 fp16 custom MMT4D path", node_type);
        }
        return false;
    };
    __kernel_dispatch();
}

ADD_SPINE_OPERATOR_IMPL(Gemm, SpineGemmOperator)
ADD_SPINE_OPERATOR_IMPL(GemmWithBinary, SpineGemmOperator)
ADD_SPINE_OPERATOR_IMPL(BatchGemm, SpineGemmOperator)
ADD_SPINE_OPERATOR_IMPL(BatchGemmWithBinary, SpineGemmOperator)

}  // namespace spacemit::operators
