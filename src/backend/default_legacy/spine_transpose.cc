// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_transpose.h"

#include "backend/default_legacy/impl/spine_compute_permute_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_qlinear.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

bool IsTransposeMovingSingleAxis(const std::vector<int64_t> & permutations, int64_t & from, int64_t & to) {
    auto check_moved_outwards = [&permutations](int64_t cur, int64_t moved_from) {
        int64_t expected = cur - 1;
        for (int64_t end = permutations.size(); cur < end; ++cur) {
            if (permutations[cur] != expected) {
                return false;
            }
            if (cur == moved_from) {
                ++expected;
            }

            ++expected;
        }

        return true;
    };

    auto check_moved_inwards = [&permutations](int64_t cur, int64_t & moved_to) {
        int64_t started_at = cur;
        int64_t expected   = cur + 1;
        moved_to           = std::numeric_limits<int64_t>::max();
        for (int64_t end = permutations.size(); cur < end; ++cur) {
            if (permutations[cur] != expected) {
                if (started_at != permutations[cur]) {
                    return false;
                }

                moved_to = cur;
            } else {
                ++expected;
            }
        }
        return moved_to != std::numeric_limits<int64_t>::max();
    };

    bool single_axis_moved = false;
    for (int64_t i = 0, end = permutations.size(); i < end; ++i) {
        int64_t axis = permutations[i];

        if (axis != i) {
            if (check_moved_outwards(i + 1, axis)) {
                single_axis_moved = true;
                to                = i;
                from              = axis;
            } else if (check_moved_inwards(i, to)) {
                single_axis_moved = true;
                from              = i;
            }

            break;
        }
    }

    return single_axis_moved;
}

void SpineTransposeOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    SPINE_EXPECT(input_tensors_[0].tensor != nullptr, "transpose input tensor must not be null");

    perm_ = GetAttributes(GetNode(), "perm", std::optional<SpineDims>(SpineDims{}));
    if (perm_.empty() && !input_tensors_.empty() && input_tensors_[0].tensor != nullptr) {
        const auto & in_shape = input_tensors_[0].tensor->tensor_info.shape;
        perm_.reserve(in_shape.size());
        for (int64_t axis = static_cast<int64_t>(in_shape.size()) - 1; axis >= 0; --axis) {
            perm_.push_back(axis);
        }
    }

    if (node_type == "TransposeExpand") {
        pads_ = GetPads(GetNode(), ConvPoolShape::SHAPE_2D);
    }

    SPINE_EXPECT(input_tensors_[0].tensor->tensor_info.shape.size() == perm_.size(),
                 "invalid perm, input shape size {} is not equal to perm size {}",
                 input_tensors_[0].tensor->tensor_info.shape.size(), perm_.size());

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);

    // Only the DynamicQuantizeLSTM rewrite marks Transpose as a fold candidate.
    // That node must fold here: the runtime permute kernel's blocked path has
    // no TCM in this compile context and faults on K1. Folding every candidate
    // Transpose also hits QDQ layout transposes in deeplabv3plus_resnet50.q
    // and leaves garbage weights. DequantizeLinear marks the OnnxTensorData
    // constant, not the SpineTensor.
    const bool input_folded       = input_desc.IsConstant() || input_tensors_[0].tensor->IsConstant();
    const bool lstm_weight_layout = !is_static_quantized_ &&
                                    input_tensors_[0].tensor->tensor_info.data_type == SpineDType::kFloat32 &&
                                    perm_.size() == 3 && perm_[0] == 0 && perm_[1] == 2 && perm_[2] == 1;
    if (GetNode()->IsFoldConstantCandidate()) {
        SPINE_EXPECT(lstm_weight_layout, "LSTM weight Transpose fold candidate has unexpected layout");
        SPINE_EXPECT(input_folded, "LSTM weight Transpose fold candidate input is not constant");
        is_fold_constant_ = true;
        is_static_const_  = true;
    }

    const bool is_identity_perm =
        std::all_of(perm_.begin(), perm_.end(), [idx = int64_t{ 0 }](int64_t axis) mutable { return axis == idx++; });

    if (is_identity_perm) {
        TryOverlap(0, 0);
    }
}

void SpineTransposeOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();
    if (node_type == "TransposeExpand") {
        auto * dispatch = new SpinePermuteExpandImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            SetComputeDispatch(dispatch);
            dispatch->Dispatch(subgraph_executor, this);
        } else {
            delete dispatch;
        }
    } else {
        auto * dispatch = new SpinePermuteImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            SetComputeDispatch(dispatch);
            dispatch->Dispatch(subgraph_executor, this);
        } else {
            delete dispatch;
        }
    }
}

void SpineTransposeOperator::DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * output_tensor = GetOutputTensor(0).tensor;
    if (output_tensor->IsDominated()) {
        SPINE_THROW_EX("node {0} must be non-dominated for fold constant", this->GetNode()->Name());
    }
    subgraph_executor.AllocateOnnxTensorData(*output_tensor);
    output_tensor->SetConstant();

    // This context has no TCM. The permute kernel's blocked path memcpy's
    // through that buffer and faults on K1, so fold the constant on the host.
    auto *        input_tensor = GetInputTensor(0).tensor;
    const auto &  in_shape     = input_tensor->tensor_info.shape;
    const auto &  out_shape    = output_tensor->tensor_info.shape;
    const int64_t rank         = static_cast<int64_t>(perm_.size());
    const int64_t elem_bytes   = ::spacemit::core::SpineDTypeToBytes(input_tensor->tensor_info.data_type);
    const int64_t numel        = input_tensor->tensor_info.numel;
    SPINE_EXPECT(numel == output_tensor->tensor_info.numel, "transpose fold numel mismatch");
    SPINE_EXPECT(rank == static_cast<int64_t>(in_shape.size()) && rank == static_cast<int64_t>(out_shape.size()),
                 "transpose fold rank mismatch");

    std::vector<int64_t> in_stride(static_cast<size_t>(rank), 1);
    for (int64_t axis = rank - 2; axis >= 0; --axis) {
        in_stride[static_cast<size_t>(axis)] =
            in_stride[static_cast<size_t>(axis + 1)] * in_shape[static_cast<size_t>(axis + 1)];
    }

    auto * src = input_tensor->GetBuffer<uint8_t>();
    auto * dst = output_tensor->GetBuffer<uint8_t>();
    SPINE_EXPECT(src != nullptr && dst != nullptr, "transpose fold missing buffer");

    std::vector<int64_t> coord(static_cast<size_t>(rank), 0);
    for (int64_t out_index = 0; out_index < numel; ++out_index) {
        int64_t in_index = 0;
        for (int64_t axis = 0; axis < rank; ++axis) {
            in_index +=
                coord[static_cast<size_t>(axis)] * in_stride[static_cast<size_t>(perm_[static_cast<size_t>(axis)])];
        }
        std::memcpy(dst + out_index * elem_bytes, src + in_index * elem_bytes, static_cast<size_t>(elem_bytes));
        for (int64_t axis = rank - 1; axis >= 0; --axis) {
            auto a = static_cast<size_t>(axis);
            if (++coord[a] < out_shape[a]) {
                break;
            }
            coord[a] = 0;
        }
    }
}

void SpineTransposeOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto   node_type    = GetNode()->OpType();
    auto   input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto & input_shape  = input_memory->tensor_info.shape;
    auto   output_dims  = SpineDims(input_shape.size());
    auto   output_type  = input_memory->tensor_info.data_type;

    for (size_t i = 0; i < perm_.size(); ++i) {
        output_dims[i] = input_shape[perm_[i]];
    }

    if (node_type == "TransposeExpand") {
        if (output_dims.size() != 4 && pads_.size() != 4) {
            throw std::invalid_argument("invalid output dims size");
        }

        output_dims[1] = output_dims[1] + pads_[0] + pads_[1];
        output_dims[2] = output_dims[2] + pads_[2] + pads_[3];
        output_dims[3] = ::spacemit::utils::ceil_align(output_dims[3], channel_align_);
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

ADD_SPINE_OPERATOR_IMPL(Transpose, SpineTransposeOperator)
ADD_SPINE_OPERATOR_IMPL(TransposeExpand, SpineTransposeOperator)
}  // namespace spacemit::operators
