// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_reshape.h"
#include "backend/default_legacy/spine_compute_dispatch.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

struct SpineMemCpyDispatch : public SpineComputeDispatch {
    using SpineComputeDispatch::SpineComputeDispatch;

    void operator()(SpineComputeContext *       context,
                    SpineOperatorPackedTensor * input_tensors,
                    int64_t                     input_tensor_size,
                    SpineOperatorPackedTensor * output_tensors,
                    int64_t                     output_tensor_size,
                    void *                      prologue_args,
                    void *                      epilogue_args) override {
        auto ith = context->tid;
        auto nth = context->tnum;

        auto * input  = reinterpret_cast<int8_t *>(input_tensors[0].tensor->GetBufferRaw());
        auto * output = reinterpret_cast<int8_t *>(output_tensors[0].tensor->GetBufferRaw());

        constexpr int64_t element_blk_size = 1024;
        int64_t           element_blk      = ::spacemit::utils::ceil_divide(numel, element_blk_size);

        schedule::ParallelScheduleForRange<1>(
            ith, nth, { element_blk },
            [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
                const auto out_n_start = std::min(std::get<0>(range_index_cur[0]) * element_blk_size, numel);
                const auto out_n_end   = std::min(std::get<1>(range_index_cur[0]) * element_blk_size, numel);

                if (out_n_end > out_n_start) {
                    spe_memcpy(output + out_n_start * input_output_byte_size,
                               input + out_n_start * input_output_byte_size,
                               (out_n_end - out_n_start) * input_output_byte_size);
                }
            },
            nullptr);
    };

    void Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override {
        auto out_memory  = operator_impl->GetOutputTensor(0).tensor;
        auto output_type = out_memory->tensor_info.data_type;

        input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);
    }

    void ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) override {
        auto   out_memory = operator_impl->GetOutputTensor(0).tensor;
        auto & out_dims   = out_memory->tensor_info.shape;
        numel             = std::accumulate(out_dims.begin(), out_dims.end(), 1, std::multiplies<int64_t>());
    }

    int64_t input_output_byte_size{ 0 };

    int64_t numel{ 0 };
};

void ReshapeHelper(const SpineDims & input_shape, SpineDims & requested_shape, bool allow_zero = false) {
    const auto input_shape_size =
        std::accumulate(input_shape.begin(), input_shape.end(), 1, std::multiplies<int64_t>());
    auto      nDims       = requested_shape.size();
    ptrdiff_t unknown_dim = -1;
    int64_t   size        = 1;
    for (size_t i = 0; i < nDims; ++i) {
        if (requested_shape[i] < -1) {
            throw std::invalid_argument("A dimension cannot be less than -1, got " +
                                        std::to_string(requested_shape[i]));
        }
        if (requested_shape[i] == -1) {
            if (unknown_dim != -1) {
                throw std::invalid_argument("At most one dimension can be -1.");
            }
            unknown_dim = i;
        } else {
            if (allow_zero && requested_shape[i] == 0) {
                if (i >= input_shape.size()) {
                    throw std::invalid_argument(
                        "The dimension with value zero exceeds"
                        " the dimension size of the input tensor.");
                }
                requested_shape[i] = input_shape[i];
            }
            size *= requested_shape[i];
        }
    }

    if (unknown_dim != -1) {
        // calculate unknown dimension
        if (size == 0 || (input_shape_size % size) != 0) {
            throw std::invalid_argument("The input tensor cannot be reshaped to the requested shape.");
        }
        requested_shape[unknown_dim] = input_shape_size / size;
    } else {
        // check if the output shape is valid.
        if (size != input_shape_size) {
            throw std::invalid_argument("The input tensor cannot be reshaped to the requested shape.");
        }
    }
}
}  // namespace

void SpineReshapeOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc  = GetNode()->Input(0);
    auto & output_desc = GetNode()->Output(0);

    input_tensors_.resize(1);
    output_tensors_.resize(1);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    allowzero_ = true;  // GetAttributes(GetNode(), "allowzero", std::optional<int64_t>(1)) == 1;

    axis_ = GetAxis(GetNode(), axis_);

    axes_ = GetAttributes(GetNode(), "axes", SpineDims{});

    shape_ = GetAttributes(GetNode(), "shape", SpineDims{});

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);

    is_static_quantized_ = CheckQDQCommon(subgraph_executor, 1, 1);

    TryOverlap(0, 0);
}

void SpineReshapeOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto in_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto node_type = GetNode()->OpType();

    auto input_dims  = in_memory->tensor_info.shape;
    auto output_type = in_memory->tensor_info.data_type;

    auto input_rank = in_memory->IsScalar() ? 0 : input_dims.size();

    SpineDims output_dims;
    output_dims.reserve(input_rank + 8);

    if (node_type == "Reshape") {
        output_dims.assign(shape_.begin(), shape_.end());
        auto reshape_memory = subgraph_executor.GetMemory(GetNode()->Input(1));

        if (reshape_memory != nullptr && reshape_memory->GetBufferRaw() != nullptr) {
            SPINE_EXPECT(reshape_memory->tensor_info.data_type == SpineDType::kInt64,
                         "reshape shape data type is not i64");
            auto * reshape_memory_ptr = reshape_memory->GetBuffer<int64_t>();
            auto   num_shape_dims     = reshape_memory->tensor_info.shape[0];
            output_dims.resize(num_shape_dims);
            for (size_t i = 0; i < num_shape_dims; ++i) {
                output_dims[i] = reshape_memory_ptr[i];
            }
        }

        ReshapeHelper(input_dims, output_dims, allowzero_);
    } else if (node_type == "Flatten") {
        auto format_axis = axis_ < 0 ? axis_ + input_rank : axis_;
        output_dims.resize(2);
        output_dims[0] =
            std::accumulate(input_dims.begin(), input_dims.begin() + format_axis, 1, std::multiplies<int64_t>());
        output_dims[1] =
            std::accumulate(input_dims.begin() + format_axis, input_dims.end(), 1, std::multiplies<int64_t>());
    } else if (node_type == "Squeeze") {
        auto squeeze_axes           = axes_;
        auto axes_memory            = subgraph_executor.GetMemory(GetNode()->Input(1));
        bool remove_all_single_dims = false;

        if (axes_memory != nullptr && axes_memory->GetBufferRaw() != nullptr) {
            SPINE_EXPECT(axes_memory->tensor_info.data_type == SpineDType::kInt64, "squeeze axes data type is not i64");
            auto * axes_memory_ptr = axes_memory->GetBuffer<int64_t>();
            auto   num_axes        = axes_memory->tensor_info.shape[0];
            squeeze_axes.resize(num_axes);
            for (size_t i = 0; i < num_axes; i++) {
                squeeze_axes[i] = axes_memory_ptr[i] < 0 ? axes_memory_ptr[i] + input_rank : axes_memory_ptr[i];
            }
        }

        remove_all_single_dims = squeeze_axes.size() == 0;

        output_dims.clear();
        if (remove_all_single_dims) {
            for (size_t i = 0; i < input_rank; i++) {
                if (input_dims[i] != 1) {
                    output_dims.push_back(input_dims[i]);
                }
            }
        } else {
            auto output_rank = input_rank - squeeze_axes.size();
            output_dims.resize(output_rank);
            std::sort(squeeze_axes.begin(), squeeze_axes.end());

            int64_t offset = 0;
            for (size_t i = 0; i < input_rank; i++) {
                if (offset < squeeze_axes.size() && squeeze_axes[offset] == i) {
                    if (input_dims[i] != 1) {
                        SPINE_THROW_EX("squeeze axis {0} is not 1 .vs {1}", i, input_dims[i]);
                    }
                    offset++;
                } else {
                    output_dims[i - offset] = input_dims[i];
                }
            }
        }
    } else if (node_type == "Unsqueeze") {
        SpineDims squeeze_axes = axes_;
        auto      axes_memory  = subgraph_executor.GetMemory(GetNode()->Input(1));

        if (axes_memory != nullptr && axes_memory->GetBufferRaw() != nullptr) {
            SPINE_EXPECT(axes_memory->tensor_info.data_type == SpineDType::kInt64,
                         "unsqueeze axes data type is not i64");
            auto * axes_memory_ptr = axes_memory->GetBuffer<int64_t>();
            auto   num_axes        = axes_memory->tensor_info.shape[0];
            squeeze_axes.resize(num_axes);
            for (size_t i = 0; i < num_axes; i++) {
                squeeze_axes[i] = axes_memory_ptr[i];
            }
        }
        std::sort(squeeze_axes.begin(), squeeze_axes.end());
        auto output_rank = input_rank + squeeze_axes.size();

        for (size_t i = 0; i < squeeze_axes.size(); ++i) {
            if (squeeze_axes[i] < 0) {
                squeeze_axes[i] += output_rank;
            }

            SPINE_EXPECT(squeeze_axes[i] >= 0 && squeeze_axes[i] < output_rank,
                         "unsqueeze axis {} is out of range for output rank {}", squeeze_axes[i], output_rank);
        }

        for (size_t i = 1; i < squeeze_axes.size(); ++i) {
            SPINE_EXPECT(squeeze_axes[i] != squeeze_axes[i - 1], "unsqueeze axes contain duplicate axis {}",
                         squeeze_axes[i]);
        }

        output_dims.resize(output_rank);

        if (input_rank == 0) {
            for (size_t i = 0; i < output_rank; i++) {
                output_dims[i] = 1;
            }
        } else {
            int64_t offset = 0;
            for (size_t i = 0; i < output_rank; i++) {
                if (offset < squeeze_axes.size() && squeeze_axes[offset] == i) {
                    output_dims[i] = 1;
                    offset++;
                } else {
                    output_dims[i] = input_dims[i - offset];
                }
            }
        }
    } else if (node_type == "Identity") {
        output_dims = input_dims;
    } else {
        SPINE_THROW_EX("Unsupported reshape operator type: {0}", node_type);
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
}

void SpineReshapeOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineMemCpyDispatch(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Reshape, SpineReshapeOperator)
ADD_SPINE_OPERATOR_IMPL(Flatten, SpineReshapeOperator)
ADD_SPINE_OPERATOR_IMPL(Squeeze, SpineReshapeOperator)
ADD_SPINE_OPERATOR_IMPL(Unsqueeze, SpineReshapeOperator)
ADD_SPINE_OPERATOR_IMPL(Identity, SpineReshapeOperator)
}  // namespace spacemit::operators
