// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License

#include "backend/default_legacy/spine_slice.h"

#include "backend/default_legacy/impl/spine_compute_slice_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

static void ComputeContiguousStrides(const SpineDims & dims, SpineDims & strides) {
    strides.resize(dims.size());
    int64_t acc = 1;
    for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
        strides[i] = acc;
        acc *= dims[i];
    }
}

}  // namespace

void SpineSliceImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto *     x_memory = operator_impl->GetInputTensor(0).tensor;
    const auto dt       = x_memory->tensor_info.data_type;
    type_size           = ::spacemit::core::SpineDTypeToBytes(dt);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    switch (type_size) {
        case 1:
            memcpy2d_fn = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint8_t));
            break;
        case 2:
            memcpy2d_fn = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint16_t));
            break;
        case 4:
            memcpy2d_fn = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint32_t));
            break;
        case 8:
            memcpy2d_fn = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint64_t));
            break;
        default:
            memcpy2d_fn = nullptr;
            break;
    }
}

void SpineSliceImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * slice_op = static_cast<SpineSliceOperator *>(operator_impl);

    input_dims  = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    output_dims = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    ComputeContiguousStrides(input_dims, input_strides);
    ComputeContiguousStrides(output_dims, output_strides);

    starts_full = slice_op->StartsFull();
    steps_full  = slice_op->StepsFull();

    const int64_t rank = static_cast<int64_t>(output_dims.size());

    mode = Mode::Element;
    if (rank > 0) {
        const int64_t step_last = steps_full[rank - 1];
        const int64_t step_prev = (rank >= 2) ? steps_full[rank - 2] : 0;

        if (rank >= 2 && step_last == 1 && step_prev == 1 && memcpy2d_fn != nullptr) {
            mode = Mode::Memcpy2D;
        } else if (step_last == 1) {
            mode = Mode::RowMemcpy;
        }
    }

    row_dims.clear();
    row_strides.clear();
    prefix_dims.clear();
    prefix_strides.clear();

    if (mode == Mode::Memcpy2D) {
        width_elems = output_dims[rank - 1];
        height      = output_dims[rank - 2];
        blocks      = 1;
        for (int64_t d = 0; d <= rank - 3; ++d) {
            blocks *= output_dims[d];
        }

        work_items = blocks;

        src_row_stride_bytes = input_dims[rank - 1] * type_size;
        dst_row_stride_bytes = width_elems * type_size;

        if (rank > 2) {
            prefix_dims.resize(rank - 2);
            for (int64_t d = 0; d <= rank - 3; ++d) {
                prefix_dims[d] = output_dims[d];
            }
            prefix_strides.resize(prefix_dims.size(), 1);
            for (int i = static_cast<int>(prefix_dims.size()) - 2; i >= 0; --i) {
                prefix_strides[i] = prefix_strides[i + 1] * prefix_dims[i + 1];
            }
        }

        kernel_function = [this, rank](void * input, void * output, int64_t b0, int64_t b1) {
            auto * in_base  = reinterpret_cast<uint8_t *>(input);
            auto * out_base = reinterpret_cast<uint8_t *>(output);

            const int64_t block_out_elems = height * width_elems;

            for (int64_t b = b0; b < b1; ++b) {
                int64_t in_elem_off = 0;

                if (rank > 2) {
                    for (int64_t d = 0; d <= rank - 3; ++d) {
                        const int64_t idx    = (b / prefix_strides[d]) % prefix_dims[d];
                        const int64_t in_idx = starts_full[d] + idx * steps_full[d];
                        in_elem_off += in_idx * input_strides[d];
                    }
                }

                const int64_t in_idx_r2 = starts_full[rank - 2];
                const int64_t in_idx_r1 = starts_full[rank - 1];
                in_elem_off += in_idx_r2 * input_strides[rank - 2];
                in_elem_off += in_idx_r1 * input_strides[rank - 1];

                const int64_t out_elem_off = b * block_out_elems;

                const int64_t src_off_bytes = in_elem_off * type_size;
                const int64_t dst_off_bytes = out_elem_off * type_size;

                if (memcpy2d_fn) {
                    memcpy2d_fn(in_base, src_off_bytes, src_row_stride_bytes, out_base, dst_off_bytes,
                                dst_row_stride_bytes, height, width_elems);
                } else {
                    for (int64_t r = 0; r < height; ++r) {
                        spe_memcpy(out_base + dst_off_bytes + r * dst_row_stride_bytes,
                                   in_base + src_off_bytes + r * src_row_stride_bytes, dst_row_stride_bytes);
                    }
                }
            }
        };

        return;
    }

    if (mode == Mode::RowMemcpy) {
        row_width_elems = output_dims[rank - 1];
        row_bytes       = row_width_elems * type_size;

        rows = 1;
        for (int64_t d = 0; d <= rank - 2; ++d) {
            rows *= output_dims[d];
        }
        work_items = rows;

        row_dims.resize(rank - 1);
        for (int64_t d = 0; d <= rank - 2; ++d) {
            row_dims[d] = output_dims[d];
        }
        row_strides.resize(row_dims.size(), 1);
        for (int i = static_cast<int>(row_dims.size()) - 2; i >= 0; --i) {
            row_strides[i] = row_strides[i + 1] * row_dims[i + 1];
        }

        kernel_function = [this, rank](void * input, void * output, int64_t r0, int64_t r1) {
            auto * in_base  = reinterpret_cast<uint8_t *>(input);
            auto * out_base = reinterpret_cast<uint8_t *>(output);

            for (int64_t row = r0; row < r1; ++row) {
                int64_t in_elem_off = 0;

                for (int64_t d = 0; d <= rank - 2; ++d) {
                    const int64_t idx    = (row / row_strides[d]) % row_dims[d];
                    const int64_t in_idx = starts_full[d] + idx * steps_full[d];
                    in_elem_off += in_idx * input_strides[d];
                }

                in_elem_off += starts_full[rank - 1];

                const int64_t out_elem_off  = row * row_width_elems;
                const int64_t src_off_bytes = in_elem_off * type_size;
                const int64_t dst_off_bytes = out_elem_off * type_size;

                spe_memcpy(out_base + dst_off_bytes, in_base + src_off_bytes, row_bytes);
            }
        };

        return;
    }

    work_items = ::spacemit::core::ShapeSize(output_dims);

    kernel_function = [this, rank](void * input, void * output, int64_t l0, int64_t l1) {
        auto * in_base  = reinterpret_cast<uint8_t *>(input);
        auto * out_base = reinterpret_cast<uint8_t *>(output);

        for (int64_t l = l0; l < l1; ++l) {
            int64_t in_elem_off = 0;

            for (int64_t d = 0; d < rank; ++d) {
                const int64_t idx    = (l / output_strides[d]) % output_dims[d];
                const int64_t in_idx = starts_full[d] + idx * steps_full[d];
                in_elem_off += in_idx * input_strides[d];
            }

            const int64_t src_off_bytes = in_elem_off * type_size;
            const int64_t dst_off_bytes = l * type_size;

            spe_memcpy(out_base + dst_off_bytes, in_base + src_off_bytes, type_size);
        }
    };
}

bool SpineSliceImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineSliceImpl::operator()(SpineComputeContext *       context,
                                SpineOperatorPackedTensor * input_tensors,
                                int64_t                     input_tensor_size,
                                SpineOperatorPackedTensor * output_tensors,
                                int64_t                     output_tensor_size,
                                void *                      prologue_args,
                                void *                      epilogue_args) {
    void * input    = input_tensors[0].tensor->GetBufferRaw();
    void * output   = output_tensors[0].tensor->GetBufferRaw();
    auto * dispatch = static_cast<SpineSliceImpl *>(this);

    const int64_t total = dispatch->work_items;
    if (total <= 0) {
        return;
    }

    auto ith = context->tid;
    auto nth = context->tnum;

    std::array<int64_t, 1> parallel_loop_range{ total };

    if (dispatch->mode == SpineSliceImpl::Mode::Element) {
        nth = (total < 128) ? 1 : nth;
    } else {
        int64_t work_bytes = 0;
        if (dispatch->mode == SpineSliceImpl::Mode::Memcpy2D) {
            work_bytes = total * dispatch->height * dispatch->width_elems * dispatch->type_size;
        } else {
            work_bytes = total * dispatch->row_bytes;
        }
        // Copy modes may have a small item count but still move large contiguous blocks.
        nth = (work_bytes < 1024) ? 1 : nth;
    }
    nth = (nth > total) ? total : nth;
    if (ith >= nth) {
        return;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);
            dispatch->kernel_function(input, output, start, end);
        },
        nullptr);
}

}  // namespace spacemit::operators
