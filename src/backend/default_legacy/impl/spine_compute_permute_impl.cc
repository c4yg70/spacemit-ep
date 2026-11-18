// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_permute_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_transpose.h"
#include "core/memory.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {
void decompose_permutation(const std::vector<int64_t> &          perm,
                           std::vector<std::array<int64_t, 2>> & from_to_pairs,
                           std::vector<std::vector<int64_t>> &   permutations) {
    int64_t from, to;
    bool    single_axis_moved = IsTransposeMovingSingleAxis(perm, from, to);
    if (single_axis_moved) {
        permutations.push_back(perm);
        from_to_pairs.push_back({ from, to });
        return;
    } else {
        std::vector<int64_t> new_perm(perm.size());
        size_t               offset = 0;
        for (int64_t i = 0; i < perm.size(); ++i) {
            if (perm[i] != i && offset == 0) {
                offset += 1;
                new_perm[perm.size() - offset] = i;
            } else {
                new_perm[i - offset] = i;
            }
        }

        std::vector<int64_t> next_perm;
        next_perm.reserve(perm.size());
        for (auto perm_item : perm) {
            for (int64_t i = 0; i < perm.size(); ++i) {
                if (perm_item == new_perm[i]) {
                    next_perm.push_back(i);
                }
            }
        }

        single_axis_moved = IsTransposeMovingSingleAxis(new_perm, from, to);

        if (!single_axis_moved) {
            throw std::invalid_argument("Decompose perm failed");
        }

        permutations.push_back(new_perm);
        from_to_pairs.push_back({ from, to });
        decompose_permutation(next_perm, from_to_pairs, permutations);
    }
}

constexpr int64_t STANDARD_BLOCK_BYTE_SIZE = 128;

}  // namespace

void SpinePermuteImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                SpineOperator *                   operator_impl_raw) {
    if (operator_impl_raw->is_overlap()) {
        return;
    }
    auto * operator_impl   = static_cast<SpineTransposeOperator *>(operator_impl_raw);
    auto   output_type     = operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type;
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);

    auto & perm = operator_impl->Perm();

    decompose_permutation(perm, from_to_pairs, permutations);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    kernel_function          = mlir::speir::spekernel::get_spe_permute_function(core_info_u64, input_output_byte_size);
    switch (input_output_byte_size) {
        case 1:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint8_t));
            break;
        case 2:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint16_t));
            break;
        case 4:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint32_t));
            break;
        case 8:
            memcpy2d_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint64_t));
            break;
        default:
            break;
    }

    constexpr int64_t BLOCK_BUFFER_NUM         = 3;
    int64_t           standard_block_elem_size = STANDARD_BLOCK_BYTE_SIZE / input_output_byte_size;
    permute_block_size         = standard_block_elem_size * standard_block_elem_size * input_output_byte_size;
    support_permute_block_tile = subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100 &&
                                 permute_block_size * BLOCK_BUFFER_NUM <= subgraph_executor.GetSharedMemSize();

    SPINE_EXPECT(kernel_function != nullptr, "can not find kernel function for permute operator");
    SPINE_EXPECT(memcpy2d_function != nullptr, "can not find memcpy2d function for permute operator");
}

void SpinePermuteImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    if (operator_impl->is_overlap()) {
        return;
    }
    if (permutations.size() > 1) {
        auto & input_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
        auto   numel       = ::spacemit::core::ShapeSize(input_shape);
        subgraph_executor.AllocateWorkspaceBuffer(numel * input_output_byte_size * 2);
    }
}

void SpinePermuteImpl::operator()(SpineComputeContext *       context,
                                  SpineOperatorPackedTensor * input_tensors,
                                  int64_t                     input_tensor_size,
                                  SpineOperatorPackedTensor * output_tensors,
                                  int64_t                     output_tensor_size,
                                  void *                      prologue_args,
                                  void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto & input_pkg  = input_tensors[0];
    auto & output_pkg = output_tensors[0];

    auto   input_shape  = input_pkg.tensor->tensor_info.shape;
    auto   output_shape = output_pkg.tensor->tensor_info.shape;
    auto * input_data   = input_pkg.tensor->GetBuffer<int8_t>();
    auto * output_data  = output_pkg.tensor->GetBuffer<int8_t>();
    auto   numel        = ::spacemit::core::ShapeSize(input_shape);

    int64_t batch_size = 1;
    int64_t m_size = 1, n_size = 1;
    int64_t m_axes = 1;
    int64_t n_axes = 1;
    int64_t rank   = input_shape.size();

    int64_t                 perm_index       = 0;
    auto *                  cur_input_data   = input_data;
    auto *                  cur_output_data  = output_data;
    auto *                  workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());
    std::array<int8_t *, 2> pingpong_buffer  = { workspace_buffer, workspace_buffer + numel * input_output_byte_size };
    if (from_to_pairs.size() > 1) {
        cur_output_data = pingpong_buffer[perm_index % 2];
    }
    for (auto & from_to : from_to_pairs) {
        auto from = from_to[0];
        auto to   = from_to[1];

        if (perm_index == from_to_pairs.size() - 1) {
            cur_output_data = output_data;
        }

        if (from < to) {
            batch_size = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + from);
            m_size     = input_shape[from];
            if (to == (rank - 1)) {
                m_axes = 1;
                n_size = ::spacemit::core::ShapeSize(input_shape.begin() + from + 1, input_shape.end());
                n_axes = 1;
            } else {
                m_axes = ::spacemit::core::ShapeSize(input_shape.begin() + from + 1, input_shape.begin() + to);
                n_size = input_shape[to];
                n_axes = ::spacemit::core::ShapeSize(input_shape.begin() + to + 1, input_shape.end());
            }
        } else {
            batch_size = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + to);
            n_size     = input_shape[from];
            if (from == (rank - 1)) {
                m_size = ::spacemit::core::ShapeSize(input_shape.begin() + to, input_shape.begin() + from);
                m_axes = 1;

                n_axes = 1;
            } else {
                m_size = input_shape[to];
                m_axes = ::spacemit::core::ShapeSize(input_shape.begin() + to + 1, input_shape.begin() + from);
                n_axes = ::spacemit::core::ShapeSize(input_shape.begin() + from + 1, input_shape.end());
            }
        }

        // A pure copy is only valid when moving the axis does not reorder the
        // flattened data. For from < to the output is
        // [batch][m_axes][n_size][m_size][E] against an input of
        // [batch][m_size][m_axes][n_size][E], so the copy is valid iff m_size == 1
        // or (m_axes == 1 && n_size == 1); testing `n_size * n_axes == 1` also
        // claimed a copy when only n_size == 1 while m_axes > 1, which silently
        // produced a wrong result.
        bool copy_only =
            from < to ? (m_size == 1 || (m_axes == 1 && n_size == 1)) : (n_size == 1 || (m_size * m_axes) == 1);
        if (copy_only) {
            // shape=[N,1,C], perm=[1,0,2]
            // shape=[1,H,W], perm=[1,2,0]
            // copy only
            int64_t data_byte_size = batch_size * m_size * n_size * m_axes * n_axes * input_output_byte_size;
            std::array<int64_t, 1> parallel_loop_range = { data_byte_size };
            schedule::ParallelScheduleForRange<1>(
                ith, nth, parallel_loop_range,
                [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
                    auto data_start = std::get<0>(range_index_cur[0]);
                    auto data_end   = std::get<1>(range_index_cur[0]);
                    if (data_end > data_start) {
                        spe_memcpy(cur_output_data + data_start, cur_input_data + data_start, data_end - data_start);
                    }
                },
                nullptr);
        } else {
            // A single-axis move (E == n_axes, the contiguous run) writes an output
            // whose layout is
            //   from < to : [batch][m_axes][n_size][m_size][E]
            //   from > to : [batch][n_size][m_size][m_axes][E]
            // The input is always [batch][m_size][m_axes][n_size][E]. The strides
            // below are the output-side ones; `output_n_stride` doubles as the row
            // stride handed to memcpy2d, so the batch stride is kept separate.
            const int64_t elem_bytes = input_output_byte_size;
            int64_t       output_n_stride;
            int64_t       output_m_stride;
            int64_t       output_m_axes_stride;
            int64_t       output_batch_stride;
            if (from < to) {
                output_n_stride      = elem_bytes * m_size * n_axes;
                output_m_stride      = elem_bytes * n_axes;
                output_m_axes_stride = elem_bytes * n_size * m_size * n_axes;
            } else {
                output_n_stride      = elem_bytes * m_size * m_axes * n_axes;
                output_m_stride      = elem_bytes * m_axes * n_axes;
                output_m_axes_stride = elem_bytes * n_axes;
            }
            output_batch_stride                        = elem_bytes * m_size * m_axes * n_size * n_axes;
            const int64_t          input_m_stride      = elem_bytes * n_size * n_axes * m_axes;
            std::array<int64_t, 3> parallel_loop_range = { batch_size, m_size, n_size };
            if (m_axes == 1 && n_axes == 1) {
                bool enable_permute_block_tile = support_permute_block_tile &&
                                                 input_m_stride >= STANDARD_BLOCK_BYTE_SIZE &&
                                                 output_n_stride >= STANDARD_BLOCK_BYTE_SIZE;
                if (enable_permute_block_tile) {
                    auto * tcm_buffer = reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith));

                    int64_t n_tile                            = STANDARD_BLOCK_BYTE_SIZE / input_output_byte_size;
                    int64_t m_tile                            = n_tile;
                    n_tile                                    = std::min(n_size, n_tile);
                    m_tile                                    = std::min(m_size, m_tile);
                    int64_t                m_block_count      = ::spacemit::utils::ceil_divide(m_size, m_tile);
                    int64_t                n_block_count      = ::spacemit::utils::ceil_divide(n_size, n_tile);
                    std::array<int64_t, 3> blocked_loop_range = { batch_size, m_block_count, n_block_count };
                    SPINE_KERNEL_DEBUG_PROFILE(
                        schedule::ParallelScheduleForRange<3>(
                            ith, nth, blocked_loop_range,
                            [&](std::array<std::tuple<int64_t, int64_t>, 3> & range_index_cur, void *) {
                                auto b_start       = std::get<0>(range_index_cur[0]);
                                auto b_end         = std::get<1>(range_index_cur[0]);
                                auto m_block_start = std::get<0>(range_index_cur[1]);
                                auto m_block_end   = std::get<1>(range_index_cur[1]);
                                auto n_block_start = std::get<0>(range_index_cur[2]);
                                auto n_block_end   = std::get<1>(range_index_cur[2]);
                                for (int64_t b = b_start; b < b_end; ++b) {
                                    auto * input_b_ptr  = cur_input_data + b * input_m_stride * m_size;
                                    auto * output_b_ptr = cur_output_data + b * output_n_stride * n_size;

                                    for (int64_t m_block = m_block_start; m_block < m_block_end; ++m_block) {
                                        for (int64_t n_block = n_block_start; n_block < n_block_end; ++n_block) {
                                            int64_t m_start = m_block * m_tile;
                                            int64_t n_start = n_block * n_tile;
                                            int64_t cur_m   = std::min(m_tile, m_size - m_start);
                                            int64_t cur_n   = std::min(n_tile, n_size - n_start);

                                            auto * input_block_ptr = input_b_ptr + m_start * input_m_stride +
                                                                     n_start * input_output_byte_size;
                                            auto * output_block_ptr = output_b_ptr + n_start * output_n_stride +
                                                                      m_start * input_output_byte_size;

                                            auto *  tcm_input_ptr  = tcm_buffer;
                                            auto *  tcm_output_ptr = tcm_input_ptr + permute_block_size;
                                            auto *  tcm_cache_ptr  = tcm_output_ptr + permute_block_size;
                                            int64_t tcm_m_stride   = cur_n * input_output_byte_size;
                                            int64_t tcm_n_stride   = cur_m * input_output_byte_size;

                                            memcpy2d_function(input_block_ptr, 0, input_m_stride, tcm_input_ptr, 0,
                                                              tcm_m_stride, cur_m, cur_n);

                                            kernel_function(tcm_input_ptr, 0, { tcm_m_stride, input_output_byte_size },
                                                            tcm_output_ptr, 0, { tcm_n_stride, input_output_byte_size },
                                                            { cur_m, cur_n }, tcm_cache_ptr);

                                            memcpy2d_function(tcm_output_ptr, 0, tcm_n_stride, output_block_ptr, 0,
                                                              output_n_stride, cur_n, cur_m);
                                        }
                                    }
                                }
                            },
                            nullptr),
                        "blocked_transpose_opt", context, context->tid);
                } else {
                    std::array<ptrdiff_t, 3> loop_nth;
                    if (batch_size > 1) {
                        loop_nth[0] = nth;
                        loop_nth[1] = 1;
                        loop_nth[2] = 1;
                    } else if (output_n_stride / nth >= SPINE_CACHE_LINE) {
                        loop_nth[0] = 1;
                        loop_nth[1] = nth;
                        loop_nth[2] = 1;
                    } else {
                        loop_nth[0] = 1;
                        loop_nth[1] = 1;
                        loop_nth[2] = nth;
                    }
                    schedule::ParallelScheduleForRange<3>(
                        ith, loop_nth, parallel_loop_range,
                        [&](std::array<std::tuple<int64_t, int64_t>, 3> & range_index_cur, void *) {
                            auto b_start = std::get<0>(range_index_cur[0]);
                            auto b_end   = std::get<1>(range_index_cur[0]);
                            auto m_start = std::get<0>(range_index_cur[1]);
                            auto m_end   = std::get<1>(range_index_cur[1]);
                            auto n_start = std::get<0>(range_index_cur[2]);
                            auto n_end   = std::get<1>(range_index_cur[2]);

                            auto * input_ptr_tmp = cur_input_data + b_start * input_m_stride * m_size +
                                                   m_start * input_m_stride + n_start * input_output_byte_size;
                            auto * output_ptr_tmp = cur_output_data + b_start * output_n_stride * n_size +
                                                    n_start * output_n_stride + m_start * input_output_byte_size;

                            for (int64_t b = b_start; b < b_end; ++b) {
                                kernel_function(                                                     //
                                    input_ptr_tmp, 0, { input_m_stride, input_output_byte_size },    //
                                    output_ptr_tmp, 0, { output_n_stride, input_output_byte_size },  //
                                    { m_end - m_start, n_end - n_start }, nullptr);
                                input_ptr_tmp += input_m_stride * m_size;
                                output_ptr_tmp += output_n_stride * n_size;
                            }
                        },
                        nullptr);
                }
            } else {
                // General case: the innermost contiguous run has n_axes elements.
                // `output_n_stride` is the stride of one n step, `output_m_stride`
                // the stride of one m step and `output_m_axes_stride` the stride of
                // one m_axes step — see the layout comment above. Both the m and the
                // m_axes step must use their own stride; deriving them from
                // `copy_element_size` only happens to work when m_size == n_size.
                int64_t copy_element_size = n_axes * input_output_byte_size;
                schedule::ParallelScheduleForRange<3>(
                    ith, nth, parallel_loop_range,
                    [&](std::array<std::tuple<int64_t, int64_t>, 3> & range_index_cur, void *) {
                        auto b_start = std::get<0>(range_index_cur[0]);
                        auto b_end   = std::get<1>(range_index_cur[0]);
                        auto m_start = std::get<0>(range_index_cur[1]);
                        auto m_end   = std::get<1>(range_index_cur[1]);
                        auto n_start = std::get<0>(range_index_cur[2]);
                        auto n_end   = std::get<1>(range_index_cur[2]);

                        auto * input_ptr_tmp  = cur_input_data + b_start * input_m_stride * m_size;
                        auto * output_ptr_tmp = cur_output_data + b_start * output_batch_stride;

                        for (int64_t b = b_start; b < b_end; ++b) {
                            for (int64_t m = m_start; m < m_end; ++m) {
                                int64_t src_offset = m * input_m_stride + n_start * copy_element_size;
                                int64_t dst_offset = m * output_m_stride + n_start * output_n_stride;
                                for (int64_t mi = 0; mi < m_axes; ++mi) {
                                    memcpy2d_function(input_ptr_tmp + src_offset + mi * n_size * copy_element_size, 0,
                                                      copy_element_size,
                                                      output_ptr_tmp + dst_offset + mi * output_m_axes_stride, 0,
                                                      output_n_stride, n_end - n_start, n_axes);
                                }
                            }

                            input_ptr_tmp += input_m_stride * m_size;
                            output_ptr_tmp += output_batch_stride;
                        }
                    },
                    nullptr);
            }
        }

        if (from_to_pairs.size() > 1) {
            auto & cur_perm        = permutations[perm_index];
            auto   cur_input_shape = input_shape;
            for (int64_t i = 0; i < cur_perm.size(); ++i) {
                input_shape[i] = cur_input_shape[cur_perm[i]];
            }

            perm_index += 1;

            cur_input_data  = cur_output_data;
            cur_output_data = pingpong_buffer[perm_index % 2];
            context->LocalBarrier();
        }
    }
}

void SpinePermuteExpandImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                      SpineOperator *                   operator_impl_raw) {
    auto * operator_impl     = static_cast<SpineTransposeOperator *>(operator_impl_raw);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto & output_shape      = output_tensor_pkg.tensor->tensor_info.shape;
    auto   output_type       = output_tensor_pkg.tensor->tensor_info.data_type;
    input_output_byte_size   = ::spacemit::core::SpineDTypeToBytes(output_type);
    auto &  perm             = operator_impl->Perm();
    int64_t from, to;

    if (output_shape.size() != 4) {
        SPINE_THROW_EX("not support output shape not 4 for SpinePermuteExpandImpl");
    }

    bool single_axis_moved = IsTransposeMovingSingleAxis(perm, from, to);
    if (!single_axis_moved || (from > to) || (to != (perm.size() - 1))) {
        SPINE_THROW_EX("not support transpose moving multiple axes for SpinePermuteExpandImpl");
    }

    if (output_type == SpineDType::kInt8) {
        auto * pad_value_s8 = reinterpret_cast<int8_t *>(&pad_value);
        *pad_value_s8       = output_tensor_pkg.zero_point_value;
    } else if (output_type == SpineDType::kUInt8) {
        auto * pad_value_u8 = reinterpret_cast<uint8_t *>(&pad_value);
        *pad_value_u8       = output_tensor_pkg.zero_point_value;
    } else {
        SPINE_THROW_EX("not support output dtype not s8 for SpinePermuteExpandImpl");
    }

    permutations.push_back(perm);
    from_to_pairs.push_back({ from, to });
    pads = operator_impl->Pads();

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    kernel_function          = mlir::speir::spekernel::get_spe_permute_function(core_info_u64, input_output_byte_size);

    SPINE_EXPECT(kernel_function != nullptr, "can not find kernel function for permute operator");
}

void SpinePermuteExpandImpl::operator()(SpineComputeContext *       context,
                                        SpineOperatorPackedTensor * input_tensors,
                                        int64_t                     input_tensor_size,
                                        SpineOperatorPackedTensor * output_tensors,
                                        int64_t                     output_tensor_size,
                                        void *                      prologue_args,
                                        void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto & input_pkg  = input_tensors[0];
    auto & output_pkg = output_tensors[0];

    const auto & input_tensor_info  = input_pkg.tensor->tensor_info;
    const auto & output_tensor_info = output_pkg.tensor->tensor_info;
    auto         input_shape        = input_tensor_info.shape;
    auto         output_shape       = output_tensor_info.shape;
    auto *       input_data         = input_pkg.tensor->GetBuffer<int8_t>();
    auto *       output_data        = output_pkg.tensor->GetBuffer<int8_t>();
    auto         output_dtype       = output_tensor_info.data_type;
    int64_t      batch_size         = 1;
    int64_t      m_size = 1, n_size = 1;
    int64_t      output_m_size = 1, output_n_size = 1;

    auto from = from_to_pairs[0][0];
    auto to   = from_to_pairs[0][1];

    batch_size    = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + from);
    m_size        = input_shape[from];
    output_m_size = output_shape[to];
    n_size        = ::spacemit::core::ShapeSize(input_shape.begin() + from + 1, input_shape.end());
    output_n_size = ::spacemit::core::ShapeSize(output_shape.begin() + from, output_shape.begin() + to);

    int64_t input_m_stride  = input_output_byte_size * n_size;
    int64_t output_n_stride = input_output_byte_size * output_m_size;

    const auto        input_c          = input_shape[1];
    const auto        input_h          = input_shape[2];
    const auto        input_w          = input_shape[3];
    const auto        output_h         = output_shape[1];
    const auto        output_w         = output_shape[2];
    const auto        output_c         = output_shape[3];
    constexpr int64_t element_blk_size = 4096;

    auto                  top_pad               = pads[0];
    [[maybe_unused]] auto top_pad_size          = top_pad * output_w * output_c;
    [[maybe_unused]] auto top_bottom_pad_stride = input_output_byte_size;

    auto                  left_pad              = pads[1];
    [[maybe_unused]] auto left_pad_size         = left_pad * output_c;
    [[maybe_unused]] auto left_right_pad_stride = output_w * output_c * input_output_byte_size;

    if (output_dtype == SpineDType::kInt8) {
        auto fill_n_func = spe_fill_n<1>;
        for (int64_t bi = 0; bi < batch_size; bi += 1) {
            auto * cur_batch_output_data = output_data + bi * output_n_stride * output_n_size;
            auto * cur_output_data       = cur_batch_output_data;
            for (int64_t i = ith * element_blk_size; i < top_pad_size; i += nth * element_blk_size) {
                fill_n_func(cur_output_data + i * top_bottom_pad_stride, std::min(element_blk_size, top_pad_size - i),
                            &pad_value);
            }

            cur_output_data = cur_batch_output_data + top_pad * output_w * output_c * input_output_byte_size;

            for (int64_t i = ith; i < input_h; i += nth) {
                fill_n_func(cur_output_data + i * left_right_pad_stride, left_pad_size, &pad_value);
            }

            cur_output_data =
                cur_batch_output_data + (top_pad * output_w + input_w + left_pad) * output_c * input_output_byte_size;

            auto right_pad      = pads[3];
            auto right_pad_size = right_pad * output_c;
            for (int64_t i = ith; i < input_h; i += nth) {
                fill_n_func(cur_output_data + i * left_right_pad_stride, right_pad_size, &pad_value);
            }

            cur_output_data =
                cur_batch_output_data + (top_pad + input_h) * output_w * output_c * input_output_byte_size;

            auto bottom_pad      = pads[2];
            auto bottom_pad_size = bottom_pad * output_w * output_c;
            for (int64_t i = ith * element_blk_size; i < bottom_pad_size; i += nth * element_blk_size) {
                fill_n_func(cur_output_data + i * top_bottom_pad_stride,
                            std::min(element_blk_size, bottom_pad_size - i), &pad_value);
            }

#if 0
            cur_output_data = cur_batch_output_data + input_c * input_output_byte_size;
            auto * pad_value_s8 = reinterpret_cast<int8_t *>(&pad_value);
            for (int64_t i = ith; i < output_h * output_w; i += nth) {
                for (int64_t j = 0; j < output_c - input_c; ++j) {
                    cur_output_data[i * output_c + j] = *pad_value_s8;
                }
            }
#endif
        }
    }

    std::array<int64_t, 2>   parallel_loop_range = { batch_size, input_h };
    std::array<ptrdiff_t, 2> loop_nth            = { 1, nth };

    size_t tcm_size = context->GetSharedMemSize();
    if (m_size == 3 && (input_w == 640 || input_w == 224)) {
        int64_t input_h_stride = input_w * input_output_byte_size;
        auto *  src_tcm_buffer = reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith));
        auto *  dst_tcm_buffer = src_tcm_buffer + tcm_size / 2;

        schedule::ParallelScheduleForRange<2>(
            ith, loop_nth, parallel_loop_range,
            [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
                auto   b_start    = std::get<0>(range_index_cur[0]);
                auto   b_end      = std::get<1>(range_index_cur[0]);
                auto   in_h_start = std::get<0>(range_index_cur[1]);
                auto   in_h_end   = std::get<1>(range_index_cur[1]);
                auto * cur_output_data =
                    output_data + (top_pad * output_w + left_pad) * output_c * input_output_byte_size;
                auto * input_ptr_tmp  = input_data + b_start * input_m_stride * m_size + in_h_start * input_h_stride;
                auto * output_ptr_tmp = cur_output_data + b_start * output_n_stride * output_n_size +
                                        in_h_start * output_w * output_n_stride;

                for (int64_t b = b_start; b < b_end;
                     ++b, input_ptr_tmp += input_m_stride * m_size, output_ptr_tmp += output_n_stride * output_n_size) {
                    auto * input_h_ptr_temp  = input_ptr_tmp;
                    auto * output_h_ptr_temp = output_ptr_tmp;
                    for (int64_t in_h = in_h_start; in_h < in_h_end;
                         ++in_h, input_h_ptr_temp += input_h_stride, output_h_ptr_temp += output_w * output_n_stride) {
                        // ddr -> tcm
                        for (int64_t m_idx = 0; m_idx < m_size; ++m_idx) {
                            spe_memcpy(src_tcm_buffer + m_idx * input_h_stride,
                                       input_h_ptr_temp + m_idx * input_m_stride, input_h_stride);
                        }
                        // tcm -> tcm by outstanding permute
                        kernel_function(src_tcm_buffer, 0, { input_h_stride, input_output_byte_size }, dst_tcm_buffer,
                                        0, { output_n_stride, input_output_byte_size }, { output_m_size, input_w },
                                        nullptr);
                        // tcm -> ddr
                        spe_memcpy(output_h_ptr_temp, dst_tcm_buffer, input_h_stride * output_m_size);
                    }
                }
            },
            nullptr);
    } else {
        schedule::ParallelScheduleForRange<2>(
            ith, loop_nth, parallel_loop_range,
            [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
                auto b_start    = std::get<0>(range_index_cur[0]);
                auto b_end      = std::get<1>(range_index_cur[0]);
                auto in_h_start = std::get<0>(range_index_cur[1]);
                auto in_h_end   = std::get<1>(range_index_cur[1]);

                auto * cur_output_data =
                    output_data + (top_pad * output_w + left_pad) * output_c * input_output_byte_size;
                auto * input_ptr_tmp =
                    input_data + b_start * input_m_stride * m_size + in_h_start * input_w * input_output_byte_size;
                auto * output_ptr_tmp = cur_output_data + b_start * output_n_stride * output_n_size +
                                        in_h_start * output_w * output_n_stride;

                for (int64_t b = b_start; b < b_end;
                     ++b, input_ptr_tmp += input_m_stride * m_size, output_ptr_tmp += output_n_stride * output_n_size) {
                    auto * input_h_ptr_temp  = input_ptr_tmp;
                    auto * output_h_ptr_temp = output_ptr_tmp;
                    for (int64_t in_h = in_h_start; in_h < in_h_end; ++in_h,
                                 input_h_ptr_temp += input_w * input_output_byte_size,
                                 output_h_ptr_temp += output_w * output_n_stride) {
                        kernel_function(input_h_ptr_temp, 0, { input_m_stride, input_output_byte_size },
                                        output_h_ptr_temp, 0, { output_n_stride, input_output_byte_size },
                                        { m_size, input_w }, nullptr);
                    }
                }
            },
            nullptr);
    }
}

}  // namespace spacemit::operators
