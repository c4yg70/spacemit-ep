// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_where_impl.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_where.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {
void ComputeStrides(const SpineDims & condition_real_dims,
                    const SpineDims & x_real_dims,
                    const SpineDims & y_real_dims,
                    const SpineDims & output_dims,
                    SpineDims &       condition_strides,
                    SpineDims &       x_strides,
                    SpineDims &       y_strides,
                    SpineDims &       output_strides) {
    auto mark_broadcast_dims = [&](const SpineDims & real_dims, const SpineDims & output_dims,
                                   std::vector<bool> & is_broadcast) {
        is_broadcast.assign(output_dims.size(), false);
        int real_idx = static_cast<int>(real_dims.size()) - 1;

        for (int out_idx = static_cast<int>(output_dims.size()) - 1; out_idx >= 0; --out_idx) {
            if (real_idx >= 0) {
                if (real_dims[real_idx] == 1 && output_dims[out_idx] != 1) {
                    is_broadcast[out_idx] = true;
                } else if (real_dims[real_idx] == output_dims[out_idx]) {
                    is_broadcast[out_idx] = false;
                } else {
                    is_broadcast[out_idx] = true;
                }
                --real_idx;
            } else {
                is_broadcast[out_idx] = true;
            }
        }
    };

    std::vector<bool> is_condition_broadcast(output_dims.size());
    std::vector<bool> is_x_broadcast(output_dims.size());
    std::vector<bool> is_y_broadcast(output_dims.size());

    mark_broadcast_dims(condition_real_dims, output_dims, is_condition_broadcast);
    mark_broadcast_dims(x_real_dims, output_dims, is_x_broadcast);
    mark_broadcast_dims(y_real_dims, output_dims, is_y_broadcast);

    auto compute_effective_dims = [&](const SpineDims & real_dims, const SpineDims & output_dims,
                                      const std::vector<bool> & is_broadcast, SpineDims & effective_dims) {
        effective_dims.assign(output_dims.size(), 1);
        int real_idx = static_cast<int>(real_dims.size()) - 1;

        for (int out_idx = static_cast<int>(output_dims.size()) - 1; out_idx >= 0; --out_idx) {
            if (real_idx >= 0) {
                if (!is_broadcast[out_idx]) {
                    effective_dims[out_idx] = real_dims[real_idx];
                }
                --real_idx;
            }
        }
    };

    SpineDims condition_effective_dims, x_effective_dims, y_effective_dims;
    compute_effective_dims(condition_real_dims, output_dims, is_condition_broadcast, condition_effective_dims);
    compute_effective_dims(x_real_dims, output_dims, is_x_broadcast, x_effective_dims);
    compute_effective_dims(y_real_dims, output_dims, is_y_broadcast, y_effective_dims);

    for (size_t i = 0; i < output_dims.size(); ++i) {
        condition_strides[i] =
            is_condition_broadcast[i] ?
                0 :
                ::spacemit::core::ShapeSize(condition_effective_dims.begin() + i + 1, condition_effective_dims.end());

        x_strides[i] = is_x_broadcast[i] ?
                           0 :
                           ::spacemit::core::ShapeSize(x_effective_dims.begin() + i + 1, x_effective_dims.end());

        y_strides[i] = is_y_broadcast[i] ?
                           0 :
                           ::spacemit::core::ShapeSize(y_effective_dims.begin() + i + 1, y_effective_dims.end());

        output_strides[i] = ::spacemit::core::ShapeSize(output_dims.begin() + i + 1, output_dims.end());
    }
}

void ComputeWhere(void *  condition,
                  size_t  condition_offset,
                  void *  x,
                  size_t  x_offset,
                  void *  y,
                  size_t  y_offset,
                  void *  output,
                  size_t  output_offset,
                  int64_t block_size,
                  int64_t type_size) {
#ifdef __riscv_vector
    switch (type_size) {
        case 1:
            __asm__ volatile(
                "mv         a0, %[block_size]                          \n\t"
                "add        a1, %[condition], %[condition_offset]      \n\t"
                "add        a2, %[x], %[x_offset]                      \n\t"
                "add        a3, %[y], %[y_offset]                      \n\t"
                "add        a4, %[output], %[output_offset]            \n\t"

                "_COMPUTE_WHERE_LOOP%=:                                \n\t"

                "vsetvli    t0, a0, e8, m8, ta, ma                     \n\t"  // 拿condition向量设置

                "vle8.v     v0, (a1)                                   \n\t"  // 取t0个元素
                "add        a1, a1, t0                                 \n\t"  // 更新condition指针
                "vmseq.vi   v0, v0, 1                                  \n\t"  // 条件掩码

                "vle8.v     v8, (a2), v0.t                             \n\t"  // 根据掩码 load x
                "add        a2, a2, t0                                 \n\t"  // 更新x指针

                "vmnot.m    v0, v0                                     \n\t"  // 条件掩码取反

                "vle8.v     v8, (a3), v0.t                             \n\t"  // 根据掩码 load y
                "add        a3, a3, t0                                 \n\t"  // 更新y指针

                "vse8.v     v8, (a4)                                   \n\t"  // 存储 output
                "add        a4, a4, t0                                 \n\t"  // 更新output指针

                "sub        a0, a0, t0                                 \n\t"  // 更新循环变量
                "bnez       a0, _COMPUTE_WHERE_LOOP%=                  \n\t"  // 循环跳转

                : [output] "+r"(output)
                : [condition] "r"(condition), [x] "r"(x), [y] "r"(y), [condition_offset] "r"(condition_offset),
                  [x_offset] "r"(x_offset), [y_offset] "r"(y_offset), [output_offset] "r"(output_offset),
                  [block_size] "r"(block_size)
                : "t0",  // 向量长度vl
                  "a0",  // 剩余元素数量
                  "a1",  // condition指针
                  "a2",  // x指针
                  "a3",  // y指针
                  "a4"   // output指针
                         // 条件掩码: v0
                         // 中间结果: v1
            );
            return;

        case 2:
            // fp16: condition e8/m4 and data e16/m8 share vlmax (VLEN/2).
            __asm__ volatile(
                "mv         a0, %[block_size]                          \n\t"
                "add        a1, %[condition], %[condition_offset]      \n\t"
                "add        a2, %[x], %[x_offset]                      \n\t"
                "add        a3, %[y], %[y_offset]                      \n\t"
                "add        a4, %[output], %[output_offset]            \n\t"

                "_COMPUTE_WHERE_LOOP%=:                                \n\t"

                "vsetvli    t0, a0, e8, m4, ta, ma                     \n\t"

                "vle8.v     v0, (a1)                                   \n\t"
                "add        a1, a1, t0                                 \n\t"
                "vmseq.vi   v0, v0, 1                                  \n\t"

                "vsetvli    t0, a0, e16, m8, ta, mu                    \n\t"
                "sub        a0, a0, t0                                 \n\t"
                "slli       t0, t0, 1                                  \n\t"

                "vle16.v    v8, (a2), v0.t                             \n\t"
                "add        a2, a2, t0                                 \n\t"

                "vmnot.m    v0, v0                                     \n\t"

                "vle16.v    v8, (a3), v0.t                             \n\t"
                "add        a3, a3, t0                                 \n\t"

                "vse16.v    v8, (a4)                                   \n\t"
                "add        a4, a4, t0                                 \n\t"

                "bnez       a0, _COMPUTE_WHERE_LOOP%=                  \n\t"

                : [output] "+r"(output)
                : [condition] "r"(condition), [x] "r"(x), [y] "r"(y), [condition_offset] "r"(condition_offset),
                  [x_offset] "r"(x_offset), [y_offset] "r"(y_offset), [output_offset] "r"(output_offset),
                  [block_size] "r"(block_size)
                : "t0", "a0", "a1", "a2", "a3", "a4");
            return;

        case 4:
            __asm__ volatile(
                "mv         a0, %[block_size]                          \n\t"
                "add        a1, %[condition], %[condition_offset]      \n\t"
                "add        a2, %[x], %[x_offset]                      \n\t"
                "add        a3, %[y], %[y_offset]                      \n\t"
                "add        a4, %[output], %[output_offset]            \n\t"

                "_COMPUTE_WHERE_LOOP%=:                                \n\t"

                "vsetvli    t0, a0, e8, m2, ta, ma                     \n\t"  // 拿condition向量设置

                "vle8.v     v0, (a1)                                   \n\t"  // 取t0个元素
                "add        a1, a1, t0                                 \n\t"  // 更新condition指针
                "vmseq.vi   v0, v0, 1                                  \n\t"  // 条件掩码

                "vsetvli    t0, a0, e32, m8, ta, ma                    \n\t"  // 拿tensor向量设置
                "sub        a0, a0, t0                                 \n\t"  // 更新循环变量
                "slli       t0, t0, 2                                  \n\t"  // 4 bytes / element

                "vle32.v    v8, (a2), v0.t                             \n\t"  // 根据掩码 load x
                "add        a2, a2, t0                                 \n\t"  // 更新x指针

                "vmnot.m    v0, v0                                     \n\t"  // 条件掩码取反

                "vle32.v    v8, (a3), v0.t                             \n\t"  // 根据掩码 load y
                "add        a3, a3, t0                                 \n\t"  // 更新y指针

                "vse32.v    v8, (a4)                                   \n\t"  // 存储 output
                "add        a4, a4, t0                                 \n\t"  // 更新output指针

                "bnez       a0, _COMPUTE_WHERE_LOOP%=                  \n\t"  // 循环跳转

                : [output] "+r"(output)
                : [condition] "r"(condition), [x] "r"(x), [y] "r"(y), [condition_offset] "r"(condition_offset),
                  [x_offset] "r"(x_offset), [y_offset] "r"(y_offset), [output_offset] "r"(output_offset),
                  [block_size] "r"(block_size)
                : "t0",  // 向量长度vl
                  "a0",  // 剩余元素数量
                  "a1",  // condition指针
                  "a2",  // x指针
                  "a3",  // y指针
                  "a4"   // output指针
                         // 条件掩码: v0
                         // 中间结果: v1
            );
            return;

        default:
            break;
    }
#endif
    auto * cond_bytes = reinterpret_cast<uint8_t *>(condition);
    auto * x_bytes    = reinterpret_cast<uint8_t *>(x);
    auto * y_bytes    = reinterpret_cast<uint8_t *>(y);
    auto * out_bytes  = reinterpret_cast<uint8_t *>(output);
    for (int64_t i = 0; i < block_size; ++i) {
        bool         select = *reinterpret_cast<bool *>(cond_bytes + condition_offset + i);
        const void * src    = select ? x_bytes + x_offset + i * type_size : y_bytes + y_offset + i * type_size;

        spe_memcpy(out_bytes + output_offset + i * type_size, src, type_size);
    }
}

void ScheduleBroadcast(SpineComputeContext *  context,
                       SpineComputeDispatch * dispatch_raw,
                       void *                 condition,
                       void *                 x,
                       void *                 y,
                       void *                 output) {
    auto * dispatch = static_cast<SpineWhereImpl *>(dispatch_raw);

    auto ith = context->tid;
    auto nth = context->tnum;

    const int64_t total =
        ::spacemit::core::ShapeSize(dispatch->output_dims[0].cbegin(), dispatch->output_dims[0].cend());

    std::array<int64_t, 1> parallel_loop_range{ total };

    nth = (total < 128) ? 1 : nth;
    if (ith >= nth) {
        return;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);

            auto offset_bytes = [&](int64_t l, const SpineDims & strides_elem, int64_t elem_size) -> int64_t {
                int64_t off = 0;
                for (size_t j = 0; j < dispatch->output_dims[0].size(); ++j) {
                    const int64_t idx = (l / dispatch->output_strides[0][j]) % dispatch->output_dims[0][j];
                    off += idx * static_cast<int64_t>(strides_elem[j]) * elem_size;
                }
                return off;
            };

            int64_t block_start = start;

            int64_t cond_off = offset_bytes(block_start, dispatch->input_strides[0], /*cond elem size*/ 1);
            int64_t x_off    = offset_bytes(block_start, dispatch->input_strides[1], dispatch->type_size);
            int64_t y_off    = offset_bytes(block_start, dispatch->input_strides[2], dispatch->type_size);
            int64_t out_off  = offset_bytes(block_start, dispatch->output_strides[0], dispatch->type_size);

            int64_t cond_prev = cond_off;
            int64_t x_prev    = x_off;
            int64_t y_prev    = y_off;
            int64_t out_prev  = out_off;

            for (int64_t i = start + 1; i < end; ++i) {
                const int64_t cond_next = offset_bytes(i, dispatch->input_strides[0], 1);
                const int64_t x_next    = offset_bytes(i, dispatch->input_strides[1], dispatch->type_size);
                const int64_t y_next    = offset_bytes(i, dispatch->input_strides[2], dispatch->type_size);
                const int64_t out_next  = offset_bytes(i, dispatch->output_strides[0], dispatch->type_size);

                const bool cond_contig = (cond_next == cond_prev + 1);
                const bool x_contig    = (x_next == x_prev + dispatch->type_size);
                const bool y_contig    = (y_next == y_prev + dispatch->type_size);
                const bool out_contig  = (out_next == out_prev + dispatch->type_size);

                if (cond_contig && x_contig && y_contig && out_contig) {
                    cond_prev = cond_next;
                    x_prev    = x_next;
                    y_prev    = y_next;
                    out_prev  = out_next;
                    continue;
                }

                // flush [block_start, i)
                const int64_t block_size = i - block_start;
                if (block_size > 0) {
                    ComputeWhere(condition, static_cast<size_t>(cond_off), x, static_cast<size_t>(x_off), y,
                                 static_cast<size_t>(y_off), output, static_cast<size_t>(out_off), block_size,
                                 dispatch->type_size);
                }

                // start new block at i
                block_start = i;
                cond_off    = cond_next;
                x_off       = x_next;
                y_off       = y_next;
                out_off     = out_next;

                cond_prev = cond_next;
                x_prev    = x_next;
                y_prev    = y_next;
                out_prev  = out_next;
            }

            // flush last block [block_start, end)
            const int64_t last_block = end - block_start;
            if (last_block > 0) {
                ComputeWhere(condition, static_cast<size_t>(cond_off), x, static_cast<size_t>(x_off), y,
                             static_cast<size_t>(y_off), output, static_cast<size_t>(out_off), last_block,
                             dispatch->type_size);
            }
        },
        nullptr);
}
}  // namespace

void SpineWhereImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    input_dims.resize(3);
    output_dims.resize(1);
    input_strides.resize(3);
    output_strides.resize(1);

    auto * x_memory = operator_impl->GetInputTensor(1).tensor;
    auto * y_memory = operator_impl->GetInputTensor(2).tensor;
    auto   x_type   = x_memory->tensor_info.data_type;
    auto   y_type   = y_memory->tensor_info.data_type;
    if (x_type == y_type) {
        type_size = ::spacemit::core::SpineDTypeToBytes(x_type);
    } else {
        throw std::invalid_argument("type of x is inconsistent with the type y");
    }

    schedule_function = ScheduleBroadcast;
}

void SpineWhereImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * where_operator        = static_cast<SpineWhereOperator *>(operator_impl);
    auto & condition_expand_dims = where_operator->ConditionExpandDims();
    auto & x_expand_dims         = where_operator->XExpandDims();
    auto & y_expand_dims         = where_operator->YExpandDims();
    auto & output_expand_dims    = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    auto & condition_real_dims   = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & x_real_dims           = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto & y_real_dims           = operator_impl->GetInputTensor(2).tensor->tensor_info.shape;

    input_dims[0]  = condition_expand_dims;
    input_dims[1]  = x_expand_dims;
    input_dims[2]  = y_expand_dims;
    output_dims[0] = output_expand_dims;

    input_strides[0].resize(condition_expand_dims.size());
    input_strides[1].resize(x_expand_dims.size());
    input_strides[2].resize(y_expand_dims.size());
    output_strides[0].resize(output_expand_dims.size());

    ComputeStrides(condition_real_dims, x_real_dims, y_real_dims, output_expand_dims, input_strides[0],
                   input_strides[1], input_strides[2], output_strides[0]);

    kernel_function = ComputeWhere;
}

void SpineWhereImpl::operator()(SpineComputeContext *       context,
                                SpineOperatorPackedTensor * input_tensors,
                                int64_t                     input_tensor_size,
                                SpineOperatorPackedTensor * output_tensors,
                                int64_t                     output_tensor_size,
                                void *                      prologue_args,
                                void *                      epilogue_args) {
    if (input_tensor_size != 3) {
        SPINE_THROW_EX("SpineWhereImpl expects 3 input tensors (condition, x, y).");
    }
    if (output_tensor_size != 1) {
        SPINE_THROW_EX("SpineWhereImpl expects 1 output tensor.");
    }
    if (!schedule_function || !kernel_function) {
        SPINE_THROW_EX("SpineWhereImpl is not dispatched correctly: schedule_function/kernel_function is null.");
    }

    void * condition = input_tensors[0].tensor->GetBufferRaw();
    void * x         = input_tensors[1].tensor->GetBufferRaw();
    void * y         = input_tensors[2].tensor->GetBufferRaw();
    void * output    = output_tensors[0].tensor->GetBufferRaw();

    schedule_function(context, this, condition, x, y, output);
}

bool SpineWhereImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

}  // namespace spacemit::operators
