// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_rotary_embedding_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_rotary_embedding.h"
#include "core/profiling.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

constexpr int64_t kRotaryTempBufferCount  = 3;
constexpr int64_t kRotaryGatherPlaneCount = 2;

int64_t AlignBytes(int64_t offset, int64_t alignment = SPINE_CACHE_LINE) {
    return ::spacemit::utils::ceil_align(offset, alignment);
}

int64_t RotaryTileBytes(const SpineRotaryEmbeddingRuntimeParams & params,
                        int64_t                                   element_byte_size,
                        int64_t                                   sequence_length) {
    return AlignBytes(sequence_length * params.head_size * element_byte_size);
}

int64_t RotaryPlaneBytes(const SpineRotaryEmbeddingRuntimeParams & params,
                         int64_t                                   element_byte_size,
                         int64_t                                   sequence_length) {
    const int64_t half_rotary_dim = params.rotary_embedding_dim / 2;
    return sequence_length * half_rotary_dim * element_byte_size;
}

int64_t RotaryScratchBytes(const SpineRotaryEmbeddingRuntimeParams & params,
                           int64_t                                   element_byte_size,
                           int64_t                                   sequence_length) {
    const int64_t plane_bytes = RotaryPlaneBytes(params, element_byte_size, sequence_length);
    return AlignBytes(RotaryTileBytes(params, element_byte_size, sequence_length) +
                      (kRotaryTempBufferCount + kRotaryGatherPlaneCount) * plane_bytes);
}

int64_t ComputeSequenceChunkCapacity(const SpineRotaryEmbeddingRuntimeParams & params,
                                     int64_t                                   element_byte_size,
                                     int64_t                                   scratch_capacity_bytes) {
    if (params.sequence_length <= 0) {
        return 0;
    }

    int64_t low  = 1;
    int64_t high = params.sequence_length;
    int64_t best = 0;
    while (low <= high) {
        const int64_t mid           = low + (high - low) / 2;
        const int64_t scratch_bytes = RotaryScratchBytes(params, element_byte_size, mid);
        if (scratch_bytes <= scratch_capacity_bytes) {
            best = mid;
            low  = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    return best > 0 ? best : 1;
}

int64_t ComputePlannedSequenceChunkLength(const SpineRotaryEmbeddingRuntimeParams & params,
                                          int64_t                                   element_byte_size,
                                          int64_t                                   scratch_capacity_bytes,
                                          int64_t                                   thread_num) {
    if (params.sequence_length <= 0) {
        return 0;
    }

    const int64_t total_head_tiles = params.batch_size * params.num_heads;
    const int64_t target_chunk_count =
        total_head_tiles > 0 ? ::spacemit::utils::ceil_divide(thread_num, total_head_tiles) : 1;
    const int64_t balanced_chunk_length =
        target_chunk_count > 1 ? ::spacemit::utils::ceil_divide(params.sequence_length, target_chunk_count) :
                                 params.sequence_length;
    const int64_t capacity_chunk_length =
        ComputeSequenceChunkCapacity(params, element_byte_size, scratch_capacity_bytes);

    return std::max<int64_t>(1, std::min(balanced_chunk_length, capacity_chunk_length));
}

mlir::speir::spekernel::spe_binary_function_def GetBinaryKernelFunction(uint64_t   core_info_u64,
                                                                        SpineDType data_type,
                                                                        mlir::speir::spekernel::spe_binary_op op_type) {
    switch (data_type) {
        case SpineDType::kFloat32:
            return mlir::speir::spekernel::get_spe_binary_function(core_info_u64, typeid(float), typeid(float),
                                                                   typeid(float), op_type, false);
        case SpineDType::kFloat16:
            return mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), op_type, false);
        default:
            return nullptr;
    }
}

int64_t ComputeCacheOffset(const SpineRotaryEmbeddingRuntimeParams & params, int64_t cache_row) {
    const int64_t half_rotary_dim = params.rotary_embedding_dim / 2;
    return cache_row * half_rotary_dim;
}

// Cache row feeding the first sequence of a chunk. Both position_ids formats
// step by exactly one row per sequence inside a chunk, which is what lets the
// tile kernel broadcast a single contiguous cache row across the whole plane:
//   format 0 : row(s) = position_ids[0] + s
//   format 1 : row(s) = position_ids[batch * sequence_length + s]
// `PositionRowsAreContiguous` is the predicate that guarantees the +1 stepping.
int64_t ResolveCacheRowBase(const SpineRotaryEmbeddingRuntimeParams & params,
                            const int64_t *                           position_ids,
                            int64_t                                   batch,
                            int64_t                                   sequence_begin) {
    if (position_ids == nullptr) {
        return batch * params.sequence_length + sequence_begin;
    }
    if (params.position_ids_format == 0) {
        return position_ids[0] + sequence_begin;
    }
    return position_ids[batch * params.sequence_length + sequence_begin];
}

// The tile path reads the cache as one contiguous [sequence_count, half_dim] block
// starting at a single row, so every (batch, sequence) must map to a row that
// increments by exactly one along the sequence axis. Format 0 satisfies this by
// construction (`position_ids[0] + s`); format 1 is an arbitrary gather and must
// be checked. When it fails, the caller falls back to materialising the gathered
// cache for the whole tile instead of broadcasting a single row.
bool PositionRowsAreContiguous(const SpineRotaryEmbeddingRuntimeParams & params, const int64_t * position_ids) {
    if (position_ids == nullptr || params.position_ids_format == 0) {
        return true;
    }
    for (int64_t batch = 0; batch < params.batch_size; ++batch) {
        const int64_t * row = position_ids + batch * params.sequence_length;
        for (int64_t sequence = 1; sequence < params.sequence_length; ++sequence) {
            if (row[sequence] != row[0] + sequence) {
                return false;
            }
        }
    }
    return true;
}

// Materialise cos/sin for `sequence_count` sequences starting at `sequence_begin`
// into `cos_plane` / `sin_plane`, one cache row per sequence. Only needed when the
// position rows are not consecutive, i.e. when a single row cannot be broadcast.
void GatherRotaryCachePlanes(const SpineRotaryEmbeddingRuntimeParams & params,
                             int64_t                                   element_byte_size,
                             const int64_t *                           position_ids,
                             const uint8_t *                           cos_cache,
                             const uint8_t *                           sin_cache,
                             int64_t                                   batch,
                             int64_t                                   sequence_begin,
                             int64_t                                   sequence_count,
                             uint8_t *                                 cos_plane,
                             uint8_t *                                 sin_plane) {
    const int64_t half_rotary_dim = params.rotary_embedding_dim / 2;
    const int64_t row_bytes       = half_rotary_dim * element_byte_size;
    for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
        const int64_t cache_row  = ResolveCacheRowBase(params, position_ids, batch, sequence_begin + sequence);
        const auto *  cos_source = cos_cache + (cache_row * half_rotary_dim) * element_byte_size;
        const auto *  sin_source = sin_cache + (cache_row * half_rotary_dim) * element_byte_size;
        spe_memcpy(cos_plane + sequence * row_bytes, cos_source, row_bytes);
        spe_memcpy(sin_plane + sequence * row_bytes, sin_source, row_bytes);
    }
}

// Interleaved path: de-interleave [seq, half, 2] → plane-split [2, seq, half] via permute_3d,
// then copy any tail (non-rotary) elements.
void PackRotaryTileInterleaved(SpineRotaryEmbeddingImpl & dispatch,
                               SpineComputeContext *      context,
                               const uint8_t *            input,
                               uint8_t *                  tile,
                               int64_t                    batch,
                               int64_t                    head,
                               int64_t                    sequence_begin,
                               int64_t                    sequence_count) {
    const int64_t base_offset =
        batch * dispatch.runtime_params_.batch_stride + head * dispatch.runtime_params_.head_stride;
    const int64_t half_rotary_dim = dispatch.runtime_params_.rotary_embedding_dim / 2;
    const int64_t half_bytes      = half_rotary_dim * dispatch.element_byte_size_;
    const int64_t plane_bytes = RotaryPlaneBytes(dispatch.runtime_params_, dispatch.element_byte_size_, sequence_count);
    const int64_t tail_dim    = dispatch.runtime_params_.head_size - dispatch.runtime_params_.rotary_embedding_dim;
    const int64_t tail_bytes  = tail_dim * dispatch.element_byte_size_;
    const auto *  src_base    = input + base_offset * dispatch.element_byte_size_;
    auto *        real_plane  = tile;
    auto *        imag_plane  = real_plane + plane_bytes;
    auto *        tail_plane  = imag_plane + plane_bytes;

    SPINE_KERNEL_DEBUG_PROFILE(
        {
            const auto * chunk_src =
                src_base + sequence_begin * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
            // De-interleave [seq, half, 2] into two planes [2, seq, half].
            dispatch.permute_3d_function(const_cast<uint8_t *>(chunk_src), 0,
                                         { dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_,
                                           2 * dispatch.element_byte_size_, dispatch.element_byte_size_ },
                                         real_plane, 0, { plane_bytes, half_bytes, dispatch.element_byte_size_ },
                                         { sequence_count, half_rotary_dim, 2 }, { 2, sequence_count, half_rotary_dim },
                                         { 2, 0, 1 });
        },
        "permute3d_in", context, context->tid);
    if (tail_dim > 0) {
        SPINE_KERNEL_DEBUG_PROFILE(

            for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
                const int64_t global_sequence = sequence_begin + sequence;
                const auto *  src =
                    src_base + global_sequence * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
                spe_memcpy(tail_plane + sequence * tail_bytes,
                           src + dispatch.runtime_params_.rotary_embedding_dim * dispatch.element_byte_size_,
                           tail_bytes);
            },
            "tail_memcpy_in", context, context->tid);
    }
}

// Non-interleaved path: copy real and imag halves directly into separate planes,
// then copy any tail elements.
void PackRotaryTileNonInterleaved(SpineRotaryEmbeddingImpl & dispatch,
                                  SpineComputeContext *      context,
                                  const uint8_t *            input,
                                  uint8_t *                  tile,
                                  int64_t                    batch,
                                  int64_t                    head,
                                  int64_t                    sequence_begin,
                                  int64_t                    sequence_count) {
    const int64_t base_offset =
        batch * dispatch.runtime_params_.batch_stride + head * dispatch.runtime_params_.head_stride;
    const int64_t half_rotary_dim = dispatch.runtime_params_.rotary_embedding_dim / 2;
    const int64_t half_bytes      = half_rotary_dim * dispatch.element_byte_size_;
    const int64_t plane_bytes = RotaryPlaneBytes(dispatch.runtime_params_, dispatch.element_byte_size_, sequence_count);
    const int64_t tail_dim    = dispatch.runtime_params_.head_size - dispatch.runtime_params_.rotary_embedding_dim;
    const int64_t tail_bytes  = tail_dim * dispatch.element_byte_size_;
    const auto *  src_base    = input + base_offset * dispatch.element_byte_size_;
    auto *        real_plane  = tile;
    auto *        imag_plane  = real_plane + plane_bytes;
    auto *        tail_plane  = imag_plane + plane_bytes;

    SPINE_KERNEL_DEBUG_PROFILE(
        for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
            const int64_t global_sequence = sequence_begin + sequence;
            const auto *  src =
                src_base + global_sequence * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
            spe_memcpy(real_plane + sequence * half_bytes, src, half_bytes);
            if (tail_dim > 0) {
                spe_memcpy(tail_plane + sequence * tail_bytes,
                           src + dispatch.runtime_params_.rotary_embedding_dim * dispatch.element_byte_size_,
                           tail_bytes);
            }
        } for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
            const int64_t global_sequence = sequence_begin + sequence;
            const auto *  src =
                src_base + global_sequence * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
            spe_memcpy(imag_plane + sequence * half_bytes, src + half_bytes, half_bytes);
        },
        "memcpy_in", context, context->tid);
}

void ExecuteRotaryTile(SpineRotaryEmbeddingImpl & dispatch,
                       SpineComputeContext *      context,
                       uint8_t *                  tile,
                       uint8_t *                  tmp0,
                       uint8_t *                  tmp1,
                       uint8_t *                  tmp2,
                       uint8_t *                  cos_gather_plane,
                       uint8_t *                  sin_gather_plane,
                       const uint8_t *            cos_cache,
                       const uint8_t *            sin_cache,
                       const int64_t *            position_ids,
                       int64_t                    batch,
                       int64_t                    sequence_begin,
                       int64_t                    sequence_count) {
    const int64_t half_rotary_dim = dispatch.runtime_params_.rotary_embedding_dim / 2;
    const int64_t plane_elements  = sequence_count * half_rotary_dim;
    const int64_t plane_bytes = RotaryPlaneBytes(dispatch.runtime_params_, dispatch.element_byte_size_, sequence_count);
    auto *        real_plane  = tile;
    auto *        imag_plane  = real_plane + plane_bytes;

    SPINE_KERNEL_DEBUG_PROFILE(
        [&]() {
            // Broadcasting one cache row is only valid when consecutive sequences
            // map to consecutive rows; otherwise gather each row into the scratch
            // planes first so the element-wise kernels still see a dense block.
            const bool   broadcast = PositionRowsAreContiguous(dispatch.runtime_params_, position_ids);
            const auto * cos_data  = cos_cache;
            const auto * sin_data  = sin_cache;
            if (!broadcast) {
                GatherRotaryCachePlanes(dispatch.runtime_params_, dispatch.element_byte_size_, position_ids, cos_cache,
                                        sin_cache, batch, sequence_begin, sequence_count, cos_gather_plane,
                                        sin_gather_plane);
                cos_data = cos_gather_plane;
                sin_data = sin_gather_plane;
            } else {
                const int64_t cache_row =
                    ResolveCacheRowBase(dispatch.runtime_params_, position_ids, batch, sequence_begin);
                const int64_t cache_offset = ComputeCacheOffset(dispatch.runtime_params_, cache_row);
                cos_data                   = cos_cache + cache_offset * dispatch.element_byte_size_;
                sin_data                   = sin_cache + cache_offset * dispatch.element_byte_size_;
            }

            dispatch.mul_vv_kernel_function(real_plane, 0, dispatch.element_byte_size_, const_cast<uint8_t *>(cos_data),
                                            0, dispatch.element_byte_size_, tmp0, 0, dispatch.element_byte_size_,
                                            plane_elements, plane_elements, plane_elements);
            dispatch.mul_vv_kernel_function(imag_plane, 0, dispatch.element_byte_size_, const_cast<uint8_t *>(sin_data),
                                            0, dispatch.element_byte_size_, tmp1, 0, dispatch.element_byte_size_,
                                            plane_elements, plane_elements, plane_elements);
            dispatch.sub_vv_kernel_function(tmp0, 0, dispatch.element_byte_size_, tmp1, 0, dispatch.element_byte_size_,
                                            tmp2, 0, dispatch.element_byte_size_, plane_elements, plane_elements,
                                            plane_elements);

            dispatch.mul_vv_kernel_function(imag_plane, 0, dispatch.element_byte_size_, const_cast<uint8_t *>(cos_data),
                                            0, dispatch.element_byte_size_, tmp0, 0, dispatch.element_byte_size_,
                                            plane_elements, plane_elements, plane_elements);
            dispatch.mul_vv_kernel_function(real_plane, 0, dispatch.element_byte_size_, const_cast<uint8_t *>(sin_data),
                                            0, dispatch.element_byte_size_, tmp1, 0, dispatch.element_byte_size_,
                                            plane_elements, plane_elements, plane_elements);
            dispatch.add_vv_kernel_function(tmp0, 0, dispatch.element_byte_size_, tmp1, 0, dispatch.element_byte_size_,
                                            imag_plane, 0, dispatch.element_byte_size_, plane_elements, plane_elements,
                                            plane_elements);
            std::memcpy(real_plane, tmp2, static_cast<size_t>(plane_bytes));
        }(),
        "PlaneCompute", context, context->tid);
}

// Interleaved path: re-interleave plane-split [2, seq, half] → [seq, half, 2] via permute_3d,
// then copy any tail elements.
void UnpackRotaryTileInterleaved(SpineRotaryEmbeddingImpl & dispatch,
                                 SpineComputeContext *      context,
                                 const uint8_t *            tile,
                                 uint8_t *                  output,
                                 int64_t                    batch,
                                 int64_t                    head,
                                 int64_t                    sequence_begin,
                                 int64_t                    sequence_count) {
    const int64_t base_offset =
        batch * dispatch.runtime_params_.batch_stride + head * dispatch.runtime_params_.head_stride;
    const int64_t half_rotary_dim = dispatch.runtime_params_.rotary_embedding_dim / 2;
    const int64_t half_bytes      = half_rotary_dim * dispatch.element_byte_size_;
    const int64_t plane_bytes = RotaryPlaneBytes(dispatch.runtime_params_, dispatch.element_byte_size_, sequence_count);
    const int64_t tail_dim    = dispatch.runtime_params_.head_size - dispatch.runtime_params_.rotary_embedding_dim;
    const int64_t tail_bytes  = tail_dim * dispatch.element_byte_size_;
    const auto *  real_plane  = tile;
    const auto *  imag_plane  = real_plane + plane_bytes;
    const auto *  tail_plane  = imag_plane + plane_bytes;
    auto *        dst_base    = output + base_offset * dispatch.element_byte_size_;

    SPINE_KERNEL_DEBUG_PROFILE(
        {
            auto * chunk_dst =
                dst_base + sequence_begin * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
            // Re-interleave Execute output in natural plane-split layout [2, seq, half]
            // back into interleaved [seq, half, 2]. This is the inverse of Pack's
            // permute {2, 0, 1} from [seq, half, 2] -> [2, seq, half].
            dispatch.permute_3d_function(const_cast<uint8_t *>(real_plane), 0,
                                         { plane_bytes, half_bytes, dispatch.element_byte_size_ }, chunk_dst, 0,
                                         { dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_,
                                           2 * dispatch.element_byte_size_, dispatch.element_byte_size_ },
                                         { 2, sequence_count, half_rotary_dim }, { sequence_count, half_rotary_dim, 2 },
                                         { 1, 2, 0 });
        },
        "permute_3d_out", context, context->tid);
    if (tail_dim > 0) {
        SPINE_KERNEL_DEBUG_PROFILE(
            for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
                const int64_t global_sequence = sequence_begin + sequence;
                auto *        dst =
                    dst_base + global_sequence * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
                spe_memcpy(dst + dispatch.runtime_params_.rotary_embedding_dim * dispatch.element_byte_size_,
                           tail_plane + sequence * tail_bytes, tail_bytes);
            },
            "tail_memcpy_out", context, context->tid);
    }
}

// Non-interleaved path: copy real and imag planes back to consecutive halves,
// then copy any tail elements.
void UnpackRotaryTileNonInterleaved(SpineRotaryEmbeddingImpl & dispatch,
                                    SpineComputeContext *      context,
                                    const uint8_t *            tile,
                                    uint8_t *                  output,
                                    int64_t                    batch,
                                    int64_t                    head,
                                    int64_t                    sequence_begin,
                                    int64_t                    sequence_count) {
    const int64_t base_offset =
        batch * dispatch.runtime_params_.batch_stride + head * dispatch.runtime_params_.head_stride;
    const int64_t half_rotary_dim = dispatch.runtime_params_.rotary_embedding_dim / 2;
    const int64_t half_bytes      = half_rotary_dim * dispatch.element_byte_size_;
    const int64_t plane_bytes = RotaryPlaneBytes(dispatch.runtime_params_, dispatch.element_byte_size_, sequence_count);
    const int64_t tail_dim    = dispatch.runtime_params_.head_size - dispatch.runtime_params_.rotary_embedding_dim;
    const int64_t tail_bytes  = tail_dim * dispatch.element_byte_size_;
    const auto *  real_plane  = tile;
    const auto *  imag_plane  = real_plane + plane_bytes;
    const auto *  tail_plane  = imag_plane + plane_bytes;
    auto *        dst_base    = output + base_offset * dispatch.element_byte_size_;

    SPINE_KERNEL_DEBUG_PROFILE(
        for (int64_t sequence = 0; sequence < sequence_count; ++sequence) {
            const int64_t global_sequence = sequence_begin + sequence;
            auto * dst = dst_base + global_sequence * dispatch.runtime_params_.seq_stride * dispatch.element_byte_size_;
            spe_memcpy(dst, real_plane + sequence * half_bytes, half_bytes);
            spe_memcpy(dst + half_bytes, imag_plane + sequence * half_bytes, half_bytes);
            if (tail_dim > 0) {
                spe_memcpy(dst + dispatch.runtime_params_.rotary_embedding_dim * dispatch.element_byte_size_,
                           tail_plane + sequence * tail_bytes, tail_bytes);
            }
        },
        "memcpy_out", context, context->tid);
}

}  // namespace

void SpineRotaryEmbeddingImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl) {
    auto * rotary_operator   = static_cast<SpineRotaryEmbeddingOperator *>(operator_impl);
    input_binding_           = rotary_operator->InputBinding();
    auto & input_tensor_pkg  = operator_impl->GetInputTensor(static_cast<size_t>(input_binding_.input));
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);
    input_type_              = input_tensor_pkg.tensor->tensor_info.data_type;
    element_byte_size_       = ::spacemit::core::SpineDTypeToBytes(input_type_);

    SPINE_EXPECT(input_type_ == output_tensor_pkg.tensor->tensor_info.data_type,
                 "RotaryEmbedding input and output dtypes must match");

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    mul_vv_kernel_function =
        GetBinaryKernelFunction(core_info_u64, input_type_, mlir::speir::spekernel::spe_binary_op::MUL);
    add_vv_kernel_function =
        GetBinaryKernelFunction(core_info_u64, input_type_, mlir::speir::spekernel::spe_binary_op::ADD);
    sub_vv_kernel_function =
        GetBinaryKernelFunction(core_info_u64, input_type_, mlir::speir::spekernel::spe_binary_op::SUB);
    permute_3d_function = mlir::speir::spekernel::get_spe_permute_3d_function(core_info_u64, element_byte_size_);

    SPINE_EXPECT(mul_vv_kernel_function != nullptr, "RotaryEmbedding mul kernel function is not initialized");
    SPINE_EXPECT(add_vv_kernel_function != nullptr, "RotaryEmbedding add kernel function is not initialized");
    SPINE_EXPECT(sub_vv_kernel_function != nullptr, "RotaryEmbedding sub kernel function is not initialized");
    SPINE_EXPECT(permute_3d_function != nullptr, "RotaryEmbedding permute_3d kernel function is not initialized");
}

void SpineRotaryEmbeddingImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl) {
    auto * rotary_operator = static_cast<SpineRotaryEmbeddingOperator *>(operator_impl);
    runtime_params_        = rotary_operator->RuntimeParams();

    // position_ids is now supported: both formats resolve to a per-sequence cache
    // row, which `ResolveCacheRowBase` applies while building each tile. The
    // implementation only ever needs one base row per chunk because the row index
    // steps by exactly one per sequence inside a chunk.

    auto & input_binding = rotary_operator->InputBinding();
    if (input_binding.has_position_ids()) {
        auto * pos_tensor = operator_impl->GetInputTensor(static_cast<size_t>(input_binding.position_ids)).tensor;
        SPINE_EXPECT(pos_tensor != nullptr, "RotaryEmbedding position_ids tensor is null");
        // The buffer is read at run time through this pointer; it is bound here so
        // the compute kernel only needs the runtime params. ReDispatch runs after
        // Dispatch, by which point computed position_ids (e.g. a Range output) are
        // materialised, so the row bounds can finally be checked against real data
        // rather than the shape alone.
        position_ids_data_ = pos_tensor->GetBufferRaw();
        SPINE_EXPECT(position_ids_data_ != nullptr, "RotaryEmbedding position_ids buffer is null");

        // Format 0 reads only the scalar seed; format 1 reads one row index per
        // (batch, sequence). Scanning the real buffer here (rather than trusting
        // the shape) is what lets a computed position_ids fail loudly instead of
        // indexing the cache out of bounds.
        const auto * rows          = reinterpret_cast<const int64_t *>(position_ids_data_);
        int64_t      max_row_index = 0;
        if (runtime_params_.position_ids_format == 0) {
            max_row_index = rows[0];
        } else {
            for (int64_t index = 0; index < runtime_params_.batch_size * runtime_params_.sequence_length; ++index) {
                max_row_index = std::max(max_row_index, rows[index]);
            }
        }
        max_position_id_ = max_row_index;
        // Highest cache row actually addressed, allowing for the per-sequence +1
        // that format 0 applies across the sequence extent.
        const int64_t highest_row =
            max_position_id_ + (runtime_params_.position_ids_format == 0 ? runtime_params_.sequence_length - 1 : 0);
        SPINE_EXPECT(highest_row < runtime_params_.max_sequence_length,
                     "RotaryEmbedding position_ids select cache row {} but cos/sin cache only has {} rows", highest_row,
                     runtime_params_.max_sequence_length);
    } else {
        position_ids_data_ = nullptr;
        max_position_id_   = -1;
    }

    const int64_t thread_num   = GetThreadNum(subgraph_executor);
    const int64_t tcm_size     = static_cast<int64_t>(subgraph_executor.GetSharedMemSize());
    max_sequence_chunk_length_ = ComputeSequenceChunkCapacity(runtime_params_, element_byte_size_, tcm_size);
    sequence_chunk_length_ =
        ComputePlannedSequenceChunkLength(runtime_params_, element_byte_size_, tcm_size, thread_num);
    sequence_chunk_count_ = sequence_chunk_length_ > 0 ? ::spacemit::utils::ceil_divide(runtime_params_.sequence_length,
                                                                                        sequence_chunk_length_) :
                                                         0;
    scratch_stride_bytes_ = RotaryScratchBytes(runtime_params_, element_byte_size_, sequence_chunk_length_);
    scratch_total_bytes_  = scratch_stride_bytes_ * thread_num;
    subgraph_executor.AllocateWorkspaceBuffer(static_cast<size_t>(scratch_total_bytes_));

    if (runtime_params_.interleaved) {
        pack_tile_function   = PackRotaryTileInterleaved;
        unpack_tile_function = UnpackRotaryTileInterleaved;
    } else {
        pack_tile_function   = PackRotaryTileNonInterleaved;
        unpack_tile_function = UnpackRotaryTileNonInterleaved;
    }
}

bool SpineRotaryEmbeddingImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl) {
    UNUSED_PARAMETER(subgraph_executor);

    auto * rotary_operator = static_cast<SpineRotaryEmbeddingOperator *>(operator_impl);
    auto & runtime_params  = rotary_operator->RuntimeParams();
    auto & input_binding   = rotary_operator->InputBinding();

    auto & input_tensor_pkg  = operator_impl->GetInputTensor(static_cast<size_t>(input_binding.input));
    auto & cos_tensor_pkg    = operator_impl->GetInputTensor(static_cast<size_t>(input_binding.cos_cache));
    auto & sin_tensor_pkg    = operator_impl->GetInputTensor(static_cast<size_t>(input_binding.sin_cache));
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    if (input_tensor_pkg.tensor == nullptr || cos_tensor_pkg.tensor == nullptr || sin_tensor_pkg.tensor == nullptr ||
        output_tensor_pkg.tensor == nullptr) {
        return false;
    }

    // position_ids is supported for both formats (see ResolveCacheRowBase); the
    // operator has already validated its shape and dtype.
    const auto input_type = input_tensor_pkg.tensor->tensor_info.data_type;
    if (input_type != SpineDType::kFloat32 && input_type != SpineDType::kFloat16) {
        return false;
    }

    if (cos_tensor_pkg.tensor->tensor_info.data_type != input_type ||
        sin_tensor_pkg.tensor->tensor_info.data_type != input_type ||
        output_tensor_pkg.tensor->tensor_info.data_type != input_type) {
        return false;
    }

    if (input_tensor_pkg.tensor->IsPackedLayout() || cos_tensor_pkg.tensor->IsPackedLayout() ||
        sin_tensor_pkg.tensor->IsPackedLayout() || output_tensor_pkg.tensor->IsPackedLayout()) {
        return false;
    }

    const auto & input_dims = input_tensor_pkg.tensor->tensor_info.shape;
    if (input_dims.size() != 3 && input_dims.size() != 4) {
        return false;
    }

    const auto & cos_dims = cos_tensor_pkg.tensor->tensor_info.shape;
    const auto & sin_dims = sin_tensor_pkg.tensor->tensor_info.shape;
    if (cos_dims != sin_dims) {
        return false;
    }

    const int64_t half_rotary_dim = runtime_params.rotary_embedding_dim / 2;
    if (half_rotary_dim <= 0) {
        return false;
    }

    // Both cache layouts are usable: rank-3 is indexed by (batch, sequence) and
    // rank-2 by the resolved position row. The cache row bound is checked here
    // rather than in ReDispatch because Support() runs before the buffers are
    // bound, and a rank-2 cache must be long enough for the rows this node can
    // select. `position_ids_format` and `max_sequence_length` are both resolved
    // by the operator's ValidateAndInfer, which always runs first.
    if (runtime_params.position_mode == SpineRotaryPositionMode::Matrix) {
        if (cos_dims.size() != 2) {
            return false;
        }
        if (static_cast<int64_t>(cos_dims[1]) != half_rotary_dim) {
            return false;
        }

        // Format 0 selects rows `position_ids[0] + s`, format 1 selects rows
        // already clamped to the sequence extent by the operator's validation.
        // Both therefore need the cache to cover at least `sequence_length - 1`.
        if (runtime_params.sequence_length - 1 >= runtime_params.max_sequence_length) {
            return false;
        }
    } else {
        if (cos_dims.size() != 3) {
            return false;
        }
        if (static_cast<int64_t>(cos_dims[0]) != runtime_params.batch_size ||
            static_cast<int64_t>(cos_dims[1]) != runtime_params.sequence_length ||
            static_cast<int64_t>(cos_dims[2]) != half_rotary_dim) {
            return false;
        }
    }

    return true;
}

void SpineRotaryEmbeddingImpl::operator()(SpineComputeContext *       context,
                                          SpineOperatorPackedTensor * input_tensors,
                                          int64_t                     input_tensor_size,
                                          SpineOperatorPackedTensor * output_tensors,
                                          int64_t                     output_tensor_size,
                                          void *                      prologue_args,
                                          void *                      epilogue_args) {
    UNUSED_PARAMETER(input_tensor_size);
    UNUSED_PARAMETER(output_tensor_size);
    UNUSED_PARAMETER(prologue_args);
    UNUSED_PARAMETER(epilogue_args);

    auto *        input_ptr    = input_tensors[static_cast<size_t>(input_binding_.input)].tensor->GetBufferRaw();
    auto *        cos_ptr      = input_tensors[static_cast<size_t>(input_binding_.cos_cache)].tensor->GetBufferRaw();
    auto *        sin_ptr      = input_tensors[static_cast<size_t>(input_binding_.sin_cache)].tensor->GetBufferRaw();
    auto *        output_ptr   = output_tensors[0].tensor->GetBufferRaw();
    const auto *  position_ids = reinterpret_cast<const int64_t *>(position_ids_data_);
    const int64_t total_rows = runtime_params_.batch_size * runtime_params_.sequence_length * runtime_params_.num_heads;
    if (total_rows == 0) {
        return;
    }

    auto * workspace = reinterpret_cast<uint8_t *>(context->GetWorkspaceBuffer());

    const int64_t ith         = context->tid;
    const int64_t nth         = context->tnum;
    void *        tcm_buffer  = context->GetTCMBuffer(ith);
    const int64_t tcm_size    = static_cast<int64_t>(context->GetSharedMemSize());
    uint8_t *     ws_fallback = workspace + ith * scratch_stride_bytes_;
    const bool    use_tcm     = tcm_buffer != nullptr && scratch_stride_bytes_ <= tcm_size;
    uint8_t *     scratch     = use_tcm ? reinterpret_cast<uint8_t *>(tcm_buffer) : ws_fallback;

    const int64_t total_head_tiles = runtime_params_.batch_size * runtime_params_.num_heads;
    const int64_t tile_bytes       = RotaryTileBytes(runtime_params_, element_byte_size_, sequence_chunk_length_);
    const int64_t plane_bytes      = RotaryPlaneBytes(runtime_params_, element_byte_size_, sequence_chunk_length_);
    auto *        tile             = scratch;
    auto *        tmp0             = scratch + tile_bytes;
    auto *        tmp1             = tmp0 + plane_bytes;
    auto *        tmp2             = tmp1 + plane_bytes;
    auto *        cos_gather_plane = tmp2 + plane_bytes;
    auto *        sin_gather_plane = cos_gather_plane + plane_bytes;

    const int64_t total_tiles      = total_head_tiles * sequence_chunk_count_;
    const int64_t tiles_per_thread = ::spacemit::utils::ceil_divide(total_tiles, nth);
    const auto *  input_bytes      = reinterpret_cast<const uint8_t *>(input_ptr);
    auto *        output_bytes     = reinterpret_cast<uint8_t *>(output_ptr);
    const auto *  cos_cache_bytes  = reinterpret_cast<const uint8_t *>(cos_ptr);
    const auto *  sin_cache_bytes  = reinterpret_cast<const uint8_t *>(sin_ptr);
    for (int64_t begin = ith * tiles_per_thread; begin < total_tiles; begin += nth * tiles_per_thread) {
        const int64_t end = std::min<int64_t>(begin + tiles_per_thread, total_tiles);
        for (int64_t idx = begin; idx < end; ++idx) {
            const int64_t head_tile      = idx / sequence_chunk_count_;
            const int64_t chunk_idx      = idx % sequence_chunk_count_;
            const int64_t batch          = head_tile / runtime_params_.num_heads;
            const int64_t head           = head_tile % runtime_params_.num_heads;
            const int64_t sequence_begin = chunk_idx * sequence_chunk_length_;
            const int64_t sequence_count =
                std::min<int64_t>(sequence_chunk_length_, runtime_params_.sequence_length - sequence_begin);

            pack_tile_function(*this, context, input_bytes, tile, batch, head, sequence_begin, sequence_count);
            ExecuteRotaryTile(*this, context, tile, tmp0, tmp1, tmp2, cos_gather_plane, sin_gather_plane,
                              cos_cache_bytes, sin_cache_bytes, position_ids, batch, sequence_begin, sequence_count);
            unpack_tile_function(*this, context, tile, output_bytes, batch, head, sequence_begin, sequence_count);
        }
    }
}

}  // namespace spacemit::operators
