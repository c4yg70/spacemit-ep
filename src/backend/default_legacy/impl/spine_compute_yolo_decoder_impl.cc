// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_yolo_decoder_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_yolo_decoder.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

namespace {

constexpr int64_t kBboxSideCount = 4;
constexpr int64_t kHalfBboxCount = 2;

int64_t AlignBytes(int64_t offset, int64_t alignment = SPINE_CACHE_LINE) {
    return ::spacemit::utils::ceil_align(offset, alignment);
}

int64_t AllocateTcmRegion(int64_t & offset, int64_t bytes) {
    offset             = AlignBytes(offset);
    auto region_offset = offset;
    offset += bytes;
    return region_offset;
}

bool IsFloatTensor(const SpineOperatorPackedTensor & tensor_pkg) {
    if (tensor_pkg.tensor == nullptr) {
        return false;
    }
    const auto data_type = tensor_pkg.tensor->tensor_info.dtype;
    return data_type == core::dtype::kFloat32 || data_type == core::dtype::kFloat16;
}

bool IsPlainTensor(const SpineOperatorPackedTensor & tensor_pkg) {
    return tensor_pkg.tensor != nullptr && !tensor_pkg.tensor->IsPackedLayout();
}

int64_t ClassInputOffset(const SpineYoloDecoderImpl * dispatch, int64_t batch, int64_t class_idx, int64_t w) {
    const int64_t class_channel = kBboxSideCount * dispatch->reg_max + class_idx;
    return (batch * dispatch->input_channels + class_channel) * dispatch->width + w;
}

int64_t BboxInputOffset(const SpineYoloDecoderImpl * dispatch, int64_t batch, int64_t side, int64_t reg, int64_t w) {
    const int64_t bbox_channel = side * dispatch->reg_max + reg;
    return (batch * dispatch->input_channels + bbox_channel) * dispatch->width + w;
}

int64_t OutputOffset(const SpineYoloDecoderImpl * dispatch, int64_t batch, int64_t channel, int64_t w) {
    return (batch * dispatch->output_channels + channel) * dispatch->width + w;
}

int64_t Aux2ChannelOffset(int64_t channel, int64_t width, int64_t w) {
    return channel * width + w;
}

int64_t Aux1ChannelOffset(int64_t width, int64_t w) {
    return w;
}

int64_t ComputeVlenElems(int64_t vlen_bits, int64_t element_byte_size) {
    const int64_t effective_vlen_bits = (vlen_bits != 0) ? vlen_bits : 1024;
    return std::max<int64_t>(1, element_byte_size > 0 ? effective_vlen_bits / (element_byte_size * 8) : 1);
}

int64_t AllocateYoloDecoderTcm(SpineYoloDecoderImpl * dispatch,
                               int64_t                reg_max,
                               int64_t                cur_tile_w,
                               int64_t                element_byte_size) {
    int64_t       offset = 0;
    const int64_t bytes  = cur_tile_w * element_byte_size;

    const int64_t bbox_softmax_offset  = AllocateTcmRegion(offset, kBboxSideCount * reg_max * bytes);
    const int64_t decoded_offset       = AllocateTcmRegion(offset, kBboxSideCount * bytes);
    const int64_t div_offset           = AllocateTcmRegion(offset, kHalfBboxCount * bytes);
    const int64_t sub2_offset          = AllocateTcmRegion(offset, kHalfBboxCount * bytes);
    const int64_t softmax_cache_bytes  = AlignBytes((reg_max + 1) * cur_tile_w * static_cast<int64_t>(sizeof(float)));
    const int64_t softmax_cache_offset = AllocateTcmRegion(offset, softmax_cache_bytes);

    if (dispatch != nullptr) {
        dispatch->bbox_softmax_offset  = bbox_softmax_offset;
        dispatch->decoded_offset       = decoded_offset;
        dispatch->div_offset           = div_offset;
        dispatch->sub2_offset          = sub2_offset;
        dispatch->softmax_cache_offset = softmax_cache_offset;
    }

    return offset;
}

mlir::speir::spekernel::spe_unary_function_def GetSigmoidKernelFunction(uint64_t core_info_u64, DLDataType data_type) {
    switch (core::DTypeKey(data_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return mlir::speir::spekernel::get_spe_unary_function(core_info_u64, typeid(float), typeid(float),
                                                                  mlir::speir::spekernel::spe_unary_op::Sigmoid);
        case core::DTypeKey(core::dtype::kFloat16):
            return mlir::speir::spekernel::get_spe_unary_function(core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                  mlir::speir::spekernel::spe_unary_op::Sigmoid);
        default:
            return nullptr;
    }
}

mlir::speir::spekernel::spe_softmax_function_def GetSoftmaxCnKernelFunction(uint64_t   core_info_u64,
                                                                            DLDataType data_type) {
    switch (core::DTypeKey(data_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return mlir::speir::spekernel::get_spe_softmax_cn_function(core_info_u64, typeid(float));
        case core::DTypeKey(core::dtype::kFloat16):
            return mlir::speir::spekernel::get_spe_softmax_cn_function(core_info_u64, typeid(_spe_fp16_));
        default:
            return nullptr;
    }
}

mlir::speir::spekernel::spe_binary_function_def GetBinaryKernelFunction(uint64_t   core_info_u64,
                                                                        DLDataType data_type,
                                                                        mlir::speir::spekernel::spe_binary_op op_type,
                                                                        bool rhs_is_scalar) {
    switch (core::DTypeKey(data_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return mlir::speir::spekernel::get_spe_binary_function(core_info_u64, typeid(float), typeid(float),
                                                                   typeid(float), op_type, rhs_is_scalar);
        case core::DTypeKey(core::dtype::kFloat16):
            return mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), op_type, rhs_is_scalar);
        default:
            return nullptr;
    }
}

}  // namespace

void SpineYoloDecoderImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                    SpineOperator *                   operator_impl) {
    auto & input_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    auto input_type  = input_tensor_pkg.tensor->tensor_info.dtype;
    auto output_type = output_tensor_pkg.tensor->tensor_info.dtype;

    input_byte_size  = ::spacemit::core::DTypeBytes(input_type);
    output_byte_size = ::spacemit::core::DTypeBytes(output_type);

    half_scale_data = (output_type == core::dtype::kFloat16) ? reinterpret_cast<int8_t *>(&half_scale_fp16) :
                                                               reinterpret_cast<int8_t *>(&half_scale);

    if ((input_type == core::dtype::kFloat32 && output_type == core::dtype::kFloat32) ||
        (input_type == core::dtype::kFloat16 && output_type == core::dtype::kFloat16)) {
        const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

        sigmoid_kernel_function    = GetSigmoidKernelFunction(core_info_u64, output_type);
        softmax_cn_kernel_function = GetSoftmaxCnKernelFunction(core_info_u64, output_type);
        sub_vv_kernel_function =
            GetBinaryKernelFunction(core_info_u64, output_type, mlir::speir::spekernel::spe_binary_op::SUB, false);
        add_vv_kernel_function =
            GetBinaryKernelFunction(core_info_u64, output_type, mlir::speir::spekernel::spe_binary_op::ADD, false);
        mul_vv_kernel_function =
            GetBinaryKernelFunction(core_info_u64, output_type, mlir::speir::spekernel::spe_binary_op::MUL, false);
        mul_vf_kernel_function =
            GetBinaryKernelFunction(core_info_u64, output_type, mlir::speir::spekernel::spe_binary_op::MUL, true);
        vfmacc_vf_kernel_function =
            GetBinaryKernelFunction(core_info_u64, output_type, mlir::speir::spekernel::spe_binary_op::MUL_ADD, true);
        SPINE_EXPECT(sigmoid_kernel_function != nullptr, "YoloDecoder sigmoid kernel function is not initialized");
        SPINE_EXPECT(softmax_cn_kernel_function != nullptr,
                     "YoloDecoder softmax cn kernel function is not initialized");
        SPINE_EXPECT(sub_vv_kernel_function != nullptr, "YoloDecoder sub vv kernel function is not initialized");
        SPINE_EXPECT(add_vv_kernel_function != nullptr, "YoloDecoder add vv kernel function is not initialized");
        SPINE_EXPECT(mul_vv_kernel_function != nullptr, "YoloDecoder mul vv kernel function is not initialized");
        SPINE_EXPECT(mul_vf_kernel_function != nullptr, "YoloDecoder mul vf kernel function is not initialized");
        SPINE_EXPECT(vfmacc_vf_kernel_function != nullptr, "YoloDecoder vfmacc vv kernel function is not initialized");
    } else {
        SPINE_THROW_EX(
            "YoloDecoder dtype pair input {0} output {1} not implemented, only f32/f32 and f16/f16 are supported.",
            ::spacemit::core::DTypeName(input_type), ::spacemit::core::DTypeName(output_type));
    }
}

void SpineYoloDecoderImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                      SpineOperator *                   operator_impl) {
    auto * yolo_decoder = static_cast<SpineYoloDecoderOperator *>(operator_impl);

    input_shape  = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    output_shape = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    batch_size      = input_shape[0];
    num_class       = yolo_decoder->NumClass();
    reg_max         = yolo_decoder->RegMax();
    width           = input_shape[2];
    input_channels  = input_shape[1];
    output_channels = output_shape[1];
    output_numel    = operator_impl->GetOutputTensor(0).tensor->tensor_info.ElementCount();
    tcm_capacity    = static_cast<int64_t>(subgraph_executor.GetSharedMemSize());

    const int64_t per_w_bytes =
        (kBboxSideCount * reg_max + kBboxSideCount + kHalfBboxCount + kHalfBboxCount) * output_byte_size;
    const int64_t softmax_cache_per_w_bytes = (reg_max + 1) * static_cast<int64_t>(sizeof(float));
    const int64_t vlen_elems                = ComputeVlenElems(vlen, output_byte_size);

    tile_w = (per_w_bytes > 0 && softmax_cache_per_w_bytes > 0) ?
                 tcm_capacity / (per_w_bytes + softmax_cache_per_w_bytes) :
                 0;
    tile_w = std::max<int64_t>(1, std::min<int64_t>(width, tile_w));
    if (tile_w >= vlen_elems) {
        tile_w = std::max<int64_t>(vlen_elems, (tile_w / vlen_elems) * vlen_elems);
    }

    tcm_required_bytes = AllocateYoloDecoderTcm(this, reg_max, tile_w, output_byte_size);
    while (tile_w > 1 && tcm_required_bytes > tcm_capacity) {
        if (tile_w > vlen_elems) {
            tile_w = std::max<int64_t>(vlen_elems, ((tile_w - 1) / vlen_elems) * vlen_elems);
        } else {
            --tile_w;
        }
        tcm_required_bytes = AllocateYoloDecoderTcm(this, reg_max, tile_w, output_byte_size);
    }

    SPINE_EXPECT(tile_w >= 1, "YoloDecoder TCM tile width must be positive");
    SPINE_EXPECT(tcm_required_bytes <= tcm_capacity, "YoloDecoder TCM tile exceeds per-thread TCM capacity");
}

bool SpineYoloDecoderImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    if (operator_impl->InputTensorCount() != 5 || operator_impl->OutputTensorCount() != 1) {
        return false;
    }

    auto & input0_pkg = operator_impl->GetInputTensor(0);
    if (!IsFloatTensor(input0_pkg) || !IsPlainTensor(input0_pkg)) {
        return false;
    }
    const auto data_type = input0_pkg.tensor->tensor_info.dtype;
    for (int64_t i = 1; i < operator_impl->InputTensorCount(); ++i) {
        auto & input_pkg = operator_impl->GetInputTensor(i);
        if (input_pkg.tensor == nullptr || input_pkg.tensor->tensor_info.dtype != data_type ||
            !IsPlainTensor(input_pkg)) {
            return false;
        }
    }
    auto & output_pkg = operator_impl->GetOutputTensor(0);
    if (output_pkg.tensor == nullptr || output_pkg.tensor->tensor_info.dtype != data_type ||
        !IsPlainTensor(output_pkg)) {
        return false;
    }

    auto * yolo_decoder = static_cast<SpineYoloDecoderOperator *>(operator_impl);
    auto & in_shape     = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & out_shape    = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    auto & weight_shape = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto & lt_shape     = operator_impl->GetInputTensor(2).tensor->tensor_info.shape;
    auto & rb_shape     = operator_impl->GetInputTensor(3).tensor->tensor_info.shape;
    auto & scale_shape  = operator_impl->GetInputTensor(4).tensor->tensor_info.shape;

    if (in_shape.size() != 3 || out_shape.size() != 3 || weight_shape.size() != 1 || lt_shape.size() != 3 ||
        rb_shape.size() != 3 || scale_shape.size() != 2) {
        return false;
    }

    const int64_t local_num_class = yolo_decoder->NumClass();
    const int64_t local_reg_max   = yolo_decoder->RegMax();
    const int64_t local_width     = in_shape[2];
    if (local_num_class < 0 || local_reg_max <= 0 || local_width <= 0) {
        return false;
    }
    if (in_shape[1] != local_num_class + kBboxSideCount * local_reg_max || out_shape[0] != in_shape[0] ||
        out_shape[1] != local_num_class + kBboxSideCount || out_shape[2] != local_width) {
        return false;
    }
    if (weight_shape[0] != local_reg_max || lt_shape[0] != 1 || lt_shape[1] != kHalfBboxCount ||
        lt_shape[2] != local_width || rb_shape[0] != 1 || rb_shape[1] != kHalfBboxCount || rb_shape[2] != local_width ||
        scale_shape[0] != 1 || scale_shape[1] != local_width) {
        return false;
    }

    const int64_t tcm_size = static_cast<int64_t>(subgraph_executor.GetSharedMemSize());
    const int64_t local_output_byte_size =
        ::spacemit::core::DTypeBytes(operator_impl->GetOutputTensor(0).tensor->tensor_info.dtype);
    const int64_t local_vlen_elems = ComputeVlenElems(vlen, local_output_byte_size);
    const int64_t aligned_tile_w   = std::min<int64_t>(local_width, local_vlen_elems);
    const int64_t aligned_required =
        AllocateYoloDecoderTcm(nullptr, local_reg_max, aligned_tile_w, local_output_byte_size);
    if (aligned_required > 0 && aligned_required <= tcm_size) {
        return true;
    }

    const int64_t min_required = AllocateYoloDecoderTcm(nullptr, local_reg_max, 1, local_output_byte_size);
    return min_required > 0 && min_required <= tcm_size;
}

void SpineYoloDecoderImpl::operator()(SpineComputeContext *       context,
                                      SpineOperatorPackedTensor * input_tensors,
                                      int64_t                     input_tensor_size,
                                      SpineOperatorPackedTensor * output_tensors,
                                      int64_t                     output_tensor_size,
                                      void *                      prologue_args,
                                      void *                      epilogue_args) {
    (void) input_tensor_size;
    (void) output_tensor_size;
    (void) prologue_args;
    (void) epilogue_args;

    auto * class_bbox_raw           = input_tensors[0].tensor->GetBufferRaw();
    auto * dfl_decode_weight        = input_tensors[1].tensor->GetBufferRaw();
    auto * left_top_offset_data     = input_tensors[2].tensor->GetBufferRaw();
    auto * right_bottom_offset_data = input_tensors[3].tensor->GetBufferRaw();
    auto * grid_restore_scale       = input_tensors[4].tensor->GetBufferRaw();
    auto * output                   = output_tensors[0].tensor->GetBufferRaw();

    auto ith = context->tid;
    auto nth = context->tnum;

    auto * tcm_buffer = reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith));
    SPINE_EXPECT(tcm_buffer != nullptr, "YoloDecoder requires thread-local TCM buffer");
    SPINE_EXPECT(tcm_required_bytes <= static_cast<int64_t>(context->GetSharedMemSize()),
                 "YoloDecoder TCM buffer is smaller than planned tile size");

    std::array<int64_t, 2>   parallel_loop_range{ batch_size, width };
    std::array<ptrdiff_t, 2> loop_nth{ 1, nth };

    schedule::ParallelScheduleForRange<2>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            const int64_t b_start = std::get<0>(range_index_cur[0]);
            const int64_t b_end   = std::get<1>(range_index_cur[0]);
            const int64_t w_start = std::get<0>(range_index_cur[1]);
            const int64_t w_end   = std::get<1>(range_index_cur[1]);

            auto * bbox_softmax  = tcm_buffer + bbox_softmax_offset;
            auto * decoded       = tcm_buffer + decoded_offset;
            auto * div_stage     = tcm_buffer + div_offset;
            auto * sub2_stage    = tcm_buffer + sub2_offset;
            auto * softmax_cache = reinterpret_cast<float *>(tcm_buffer + softmax_cache_offset);

            for (int64_t b = b_start; b < b_end; ++b) {
                // Stage: class branch sigmoid. input[0] channels [4 * reg_max, 4 * reg_max + num_class) -> output [B, 4 + class, W].
                for (int64_t c = 0; c < num_class; ++c) {
                    const int64_t src_offset = ClassInputOffset(this, b, c, w_start);
                    const int64_t dst_offset = OutputOffset(this, b, kBboxSideCount + c, w_start);
                    sigmoid_kernel_function(class_bbox_raw, src_offset * input_byte_size, input_byte_size, output,
                                            dst_offset * output_byte_size, output_byte_size, w_end - w_start, nullptr);
                }
                for (int64_t w_tile_start = w_start; w_tile_start < w_end; w_tile_start += tile_w) {
                    const int64_t cur_w = std::min(tile_w, w_end - w_tile_start);

                    // Stage: bbox DFL softmax + reduce. input[0] channels [0, 4 * reg_max), implicit transpose to [side, reg_max, tile_w].
                    for (int64_t side = 0; side < kBboxSideCount; ++side) {
                        // Stage: softmax axis=reg_max; cn kernel treats N=tile_w, C=reg_max.
                        const int64_t input_offset = BboxInputOffset(this, b, side, 0, w_tile_start) * input_byte_size;
                        const int64_t bbox_softmax_side_offset = side * reg_max * cur_w * output_byte_size;
                        softmax_cn_kernel_function(class_bbox_raw, input_offset, width * input_byte_size, bbox_softmax,
                                                   bbox_softmax_side_offset, cur_w * output_byte_size, cur_w, reg_max,
                                                   softmax_cache);

                        // Stage: DFL reduce conv. decoded[side] = sum_r softmax[side, r] * dfl_decode_weight[r].
                        const int64_t decoded_side_offset = side * cur_w * output_byte_size;
                        int64_t       zero_value{ 0 };
                        spe_fill_n<1>(decoded + decoded_side_offset, cur_w * output_byte_size, &zero_value);
                        for (int64_t r = 0; r < reg_max; ++r) {
                            const int64_t bbox_softmax_reg_offset = (side * reg_max + r) * cur_w * output_byte_size;
                            vfmacc_vf_kernel_function(bbox_softmax, bbox_softmax_reg_offset, output_byte_size,
                                                      dfl_decode_weight, r * input_byte_size, input_byte_size, decoded,
                                                      decoded_side_offset, output_byte_size, cur_w, 1, cur_w);
                        }
                    }

                    // Stage: bbox postprocess. sub = left_top_offset - decoded[0:2]; add = right_bottom_offset + decoded[2:4].
                    // div = (sub + add) / 2; sub2 = add - sub; first concat is [div, sub2].
                    for (int64_t i = 0; i < kHalfBboxCount; ++i) {
                        const int64_t decoded_lt_offset = i * cur_w * output_byte_size;
                        const int64_t decoded_rb_offset = (kHalfBboxCount + i) * cur_w * output_byte_size;
                        const int64_t stage_offset      = i * cur_w * output_byte_size;
                        const int64_t aux_offset        = Aux2ChannelOffset(i, width, w_tile_start) * input_byte_size;
                        sub_vv_kernel_function(left_top_offset_data, aux_offset, input_byte_size, decoded,
                                               decoded_lt_offset, output_byte_size, div_stage, stage_offset,
                                               output_byte_size, cur_w, cur_w, cur_w);
                        add_vv_kernel_function(right_bottom_offset_data, aux_offset, input_byte_size, decoded,
                                               decoded_rb_offset, output_byte_size, sub2_stage, stage_offset,
                                               output_byte_size, cur_w, cur_w, cur_w);
                        add_vv_kernel_function(div_stage, stage_offset, output_byte_size, sub2_stage, stage_offset,
                                               output_byte_size, decoded, decoded_lt_offset, output_byte_size, cur_w,
                                               cur_w, cur_w);
                        mul_vf_kernel_function(decoded, decoded_lt_offset, output_byte_size, half_scale_data, 0,
                                               output_byte_size, decoded, decoded_lt_offset, output_byte_size, cur_w, 1,
                                               cur_w);
                        sub_vv_kernel_function(sub2_stage, stage_offset, output_byte_size, div_stage, stage_offset,
                                               output_byte_size, sub2_stage, stage_offset, output_byte_size, cur_w,
                                               cur_w, cur_w);
                    }

                    // Stage: bbox scale and direct output. channels 0..1 = div * scale; channels 2..3 = sub2 * scale.
                    for (int64_t i = 0; i < kHalfBboxCount; ++i) {
                        const int64_t div_out_offset  = i * cur_w * output_byte_size;
                        const int64_t sub2_out_offset = i * cur_w * output_byte_size;
                        const int64_t scale_offset    = Aux1ChannelOffset(width, w_tile_start) * input_byte_size;
                        const int64_t div_dst_offset  = OutputOffset(this, b, i, w_tile_start) * output_byte_size;
                        const int64_t sub2_dst_offset =
                            OutputOffset(this, b, kHalfBboxCount + i, w_tile_start) * output_byte_size;
                        mul_vv_kernel_function(decoded, div_out_offset, output_byte_size, grid_restore_scale,
                                               scale_offset, input_byte_size, output, div_dst_offset, output_byte_size,
                                               cur_w, cur_w, cur_w);
                        mul_vv_kernel_function(sub2_stage, sub2_out_offset, output_byte_size, grid_restore_scale,
                                               scale_offset, input_byte_size, output, sub2_dst_offset, output_byte_size,
                                               cur_w, cur_w, cur_w);
                    }
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
