// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/spe_kernel_emitc_prologue.h"

#include <optional>
#include <set>
#include <string_view>
#include <tuple>

namespace cinn {
namespace backends {
namespace {

// (func_name, optional scope) -> template declaration body (trailing semicolon included). The
// signature must match the retained explicit instantiation bit-for-bit or the
// JIT object fails to link; keep in sync with spe_kernel_func_types.h /
// spe_kernel_ext.h / the kEntries registry.
struct KernelDecl {
    std::string_view func_name;
    std::string_view decl;
    // Public and extension kernels can have the same name with different ABIs.
    std::optional<SpeKernelScope> scope{};
};

constexpr KernelDecl kKernelDecls[] = {
    { "spe_cast_2d",
      "template <typename I, typename O>\n"
      "void spe_cast_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_clip_2d",
      "template <typename T>\n"
      "void spe_clip_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, T minimum, T maximum);" },
    { "spe_logical_unary_2d",
      "template <mlir::speir::spekernel_ext::spe_logical_op op>\n"
      "void spe_logical_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_logical_binary_2d",
      "template <mlir::speir::spekernel_ext::spe_logical_op op>\n"
      "void spe_logical_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_bitwise_unary_2d",
      "template <typename T, mlir::speir::spekernel_ext::spe_bitwise_op op>\n"
      "void spe_bitwise_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1);" },
    { "spe_bitwise_binary_2d",
      "template <typename T, mlir::speir::spekernel_ext::spe_bitwise_op op>\n"
      "void spe_bitwise_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_unary_2d",
      "template <typename I, typename O, spe_unary_op op>\n"
      "void spe_unary_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, void * config);" },
    { "spe_binary_2d",
      "template <typename L, typename R, typename O, spe_binary_op op>\n"
      "void spe_binary_2d(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3);" },
    { "spe_unary_2d_quantize",
      "template <typename I, typename O, spe_unary_op op>\n"
      "void spe_unary_2d_quantize(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, void * config, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp);" },
    { "spe_binary_2d_quantize",
      "template <typename L, typename R, typename O, spe_binary_op op>\n"
      "void spe_binary_2d_quantize(void * lhs, int64_t lhs_offset, int64_t lhs_stride, void * rhs, int64_t rhs_offset, int64_t rhs_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, int64_t x2, int64_t x3, float lhs_scale, int32_t lhs_zp, float rhs_scale, int32_t rhs_zp, float out_scale, int32_t out_zp);" },
    { "spe_quantize_2d",
      "template <typename I, typename O>\n"
      "void spe_quantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float out_scale, int32_t out_zp);" },
    { "spe_dequantize_2d",
      "template <typename I, typename O>\n"
      "void spe_dequantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zp);" },
    { "spe_requantize_2d",
      "template <typename I, typename O>\n"
      "void spe_requantize_2d(void * in, int64_t in_offset, int64_t in_stride, void * out, int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, float in_scale, int32_t in_zp, float out_scale, int32_t out_zp);" },

    { "spe_quantize",
      "template <typename I, typename O>\n"
      "void spe_quantize(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,\n"
      "    void * scale, int64_t scale_offset, const std::array<int64_t, 1> & scale_stride,\n"
      "    void * zp, int64_t zp_offset, const std::array<int64_t, 1> & zp_stride,\n"
      "    void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "    int64_t n, int64_t c);" },
    { "spe_quantize_with_scale_type",
      "template <typename I, typename S, typename O>\n"
      "void spe_quantize_with_scale_type(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,\n"
      "    void * scale, int64_t scale_offset, const std::array<int64_t, 1> & scale_stride,\n"
      "    void * zp, int64_t zp_offset, const std::array<int64_t, 1> & zp_stride,\n"
      "    void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "    int64_t n, int64_t c);" },
    { "spe_dequantize",
      "template <typename I, typename O>\n"
      "void spe_dequantize(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,\n"
      "    void * scale, int64_t scale_offset, const std::array<int64_t, 1> & scale_stride,\n"
      "    void * zp, int64_t zp_offset, const std::array<int64_t, 1> & zp_stride,\n"
      "    void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "    int64_t n, int64_t c);" },
    { "spe_col_scale",
      "template <typename in_type, typename out_type>\n"
      "void spe_col_scale(void * in_scale, void * weight_scale, void * out_scale, void * col_scale,\n"
      "                   int64_t channels, int64_t weight_scale_count);" },
    { "spe_colsum_colscale_hp",
      "template <typename T, typename C>\n"
      "void spe_colsum_colscale_hp(void * weight, void * bias, void * in_scale, void * weight_scale,\n"
      "    void * out_scale, void * hp_bias, void * hp_scale, std::array<int64_t, 5> shape,\n"
      "    int64_t in_nc_stride, int64_t groups, int64_t channels_per_group,\n"
      "    int64_t weight_scale_count, T in_zp, T out_zp);\n" },
    { "spe_colsum",
      "template <typename T, typename C = int32_t>\n"
      "void spe_colsum(void * in, void * out, std::array<int64_t, 5> in_shape,\n"
      "                int64_t in_nc_stride, int64_t out_nc_stride, int64_t nb, T zp);" },
    { "spe_binary_quantize",
      "template <typename L, typename R, typename O, spe_binary_op op, bool vector_scalar>\n"
      "void spe_binary_quantize(MEMREF_ARGDEF_STRIDEN(L, lhs, 1), MEMREF_ARGDEF_STRIDEN(R, rhs, 1),\n"
      "                         MEMREF_ARGDEF_STRIDEN(O, out, 1), int64_t lhs_size, int64_t rhs_size,\n"
      "                         int64_t out_size, float lhs_scale, int32_t lhs_zero_point,\n"
      "                         float rhs_scale, int32_t rhs_zero_point, float out_scale, int32_t out_zero_point);" },
    { "spe_unary_quantize",
      "template <typename I, typename O, spe_unary_op op>\n"
      "void spe_unary_quantize(MEMREF_ARGDEF_STRIDEN(I, in, 1), MEMREF_ARGDEF_STRIDEN(O, out, 1),\n"
      "                        int64_t size, void * config, float in_scale, int32_t in_zero_point,\n"
      "                        float out_scale, int32_t out_zero_point);" },
    { "spe_pool2d_avg_quantize_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_avg_quantize_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                                   int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                                   int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                                   int64_t ow_stride, int64_t count_include_pad, float in_scale,\n"
      "                                   int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
    { "spe_memcpy", "void spe_memcpy(void * dst, const void * src, int64_t size);" },
    { "spe_fill_n",
      "template <size_t element_bytes>\n"
      "void * spe_fill_n(void * dst, int64_t size, const void * val_ptr);" },
    { "spe_gather",
      "template <size_t element_bytes, typename Index>\n"
      "void spe_gather(const void * data, const void * indices, void * output, int64_t axis_extent,\n"
      "                int64_t axis_stride, int64_t data_step, int64_t index_step, int64_t output_step, int64_t count);" },
    { "spe_memcpy2d",
      "template <size_t element_bytes>\n"
      "void spe_memcpy2d(void * in, int64_t in_offset, int64_t in_stride_0, void * out,\n"
      "                  int64_t out_offset, int64_t out_stride_0, int64_t n, int64_t c);" },
    { "spe_memcpy2d_quantize",
      "template <typename in_type>\n"
      "void spe_memcpy2d_quantize(void * in, int64_t in_offset, int64_t in_stride_0, void * out,\n"
      "                           int64_t out_offset, int64_t out_stride_0, float in_scale, int32_t in_zero_point,\n"
      "                           float out_scale, int32_t out_zero_point, int64_t n, int64_t c);" },
    { "spe_cast",
      "template <typename in_type, typename out_type>\n"
      "void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),\n"
      "              MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t size);" },
    { "spe_permute",
      "template <size_t element_bytes>\n"
      "void spe_permute(void * in, int64_t in_offset, const std::array<int64_t, 2UL> & in_stride,\n"
      "                 void * out, int64_t out_offset, const std::array<int64_t, 2UL> & out_stride,\n"
      "                 const std::array<int64_t, 2UL> & in_size, void * cache_buffer);" },
    { "spe_pack",
      "template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb,\n"
      "          bool perm_inner, bool perm_outer>\n"
      "void spe_pack(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,\n"
      "              void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "              const std::array<int64_t, 2> & in_size, const std::array<int64_t, 4> & out_size,\n"
      "              void * pad_raw);" },
    { "spe_binary",
      "template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op,\n"
      "          bool vector_scalar>\n"
      "void spe_binary(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),\n"
      "                MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),\n"
      "                MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t lhs_size, int64_t rhs_size,\n"
      "                int64_t out_size);" },
    { "spe_unary",
      "template <typename in_type, typename out_type, spe_unary_op op>\n"
      "void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),\n"
      "               MEMREF_ARGDEF_STRIDEN(out_type, out, 1), int64_t size, void * config);" },
    { "spe_reduce_avg_cn",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_reduce_sum_cn",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_sum_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_reduce_max_cn",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_layernorm_nc",
      "template <typename in_type>\n"
      "void spe_layernorm_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,\n"
      "                      void * gamma, int64_t gamma_offset, void * beta, int64_t beta_offset,\n"
      "                      void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,\n"
      "                      int64_t n, int64_t c, float epsilon, void * workspace);" },
    { "spe_layernorm_quantize_nc",
      "template <typename in_type>\n"
      "void spe_layernorm_quantize_nc(void * in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,\n"
      "                      void * gamma, int64_t gamma_offset, void * beta, int64_t beta_offset,\n"
      "                      void * out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,\n"
      "                      int64_t n, int64_t c, float epsilon, float in_scale, int32_t in_zero_point,\n"
      "                      float out_scale, int32_t out_zero_point, void * workspace);" },
    { "spe_reduce_avg_nc",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_avg_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_reduce_sum_nc",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_sum_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_reduce_max_nc",
      "template <typename in_type, typename out_type, size_t epilogue_type>\n"
      "void spe_reduce_max_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "                       int64_t n_start, void * epilogue);" },
    { "spe_log_softmax_nc",
      "template <typename T>\n"
      "void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_log_softmax_cn",
      "template <typename T>\n"
      "void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_softmax_nc",
      "template <typename T>\n"
      "void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_softmax_cn",
      "template <typename T>\n"
      "void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t c, int64_t n, void * workspace);",
      SpeKernelScope::kSpeKernelExt },
    { "spe_softmax_nc",
      "template <typename T>\n"
      "void spe_softmax_nc(void * input, int64_t input_offset, int64_t input_stride, void * output,\n"
      "                    int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,\n"
      "                    void * softmax_buffer);",
      SpeKernelScope::kSpeKernel },
    { "spe_softmax_cn",
      "template <typename T>\n"
      "void spe_softmax_cn(void * input, int64_t input_offset, int64_t input_stride, void * output,\n"
      "                    int64_t output_offset, int64_t output_stride, int64_t n, int64_t c,\n"
      "                    void * softmax_buffer);",
      SpeKernelScope::kSpeKernel },
    { "spe_mmt4d",
      "template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,\n"
      "          bool blockwise_output, size_t epilogue_type>\n"
      "void spe_mmt4d(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride,\n"
      "               void * rhs, int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride,\n"
      "               void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "               int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,\n"
      "               void * epilogue);" },
    { "spe_mmt4d_quantize",
      "template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,\n"
      "          bool blockwise_output, size_t epilogue_type>\n"
      "void spe_mmt4d_quantize(void * lhs, int64_t lhs_offset, const std::array<int64_t, 2> & lhs_stride,\n"
      "               void * rhs, int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride,\n"
      "               void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "               int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,\n"
      "               void * epilogue);" },
    { "spe_mmt4d_transb",
      "template <typename lhs_type, typename rhs_type, typename out_type, typename kernel_block,\n"
      "          bool blockwise_output, size_t epilogue_type>\n"
      "void spe_mmt4d_transb(void * lhs, int64_t lhs_offset,\n"
      "                      const std::array<int64_t, 2> & lhs_stride, void * rhs,\n"
      "                      int64_t rhs_offset, const std::array<int64_t, 2> & rhs_stride,\n"
      "                      void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "                      int64_t m, int64_t n, int64_t k, int64_t m_start, int64_t n_start,\n"
      "                      void * epilogue);" },
    { "spe_im2col_pack_2d",
      "template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb,\n"
      "          size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,\n"
      "          size_t dilation_h, size_t dilation_w>\n"
      "void spe_im2col_pack_2d(void * in, int64_t in_offset, const std::array<int64_t, 2> & in_stride,\n"
      "                        void * out, int64_t out_offset, const std::array<int64_t, 2> & out_stride,\n"
      "                        const int64_t * input_shape, const int64_t * output_shape,\n"
      "                        int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom,\n"
      "                        int64_t output_start, int64_t output_count, void * pad_raw);" },
    { "spe_direct_conv2d",
      "template <typename feature_type, typename weight_type, typename out_type,\n"
      "          typename kernel_block, size_t slide_h, size_t kernel_h, size_t kernel_w,\n"
      "          size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w,\n"
      "          size_t epilogue_type>\n"
      "void spe_direct_conv2d(void * feature, int64_t feature_offset,\n"
      "                       const std::array<int64_t, 4> & feature_stride, void * weight,\n"
      "                       int64_t weight_offset, const std::array<int64_t, 4> & weight_stride,\n"
      "                       void * out, int64_t out_offset, const std::array<int64_t, 3> & out_stride,\n"
      "                       int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,\n"
      "                       int64_t m_start, int64_t n_start, void * epilogue);" },
    { "spe_direct_conv2d_quantize_channel",
      "template <typename feature_type, typename weight_type, typename out_type,\n"
      "          typename kernel_block, size_t slide_h, size_t kernel_h, size_t kernel_w,\n"
      "          size_t stride_h, size_t stride_w, size_t dilation_h, size_t dilation_w,\n"
      "          size_t epilogue_type>\n"
      "void spe_direct_conv2d_quantize_channel(void * feature, int64_t feature_offset,\n"
      "                       const std::array<int64_t, 4> & feature_stride, void * weight,\n"
      "                       int64_t weight_offset, const std::array<int64_t, 4> & weight_stride,\n"
      "                       void * out, int64_t out_offset, const std::array<int64_t, 3> & out_stride,\n"
      "                       int64_t b, int64_t h, int64_t m, int64_t n, int64_t k,\n"
      "                       int64_t m_start, int64_t n_start, void * epilogue);" },
    { "spe_conv2d_direct_pack",
      "template <typename T, size_t mb, size_t kb>\n"
      "void spe_conv2d_direct_pack(void * data_im, void * data_col,\n"
      "                            std::array<int64_t, 2> i_size, std::array<int64_t, 2> i_stride,\n"
      "                            std::array<int64_t, 2> o_start, std::array<int64_t, 3> o_size,\n"
      "                            int64_t pad_t, int64_t pad_l, int64_t input_channels, void * pad);" },
    { "spe_conv2d_transpose_mmt4d_pack_weight",
      "template <typename T, size_t nb, size_t kb, bool perm_inner>\n"
      "void spe_conv2d_transpose_mmt4d_pack_weight(const T* weight, T* packed,\n"
      "    int64_t ic, int64_t oc, int64_t kh, int64_t kw, int64_t group);" },
    { "spe_col2im_2d_nc",
      "template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>\n"
      "void spe_col2im_2d_nc(const in_type* data_col, out_type* data_acc,\n"
      "    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,\n"
      "    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,\n"
      "    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    int64_t channels, int64_t pad_t, int64_t pad_l);" },
    { "spe_col2im_2d_nc_common",
      "template <typename in_type, typename out_type>\n"
      "void spe_col2im_2d_nc_common(const in_type* data_col, out_type* data_acc,\n"
      "    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,\n"
      "    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,\n"
      "    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    int64_t channels, int64_t kh, int64_t kw, int64_t sh, int64_t sw,\n"
      "    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l);" },
    { "spe_conv2d_transpose_finalize_quantize",
      "void spe_conv2d_transpose_finalize_quantize(const int32_t* acc, const float* bias, const float* scale, int8_t* output,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    std::array<int64_t, 2> output_stride, int64_t channels, int8_t output_zero_point);" },
    { "spe_conv2d_transpose_finalize",
      "template <typename T>\n"
      "void spe_conv2d_transpose_finalize(const float* acc, const float* bias, T* output,\n"
      "    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,\n"
      "    std::array<int64_t, 2> output_stride, int64_t channels,\n"
      "    float clip_min, float clip_max);" },
    { "spe_im2col_2d_nc",
      "template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>\n"
      "void spe_im2col_2d_nc(void * data_im, void * data_col, std::array<int64_t, 2> i_size,\n"
      "                      std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,\n"
      "                      std::array<int64_t, 2> o_size, int64_t pad_t, int64_t pad_l,\n"
      "                      int64_t group_channels, int64_t input_channels, void * pad);" },
    { "spe_im2col_2d_nc_common",
      "template <typename T>\n"
      "void spe_im2col_2d_nc_common(void * data_im, void * data_col, std::array<int64_t, 2> i_size,\n"
      "                             std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_start,\n"
      "                             std::array<int64_t, 2> o_size, int64_t kh, int64_t kw, int64_t sh,\n"
      "                             int64_t sw, int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l,\n"
      "                             int64_t group_channels, int64_t input_channels, void * pad);" },
    { "spe_conv2d_dw_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_conv2d_dw_nc(const T * const * input_rows, void * weight, void * out,\n"
      "                         int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                         int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                         int64_t oh_stride, int64_t ow_stride, void * epilogue, void * pad);" },
    { "spe_conv2d_dw_nc_common",
      "template <typename T, size_t nb, size_t epilogue_type>\n"
      "void spe_conv2d_dw_nc_common(const T * const * input_rows, void * weight, void * out,\n"
      "                             int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                             int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                             int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw,\n"
      "                             int64_t sh, int64_t sw, int64_t dh, int64_t dw,\n"
      "                             void * epilogue, void * pad);" },
    { "spe_conv2d_gdw_nc",
      "template <typename T, size_t nb, size_t mult, size_t epilogue_type>\n"
      "void spe_conv2d_gdw_nc(const T * const * input_rows, void * weight, void * out,\n"
      "                       int64_t input_row_count, int64_t valid_w_begin, int64_t valid_w_end,\n"
      "                       int64_t iw_stride, int64_t cin, int64_t oh, int64_t ow,\n"
      "                       int64_t oh_stride, int64_t ow_stride, int64_t kh, int64_t kw,\n"
      "                       int64_t sh, int64_t sw, int64_t dh, int64_t dw,\n"
      "                       void * epilogue, void * pad);" },
    { "spe_pool2d_avg_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_avg_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                          int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                          int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                          int64_t ow_stride, int64_t count_include_pad);" },
    { "spe_pool2d_max_nc",
      "template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh,\n"
      "          size_t dw, size_t epilogue_type>\n"
      "void spe_pool2d_max_nc(const T * const * input_rows, void * out, int64_t input_row_count,\n"
      "                          int64_t valid_w_begin, int64_t valid_w_end, int64_t iw_stride,\n"
      "                          int64_t cin, int64_t oh, int64_t ow, int64_t oh_stride,\n"
      "                          int64_t ow_stride);" },
    { "spe_mv",
      "template <typename T, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>\n"
      "void spe_mv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m,\n"
      "            void * epilogue);" },
    { "spe_resize2d_linear_nc",
      "template <typename T, size_t nb,\n"
      "          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>\n"
      "void spe_resize2d_linear_nc(void * in, void * out, int64_t cin,\n"
      "                            std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,\n"
      "                            std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin,\n"
      "                            std::array<int64_t, 2> o_start, std::array<int64_t, 2> o_size,\n"
      "                            std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);" },
    { "spe_resize2d_nearest_nc",
      "template <typename T, size_t nb,\n"
      "          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,\n"
      "          spe_resize2d_nearest_mode nearest_mode>\n"
      "void spe_resize2d_nearest_nc(void * in, void * out, int64_t cin,\n"
      "                             std::array<int64_t, 2> i_full, std::array<int64_t, 2> o_full,\n"
      "                             std::array<int64_t, 2> i_view, std::array<int64_t, 2> i_origin,\n"
      "                             std::array<int64_t, 2> o_start, std::array<int64_t, 2> o_size,\n"
      "                             std::array<int64_t, 2> i_stride, std::array<int64_t, 2> o_stride);" },
    { "spe_conv2d_mmt4d_pack_weight",
      "template <typename T, size_t nb, size_t kb, bool perm_inner>\n"
      "void spe_conv2d_mmt4d_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh,\n"
      "                                  int64_t kw, int64_t oc, int64_t group, int64_t nc_start,\n"
      "                                  int64_t nc_count, void * pad);" },
    { "spe_conv2d_direct_pack_weight",
      "template <typename T, size_t nb, size_t kb>\n"
      "void spe_conv2d_direct_pack_weight(void * weight, void * packed, int64_t oc, int64_t ic,\n"
      "                                   int64_t kh, int64_t kw, int64_t group, int64_t nc_start,\n"
      "                                   int64_t nc_count, void * pad);" },
    { "spe_conv2d_dw_pack_weight",
      "template <typename T>\n"
      "void spe_conv2d_dw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw,\n"
      "                               int64_t nb);" },
    { "spe_conv2d_gdw_pack_weight",
      "template <typename T>\n"
      "void spe_conv2d_gdw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw,\n"
      "                                int64_t nb, int64_t multiplier);" },
    { "spe_conv2d_expand_mmt4d_pack_weight",
      "template <typename T, size_t nb, size_t kb, bool perm_inner>\n"
      "void spe_conv2d_expand_mmt4d_pack_weight(void * weight, void * packed, int64_t ic,\n"
      "                                         int64_t ic_expand, int64_t kh, int64_t kw,\n"
      "                                         int64_t kw_expand, int64_t oc, int64_t nc_start,\n"
      "                                         int64_t nc_count, void * pad);" },
    { "spe_reduce_nc",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n);" },
    { "spe_reduce_cn",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n);" },
    { "spe_reduce_quantize_nc",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
    { "spe_reduce_quantize_cn",
      "template <typename in_type, typename out_type, spe_reduce_op op>\n"
      "void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),\n"
      "    MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2), int64_t c, int64_t n,\n"
      "    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point);" },
};

std::string FindKernelDecl(const std::string & func_name, SpeKernelScope scope) {
    for (const auto & entry : kKernelDecls) {
        if (entry.func_name == func_name && (!entry.scope || *entry.scope == scope)) {
            return std::string(entry.decl);
        }
    }
    return {};
}

const char * ArchName(SpeKernelArch arch) {
    switch (arch) {
        case SpeKernelArch::kScalar:
            return "scalar";
        case SpeKernelArch::kRvv:
            return "rvv";
        case SpeKernelArch::kIme1:
            return "ime1";
        case SpeKernelArch::kIme2:
            return "ime2";
    }
    return "scalar";
}

const char * ScopeName(SpeKernelScope scope) {
    return scope == SpeKernelScope::kSpeKernelExt ? "spekernel_ext" : "spekernel";
}

}  // namespace

std::string SpeKernelEmitCDecls(const std::vector<SpeKernelEmitCUse> & uses) {
    // Deduplicate and order (scope, arch, func_name) so the emitted text is
    // stable and each declaration appears once.
    std::set<std::tuple<int, int, std::string>> ordered;
    for (const auto & use : uses) {
        ordered.emplace(static_cast<int>(use.ns.scope), static_cast<int>(use.ns.arch), use.func_name);
    }

    std::string out;
    out +=
        "// --- on-demand kernel ABI (keep in sync with spe_kernel_func_types.h, -----\n"
        "// --- spe_kernel_def.h, spe_kernel_ext.h and the SPE registry) -------------\n\n";

    // Memref parameter macros the declarations expand; stride/offset are bytes,
    // except for spe_memcpy2d_quantize, whose offsets/strides are elements.
    out +=
        "#define MEMREF_ARGDEF_STRIDE0(type, name) void *name, int64_t name##_offset\n"
        "#define MEMREF_ARGDEF_STRIDE1(type, name) MEMREF_ARGDEF_STRIDE0(type, name), int64_t name##_stride_0\n"
        "#define MEMREF_ARGDEF_STRIDE2(type, name) MEMREF_ARGDEF_STRIDE1(type, name), int64_t name##_stride_1\n"
        "#define MEMREF_ARGDEF_STRIDE3(type, name) MEMREF_ARGDEF_STRIDE2(type, name), int64_t name##_stride_2\n"
        "#define MEMREF_ARGDEF_STRIDE4(type, name) MEMREF_ARGDEF_STRIDE3(type, name), int64_t name##_stride_3\n"
        "#define MEMREF_ARGDEF_STRIDEN(type, name, N) MEMREF_ARGDEF_STRIDE##N(type, name)\n"
        "#define MEMREF_ARGDEF_STRIDEN_CXX(type, name, N) \\\n"
        "    void *name, int64_t name##_offset, const std::array<int64_t, N> &name##_stride\n\n";

    // Kernel-block tags the mmt4d/direct_conv2d template parameters name.
    out +=
        "namespace mlir::speir::spekernel {\n"
        "struct spe_kernel_block_m4n16k8 { static constexpr size_t mb = 4; static constexpr size_t nb = 16; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m8n16k8 { static constexpr size_t mb = 8; static constexpr size_t nb = 16; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m8n32k8 { static constexpr size_t mb = 8; static constexpr size_t nb = 32; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m8n8k8 { static constexpr size_t mb = 8; static constexpr size_t nb = 8; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m16n8k8 { static constexpr size_t mb = 16; static constexpr size_t nb = 8; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m16n4k8 { static constexpr size_t mb = 16; static constexpr size_t nb = 4; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m8n32k16 { static constexpr size_t mb = 8; static constexpr size_t nb = 32; static constexpr size_t kb = 16; };\n"
        "struct spe_kernel_block_m16n32k8 { static constexpr size_t mb = 16; static constexpr size_t nb = 32; static constexpr size_t kb = 8; };\n"
        "struct spe_kernel_block_m16n32k16 { static constexpr size_t mb = 16; static constexpr size_t nb = 32; static constexpr size_t kb = 16; };\n"
        "struct spe_kernel_block_m16n16k32 { static constexpr size_t mb = 16; static constexpr size_t nb = 16; static constexpr size_t kb = 32; };\n"
        "struct spe_kernel_block_m32n32k16 { static constexpr size_t mb = 32; static constexpr size_t nb = 32; static constexpr size_t kb = 16; };\n"
        "struct spe_kernel_block_m32n32k32 { static constexpr size_t mb = 32; static constexpr size_t nb = 32; static constexpr size_t kb = 32; };\n"
        "struct spe_kernel_block_m16n16k16 { static constexpr size_t mb = 16; static constexpr size_t nb = 16; static constexpr size_t kb = 16; };\n"
        "}  // namespace mlir::speir::spekernel\n\n";

    // Resize nearest-mode and logical/bitwise op tokens named by ext kernel templates.
    out +=
        "namespace mlir::speir::spekernel_ext {\n"
        "enum class spe_resize2d_nearest_mode : size_t {\n"
        "    NEAREST_MODE_FLOOR              = 0,\n"
        "    NEAREST_MODE_ROUND_PREFER_FLOOR = 1,\n"
        "};\n"
        "enum class spe_logical_op : int64_t {\n"
        "    Not = 0,\n"
        "    And = 1,\n"
        "    Or  = 2,\n"
        "    Xor = 3,\n"
        "};\n"
        "enum class spe_bitwise_op : int64_t {\n"
        "    Not        = 0,\n"
        "    And        = 1,\n"
        "    Or         = 2,\n"
        "    Xor        = 3,\n"
        "    ShiftLeft  = 4,\n"
        "    ShiftRight = 5,\n"
        "};\n"
        "}  // namespace mlir::speir::spekernel_ext\n\n";

    // Group the requested declarations by scope/arch and emit one namespace
    // block per non-empty group.
    int current_scope = -1;
    int current_arch  = -1;
    for (const auto & [scope, arch, func_name] : ordered) {
        const std::string decl = FindKernelDecl(func_name, static_cast<SpeKernelScope>(scope));
        if (decl.empty()) {
            continue;
        }
        if (scope != current_scope || arch != current_arch) {
            if (current_scope != -1) {
                out += "}  // namespace mlir::speir::";
                out += ScopeName(static_cast<SpeKernelScope>(current_scope));
                out += "::";
                out += ArchName(static_cast<SpeKernelArch>(current_arch));
                out += "\n\n";
            }
            current_scope = scope;
            current_arch  = arch;
            out += "namespace mlir::speir::";
            out += ScopeName(static_cast<SpeKernelScope>(scope));
            out += "::";
            out += ArchName(static_cast<SpeKernelArch>(arch));
            out += " {\n";
        }
        out += decl;
        out += "\n";
    }
    if (current_scope != -1) {
        out += "}  // namespace mlir::speir::";
        out += ScopeName(static_cast<SpeKernelScope>(current_scope));
        out += "::";
        out += ArchName(static_cast<SpeKernelArch>(current_arch));
        out += "\n";
    }

    out +=
        "\n#undef MEMREF_ARGDEF_STRIDEN_CXX\n"
        "#undef MEMREF_ARGDEF_STRIDEN\n"
        "#undef MEMREF_ARGDEF_STRIDE4\n"
        "#undef MEMREF_ARGDEF_STRIDE3\n"
        "#undef MEMREF_ARGDEF_STRIDE2\n"
        "#undef MEMREF_ARGDEF_STRIDE1\n"
        "#undef MEMREF_ARGDEF_STRIDE0\n";
    return out;
}

}  // namespace backends
}  // namespace cinn
