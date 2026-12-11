// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/kernel_abi.h"

#include <sstream>
#include <string>

#include "paddle/cinn/ir/ir.h"
#include "paddle/common/enforce.h"
#include "spe_kernel_cxx.h"
#include "spert_arch_info.h"

namespace cinn::backends {

namespace {

using ::mlir::speir::spekernel::spe_binary_op;
using ::mlir::speir::spekernel::spe_unary_op;

int IntAttr(const ir::Call * op, const char * key, int fallback = 0) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<int>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be int", key));
    return std::get<int>(it->second);
}

std::string StringAttr(const ir::Call * op, const char * key, std::string fallback = {}) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be string", key));
    return std::get<std::string>(it->second);
}

std::string BoolToken(int value) { return value != 0 ? "true" : "false"; }

// Map the lowering's `spe.epilogue_type` bit set to the spine-kernel token of
// the SAME value. NONE is 1 (not 0) and the fused ADD_BIAS|MINMAXCLIP pack is
// 136, so a "nonzero means clip" fold would silently pick the wrong template
// instantiation.
std::string EpilogueToken(const ir::Call * op, int fallback = 0) {
    const int value = IntAttr(op, "spe.epilogue_type", fallback);
    if (value == static_cast<int>(EPILOGUE_TYPE_NONE)) return "EPILOGUE_TYPE_NONE";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP)) return "EPILOGUE_TYPE_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)) return "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_REQUANT)) return "EPILOGUE_TYPE_MINMAXCLIP_REQUANT";
    if (value == static_cast<int>(EPILOGUE_TYPE_MINMAXCLIP_DEQUANT)) return "EPILOGUE_TYPE_MINMAXCLIP_DEQUANT";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE epilogue type %d", value));
}

std::string Block(int mb, int nb, int kb) {
    return "spe_kernel_block_m" + std::to_string(mb) + "n" + std::to_string(nb) + "k" + std::to_string(kb);
}

// Map the lowering's `spe.coordinate_mode` / `spe.nearest_mode` ints to the
// qualified enum tokens of the resize2d template non-type parameters. Values
// follow spe_resize_op_coordinate_mode / spe_resize2d_nearest_mode; anything
// else fails loud rather than silently picking the wrong instantiation.
std::string CoordModeToken(const ir::Call * op) {
    const int value = IntAttr(op, "spe.coordinate_mode", 0);
    if (value == 0) return "mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC";
    if (value == 1) return "mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE coordinate mode %d", value));
}

std::string NearestModeToken(const ir::Call * op) {
    const int value = IntAttr(op, "spe.nearest_mode", 0);
    if (value == 0) return "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR";
    if (value == 1) return "mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR";
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE nearest mode %d", value));
}

SpeKernelNs SelectMemcpy(SpeKernelTarget arch, const ir::Call *) { return SelectSpeMemcpyNs(arch); }
SpeKernelNs SelectMemcpy2d(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeMemcpy2dNs(arch, SpeElementBytes(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectMemcpy2dQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeMemcpy2dQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")));
}
SpeKernelNs SelectFillN(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeFillNNs(arch, IntAttr(op, "spe.element_bytes", 4));
}
SpeKernelNs SelectCast(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeCastNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                           SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "float")));
}
SpeKernelNs SelectPermute(SpeKernelTarget arch, const ir::Call * op) {
    const int bytes = SpeElementBytes(StringAttr(op, "spe.dtype", "float"));
    const int vector_only = IntAttr(op, "spe.permute_vector_only", 0);
    PADDLE_ENFORCE_EQ(vector_only == 0 || vector_only == 1, true,
                      ::common::errors::InvalidArgument("permute vector-only attribute must be zero or one"));
    if (vector_only) {
        PADDLE_ENFORCE_EQ(bytes, 1,
                          ::common::errors::InvalidArgument("permute vector-only algorithm requires one-byte elements"));
        // The direct algorithm preserves arbitrary matrix row pitches. Clear
        // only matrix extensions; compiled RVV/scalar availability still owns
        // dispatch, while staged and unmarked calls keep their original target.
        SpineArchInfoDef vector_arch{};
        vector_arch.value = arch.arch;
        vector_arch.fields.core_ext_info.fields.ime = 0;
        arch.arch = vector_arch.value;
    }
    return SelectSpePermuteNs(arch, bytes);
}
SpeKernelNs SelectBinary(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    // The vector-scalar instantiation (template tail parameter true) is a
    // SEPARATE registered artifact: the selector must key on the lowering's
    // `spe.vector_scalar` broadcast flag or the emitted call would name an
    // instantiation that was never retained.
    return SelectSpeBinaryNs(arch, dtype, dtype, dtype,
                             SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")),
                             IntAttr(op, "spe.vector_scalar", 0) != 0);
}
SpeKernelNs SelectUnary(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeUnaryNs(arch, dtype, dtype, SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectPack(SpeKernelTarget arch, const ir::Call * op) {
    const int bytes = SpeElementBytes(StringAttr(op, "spe.dtype", "float"));
    const auto * strides = op->read_args.size() > 2 ? op->read_args[2].As<ir::Call>() : nullptr;
    const bool known_strides = strides != nullptr && strides->name == "spe_array" && strides->read_args.size() == 2;
    // Derive the view contract from the lowering-owned byte strides. The
    // artifact selector knows which public instances support a strided or
    // unknown inner pitch and keeps legacy instances contiguous-only.
    const auto * inner = known_strides ? strides->read_args[1].As<ir::IntImm>() : nullptr;
    const auto * unsigned_inner = known_strides ? strides->read_args[1].As<ir::UIntImm>() : nullptr;
    const bool contiguous = (inner != nullptr && inner->value == bytes) ||
                            (unsigned_inner != nullptr && unsigned_inner->value == static_cast<uint64_t>(bytes));
    return SelectSpePackNs(arch, bytes, IntAttr(op, "spe.mb", 1),
                           IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.perm_inner", 0) != 0,
                           IntAttr(op, "spe.perm_outer", 0) != 0, contiguous);
}
SpeKernelNs SelectIm2colPack2d(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2colPack2dNs(arch, SpeElementBytes(StringAttr(op, "spe.dtype", "int8_t")),
                                   IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 16), IntAttr(op, "spe.kh", 1),
                                   IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1),
                                   IntAttr(op, "spe.dh", 1), IntAttr(op, "spe.dw", 1));
}
SpeKernelNs SelectDirectPack(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")), IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.kb", 8));
}
SpeKernelNs SelectDirect(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeDirectConv2dNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
// v2 row-table window kernels: the full effective geometry (dh/dw) rides the
// selector so a dilated call never resolves to a dense-tap artifact.
SpeKernelNs SelectDwV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwNcV2Ns(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                   IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1),
                                   IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1), IntAttr(op, "spe.dh", 1),
                                   IntAttr(op, "spe.dw", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectDwCommon(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwNcCommonNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                       IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectPoolAvgV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpePool2dAvgNcV2Ns(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                    IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1),
                                    IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1), IntAttr(op, "spe.dh", 1),
                                    IntAttr(op, "spe.dw", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectPoolMaxV2(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpePool2dMaxNcV2Ns(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                    IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1),
                                    IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1), IntAttr(op, "spe.dh", 1),
                                    IntAttr(op, "spe.dw", 1), IntAttr(op, "spe.epilogue_type", 0));
}
SpeKernelNs SelectGather(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeGatherNs(arch, IntAttr(op, "spe.element_bytes", 0),
                            SpeKernelDTypeId(StringAttr(op, "spe.index_dtype", "")));
}
SpeKernelNs SelectResize2dLinear(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                       IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.coordinate_mode", 0));
}
SpeKernelNs SelectResize2dNearest(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                        IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.coordinate_mode", 0),
                                        IntAttr(op, "spe.nearest_mode", 0));
}
SpeKernelNs SelectReduceAvgCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgCnNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumCnNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceMaxCn(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxCnNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceAvgNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgNcNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumNcNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumNcExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceSumCnExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceSumCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceAvgNcExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceAvgCnExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceAvgCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP);
}
SpeKernelNs SelectReduceMaxNc(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxNcNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceMaxNcExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceMaxCnExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMaxCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceMinNcExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMinNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectReduceMinCnExt(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeReduceMinCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
}
SpeKernelNs SelectSoftmaxNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectSoftmaxCn(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxCnNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectSoftmaxExt(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeSoftmaxExtNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectLogSoftmaxNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogSoftmaxNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectLogSoftmaxCn(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLogSoftmaxCnNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectMv(SpeKernelTarget arch, const ir::Call * op) {
    // NB/KB and perm_inner describe the supplied storage: 1/1 row-major,
    // FP16 32/8 in either inner order, or FP32 16/8 with inner N.
    // Selection must preserve that layout, including the scalar fallback.
    return SelectSpeMvNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                         IntAttr(op, "spe.epilogue_type", 0), IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                         IntAttr(op, "spe.perm_inner", 0));
}
SpeKernelNs SelectMmt4d(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeMmt4dNs(arch, dtype, dtype, dtype, IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1),
                            IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
}
SpeKernelNs SelectMmt4dTransb(SpeKernelTarget arch, const ir::Call * op) {
    const int dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float"));
    return SelectSpeMmt4dTransbNs(arch, dtype, dtype, dtype, IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1),
                                  IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
}
SpeKernelNs SelectIm2col(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")), IntAttr(op, "spe.kh", 1),
                                 IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1));
}
SpeKernelNs SelectIm2colCommon(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeIm2col2dNcCommonNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectCol2im(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCol2im2dNcNs(arch, SpeKernelDTypeId(dtype),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1), IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1));
}
SpeKernelNs SelectCol2imCommon(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCol2im2dNcCommonNs(arch, SpeKernelDTypeId(dtype),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectTransposeFinalizeQuantize(SpeKernelTarget arch, const ir::Call *) {
    return SelectSpeConv2dTransposeFinalizeQuantizeNs(arch);
}
SpeKernelNs SelectTransposePackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dTransposeMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
        IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1), IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectTransposeFinalize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dTransposeFinalizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
// Init-phase weight pack transforms (spine_init prologue). They live in the
// spekernel_ext namespace and always select a host-safe (scalar) artifact.
SpeKernelNs SelectMmt4dPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                             IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                                             IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectExpandMmt4dPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    // The expanded variant reads the ORIGINAL [oc,ic,kh,kw] initializer and
    // zero-fills the added reduction lanes while packing; ic_expand/kw_expand
    // are runtime arguments and do not select the instantiation.
    return SelectSpeConv2dExpandMmt4dPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                                  IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1),
                                                  IntAttr(op, "spe.perm_inner", 0) != 0);
}
SpeKernelNs SelectDirectPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDirectPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                                             IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1));
}
SpeKernelNs SelectDwPackWeight(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeConv2dDwPackWeightNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}

SpeKernelNs SelectQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")),
                              SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "int8_t")));
}
SpeKernelNs SelectBinaryQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    return SelectSpeBinaryQuantizeNs(arch, dtype, dtype, dtype,
                                    SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")),
                                    IntAttr(op, "spe.vector_scalar", 0) != 0);
}
SpeKernelNs SelectUnaryQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    return SelectSpeUnaryQuantizeNs(arch, dtype, dtype, SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectMmt4dQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t"));
    const auto out = SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", StringAttr(op, "spe.dtype", "int8_t")));
    return SelectSpeMmt4dQuantizeNs(arch, dtype, dtype, out, IntAttr(op, "spe.mb", 16),
                                   IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.kb", 16),
                                   IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
}
SpeKernelNs SelectDirectQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeDirectConv2dQuantizeNs(arch,
        SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", "int8_t")),
        IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 32), IntAttr(op, "spe.kb", 16),
        IntAttr(op, "spe.kh", 3), IntAttr(op, "spe.kw", 3),
        IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1),
        IntAttr(op, "spe.epilogue_type", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
}
SpeKernelNs SelectColScale(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColScaleNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")),
                              SpeKernelDTypeId(StringAttr(op, "spe.out_dtype")));
}
SpeKernelNs SelectColsumColscaleHp(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColsumColscaleHpNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")),
                                      SpeKernelDTypeId(StringAttr(op, "spe.out_dtype")));
}
SpeKernelNs SelectColsum(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeColsumNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")));
}
SpeKernelNs SelectLayernormQuantizeNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLayernormQuantizeNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")));
}
SpeKernelNs SelectLayernormNc(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeLayernormNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "float")));
}
SpeKernelNs SelectReduceAvgQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpeReduceAvgQuantizeNcNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype")),
        SpeKernelDTypeId(StringAttr(op, "spe.out_dtype")), IntAttr(op, "spe.epilogue_type"));
}
SpeKernelNs SelectPoolAvgQuantize(SpeKernelTarget arch, const ir::Call * op) {
    return SelectSpePool2dAvgQuantizeNcV2Ns(arch, SpeKernelDTypeId(StringAttr(op, "spe.dtype", "int8_t")),
        IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kh", 1), IntAttr(op, "spe.kw", 1),
        IntAttr(op, "spe.sh", 1), IntAttr(op, "spe.sw", 1), IntAttr(op, "spe.dh", 1),
        IntAttr(op, "spe.dw", 1), IntAttr(op, "spe.epilogue_type", 0));
}

SpeKernelNs SelectCast2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeCast2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectUnary2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeUnary2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectUnary2DQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeUnary2DQuantizeNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelUnaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBinary2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeBinary2DNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.lhs_dtype", dtype)),
        SpeKernelDTypeId(StringAttr(op, "spe.rhs_dtype", dtype)), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectBinary2DQuantize(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeBinary2DQuantizeNs(arch, SpeKernelDTypeId(StringAttr(op, "spe.lhs_dtype", dtype)),
        SpeKernelDTypeId(StringAttr(op, "spe.rhs_dtype", dtype)), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)),
        SpeKernelBinaryOpId(StringAttr(op, "spe.semantic", "")));
}
SpeKernelNs SelectQuantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeQuantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectDequantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeDequantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}
SpeKernelNs SelectRequantize2D(SpeKernelTarget arch, const ir::Call * op) {
    const auto dtype = StringAttr(op, "spe.dtype", "float");
    return SelectSpeRequantize2DNs(arch, SpeKernelDTypeId(dtype), SpeKernelDTypeId(StringAttr(op, "spe.out_dtype", dtype)));
}

std::string Template(const ir::Call * op) {
    const std::string fn = StringAttr(op, "spe.func_name", op->name);
    const std::string dtype = StringAttr(op, "spe.dtype", "float");
    const std::string lhs_dtype = StringAttr(op, "spe.lhs_dtype", dtype);
    const std::string rhs_dtype = StringAttr(op, "spe.rhs_dtype", dtype);
    const std::string out_dtype = StringAttr(op, "spe.out_dtype", dtype);
    const int bytes = SpeElementBytes(dtype);
    std::ostringstream out;
    if (fn == "spe_cast_2d" || fn == "spe_quantize_2d" || fn == "spe_dequantize_2d" || fn == "spe_requantize_2d")
        out << dtype << ", " << out_dtype;
    else if (fn == "spe_unary_2d" || fn == "spe_unary_2d_quantize")
        out << dtype << ", " << out_dtype << ", " << SpeUnaryOpEnum(StringAttr(op, "spe.semantic", ""));
    else if (fn == "spe_binary_2d" || fn == "spe_binary_2d_quantize")
        out << lhs_dtype << ", " << rhs_dtype << ", " << out_dtype << ", " << SpeBinaryOpEnum(StringAttr(op, "spe.semantic", ""));
    else if (fn == "spe_gather") out << IntAttr(op, "spe.element_bytes", 0) << ", " << StringAttr(op, "spe.index_dtype", "");
    else if (fn == "spe_memcpy2d" || fn == "spe_permute") out << bytes;
    else if (fn == "spe_memcpy2d_quantize") out << dtype;
    else if (fn == "spe_fill_n") out << IntAttr(op, "spe.element_bytes", 4);
    else if (fn == "spe_cast") out << dtype << ", " << StringAttr(op, "spe.out_dtype", "float");
    else if (fn == "spe_unary") out << dtype << ", " << dtype << ", " << SpeUnaryOpEnum(StringAttr(op, "spe.semantic", ""));
    else if (fn == "spe_binary")
        out << dtype << ", " << dtype << ", " << dtype << ", " << SpeBinaryOpEnum(StringAttr(op, "spe.semantic", ""))
            << ", " << BoolToken(IntAttr(op, "spe.vector_scalar", 0));
    else if (fn == "spe_pack") out << bytes << ", " << bytes << ", " << IntAttr(op, "spe.mb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", " << BoolToken(IntAttr(op, "spe.perm_inner", 0)) << ", " << BoolToken(IntAttr(op, "spe.perm_outer", 0));
    else if (fn == "spe_conv2d_direct_pack") out << dtype << ", " << IntAttr(op, "spe.mb", 16) << ", " << IntAttr(op, "spe.kb", 8);
    else if (fn == "spe_pool2d_avg_quantize_nc" || fn == "spe_pool2d_avg_nc" || fn == "spe_pool2d_max_nc" || fn == "spe_conv2d_dw_nc") out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1) << ", " << IntAttr(op, "spe.dh", 1) << ", " << IntAttr(op, "spe.dw", 1) << ", " << EpilogueToken(op);
    else if (fn == "spe_conv2d_dw_nc_common") out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << EpilogueToken(op);
    else if (fn == "spe_layernorm_nc" || fn == "spe_layernorm_quantize_nc") out << dtype;
    else if (fn == "spe_reduce_avg_cn" || fn == "spe_reduce_avg_nc" || fn == "spe_reduce_sum_cn" ||
             fn == "spe_reduce_sum_nc")
        out << dtype << ", " << dtype << ", EPILOGUE_TYPE_MINMAXCLIP";
    else if (fn == "spe_reduce_max_cn" || fn == "spe_reduce_max_nc" || fn == "spe_reduce_min_cn" ||
             fn == "spe_reduce_min_nc")
        out << dtype << ", " << dtype << ", EPILOGUE_TYPE_NONE";
    else if (fn == "spe_softmax_nc" || fn == "spe_softmax_cn" || fn == "spe_log_softmax_nc" || fn == "spe_log_softmax_cn") out << dtype;
    else if (fn == "spe_mv") {
        out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", " << EpilogueToken(op);
        out << ", " << BoolToken(IntAttr(op, "spe.perm_inner", 0));
    }
    else if (fn == "spe_mmt4d_quantize" || fn == "spe_mmt4d" || fn == "spe_mmt4d_transb") out << lhs_dtype << ", " << rhs_dtype << ", " << out_dtype << ", " << Block(IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1)) << ", false, " << EpilogueToken(op, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    else if (fn == "spe_direct_conv2d_quantize_channel" || fn == "spe_direct_conv2d") out << lhs_dtype << ", " << rhs_dtype << ", " << out_dtype << ", " << Block(IntAttr(op, "spe.mb", 16), IntAttr(op, "spe.nb", 1), IntAttr(op, "spe.kb", 1)) << ", 1, " << IntAttr(op, "spe.kh", 3) << ", " << IntAttr(op, "spe.kw", 3) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1) << ", 1, 1, " << EpilogueToken(op, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    else if (fn == "spe_im2col_pack_2d") out << bytes << ", " << bytes << ", " << IntAttr(op, "spe.mb", 16) << ", " << IntAttr(op, "spe.nb", 16) << ", " << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1) << ", " << IntAttr(op, "spe.dh", 1) << ", " << IntAttr(op, "spe.dw", 1);
    else if (fn == "spe_im2col_2d_nc") out << dtype << ", " << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1);
    else if (fn == "spe_col2im_2d_nc") out << dtype << ", " << out_dtype << ", " << IntAttr(op, "spe.kh", 1) << ", " << IntAttr(op, "spe.kw", 1) << ", " << IntAttr(op, "spe.sh", 1) << ", " << IntAttr(op, "spe.sw", 1);
    else if (fn == "spe_col2im_2d_nc_common") out << dtype << ", " << out_dtype;
    else if (fn == "spe_im2col_2d_nc_common" || fn == "spe_conv2d_transpose_finalize") out << dtype;
    else if (fn == "spe_resize2d_linear_nc") out << dtype << ", " << IntAttr(op, "spe.nb", 32) << ", " << CoordModeToken(op);
    else if (fn == "spe_resize2d_nearest_nc")
        out << dtype << ", " << IntAttr(op, "spe.nb", 32) << ", " << CoordModeToken(op) << ", " << NearestModeToken(op);
    else if (fn == "spe_conv2d_mmt4d_pack_weight" || fn == "spe_conv2d_transpose_mmt4d_pack_weight") out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", " << BoolToken(IntAttr(op, "spe.perm_inner", 0));
    else if (fn == "spe_conv2d_expand_mmt4d_pack_weight") out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1) << ", " << BoolToken(IntAttr(op, "spe.perm_inner", 0));
    else if (fn == "spe_conv2d_direct_pack_weight") out << dtype << ", " << IntAttr(op, "spe.nb", 1) << ", " << IntAttr(op, "spe.kb", 1);
    else if (fn == "spe_conv2d_dw_pack_weight") out << dtype;
    else if (fn == "spe_col_scale" || fn == "spe_colsum_colscale_hp") out << dtype << ", " << out_dtype;
    else if (fn == "spe_colsum") out << dtype << ", " << StringAttr(op, "spe.out_dtype", "int32_t");
    else if (fn == "spe_reduce_avg_quantize_nc") out << dtype << ", " << out_dtype << ", " << EpilogueToken(op);
    else if (fn == "spe_quantize") out << dtype << ", " << out_dtype;
    else if (fn == "spe_quantize_with_scale_type") out << dtype << ", float, " << out_dtype;
    else if (fn == "spe_dequantize") out << dtype << ", " << out_dtype;
    else if (fn == "spe_binary_quantize")
        out << lhs_dtype << ", " << rhs_dtype << ", " << out_dtype << ", "
            << SpeBinaryOpEnum(StringAttr(op, "spe.semantic", "")) << ", " << BoolToken(IntAttr(op, "spe.vector_scalar", 0));
    else if (fn == "spe_unary_quantize")
        out << dtype << ", " << out_dtype << ", " << SpeUnaryOpEnum(StringAttr(op, "spe.semantic", ""));
    return out.str();
}

const KernelAbi kEntries[] = {
    { "spekernel_ext", "spe_conv2d_transpose_finalize_quantize", SelectTransposeFinalizeQuantize, nullptr, 9, 9 },
    { "spekernel_ext", "spe_col2im_2d_nc", SelectCol2im, Template, 14, 14 },
    { "spekernel_ext", "spe_col2im_2d_nc_common", SelectCol2imCommon, Template, 20, 20 },
    { "spekernel_ext", "spe_conv2d_transpose_mmt4d_pack_weight", SelectTransposePackWeight, Template, 7, 7, true },
    { "spekernel_ext", "spe_conv2d_transpose_finalize", SelectTransposeFinalize, Template, 9, 9 },
    // Explicit byte offsets/pitches, independent dtypes and two-axis shapes.
    { "spekernel_ext", "spe_cast_2d", SelectCast2D, Template, 8, 8 },
    { "spekernel_ext", "spe_unary_2d", SelectUnary2D, Template, 9, 9 },
    { "spekernel_ext", "spe_binary_2d", SelectBinary2D, Template, 13, 13 },
    { "spekernel_ext", "spe_unary_2d_quantize", SelectUnary2DQuantize, Template, 13, 13 },
    { "spekernel_ext", "spe_binary_2d_quantize", SelectBinary2DQuantize, Template, 19, 19 },
    { "spekernel_ext", "spe_quantize_2d", SelectQuantize2D, Template, 10, 10 },
    { "spekernel_ext", "spe_dequantize_2d", SelectDequantize2D, Template, 10, 10 },
    { "spekernel_ext", "spe_requantize_2d", SelectRequantize2D, Template, 12, 12 },
    { "spekernel_ext", "spe_layernorm_quantize_nc", SelectLayernormQuantizeNc, Template, 20, 20 },
    { "spekernel_ext", "spe_layernorm_nc", SelectLayernormNc, Template, 16, 16 },

    // spine-kernel core namespace (spekernel).
    { "spekernel", "spe_memcpy", SelectMemcpy, Template, 3, 3 },
    { "spekernel", "spe_memcpy2d", SelectMemcpy2d, Template, 8, 8 },
    // Fused int8->int8 requantization. Element-unit offsets/strides (see
    // doc/tile_compiler/spe_kernel.md); n counts the uniform rows the lowering
    // folds on top of the contiguous segment, and the row stride carries them.
    { "spekernel", "spe_memcpy2d_quantize", SelectMemcpy2dQuantize, Template, 12, 12 },
    // Constant buffer fill (the init-time pad fill vector): dst, numel, value.
    { "spekernel", "spe_fill_n", SelectFillN, Template, 3, 3 },
    { "spekernel", "spe_cast", SelectCast, Template, 7, 7 },
    { "spekernel", "spe_permute", SelectPermute, Template, 8, 8 },
    { "spekernel", "spe_pack", SelectPack, Template, 9, 9 },
    // Fused im2col + lhs pack (in, in_offset, in_stride, out, out_offset,
    // out_stride, input_shape, output_shape, pad_left, pad_right, pad_top,
    // pad_bottom, output_start, output_count, pad_raw).
    { "spekernel", "spe_im2col_pack_2d", SelectIm2colPack2d, Template, 15, 15 },
    { "spekernel", "spe_binary", SelectBinary, Template, 12, 12 },
    { "spekernel", "spe_unary", SelectUnary, Template, 8, 8 },
    { "spekernel", "spe_reduce_avg_cn", SelectReduceAvgCn, Template, 10, 10 },
    { "spekernel", "spe_reduce_sum_cn", SelectReduceSumCn, Template, 10, 10 },
    { "spekernel", "spe_reduce_max_cn", SelectReduceMaxCn, Template, 10, 10 },
    { "spekernel", "spe_reduce_avg_nc", SelectReduceAvgNc, Template, 10, 10 },
    { "spekernel", "spe_reduce_sum_nc", SelectReduceSumNc, Template, 10, 10 },
    { "spekernel", "spe_reduce_max_nc", SelectReduceMaxNc, Template, 10, 10 },
    { "spekernel_ext", "spe_log_softmax_nc", SelectLogSoftmaxNc, Template, 9, 9 },
    { "spekernel_ext", "spe_log_softmax_cn", SelectLogSoftmaxCn, Template, 9, 9 },
    { "spekernel", "spe_softmax_nc", SelectSoftmaxNc, Template, 9, 9 },
    { "spekernel", "spe_softmax_cn", SelectSoftmaxCn, Template, 9, 9 },
    { "spekernel_ext", "spe_softmax_nc", SelectSoftmaxExt, Template, 9, 9 },
    { "spekernel_ext", "spe_softmax_cn", SelectSoftmaxExt, Template, 9, 9 },
    { "spekernel", "spe_mmt4d", SelectMmt4d, Template, 15, 15 },
    { "spekernel", "spe_mmt4d_transb", SelectMmt4dTransb, Template, 15, 15 },
    { "spekernel", "spe_direct_conv2d", SelectDirect, Template, 17, 17 },
    { "spekernel", "spe_mmt4d_quantize", SelectMmt4dQuantize, Template, 15, 15 },
    { "spekernel", "spe_direct_conv2d_quantize_channel", SelectDirectQuantize, Template, 17, 17 },
    // Extension kernels (spe_kernel_ext; scalar/rvv artifacts only).
    { "spekernel", "spe_quantize", SelectQuantize, Template, 14, 14 },
    { "spekernel", "spe_quantize_with_scale_type", SelectQuantize, Template, 14, 14 },
    { "spekernel", "spe_dequantize", SelectQuantize, Template, 14, 14 },
    { "spekernel", "spe_binary_quantize", SelectBinaryQuantize, Template, 18, 18 },
    { "spekernel", "spe_unary_quantize", SelectUnaryQuantize, Template, 12, 12 },
    { "spekernel_ext", "spe_colsum_colscale_hp", SelectColsumColscaleHp, Template, 14, 14, true },
    { "spekernel_ext", "spe_col_scale", SelectColScale, Template, 6, 6 },
    { "spekernel_ext", "spe_colsum", SelectColsum, Template, 7, 7, true },
    { "spekernel_ext", "spe_reduce_avg_quantize_nc", SelectReduceAvgQuantize, Template, 14, 14 },
    { "spekernel_ext", "spe_pool2d_avg_quantize_nc", SelectPoolAvgQuantize, Template, 16, 16 },
    { "spekernel_ext", "spe_conv2d_direct_pack", SelectDirectPack, Template, 10, 10 },
    { "spekernel_ext", "spe_im2col_2d_nc", SelectIm2col, Template, 11, 11 },
    { "spekernel_ext", "spe_im2col_2d_nc_common", SelectIm2colCommon, Template, 17, 17 },
    // v2 row-table window kernels (design: pool2d-dwconv row-table ABI).
    // Runtime arity counts every C-level argument including input_rows and
    // input_row_count (dw 14 — the trailing per-channel pad vector, nullptr
    // while the pad slot carries the shared zero vector; avg 12 with
    // count_include_pad, max 11).
    { "spekernel_ext", "spe_conv2d_dw_nc", SelectDwV2, Template, 14, 14 },
    { "spekernel_ext", "spe_conv2d_dw_nc_common", SelectDwCommon, Template, 20, 20 },
    { "spekernel_ext", "spe_pool2d_avg_nc", SelectPoolAvgV2, Template, 12, 12 },
    { "spekernel_ext", "spe_pool2d_max_nc", SelectPoolMaxV2, Template, 11, 11 },
    { "spekernel_ext", "spe_mv", SelectMv, Template, 7, 7 },
    // Extension reductions follow the same `_nc` (trailing [N,C] -> [N,1]) and
    // `_cn` (non-trailing [C,N] -> [1,N]) ABI as core spekernel, with full
    // scalar + RVV coverage across sum/avg/max/min.
    { "spekernel_ext", "spe_reduce_sum_nc", SelectReduceSumNcExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_sum_cn", SelectReduceSumCnExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_avg_nc", SelectReduceAvgNcExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_avg_cn", SelectReduceAvgCnExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_max_nc", SelectReduceMaxNcExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_max_cn", SelectReduceMaxCnExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_min_nc", SelectReduceMinNcExt, Template, 10, 10 },
    { "spekernel_ext", "spe_reduce_min_cn", SelectReduceMinCnExt, Template, 10, 10 },
    // Precise sigmoid/swish (Sigmoid/Swish x f32/f16; see doc/tile_compiler/
    // spe_kernel.md). Same 8-arg OP_DECL_UNARY shape as the spekernel row —
    // the selector is what routes those four instantiations to the ext
    // namespace; every other unary stays on the spekernel row above.
    { "spekernel_ext", "spe_unary", SelectUnary, Template, 8, 8 },
    // Resize2d: 11 runtime args (each std::array counts as one read arg —
    // in, out, cin, i_full, o_full, i_view, i_origin, o_start, o_size,
    // i_stride, o_stride); attrs spe.nb / spe.coordinate_mode /
    // spe.nearest_mode select the template instantiation.
    { "spekernel_ext", "spe_gather", SelectGather, Template, 9, 9 },
    { "spekernel_ext", "spe_resize2d_linear_nc", SelectResize2dLinear, Template, 11, 11 },
    { "spekernel_ext", "spe_resize2d_nearest_nc", SelectResize2dNearest, Template, 11, 11 },
    // Init-phase weight pack transforms (spine_init prologue only).
    { "spekernel_ext", "spe_conv2d_mmt4d_pack_weight", SelectMmt4dPackWeight, Template, 10, 10, true },
    // Eleven runtime arguments: the unexpanded form plus ic_expand and
    // kw_expand, which the kernel applies while packing.
    { "spekernel_ext", "spe_conv2d_expand_mmt4d_pack_weight", SelectExpandMmt4dPackWeight, Template, 11, 11, true },
    { "spekernel_ext", "spe_conv2d_direct_pack_weight", SelectDirectPackWeight, Template, 10, 10, true },
    { "spekernel_ext", "spe_conv2d_dw_pack_weight", SelectDwPackWeight, Template, 6, 6, true },
};

}  // namespace

int SpeIntAttr(const ir::Call * op, const char * key, int fallback) { return IntAttr(op, key, fallback); }
std::string SpeStringAttr(const ir::Call * op, const char * key, const std::string & fallback) { return StringAttr(op, key, fallback); }
float SpeFloatAttr(const ir::Call * op, const char * key, float fallback) {
    const auto it = op->attrs.find(key);
    if (it == op->attrs.end()) return fallback;
    PADDLE_ENFORCE_EQ(std::holds_alternative<float>(it->second), true,
                      ::common::errors::InvalidArgument("SPE attr %s must be float", key));
    return std::get<float>(it->second);
}
int SpeElementBytes(const std::string & dtype) {
    if (dtype == "int8_t" || dtype == "uint8_t") return 1;
    if (dtype == "int16_t" || dtype == "uint16_t") return 2;
    if (dtype == "int32_t" || dtype == "uint32_t") return 4;
    if (dtype == "int64_t" || dtype == "uint64_t") return 8;
    if (dtype == "_spe_fp16_") return 2;
    if (dtype == "float") return 4;
    if (dtype == "double") return 8;
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported SPE dtype %s", dtype));
}
int SpeRequiredIntAttr(const ir::Call * op, const char * key) {
    PADDLE_ENFORCE_NE(op->attrs.find(key), op->attrs.end(),
                      ::common::errors::InvalidArgument("SPE call is missing required attr %s", key));
    return IntAttr(op, key);
}
std::string SpeUnaryOpEnum(const std::string & semantic) {
    if (semantic == "pd_op.sin") return "spe_unary_op::Sin";
    if (semantic == "pd_op.cos") return "spe_unary_op::Cos";
    if (semantic == "pd_op.neg") return "spe_unary_op::Neg";
    if (semantic == "pd_op.softplus") return "spe_unary_op::Softplus";
    if (semantic == "pd_op.log") return "spe_unary_op::Log";
    if (semantic == "pd_op.erf") return "spe_unary_op::Erf";
    if (semantic == "pd_op.sqrt") return "spe_unary_op::Sqrt";
    if (semantic == "pd_op.tanh") return "spe_unary_op::Tanh";
    if (semantic == "pd_op.sigmoid") return "spe_unary_op::Sigmoid";
    if (semantic == "pd_op.relu") return "spe_unary_op::Relu";
    if (semantic == "pd_op.exp") return "spe_unary_op::Exp";
    if (semantic == "pd_op.clip") return "spe_unary_op::Clip";
    if (semantic == "pd_op.swish") return "spe_unary_op::Swish";
    if (semantic == "pd_op.hard_sigmoid") return "spe_unary_op::HardSigmoid";
    if (semantic == "pd_op.hard_swish") return "spe_unary_op::HardSwish";
    if (semantic == "pd_op.gelu") return "spe_unary_op::GeluErf";
    if (semantic == "pd_op.gelu_tanh") return "spe_unary_op::GeluTanh";
    return "spe_unary_op::UNARY_NONE";
}
std::string SpeBinaryOpEnum(const std::string & semantic) {
    if (semantic == "pd_op.prelu") return "spe_binary_op::PReLU";
    if (semantic == "pd_op.pow") return "spe_binary_op::POW";
    if (semantic == "pd_op.add") return "spe_binary_op::ADD";
    if (semantic == "pd_op.subtract") return "spe_binary_op::SUB";
    if (semantic == "pd_op.multiply") return "spe_binary_op::MUL";
    if (semantic == "pd_op.divide") return "spe_binary_op::DIV";
    return "spe_binary_op::BINARY_NONE";
}

const KernelAbi * GetKernelAbi(std::string_view name_space, std::string_view func_name) {
    PADDLE_ENFORCE_EQ(!name_space.empty(), true,
                      ::common::errors::InvalidArgument("SPE registry namespace must not be empty"));
    PADDLE_ENFORCE_EQ(!func_name.empty(), true,
                      ::common::errors::InvalidArgument("SPE registry function name must not be empty"));
    for (const auto & entry : kEntries) {
        if (entry.name_space == name_space && entry.func_name == func_name) return &entry;
    }
    return nullptr;
}

const KernelAbi * GetKernelAbi(std::string_view func_name) {
    for (const auto & entry : kEntries) {
        if (entry.func_name == func_name) return &entry;
    }
    return nullptr;
}

std::string MakeTemplate(const ir::Call * op) { return Template(op); }

}  // namespace cinn::backends
