// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/native_kernel.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
class OperatorItem;
}

namespace spacemit::operator_impl::detail {
namespace ext              = mlir::speir::spekernel_ext;
namespace sk               = mlir::speir::spekernel;
using Unary2DFunction      = decltype(&ext::scalar::spe_unary_2d<float, float, sk::spe_unary_op::Relu>);
using UnaryInt8_2DFunction = decltype(&ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, sk::spe_unary_op::Relu>);
using Binary2DFunction     = decltype(&ext::scalar::spe_binary_2d<float, float, float, sk::spe_binary_op::ADD>);
using BinaryInt8_2DFunction =
    decltype(&ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, sk::spe_binary_op::ADD>);
using Cast2DFunction       = decltype(&ext::scalar::spe_cast_2d<float, _spe_fp16_>);
using Quantize2DFunction   = decltype(&ext::scalar::spe_quantize_2d<float, int8_t>);
using Dequantize2DFunction = decltype(&ext::scalar::spe_dequantize_2d<int8_t, float>);

// Resolve only during dispatch initialization. Exact artifact selectors own
// architecture fallback; these bindings preserve each extension's typed ABI.
Unary2DFunction       SelectUnary2D(uint64_t arch, core::SpineDType dtype, sk::spe_unary_op op);
UnaryInt8_2DFunction  SelectUnaryInt8_2D(uint64_t arch, sk::spe_unary_op op);
Binary2DFunction      SelectBinary2D(uint64_t arch, core::SpineDType dtype, sk::spe_binary_op op);
BinaryInt8_2DFunction SelectBinaryInt8_2D(uint64_t arch, sk::spe_binary_op op);
Cast2DFunction        SelectCast2D(uint64_t arch, core::SpineDType input, core::SpineDType output);
core::SpineDType      QuantizeDivisionDtype(const OperatorItem & item);
Quantize2DFunction    SelectQuantize2D(uint64_t         arch,
                                       core::SpineDType input,
                                       core::SpineDType output,
                                       core::SpineDType division = core::SpineDType::kUndefined);
Dequantize2DFunction  SelectDequantize2D(uint64_t arch, core::SpineDType input, core::SpineDType output);
}  // namespace spacemit::operator_impl::detail
