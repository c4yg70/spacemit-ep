// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl::detail {
namespace {
namespace artifacts = cinn::backends;
using U             = sk::spe_unary_op;
using B             = sk::spe_binary_op;
using Ns            = artifacts::SpeKernelNs;

int KernelDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return static_cast<int>(artifacts::SpeKernelDType::kFloat32);
        case core::DTypeKey(core::dtype::kFloat16):
            return static_cast<int>(artifacts::SpeKernelDType::kFloat16);
        case core::DTypeKey(core::dtype::kInt8):
            return static_cast<int>(artifacts::SpeKernelDType::kInt8);
        case core::DTypeKey(core::dtype::kUInt8):
            return static_cast<int>(artifacts::SpeKernelDType::kUInt8);
        case core::DTypeKey(core::dtype::kBool):
            return static_cast<int>(artifacts::SpeKernelDType::kBool);
        case core::DTypeKey(core::dtype::kInt16):
            return static_cast<int>(artifacts::SpeKernelDType::kInt16);
        case core::DTypeKey(core::dtype::kInt32):
            return static_cast<int>(artifacts::SpeKernelDType::kInt32);
        case core::DTypeKey(core::dtype::kInt64):
            return static_cast<int>(artifacts::SpeKernelDType::kInt64);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Default pointwise dtype");
    }
}

#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
#define SPINE_2D_KERNEL(kernel, ...) \
    (ns.arch == artifacts::SpeKernelArch::kRvv ? &ext::rvv::kernel<__VA_ARGS__> : &ext::scalar::kernel<__VA_ARGS__>)
#else
#define SPINE_2D_KERNEL(kernel, ...) &ext::scalar::kernel<__VA_ARGS__>
#endif

template <typename I, typename O> Quantize2DFunction QuantizeKernel(Ns ns, DLDataType division) {
    UNUSED_PARAMETER(ns);
    if (division == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(spe_quantize_2d, I, O, _spe_fp16_);
    }
    if (division == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_quantize_2d, I, O, float);
    }
    return SPINE_2D_KERNEL(spe_quantize_2d, I, O);
}

template <typename T> Unary2DFunction UnaryKernel(Ns ns, U op) {
    UNUSED_PARAMETER(ns);
    switch (op) {
        case U::Relu:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Relu);
        case U::LeakyRelu:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::LeakyRelu);
        case U::Tanh:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Tanh);
        case U::Sigmoid:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Sigmoid);
        case U::Clip:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Clip);
        case U::HardSigmoid:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::HardSigmoid);
        case U::Swish:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Swish);
        case U::HardSwish:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::HardSwish);
        case U::Elu:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Elu);
        case U::Selu:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Selu);
        case U::GeluTanh:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::GeluTanh);
        case U::GeluErf:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::GeluErf);
        case U::Exp:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Exp);
        case U::Sqrt:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Sqrt);
        case U::Reciprocal:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Reciprocal);
        case U::RSqrt:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::RSqrt);
        case U::Abs:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Abs);
        case U::Neg:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Neg);
        case U::Log:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Log);
        case U::Sin:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Sin);
        case U::Cos:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Cos);
        case U::Erf:
            return SPINE_2D_KERNEL(spe_unary_2d, T, T, U::Erf);
        case U::Celu:
            return &ext::scalar::spe_unary_2d<T, T, U::Celu>;
        case U::Softplus:
            return &ext::scalar::spe_unary_2d<T, T, U::Softplus>;
        case U::Softsign:
            return &ext::scalar::spe_unary_2d<T, T, U::Softsign>;
        case U::Tan:
            return &ext::scalar::spe_unary_2d<T, T, U::Tan>;
        case U::Sinh:
            return &ext::scalar::spe_unary_2d<T, T, U::Sinh>;
        case U::Cosh:
            return &ext::scalar::spe_unary_2d<T, T, U::Cosh>;
        case U::Floor:
            return &ext::scalar::spe_unary_2d<T, T, U::Floor>;
        case U::Ceil:
            return &ext::scalar::spe_unary_2d<T, T, U::Ceil>;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default unary 2D instance");
    }
}

template <typename T> Binary2DFunction BinaryKernel(Ns ns, B op) {
    UNUSED_PARAMETER(ns);
    if constexpr (std::is_same_v<T, int32_t>) {
        switch (op) {
            case B::ADD:
                return &ext::scalar::spe_binary_2d<T, T, T, B::ADD>;
            case B::SUB:
                return &ext::scalar::spe_binary_2d<T, T, T, B::SUB>;
            case B::MUL:
                return &ext::scalar::spe_binary_2d<T, T, T, B::MUL>;
            case B::DIV:
                return &ext::scalar::spe_binary_2d<T, T, T, B::DIV>;
            case B::POW:
                return &ext::scalar::spe_binary_2d<T, T, T, B::POW>;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unavailable Default INT32 binary 2D instance");
        }
    } else {
        switch (op) {
            case B::ADD:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::ADD);
            case B::SUB:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::SUB);
            case B::MUL:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::MUL);
            case B::DIV:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::DIV);
            case B::POW:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::POW);
            case B::PReLU:
                return SPINE_2D_KERNEL(spe_binary_2d, T, T, T, B::PReLU);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unavailable Default binary 2D instance");
        }
    }
}
}  // namespace

Unary2DFunction SelectUnary2D(uint64_t arch, DLDataType dtype, U op) {
    const auto ns = artifacts::SelectSpeUnary2DNs(arch, KernelDType(dtype), KernelDType(dtype), static_cast<int>(op));
    if (dtype == core::dtype::kFloat32) {
        return UnaryKernel<float>(ns, op);
    }
    if (dtype == core::dtype::kFloat16) {
        return UnaryKernel<_spe_fp16_>(ns, op);
    }
    SPINE_THROW_INVALID_ARGUMENT("Default unary requires FP32/FP16");
}

UnaryInt8_2DFunction SelectUnaryInt8_2D(uint64_t arch, U op) {
    const auto ns = artifacts::SelectSpeUnary2DQuantizeNs(arch, KernelDType(core::dtype::kInt8),
                                                          KernelDType(core::dtype::kInt8), static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    switch (op) {
        case U::Relu:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Relu);
        case U::LeakyRelu:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::LeakyRelu);
        case U::Tanh:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Tanh);
        case U::Sigmoid:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Sigmoid);
        case U::Clip:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Clip);
        case U::HardSigmoid:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::HardSigmoid);
        case U::Swish:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Swish);
        case U::HardSwish:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::HardSwish);
        case U::Elu:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::Elu);
        case U::GeluTanh:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::GeluTanh);
        case U::GeluErf:
            return SPINE_2D_KERNEL(spe_unary_2d_quantize, int8_t, int8_t, U::GeluErf);
        case U::Abs:
            return &ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, U::Abs>;
        case U::Erf:
            return &ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, U::Erf>;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default INT8 unary 2D instance");
    }
}

Binary2DFunction SelectBinary2D(uint64_t arch, DLDataType dtype, B op) {
    const int  type = KernelDType(dtype);
    const auto ns   = artifacts::SelectSpeBinary2DNs(arch, type, type, type, static_cast<int>(op));
    if (dtype == core::dtype::kFloat32) {
        return BinaryKernel<float>(ns, op);
    }
    if (dtype == core::dtype::kFloat16) {
        return BinaryKernel<_spe_fp16_>(ns, op);
    }
    if (dtype == core::dtype::kInt32) {
        return BinaryKernel<int32_t>(ns, op);
    }
    SPINE_THROW_INVALID_ARGUMENT("Default binary requires FP32/FP16/INT32");
}

BinaryInt8_2DFunction SelectBinaryInt8_2D(uint64_t arch, B op) {
    const int  type = KernelDType(core::dtype::kInt8);
    const auto ns   = artifacts::SelectSpeBinary2DQuantizeNs(arch, type, type, type, static_cast<int>(op));
    UNUSED_PARAMETER(ns);
    switch (op) {
        case B::ADD:
            return SPINE_2D_KERNEL(spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::ADD);
        case B::MUL:
            return SPINE_2D_KERNEL(spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::MUL);
        case B::PReLU:
            return SPINE_2D_KERNEL(spe_binary_2d_quantize, int8_t, int8_t, int8_t, B::PReLU);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unavailable Default INT8 binary 2D instance");
    }
}

Cast2DFunction SelectCast2D(uint64_t arch, DLDataType input, DLDataType output) {
    if (input == core::dtype::kBool) {
        input = core::dtype::kUInt8;
    }
    const auto ns = artifacts::SelectSpeCast2DNs(arch, KernelDType(input), KernelDType(output));
    UNUSED_PARAMETER(ns);
    if (input == core::dtype::kInt8 && output == core::dtype::kInt32) {
        return SPINE_2D_KERNEL(spe_cast_2d, int8_t, int32_t);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_cast_2d, uint8_t, float);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(spe_cast_2d, uint8_t, _spe_fp16_);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kInt32) {
        return SPINE_2D_KERNEL(spe_cast_2d, uint8_t, int32_t);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kInt64) {
        return SPINE_2D_KERNEL(spe_cast_2d, uint8_t, int64_t);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_cast_2d, int32_t, float);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(spe_cast_2d, int32_t, _spe_fp16_);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kUInt8) {
        return SPINE_2D_KERNEL(spe_cast_2d, int32_t, uint8_t);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kInt64) {
        return SPINE_2D_KERNEL(spe_cast_2d, int32_t, int64_t);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kBool) {
        return SPINE_2D_KERNEL(spe_cast_2d, int32_t, bool);
    }
    if (input == core::dtype::kInt64 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_cast_2d, int64_t, float);
    }
    if (input == core::dtype::kInt64 && output == core::dtype::kFloat16) {
        return &ext::scalar::spe_cast_2d<int64_t, _spe_fp16_>;
    }
    if (input == core::dtype::kInt64 && output == core::dtype::kUInt8) {
        return SPINE_2D_KERNEL(spe_cast_2d, int64_t, uint8_t);
    }
    if (input == core::dtype::kInt64 && output == core::dtype::kInt32) {
        return SPINE_2D_KERNEL(spe_cast_2d, int64_t, int32_t);
    }
    if (input == core::dtype::kInt64 && output == core::dtype::kBool) {
        return SPINE_2D_KERNEL(spe_cast_2d, int64_t, bool);
    }
    if (input == core::dtype::kFloat32 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(spe_cast_2d, float, _spe_fp16_);
    }
    if (input == core::dtype::kFloat32 && output == core::dtype::kInt32) {
        return SPINE_2D_KERNEL(spe_cast_2d, float, int32_t);
    }
    if (input == core::dtype::kFloat32 && output == core::dtype::kInt64) {
        return SPINE_2D_KERNEL(spe_cast_2d, float, int64_t);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_cast_2d, _spe_fp16_, float);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kInt32) {
        return SPINE_2D_KERNEL(spe_cast_2d, _spe_fp16_, int32_t);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kInt64) {
        return SPINE_2D_KERNEL(spe_cast_2d, _spe_fp16_, int64_t);
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default cast 2D instance");
}

DLDataType QuantizeDivisionDtype(const OperatorItem & item) {
    const auto dtype = item.GetStringAttribute("quantize_dtype", "");
    if (dtype.empty()) {
        return core::dtype::kUndefined;  // Existing F32 reciprocal arithmetic.
    }
    if (dtype == "float16") {
        return core::dtype::kFloat16;
    }
    SPINE_EXPECT(dtype == "float32", "unsupported Quantize division dtype: {}", dtype);
    return core::dtype::kFloat32;
}

Quantize2DFunction SelectQuantize2D(uint64_t arch, DLDataType input, DLDataType output, DLDataType division) {
    const auto ns =
        division == core::dtype::kUndefined ?
            artifacts::SelectSpeQuantize2DNs(arch, KernelDType(input), KernelDType(output)) :
            artifacts::SelectSpeQuantize2DNs(arch, KernelDType(input), KernelDType(output), KernelDType(division));
    UNUSED_PARAMETER(ns);
    if (input == core::dtype::kFloat32 && output == core::dtype::kInt8) {
        return QuantizeKernel<float, int8_t>(ns, division);
    }
    if (input == core::dtype::kFloat32 && output == core::dtype::kUInt8) {
        return QuantizeKernel<float, uint8_t>(ns, division);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kInt8) {
        return QuantizeKernel<_spe_fp16_, int8_t>(ns, division);
    }
    if (input == core::dtype::kFloat16 && output == core::dtype::kUInt8) {
        return QuantizeKernel<_spe_fp16_, uint8_t>(ns, division);
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default quantize 2D instance");
}

Dequantize2DFunction SelectDequantize2D(uint64_t arch, DLDataType input, DLDataType output) {
    const auto ns = artifacts::SelectSpeDequantize2DNs(arch, KernelDType(input), KernelDType(output));
    UNUSED_PARAMETER(ns);
    if (input == core::dtype::kInt8 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_dequantize_2d, int8_t, float);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_dequantize_2d, uint8_t, float);
    }
    if (input == core::dtype::kInt16 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_dequantize_2d, int16_t, float);
    }
    if (input == core::dtype::kInt32 && output == core::dtype::kFloat32) {
        return SPINE_2D_KERNEL(spe_dequantize_2d, int32_t, float);
    }
    if (input == core::dtype::kInt8 && output == core::dtype::kFloat16) {
        return SPINE_2D_KERNEL(spe_dequantize_2d, int8_t, _spe_fp16_);
    }
    if (input == core::dtype::kUInt8 && output == core::dtype::kFloat16) {
        return &ext::scalar::spe_dequantize_2d<uint8_t, _spe_fp16_>;
    }
    SPINE_THROW_INVALID_ARGUMENT("unavailable Default dequantize 2D instance");
}

#undef SPINE_2D_KERNEL
}  // namespace spacemit::operator_impl::detail
