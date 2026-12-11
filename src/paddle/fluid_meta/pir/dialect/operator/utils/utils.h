// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reduced from upstream paddle/fluid/pir/dialect/operator/utils/utils.h.
// Only the helpers the CINN lowering actually uses are kept:
//   TransToPhiDataType / TransToIrDataType / TransToIrAttribute / CanGroupOpRunCpuKernel.
// The upstream GetAttributeData / TransAttrToAny / *Map() helpers depended on
// phi::Attribute (VariantType) and phi::KernelKey, which were not ported.

#pragma once

#include <unordered_map>
#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/common/errors.h"
#include "paddle/common/layout.h"
#include "paddle/phi_meta/common/complex.h"
#include "paddle/phi_meta/common/place.h"
#include "paddle/phi_meta/common/scalar.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/value.h"

namespace paddle {
namespace dialect {

static inline phi::DataType TransToPhiDataType(pir::Type dtype) {
    if (dtype.isa<pir::UndefinedType>()) {
        return phi::DataType::UNDEFINED;
    } else if (dtype.isa<pir::BFloat16Type>()) {
        return phi::DataType::BFLOAT16;
    } else if (dtype.isa<pir::Float16Type>()) {
        return phi::DataType::FLOAT16;
    } else if (dtype.isa<pir::Float32Type>()) {
        return phi::DataType::FLOAT32;
    } else if (dtype.isa<pir::Float64Type>()) {
        return phi::DataType::FLOAT64;
    } else if (dtype.isa<pir::UInt8Type>()) {
        return phi::DataType::UINT8;
    } else if (dtype.isa<pir::Int8Type>()) {
        return phi::DataType::INT8;
    } else if (dtype.isa<pir::Int16Type>()) {
        return phi::DataType::INT16;
    } else if (dtype.isa<pir::UInt16Type>()) {
        return phi::DataType::UINT16;
    } else if (dtype.isa<pir::Int32Type>()) {
        return phi::DataType::INT32;
    } else if (dtype.isa<pir::UInt32Type>()) {
        return phi::DataType::UINT32;
    } else if (dtype.isa<pir::Int64Type>()) {
        return phi::DataType::INT64;
    } else if (dtype.isa<pir::UInt64Type>()) {
        return phi::DataType::UINT64;
    } else if (dtype.isa<pir::IndexType>()) {
        return phi::DataType::INT32;
    } else if (dtype.isa<pir::BoolType>()) {
        return phi::DataType::BOOL;
    } else if (dtype.isa<pir::Complex64Type>()) {
        return phi::DataType::COMPLEX64;
    } else if (dtype.isa<pir::Complex128Type>()) {
        return phi::DataType::COMPLEX128;
    } else if (dtype.isa<pir::Float8E4M3FNType>()) {
        return phi::DataType::FLOAT8_E4M3FN;
    } else if (dtype.isa<pir::Float8E5M2Type>()) {
        return phi::DataType::FLOAT8_E5M2;
    } else {
        PADDLE_THROW(
            common::errors::Unimplemented("Unsupported ir data type when casting it into "
                                          "phi data type."));
    }
}

static inline pir::Type TransToIrDataType(phi::DataType dtype, pir::IrContext * ctx = nullptr) {
    if (ctx == nullptr) {
        ctx = pir::IrContext::Instance();
    }
    switch (dtype) {
        case phi::DataType::UNDEFINED:
            return pir::UndefinedType::get(ctx);
        case phi::DataType::BFLOAT16:
            return pir::BFloat16Type::get(ctx);
        case phi::DataType::FLOAT16:
            return pir::Float16Type::get(ctx);
        case phi::DataType::FLOAT32:
            return pir::Float32Type::get(ctx);
        case phi::DataType::FLOAT64:
            return pir::Float64Type::get(ctx);
        case phi::DataType::UINT8:
            return pir::UInt8Type::get(ctx);
        case phi::DataType::INT8:
            return pir::Int8Type::get(ctx);
        case phi::DataType::INT16:
            return pir::Int16Type::get(ctx);
        case phi::DataType::UINT16:
            return pir::UInt16Type::get(ctx);
        case phi::DataType::INT32:
            return pir::Int32Type::get(ctx);
        case phi::DataType::UINT32:
            return pir::UInt32Type::get(ctx);
        case phi::DataType::INT64:
            return pir::Int64Type::get(ctx);
        case phi::DataType::UINT64:
            return pir::UInt64Type::get(ctx);
        case phi::DataType::BOOL:
            return pir::BoolType::get(ctx);
        case phi::DataType::COMPLEX64:
            return pir::Complex64Type::get(ctx);
        case phi::DataType::COMPLEX128:
            return pir::Complex128Type::get(ctx);
        case phi::DataType::FLOAT8_E4M3FN:
            return pir::Float8E4M3FNType::get(ctx);
        case phi::DataType::FLOAT8_E5M2:
            return pir::Float8E5M2Type::get(ctx);
        default:
            PADDLE_THROW(
                common::errors::Unimplemented("Unsupported phi data type `%s` when casting it into "
                                              "ir data type.",
                                              dtype));
    }
}

static inline pir::Attribute TransToIrAttribute(phi::Scalar scalar, pir::IrContext * ctx = nullptr) {
    if (ctx == nullptr) {
        ctx = pir::IrContext::Instance();
    }
    switch (scalar.dtype()) {
        case phi::DataType::FLOAT32:
            return pir::FloatAttribute::get(ctx, scalar.to<float>());
        case phi::DataType::FLOAT64:
            return pir::DoubleAttribute::get(ctx, scalar.to<double>());
        case phi::DataType::INT32:
            return pir::Int32Attribute::get(ctx, scalar.to<int32_t>());
        case phi::DataType::INT64:
            return pir::Int64Attribute::get(ctx, scalar.to<int64_t>());
        case phi::DataType::BOOL:
            return pir::BoolAttribute::get(ctx, scalar.to<bool>());
        case phi::DataType::COMPLEX64:
            return pir::Complex64Attribute::get(ctx, scalar.to<phi::dtype::complex<float>>());
        case phi::DataType::COMPLEX128:
            return pir::Complex128Attribute::get(ctx, scalar.to<phi::dtype::complex<double>>());
        default:
            PADDLE_THROW(
                common::errors::Unimplemented("Unsupported phi data type `%s` when casting it into "
                                              "ir attribute.",
                                              scalar.dtype()));
    }
}

bool CanGroupOpRunCpuKernel(const std::vector<pir::Value> & vec_inputs, const std::vector<pir::Value> & vec_output);

inline const std::unordered_map<std::string, phi::DataType> & StringToDataTypeMap() {
    static const std::unordered_map<std::string, phi::DataType> m{
        { "bool",       phi::DataType::BOOL       },
        { "uint8",      phi::DataType::UINT8      },
        { "int8",       phi::DataType::INT8       },
        { "int16",      phi::DataType::INT16      },
        { "int32",      phi::DataType::INT32      },
        { "int64",      phi::DataType::INT64      },
        { "float16",    phi::DataType::FLOAT16    },
        { "float32",    phi::DataType::FLOAT32    },
        { "float64",    phi::DataType::FLOAT64    },
        { "bfloat16",   phi::DataType::BFLOAT16   },
        { "complex64",  phi::DataType::COMPLEX64  },
        { "complex128", phi::DataType::COMPLEX128 }
    };
    return m;
}

inline const std::unordered_map<std::string, phi::Place> & StringToPlaceMap() {
    static const std::unordered_map<std::string, phi::Place> m{
        { "cpu", phi::CPUPlace{} }
    };
    return m;
}

inline const std::unordered_map<std::string, DataLayout> & StringToDataLayoutMap() {
    static const std::unordered_map<std::string, DataLayout> m{
        { "NCHW",      DataLayout::kNCHW      },
        { "NHWC",      DataLayout::kNHWC      },
        { "Undefined", DataLayout::kAnyLayout }
    };
    return m;
}

}  // namespace dialect
}  // namespace paddle
