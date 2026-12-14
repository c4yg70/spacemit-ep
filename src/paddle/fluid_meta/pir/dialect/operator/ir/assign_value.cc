// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/common/errors.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace paddle::dialect {
namespace {

using ::phi::DataType;
using ::phi::Scalar;

// Each consumer gets the same typed conversion and storage width.
template <typename F> decltype(auto) VisitLiteralDtype(DataType dtype, F convert) {
    switch (dtype) {
        case DataType::BOOL:
            return convert(bool{});
        case DataType::INT8:
            return convert(int8_t{});
        case DataType::UINT8:
            return convert(uint8_t{});
        case DataType::INT16:
            return convert(int16_t{});
        case DataType::UINT16:
            return convert(uint16_t{});
        case DataType::INT32:
            return convert(int32_t{});
        case DataType::UINT32:
            return convert(uint32_t{});
        case DataType::INT64:
            return convert(int64_t{});
        case DataType::UINT64:
            return convert(uint64_t{});
        case DataType::FLOAT16:
            return convert(::phi::float16{});
        case DataType::FLOAT32:
            return convert(float{});
        case DataType::FLOAT64:
            return convert(double{});
        default:
            PADDLE_THROW(::common::errors::InvalidArgument("pd_op.assign_value has an unsupported dtype"));
    }
}

struct Literal {
    DataType              dtype;
    ::common::DDim        shape;
    int64_t               count;
    ::pir::ArrayAttribute values;
};

::pir::Attribute FindAttribute(const ::pir::AttributeMap & attrs, const char * name) {
    const auto it = attrs.find(name);
    return it == attrs.end() ? ::pir::Attribute{} : it->second;
}

Literal ReadLiteral(const ::pir::AttributeMap & attrs) {
    const auto dtype  = FindAttribute(attrs, "dtype").dyn_cast<DataTypeAttribute>();
    const auto values = FindAttribute(attrs, "values").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(dtype) && static_cast<bool>(values), true,
                      ::common::errors::InvalidArgument("pd_op.assign_value requires dtype and Scalar[] values"));
    const auto element_bytes = VisitLiteralDtype(dtype.data(), [](auto type) { return sizeof(type); });
    const auto shape         = [&] {
        try {
            return GetPdIntegerArray(FindAttribute(attrs, "shape"));
        } catch (const std::invalid_argument &) {
            PADDLE_THROW(::common::errors::InvalidArgument("pd_op.assign_value requires an integer shape attribute"));
        }
    }();
    PADDLE_ENFORCE_LE(shape.size(), static_cast<std::size_t>(::common::DDim::kMaxRank),
                      ::common::errors::InvalidArgument("pd_op.assign_value shape exceeds the supported rank"));
    PADDLE_ENFORCE_EQ(std::all_of(shape.begin(), shape.end(), [](int64_t dim) { return dim >= 0; }), true,
                      ::common::errors::InvalidArgument("pd_op.assign_value requires static, nonnegative dimensions"));
    int64_t count = 0;
    if (std::find(shape.begin(), shape.end(), 0) == shape.end()) {
        count = 1;
        for (const int64_t dim : shape) {
            PADDLE_ENFORCE_LE(count, std::numeric_limits<int64_t>::max() / dim,
                              ::common::errors::InvalidArgument("pd_op.assign_value element count overflows int64"));
            count *= dim;
        }
    }
    PADDLE_ENFORCE_LE(static_cast<uint64_t>(count), std::numeric_limits<std::size_t>::max() / element_bytes,
                      ::common::errors::InvalidArgument("pd_op.assign_value byte count overflows size_t"));
    PADDLE_ENFORCE_LE(count, std::numeric_limits<int64_t>::max() / static_cast<int64_t>(element_bytes),
                      ::common::errors::InvalidArgument("pd_op.assign_value byte count overflows int64"));
    PADDLE_ENFORCE_EQ(
        values.size() == 1 || values.size() == static_cast<std::size_t>(count), true,
        ::common::errors::InvalidArgument("pd_op.assign_value needs one value or one per tensor element"));
    return { dtype.data(), ::common::make_ddim(shape), count, values };
}

Literal ReadLiteral(const ::pir::Operation & op) {
    PADDLE_ENFORCE_EQ(op.name() == "pd_op.assign_value" && op.num_operands() == 0 && op.num_results() == 1, true,
                      ::common::errors::InvalidArgument("pd_op.assign_value has no operands and one result"));
    const auto literal = ReadLiteral(op.attributes());
    const auto type    = op.result_type<::pir::DenseTensorType>(0);
    PADDLE_ENFORCE_EQ(type && type.dims() == literal.shape && type.dtype() == TransToIrDataType(literal.dtype), true,
                      ::common::errors::InvalidArgument("pd_op.assign_value result must match its shape and dtype"));
    return literal;
}

Scalar ReadNumericScalar(::pir::Attribute attr) {
    PADDLE_ENFORCE_EQ(
        attr.isa<::pir::Int64Attribute>() || attr.isa<::pir::Int32Attribute>() || attr.isa<::pir::IndexAttribute>() ||
            attr.isa<::pir::BoolAttribute>() || attr.isa<::pir::FloatAttribute>() || attr.isa<::pir::DoubleAttribute>(),
        true, ::common::errors::InvalidArgument("pd_op.assign_value requires real numeric or bool values"));
    return attr.dyn_cast<ScalarAttribute>().data();
}

template <typename T> T ConvertLiteral(::pir::Attribute attr) {
    if constexpr (std::is_same_v<T, uint64_t>) {
        if (auto str = attr.dyn_cast<::pir::StrAttribute>()) {
            const std::string text = str.AsString();
            PADDLE_ENFORCE_EQ(
                text.rfind("u64:", 0) == 0 && text.size() > 4, true,
                ::common::errors::InvalidArgument("pd_op.assign_value uint64 literal has invalid encoding"));
            const std::string digits = text.substr(4);
            std::size_t       pos    = 0;
            unsigned long long parsed = 0;
            try {
                parsed = std::stoull(digits, &pos, 10);
            } catch (const std::exception &) {
                PADDLE_THROW(::common::errors::InvalidArgument("pd_op.assign_value uint64 literal is out of range"));
            }
            PADDLE_ENFORCE_EQ(pos == digits.size(), true,
                              ::common::errors::InvalidArgument("pd_op.assign_value uint64 literal has trailing text"));
            return static_cast<uint64_t>(parsed);
        }
    }
    const auto scalar = ReadNumericScalar(attr);
    if constexpr (std::is_integral_v<T>) {
        constexpr auto low = std::numeric_limits<T>::lowest();
        if (scalar.dtype() == DataType::FLOAT32 || scalar.dtype() == DataType::FLOAT64) {
            const double real  = scalar.to<double>();
            // Use the exclusive power-of-two bound. INT64_MAX as double
            // rounds up to 2^63, which is outside the integer range.
            const double upper = std::ldexp(1.0, std::numeric_limits<T>::digits);
            PADDLE_ENFORCE_EQ(
                std::isfinite(real) && std::trunc(real) == real && real >= static_cast<double>(low) && real < upper,
                true, ::common::errors::InvalidArgument("pd_op.assign_value value is outside its integer dtype"));
            return static_cast<T>(real);
        }
        const int64_t integer = scalar.to<int64_t>();
        if constexpr (std::is_unsigned_v<T>) {
            PADDLE_ENFORCE_EQ(
                integer >= 0 && static_cast<uint64_t>(integer) <= static_cast<uint64_t>(std::numeric_limits<T>::max()),
                true, ::common::errors::InvalidArgument("pd_op.assign_value value is outside its integer dtype"));
        } else {
            PADDLE_ENFORCE_EQ(
                integer >= static_cast<int64_t>(low) && integer <= static_cast<int64_t>(std::numeric_limits<T>::max()),
                true, ::common::errors::InvalidArgument("pd_op.assign_value value is outside its integer dtype"));
        }
        return static_cast<T>(integer);
    } else if constexpr (std::is_same_v<T, ::phi::float16>) {
        const float real = scalar.to<float>();
        // These values round to signed zero. Avoid an oversized shift in the
        // software conversion of FP32 values below the FP16 subnormal range.
        if (std::abs(real) <= 0x1p-25f) {
            return ::phi::dtype::raw_uint16_to_float16(std::signbit(real) ? 0x8000 : 0);
        }
        return ::phi::float16(real);
    } else {
        return scalar.to<T>();
    }
}

const ::pir::Operation * FindLiteralProducer(::pir::Value value) {
    const auto * op = value ? value.defining_op() : nullptr;
    if (op && op->isa<ModuleInitOp>()) {
        const auto * body = op->dyn_cast<ModuleInitOp>().body();
        if (body->empty()) {
            return nullptr;
        }
        const auto yield = body->back().dyn_cast<::pir::YieldOp>();
        if (!yield || yield->num_operands() != op->num_results()) {
            return nullptr;
        }
        for (uint32_t i = 0; i < op->num_results(); ++i) {
            if (op->result(i) == value) {
                const auto source = yield->operand_source(i);
                if (!source || source.type() != value.type()) {
                    return nullptr;
                }
                op = source.defining_op();
                if (!op || op->GetParent() != body) {
                    return nullptr;
                }
                break;
            }
        }
    }
    return op && op->name() == "pd_op.assign_value" ? op : nullptr;
}

template <typename T> std::vector<int64_t> ExpandIntegers(const Literal & literal) {
    if (literal.count == 0) {
        return {};
    }
    if (literal.values.size() == 1) {
        return std::vector<int64_t>(literal.count, ConvertLiteral<T>(literal.values.at(0)));
    }
    std::vector<int64_t> result;
    result.reserve(literal.values.size());
    for (std::size_t i = 0; i < literal.values.size(); ++i) {
        result.push_back(ConvertLiteral<T>(literal.values.at(i)));
    }
    return result;
}

}  // namespace

::pir::Attribute MakeAssignValueScalarAttribute(::pir::IrContext * ctx, const Scalar & value) {
    switch (value.dtype()) {
        case DataType::FLOAT16:
        case DataType::BFLOAT16:
            return ::pir::FloatAttribute::get(ctx, value.to<float>());
        case DataType::INT8:
        case DataType::UINT8:
        case DataType::INT16:
        case DataType::UINT16:
            return ::pir::Int32Attribute::get(ctx, value.to<int32_t>());
        case DataType::UINT32:
            return ::pir::Int64Attribute::get(ctx, value.to<int64_t>());
        case DataType::UINT64:
            {
                const auto integer = value.to<uint64_t>();
                if (integer <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    return ::pir::Int64Attribute::get(ctx, static_cast<int64_t>(integer));
                }
                return ::pir::StrAttribute::get(ctx, "u64:" + std::to_string(integer));
            }
        default:
            return ScalarAttribute::get(ctx, value);
    }
}

::pir::Type InferAssignValueType(const ::pir::AttributeMap & attrs) {
    const auto literal = ReadLiteral(attrs);
    auto *     ctx     = ::pir::IrContext::Instance();
    return ::pir::DenseTensorType::get(ctx, TransToIrDataType(literal.dtype, ctx), literal.shape);
}

void VerifyAssignValue(const ::pir::Operation & op) {
    (void) ReadLiteral(op);
}

AssignValueData ReadAssignValueData(const ::pir::Operation & op) {
    const auto literal = ReadLiteral(op);
    return VisitLiteralDtype(literal.dtype, [&](auto type) {
        using T                      = decltype(type);
        using Storage                = std::conditional_t<std::is_same_v<T, bool>, uint8_t, T>;
        const auto      stored_count = literal.count == 0 ? 0 : literal.values.size();
        AssignValueData result{ literal.count, sizeof(Storage), std::vector<uint8_t>(stored_count * sizeof(Storage)) };
        for (std::size_t i = 0; i < stored_count; ++i) {
            const auto value = static_cast<Storage>(ConvertLiteral<T>(literal.values.at(i)));
            std::memcpy(result.bytes.data() + i * sizeof(Storage), &value, sizeof(Storage));
        }
        return result;
    });
}

std::optional<std::vector<int64_t>> ReadAssignValueIntegers(::pir::Value value, bool allow_scalar) {
    const auto * op = FindLiteralProducer(value);
    if (!op) {
        return std::nullopt;
    }
    const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!type || (type.dims().size() != 1 && !(allow_scalar && type.dims().size() == 0)) ||
        (!type.dtype().isa<::pir::Int64Type>() && !type.dtype().isa<::pir::Int32Type>())) {
        return std::nullopt;
    }
    const auto literal = ReadLiteral(*op);
    return literal.dtype == DataType::INT64 ? ExpandIntegers<int64_t>(literal) : ExpandIntegers<int32_t>(literal);
}

std::optional<Scalar> ReadAssignValueSplat(::pir::Value value) {
    const auto * op = FindLiteralProducer(value);
    if (!op) {
        return std::nullopt;
    }
    const auto literal = ReadLiteral(*op);
    if (literal.values.size() != 1) {
        return std::nullopt;
    }
    return VisitLiteralDtype(literal.dtype,
                             [&](auto type) { return Scalar(ConvertLiteral<decltype(type)>(literal.values.at(0))); });
}

::pir::Value BuildAssignValue(::pir::Builder &             builder,
                              const Scalar &               value,
                              const std::vector<int64_t> & shape,
                              ::pir::Type                  dtype) {
    const auto phi_dtype = TransToPhiDataType(dtype);
    PADDLE_ENFORCE_EQ(TransToIrDataType(phi_dtype) == dtype, true,
                      ::common::errors::InvalidArgument("pd_op.assign_value requires a supported element type"));
    return builder.Build<AssignValueOp>(shape, phi_dtype, std::vector<Scalar>{ value }, ::phi::CPUPlace()).out();
}

}  // namespace paddle::dialect
