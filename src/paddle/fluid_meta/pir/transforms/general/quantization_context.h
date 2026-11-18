// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/value.h"

namespace pir {

inline constexpr char kQuantizationContextAttr[]      = "quantization_context";
inline constexpr char kQuantizationInitializersAttr[] = "quantization_initializers";

// Owned, native-endian initializer bytes. This is a compile-time data source;
// all quantization dependencies remain explicit SSA operands in the program.
struct QuantizationContext {
    std::unordered_map<::pir::Value, std::vector<uint8_t>> data;
    std::unordered_set<::pir::Value>                       initializers;

    bool IsInitializer(::pir::Value value) const { return initializers.count(value) != 0; }

    const std::vector<uint8_t> * Find(::pir::Value value) const {
        auto it = data.find(value);
        return it == data.end() ? nullptr : &it->second;
    }

    std::vector<double> Read(::pir::Value value) const {
        const auto * bytes = Find(value);
        if (!bytes || !value) {
            return {};
        }
        const auto tensor = value.type().dyn_cast<::pir::DenseTensorType>();
        if (!tensor) {
            return {};
        }
        const auto dtype = tensor.dtype();
        size_t     width = dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Int32Type>() ? 4 :
                           dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int16Type>()  ? 2 :
                           dtype.isa<::pir::Int8Type>()                                     ? 1 :
                                                                                              0;
        if (!width) {
            return {};
        }
        size_t count = 1;
        for (int64_t d : ::common::vectorize(tensor.dims())) {
            if (d <= 0 || count > std::numeric_limits<size_t>::max() / static_cast<size_t>(d)) {
                return {};
            }
            count *= static_cast<size_t>(d);
        }
        if (count > std::numeric_limits<size_t>::max() / width || bytes->size() != count * width) {
            return {};
        }
        std::vector<double> result(count);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t * ptr = bytes->data() + i * width;
            if (dtype.isa<::pir::Float32Type>()) {
                float v;
                std::memcpy(&v, ptr, sizeof(v));
                result[i] = v;
            } else if (dtype.isa<::pir::Int32Type>()) {
                int32_t v;
                std::memcpy(&v, ptr, sizeof(v));
                result[i] = v;
            } else if (dtype.isa<::pir::Int16Type>()) {
                int16_t v;
                std::memcpy(&v, ptr, sizeof(v));
                result[i] = v;
            } else if (dtype.isa<::pir::Float16Type>()) {
                phi::dtype::float16 v;
                std::memcpy(&v, ptr, sizeof(v));
                result[i] = static_cast<float>(v);
            } else {
                int8_t v;
                std::memcpy(&v, ptr, sizeof(v));
                result[i] = v;
            }
        }
        return result;
    }

    ::pir::Value RegisterF32(::pir::Block *               block,
                             std::vector<::pir::Value> *  initializers,
                             const std::vector<int64_t> & dims,
                             const std::vector<float> &   values) {
        if (!initializers) {
            throw std::invalid_argument("QDQ constant folding requires initializer bindings");
        }
        auto   value = block->AddArg(::pir::DenseTensorType::get(::pir::IrContext::Instance(),
                                                                 ::pir::Float32Type::get(::pir::IrContext::Instance()),
                                                                 ::common::make_ddim(dims)));
        auto & bytes = data[value];
        bytes.resize(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        initializers->push_back(value);
        this->initializers.insert(value);
        return value;
    }

    ::pir::Value RegisterF16(::pir::Block *                           block,
                             std::vector<::pir::Value> *              initializers,
                             const std::vector<int64_t> &             dims,
                             const std::vector<phi::dtype::float16> & values) {
        if (!initializers) {
            throw std::invalid_argument("QDQ constant folding requires initializer bindings");
        }
        auto   value = block->AddArg(::pir::DenseTensorType::get(::pir::IrContext::Instance(),
                                                                 ::pir::Float16Type::get(::pir::IrContext::Instance()),
                                                                 ::common::make_ddim(dims)));
        auto & bytes = data[value];
        bytes.resize(values.size() * sizeof(phi::dtype::float16));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        initializers->push_back(value);
        this->initializers.insert(value);
        return value;
    }
};

}  // namespace pir
