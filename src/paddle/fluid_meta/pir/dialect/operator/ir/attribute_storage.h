// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/attribute_storage.h.
// PlaceAttributeStorage hashes GetType() because the reduced phi::Place has no
// HashValue().

#pragma once

#include <cstdint>
#include <vector>

#include "paddle/common/layout.h"
#include "paddle/phi_meta/common/data_type.h"
#include "paddle/phi_meta/common/int_array.h"
#include "paddle/phi_meta/common/place.h"
#include "paddle/pir/include/core/attribute.h"
#include "paddle/pir/include/core/attribute_base.h"
#include "paddle/pir/include/core/utils.h"

namespace paddle {
namespace dialect {

using DataLayout = common::DataLayout;

struct IntArrayAttributeStorage : public pir::AttributeStorage {
    using ParamKey = phi::IntArray;

    explicit IntArrayAttributeStorage(const ParamKey & key) { data_ = key; }

    static IntArrayAttributeStorage * Construct(const ParamKey & key) { return new IntArrayAttributeStorage(key); }

    static std::size_t HashValue(const ParamKey & key) {
        size_t hash_value = 0;
        hash_value        = pir::detail::hash_combine(hash_value, std::hash<bool>()(key.FromTensor()));
        for (auto value : key.GetData()) {
            hash_value = pir::detail::hash_combine(hash_value, std::hash<int64_t>()(value));
        }
        return hash_value;
    }

    bool operator==(const ParamKey & key) const {
        return (data_.GetData() == key.GetData()) && (data_.FromTensor() == key.FromTensor());
    }

    const ParamKey & GetAsKey() const { return data_; }

  private:
    phi::IntArray data_;
};

struct DataTypeAttributeStorage : public pir::AttributeStorage {
    using ParamKey = phi::DataType;

    explicit DataTypeAttributeStorage(const ParamKey & key) { data_ = key; }

    static DataTypeAttributeStorage * Construct(const ParamKey & key) { return new DataTypeAttributeStorage(key); }

    static std::size_t HashValue(const ParamKey & key) { return std::hash<phi::DataType>()(key); }

    bool operator==(const ParamKey & key) const { return data_ == key; }

    ParamKey GetAsKey() const { return data_; }

  private:
    phi::DataType data_;
};

struct PlaceAttributeStorage : public pir::AttributeStorage {
    using ParamKey = phi::Place;

    explicit PlaceAttributeStorage(const ParamKey & key) { data_ = key; }

    static PlaceAttributeStorage * Construct(const ParamKey & key) { return new PlaceAttributeStorage(key); }

    static std::size_t HashValue(const ParamKey & key) {
        return std::hash<int8_t>()(static_cast<int8_t>(key.GetType()));
    }

    bool operator==(const ParamKey & key) const { return data_ == key; }

    ParamKey GetAsKey() const { return data_; }

  private:
    phi::Place data_;
};

struct DataLayoutAttributeStorage : public pir::AttributeStorage {
    using ParamKey = DataLayout;

    explicit DataLayoutAttributeStorage(const ParamKey & key) { data_ = key; }

    static DataLayoutAttributeStorage * Construct(const ParamKey & key) { return new DataLayoutAttributeStorage(key); }

    static std::size_t HashValue(const ParamKey & key) {
        return std::hash<std::underlying_type<DataLayout>::type>()(
            static_cast<std::underlying_type<DataLayout>::type>(key));
    }

    bool operator==(const ParamKey & key) const { return data_ == key; }

    ParamKey GetAsKey() const { return data_; }

  private:
    DataLayout data_;
};

}  // namespace dialect
}  // namespace paddle
