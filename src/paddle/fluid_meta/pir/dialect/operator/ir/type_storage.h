// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/type_storage.h.
// Reduced to the CPU-only closure: DenseTensorType (an alias of the PIR builtin)
// plus the selected-rows / dense-tensor-array / sparse-coo / sparse-csr storage
// that the CINN lowering still references.

#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/common/layout.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/builtin_type_storage.h"
#include "paddle/pir/include/core/type.h"
#include "paddle/pir/include/core/type_base.h"
#include "paddle/pir/include/core/utils.h"

namespace paddle {
namespace dialect {

using DDim                   = common::DDim;
using DataLayout             = common::DataLayout;
using DenseTensorTypeStorage = pir::DenseTensorTypeStorage;

struct SelectedRowsTypeStorage : public pir::TypeStorage {
    using Dim       = DDim;
    using LegacyLoD = std::vector<std::vector<size_t>>;
    using ParamKey  = std::tuple<pir::Type, DDim, DataLayout, phi::LegacyLoD, size_t>;

    SelectedRowsTypeStorage(const pir::Type &      dtype,
                            const DDim &           dims,
                            const DataLayout &     layout,
                            const phi::LegacyLoD & lod,
                            size_t                 offset) :
        dtype_(dtype),
        dims_(dims),
        layout_(layout),
        lod_(lod),
        offset_(offset) {}

    static SelectedRowsTypeStorage * Construct(const ParamKey & key) {
        return new SelectedRowsTypeStorage(std::get<0>(key), std::get<1>(key), std::get<2>(key), std::get<3>(key),
                                           std::get<4>(key));
    }

    static std::size_t HashValue(const ParamKey & key) {
        std::size_t hash_value = 317;
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<pir::Type>()(std::get<0>(key)));
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<DDim>()(std::get<1>(key)));
        hash_value             = pir::detail::hash_combine(
            hash_value, std::hash<std::underlying_type<DataLayout>::type>()(
                            static_cast<std::underlying_type<DataLayout>::type>(std::get<2>(key))));
        hash_value = pir::detail::hash_combine(hash_value, std::hash<phi::LegacyLoD>()(std::get<3>(key)));
        hash_value = pir::detail::hash_combine(hash_value, std::hash<size_t>()(std::get<4>(key)));
        return hash_value;
    }

    bool operator==(const ParamKey & key) const { return ParamKey(dtype_, dims_, layout_, lod_, offset_) == key; }

    ParamKey GetAsKey() const { return ParamKey(dtype_, dims_, layout_, lod_, offset_); }

    pir::Type      dtype_;
    DDim           dims_;
    DataLayout     layout_;
    phi::LegacyLoD lod_;
    size_t         offset_;
};

struct DenseTensorArrayTypeStorage : public pir::TypeStorage {
    using ParamKey = std::tuple<pir::Type, DDim, DataLayout>;

    DenseTensorArrayTypeStorage(const pir::Type & dtype, const DDim & dims, const DataLayout & layout) :
        dtype_(dtype),
        dims_(dims),
        layout_(layout) {}

    static DenseTensorArrayTypeStorage * Construct(const ParamKey & key) {
        return new DenseTensorArrayTypeStorage(std::get<0>(key), std::get<1>(key), std::get<2>(key));
    }

    static std::size_t HashValue(const ParamKey & key) {
        std::size_t hash_value = 317;
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<pir::Type>()(std::get<0>(key)));
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<DDim>()(std::get<1>(key)));
        hash_value             = pir::detail::hash_combine(
            hash_value, std::hash<std::underlying_type<DataLayout>::type>()(
                            static_cast<std::underlying_type<DataLayout>::type>(std::get<2>(key))));
        return hash_value;
    }

    bool operator==(const ParamKey & key) const { return ParamKey(dtype_, dims_, layout_) == key; }

    ParamKey GetAsKey() const { return ParamKey(dtype_, dims_, layout_); }

    pir::Type  dtype_;
    DDim       dims_;
    DataLayout layout_;
};

struct SparseCooTensorTypeStorage : public pir::TypeStorage {
    using ParamKey = std::tuple<pir::Type, DDim, DDim, DataLayout, pir::DenseTensorType, pir::DenseTensorType, bool>;

    SparseCooTensorTypeStorage(pir::Type            dtype,
                               DDim                 dims,
                               DDim                 non_zero_dims,
                               DataLayout           layout,
                               pir::DenseTensorType non_zero_indices,
                               pir::DenseTensorType non_zero_elements,
                               bool                 coalesced = false) :
        dtype_(dtype),
        dims_(dims),
        non_zero_dims_(non_zero_dims),
        layout_(layout),
        non_zero_indices_(non_zero_indices),
        non_zero_elements_(non_zero_elements),
        coalesced_(coalesced) {}

    static SparseCooTensorTypeStorage * Construct(const ParamKey & key) {
        return new SparseCooTensorTypeStorage(std::get<0>(key), std::get<1>(key), std::get<2>(key), std::get<3>(key),
                                              std::get<4>(key), std::get<5>(key), std::get<6>(key));
    }

    static std::size_t HashValue(const ParamKey & key) {
        std::size_t hash_value = 0;
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<pir::Type>()(std::get<0>(key)));
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<DDim>()(std::get<1>(key)));
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<DDim>()(std::get<2>(key)));
        hash_value             = pir::detail::hash_combine(
            hash_value, std::hash<std::underlying_type<DataLayout>::type>()(
                            static_cast<std::underlying_type<DataLayout>::type>(std::get<3>(key))));
        auto tuple1 = std::make_tuple(std::get<4>(key).dtype(), std::get<4>(key).dims(), std::get<4>(key).data_layout(),
                                      std::get<4>(key).lod(), std::get<4>(key).offset());
        hash_value  = pir::detail::hash_combine(hash_value, DenseTensorTypeStorage::HashValue(tuple1));
        auto tuple2 = std::make_tuple(std::get<5>(key).dtype(), std::get<5>(key).dims(), std::get<5>(key).data_layout(),
                                      std::get<5>(key).lod(), std::get<5>(key).offset());
        hash_value  = pir::detail::hash_combine(hash_value, DenseTensorTypeStorage::HashValue(tuple2));
        hash_value  = pir::detail::hash_combine(hash_value, std::hash<bool>()(std::get<6>(key)));
        return hash_value;
    }

    bool operator==(const ParamKey & key) const {
        return ParamKey(dtype_, dims_, non_zero_dims_, layout_, non_zero_indices_, non_zero_elements_, coalesced_) ==
               key;
    }

    ParamKey GetAsKey() const {
        return ParamKey(dtype_, dims_, non_zero_dims_, layout_, non_zero_indices_, non_zero_elements_, coalesced_);
    }

    pir::Type            dtype_;
    DDim                 dims_;
    DDim                 non_zero_dims_;
    DataLayout           layout_{ DataLayout::NCHW };
    pir::DenseTensorType non_zero_indices_;
    pir::DenseTensorType non_zero_elements_;
    bool                 coalesced_ = false;
};

struct SparseCsrTensorTypeStorage : public pir::TypeStorage {
    using ParamKey =
        std::tuple<pir::Type, DDim, DataLayout, pir::DenseTensorType, pir::DenseTensorType, pir::DenseTensorType>;

    SparseCsrTensorTypeStorage(pir::Type            dtype,
                               DDim                 dims,
                               DataLayout           layout,
                               pir::DenseTensorType non_zero_crows,
                               pir::DenseTensorType non_zero_cols,
                               pir::DenseTensorType non_zero_elements) :
        dtype_(dtype),
        dims_(dims),
        layout_(layout),
        non_zero_crows_(non_zero_crows),
        non_zero_cols_(non_zero_cols),
        non_zero_elements_(non_zero_elements) {}

    static SparseCsrTensorTypeStorage * Construct(const ParamKey & key) {
        return new SparseCsrTensorTypeStorage(std::get<0>(key), std::get<1>(key), std::get<2>(key), std::get<3>(key),
                                              std::get<4>(key), std::get<5>(key));
    }

    static std::size_t HashValue(const ParamKey & key) {
        std::size_t hash_value = 0;
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<pir::Type>()(std::get<0>(key)));
        hash_value             = pir::detail::hash_combine(hash_value, std::hash<DDim>()(std::get<1>(key)));
        hash_value             = pir::detail::hash_combine(
            hash_value, std::hash<std::underlying_type<DataLayout>::type>()(
                            static_cast<std::underlying_type<DataLayout>::type>(std::get<2>(key))));
        auto tuple1 = std::make_tuple(std::get<3>(key).dtype(), std::get<3>(key).dims(), std::get<3>(key).data_layout(),
                                      std::get<3>(key).lod(), std::get<3>(key).offset());
        hash_value  = pir::detail::hash_combine(hash_value, DenseTensorTypeStorage::HashValue(tuple1));
        auto tuple2 = std::make_tuple(std::get<4>(key).dtype(), std::get<4>(key).dims(), std::get<4>(key).data_layout(),
                                      std::get<4>(key).lod(), std::get<4>(key).offset());
        hash_value  = pir::detail::hash_combine(hash_value, DenseTensorTypeStorage::HashValue(tuple2));
        auto tuple3 = std::make_tuple(std::get<5>(key).dtype(), std::get<5>(key).dims(), std::get<5>(key).data_layout(),
                                      std::get<5>(key).lod(), std::get<5>(key).offset());
        hash_value  = pir::detail::hash_combine(hash_value, DenseTensorTypeStorage::HashValue(tuple3));
        return hash_value;
    }

    bool operator==(const ParamKey & key) const {
        return ParamKey(dtype_, dims_, layout_, non_zero_crows_, non_zero_cols_, non_zero_elements_) == key;
    }

    ParamKey GetAsKey() const {
        return ParamKey(dtype_, dims_, layout_, non_zero_crows_, non_zero_cols_, non_zero_elements_);
    }

    pir::Type            dtype_;
    DDim                 dims_;
    DataLayout           layout_;
    pir::DenseTensorType non_zero_crows_;
    pir::DenseTensorType non_zero_cols_;
    pir::DenseTensorType non_zero_elements_;
};

}  // namespace dialect
}  // namespace paddle
