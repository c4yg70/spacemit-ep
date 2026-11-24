// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/cinn/ir/tensor.h"

namespace cinn::hlir::spe {

// Residency specifies lifetime and placement, never semantic readability.
enum class Residency { kDdr, kTcmPrepared, kTcmScratch };

// An existing tensor view owns its base address (including Slice/Concat base
// offsets). This object neither allocates storage nor reapplies that offset.
struct TileStorageView {
    ir::Tensor tensor;
    Residency residency{ Residency::kDdr };
    std::vector<ir::Expr> origin;
    std::vector<ir::Expr> strides_elements;
    std::vector<int64_t> capacity_shape;
    framework::TensorRegion logical_domain;
    framework::TensorRegion available_region;

    // Structural/static contradictions throw. A symbolic result MUST be proved
    // by the group plan or emitted as a runtime assertion before use; unknown
    // does not mean valid. All physical strides/capacities are static for now.
    [[nodiscard]] ir::Expr Validate() const;
    [[nodiscard]] ir::Expr Contains(const framework::TensorRegion & region) const;
    [[nodiscard]] ir::Expr RequireAvailableRegion(const framework::TensorRegion & region) const;
    framework::TensorRegion StorageRegion() const;
    int64_t CapacityBytes() const;

    // Arithmetic only: callers must first establish storage containment (and
    // availability for reads). Static out-of-range coordinates fail loudly.
    // Offsets are relative to tensor's already-bound view base.
    ir::Expr ElemOffset(const std::vector<ir::Expr> & logical_point) const;
    ir::Expr ByteOffset(const std::vector<ir::Expr> & logical_point) const;
};

// Bind one existing allocation to explicit logical coordinates. Rank-zero PIR
// values retain empty geometry and use CINN's exactly-one-element [1] backing;
// a rank-one tail never becomes scalar through physical shape inference.
TileStorageView BindTileStorageView(const ir::Tensor &              tensor,
                                    Residency                       residency,
                                    const framework::TensorRegion & logical_domain,
                                    const std::vector<ir::Expr> &   origin,
                                    const framework::TensorRegion & available_region);

struct TileOutput {
    TileStorageView storage;
    framework::TensorRegion iteration_region;
    framework::TensorRegion defined_region;
    std::optional<framework::TensorRegion> owned_region;
    // Complete disjoint physical destination rectangles for an implemented
    // tile-copy output. storage remains the logical descriptor; these are the
    // actual write destinations.
    std::vector<TileStorageView> copy_destinations;
};

// Read the existing view strides, or derive dense strides from its STATIC
// allocation shape. Active tails never change the physical layout.
std::vector<ir::Expr> TileStorageStrides(const ir::Tensor & tensor);

// Empty sets are contained in every region, including the rank-zero case.
ir::Expr RegionContains(const framework::TensorRegion & container, const framework::TensorRegion & region);

}  // namespace cinn::hlir::spe
