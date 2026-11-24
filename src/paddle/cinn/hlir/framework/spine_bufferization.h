// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/ir/tensor.h"
#include "paddle/pir/include/core/program.h"

namespace cinn::hlir::framework {

using SpineBufferId     = std::size_t;
using SpineBufferViewId = std::size_t;

enum class SpineBufferOwner { kInput, kOutput, kInitializer, kInit, kForward, kUnmaterialized };

// Byte storage has no tensor dtype, shape or strides. Forward buffers are
// placed in separate Forward and Init arenas; external bindings stay fixed.
struct SpineBufferPlan {
    SpineBufferOwner owner{ SpineBufferOwner::kForward };
    int64_t          external_index{ -1 };
    int64_t          capacity_bytes{ 0 };
    int64_t          arena_offset_bytes{ 0 };
    int64_t          birth{ 0 };
    int64_t          death{ 0 };
};

struct SpineBufferView {
    SpineBufferId        buffer_id{ 0 };
    int64_t              offset_bytes{ 0 };
    common::Type         dtype;
    // Logical PIR shape; [] occupies one element. CINN tensor backing retains
    // its [1] scalar compatibility axis independently of this view geometry.
    std::vector<int64_t> shape;
    std::vector<int64_t> strides_elements;
    ::pir::Value         value;
    ir::Tensor           tensor;

    int64_t SpanBytes() const;
};

// Copies preserve dtype and rank. By default endpoint shapes are equal; a
// destination_start selects a source-shaped section of a larger destination.
// Reshape materialization uses an auxiliary write view, never a cross-rank ABI.
struct SpineCopyAction {
    SpineBufferViewId source;
    SpineBufferViewId destination;
    bool              full_window{ true };
    // Empty: equal-shaped endpoints. Otherwise copy the full source into this
    // logical-element coordinate of the canonical destination, retaining its
    // producer identity. The destination's physical pitch/base remain intact.
    std::vector<int64_t> destination_start;

};

// One physical leaf fills a rectangle in the original consumer operand.
struct SpineReadSegment {
    SpineBufferViewId source;
    std::vector<int64_t> origin;
};

// One physical leaf receives a rectangle from the original producer output.
struct SpineWriteSegment {
    SpineBufferViewId    destination;
    std::vector<int64_t> origin;
};

struct SpineBufferLifetime {
    int64_t offset_bytes;
    int64_t size_bytes;
    int64_t birth;
    int64_t death;
};

struct SpineGroupBufferInterface {
    const ::pir::Operation *                       dispatch{ nullptr };
    std::vector<::pir::Operation *>                compute_ops;
    std::vector<::pir::Value>                      inputs;
    std::vector<::pir::Value>                      outputs;
    std::unordered_map<::pir::Value, ::pir::Value> output_full_values;
};

// Frozen before lowering. TCM values deliberately have no entry here.
class SpineBufferizationResult {
  public:
    bool               Contains(::pir::Value value) const;
    // Internal concat is a real TCM materialization, not a DDR view operation.
    bool IsGroupLocalConcat(const ::pir::Operation & op) const;
    SpineBufferViewId  ViewId(::pir::Value value) const;
    SpineBufferViewId  ViewId(const std::string & tensor_or_buffer_name) const;
    const ir::Tensor & Tensor(::pir::Value value) const;

    const SpineBufferView & View(SpineBufferViewId id) const { return views_.at(id); }

    const SpineBufferPlan & Buffer(SpineBufferId id) const { return buffers_.at(id); }

    const std::vector<SpineBufferView> & views() const { return views_; }

    const std::vector<SpineBufferPlan> & buffers() const { return buffers_; }

    const std::vector<SpineGroupBufferInterface> & groups() const { return groups_; }

    const std::vector<SpineBufferLifetime> & forward_lifetimes() const { return forward_lifetimes_; }

    const std::vector<SpineCopyAction> & Copies(const ::pir::Operation * op) const;

    const std::vector<SpineReadSegment> & ReadSegments(const ::pir::Operation * op, uint32_t operand) const;

    const std::vector<SpineWriteSegment> & WriteSegments(const ::pir::Operation * op, uint32_t result) const;

    int64_t forward_arena_bytes() const { return forward_arena_bytes_; }

    int64_t constant_arena_bytes() const { return constant_arena_bytes_; }

    const std::vector<SpineBufferLifetime> & constant_lifetimes() const { return constant_lifetimes_; }

    const std::vector<SpineBufferViewId> & init_outputs() const { return init_outputs_; }

    const std::vector<::pir::Operation *> & init_ops() const { return init_ops_; }

    // Explicit preparation origin. Arena placement never establishes aliasing
    // or producer readiness; independent roots can reuse the same byte offset.
    SpineBufferViewId InitOrigin(SpineBufferViewId id) const;

    void Verify() const;
    void Dump(std::ostream & out) const;

  private:
    friend class SpineBufferizationBuilder;
    friend class SpineZeroCopyAnalyzer;
    friend class SpineCopyComposer;
    void VerifyInitAliases() const;
    std::unordered_map<SpineBufferViewId, SpineBufferViewId> init_aliases_;
    std::vector<std::string> section_decisions_;
    std::vector<::pir::Operation *> init_ops_;
    std::vector<SpineBufferViewId>                                             init_outputs_;
    std::vector<SpineBufferPlan>                                               buffers_;
    std::vector<SpineBufferView>                                               views_;
    std::unordered_map<::pir::Value, SpineBufferViewId>                        value_views_;
    std::unordered_map<std::string, SpineBufferViewId>                         named_views_;
    std::vector<SpineGroupBufferInterface>                                     groups_;
    std::unordered_map<const ::pir::Operation *, std::vector<SpineCopyAction>> copies_;
    std::unordered_map<const ::pir::Operation *, std::unordered_map<uint32_t, std::vector<SpineReadSegment>>> read_segments_;
    std::unordered_map<const ::pir::Operation *, std::unordered_map<uint32_t, std::vector<SpineWriteSegment>>> write_segments_;
    int64_t                                                                    forward_arena_bytes_{ 0 };
    std::vector<SpineBufferLifetime>                                           forward_lifetimes_;
    int64_t                                                                    constant_arena_bytes_{ 0 };
    std::vector<SpineBufferLifetime>                                           constant_lifetimes_;
};

SpineBufferizationResult RunSpineBufferization(const ::pir::Program &                 program,
                                               const std::vector<::pir::Value> &      inputs,
                                               const std::vector<::pir::Value> &      initializers,
                                               const std::vector<::pir::Value> &      outputs,
                                               const cinn::dialect::ir::AxisRoleMap & axis_roles,
                                               bool enable_group_dump = false);

}  // namespace cinn::hlir::framework
