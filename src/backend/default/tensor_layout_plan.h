// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/tensor_layout.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace spacemit::operator_impl {
// Default-local ownership recipes. Analyze runs once on finalized PIR; Resolve
// evaluates dimensions only and never changes an admitted storage relationship.
class TensorLayoutPlan {
  public:
    struct Resolved {
        pir::Value   root;
        TensorLayout layout;
        int64_t      offset{ 0 };
    };

    struct Group {
        pir::Value              root;
        std::vector<pir::Value> members;
        size_t                  begin{ SIZE_MAX }, end{ 0 };
    };

    void                                     Analyze(const cinn::tile_compiler::SpineGraphImportResult & imported);
    std::unordered_map<pir::Value, Resolved> Resolve() const;

    pir::Value Root(pir::Value value) const;

    bool AliasOnly(const pir::Operation * operation) const { return aliases_.count(operation); }

    const std::vector<pir::Value> & Values() const { return values_; }

    const std::vector<Group> & Groups() const { return groups_; }

    // Workers visit forward indices in the listed order, synchronizing between
    // stages. Every multi-item stage has a common direct PIR predecessor.
    const std::vector<std::vector<size_t>> & Stages() const { return stages_; }

  private:
    struct Recipe {
        pir::Value              parent;
        // A slice can be imposed on a reshaped producer root by a Concat.
        pir::Value              slice_shape;
        std::vector<pir::Value> prefix;
        const pir::Operation *  partition{ nullptr };
        int64_t                 axis{ -1 };
        size_t                  section{ 0 };
    };

    void             BuildStages();
    bool             Valid() const;
    bool             Compact(pir::Value value) const;
    bool             Disjoint(pir::Value a, pir::Value b) const;
    bool             Exact(pir::Value a, pir::Value b) const;
    bool             Reshapeable(pir::Value source, pir::Value destination) const;
    const Resolved & ResolveOne(pir::Value value, std::unordered_map<pir::Value, Resolved> & cache) const;

    std::vector<pir::Value>                    values_, outputs_;
    std::vector<pir::Operation *>              operations_;
    std::unordered_set<pir::Value>             borrowed_;
    std::unordered_map<pir::Value, Recipe>     recipes_;
    std::unordered_set<const pir::Operation *> aliases_;
    std::vector<Group>                         groups_;
    std::vector<std::vector<size_t>>           stages_;
};
}  // namespace spacemit::operator_impl
