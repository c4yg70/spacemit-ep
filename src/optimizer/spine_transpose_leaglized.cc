// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDims;

static bool SingleConsumerIs(SpineTensor & t, SpineNode * node, size_t input_index) {
    auto & cs = t.GetConsumers();
    if (cs.size() != 1) {
        return false;
    }
    return cs[0].GetNode() == node && cs[0].GetIndex() == input_index;
}

static bool GetSqueezeUnsqueezeAxes(SpineNode * node, const SpineGraph & view, std::vector<int64_t> & axes) {
    axes.clear();

    auto it = node->Attributes().find("axes");
    if (it != node->Attributes().end() && it->second.ints_size() > 0) {
        for (int i = 0; i < it->second.ints_size(); ++i) {
            axes.push_back(it->second.ints(i));
        }
        return true;
    }

    if (node->InputCount() >= 2) {
        auto & axes_input = node->Input(1);
        if (axes_input.Exists() && view.IsConstantInitializer(axes_input.Name())) {
            if (SpineGraphTransformer::GetIntInitializerData(view, axes_input.Name(), axes) && !axes.empty()) {
                return true;
            }
        }
    }

    return false;
}

static bool GetTransposePerm(SpineNode * trans, std::vector<int64_t> & perm) {
    if (!trans || trans->OpType() != "Transpose") {
        return false;
    }
    perm.clear();
    auto it = trans->Attributes().find("perm");
    if (it == trans->Attributes().end() || it->second.ints_size() == 0) {
        return false;
    }
    perm.reserve(static_cast<size_t>(it->second.ints_size()));
    for (int i = 0; i < it->second.ints_size(); ++i) {
        perm.push_back(it->second.ints(i));
    }
    return true;
}

static int64_t NormalizeAxis(int64_t axis, int64_t rank) {
    if (axis < 0) {
        axis += rank;
    }
    return axis;
}

static bool ComputeEquivalentPerm(const std::vector<int64_t> & squeeze_axes,
                                  const std::vector<int64_t> & transpose_perm,
                                  const std::vector<int64_t> & unsqueeze_axes,
                                  int64_t                      original_rank,
                                  std::vector<int64_t> &       new_perm) {
    if (squeeze_axes.size() != 1 || unsqueeze_axes.size() != 1) {
        return false;
    }

    int64_t squeeze_axis   = NormalizeAxis(squeeze_axes[0], original_rank);
    int64_t unsqueeze_axis = NormalizeAxis(unsqueeze_axes[0], original_rank);

    int64_t squeezed_rank = original_rank - 1;

    if (static_cast<int64_t>(transpose_perm.size()) != squeezed_rank) {
        return false;
    }

    std::vector<int64_t> original_to_squeezed(original_rank, -1);
    int64_t              squeezed_idx = 0;
    for (int64_t i = 0; i < original_rank; ++i) {
        if (i == squeeze_axis) {
            original_to_squeezed[i] = -1;
        } else {
            original_to_squeezed[i] = squeezed_idx++;
        }
    }

    std::vector<int64_t> squeezed_to_original(squeezed_rank, -1);
    for (int64_t i = 0; i < original_rank; ++i) {
        if (original_to_squeezed[i] >= 0) {
            squeezed_to_original[original_to_squeezed[i]] = i;
        }
    }

    new_perm.clear();
    new_perm.resize(original_rank);

    std::vector<int64_t> transposed_to_original(squeezed_rank);
    for (int64_t i = 0; i < squeezed_rank; ++i) {
        int64_t src_squeezed = transpose_perm[i];
        if (src_squeezed < 0 || src_squeezed >= squeezed_rank) {
            return false;
        }
        transposed_to_original[i] = squeezed_to_original[src_squeezed];
    }

    int64_t out_idx = 0;
    for (int64_t i = 0; i < original_rank; ++i) {
        if (i == unsqueeze_axis) {
            new_perm[i] = squeeze_axis;
        } else {
            if (out_idx >= squeezed_rank) {
                return false;
            }
            new_perm[i] = transposed_to_original[out_idx++];
        }
    }

    std::vector<int64_t> sorted_perm = new_perm;
    std::sort(sorted_perm.begin(), sorted_perm.end());
    for (int64_t i = 0; i < original_rank; ++i) {
        if (sorted_perm[i] != i) {
            return false;
        }
    }

    return true;
}

static std::string MakeUniqueTensorName(SpineGraph & g, const std::string & base) {
    if (!g.GetSpineTensor(base)) {
        return base;
    }
    for (int i = 0; i < 100000; ++i) {
        std::string n = base + "_" + std::to_string(i);
        if (!g.GetSpineTensor(n)) {
            return n;
        }
    }
    return base + "_uniq";
}

static SpineDims ApplyPerm(const SpineDims & in, const std::vector<int64_t> & perm) {
    SpineDims out;
    out.resize(in.size(), -1);
    for (size_t i = 0; i < perm.size(); ++i) {
        int64_t src = perm[i];
        if (src < 0) {
            src += static_cast<int64_t>(perm.size());
        }
        out[i] = (src >= 0 && static_cast<size_t>(src) < in.size()) ? in[static_cast<size_t>(src)] : -1;
    }
    return out;
}

void SpineGraphTransformer::TransposeLeaglized(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * unsqueeze = subgraph.GetSpineNode(idx);
        if (!unsqueeze || unsqueeze->OpType() != "Unsqueeze") {
            continue;
        }
        if (unsqueeze->InputCount() < 1 || unsqueeze->OutputCount() != 1) {
            continue;
        }

        auto * transpose = unsqueeze->Input(0).GetProducer().GetNode();
        if (!transpose || transpose->OpType() != "Transpose") {
            continue;
        }
        if (transpose->InputCount() != 1 || transpose->OutputCount() != 1) {
            continue;
        }
        if (!SingleConsumerIs(transpose->Output(0), unsqueeze, 0)) {
            continue;
        }

        auto * squeeze = transpose->Input(0).GetProducer().GetNode();
        if (!squeeze || squeeze->OpType() != "Squeeze") {
            continue;
        }
        if (squeeze->InputCount() < 1 || squeeze->OutputCount() != 1) {
            continue;
        }
        if (!SingleConsumerIs(squeeze->Output(0), transpose, 0)) {
            continue;
        }

        std::vector<int64_t> squeeze_axes;
        if (!GetSqueezeUnsqueezeAxes(squeeze, subgraph, squeeze_axes)) {
            continue;
        }

        std::vector<int64_t> transpose_perm;
        if (!GetTransposePerm(transpose, transpose_perm)) {
            continue;
        }

        std::vector<int64_t> unsqueeze_axes;
        if (!GetSqueezeUnsqueezeAxes(unsqueeze, subgraph, unsqueeze_axes)) {
            continue;
        }

        SpineTensor * original_input = &squeeze->Input(0);
        if (!original_input || !original_input->Exists()) {
            continue;
        }
        if (original_input->IsDynamic()) {
            continue;
        }
        auto original_dims = original_input->Dim();
        if (original_dims.empty()) {
            continue;
        }
        int64_t original_rank = static_cast<int64_t>(original_dims.size());

        std::vector<int64_t> new_perm;
        if (!ComputeEquivalentPerm(squeeze_axes, transpose_perm, unsqueeze_axes, original_rank, new_perm)) {
            continue;
        }

        SpineTensor * final_output = &unsqueeze->Output(0);
        if (!final_output || !final_output->Exists()) {
            continue;
        }

        auto new_trans        = std::make_unique<SpineNode>();
        new_trans->Name()     = squeeze->Name() + "_fused_transpose";
        new_trans->OpType()   = "Transpose";
        new_trans->OpDomain() = "";

        std::vector<int> perm_i;
        perm_i.reserve(new_perm.size());
        for (auto v : new_perm) {
            perm_i.push_back(static_cast<int>(v));
        }
        new_trans->AddAttribute("perm", perm_i);
        new_trans->Inputs().push_back(original_input);
        new_trans->Outputs().push_back(final_output);

        if (!original_input->IsDynamic()) {
            final_output->SetDim(ApplyPerm(original_dims, new_perm));
        }

        std::vector<size_t> old_indices = { squeeze->Index(), transpose->Index(), unsqueeze->Index() };

        ResolveFusion(subgraph, old_indices, std::move(new_trans));
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
