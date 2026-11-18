// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/spine_argmax.h"
#include "backend/default_legacy/spine_attention.h"
#include "backend/default_legacy/spine_batchnorm.h"
#include "backend/default_legacy/spine_binary.h"
#include "backend/default_legacy/spine_cast.h"
#include "backend/default_legacy/spine_compare.h"
#include "backend/default_legacy/spine_concat.h"
#include "backend/default_legacy/spine_conv.h"
#include "backend/default_legacy/spine_conv_transpose.h"
#include "backend/default_legacy/spine_deqlinear.h"
#include "backend/default_legacy/spine_dynamic_qlinear.h"
#include "backend/default_legacy/spine_einsum.h"
#include "backend/default_legacy/spine_gather.h"
#include "backend/default_legacy/spine_gather_nd.h"
#include "backend/default_legacy/spine_gemm.h"
#include "backend/default_legacy/spine_grid_sample.h"
#include "backend/default_legacy/spine_group_normalization.h"
#include "backend/default_legacy/spine_instance_normalization.h"
#include "backend/default_legacy/spine_layernorm.h"
#include "backend/default_legacy/spine_matmul.h"
#include "backend/default_legacy/spine_multi_head_matmul.h"
#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_pad.h"
#include "backend/default_legacy/spine_pool.h"
#include "backend/default_legacy/spine_qlinear.h"
#include "backend/default_legacy/spine_reduce.h"
#include "backend/default_legacy/spine_reshape.h"
#include "backend/default_legacy/spine_resize.h"
#include "backend/default_legacy/spine_rotary_embedding.h"
#include "backend/default_legacy/spine_scatternd.h"
#include "backend/default_legacy/spine_shape.h"
#include "backend/default_legacy/spine_slice.h"
#include "backend/default_legacy/spine_softmax.h"
#include "backend/default_legacy/spine_split.h"
#include "backend/default_legacy/spine_tile.h"
#include "backend/default_legacy/spine_transpose.h"
#include "backend/default_legacy/spine_unary.h"
#include "backend/default_legacy/spine_unpack.h"
#include "backend/default_legacy/spine_where.h"
#include "backend/default_legacy/spine_window_partition.h"
#include "backend/default_legacy/spine_window_reverse.h"
#include "backend/default_legacy/spine_yolo_decoder.h"
#include "framework/spine_graph.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;

static std::unique_ptr<SpineOperatorManager> spine_operator_manager_;
static std::unique_ptr<SpineOperatorManager> spine_plugin_operator_manager_;
static std::mutex                            spine_plugin_operator_manager_mutex_;

SpineOperatorManager::SpineOperatorManager() {}

void SpineOperatorManager::RegisterOperator(
    const std::string &                                                                           op,
    std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> creator) {
    static std::mutex            mutex;
    std::unique_lock<std::mutex> lock(mutex);
    if (!spine_operator_manager_) {
        spine_operator_manager_ = std::make_unique<SpineOperatorManager>();
    }

    spine_operator_manager_->creators_.insert({ op, creator });
}

std::unique_ptr<SpineOperator> SpineOperatorManager::CreateOperator(SpineDefaultLegacyGraphExecutor & ex,
                                                                    SpineNode &                       node) {
    auto node_type   = node.OpType();
    auto node_domain = node.OpDomain();

    // Build the domain-qualified lookup key for custom-domain operators.
    std::string qualified_key;
    if (!node_domain.empty()) {
        qualified_key = node_domain + "." + node_type;
    }

    // ── Try built-in operators first ──
    if (spine_operator_manager_) {
        auto it = spine_operator_manager_->creators_.end();
        if (!qualified_key.empty()) {
            it = spine_operator_manager_->creators_.find(qualified_key);
        }
        if (it == spine_operator_manager_->creators_.end()) {
            it = spine_operator_manager_->creators_.find(node_type);
        }
        if (it != spine_operator_manager_->creators_.end()) {
            return it->second(ex, node);
        }
    }

    // ── Try plugin operators ──
    if (spine_plugin_operator_manager_) {
        auto it = spine_plugin_operator_manager_->creators_.end();
        if (!qualified_key.empty()) {
            it = spine_plugin_operator_manager_->creators_.find(qualified_key);
        }
        if (it == spine_plugin_operator_manager_->creators_.end()) {
            it = spine_plugin_operator_manager_->creators_.find(node_type);
        }
        if (it != spine_plugin_operator_manager_->creators_.end()) {
            return it->second(ex, node);
        }
    }

    SPINE_THROW_EX("kernel not found {0}{1}", node_type,
                   (!qualified_key.empty() ? " (also tried " + qualified_key + ")" : ""));
    return nullptr;
}

bool SpineOperatorManager::HasOperator(const std::string & op_type) {
    if (!spine_operator_manager_) {
        return false;
    }
    return spine_operator_manager_->creators_.find(op_type) != spine_operator_manager_->creators_.end();
}

// ── Plugin operator manager ──

void SpineOperatorManager::RegisterPluginOperator(
    const std::string &                                                                           op,
    std::function<std::unique_ptr<SpineOperator>(SpineDefaultLegacyGraphExecutor &, SpineNode &)> creator) {
    std::unique_lock<std::mutex> lock(spine_plugin_operator_manager_mutex_);
    if (!spine_plugin_operator_manager_) {
        spine_plugin_operator_manager_ = std::make_unique<SpineOperatorManager>();
    }
    spine_plugin_operator_manager_->creators_.insert({ op, creator });
}

bool SpineOperatorManager::HasPluginOperator(const std::string & op_type) {
    if (!spine_plugin_operator_manager_) {
        return false;
    }
    return spine_plugin_operator_manager_->creators_.find(op_type) != spine_plugin_operator_manager_->creators_.end();
}

void SpineOperatorManager::UnregisterPluginOperator(const std::string & op) {
    std::unique_lock<std::mutex> lock(spine_plugin_operator_manager_mutex_);
    if (!spine_plugin_operator_manager_) {
        return;
    }
    spine_plugin_operator_manager_->creators_.erase(op);
}

std::unique_ptr<SpineOperator> SpineOperatorManager::CreatePluginOperator(SpineDefaultLegacyGraphExecutor & ex,
                                                                          SpineNode &                       node) {
    if (!spine_plugin_operator_manager_) {
        return nullptr;
    }

    auto node_type   = node.OpType();
    auto node_domain = node.OpDomain();

    std::string qualified_key;
    if (!node_domain.empty()) {
        qualified_key = node_domain + "." + node_type;
    }

    auto it = spine_plugin_operator_manager_->creators_.end();
    if (!qualified_key.empty()) {
        it = spine_plugin_operator_manager_->creators_.find(qualified_key);
    }
    if (it == spine_plugin_operator_manager_->creators_.end()) {
        it = spine_plugin_operator_manager_->creators_.find(node_type);
    }
    if (it == spine_plugin_operator_manager_->creators_.end()) {
        return nullptr;
    }

    return it->second(ex, node);
}

}  // namespace spacemit::operators
