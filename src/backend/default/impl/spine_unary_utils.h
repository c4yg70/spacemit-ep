// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl::detail {
namespace sk = mlir::speir::spekernel;

inline sk::spe_unary_op UnaryOperation(const OperatorItem & item) {
    const auto kind = item.OpType();
    if (kind == "pd_op.relu") {
        return sk::spe_unary_op::Relu;
    }
    if (kind == "pd_op.leaky_relu") {
        return sk::spe_unary_op::LeakyRelu;
    }
    if (kind == "pd_op.hard_sigmoid") {
        return sk::spe_unary_op::HardSigmoid;
    }
    if (kind == "pd_op.hard_swish") {
        return sk::spe_unary_op::HardSwish;
    }
    if (kind == "pd_op.sigmoid") {
        return sk::spe_unary_op::Sigmoid;
    }
    if (kind == "pd_op.swish") {
        return sk::spe_unary_op::Swish;
    }
    if (kind == "pd_op.elu") {
        return sk::spe_unary_op::Elu;
    }
    if (kind == "pd_op.celu") {
        return sk::spe_unary_op::Celu;
    }
    if (kind == "pd_op.selu") {
        return sk::spe_unary_op::Selu;
    }
    if (kind == "pd_op.clip") {
        return sk::spe_unary_op::Clip;
    }
    if (kind == "pd_op.sqrt") {
        return sk::spe_unary_op::Sqrt;
    }
    if (kind == "pd_op.rsqrt") {
        return sk::spe_unary_op::RSqrt;
    }
    if (kind == "pd_op.abs") {
        return sk::spe_unary_op::Abs;
    }
    if (kind == "pd_op.neg") {
        return sk::spe_unary_op::Neg;
    }
    if (kind == "pd_op.log") {
        return sk::spe_unary_op::Log;
    }
    if (kind == "pd_op.erf") {
        return sk::spe_unary_op::Erf;
    }
    if (kind == "pd_op.reciprocal") {
        return sk::spe_unary_op::Reciprocal;
    }
    if (kind == "pd_op.softplus") {
        return sk::spe_unary_op::Softplus;
    }
    if (kind == "pd_op.softsign") {
        return sk::spe_unary_op::Softsign;
    }
    if (kind == "pd_op.sin") {
        return sk::spe_unary_op::Sin;
    }
    if (kind == "pd_op.cos") {
        return sk::spe_unary_op::Cos;
    }
    if (kind == "pd_op.tan") {
        return sk::spe_unary_op::Tan;
    }
    if (kind == "pd_op.sinh") {
        return sk::spe_unary_op::Sinh;
    }
    if (kind == "pd_op.cosh") {
        return sk::spe_unary_op::Cosh;
    }
    if (kind == "pd_op.tanh") {
        return sk::spe_unary_op::Tanh;
    }
    if (kind == "pd_op.floor") {
        return sk::spe_unary_op::Floor;
    }
    if (kind == "pd_op.ceil") {
        return sk::spe_unary_op::Ceil;
    }
    if (kind == "pd_op.gelu") {
        const auto approximate = item.GetStringAttribute("approximate", "none");
        if (approximate == "tanh") {
            return sk::spe_unary_op::GeluTanh;
        }
        if (approximate == "none") {
            return sk::spe_unary_op::GeluErf;
        }
        SPINE_THROW_INVALID_ARGUMENT("Default Gelu approximate must be none or tanh");
    }
    SPINE_THROW_INVALID_ARGUMENT("Default unary operator is not registered: {}", kind);
}

inline sk::spe_unary_config UnaryConfig(const OperatorItem & item, bool quantized) {
    sk::spe_unary_config config{};
    config.op       = UnaryOperation(item);
    const auto kind = item.OpType();
    if (kind == "pd_op.leaky_relu") {
        config.parameters.LeakyRelu.alpha = item.GetFloatAttribute("negative_slope", .01f);
    } else if (kind == "pd_op.hard_sigmoid") {
        config.parameters.HardSigmoid.alpha = item.GetFloatAttribute("slope", .2f);
        config.parameters.HardSigmoid.beta  = item.GetFloatAttribute("offset", .5f);
    } else if (kind == "pd_op.hard_swish") {
        config.parameters.HardSigmoid.alpha = 1.f / 6;
        config.parameters.HardSigmoid.beta  = .5f;
    } else if (kind == "pd_op.swish") {
        config.parameters.Swish.alpha = item.GetFloatAttribute("beta", 1.f);
    } else if (kind == "pd_op.elu") {
        config.parameters.Elu.alpha = item.GetFloatAttribute("alpha", 1.f);
    } else if (kind == "pd_op.celu") {
        config.parameters.Celu.alpha = item.GetFloatAttribute("alpha", 1.f);
    } else if (kind == "pd_op.selu") {
        config.parameters.Selu.alpha = item.GetFloatAttribute("alpha", 1.67326f);
        config.parameters.Selu.gamma = item.GetFloatAttribute("scale", 1.0507f);
    } else if (kind == "pd_op.clip") {
        config.parameters.Clip.minimum = item.GetFloatAttribute("min", -INFINITY);
        config.parameters.Clip.maximum = item.GetFloatAttribute("max", INFINITY);
    }
    // Quantized sigmoid-family kernels use their table implementation. Floating
    // GeluErf keeps mode 0: mode 1 computes QuickGelu, not approximate="none".
    if (quantized && (kind == "pd_op.gelu" || kind == "pd_op.sigmoid" || kind == "pd_op.swish")) {
        config.precision_mode = 1;
    }
    return config;
}

inline void NormalizeClipBounds(sk::spe_unary_config & config) {
    // ONNX Clip defines min > max as a constant max interval. SPE's floating
    // implementation uses std::clamp, which requires ordered bounds. Normalize
    // the interval before calling it; runtime values must not throw on workers.
    auto & clip = config.parameters.Clip;
    if (clip.minimum > clip.maximum) {
        clip.minimum = clip.maximum;
    }
}

}  // namespace spacemit::operator_impl::detail
