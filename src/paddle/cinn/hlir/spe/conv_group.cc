// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/conv_group.h"

#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/common/enforce.h"

namespace cinn {
namespace hlir {
namespace spe {
namespace {

int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

ir::Expr E(int64_t v) { return ir::Expr(v); }

}  // namespace

int64_t ResolveConvGroupOutputChannels(int64_t output_channels, int64_t group, const char * who) {
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("%s: conv group must be positive", who));
    PADDLE_ENFORCE_GT(output_channels, 0,
                      ::common::errors::InvalidArgument("%s: conv output channels must be positive", who));
    PADDLE_ENFORCE_EQ(output_channels % group, 0,
                      ::common::errors::InvalidArgument("%s: output channels must divide by the group count", who));
    return output_channels / group;
}

ConvGroupGeometry ResolveConvGroupGeometry(int64_t output_channels, int64_t input_channels, int64_t group,
                                           const char * who) {
    PADDLE_ENFORCE_GT(input_channels, 0,
                      ::common::errors::InvalidArgument("%s: conv input channels must be positive", who));
    PADDLE_ENFORCE_EQ(input_channels % group, 0,
                      ::common::errors::InvalidArgument("%s: input channels must divide by the group count", who));
    ConvGroupGeometry geometry;
    geometry.group           = group;
    geometry.output_channels = ResolveConvGroupOutputChannels(output_channels, group, who);
    geometry.input_channels  = input_channels / group;
    return geometry;
}

int64_t ConvGroupProblemChannels(const ::pir::Operation * op) {
    const int64_t group = cinn::hlir::framework::ReadOperationConvGroup(*op);
    if (group <= 1) {
        return 0;
    }
    PADDLE_ENFORCE_EQ(op->HasAttribute("output_channels"), true,
                      ::common::errors::InvalidArgument("a grouped operation must carry its output_channels"));
    const int64_t channels = op->attribute("output_channels").dyn_cast<::pir::Int64Attribute>().data();
    return ResolveConvGroupOutputChannels(channels, group, "grouped operation");
}

ir::Expr ConvGroupIndex(const ir::Expr & tile_channel_begin, const ConvGroupGeometry & geometry) {
    if (geometry.group <= 1) {
        return E(0);
    }
    return framework::SimplifyTileExpr(ir::Div::Make(tile_channel_begin, E(geometry.output_channels)));
}

ir::Expr ConvGroupChannelBegin(const ir::Expr & group_index, const ConvGroupGeometry & geometry) {
    if (geometry.group <= 1) {
        return E(0);
    }
    return framework::SimplifyTileExpr(ir::Mul::Make(group_index, E(geometry.output_channels)));
}

ir::Expr ConvGroupLocalChannel(const ir::Expr & global_channel, const ir::Expr & group_index,
                               const ConvGroupGeometry & geometry) {
    if (geometry.group <= 1) {
        return global_channel;
    }
    return framework::SimplifyTileExpr(ir::Sub::Make(global_channel, ConvGroupChannelBegin(group_index, geometry)));
}

ir::Expr ConvGroupWeightBlock(const ir::Expr & global_channel, const ir::Expr & group_index,
                              const ConvGroupGeometry & geometry, int64_t nb) {
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("conv weight block requires a positive nb"));
    if (geometry.group <= 1) {
        return framework::SimplifyTileExpr(ir::Div::Make(global_channel, E(nb)));
    }
    const int64_t nc = CeilDiv(geometry.output_channels, nb);
    return framework::SimplifyTileExpr(ir::Add::Make(
        ir::Mul::Make(group_index, E(nc)),
        ir::Div::Make(ConvGroupLocalChannel(global_channel, group_index, geometry), E(nb))));
}

ir::Expr ConvGroupBlockBegin(const ir::Expr & group_index, const ConvGroupGeometry & geometry, int64_t nb) {
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("conv group block requires a positive nb"));
    if (geometry.group <= 1) {
        return E(0);
    }
    const int64_t nc = CeilDiv(geometry.output_channels, nb);
    return framework::SimplifyTileExpr(ir::Mul::Make(group_index, E(nc * nb)));
}

ir::Expr ConvGroupFeatureOffset(const ir::Expr & group_index, const ConvGroupGeometry & geometry) {
    if (geometry.group <= 1) {
        return E(0);
    }
    return framework::SimplifyTileExpr(ir::Mul::Make(group_index, E(geometry.input_channels)));
}

}  // namespace spe
}  // namespace hlir
}  // namespace cinn
