// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_tensor_view.h"

#include <limits>

#include "paddle/cinn/optim/ir_simplify.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::spe {
namespace {

ir::Expr Fold(ir::Expr expr) {
    return framework::SimplifyTileExpr(expr);
}

ir::Expr I64(const ir::Expr & expr) {
    PADDLE_ENFORCE_EQ(expr.defined() && expr.type().is_int(), true,
                      ::common::errors::InvalidArgument("tile coordinate must be a defined signed integer"));
    return expr.type().is_int(64) ? expr : Fold(ir::Cast::Make(common::Int(64), expr));
}

ir::Expr LessEqual(const ir::Expr & lhs, const ir::Expr & rhs) {
    const auto a = Fold(I64(lhs));
    const auto b = Fold(I64(rhs));
    // Generic logical simplification compares constants through double.
    // Origins can exceed its exact integer range even for a tiny view.
    if (a.is_constant() && b.is_constant()) {
        return ir::Expr(a.as_int64() <= b.as_int64());
    }
    return ir::LE::Make(a, b);
}

void RejectFalse(const ir::Expr & condition, const char * message) {
    const auto folded = Fold(condition);
    const auto * flag = folded.As<ir::UIntImm>();
    PADDLE_ENFORCE_EQ(flag == nullptr || flag->value != 0, true,
                      ::common::errors::InvalidArgument("%s", message));
}

int64_t CheckedProduct(int64_t a, int64_t b) {
    PADDLE_ENFORCE_GE(a, 0, ::common::errors::InvalidArgument("negative tile span"));
    PADDLE_ENFORCE_GE(b, 0, ::common::errors::InvalidArgument("negative tile stride"));
    PADDLE_ENFORCE_EQ(b == 0 || a <= std::numeric_limits<int64_t>::max() / b, true,
                      ::common::errors::InvalidArgument("tile byte offset overflow"));
    return a * b;
}

int64_t StaticPositive(const ir::Expr & expr, const char * name) {
    const auto folded = Fold(I64(expr));
    PADDLE_ENFORCE_EQ(folded.is_constant(), true,
                      ::common::errors::InvalidArgument("%s must be static", name));
    const int64_t value = folded.as_int64();
    PADDLE_ENFORCE_GT(value, 0, ::common::errors::InvalidArgument("%s must be positive", name));
    return value;
}

void CheckBackingRank(const ir::Tensor & tensor, std::size_t rank) {
    PADDLE_ENFORCE_EQ(tensor.defined(), true, ::common::errors::InvalidArgument("undefined tile storage"));
    if (rank == 0) {
        PADDLE_ENFORCE_EQ(tensor->shape.size(), 1U,
                          ::common::errors::InvalidArgument("scalar tile requires CINN unit-element backing"));
        PADDLE_ENFORCE_EQ(StaticPositive(tensor->shape[0], "scalar backing shape"), 1,
                          ::common::errors::InvalidArgument("scalar tile backing must contain exactly one element"));
    } else {
        PADDLE_ENFORCE_EQ(tensor->shape.size(), rank,
                          ::common::errors::InvalidArgument("tile tensor/capacity rank mismatch"));
    }
}

void CheckRank(const framework::TensorRegion & region, std::size_t rank) {
    PADDLE_ENFORCE_EQ(region.axes.size(), rank,
                      ::common::errors::InvalidArgument("tile region rank mismatch"));
    for (const auto & axis : region.axes) {
        const auto begin = Fold(I64(axis.begin));
        const auto size = Fold(I64(axis.size));
        RejectFalse(ir::GE::Make(size, ir::Expr(int64_t(0))), "negative tile region size");
        if (begin.is_constant() && size.is_constant()) {
            PADDLE_ENFORCE_LE(begin.as_int64(), std::numeric_limits<int64_t>::max() - size.as_int64(),
                              ::common::errors::InvalidArgument("tile region end overflow"));
        }
    }
}

}  // namespace

ir::Expr RegionContains(const framework::TensorRegion & container, const framework::TensorRegion & region) {
    CheckRank(container, region.axes.size());
    CheckRank(region, container.axes.size());
    ir::Expr contains = ir::Not::Make(framework::RegionIsEmpty(container));
    for (std::size_t axis = 0; axis < region.axes.size(); ++axis) {
        contains = ir::And::Make(contains, ir::And::Make(
            LessEqual(container.axes[axis].begin, region.axes[axis].begin),
            LessEqual(framework::IntervalEnd(region.axes[axis]), framework::IntervalEnd(container.axes[axis]))));
    }
    return Fold(ir::Or::Make(framework::RegionIsEmpty(region), contains));
}

std::vector<ir::Expr> TileStorageStrides(const ir::Tensor & tensor) {
    PADDLE_ENFORCE_EQ(tensor.defined(), true, ::common::errors::InvalidArgument("undefined tile storage"));
    if (tensor->buffer.defined() && !tensor->buffer->strides.empty()) {
        PADDLE_ENFORCE_EQ(tensor->buffer->strides.size(), tensor->shape.size(),
                          ::common::errors::InvalidArgument("tile storage stride rank mismatch"));
        return tensor->buffer->strides;
    }
    std::vector<ir::Expr> strides(tensor->shape.size());
    int64_t stride = 1;
    for (std::size_t axis = tensor->shape.size(); axis-- > 0;) {
        strides[axis] = ir::Expr(stride);
        stride = CheckedProduct(stride, StaticPositive(tensor->shape[axis], "tile storage shape"));
    }
    return strides;
}

TileStorageView BindTileStorageView(const ir::Tensor &              tensor,
                                    Residency                       residency,
                                    const framework::TensorRegion & logical_domain,
                                    const std::vector<ir::Expr> &   origin,
                                    const framework::TensorRegion & available_region) {
    const auto rank = logical_domain.axes.size();
    CheckBackingRank(tensor, rank);
    TileStorageView view;
    view.tensor                = tensor;
    view.residency             = residency;
    view.logical_domain        = logical_domain;
    view.origin                = origin;
    view.available_region      = available_region;
    const auto backing_strides = TileStorageStrides(tensor);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        view.capacity_shape.push_back(StaticPositive(tensor->shape[axis], "tile storage shape"));
        view.strides_elements.push_back(backing_strides[axis]);
    }
    return view;
}

int64_t TileStorageView::CapacityBytes() const {
    PADDLE_ENFORCE_EQ(tensor.defined(), true, ::common::errors::InvalidArgument("undefined tile storage"));
    PADDLE_ENFORCE_EQ(capacity_shape.size(), strides_elements.size(),
                      ::common::errors::InvalidArgument("tile capacity/stride rank mismatch"));
    int64_t last_element = 0;
    for (std::size_t axis = 0; axis < capacity_shape.size(); ++axis) {
        PADDLE_ENFORCE_GT(capacity_shape[axis], 0,
                          ::common::errors::InvalidArgument("tile capacity must be positive"));
        const int64_t stride = StaticPositive(strides_elements[axis], "tile storage stride");
        const int64_t term = CheckedProduct(capacity_shape[axis] - 1, stride);
        PADDLE_ENFORCE_LE(term, std::numeric_limits<int64_t>::max() - last_element,
                          ::common::errors::InvalidArgument("tile element offset overflow"));
        last_element += term;
    }
    PADDLE_ENFORCE_LT(last_element, std::numeric_limits<int64_t>::max(),
                      ::common::errors::InvalidArgument("tile capacity overflow"));
    PADDLE_ENFORCE_GT(tensor->type().bytes(), 0,
                      ::common::errors::InvalidArgument("tile element byte size must be positive"));
    return CheckedProduct(last_element + 1, tensor->type().bytes());
}

framework::TensorRegion TileStorageView::StorageRegion() const {
    PADDLE_ENFORCE_EQ(origin.size(), capacity_shape.size(),
                      ::common::errors::InvalidArgument("tile origin/capacity rank mismatch"));
    framework::TensorRegion region;
    for (std::size_t axis = 0; axis < origin.size(); ++axis) {
        region.axes.push_back({ I64(origin[axis]), ir::Expr(capacity_shape[axis]) });
    }
    CheckRank(region, origin.size());
    return region;
}

ir::Expr TileStorageView::Contains(const framework::TensorRegion & region) const {
    return RegionContains(StorageRegion(), region);
}

ir::Expr TileStorageView::Validate() const {
    (void)CapacityBytes();
    const auto rank = capacity_shape.size();
    CheckBackingRank(tensor, rank);
    PADDLE_ENFORCE_EQ(origin.size(), rank, ::common::errors::InvalidArgument("tile origin rank mismatch"));
    CheckRank(logical_domain, rank);
    CheckRank(available_region, rank);
    const auto bound_strides = TileStorageStrides(tensor);
    ir::Expr valid(true);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        (void)StaticPositive(logical_domain.axes[axis].size, "logical tensor shape");
        const auto domain_begin = Fold(I64(logical_domain.axes[axis].begin));
        PADDLE_ENFORCE_EQ(domain_begin.is_constant() && domain_begin.as_int64() == 0, true,
                          ::common::errors::InvalidArgument("logical tensor domain must begin at zero"));
        PADDLE_ENFORCE_EQ(StaticPositive(strides_elements[axis], "tile storage stride"),
                          StaticPositive(bound_strides[axis], "bound tensor stride"),
                          ::common::errors::InvalidArgument("tile stride disagrees with bound tensor view"));
        valid = ir::And::Make(valid, ir::GE::Make(I64(available_region.axes[axis].size), ir::Expr(int64_t(0))));
        PADDLE_ENFORCE_GE(StaticPositive(tensor->shape[axis], "tile tensor shape"), capacity_shape[axis],
                          ::common::errors::InvalidArgument("tile capacity exceeds bound tensor shape"));
    }
    valid = Fold(ir::And::Make(valid, ir::And::Make(Contains(available_region),
                                                  RegionContains(logical_domain, available_region))));
    RejectFalse(valid, "tile available region is outside logical domain or physical storage");
    return valid;
}

ir::Expr TileStorageView::RequireAvailableRegion(const framework::TensorRegion & region) const {
    const auto guard = Fold(ir::And::Make(Validate(), RegionContains(available_region, region)));
    RejectFalse(guard, "InsufficientDefinedRegion: requested logical data is not available");
    return guard;
}

ir::Expr TileStorageView::ElemOffset(const std::vector<ir::Expr> & logical_point) const {
    PADDLE_ENFORCE_EQ(logical_point.size(), origin.size(),
                      ::common::errors::InvalidArgument("tile point/origin rank mismatch"));
    PADDLE_ENFORCE_EQ(origin.size(), capacity_shape.size(),
                      ::common::errors::InvalidArgument("tile origin/capacity rank mismatch"));
    (void)CapacityBytes();
    ir::Expr offset(int64_t(0));
    for (std::size_t axis = 0; axis < logical_point.size(); ++axis) {
        const auto point = Fold(I64(logical_point[axis]));
        const auto begin = Fold(I64(origin[axis]));
        if (point.is_constant() && begin.is_constant()) {
            const int64_t p = point.as_int64();
            const int64_t b = begin.as_int64();
            PADDLE_ENFORCE_EQ(b >= 0 || p <= std::numeric_limits<int64_t>::max() + b, true,
                              ::common::errors::InvalidArgument("tile coordinate difference overflow"));
            PADDLE_ENFORCE_EQ(b <= 0 || p >= std::numeric_limits<int64_t>::min() + b, true,
                              ::common::errors::InvalidArgument("tile coordinate difference overflow"));
        }
        const auto relative = Fold(ir::Sub::Make(point, begin));
        RejectFalse(ir::And::Make(LessEqual(ir::Expr(int64_t(0)), relative),
                                 LessEqual(relative, ir::Expr(capacity_shape[axis] - 1))),
                    "tile point is outside physical storage");
        offset = Fold(ir::Add::Make(offset, ir::Mul::Make(relative, I64(strides_elements[axis]))));
    }
    return offset;
}

ir::Expr TileStorageView::ByteOffset(const std::vector<ir::Expr> & logical_point) const {
    return Fold(ir::Mul::Make(ElemOffset(logical_point), ir::Expr(int64_t(tensor->type().bytes()))));
}

}  // namespace cinn::hlir::spe
