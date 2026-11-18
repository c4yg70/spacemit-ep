// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Adapted from upstream paddle/fluid/pir/dialect/operator/ir/op_type.h.

#pragma once

#include "paddle/fluid_meta/pir/dialect/operator/ir/type_storage.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/builtin_type_interfaces.h"
#include "paddle/pir/include/core/dll_decl.h"
#include "paddle/pir/include/core/type.h"
#include "paddle/utils/test_macros.h"

namespace paddle {
namespace dialect {

using DenseTensorType = pir::DenseTensorType;

class TEST_API SelectedRowsType
    : public pir::Type::TypeBase<SelectedRowsType, pir::Type, SelectedRowsTypeStorage, pir::ShapedTypeInterface> {
  public:
    using Base::Base;

    static std::string name() { return "t_selected_rows"; }

    const pir::Type & dtype() const { return storage()->dtype_; }

    const DDim & dims() const { return storage()->dims_; }

    const DataLayout & data_layout() const { return storage()->layout_; }

    const phi::LegacyLoD & lod() const { return storage()->lod_; }

    const size_t & offset() const { return storage()->offset_; }

    static bool             classof(Type type);
    static SelectedRowsType dyn_cast_impl(Type type);

    static SelectedRowsType get(pir::IrContext *       ctx,
                                Type                   dtype,
                                const DDim &           dims,
                                DataLayout             layout = DataLayout::NCHW,
                                const phi::LegacyLoD & lod    = {},
                                size_t                 offset = 0u) {
        return Base::get(ctx, dtype, dims, layout, lod, offset);
    }
};

class IR_API DenseTensorArrayType
    : public pir::Type::TypeBase<DenseTensorArrayType, pir::Type, DenseTensorArrayTypeStorage> {
  public:
    using Base::Base;

    static std::string name() { return "t_dense_tensor_array"; }

    const pir::Type & dtype() const { return storage()->dtype_; }

    const DDim & dims() const { return storage()->dims_; }

    const DataLayout & data_layout() const { return storage()->layout_; }

    static bool                 classof(Type type);
    static DenseTensorArrayType dyn_cast_impl(Type type);

    static DenseTensorArrayType get(pir::IrContext * ctx,
                                    Type             dtype,
                                    const DDim &     dims,
                                    DataLayout       layout = DataLayout::NCHW) {
        return Base::get(ctx, dtype, dims, layout);
    }
};

class IR_API SparseCooTensorType
    : public pir::Type::TypeBase<SparseCooTensorType, pir::Type, SparseCooTensorTypeStorage, pir::ShapedTypeInterface> {
  public:
    using Base::Base;

    static std::string name() { return "t_sparse_coo_tensor"; }

    pir::Type dtype() const { return storage()->dtype_; }

    const DDim & dims() const { return storage()->dims_; }

    const DDim & non_zero_dims() const { return storage()->non_zero_dims_; }

    DataLayout data_layout() const { return storage()->layout_; }

    pir::DenseTensorType non_zero_indices() const { return storage()->non_zero_indices_; }

    pir::DenseTensorType non_zero_elements() const { return storage()->non_zero_elements_; }

    bool coalesced() const { return storage()->coalesced_; }

    static bool                classof(pir::Type type);
    static SparseCooTensorType dyn_cast_impl(pir::Type type);

    static SparseCooTensorType get(pir::IrContext *     ctx,
                                   pir::Type            dtype,
                                   const DDim &         dims,
                                   const DDim &         non_zero_dims,
                                   DataLayout           layout,
                                   pir::DenseTensorType non_zero_indices,
                                   pir::DenseTensorType non_zero_elements,
                                   bool                 coalesced = false) {
        return Base::get(ctx, dtype, dims, non_zero_dims, layout, non_zero_indices, non_zero_elements, coalesced);
    }
};

class IR_API SparseCsrTensorType
    : public pir::Type::TypeBase<SparseCsrTensorType, pir::Type, SparseCsrTensorTypeStorage, pir::ShapedTypeInterface> {
  public:
    using Base::Base;

    static std::string name() { return "t_sparse_csr_tensor"; }

    pir::Type dtype() const { return storage()->dtype_; }

    const DDim & dims() const { return storage()->dims_; }

    DataLayout data_layout() const { return storage()->layout_; }

    pir::DenseTensorType non_zero_crows() const { return storage()->non_zero_crows_; }

    pir::DenseTensorType non_zero_cols() const { return storage()->non_zero_cols_; }

    pir::DenseTensorType non_zero_elements() const { return storage()->non_zero_elements_; }

    static bool                classof(pir::Type type);
    static SparseCsrTensorType dyn_cast_impl(pir::Type type);

    static SparseCsrTensorType get(pir::IrContext *     ctx,
                                   pir::Type            dtype,
                                   const DDim &         dims,
                                   DataLayout           layout,
                                   pir::DenseTensorType non_zero_crows,
                                   pir::DenseTensorType non_zero_cols,
                                   pir::DenseTensorType non_zero_elements) {
        return Base::get(ctx, dtype, dims, layout, non_zero_crows, non_zero_cols, non_zero_elements);
    }
};

}  // namespace dialect
}  // namespace paddle

namespace pir {
using SelectedRowsType     = paddle::dialect::SelectedRowsType;
using DenseTensorArrayType = paddle::dialect::DenseTensorArrayType;
using SparseCooTensorType  = paddle::dialect::SparseCooTensorType;
using SparseCsrTensorType  = paddle::dialect::SparseCsrTensorType;
}  // namespace pir

IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::SelectedRowsType)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::DenseTensorArrayType)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::SparseCooTensorType)
IR_DECLARE_EXPLICIT_TYPE_ID(paddle::dialect::SparseCsrTensorType)
