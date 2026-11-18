// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#pragma once

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "core/core.h"
#include "core/cpu_utils.h"
#include "core/env.h"
#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::operators {

struct SpineComputeContext;

using ::spacemit::core::SpineDType;

constexpr int64_t kMaxBlockPtrBaseRank = 5;
using BLK_DIM_DTYPE                    = int64_t;

struct BlockPtrBase {
    uint8_t       data_type;
    uint8_t       rank;
    uintptr_t     address;
    BLK_DIM_DTYPE dim[kMaxBlockPtrBaseRank];
    BLK_DIM_DTYPE stride[kMaxBlockPtrBaseRank];
};

template <size_t RANK> struct BlockPtr {
    BlockPtrBase  base_ptr_;
    uintptr_t     address_;
    BLK_DIM_DTYPE dim_stride_[RANK];
    bool          blocked_layout_{ false };

    BlockPtr(const BlockPtr & other) {
        // not copy base ptr
        memcpy(&base_ptr_, &other.base_ptr_, sizeof(BlockPtrBase));
        address_ = other.base_ptr_.address;
        for (int64_t i = 0; i < RANK; ++i) {
            dim_stride_[i] = other.dim_stride_[i];
        }
        blocked_layout_ = other.blocked_layout_;
    }

    BlockPtr() {
        base_ptr_.data_type = 0;
        base_ptr_.address   = (uintptr_t) (nullptr);
        base_ptr_.rank      = RANK;
        address_            = base_ptr_.address;
        for (int64_t i = 0; i < RANK; ++i) {
            dim_stride_[i] = 1;
        }
    }

    BlockPtr(uint8_t data_type, void * address) {
        base_ptr_.data_type = data_type;
        base_ptr_.address   = (uintptr_t) (address);
        base_ptr_.rank      = RANK;
        address_            = base_ptr_.address;
        for (int64_t i = 0; i < RANK; ++i) {
            dim_stride_[i] = 1;
        }
    }

    BlockPtr(uint8_t                                 data_type,
             void *                                  address,
             const std::array<BLK_DIM_DTYPE, RANK> & dim,
             const std::array<BLK_DIM_DTYPE, RANK> & stride) :
        BlockPtr(data_type, address) {
        std::copy_n(dim.begin(), RANK, base_ptr_.dim);
        std::copy_n(stride.begin(), RANK, base_ptr_.stride);
        for (int64_t i = 0; i < RANK; ++i) {
            dim_stride_[i] = 1;
        }
    }

    BlockPtr & operator=(const BlockPtr & other) {
        if (this != &other) {
            memcpy(&base_ptr_, &other.base_ptr_, sizeof(BlockPtrBase));
            address_ = other.address_;
            for (int64_t i = 0; i < RANK; ++i) {
                dim_stride_[i] = other.dim_stride_[i];
            }
            blocked_layout_ = other.blocked_layout_;
        }
        return *this;
    }

    auto DataType() const { return base_ptr_.data_type; }

    auto Dim(int64_t index) const { return index >= RANK ? BLK_DIM_DTYPE{ 1 } : base_ptr_.dim[index]; }

    auto Stride(int64_t index) const { return index >= RANK ? BLK_DIM_DTYPE{ 0 } : base_ptr_.stride[index]; }

    auto BlockedLayout() const { return blocked_layout_; }

    void SetDim(int64_t index, BLK_DIM_DTYPE value) {
        if (index < RANK) {
            base_ptr_.dim[index] = value;
        }
    }

    void SetDimStride(int64_t index, BLK_DIM_DTYPE value = 1) {
        if (index < RANK) {
            dim_stride_[index] = value;
            if (value != 1) {
                blocked_layout_ = true;
            }
        }
    }

    void SetStride(int64_t index, BLK_DIM_DTYPE value) {
        if (index < RANK) {
            base_ptr_.stride[index] = value;
        }
    }

    void SetAddress(void * address) {
        address_          = reinterpret_cast<uintptr_t>(address);
        base_ptr_.address = address_;
    }

    void Reset() { base_ptr_.address = address_; };

    template <size_t ORANK> void SyncCopy(BlockPtr<ORANK> & dst) {
        // TODO mlir::speir::spekernel::spe_memcpy(dst, src, size); //
    }

    template <size_t ORANK> void SyncPack(BlockPtr<ORANK> & dst) {
        // TODO
    }

    template <typename... Args> void Advance(Args... args) {
        static_assert(sizeof...(args) == RANK, "Rank mismatch for BlockPtr");

        if constexpr (sizeof...(args) > 0) {
            uintptr_t advance_byte = 0;
            int64_t   index        = 0;
            int64_t   dim_index    = 0;
            ((advance_byte += static_cast<uintptr_t>(args / dim_stride_[dim_index++]) * base_ptr_.stride[index++]),
             ...);
            base_ptr_.address += advance_byte;
        }
    }

    void * GetRawPtr() { return reinterpret_cast<void *>(base_ptr_.address); }

    template <typename T> auto GetPtr() { return reinterpret_cast<T *>(base_ptr_.address); }
};

template <size_t RANK, typename... Args>
SPINE_FORCE_INLINE BlockPtr<RANK> makeBlockPtr(uint8_t data_type, void * address, Args... args) {
    static_assert(sizeof...(Args) % 2 == 0, "Must provide N dimensions and N strides for BlockPtr");
    static_assert(sizeof...(Args) / 2 == RANK, "Rank mismatch for BlockPtr");
    static_assert(RANK <= kMaxBlockPtrBaseRank, "Rank must less than 5");

    std::array<BLK_DIM_DTYPE, RANK> dims;
    std::array<BLK_DIM_DTYPE, RANK> strides;
    int64_t                         i = 0;
    ((i < RANK ? (dims[i] = static_cast<BLK_DIM_DTYPE>(args), ++i) :
                 (strides[i - RANK] = static_cast<BLK_DIM_DTYPE>(args), ++i)),
     ...);

    return BlockPtr<RANK>(data_type, address, dims, strides);
}

template <size_t RANK, typename... Args>
SPINE_FORCE_INLINE BlockPtr<RANK> makeBlockPtr(SpineDType dtype, void * address, Args... args) {
    return makeBlockPtr<RANK>(static_cast<uint8_t>(dtype), address, args...);
}

}  // namespace spacemit::operators
