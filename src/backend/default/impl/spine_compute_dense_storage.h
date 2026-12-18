// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"

namespace spacemit::operator_impl::detail {
using DenseMetadataSize = std::function<int64_t(int64_t m_tile, int64_t n_tile)>;

struct DenseTcmLayout {
    int64_t a_offset{ -1 }, b_offset{ -1 }, bias_offset{ -1 };
    int64_t required_bytes{ 0 };
    // Capacity available to packed A/B after the architecture's reservation.
    int64_t data_capacity{ 0 };
    // True when `shared_buffer()` is dedicated hardware TCM SRAM (vs cacheable scratch).
    bool    has_hardware_tcm{ false };
};

DenseTcmLayout PlaceDenseStorage(int64_t         a_bytes,
                                 int64_t         b_bytes,
                                 int64_t         metadata_bytes,
                                 int64_t         capacity,
                                 SpineCoreArchID arch);
bool           CanUseDenseTcm(const DenseTcmLayout & layout, const void * data, size_t bytes);
}  // namespace spacemit::operator_impl::detail
