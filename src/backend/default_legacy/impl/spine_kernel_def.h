// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef __riscv_v_intrinsic
#include "utils/utils.h"

#include "riscv_vector.h"
#endif

#include "spe_kernel_cxx_helper.h"

#ifdef __riscv_v
#define spe_memcpy mlir::speir::spekernel::rvv::spe_memcpy
#define spe_fill_n mlir::speir::spekernel::rvv::spe_fill_n
#else
#define spe_memcpy mlir::speir::spekernel::scalar::spe_memcpy
#define spe_fill_n mlir::speir::spekernel::scalar::spe_fill_n
#endif
