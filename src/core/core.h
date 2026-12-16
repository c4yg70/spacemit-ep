// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "spert.hpp"
#include "spert_abi.h"

#include <cstddef>

namespace spacemit::core {

void   SpineThreadedBufAlloc(size_t size);
void * SpineThreadedBufGet();

}  // namespace spacemit::core
