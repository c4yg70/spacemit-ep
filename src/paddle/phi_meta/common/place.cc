// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/phi_meta/common/place.h"

namespace phi {

const char * AllocationTypeStr(AllocationType type) {
    switch (type) {
        case AllocationType::CPU:
            return "CPU";
        default:
            return "UNDEFINED";
    }
}

}  // namespace phi
