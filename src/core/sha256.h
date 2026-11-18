// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// SHA-256, in the core layer so that the bundle producer and the bundle
// consumer hash with one implementation. FIPS 180-4; no third-party dependency,
// which is what lets the standalone runtime keep its dependency budget.

#include <cstddef>
#include <cstdint>
#include <string>

namespace spacemit::core {

class Sha256 {
  public:
    Sha256();

    void Update(const void * data, size_t size);

    // Finalizes and writes 32 bytes into `digest`. The object must not be
    // updated afterwards.
    void Final(uint8_t digest[32]);

  private:
    void Transform(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t bit_count_;
    uint8_t  buffer_[64];
    size_t   buffer_size_;
};

// Lowercase hexadecimal digest of a whole buffer.
std::string Sha256Hex(const void * data, size_t size);

}  // namespace spacemit::core
