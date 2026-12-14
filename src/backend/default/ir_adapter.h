// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace pir {
class Operation;
}

namespace spacemit::operator_impl {
// Read-only attribute decoding for the final Default PIR program.
class IRAdapter {
  public:
    explicit IRAdapter(const pir::Operation & op) : op_(op) {}

    const pir::Operation & Operation() const { return op_; }

    std::string          Name() const;
    std::string          OpType() const;
    std::string          Domain() const;
    int64_t              Version() const;
    bool                 Has(const std::string &) const;
    int64_t              Int(const std::string &, int64_t) const;
    float                Float(const std::string &, float) const;
    double               Double(const std::string &, double) const;
    bool                 Bool(const std::string &, bool) const;
    std::string          String(const std::string &, const std::string &) const;
    std::vector<int64_t> Ints(const std::string &, const std::vector<int64_t> &) const;
    std::vector<float>   Floats(const std::string &, const std::vector<float> &) const;

  private:
    const pir::Operation & op_;
};
}  // namespace spacemit::operator_impl
